"""Tool-relative actions: how the gripper moves from the hover, in place of how far each joint turns.

A joint delta moves the tip differently from a different arm shape. When the arm was moved on its base (2026-12-10) v13 made its usual
joint changes from the new hovers, the tip came down ~5.8mm less, and it picked 11/28. The same moves replayed as gripper motion land
within a few mm of where a person's demos closed (docs/next_techniques.md, docs/invariant_notes.md).

encode() turns joints into 7 numbers relative to the anchor (the episode's hover, as measured), decode() turns them back:
- 0-2: the tool point's displacement, mm: along the jaws' heading, across it, up. Up is up: the frame is level with the mat and turned
  with the jaws at the anchor, not tilted with them (the tilted one was slightly worse).
- 3-5: how the gripper turned since the anchor, a rotation vector in the same frame, degrees.
- 6: the gripper's opening less the anchor's, as in the joint format.
The arm has 5 joints, so one of the three turns follows from the rest. A network's answer needn't respect that: decode() finds the
nearest pose the arm can make, and keeps the position before the turn (TURN_M).

Joints in and out are config.JOINTS order, absolute lerobot degrees. The arm model is kinematics.forward, whose joint zeros are off
(elbow ~-8 deg): the same model encodes and decodes, so at one arm position that cancels, and across two it mostly does.
"""
import cv2
import numpy as np

from . import config, kinematics

JOINT, TOOL = "joint", "tool"          # a policy's options.actions in data/policies.json; without it, joint
NAMES = ["along_mm", "across_mm", "up_mm", "turn_along_deg", "turn_across_deg", "turn_up_deg", "gripper"]
SIZE = len(NAMES)
TURN_M = 0.01                          # decode: a turn 1 deg off weighs like 0.17mm of position
MAX_STEP_DEG = 8.0                     # decode: per iteration, so a solve can't leap to another arm shape
ITERATIONS = 40
FAR_DEG = 20.0                         # decode: an answer this far from its start may be another arm shape: also solved from the anchor
# The furthest any arm joint goes in one command (1/30s). A small error in gripper motion can be a big one at a joint: ~1mm and ~1 deg
# of noise is 3-5 deg at most spots, 18 at even-hand14's S13, near full reach. No joint passed 1.6 in one command in seven recordings
# or 1.43 in 85,000 commands of 250 bench pickups (2026-12-26), so this leaves a normal pickup alone.
MAX_COMMAND_DEG = 2.0
ARM = len(config.ARM_JOINTS)


def _forward(joints):
    return kinematics.forward(dict(zip(config.ARM_JOINTS, map(float, joints[:ARM]), strict=True)))


def _level_frame(rotation):
    """The anchor's frame: x along the way the jaws face over the mat, z up. rotation: the tool's there (its y axis is
    level at a hover)."""
    heading = np.arctan2(rotation[1, 1], rotation[0, 1])
    c, s = np.cos(heading), np.sin(heading)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def encode(anchor, joints):
    """joints (one pose, or n x 6) relative to `anchor`: 7 numbers each (NAMES), float32."""
    joints = np.asarray(joints, dtype=float)
    if joints.ndim == 2:
        return np.stack([encode(anchor, q) for q in joints]) if len(joints) else np.zeros((0, SIZE), np.float32)
    start, start_turn = _forward(anchor)
    point, turn = _forward(joints)
    level = _level_frame(start_turn)
    turned = cv2.Rodrigues(turn @ start_turn.T)[0][:, 0]
    return np.concatenate([level.T @ (point - start) * 1000.0, np.degrees(level.T @ turned),
                           [joints[-1] - float(anchor[-1])]]).astype(np.float32)


def eased(command, last):
    """`command` ({joint: deg}), its arm joints brought back toward `last`, the command before it, all by the same share, until none
    moves over MAX_COMMAND_DEG. A closing gripper is held back by that share too, so the jaws don't shut before the arm is down
    on the tile; opening isn't."""
    furthest = max(abs(command[j] - last[j]) for j in config.ARM_JOINTS)
    if furthest <= MAX_COMMAND_DEG:
        return command
    share = MAX_COMMAND_DEG / furthest
    joints = [*config.ARM_JOINTS, *(["gripper"] if command["gripper"] < last["gripper"] else [])]
    return {**command, **{j: last[j] + share * (command[j] - last[j]) for j in joints}}


def decode(anchor, move, seed=None, limits=None):
    """The absolute joints (6) that make `move` (7 numbers) from `anchor`. seed: joints to start the solve from (the last
    command sent, so consecutive answers stay on one arm shape; default the anchor). limits: {joint: (lo, hi)} the arm joints are
    kept in, as Arm.joint_limits gives them; past them it's the nearest pose inside. Not kinematics.JOINT_LIMITS_DEG: recordings
    reach 98 deg of wrist_flex, past its 95."""
    move = np.asarray(move, dtype=float)
    if not np.isfinite(move).all():
        raise ValueError(f"a tool-relative action isn't finite: {move}")
    start, start_turn = _forward(anchor)
    level = _level_frame(start_turn)
    point = start + level @ (move[:3] / 1000.0)
    turn = cv2.Rodrigues(level @ np.radians(move[3:6]))[0] @ start_turn

    def residual(q):
        p, r = _forward(q)      # the whole angle, not its sine: past 90 deg (a sideways tile) that pulls to the opposite turn
        return np.concatenate([point - p, TURN_M * cv2.Rodrigues(turn @ r.T)[0][:, 0]])

    lo, hi = (np.array([limits[j][k] for j in config.ARM_JOINTS], dtype=float) for k in (0, 1)) if limits else (-np.inf, np.inf)
    starts = [np.array(q[:ARM], dtype=float) for q in ([anchor] if seed is None else [seed, anchor])]
    q, miss = _solve(residual, starts[0], lo, hi)
    if len(starts) > 1 and np.abs(q - starts[0]).max() > FAR_DEG:
        other, other_miss = _solve(residual, starts[1], lo, hi)
        if other_miss < miss - 1e-5 or (other_miss < miss + 1e-5 and np.abs(other - starts[0]).max() < np.abs(q - starts[0]).max()):
            q = other
    return np.append(q, float(anchor[-1]) + move[6])


def _solve(residual, start, lo, hi):
    """(joints, how far off they are) nearest residual's zero, from `start`, within lo..hi: damped steps, a joint at its limit held."""
    q = np.clip(start, lo, hi)
    eps = 1e-3
    error = residual(q)
    for _ in range(ITERATIONS):
        jacobian = np.stack([(error - residual(q + eps * axis)) / eps for axis in np.eye(ARM)], axis=1)
        # a joint at its limit that the solve pushes outward is held there, so the others make up what they can
        free = np.ones(ARM, bool)
        for _ in range(ARM):
            step = np.zeros(ARM)
            j = jacobian[:, free]
            step[free] = np.linalg.solve(j.T @ j + 1e-10 * np.eye(free.sum()), j.T @ error)
            stuck = free & (((q <= lo) & (step < 0)) | ((q >= hi) & (step > 0)))
            if not stuck.any() or not (free & ~stuck).any():
                break
            free &= ~stuck
        new = np.clip(q + np.clip(step, -MAX_STEP_DEG, MAX_STEP_DEG), lo, hi)
        moved = np.abs(new - q).max()
        q, error = new, residual(new)
        if moved < 1e-4:
            break
    return q, float(np.linalg.norm(error))
