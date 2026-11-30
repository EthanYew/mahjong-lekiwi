"""The RL policy's actions: small steps of the tool point from the hover, the wrist's roll and the jaws.

ACT commands joint deltas from the hover. HIL-SERL learns from a person's corrections and from past demos, which are far
easier to learn from as "move the tip this way", so an action here is, every 1 / RL_FPS s, a step of the commanded tool
point in the base frame (x, y, z), a turn of the wrist's roll and a change of the jaw opening: ACTION, five numbers in
[-1, 1], times STEP_M / ROLL_STEP_DEG / GRIP_STEP.

The wrist's pitch (shoulder_lift + elbow_flex + wrist_flex: the jaws' tilt in the arm's vertical plane) stays what it was at
the hover. With pitch and roll given, pan, lift and elbow place the tool point, so a target has one answer (`solve`) and the
same target always gives the same joints. LeRobot's HIL-SERL has no rotation action and solves from a URDF; this is the
project's own FK (mahjong/kinematics.py).

Step sizes and limits come from the 350 episodes v13 trains on that close the jaws (scripts/rl_data_report.py): with the roll
free and the pitch held, the replayed jaws are within 3mm and 5 degrees of the demo's at the close on 96% of them; with the
roll held too, 56% (the owner added roll on 2026-11-30). No arm motion here: these are joint targets, and all motion goes
through mahjong/arm.py.
"""
from dataclasses import dataclass

import numpy as np

from . import config, kinematics

RL_FPS = 10
STRIDE = config.FPS // RL_FPS          # recorded frames per RL step
ACTION = ("x", "y", "z", "roll", "jaws")
STEP_M = 0.006                         # one action unit along x, y or z: 0.4% of the demos' steps are larger
ROLL_STEP_DEG = 3.0                    # one unit of wrist roll: the demos' fastest (record.py's gamepad turns no faster)
GRIP_STEP = 5.0                        # one unit of jaw opening: the demos' fastest (record.py caps the trigger there)
STEPS = np.array([STEP_M, STEP_M, STEP_M, ROLL_STEP_DEG, GRIP_STEP])
# How far from the hover the target may go: 343 of the 350 demos stay inside this box all the way to their close, and the
# replay kept inside it ends within 3mm and 5 degrees on 95%. Under the 50mm between spots, so a neighbour's far side is out
REACH_LOW_M = np.array([-0.032, -0.032, -0.055])
REACH_HIGH_M = np.array([0.032, 0.032, 0.030])
ROLL_REACH_DEG = 35.0
ROLL_LIMIT_DEG = 170.0                 # the command limit (motion rules)
SOLVE_TOLERANCE_M = 0.0002
_PITCH = ("shoulder_lift", "elbow_flex", "wrist_flex")
_FREE = ("shoulder_pan", "shoulder_lift", "elbow_flex")


@dataclass(frozen=True)
class Aim:
    """What an action changes: the commanded tool point, wrist roll and jaw opening."""
    target: np.ndarray
    roll: float
    jaws: float


@dataclass(frozen=True)
class Bounds:
    """The box an episode's aim stays in, around the hover it started from."""
    low: np.ndarray
    high: np.ndarray
    roll: tuple

    @classmethod
    def around(cls, start):
        return cls(start.target + REACH_LOW_M, start.target + REACH_HIGH_M,
                   (max(start.roll - ROLL_REACH_DEG, -ROLL_LIMIT_DEG), min(start.roll + ROLL_REACH_DEG, ROLL_LIMIT_DEG)))


def aim_of(q):
    """The aim a joint command stands for."""
    return Aim(np.asarray(kinematics.tool_point(q), float), float(q["wrist_roll"]), float(q["gripper"]))


def pitch_of(q):
    """The jaws' tilt in the arm's vertical plane, as joint degrees."""
    return float(sum(q[j] for j in _PITCH))


def solve(target, pitch, roll, seed, iterations=30):
    """Joint config putting the tool point at `target` with the given pitch and roll, searched from `seed` (a joint config
    near the answer, usually the last command), or None if it isn't reached within the joint limits. The gripper is seed's."""
    target = np.asarray(target, float)

    def joints(theta):
        pan, lift, elbow = (float(v) for v in theta)
        return {"shoulder_pan": pan, "shoulder_lift": lift, "elbow_flex": elbow, "wrist_flex": float(pitch) - lift - elbow,
                "wrist_roll": float(roll), "gripper": float(seed.get("gripper", 0.0))}

    theta, eps = np.array([seed[j] for j in _FREE], float), 1e-4
    for _ in range(iterations):
        error = target - kinematics.tool_point(joints(theta))
        if np.linalg.norm(error) < 1e-6:
            break
        here = target - error
        jacobian = np.zeros((3, 3))
        for i in range(3):
            step = theta.copy()
            step[i] += eps
            jacobian[:, i] = (kinematics.tool_point(joints(step)) - here) / eps
        theta = theta + np.linalg.solve(jacobian.T @ jacobian + 1e-9 * np.eye(3), jacobian.T @ error)
    q = joints(theta)
    if np.linalg.norm(target - kinematics.tool_point(q)) > SOLVE_TOLERANCE_M or kinematics.joint_margin(q) < 0:
        return None
    return q


def command_for(aim, pitch, seed):
    """The joint command for an aim, or None if it can't be reached."""
    q = solve(aim.target, pitch, aim.roll, seed)
    return None if q is None else {**q, "gripper": aim.jaws}


def apply(aim, action, bounds=None):
    """The aim after one action, kept inside `bounds`. An aim already outside them (a person's takeover can go further) is
    never pulled back in one jump: it can only stay or come back a step at a time."""
    step = np.clip(np.asarray(action, float), -1.0, 1.0) * STEPS
    target, roll = aim.target + step[:3], aim.roll + step[3]
    if bounds is not None:
        target = np.clip(target, np.minimum(bounds.low, aim.target), np.maximum(bounds.high, aim.target))
        roll = np.clip(roll, min(bounds.roll[0], aim.roll), max(bounds.roll[1], aim.roll))
    return Aim(target, float(roll), float(np.clip(aim.jaws + step[4], 0.0, 100.0)))


def action_to(aim, goal):
    """(action, clipped?) that takes `aim` toward `goal` (another Aim) in one step. `clipped` says a part was further than
    one step and was cut to it."""
    raw = np.array([*(goal.target - aim.target), goal.roll - aim.roll, goal.jaws - aim.jaws]) / STEPS
    return np.clip(raw, -1.0, 1.0).astype(np.float32), bool((np.abs(raw) > 1.0 + 1e-6).any())
