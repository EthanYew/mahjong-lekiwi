"""The RL policy's actions: small steps of the tool point from the hover, and the jaws.

ACT commands joint deltas from the hover. HIL-SERL learns from a person's corrections and from past demos, which are far
easier to learn from as "move the tip this way", so an action here is a step of the commanded tool point in the base frame
(x, y, z) every 1 / RL_FPS s, plus a change of the jaw opening. Each part is in [-1, 1], times STEP_M / GRIP_STEP.

The wrist's pitch (shoulder_lift + elbow_flex + wrist_flex: the jaws' tilt in the arm's vertical plane) and its roll stay
what they were at the start unless the caller gives others. With both held, pan, lift and elbow place the tool point, so a
target has one answer (`solve`) and the same target always gives the same joints. LeRobot's HIL-SERL has no rotation
action and solves from a URDF; this is the project's own FK (mahjong/kinematics.py).

Step sizes and what is lost by holding the wrist were measured on the 379 episodes v13 trained on that close the jaws
(scripts/rl_data_report.py). No arm motion here: these are joint targets, and all motion goes through mahjong/arm.py.
"""
import numpy as np

from . import config, kinematics

RL_FPS = 10
STRIDE = config.FPS // RL_FPS          # recorded frames per RL step
STEP_M = 0.006                         # one action unit along x, y or z: 0.4% of the demos' steps are larger
GRIP_STEP = 5.0                        # one action unit of jaw opening: the demos' fastest (record.py caps the trigger there)
SOLVE_TOLERANCE_M = 0.0002
_PITCH = ("shoulder_lift", "elbow_flex", "wrist_flex")
_FREE = ("shoulder_pan", "shoulder_lift", "elbow_flex")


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


def action_between(before, after):
    """(action [dx, dy, dz, dgrip], clipped?) that takes joint command `before` to `after`: the tool point's move and the
    jaw change, in action units. `clipped` says a part was beyond one step and was cut to it."""
    move = (kinematics.tool_point(after) - kinematics.tool_point(before)) / STEP_M
    raw = np.array([*move, (after["gripper"] - before["gripper"]) / GRIP_STEP], float)
    return np.clip(raw, -1.0, 1.0).astype(np.float32), bool((np.abs(raw) > 1.0 + 1e-6).any())


def apply(target, gripper, action, bounds=None):
    """The next (tool-point target, jaw opening) after one action. bounds: (low xyz, high xyz) the target stays inside."""
    action = np.clip(np.asarray(action, float), -1.0, 1.0)
    target = np.asarray(target, float) + action[:3] * STEP_M
    if bounds is not None:
        target = np.clip(target, bounds[0], bounds[1])
    return target, float(np.clip(gripper + action[3] * GRIP_STEP, 0.0, 100.0))
