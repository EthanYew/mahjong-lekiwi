"""What the RL policy sees, built the same way on the arm (rl_env.py) and from recorded demos (rl_data.py): the wrist image,
small, and where the arm is relative to the hover it started from. Nothing says which spot it is at, so what it learns at one
spot can carry to another."""
import cv2
import numpy as np

from . import kinematics, rl_actions

IMAGE_KEY, STATE_KEY = "observation.images.wrist", "observation.state"
IMAGE_SIZE = 128                      # LeRobot's HIL-SERL image size
STATE = ("aim_x", "aim_y", "aim_z", "aim_roll", "jaws_aim", "jaws", "tip_x", "tip_y", "tip_z")
# The range each number is normalised over (the learner's dataset_stats). The aim stays inside the actions' box; the measured
# tip sits up to ~13mm below its command (servo sag), hence the margin
_REACH = 0.02
STATE_LOW = np.array([*rl_actions.REACH_LOW_M, -rl_actions.ROLL_REACH_DEG, 0.0, 0.0, *(rl_actions.REACH_LOW_M - _REACH)], np.float32)
STATE_HIGH = np.array([*rl_actions.REACH_HIGH_M, rl_actions.ROLL_REACH_DEG, 40.0, 40.0, *(rl_actions.REACH_HIGH_M + _REACH)],
                      np.float32)


# The residual policy (rl_residual.py) also sees what ACT is about to do and the correction it is adding: ACT's next command
# as a step from the current aim (x, y, z, roll) and its jaw opening, then the correction (x, y, z, roll)
CORRECTION = ("x", "y", "z", "roll")
RESIDUAL_STATE = STATE + ("act_dx", "act_dy", "act_dz", "act_droll", "act_jaws") + tuple(f"corr_{c}" for c in CORRECTION)
# ACT's next command is one frame on: ~1mm of the tip. While a person drives, the arm can be centimetres off ACT's path,
# and these go past the range (the normalised values past +-1): the learner keeps them as they are
_ACT_STEP_M, _ACT_STEP_DEG = 0.01, 10.0
CORRECTION_LIMIT = np.array([0.008, 0.008, 0.005, 10.0], np.float32)   # m, m, m, deg: the most a correction may be
RESIDUAL_LOW = np.concatenate([STATE_LOW, [-_ACT_STEP_M] * 3 + [-_ACT_STEP_DEG, 0.0], -CORRECTION_LIMIT]).astype(np.float32)
RESIDUAL_HIGH = np.concatenate([STATE_HIGH, [_ACT_STEP_M] * 3 + [_ACT_STEP_DEG, 40.0], CORRECTION_LIMIT]).astype(np.float32)


def image(frame_bgr):
    """A wrist frame as the policy takes it: 3 x IMAGE_SIZE x IMAGE_SIZE, RGB, 0 to 1."""
    small = cv2.resize(frame_bgr, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return (cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1)


def state(aim, start, measured, start_measured):
    """aim, start: rl_actions.Aim now and at the hover. measured, start_measured: joints as the servos read them."""
    tip = kinematics.tool_point(measured) - kinematics.tool_point(start_measured)
    return np.array([*(aim.target - start.target), aim.roll - start.roll, aim.jaws, measured["gripper"], *tip], np.float32)


def residual_state(aim, start, measured, start_measured, proposal, correction):
    """state(), then ACT's proposed aim (an rl_actions.Aim) as a step from `aim`, and the correction (m, m, m, deg)."""
    act = [*(proposal.target - aim.target), proposal.roll - aim.roll, proposal.jaws]
    return np.concatenate([state(aim, start, measured, start_measured), act, correction]).astype(np.float32)
