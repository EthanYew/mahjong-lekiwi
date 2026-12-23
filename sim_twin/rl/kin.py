"""mahjong.kinematics' forward kinematics for a batch of joint configs, in torch, so the sim's thousands of copies get
the same tool pose, pincer tip and table floor the bench computes from its readings (one model, as kinematics.py says).

Angles are lerobot degrees, joints in config.ARM_JOINTS order (a tensor ... x 5). Frames are the arm's base frame.
Checked against mahjong.kinematics in tests/test_sim_twin_rl.py.

Also the policies' command step and the joint inputs both policies see, so the sim (mdp.py, which needs Isaac) and the
student on real frames (real_frames.py, which doesn't) build them one way.
"""
import numpy as np
import torch

from mahjong import config, kinematics
from sim_twin import spec

STEP_DEG = 4.5                  # most a command moves a joint per step (the demos' fastest; rl_env's cap)
GRIPPER_STEP_PCT = 10.0         # ... and the gripper's: a close in 2 steps (the drive takes its own time)
STEP_FAST = (STEP_DEG,) * 5 + (GRIPPER_STEP_PCT,)  # every policy trained before the demo pace
# SIMTWIN_PACE=demo (sim_twin/spec.py): the fwd demos (Yewy/mahjong_facedown_fwd, 70 episodes) move 1.1-1.5 deg a step
# summed over the joints (p90), and pan at most 0.3 deg a step; their pan and roll correct a perturbed hover (2-5 deg)
# slowly and never turn back.
# Lift, elbow and wrist flex 0.5 (1.5 until 2026-12-24): at 1.5 the pace penalty alone left the nominal teacher at 2.7 deg a
# step, mostly shoulder lift and wrist flex in the lift (sessions/20261224_065936_simrl_pace1_nominal_eval). A checkpoint
# trained at another step doesn't mean the same motion here: its actions are shares of this.
# pan and roll 0.3: the fwd demos' largest pan step is 0.29 (p90); at 0.5 the demo-paced nominal teacher sat at its cap
# (sessions/20261223_160000_simrl_demo_nominal_eval)
STEP_DEMO = (0.3, 0.5, 0.5, 0.5, 0.3, GRIPPER_STEP_PCT)
PACES = {None: STEP_FAST, "demo": STEP_DEMO}
STEP = PACES[spec.PACE]         # an action of 1 moves each command this far (readings' units), joints in config.JOINTS order
# the hover's gripper opening the policy starts from: v13's (data/policies.json), or the fwd demos' at the demo pace
HOVER_GRIPPER = {None: 20.6, "demo": 27.2}[spec.PACE]
COMMAND_LIMITS = {**kinematics.JOINT_LIMITS_DEG, "wrist_roll": (-170.0, 170.0), "gripper": (0.0, 100.0)}
CLOSING_BELOW = 10.0            # a gripper command narrower than a tile (held ones read 8-11): closing on it

_MOUNT_T = np.stack([kinematics._pose(kinematics._MOUNTS[j], kinematics._JOINT_FRAMES[j][1])
                     for j in config.ARM_JOINTS])          # 5 x 4 x 4: each joint's fixed frame before its Rz
_TOOL_T = kinematics._TOOL
PINCER = kinematics.PINCER_TOOL_OFFSET


def _rz(deg):
    a = torch.deg2rad(deg)
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([torch.stack([c, -s, z, z], -1), torch.stack([s, c, z, z], -1),
                        torch.stack([z, z, o, z], -1), torch.stack([z, z, z, o], -1)], -2)


def forward(q):
    """(position ... x 3, rotation ... x 3 x 3) of the tool frame, as kinematics.forward."""
    mounts = torch.as_tensor(_MOUNT_T, dtype=q.dtype, device=q.device)
    T = torch.eye(4, dtype=q.dtype, device=q.device).expand(*q.shape[:-1], 4, 4)
    for k in range(5):
        T = T @ mounts[k] @ _rz(q[..., k])
    T = T @ torch.as_tensor(_TOOL_T, dtype=q.dtype, device=q.device)
    return T[..., :3, 3], T[..., :3, :3]


def point_in_tool(q, offset):
    """A point fixed in the tool frame (offset: 3 values), in the base frame."""
    p, R = forward(q)
    return p + R @ torch.as_tensor(np.asarray(offset, float), dtype=q.dtype, device=q.device)


def pincer_tip(q):
    """The pincer tip (kinematics.pincer_tip): what the table floor and the lift are measured on."""
    return point_in_tool(q, PINCER)


def joint_inputs(reading, anchor, command, clearance_m):
    """The joint part of both policies' input (mdp.obs_joints): the readings (degrees and percent, /90), their change
    from the hover's (/10), the command's (/10), and the tip's height over the grasp point as the bench measures it
    (FK of the readings, /0.05 m). reading, anchor, command: ... x 6; clearance_m: ..."""
    return torch.cat([reading / 90.0, (reading - anchor) / 10.0, (command - anchor) / 10.0,
                      clearance_m[..., None] / 0.05], -1)
