"""mahjong.kinematics' forward kinematics for a batch of joint configs, in torch, so the sim's thousands of copies get
the same tool pose, pincer tip and table floor the bench computes from its readings (one model, as kinematics.py says).

Angles are lerobot degrees, joints in config.ARM_JOINTS order (a tensor ... x 5). Frames are the arm's base frame.
Checked against mahjong.kinematics in tests/test_sim_twin_rl.py.
"""
import numpy as np
import torch

from mahjong import config, kinematics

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
