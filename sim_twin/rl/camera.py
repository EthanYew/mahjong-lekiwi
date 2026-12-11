"""The student's wrist camera in the pickup task: where it rides on the gripper, and the image it gives the policy.

The camera is the jaws fit's (`sim_twin/assets/wrist_camera.json`, `jaws_2026_12_10`): its pose against
mahjong.kinematics' tool frame (T_tool_cam) and its lens (K, k1). The asset's gripper link is turned
sim_twin/scene.py's ASSET_ROLL_DEG about the wrist roll from kinematics' tool frame, so the camera is placed against
kinematics' tool at the sim's roll plus that turn: then it sees the asset's jaws as the real camera sees the real ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import combine_frame_transforms, quat_from_euler_xyz, quat_from_matrix, \
    subtract_frame_transforms
from isaaclab_tutorial.tasks.place_vial.mdp.observations import camera_sampling_grid
from isaaclab_tutorial.tasks.place_vial.mdp.observations import wrist_rgb as _tutorial_wrist_rgb

from sim_twin.rl import kin, mdp

FIT = json.loads((Path(__file__).resolve().parents[1] / "assets" / "wrist_camera.json").read_text())["fits"]["jaws_2026_12_10"]
K = np.array(FIT["K"], float)
K1 = float(FIT["dist"][0])
T_TOOL_CAM = np.array(FIT["T_tool_cam"], float)
FOCAL_PX_640 = float(K[0, 0])
ASSET_ROLL_DEG = 2.8            # sim_twin/scene.py's (scene.py parses arguments on import)
assert FIT["own_jaws"], "the student's camera must be one fitted against the jaws"


def camera_in_base(q_true_deg):
    """n x 3 position and n x 3 x 3 rotation (OpenCV axes) of the fit's camera in the base frame for the sim's joints."""
    q = q_true_deg.double().clone()
    q[:, 4] += ASSET_ROLL_DEG
    p, R = kin.forward(q)
    T = torch.as_tensor(T_TOOL_CAM, dtype=q.dtype, device=q.device)
    return p + R @ T[:3, 3], R @ T[:3, :3]


class mount_wrist_camera(ManagerTermBase):
    """At each reset, the wrist camera on the gripper link at the fit's place, moved by up to `position_m` along and
    `rotation_rad` about each axis for the episode (the real mount's play and the fit's error)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.nominal = None

    def __call__(self, env, env_ids, position_m: float, rotation_rad: float):
        ids = torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
        cam = env.scene.sensors["wrist_camera"]
        robot = env.scene["robot"]
        body = robot.find_bodies("gripper")[0][0]
        env.sim.forward()
        bp = mdp._t(robot.data.body_pos_w)[:, body]
        bq = mdp._t(robot.data.body_quat_w)[:, body]
        if self.nominal is None:
            f = mdp.frames(env)
            p_b, R_b = camera_in_base(mdp.true_arm_deg(env))
            p_w = f.to_world(p_b.float())
            q_w = quat_from_matrix(f.R @ R_b.float())
            self.nominal = subtract_frame_transforms(bp, bq, p_w, q_w)
        n = len(ids)
        shift = (torch.rand(n, 3, device=env.device) * 2 - 1) * position_m
        turn = quat_from_euler_xyz(*((torch.rand(n, 3, device=env.device) * 2 - 1) * rotation_rad).T)
        lp, lq = combine_frame_transforms(self.nominal[0][ids], self.nominal[1][ids], shift, turn)
        pos, quat = combine_frame_transforms(bp[ids], bq[ids], lp, lq)
        cam.set_world_poses(pos, quat, env_ids=ids, convention="ros")
        cam.reset(env_ids=ids)


class wrist_rgb(_tutorial_wrist_rgb):
    """IsaacLabTutorial's wrist image with the real lens's principal point (off the frame's middle by 6 and 20 px at
    640 x 480) and its unequal focal lengths, on top of the per-episode variation."""

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        params = self.cfg.params
        h, w = params["projection_size"]
        scale = w / 640.0
        self.principal_offset[ids] += torch.tensor([K[0, 2] * scale - w / 2, K[1, 2] * scale - h / 2],
                                                   device=self.device)
        self.focal_scale[ids, 1] *= float(K[1, 1] / K[0, 0])
        self.grid[ids] = camera_sampling_grid(self.focal_scale[ids], self.principal_offset[ids],
                                              self.radial_distortion[ids], input_size=self.input_size,
                                              output_size=params["projection_size"],
                                              focal_length_pixels=params["focal_length_pixels"])
