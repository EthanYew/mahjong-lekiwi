"""The student's wrist camera in the pickup task: where it rides on the gripper, and the image it gives the policy.

The camera is the jaws fit's (`sim_twin/assets/wrist_camera.json`, `jaws_2026_12_10`): its pose against
mahjong.kinematics' tool frame (T_tool_cam) and its lens (K, k1). The asset's gripper link is turned
sim_twin/arm_asset.py's ASSET_ROLL_DEG about the wrist roll from kinematics' tool frame, so the camera is placed against
kinematics' tool at the sim's roll plus that turn: then it sees the asset's jaws as the real camera sees the real ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import combine_frame_transforms, matrix_from_quat, quat_from_euler_xyz, quat_from_matrix, \
    subtract_frame_transforms
from isaaclab_tutorial.tasks.place_vial.mdp.observations import camera_sampling_grid
from isaaclab_tutorial.tasks.place_vial.mdp.observations import wrist_rgb as _tutorial_wrist_rgb

from sim_twin.arm_asset import ASSET_ROLL_DEG
from sim_twin.rl import kin, look, mdp

FIT = json.loads((Path(__file__).resolve().parents[1] / "assets" / "wrist_camera.json").read_text())["fits"]["jaws_2026_12_10"]
K = np.array(FIT["K"], float)
K1 = float(FIT["dist"][0])
T_TOOL_CAM = np.array(FIT["T_tool_cam"], float)
FOCAL_PX_640 = float(K[0, 0])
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


def set_light(env, travel):
    """The renderer's one directional light, for every copy, sent the way `travel` (world, unit) points. Its array is
    written in place: the recorded render reads it."""
    sensor = env.scene.sensors["wrist_camera"]._renderer.newton_sensor
    sensor._SensorTiledCamera__render_context.lights_orientation.assign(np.array([travel], np.float32))
    env._light_travel = tuple(float(v) for v in travel)


def turn_light(env, env_ids, azimuth_deg, elevation_deg):
    """An event: the light from a new side, drawn from the ranges. It is one light for every copy, so it turns for all of
    them at once, in the middle of some copies' episodes."""
    u = torch.rand(2).tolist()
    set_light(env, look.light_travel(*(lo + (hi - lo) * v for v, (lo, hi) in zip(u, (azimuth_deg, elevation_deg), strict=True))))


class relit_wrist_rgb(wrist_rgb):
    """`wrist_rgb` with the look made again (look.py) before the lens: the mat's print and the light. `look`: "train" draws
    one a copy at each reset; "bench" is the bench's for every copy, or only its "print" or its "light"."""

    LOOKS = {"bench": (True, True), "print": (True, False), "light": (False, True), "newton": (False, False)}

    def __init__(self, cfg, env):
        self.photo = look.MatPhoto(env.device)
        self.generator = torch.Generator(device=env.device).manual_seed(int(env.cfg.seed or 0) + 1)
        self.draws = None
        self.codes = None
        super().__init__(cfg, env)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[slice(None) if env_ids is None else env_ids]
        kind = self.cfg.params["look"]
        new = (look.draw(len(ids), self.device, self.generator) if kind == "train"
               else look.fixed(len(ids), self.device, *self.LOOKS[kind]))
        new.shift[:, 1] += self.cfg.params.get("print_shift_m", 0.0)
        if self.draws is None:
            self.draws = new
        else:
            self.draws.put(ids, new)

    # every parameter by name: the observation manager checks them against the signature
    def __call__(self, env, sensor_cfg, projection_size, focal_length_pixels, exposure_range, contrast_range,
                 white_balance_range, brightness_range, gamma_range, blur_range, focal_scale_range, principal_point_pixels,
                 radial_distortion_range, history_length, look, print_shift_m=0.0):
        cam = env.scene.sensors[sensor_cfg.name]
        out = cam.data.output
        out["rgb"].torch[..., :3] = (self.relit(env, cam) * 255).round().to(torch.uint8)
        if look == "train" and not hasattr(env, "_light_travel"):
            # the event first fires seconds in: turn it from Newton's own now, after the one render already made under that
            turn_light(env, None, **env.cfg.events.turn_light.params)
        return super().__call__(env, sensor_cfg, projection_size, focal_length_pixels, exposure_range, contrast_range,
                                white_balance_range, brightness_range, history_length=history_length)

    def relit(self, env, cam):
        """The render (n x H x W x 3, sRGB) with each copy's look."""
        out = cam.data.output
        albedo = look.to_linear(mdp._t(out["albedo"])[..., :3].float() / 255)
        normals = torch.nn.functional.normalize(mdp._t(out["normals"]).float(), dim=-1)
        direct = look.direct_light(mdp._t(out["rgb_hdr"]).float(), albedo, normals)
        ids = mdp._t(out["semantic_segmentation"])[..., 0].long()
        if self.codes is None:                                       # the labels are the scene's, fixed
            from sim_twin.rl import camera_env_cfg
            info = cam.data.info
            labels = (info[0] if isinstance(info, list) else info)["semantic_segmentation"]["idToLabels"]
            codes = camera_env_cfg.mask_codes(labels)
            self.codes = torch.zeros(max(codes) + 1, dtype=torch.long, device=self.device)
            for k, c in codes.items():
                self.codes[k] = c
            self.mat, self.tile = (camera_env_cfg.MASK_CODES[k] for k in ("mat", "tile"))
        mask = self.codes[ids.clamp(0, len(self.codes) - 1)]
        h, w = ids.shape[1:]
        f = self.cfg.params["focal_length_pixels"]
        y, x = torch.meshgrid(torch.arange(h, device=self.device) + 0.5 - h / 2,
                              torch.arange(w, device=self.device) + 0.5 - w / 2, indexing="ij")
        ray = torch.nn.functional.normalize(torch.stack([x / f, y / f, torch.ones_like(x)], -1), dim=-1)
        view = torch.einsum("nij,hwj->nhwi", matrix_from_quat(mdp._t(cam.data.quat_w_ros).float()), ray)
        hit = mdp._t(cam.data.pos_w).float()[:, None, None] + view * mdp._t(out["distance_to_camera"]).float()
        colour = torch.where(((mask == self.mat) & (self.draws.kind != look.PLAIN)[:, None, None])[..., None],
                             look.printed(self.draws, self.photo, mdp.frames(env).to_base(hit)[..., :2]), albedo)
        travel = colour.new_tensor(getattr(env, "_light_travel", look.NEWTON_LIGHT))
        picture = look.relight(self.draws, colour, normals, direct, travel, view, (mask == self.tile).float())
        nothing = mdp._t(out["distance_to_camera"]).float() <= 0       # the background keeps its colour
        return torch.where(nothing, mdp._t(out["rgb"])[..., :3].float() / 255, picture)

