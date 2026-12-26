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

from sim_twin import spec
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


# SIMTWIN_PACE=demo: the real wrist frames smear as the arm moves and soften up close (2026-12-22's arm run,
# sessions/20261222_200000_simrl_swing_causes: 5-9 px at the policy's 128 px once the arm moved fast; sharpness fell with
# speed and with a low camera), where the render is sharp every frame and training blurred under a pixel. The picture moves
# by the camera's turn times the focal length plus its sideways travel over the distance to the mat; the shutter is open
# for a share of the frame drawn per episode, and the smear is that move times the share. Below FOCUS_NEAR_M from the mat
# the picture is softened toward a 5 px box, by a gain drawn per episode.
SHUTTER_SHARE = (0.3, 1.0)
BLUR_MAX_PX = 15.0
BLUR_SAMPLES = 9
FOCUS_NEAR_M = 0.10
DEFOCUS_GAIN = (0.0, 1.0)


def smear(image, flow_px, samples=BLUR_SAMPLES):
    """image (n x c x h x w) averaged along each copy's flow (n x 2, pixels: right, down), centred on itself."""
    n, _, h, w = image.shape
    if not bool((flow_px.abs() > 0.25).any()):
        return image
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h, device=image.device), torch.linspace(-1, 1, w, device=image.device),
                            indexing="ij")
    base = torch.stack([xs, ys], -1).expand(n, h, w, 2)
    scale = torch.tensor([2.0 / max(w - 1, 1), 2.0 / max(h - 1, 1)], device=image.device)
    out = torch.zeros_like(image)
    for t in torch.linspace(-0.5, 0.5, samples, device=image.device):
        grid = base + (flow_px * t * scale)[:, None, None, :]
        out += torch.nn.functional.grid_sample(image, grid, padding_mode="border", align_corners=True)
    return out / samples


class wrist_rgb(_tutorial_wrist_rgb):
    """IsaacLabTutorial's wrist image with the real lens's principal point (off the frame's middle by 6 and 20 px at
    640 x 480) and its unequal focal lengths, on top of the per-episode variation; under SIMTWIN_PACE=demo, the real
    camera's motion blur and its softness up close (smear, above)."""

    def __init__(self, cfg, env):
        n = env.num_envs
        self.shutter = torch.zeros(n, 1, device=env.device)
        self.defocus = torch.zeros(n, device=env.device)
        self.last_pos = torch.zeros(n, 3, device=env.device)
        self.last_rot = torch.eye(3, device=env.device).repeat(n, 1, 1)
        self.fresh = torch.ones(n, dtype=torch.bool, device=env.device)
        super().__init__(cfg, env)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.fresh[ids] = True
        self.shutter[ids] = torch.empty_like(self.shutter[ids]).uniform_(*SHUTTER_SHARE)
        self.defocus[ids] = torch.empty_like(self.defocus[ids]).uniform_(*DEFOCUS_GAIN)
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

    def camera_blur(self, env, cam, image, focal_px):
        """The policy-size picture with this step's motion blur and closeness (SIMTWIN_PACE=demo)."""
        pos = mdp._t(cam.data.pos_w).float()
        rot = matrix_from_quat(mdp._t(cam.data.quat_w_ros).float())          # camera to world: x right, y down, z ahead
        turn = rot.transpose(1, 2) @ self.last_rot                             # last frame's axes in this one's
        spin = torch.stack([turn[:, 2, 1] - turn[:, 1, 2], turn[:, 0, 2] - turn[:, 2, 0]], -1) / 2   # about x, y (rad)
        travel = (rot.transpose(1, 2) @ (pos - self.last_pos)[..., None])[..., 0]                    # camera axes (m)
        xy_w = pos[:, :2] - mdp._t(env.scene.env_origins)[:, :2].float()
        height = (pos[:, 2] - mdp.table_z_w(env, xy_w[:, None])[:, 0]).clamp_min(0.01)
        depth = height / (-rot[:, 2, 2]).clamp_min(0.3)                       # along the view to the mat
        flow = focal_px * (torch.stack([-spin[:, 1], spin[:, 0]], -1) + travel[:, :2] / depth[:, None])
        flow = torch.where(self.fresh[:, None], torch.zeros_like(flow), flow * self.shutter)
        flow = flow * (BLUR_MAX_PX / flow.norm(dim=-1, keepdim=True).clamp_min(BLUR_MAX_PX))
        # a copy: pos is a view of the buffer the camera writes its next pose into, so kept as it is the travel read 0
        self.last_pos, self.last_rot, self.fresh[:] = pos.clone(), rot, False
        image = smear(image, flow)
        soft = (self.defocus * ((FOCUS_NEAR_M - depth) / FOCUS_NEAR_M).clamp(0, 1))[:, None, None, None]
        box = torch.nn.functional.avg_pool2d(image, 5, stride=1, padding=2, count_include_pad=False)
        return image.lerp(box, soft)

    def __call__(self, env, sensor_cfg, projection_size, focal_length_pixels, exposure_range, contrast_range,
                 white_balance_range, brightness_range, gamma_range=(1.0, 1.0), blur_range=(0.0, 0.0),
                 focal_scale_range=(1.0, 1.0), principal_point_pixels=0.0, radial_distortion_range=(0.0, 0.0),
                 history_length=1):
        """The tutorial's (same steps, same order), with camera_blur after the lens under SIMTWIN_PACE=demo."""
        cam = env.scene.sensors[sensor_cfg.name]
        image = cam.data.output["rgb"].torch[..., :3]
        image = image.permute(0, 3, 1, 2).float() / 255.0
        image = torch.nn.functional.grid_sample(image, self.grid, padding_mode="border", align_corners=False)
        if spec.PACE == "demo":
            image = self.camera_blur(env, cam, image, focal_length_pixels)
        if env.cfg.observations.wrist_rgb.enable_corruption:
            blurred = torch.nn.functional.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=False)
            image = image.lerp(blurred, self.blur).pow(self.gamma)
            image = (image - 0.5) * self.contrast + 0.5
            image = (image * self.exposure * self.white_balance + self.brightness).clamp(0.0, 1.0)
        return self.frames(image.permute(0, 2, 3, 1))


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

