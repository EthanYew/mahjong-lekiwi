"""The student's task (docs/sim_rl_pickup.md, step 3): the randomised teacher task plus the wrist camera.

The camera is the jaws fit's (`sim_twin/assets/wrist_camera.json`, `jaws_2026_12_10`: fitted from the real jaws'
outlines, so it sits where the real camera does against the jaws). It rides the gripper link; `camera.mount_wrist_camera`
puts it there from the fit at every reset, moved by up to 3 mm and 3 degrees. The asset's own camera model is hidden
(it isn't where this arm's camera is) and the printed parts are drawn teal, as sim_twin/scene.py's `dress_gripper`.

Isaac renders a centred pinhole a little wider than the policy's view; `wrist_rgb` (IsaacLabTutorial's) resamples it
through the real lens's focal length and k1 with per-episode variation, and varies exposure, contrast, white balance,
brightness, gamma and blur. The policy sees 128 x 96, the real 640 x 480 frame's fifth, two frames stacked.

Appearance, per episode: each jaw's colour on its own (a third of episodes the printed parts' teal, light to dark, a
sixth a grey from white to black, half any colour: the owner's request, as a reprinted jaw may not match), the tiles'
backs and bodies, the mat (dark to pale; the Newton renderer draws no textures, so the real mat's print is a plain colour).
"""
from __future__ import annotations

import json
import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import VisualMaterialCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim.utils import clone
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg
from isaaclab_newton.envs import mdp as newton_mdp
from isaaclab_newton.renderers.newton_warp_renderer_cfg import NewtonWarpRendererCfg

from isaaclab.envs import mdp as base_mdp
from sim_twin.rl import camera, env_cfg, mdp

POLICY_SIZE = (96, 128)                     # height, width: the real 640 x 480 frame's fifth
RENDER_SIZE = (112, 144)                    # the render: wider, so the varied lens still sees rendered pixels
FOCAL_PX = camera.FOCAL_PX_640 * POLICY_SIZE[1] / 640
_FOCAL_MM = 1.93                            # any: the aperture follows it so the render has FOCAL_PX
_APERTURE_MM = _FOCAL_MM * RENDER_SIZE[1] / FOCAL_PX
JAW_TEAL = (0.20, 0.90, 0.95)               # sim_twin/scene.py JAW_COLOUR
TEAL_RANGE = ((0.08, 0.45, 0.45), (0.50, 1.0, 1.0))
JAW_LINKS = ("gripper", "moving_jaw_so101_v1")
# `with_masks`' labels, and the codes a mask gives each (0: nothing labelled, the background)
MASK_JAW, MASK_TILE, MASK_MAT, MASK_ARM, MASK_BASE = "jaw", "tile", "mat", "arm", "base"
MASK_CODES = {MASK_JAW: 1, MASK_TILE: 2, MASK_MAT: 3, MASK_ARM: 4, MASK_BASE: 5}


def _renderer():
    cfg = NewtonWarpRendererCfg()
    cfg.enable_shadows = True
    return cfg


@clone
def _spawn_so101_dressed(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """The task's arm (jaw colliders only), its printed parts teal and the asset's camera model removed."""
    from pxr import Gf, Usd, UsdShade

    prim = _spawn_inner(prim_path, cfg, translation, orientation, **kwargs)
    stage = prim.GetStage()
    root = prim.GetPath()
    mount = stage.GetPrimAtPath(root.AppendPath("gripper/visuals/camera_mount"))
    if not mount:
        raise RuntimeError(f"the asset's camera mount isn't under {root}/gripper/visuals")
    mount.SetActive(False)
    for p in Usd.PrimRange(prim):
        if p.GetName() == "Shader" and "material_a_d_printed" in str(p.GetPath()):
            UsdShade.Shader(p).GetInput("diffuse_color_constant").Set(Gf.Vec3f(*JAW_TEAL))
    if cfg.semantic_tags:                   # `with_masks`: the jaws labelled apart from the rest of the arm
        for link in JAW_LINKS:
            jaw = stage.GetPrimAtPath(root.AppendPath(link))
            if not jaw:
                raise RuntimeError(f"no {link} under {root}")
            sim_utils.add_labels(jaw, [MASK_JAW])
    return prim


def _spawn_inner(prim_path, cfg, translation, orientation, **kwargs):
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    env_cfg._keep_jaw_colliders_only(prim)
    return prim


ROBOT = env_cfg.ROBOT.replace(spawn=env_cfg.ROBOT.spawn.replace(func=_spawn_so101_dressed))


@configclass
class PickupCameraSceneCfg(env_cfg.PickupSceneCfg):
    robot = ROBOT
    wrist_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/wrist_cam",
        spawn=sim_utils.PinholeCameraCfg(focal_length=_FOCAL_MM, horizontal_aperture=_APERTURE_MM,
                                         clipping_range=(0.005, 3.0)),
        offset=CameraCfg.OffsetCfg(convention="ros"),
        data_types=["rgb"], width=RENDER_SIZE[1], height=RENDER_SIZE[0], update_period=0.0,
        update_latest_camera_pose=True, renderer_cfg=_renderer(), background_color=(0.35, 0.35, 0.35))
    table_visual = VisualMaterialCfg(prim_path="{ENV_REGEX_NS}/Table/geometry/material", spawn=None)

    def __post_init__(self):
        super().__post_init__()
        for k in range(mdp.N_TILES):
            setattr(self, f"tile_{k}_back", VisualMaterialCfg(prim_path=f"{{ENV_REGEX_NS}}/Tile_{k}/Looks/Back", spawn=None))
            setattr(self, f"tile_{k}_face", VisualMaterialCfg(prim_path=f"{{ENV_REGEX_NS}}/Tile_{k}/Looks/Face", spawn=None))


@configclass
class WristImageCfg(ObsGroup):
    image = ObsTerm(
        func=camera.wrist_rgb,
        params={"sensor_cfg": SceneEntityCfg("wrist_camera"), "projection_size": POLICY_SIZE,
                "focal_length_pixels": FOCAL_PX, "exposure_range": (0.7, 1.3), "contrast_range": (0.85, 1.15),
                "white_balance_range": (0.9, 1.1), "brightness_range": (-0.05, 0.05), "gamma_range": (0.85, 1.15),
                "blur_range": (0.0, 0.5), "focal_scale_range": (0.97, 1.03), "principal_point_pixels": 1.5,
                "radial_distortion_range": (camera.K1 - 0.03, camera.K1 + 0.03), "history_length": 2},
        noise=UniformNoiseCfg(n_min=-0.02, n_max=0.02))

    def __post_init__(self):
        self.enable_corruption = True


@configclass
class ProprioceptionCfg(ObsGroup):
    """What the real arm has: its readings, the hover it started from (the bench's command), its last command."""

    joints = ObsTerm(func=mdp.obs_joints, noise=UniformNoiseCfg(n_min=-0.002, n_max=0.002))
    last_action = ObsTerm(func=base_mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class CameraObservationsCfg:
    wrist_rgb: WristImageCfg = WristImageCfg()
    proprioception: ProprioceptionCfg = ProprioceptionCfg()
    policy: env_cfg.TeacherObsCfg = env_cfg.TeacherObsCfg()        # the teacher's input, for its labels
    critic: env_cfg.CriticObsCfg = env_cfg.CriticObsCfg()


def _colour(materials, lo, hi):
    return EventTerm(func=base_mdp.randomize_visual_material, mode="reset",
                     params={"materials": materials, "channels": {"color": (lo, hi)}})


JAW_SHARES = (1 / 3, 1 / 6)                 # teal, grey; the rest any colour (docs/sim_rl_pickup.md, "Appearance")


class jaw_colour(newton_mdp.randomize_visual_shape):
    """Newton's per-link colour, drawn from the teal range, a grey or any colour (`JAW_SHARES`), so the student can't
    count on the jaws being teal or matching each other."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        dev = env.device
        lo, hi = (torch.tensor(v, device=dev) for v in TEAL_RANGE)

        def sample(shape):
            pick = torch.rand(shape, device=dev)[..., None]
            teal = lo + (hi - lo) * torch.rand((*shape, 3), device=dev)
            grey = (0.03 + 0.92 * torch.rand(shape, device=dev))[..., None].expand(*shape, 3)
            anything = torch.rand((*shape, 3), device=dev)
            return torch.where(pick < JAW_SHARES[0], teal, torch.where(pick < sum(JAW_SHARES), grey, anything))

        self._sample = sample


def _jaw_colour(body):
    return EventTerm(func=jaw_colour, mode="reset",
                     params={"asset_cfg": SceneEntityCfg("robot", body_names=[body]), "channels": {"color": TEAL_RANGE}})


@configclass
class CameraEventsCfg(env_cfg.RandomEventsCfg):
    camera_mount = EventTerm(func=camera.mount_wrist_camera, mode="reset",
                             params={"position_m": 0.003, "rotation_rad": math.radians(3.0)})
    fixed_jaw_colour = _jaw_colour("gripper")
    moving_jaw_colour = _jaw_colour("moving_jaw_so101_v1")
    mat_colour = _colour(SceneEntityCfg("table_visual"), (0.04, 0.04, 0.04), (0.65, 0.65, 0.62))

    def __post_init__(self):
        super().__post_init__()
        self.tile_backs = _colour([SceneEntityCfg(f"tile_{k}_back") for k in range(mdp.N_TILES)],
                                  (0.09, 0.13, 0.02), (0.20, 0.26, 0.09))
        self.tile_faces = _colour([SceneEntityCfg(f"tile_{k}_face") for k in range(mdp.N_TILES)],
                                  (0.75, 0.74, 0.70), (0.95, 0.95, 0.93))


@configclass
class PickupCameraEnvCfg(env_cfg.PickupRandomEnvCfg):
    scene: PickupCameraSceneCfg = PickupCameraSceneCfg(num_envs=512, env_spacing=1.5, replicate_physics=True)
    observations: CameraObservationsCfg = CameraObservationsCfg()
    events: CameraEventsCfg = CameraEventsCfg()


def with_masks(cfg):
    """The task's scene labelled (jaws, tiles, mat, the rest of the arm, the LeKiwi) and the wrist camera asked for a
    semantic mask beside its picture: `cam.data.output["semantic_segmentation"]`, ids, with `mask_codes` to read
    them. Labels don't change the picture."""
    s = cfg.scene
    s.robot = s.robot.replace(spawn=s.robot.spawn.replace(semantic_tags=[("class", MASK_ARM)]))
    s.table = s.table.replace(spawn=s.table.spawn.replace(semantic_tags=[("class", MASK_MAT)]))
    s.lekiwi = s.lekiwi.replace(spawn=s.lekiwi.spawn.replace(semantic_tags=[("class", MASK_BASE)]))
    for k in range(mdp.N_TILES):
        t = getattr(s, f"tile_{k}")
        setattr(s, f"tile_{k}", t.replace(spawn=t.spawn.replace(semantic_tags=[("class", MASK_TILE)])))
    s.wrist_camera.data_types = ["rgb", "semantic_segmentation"]
    s.wrist_camera.renderer_cfg.colorize_semantic_segmentation = False
    return cfg


LIGHT_TURNS_S = (3.0, 6.0)                  # about an episode: the light is every copy's, so it can't turn at each one's reset


def with_look(cfg, look="train"):
    """The student's picture with its look made again (camera.relit_wrist_rgb): the mat's print and the light."""
    with_masks(cfg)
    cfg.scene.wrist_camera.data_types = ["rgb", "rgb_hdr", "albedo", "normals", "distance_to_camera",
                                         "semantic_segmentation"]
    cfg.observations.wrist_rgb.image.func = camera.relit_wrist_rgb
    cfg.observations.wrist_rgb.image.params["look"] = look
    if look == "train":
        cfg.events.turn_light = EventTerm(func=camera.turn_light, mode="interval", is_global_time=True,
                                          interval_range_s=LIGHT_TURNS_S,
                                          params={"azimuth_deg": (0.0, 360.0), "elevation_deg": (25.0, 75.0)})
    return cfg


@configclass
class PickupCameraLooksEnvCfg(PickupCameraEnvCfg):
    """The student's task under training's random looks (look.py)."""

    def __post_init__(self):
        super().__post_init__()
        with_look(self)


def nominal_camera(cfg):
    """The camera at the fit's place with the fit's lens, nothing of either drawn: for checking the picture's geometry."""
    cfg.events.camera_mount.params.update(position_m=0.0, rotation_rad=0.0)
    cfg.observations.wrist_rgb.image.params.update(focal_scale_range=(1.0, 1.0), principal_point_pixels=0.0,
                                                   radial_distortion_range=(camera.K1, camera.K1))
    return cfg


def mask_codes(id_to_labels):
    """{segmentation id: MASK_CODES' code} from the camera's idToLabels (each id's labels, e.g. {"class": "jaw"})."""
    codes = {}
    for k, labels in id_to_labels.items():
        text = json.dumps(labels) if not isinstance(labels, str) else labels
        hits = [c for name, c in MASK_CODES.items() if f'"{name}"' in text or text == name]
        codes[int(k)] = hits[0] if len(hits) == 1 else 0
    return codes
