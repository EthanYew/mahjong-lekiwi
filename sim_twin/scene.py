"""The twin's scene in Isaac Lab: the SO-101 on the LeKiwi, the standard mat, and face-down tiles at even-hand14's spots.

Runs in Isaac Lab's venv, from the repo root, with the assets built first (sim_twin/README.md):

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --overview out/overview.png
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --drop-test
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --fk-check
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --wrist-jobs OUT/jobs.json --renderer ovrtx

--overview renders the scene from the RealSense's pose (assets/T_cam_to_base.npy), to set beside a real
overview_before.jpg. --drop-test drops every tile from 20 mm and reports how it settles (step 1's gate).
--fk-check sets the arm to a few poses and compares Isaac's gripper link with mahjong.kinematics (the joint mapping).
--jaw-probe and --replay are step 4 (sim_twin/replay.py writes their jobs): where the jaws hold a squeezed tile, and
real attempts replayed along their measured joints, the tiles' moves written to replay_results.jsonl beside the jobs.
--serve is step 5: the twin for `bench.py --sim --twin LAYOUT` (mahjong/isaac_twin.py is the other end), until Ctrl-C.
--wrist-jobs renders the wrist camera for each job (sim_twin/wrist_sheet.py writes them: a bench attempt's joints and
scanned tiles) to <name>_sim.png beside the jobs file. The camera is posed from the joints by sim_twin/wrist_camera.py
each frame and its pinhole render is distorted to the real lens. With a layout whose camera has `own_jaws` it rides the
simulated gripper and the sim's jaws are in the frame; otherwise they're hidden and the real hover jaws pasted on.

Don't run it while the arm runs on this machine: Isaac slowed the bench's loop to 13-17 Hz on 2026-11-27.
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--overview", type=Path, help="render the RealSense's view to this PNG")
parser.add_argument("--drop-test", action="store_true", help="drop each tile from 20 mm and report how it settles")
parser.add_argument("--fk-check", action="store_true", help="compare the arm's gripper link with mahjong.kinematics")
parser.add_argument("--backend", default="newton", choices=["newton", "physx"],
                    help="newton (MJWarp) runs in IsaacLabTutorial's venv as it is; physx needs Isaac Sim or ovphysx")
parser.add_argument("--renderer", default="newton", choices=["newton", "ovrtx", "rtx"],
                    help="newton draws flat colours only (no mat texture); ovrtx and rtx draw textures but need the "
                         "ovrtx extra or Isaac Sim")
parser.add_argument("--wrist-jobs", type=Path, help="render the wrist camera for each job in this JSON file")
parser.add_argument("--layout", type=Path, help="with --wrist-jobs: render as the twin with this layout would (its camera "
                    "and table; sim_twin/probe.py jobs writes such jobs)")
parser.add_argument("--jaw-probe", type=Path, help="find where the jaws hold a squeezed tile (writes assets/jaw_centre.json)")
parser.add_argument("--replay", type=Path, help="replay the attempts in this replay_jobs.json (sim_twin/replay.py)")
parser.add_argument("--only", help="with --replay: these attempts only (comma-separated prefixes, e.g. 003,010)")
parser.add_argument("--serve", type=Path, help="serve the twin for bench.py --sim --twin, with this layout (sim_twin/twin.py)")
parser.add_argument("--port", type=int, default=6011, help="with --serve: the local port (mahjong/isaac_twin.py's ADDRESS)")
parser.add_argument("--mat", default="standard", choices=["standard", "plain"],
                    help="the standard mat (stripes lined up by fit_mat.py) or plain dark ground")
parser.add_argument("--light", type=float, default=1.0,
                    help="scale the lights by this (the wrist frames rendered at 1.0 are ~1.7x as bright as the real ones)")
parser.add_argument("--lighting", type=Path, help="a session's light (JSON, scene.lights) in place of the ceiling and "
                    "dome; --light is then ignored")
parser.add_argument("--base", type=Path, help="the LeKiwi's front as the wrist camera sees it (sim_twin/fit_base.py's base.json)")
parser.add_argument("--pose", default="rest", choices=["rest", "raised_rest"], help="the arm's pose for --overview")
add_launcher_args(parser)
args_cli = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402
from isaaclab_assets.robots import so101  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg  # noqa: E402
from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from mahjong import config, kinematics  # noqa: E402
from sim_twin import spec, wrist_camera  # noqa: E402

ASSETS = REPO / "sim_twin" / "assets"
JOINTS = list(config.JOINTS)
# lerobot gripper percent -> the asset's gripper radians: IsaacLabTutorial's example joint map, not yet checked on the
# arm (its "verified" is false). The arm joints are lerobot degrees = URDF degrees, as mahjong.kinematics assumes.
GRIPPER_RAD_PER_PCT, GRIPPER_RAD_AT_0 = 0.022232809548481614, -0.21826654582754615
# The asset's joint limits in radians: the arm joints as mahjong.kinematics has them (the same so101_new_calib model,
# and what the asset reports), wrist roll and gripper from IsaacLabTutorial's joint map. The real arm rests on its
# stops, past the shoulder_lift and elbow_flex limits (as in mahjong/motion_watch.py), so a starting pose is clamped.
ASSET_LIMITS_RAD = {**{j: tuple(math.radians(v) for v in lim) for j, lim in kinematics.JOINT_LIMITS_DEG.items()},
                    "wrist_roll": (-2.6879992, 2.7853589), "gripper": (-0.19603372, 1.98278165)}
REALSENSE_K = [608.0, 0.0, 424.0, 0.0, 608.0, 240.0, 0.0, 0.0, 1.0]   # approximate: D435 colour at 848x480


# The asset's root frame is the URDF base turned -90 degrees about z (fk check, 2026-12-03; IsaacLabTutorial spawns it
# with +90 for the same reason), so it is spawned turned +90 to put mahjong.kinematics' base frame where spec says.
ASSET_YAW_TO_URDF = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


# And its root sits this far from the URDF base's origin, in the base frame (fk check, 2026-12-03: the same offset at
# every pose tried, so it is the root, not a link). The asset is spawned shifted back by it.
ASSET_ROOT_OFFSET_BASE = np.array([-0.0157, 0.0210, 0.0326])


def asset_position():
    return tuple((np.asarray(spec.base_position()) - spec.base_rotation() @ ASSET_ROOT_OFFSET_BASE).tolist())


def asset_quat_xyzw():
    return xyzw(spec.quat_wxyz(spec.base_rotation() @ ASSET_YAW_TO_URDF))


def lerobot_to_rad(pose):
    """A lerobot pose dict (degrees, gripper 0-100) as the asset's joint radians, in config.JOINTS order."""
    return [math.radians(pose[j]) if j != "gripper" else GRIPPER_RAD_AT_0 + GRIPPER_RAD_PER_PCT * pose[j]
            for j in JOINTS]


def rad_to_lerobot(rad):
    """The inverse of lerobot_to_rad: joint radians (config.JOINTS order) as a lerobot pose dict."""
    return {j: math.degrees(v) if j != "gripper" else (v - GRIPPER_RAD_AT_0) / GRIPPER_RAD_PER_PCT
            for j, v in zip(JOINTS, rad, strict=True)}


# Replays follow the measured joints, which already hold the real arm's sag, so the arm's drives are made stiff enough
# to land on them (the asset's measured servos, stiffness ~48 Nm/rad capped at 3.35 Nm, would sag a second time). The
# gripper keeps the asset's servo: its squeeze on a tile is what holds it.
STIFF_ARM = ImplicitActuatorCfg(joint_names_expr=list(config.ARM_JOINTS), stiffness=400.0, damping=40.0,
                                joint_effort_limit=50.0, joint_velocity_limit=10.0)
GRIPPER_ASSET = ImplicitActuatorCfg(joint_names_expr=["gripper"], stiffness=None, damping=None)
# The twin (--serve): as stiff, but no stronger than the real servos (the asset's measured cap). At 50 Nm the arm shoved
# tiles it met 6-42 mm where a real servo stalls, and pressing a held tile into the mat made the physics diverge (all NaN,
# 2026-12-04). Gravity needs ~1 Nm, so it still tracks to a fraction of a degree.
TWIN_ARM = STIFF_ARM.replace(joint_effort_limit=3.35)


def clamped(rad, margin=0.03):
    """Joint radians (config.JOINTS order) held inside the asset's limits, less a margin."""
    out = []
    for joint, value in zip(JOINTS, rad, strict=True):
        lo, hi = ASSET_LIMITS_RAD[joint]
        out.append(min(max(value, lo + margin), hi - margin))
    return out


def xyzw(wxyz):
    w, x, y, z = wxyz
    return (x, y, z, w)


def yaw_xyzw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def realsense_pose_world():
    """The RealSense's optical frame (OpenCV: +z forward) in the world."""
    T = np.load(REPO / "assets" / "T_cam_to_base.npy")
    if not T.any():
        T = np.load(config.T_CAM_TO_BASE)
    position = spec.base_to_world(T[:3, 3])
    rotation = spec.base_rotation() @ T[:3, :3]
    return tuple(position.tolist()), xyzw(spec.quat_wxyz(rotation))


def lights(lighting):
    """(key, fill) light configs from a lighting description (a session's light; see --lighting):
    {"key": {"azimuth_deg", "elevation_deg", "intensity", "angle_deg"}, "fill": dome intensity}. The key is a distant
    light (sun through a window, or a small lamp far enough away), shining from that azimuth (world, from +x toward +y)
    and elevation; `angle_deg` is its apparent size, which sets how soft the shadows are."""
    k = lighting["key"]
    az, el = np.radians(k["azimuth_deg"]), np.radians(k["elevation_deg"])
    towards = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])     # the way the light travels
    rot = xyzw(spec.quat_wxyz(spec._rotation_between(np.array([0.0, 0.0, -1.0]), towards)))
    key = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Ceiling",
                       spawn=sim_utils.DistantLightCfg(intensity=k["intensity"], angle=k.get("angle_deg", 1.0),
                                                       color=tuple(k.get("colour", (1.0, 1.0, 1.0)))),
                       init_state=AssetBaseCfg.InitialStateCfg(rot=rot))
    fill = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Dome", spawn=sim_utils.DomeLightCfg(intensity=lighting["fill"]))
    return key, fill


def base_parts(base):
    """{name: drawn part} of the LeKiwi's front (base frame numbers from fit_base.py): a black body and two grey wheels."""
    table = spec.table_z(base["cx"], base["cy"])
    height = base["top"] - table
    parts = {"base_body": AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BaseBody",
        spawn=sim_utils.CylinderCfg(radius=base["body_r"], height=height, axis="Z",
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.02, 0.02, 0.02), roughness=0.6)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(spec.base_to_world([base["cx"], base["cy"], table + height / 2]).tolist())))}
    for k, side in enumerate((-1, 1)):
        th = math.radians(side * base["wheel_angle_deg"])
        axle = np.array([math.cos(th), math.sin(th), 0.0])
        centre = [base["cx"] + base["rho"] * axle[0], base["cy"] + base["rho"] * axle[1], table + base["wheel_r"]]
        rot = xyzw(spec.quat_wxyz(spec.base_rotation() @ spec._rotation_between(np.array([0.0, 0.0, 1.0]), axle)))
        parts[f"base_wheel_{k}"] = AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/BaseWheel{k}",
            spawn=sim_utils.CylinderCfg(radius=base["wheel_r"], height=base["wheel_w"], axis="Z",
                                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.12, 0.13), roughness=0.7)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(spec.base_to_world(centre).tolist()), rot=rot))
    return parts


def scene_cfg(drop_height=0.0, pose=None, physics="newton", stiff_arm=False, arm=STIFF_ARM, light=1.0, mat_kind="standard",
              mat_shift=(0.0, 0.0, 0.0), lighting=None, base=None):
    """mat_shift: the layout's tile_shift_m (base frame), the mat moved with its tiles across the table (its height is
    already in the table plane, which places the arm; the mat stays on the table's top). lighting: a session's light in
    place of the default ceiling and dome (`lights`). base: the LeKiwi's dark body and front wheels (fit_base.py), which
    the wrist camera sees at the near row; drawing only, the collision cylinder is as it was."""
    s = spec.scene_spec()
    mat_pos = (*(spec.base_rotation() @ np.asarray(mat_shift, float))[:2].tolist(), 0.0)

    @configclass
    class TwinSceneCfg(InteractiveSceneCfg):
        table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(
                size=(1.2, 1.0, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=spec.TILE_FRICTION,
                                                                dynamic_friction=spec.TILE_FRICTION),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.3, 0.25))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.15, 0.0, -0.02)))
        mat = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Mat", init_state=AssetBaseCfg.InitialStateCfg(pos=mat_pos),
                           spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS / ("mat_plain.usda" if mat_kind == "plain" else "mat.usda"))))
        lekiwi = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/LeKiwi",
            spawn=sim_utils.CylinderCfg(
                radius=s["lekiwi_radius_m"], height=s["base_pos"][2], axis="Z",
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.85, 0.85))),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(*spec.base_to_world([*s["lekiwi_centre_xy"], 0.0])[:2], s["base_pos"][2] / 2)))
        robot = so101.SO101_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=so101.SO101_CFG.spawn.replace(variants={"Robot": "robot", "Sensor": "sensors",
                                                         "Physics": "physx" if physics == "physx" else "physics"}),
            init_state=so101.SO101_CFG.init_state.replace(
                pos=asset_position(), rot=asset_quat_xyzw(),
                joint_pos=dict(zip(JOINTS, clamped(lerobot_to_rad(pose or config.REST_POSE)), strict=True))),
            **({"actuators": {"arm": arm, "gripper": GRIPPER_ASSET}} if stiff_arm else {}))
        ceiling = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Ceiling",
                               spawn=sim_utils.DiskLightCfg(intensity=60000.0 * light, radius=0.3, color=(1.0, 0.95, 0.85)),
                               init_state=AssetBaseCfg.InitialStateCfg(pos=(0.3, 0.0, 1.6)))
        dome = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Dome", spawn=sim_utils.DomeLightCfg(intensity=500.0 * light))

    cfg = TwinSceneCfg(num_envs=1, env_spacing=2.0)
    if lighting:
        cfg.ceiling, cfg.dome = lights(lighting)
    if base:
        for name, part in base_parts(base).items():
            setattr(cfg, name, part)
    tile_usd = str(ASSETS / "tile_face_down.usda")
    for spot in s["spots"]:
        x, y, z = spot["world_pos"]
        setattr(cfg, f"tile_{spot['id']}", RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Tile_{spot['id']}",
            spawn=sim_utils.UsdFileCfg(usd_path=tile_usd),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, z + drop_height), rot=yaw_xyzw(spot["world_yaw"]))))
    return cfg


def physics_cfg(name):
    """The physics backend. Newton's settings are IsaacLabTutorial's for its SO-101 grasping task."""
    if name == "physx":
        return PhysxCfg(bounce_threshold_velocity=0.01)
    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(solver="newton", integrator="implicitfast", njmax=300, nconmax=200, cone="pyramidal",
                                   impratio=10.0, update_data_interval=2, iterations=50, ls_iterations=50,
                                   use_mujoco_contacts=False, ccd_iterations=35),
        collision_cfg=NewtonCollisionPipelineCfg(), num_substeps=2, debug_mode=False)


def renderer_cfg(name):
    if name == "ovrtx":
        from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXRendererCfg
        return OVRTXRendererCfg()
    if name == "rtx":
        from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg
        return IsaacRtxRendererCfg()
    from isaaclab_newton.renderers.newton_warp_renderer_cfg import NewtonWarpRendererCfg
    return NewtonWarpRendererCfg()


def overview_camera_cfg(renderer="newton"):
    pos, rot = realsense_pose_world()
    w, h = config.REALSENSE_RESOLUTION
    return CameraCfg(prim_path="/World/envs/env_0/Overview", width=w, height=h, data_types=["rgb"],
                     spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(REALSENSE_K, w, h, clipping_range=(0.05, 5.0)),
                     offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="ros"),
                     renderer_cfg=renderer_cfg(renderer))


def wrist_camera_cfg(lens, renderer="newton"):
    """A pinhole camera the size of `lens`'s render (wider than the real frame, to cover its distortion)."""
    return CameraCfg(prim_path="/World/envs/env_0/Wrist", width=lens.width, height=lens.height, data_types=["rgb"],
                     spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(lens.K_render.flatten().tolist(), lens.width,
                                                                           lens.height, clipping_range=(0.005, 3.0)),
                     renderer_cfg=renderer_cfg(renderer))


def place_wrist_camera(camera, q, model, frame=None):
    """Pose the wrist camera for lerobot joints q (its OpenCV frame, from wrist_camera.pose_base, into the world).
    frame: a 4x4 from the frame the model was fitted in (the RealSense's tiles) to the scene's, if they differ."""
    T = wrist_camera.pose_base(q, model)
    if frame is not None:
        T = frame @ T
    pos = spec.base_to_world(T[:3, 3]).tolist()
    quat = list(xyzw(spec.quat_wxyz(spec.base_rotation() @ T[:3, :3])))
    camera.set_world_poses(torch.tensor([pos], dtype=torch.float32), torch.tensor([quat], dtype=torch.float32),
                           convention="ros")


def tile_names(scene):
    return sorted(n for n in scene.keys() if n.startswith("tile_"))


def place_tile(scene, name, laid=None, k=0):
    """One tile at base-frame laid = (x, y, yaw_deg) on the table, still; None parks it out of sight."""
    if laid is not None:
        x, y, yaw = laid
        pos = spec.base_to_world([x, y, spec.table_z(x, y)]) + np.array([0.0, 0.0, spec.TILE_SIZE_M[2] / 2])
        quat = yaw_xyzw(spec._yaw_world(yaw))
    else:
        pos, quat = np.array([3.0 + 0.1 * k, 3.0, spec.TILE_SIZE_M[2] / 2]), (0.0, 0.0, 0.0, 1.0)
    _write_tile(scene[name], pos, quat)


def pin_tile(scene, name, pos_base, R_base):
    """One tile still at any pose given in the base frame (centre, rotation), the table or not."""
    quat = xyzw(spec.quat_wxyz(spec.base_rotation() @ np.asarray(R_base, float)))
    _write_tile(scene[name], spec.base_to_world(pos_base), quat)


def _write_tile(tile, pos, quat):
    dev = _torch(tile.data.root_pos_w).device
    tile.write_root_pose_to_sim_index(root_pose=torch.tensor([[*pos, *quat]], dtype=torch.float32, device=dev))
    tile.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), dtype=torch.float32, device=dev))


def place_tiles(scene, tiles):
    """Tiles at base-frame (x, y, yaw_deg) on the table; the spare ones parked out of sight."""
    for k, name in enumerate(tile_names(scene)):
        place_tile(scene, name, tiles[k] if k < len(tiles) else None, k)


def hide_gripper():
    """Hide the gripper and moving jaw: the wrist frames get the real jaws pasted instead (wrist_camera.paste_jaws).
    The model's camera isn't where it really sits on the gripper, so the simulated jaws show in the wrong place."""
    from pxr import UsdGeom
    stage = sim_utils.get_current_stage()
    hidden = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path.startswith("/World/envs/env_0/Robot/") and prim.GetName() in ("gripper", "moving_jaw_so101_v1"):
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden.append(path)
    print(f"hidden from view: {hidden}")


# The real jaws' median RGB ran from 41, 140, 137 (white sheet) to 128, 239, 238 (black), 81, 189, 195 over the mat:
# the camera's auto exposure. This is about as bright as the material goes, the real ones' darker end.
JAW_COLOUR = (0.20, 0.90, 0.95)


def dress_gripper():
    """For a camera that sees the sim's own jaws: the printed parts teal, as the arm's jaws are, and the asset's camera
    model (not where this arm's camera is) hidden. Before the renderer starts, as hide_gripper. The asset colours every
    printed part through one material, so its colour is what changes; binding another to the jaw parts didn't take."""
    from pxr import Gf, UsdGeom, UsdShade
    stage = sim_utils.get_current_stage()
    path = "/World/envs/env_0/Robot/Looks/material_a_d_printed/Shader"
    while (prim := stage.GetPrimAtPath(path)) and prim.IsInstanceProxy():   # an instance can't be edited from inside
        outer = prim
        while outer.IsInstanceProxy():
            outer = outer.GetParent()
        outer.SetInstanceable(False)
    shader = UsdShade.Shader.Get(stage, path)
    mount = stage.GetPrimAtPath("/World/envs/env_0/Robot/gripper/visuals/camera_mount")
    if not shader or not mount:
        raise RuntimeError("the asset's printed material or camera mount isn't where expected")
    shader.GetInput("diffuse_color_constant").Set(Gf.Vec3f(*JAW_COLOUR))
    jaw = stage.GetPrimAtPath("/World/envs/env_0/Robot/moving_jaw_so101_v1/visuals")
    if not jaw:
        raise RuntimeError("the asset's moving jaw isn't where expected")
    jaw.SetInstanceable(False)
    UsdGeom.Xformable(jaw).AddRotateZOp(opSuffix="drawnTrim").Set(JAW_DRAWN_TRIM_DEG)
    UsdGeom.Imageable(mount).MakeInvisible()
    print(f"printed parts coloured {JAW_COLOUR}; hidden from view: {mount.GetPath()}")


# The asset's gripper link is turned this far about the wrist roll's axis from mahjong.kinematics' (--fk-check,
# 2026-12-10: the same at every pose). Unnoticed while the jaws were pasted; seen by its own jaws the camera has it.
ASSET_ROLL_DEG = 2.8


# The moving jaw as drawn, turned this far closed at its hinge: the sim's joint at a given reading (which the physics'
# grip is calibrated on, gripper_shift_pct) is 0.9 degrees more open than the real jaw (fit_jaw_camera.py), 6-9 px.
# Drawing only: the colliders and the joint are as they were.
JAW_DRAWN_TRIM_DEG = -0.9


def for_own_jaws(layout):
    """The layout with the sim's wrist roll set back by the asset's turn, so its jaws and links are the model's."""
    return {**layout, "arm_offsets_deg": {**layout["arm_offsets_deg"], "wrist_roll": -ASSET_ROLL_DEG}}


def jaw_layer_for(model):
    """The real hover jaws to paste (BGRA), or None for a camera that sees the sim's own."""
    if model["own_jaws"]:
        return None
    from PIL import Image
    return np.array(Image.open(ASSETS / "jaw_layer_hover.png"))[..., [2, 1, 0, 3]]    # PIL reads RGBA; the layer is BGRA


def sim_readings(scene, layout):
    """The sim arm's joints as the bench reads them: the layout's offsets and gripper shift taken off."""
    shift = layout["gripper_shift_pct"]
    return {j: v - layout["arm_offsets_deg"].get(j, 0.0) - (shift if j == "gripper" else 0.0)
            for j, v in joints_now(scene).items()}


def arm_as_measured(q, layout):
    """Lerobot readings as the sim's joints: the arm check's offsets and the gripper's shift of a twin layout added."""
    return {j: v + layout["arm_offsets_deg"].get(j, 0.0) + (layout["gripper_shift_pct"] if j == "gripper" else 0.0)
            for j, v in q.items()}


def camera_frame(layout):
    """The 4x4 from the frame wrist_camera.json's model was fitted in to the scene's; None for a layout with its own
    camera (fitted in the scene's)."""
    if "wrist_camera" in layout:
        return None
    m = layout["realsense_to_sim"]
    frame = np.eye(4)
    frame[:2, :2], frame[:2, 3], frame[2, 3] = m["R"], m["t"], m["dz"]
    return frame


def render_wrist_jobs(sim, scene, camera, lens, model, jobs_path, layout=None):
    """Each job's wrist frame, through the real lens with its jaws, as <name>_sim.png beside the jobs file."""
    from PIL import Image
    layer = jaw_layer_for(model)
    dt = sim.get_physics_dt()
    if layout:
        widen_arm_limits(scene)
    for job in json.loads(Path(jobs_path).read_text()):
        if layout:          # as serve() would: the arm as measured, the camera in the scene's frame
            hold_pose(scene, arm_as_measured(job["q"], layout), replay_target)
        else:
            hold_pose(scene, job["q"])
        place_tiles(scene, job["tiles"])
        held = job.get("held")      # a tile in the jaws (paired.py), where physics would shove it or let it fall
        for _ in range(10):         # settle the drives and let the renderer converge
            scene.write_data_to_sim()
            sim.step()
            if held:                # after the step, so the picture has it where it was put, not where the jaws pushed it
                pin_tile(scene, tile_names(scene)[held["tile"]], held["pos"], held["R"])
                sim.forward()
            scene.update(dt)
            # a camera that sees the sim's jaws follows the sim's joints, so a drive's small lag can't part the two
            q = sim_readings(scene, layout) if model["own_jaws"] else job["q"]
            place_wrist_camera(camera, q, model, camera_frame(layout) if layout else None)
            camera.update(dt)
        rgb = _torch(camera.data.output["rgb"])[0, ..., :3].cpu().numpy().astype(np.uint8)
        out = Path(jobs_path).parent / f"{job['name']}_sim.png"
        frame = lens.distort(rgb)
        Image.fromarray(frame if layer is None else lens.paste_jaws(frame, layer)).save(out)
        print(f"wrote {out}")


def _torch(value):
    return value.torch if hasattr(value, "torch") else value


def drop_test(sim, scene):
    """Step 1's gate: every tile, dropped from 20 mm, lands flat and is still within 1 s."""
    dt = sim.get_physics_dt()
    tiles = {name[5:]: scene[name] for name in scene.keys() if name.startswith("tile_")}
    start_z = {sid: float(_torch(t.data.root_pos_w)[0, 2]) for sid, t in tiles.items()}
    peak_speed = dict.fromkeys(tiles, 0.0)
    for _ in range(int(1.0 / dt)):
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)
        for sid, t in tiles.items():
            peak_speed[sid] = max(peak_speed[sid], float(np.linalg.norm(_torch(t.data.root_lin_vel_w)[0].cpu().numpy())))
    # A real 20 mm drop starts with the bottom 20 mm up and reaches ~0.63 m/s; anything less didn't fall.
    fell = all(start_z[s] - spec.TILE_SIZE_M[2] / 2 > 0.015 and peak_speed[s] > 0.4 for s in tiles)
    print(f"start heights {min(start_z.values()) * 1000:.1f}-{max(start_z.values()) * 1000:.1f} mm (centre), "
          f"peak speeds {min(peak_speed.values()):.2f}-{max(peak_speed.values()):.2f} m/s: "
          f"{'fell' if fell else 'DID NOT FALL'}")
    rows, ok = [], fell
    for sid, tile in tiles.items():
        pos = _torch(tile.data.root_pos_w)[0].cpu().numpy()
        quat = _torch(tile.data.root_quat_w)[0].cpu().numpy()       # x, y, z, w
        speed = float(np.linalg.norm(_torch(tile.data.root_lin_vel_w)[0].cpu().numpy()))
        x, y, z, w = quat
        up_z = 1 - 2 * (x * x + y * y)                              # the tile's +z axis, its world z component
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up_z))))
        height_err_mm = (pos[2] - spec.TILE_SIZE_M[2] / 2) * 1000
        flat = tilt < 1.0 and abs(height_err_mm) < 1.0 and speed < 0.001
        ok &= flat
        rows.append({"spot": sid, "tilt_deg": round(float(tilt), 3), "height_err_mm": round(float(height_err_mm), 2),
                     "speed_mm_s": round(speed * 1000, 3), "flat_and_still": bool(flat)})
    for row in rows:
        print(json.dumps(row))
    print(f"drop test: {'PASS' if ok else 'FAIL'} ({sum(r['flat_and_still'] for r in rows)}/{len(rows)} flat and still "
          f"1 s after a 20 mm drop)")
    return ok


def fk_check(sim, scene):
    """Set the arm to a few poses; compare Isaac's gripper link origin with mahjong.kinematics' wrist_roll frame."""
    robot = scene["robot"]
    names = list(robot.body_names)
    link = next((n for n in names if n.startswith("gripper")), None)
    print(f"bodies: {names}; comparing '{link}'")
    order = [robot.joint_names.index(j) for j in JOINTS]
    poses = [{**config.RAISED_REST, "gripper": 20.0},
             {"shoulder_pan": 10.0, "shoulder_lift": 20.0, "elbow_flex": -30.0, "wrist_flex": 70.0, "wrist_roll": 45.0,
              "gripper": 20.0},
             {"shoulder_pan": -25.0, "shoulder_lift": 40.0, "elbow_flex": -10.0, "wrist_flex": 60.0, "wrist_roll": -80.0,
              "gripper": 20.0}]
    worst, relative = 0.0, []
    for pose in poses:
        q = torch.zeros_like(_torch(robot.data.joint_pos))
        q[0, order] = torch.tensor(lerobot_to_rad(pose), dtype=q.dtype, device=q.device)
        robot.write_joint_position_to_sim_index(position=q)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        sim.step(render=False)
        scene.update(sim.get_physics_dt())
        isaac = _torch(robot.data.body_pos_w)[0, names.index(link)].cpu().numpy()
        T = np.eye(4)
        for joint in config.ARM_JOINTS:
            T = T @ kinematics.joint_frame(joint, pose[joint])
        ours = spec.base_to_world(T[:3, 3])
        err = float(np.linalg.norm(isaac - ours)) * 1000
        qx, qy, qz, qw = _torch(robot.data.body_quat_w)[0, names.index(link)].cpu().numpy()
        isaac_R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        relative.append((spec.base_rotation() @ T[:3, :3]).T @ isaac_R)
        residual = spec.base_rotation().T @ (isaac - ours)
        print(f"    residual in the base frame: {np.round(residual * 1000, 2)} mm")
        worst = max(worst, err)
        print(f"  {json.dumps({j: pose[j] for j in config.ARM_JOINTS})}: Isaac {np.round(isaac, 4)} vs kinematics "
              f"{np.round(ours, 4)}: {err:.2f} mm")
    # The link's own axes may differ from the URDF frame's by a fixed rotation; what matters is that it's the same in
    # every pose (else a joint turns the wrong way or about the wrong axis).
    spread = max(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(relative[0].T @ r) - 1) / 2)))) for r in relative)
    from scipy.spatial.transform import Rotation
    rv = Rotation.from_matrix(relative[0]).as_rotvec()
    print(f"Isaac's gripper link against the URDF's gripper_link: turned {math.degrees(np.linalg.norm(rv)):.1f} deg about "
          f"{np.round(rv / max(np.linalg.norm(rv), 1e-9), 3)} (its own axes; z is the wrist roll's)")
    ok = worst < 1.0 and spread < 0.5
    print(f"fk check: worst {worst:.2f} mm, link axes vary {spread:.2f} deg between poses "
          f"({'PASS' if ok else 'FAIL'}: under 1 mm and 0.5 deg)")
    return ok


def replay_target(pose):
    """A replay's drive targets: the arm joints as recorded (their limits are widened for replays, widen_arm_limits),
    the gripper inside the asset's."""
    rad = lerobot_to_rad(pose)
    return [*rad[:-1], clamped(rad)[-1]]


def widen_arm_limits(scene, by_deg=15.0):
    """The real arm goes a little past the asset's joint limits (wrist flex by 1.4 degrees at S13, 2026-11-29), which
    held the replayed arm off its recorded pose by 3 degrees."""
    robot = scene["robot"]
    limits = _torch(robot.data.joint_pos_limits).clone()
    arm = [robot.joint_names.index(j) for j in config.ARM_JOINTS]
    limits[0, arm, 0] -= math.radians(by_deg)
    limits[0, arm, 1] += math.radians(by_deg)
    robot.write_joint_position_limit_to_sim_index(limits=limits)


def hold_pose(scene, pose, to_rad=None):
    """Put the arm at a lerobot pose and keep its drives there (their targets otherwise start at zero: arm straight)."""
    robot = scene["robot"]
    order = [robot.joint_names.index(j) for j in JOINTS]
    q = torch.zeros_like(_torch(robot.data.joint_pos))
    q[0, order] = torch.tensor((to_rad or (lambda p: clamped(lerobot_to_rad(p))))(pose), dtype=q.dtype, device=q.device)
    robot.write_joint_position_to_sim_index(position=q)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
    robot.set_joint_position_target_index(target=q)


def world_to_base(p):
    return spec.base_rotation().T @ (np.asarray(p, float) - spec.base_position())


def tile_states(scene):
    """[(position in the base frame, rotation matrix in the world)] of every tile, in place_tiles' order."""
    out = []
    for name in sorted(n for n in scene.keys() if n.startswith("tile_")):
        tile = scene[name]
        pos = _torch(tile.data.root_pos_w)[0].cpu().numpy()
        x, y, z, w = _torch(tile.data.root_quat_w)[0].cpu().numpy()
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        out.append((world_to_base(pos), R))
    return out


def _turned_deg(R0, R1):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R0.T @ R1) - 1) / 2))))


def drive(sim, scene, q_rad, steps, previous=None):
    """Drive to targets q_rad (config.JOINTS order) for `steps` physics steps. With `previous` (the last targets), the
    arm's targets move there evenly over the steps with their velocity as a target too: with position alone the damping
    makes a moving arm trail its target by ~0.1 s, 1.4-3 degrees on the recorded motion (2026-12-03)."""
    robot = scene["robot"]
    order = [robot.joint_names.index(j) for j in JOINTS]
    dt = sim.get_physics_dt()
    target = _torch(robot.data.joint_pos).clone()
    end = np.asarray(q_rad, float)
    begin = end if previous is None else np.asarray(previous, float)
    velocity = torch.zeros_like(target)
    rate = (end - begin) / (steps * dt)
    rate[JOINTS.index("gripper")] = 0.0                # the gripper keeps the asset's servo as it is
    velocity[0, order] = torch.tensor(rate, dtype=target.dtype, device=target.device)
    robot.set_joint_velocity_target_index(target=velocity)
    for k in range(steps):
        now = begin + (end - begin) * (k + 1) / steps
        now[JOINTS.index("gripper")] = end[JOINTS.index("gripper")]
        target[0, order] = torch.tensor(now, dtype=target.dtype, device=target.device)
        robot.set_joint_position_target_index(target=target)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)


def joints_now(scene):
    """The sim arm's joints as a lerobot pose dict."""
    robot = scene["robot"]
    q = _torch(robot.data.joint_pos)[0].cpu().numpy()
    return rad_to_lerobot([float(q[robot.joint_names.index(j)]) for j in JOINTS])


PROBE_OPEN = 35.0       # the probe's opening, wider than any hover's so a tile fits between the jaws whatever the map


def resting_centre(xy):
    """Where an untouched tile laid at base (x, y) sits, its centre in the base frame (the base is pitched, so the
    centre isn't straight above the footprint in the base's axes)."""
    on_table = spec.base_to_world([xy[0], xy[1], spec.table_z(*xy)]) + np.array([0.0, 0.0, spec.TILE_SIZE_M[2] / 2])
    return world_to_base(on_table)


def jaw_probe(sim, scene, jobs_path):
    """Where the jaws hold a squeezed tile, in the tool frame (mahjong.kinematics.forward's). At each probe job's close
    (measured joints, jaws at their hover opening) a tile is laid at points around the fixed jaw's tip; starts that
    touch the arm before the close are dropped, and the jaws then close on the rest. A start between the jaws ends
    where the squeeze leaves it, whatever the start: that point is the grip point."""
    from sim_twin import replay
    steps_per_s = round(1 / sim.get_physics_dt())
    found, readings = [], []
    for job in json.loads(Path(jobs_path).read_text())["probe"]:
        q = job["q"]
        opened = {**q, "gripper": PROBE_OPEN}
        tip = kinematics.pincer_tip(q)
        hits = []
        for dx in np.arange(-0.030, 0.031, 0.004):
            for dy in np.arange(-0.030, 0.031, 0.004):
                hold_pose(scene, opened)
                laid = (tip[0] + dx, tip[1] + dy, job["yaw_deg"])
                place_tiles(scene, [laid])
                drive(sim, scene, clamped(lerobot_to_rad(opened)), steps_per_s // 4)
                start = tile_states(scene)[0][0]
                if np.linalg.norm(start - resting_centre(laid[:2])) > 0.001:
                    continue                    # the arm touched it before the close
                drive(sim, scene, clamped(lerobot_to_rad({**q, "gripper": 0.0})), steps_per_s)
                end = tile_states(scene)[0][0]
                now = joints_now(scene)
                if now["gripper"] > 3.0 and np.linalg.norm(end[:2] - start[:2]) > 0.0005:   # stalled on it, squeezed
                    hits.append((np.linalg.inv(replay.tool_pose(now)) @ np.r_[end, 1.0])[:3])
                    readings.append(now["gripper"])
        if hits:
            hits = np.array(hits)
            centre = np.median(hits, axis=0)
            spread = np.median(np.linalg.norm(hits - centre, axis=1)) * 1000
            print(f"{job['name']} {job['spot']}: {len(hits)} squeezed starts, grip point (tool frame) "
                  f"{np.round(centre * 1000, 1)} mm, median spread {spread:.1f} mm")
            found.append(centre)
        else:
            print(f"{job['name']} {job['spot']}: no start was squeezed")
    if not found:
        print("jaw probe: FAIL, no grip point")
        return False
    centre = np.median(found, axis=0)
    spread = max(np.linalg.norm(f - centre) for f in found) * 1000
    held = float(np.median(readings))
    print(f"the sim's gripper reads {held:.1f} on a squeezed tile (the real one: 8-11)")
    (ASSETS / "jaw_centre.json").write_text(json.dumps({
        "centre_tool_m": centre.tolist(), "between_poses_mm": round(float(spread), 1),
        "sim_gripper_reading_on_tile": round(held, 1),
        "pincer_tip_tool_m": kinematics.PINCER_TOOL_OFFSET.tolist(),
        "note": "where the sim's jaws hold a squeezed face-down tile, in mahjong.kinematics' tool frame "
                "(scene.py --jaw-probe)"}, indent=1))
    print(f"grip point {np.round(centre * 1000, 1)} mm in the tool frame (poses differ by up to {spread:.1f} mm); "
          f"wrote {ASSETS / 'jaw_centre.json'}")
    return True


def replay_jobs(sim, scene, jobs_path, only=None):
    """Each attempt along its measured joints at 30 Hz, the gripper on its real command, then held a second. Writes
    each attempt's tile moves to replay_results.jsonl beside the jobs file."""
    jobs = json.loads(Path(jobs_path).read_text())["replays"]
    if only:
        jobs = [j for j in jobs if any(j["name"].startswith(o) for o in only.split(","))]
    per_frame = round(1 / sim.get_physics_dt() / 30)
    out = Path(jobs_path).parent / "replay_results.jsonl"
    widen_arm_limits(scene)
    with open(out, "a" if only else "w") as f:
        for job in jobs:
            states = job["states"]
            first = dict(zip(JOINTS, states[0], strict=True))
            hold_pose(scene, first, replay_target)
            place_tiles(scene, [tuple(t) for t in job["tiles"]])
            drive(sim, scene, replay_target(first), 30)                    # the tiles settle, the arm at the hover
            start = tile_states(scene)[: len(job["tiles"])]
            first_touch = [None] * len(start)
            worst = (0.0, None, None)                                       # degrees off the recorded pose, joint, step
            previous = replay_target(first)
            for k, (row, grip) in enumerate(zip(states, job["gripper_command"], strict=True)):
                q = {**dict(zip(JOINTS, row, strict=True)), "gripper": grip}
                target = replay_target(q)
                drive(sim, scene, target, per_frame, previous)
                previous = target
                now = tile_states(scene)[: len(start)]
                for i, ((p0, _), (p1, _)) in enumerate(zip(start, now, strict=True)):
                    if first_touch[i] is None and np.linalg.norm(p1 - p0) > 0.0005:
                        first_touch[i] = k
                sim_q = joints_now(scene)
                worst = max(worst, *((abs(row[JOINTS.index(j)] - sim_q[j]), j, k) for j in config.ARM_JOINTS),
                            key=lambda w: w[0])
            drive(sim, scene, replay_target(q), 4 * 30)                    # held a second at the top
            end = tile_states(scene)[: len(start)]
            t = job["target"]
            neighbours = [{"index": i, "moved_mm": round(float(np.linalg.norm(end[i][0][:2] - start[i][0][:2]) * 1000), 2),
                           "turned_deg": round(_turned_deg(start[i][1], end[i][1]), 2), "first_step": first_touch[i]}
                          for i in range(len(start)) if i != t]
            result = {"name": job["name"], "spot": job["spot"],
                      "target_rise_mm": round(float((end[t][0][2] - start[t][0][2]) * 1000), 1),
                      "target_first_step": first_touch[t], "grasp_step": job["grasp_step"],
                      "gripper_reading_end": round(joints_now(scene)["gripper"], 1),
                      "tracking_deg_max": round(float(worst[0]), 2), "tracking_worst": [worst[1], worst[2]],
                      "neighbours": neighbours}
            f.write(json.dumps(result) + "\n")
            f.flush()
            touched = [n for n in neighbours if n["moved_mm"] >= 1.0 or n["turned_deg"] >= 1.0]
            print(f"{job['name']} {job['spot']}: target rose {result['target_rise_mm']} mm, touched {len(touched)} "
                  f"neighbour(s) (max {max((n['moved_mm'] for n in neighbours), default=0):.1f} mm); real "
                  f"{'clean' if job['real']['clean'] else job['real']['kinds']}; arm within {result['tracking_deg_max']} deg")
    print(f"wrote {out}")
    return True


def tile_report(scene, layout):
    """Every tile in layout order: base xy, yaw (degrees, near enough for flat tiles) and how far its centre is above
    where it sat at rest on its spot, along the base's z (a tile in the jaws is well above)."""
    out = []
    for (p, R), s in zip(tile_states(scene), layout["spots"]):
        Rb = spec.base_rotation().T @ R
        rest = resting_centre(s["true_xy"])
        out.append({"xy": [float(p[0]), float(p[1])], "yaw_deg": math.degrees(math.atan2(Rb[1, 0], Rb[0, 0])),
                    "above_rest_m": float(p[2] - rest[2] - (p[0] - rest[0]) * spec.TABLE_PLANE[1]
                                          - (p[1] - rest[1]) * spec.TABLE_PLANE[2])})
    return out


def wrist_frame(sim, camera, lens, model, layer, q, frame=None):
    """The wrist camera's 640x480 BGR frame for lerobot readings q, rendered where the scene is now."""
    dt = sim.get_physics_dt()
    place_wrist_camera(camera, q, model, frame)
    sim.render()
    camera.update(dt)
    rgb = _torch(camera.data.output["rgb"])[0, ..., :3].cpu().numpy().astype(np.uint8)
    out = lens.distort(rgb)
    return np.ascontiguousarray((out if layer is None else lens.paste_jaws(out, layer))[..., ::-1])


def serve(sim, scene, camera, lens, model, layout, port):
    """The twin for mahjong/isaac_twin.py: requests (op, arg) on a local socket, one client at a time, until Ctrl-C.
    The client speaks lerobot degrees as the real bus does: the arm check's offsets and the gripper's shift are added to
    every command and taken off every reading here, so the sim arm is the arm as measured and the bench sees its readings."""
    from multiprocessing.connection import Listener

    from mahjong import isaac_twin
    layer = jaw_layer_for(model)
    dt = sim.get_physics_dt()

    def to_sim(q):
        return arm_as_measured(q, layout)

    from sim_twin import servo as servo_model
    servo_params = layout.get("servo")         # round 2: the real servos' deadband (sim_twin/servo.py)
    tick = 1 / config.FPS

    def drive_target(goal):
        """Where the stiff sim arm is driven for a command. With the layout's servo model: where the real arm's reading
        would be (the model's state, advanced by `step`). Without (step 5's layouts): the command plus the real servos'
        sag, which moved at once with every small command and sagged a second time at a measured anchor."""
        if servo_params:
            return replay_target(to_sim({**state["servo"].reading, "gripper": goal["gripper"]}))
        sag = isaac_twin.sag_at(goal, layout)
        return replay_target({j: v + sag.get(j, 0.0) for j, v in to_sim(goal).items()})

    def readings():
        return sim_readings(scene, layout)

    widen_arm_limits(scene)
    state = {}
    frame = camera_frame(layout)    # wrist_camera.json's, fitted with tiles where the RealSense saw them: carried over

    def reset():
        state["goal"] = dict(config.REST_POSE)
        state["servo"] = servo_model.Servo(servo_params or {}, state["goal"])
        state["target"] = drive_target(state["goal"])
        hold_pose(scene, to_sim(state["goal"]), replay_target)
        place_tiles(scene, [(*s["true_xy"], s["yaw_deg"]) for s in layout["spots"]])
        drive(sim, scene, state["target"], 60)              # half a second: the tiles settle

    def handle(op, arg):
        if op == "reset":
            reset()
            return True
        if op == "read":
            return {"goal": dict(state["goal"]), "present": readings()}
        if op == "send":
            state["goal"] = {j: float(arg[j]) for j in JOINTS}
            return True
        if op == "step":
            ticks = max(1, round(float(arg) / tick)) if servo_params else 1
            for _ in range(ticks):          # the servo model moves a 30 Hz step at a time, the physics with it
                state["servo"].step(state["goal"])
                target = drive_target(state["goal"])
                drive(sim, scene, target, max(1, round(float(arg) / ticks / dt)), state["target"])
                state["target"] = target
            if not np.isfinite(_torch(scene["robot"].data.joint_pos).cpu().numpy()).all():
                state["diverged"] = True
            if state.get("diverged"):       # every answer after this would be NaN: stop the bench (restart the server)
                raise RuntimeError("the physics diverged (NaN): restart the server; this run's later attempts are void")
            return True
        if op == "render":
            return wrist_frame(sim, camera, lens, model, layer, readings(), frame)
        if op == "tiles":
            return tile_report(scene, layout)
        if op == "restore":         # these tiles back on their spots, still; the arm stays as it is (at rest)
            names = tile_names(scene)
            for i in arg:
                s = layout["spots"][i]
                place_tile(scene, names[i], (*s["true_xy"], s["yaw_deg"]))
            drive(sim, scene, state["target"], 30)          # a quarter second: they settle
            return True
        if op == "camera":          # for checks: the renderer's own intrinsics and pose against the lens model's
            return {"K_isaac": _torch(camera.data.intrinsic_matrices)[0].cpu().numpy().tolist(),
                    "K_render": lens.K_render.tolist(), "size": [lens.width, lens.height],
                    "pos_w": _torch(camera.data.pos_w)[0].cpu().numpy().tolist(),
                    "quat_w_ros": _torch(camera.data.quat_w_ros)[0].cpu().numpy().tolist()}
        raise ValueError(f"unknown request {op!r}")

    reset()
    with Listener(("127.0.0.1", port), authkey=isaac_twin.AUTHKEY) as listener:
        print(f"twin serving on 127.0.0.1:{port} ({layout['session']}'s layout, {len(layout['spots'])} tiles); Ctrl-C stops it",
              flush=True)
        while True:
            conn = listener.accept()
            print("bench connected", flush=True)
            with conn:
                while True:
                    try:
                        op, arg = conn.recv()
                    except EOFError:
                        print("bench disconnected", flush=True)
                        break
                    try:
                        conn.send(handle(op, arg))
                    except Exception as error:      # the bench sees it; the server keeps serving
                        conn.send({"error": f"{type(error).__name__}: {error}"})


def render_overview(sim, scene, camera, path, pose):
    dt = sim.get_physics_dt()
    hold_pose(scene, pose)
    for _ in range(30):         # let the renderer converge and the tiles settle
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)
        camera.update(dt)
    rgb = _torch(camera.data.output["rgb"])[0, ..., :3].cpu().numpy().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2
        cv2.imwrite(str(path), rgb[..., ::-1])
    except ImportError:
        from PIL import Image
        Image.fromarray(rgb).save(path)
    print(f"wrote {path} ({rgb.shape[1]}x{rgb.shape[0]})")


def main():
    if not (ASSETS / "tile_face_down.usda").exists():
        sys.exit("build the assets first: python -m sim_twin.make_mat PHOTO; ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.build_usd")
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 120, device=args_cli.device, physics=physics_cfg(args_cli.backend))
    pose = config.RAISED_REST if args_cli.pose == "raised_rest" else config.REST_POSE
    if args_cli.replay:     # the replays' arm carries the arm check's offsets, and the table is set for it (replay.py)
        spec.set_table_plane(*json.loads(args_cli.replay.read_text())["table_plane"])
    layout_path = args_cli.serve or (args_cli.layout if args_cli.wrist_jobs else None)
    layout = json.loads(layout_path.read_text()) if layout_path else None
    if layout:              # likewise the twin's (twin.py)
        spec.set_table_plane(*layout["table_plane"])
    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)
        as_twin = bool(args_cli.serve or (args_cli.wrist_jobs and layout))     # the arm as serve() drives it
        cfg = scene_cfg(drop_height=0.020 if args_cli.drop_test else 0.0, pose=pose, physics=args_cli.backend,
                        stiff_arm=bool(args_cli.replay or args_cli.jaw_probe or as_twin),
                        arm=TWIN_ARM if as_twin else STIFF_ARM, light=args_cli.light,
                        mat_kind=args_cli.mat, mat_shift=(layout or {}).get("tile_shift_m", (0.0, 0.0, 0.0)),
                        lighting=json.loads(args_cli.lighting.read_text()) if args_cli.lighting else None,
                        base=json.loads(args_cli.base.read_text()) if args_cli.base else None)
        camera_cfg = overview_camera_cfg(args_cli.renderer) if args_cli.overview else None
        scene = instantiate(cfg)
        camera = instantiate(camera_cfg) if camera_cfg else None
        model = lens = wrist = None
        if args_cli.wrist_jobs or args_cli.serve:
            model = wrist_camera.from_fit(layout["wrist_camera"]) if layout and "wrist_camera" in layout else wrist_camera.load()
            if model["own_jaws"]:
                layout = for_own_jaws(layout)
            lens = wrist_camera.Lens(model)
            # before the renderer starts: OVRTX ignores a visibility change made after it has
            dress_gripper() if model["own_jaws"] else hide_gripper()
            wrist = instantiate(wrist_camera_cfg(lens, args_cli.renderer))
        sim.reset()
        ok = True
        if args_cli.fk_check:
            ok &= fk_check(sim, scene)
        if args_cli.drop_test:
            ok &= drop_test(sim, scene)
        if args_cli.jaw_probe:
            ok &= jaw_probe(sim, scene, args_cli.jaw_probe)
        if args_cli.replay:
            ok &= replay_jobs(sim, scene, args_cli.replay, args_cli.only)
        if camera is not None:
            render_overview(sim, scene, camera, args_cli.overview, pose)
        if args_cli.serve:
            serve(sim, scene, wrist, lens, model, layout, args_cli.port)
        elif wrist is not None:
            render_wrist_jobs(sim, scene, wrist, lens, model, args_cli.wrist_jobs, layout)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
