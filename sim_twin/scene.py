"""The twin's scene in Isaac Lab: the SO-101 on the LeKiwi, the standard mat, and face-down tiles at even-hand14's spots.

Runs in Isaac Lab's venv, from the repo root, with the assets built first (sim_twin/README.md):

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --overview out/overview.png
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --drop-test
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --fk-check
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --wrist-jobs OUT/jobs.json --renderer ovrtx

--overview renders the scene from the RealSense's pose (assets/T_cam_to_base.npy), to set beside a real
overview_before.jpg. --drop-test drops every tile from 20 mm and reports how it settles (step 1's gate).
--fk-check sets the arm to a few poses and compares Isaac's gripper link with mahjong.kinematics (the joint mapping).
--wrist-jobs renders the wrist camera for each job (sim_twin/wrist_sheet.py writes them: a bench attempt's joints and
scanned tiles) to <name>_sim.png beside the jobs file. The camera is posed from the joints by sim_twin/wrist_camera.py
each frame, not fixed to the simulated gripper, and its pinhole render is distorted to the real lens.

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
parser.add_argument("--pose", default="rest", choices=["rest", "raised_rest"], help="the arm's pose for --overview")
add_launcher_args(parser)
args_cli = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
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


def scene_cfg(drop_height=0.0, pose=None, physics="newton"):
    s = spec.scene_spec()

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
        mat = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Mat", spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS / "mat.usda")))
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
                joint_pos=dict(zip(JOINTS, clamped(lerobot_to_rad(pose or config.REST_POSE)), strict=True))))
        ceiling = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Ceiling",
                               spawn=sim_utils.DiskLightCfg(intensity=60000.0, radius=0.3, color=(1.0, 0.95, 0.85)),
                               init_state=AssetBaseCfg.InitialStateCfg(pos=(0.3, 0.0, 1.6)))
        dome = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Dome", spawn=sim_utils.DomeLightCfg(intensity=500.0))

    cfg = TwinSceneCfg(num_envs=1, env_spacing=2.0)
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


def place_wrist_camera(camera, q, model):
    """Pose the wrist camera for lerobot joints q (its OpenCV frame, from wrist_camera.pose_base, into the world)."""
    T = wrist_camera.pose_base(q, model)
    pos = spec.base_to_world(T[:3, 3]).tolist()
    quat = list(xyzw(spec.quat_wxyz(spec.base_rotation() @ T[:3, :3])))
    camera.set_world_poses(torch.tensor([pos], dtype=torch.float32), torch.tensor([quat], dtype=torch.float32),
                           convention="ros")


def place_tiles(scene, tiles):
    """Tiles at base-frame (x, y, yaw_deg) on the table; the spare ones parked out of sight."""
    names = sorted(n for n in scene.keys() if n.startswith("tile_"))
    for k, name in enumerate(names):
        if k < len(tiles):
            x, y, yaw = tiles[k]
            pos = spec.base_to_world([x, y, config.table_z(x, y)]) + np.array([0.0, 0.0, spec.TILE_SIZE_M[2] / 2])
            quat = yaw_xyzw(spec._yaw_world(yaw))
        else:
            pos, quat = np.array([3.0 + 0.1 * k, 3.0, spec.TILE_SIZE_M[2] / 2]), (0.0, 0.0, 0.0, 1.0)
        tile = scene[name]
        dev = _torch(tile.data.root_pos_w).device
        tile.write_root_pose_to_sim_index(root_pose=torch.tensor([[*pos, *quat]], dtype=torch.float32, device=dev))
        tile.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), dtype=torch.float32, device=dev))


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


def render_wrist_jobs(sim, scene, camera, lens, model, jobs_path):
    """Each job's wrist frame, through the real lens with the real jaws, as <name>_sim.png beside the jobs file."""
    from PIL import Image
    layer = np.array(Image.open(ASSETS / "jaw_layer_hover.png"))[..., [2, 1, 0, 3]]    # PIL reads RGBA; the layer is BGRA
    dt = sim.get_physics_dt()
    for job in json.loads(Path(jobs_path).read_text()):
        hold_pose(scene, job["q"])
        place_tiles(scene, job["tiles"])
        for _ in range(10):         # settle the drives and let the renderer converge
            scene.write_data_to_sim()
            sim.step()
            scene.update(dt)
            place_wrist_camera(camera, job["q"], model)
            camera.update(dt)
        rgb = _torch(camera.data.output["rgb"])[0, ..., :3].cpu().numpy().astype(np.uint8)
        out = Path(jobs_path).parent / f"{job['name']}_sim.png"
        Image.fromarray(lens.paste_jaws(lens.distort(rgb), layer)).save(out)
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


def hold_pose(scene, pose):
    """Put the arm at a lerobot pose and keep its drives there (their targets otherwise start at zero: arm straight)."""
    robot = scene["robot"]
    order = [robot.joint_names.index(j) for j in JOINTS]
    q = torch.zeros_like(_torch(robot.data.joint_pos))
    q[0, order] = torch.tensor(clamped(lerobot_to_rad(pose)), dtype=q.dtype, device=q.device)
    robot.write_joint_position_to_sim_index(position=q)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
    robot.set_joint_position_target_index(target=q)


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
    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)
        cfg = scene_cfg(drop_height=0.020 if args_cli.drop_test else 0.0, pose=pose, physics=args_cli.backend)
        camera_cfg = overview_camera_cfg(args_cli.renderer) if args_cli.overview else None
        scene = instantiate(cfg)
        camera = instantiate(camera_cfg) if camera_cfg else None
        model = lens = wrist = None
        if args_cli.wrist_jobs:
            model = wrist_camera.load()
            lens = wrist_camera.Lens(model)
            hide_gripper()      # before the renderer starts: OVRTX ignores a visibility change made after it has
            wrist = instantiate(wrist_camera_cfg(lens, args_cli.renderer))
        sim.reset()
        ok = True
        if args_cli.fk_check:
            ok &= fk_check(sim, scene)
        if args_cli.drop_test:
            ok &= drop_test(sim, scene)
        if camera is not None:
            render_overview(sim, scene, camera, args_cli.overview, pose)
        if wrist is not None:
            render_wrist_jobs(sim, scene, wrist, lens, model, args_cli.wrist_jobs)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
