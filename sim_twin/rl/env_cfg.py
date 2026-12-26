"""The pickup task's environment (docs/sim_rl_pickup.md): the teacher's, nominal and randomised. Isaac Lab's venv.

The scene is the twin's (sim_twin/scene.py) made per copy: the SO-101 where mahjong.kinematics puts it over the level
table, the LeKiwi's body behind it, and 14 face-down tiles (the target first). The table and the LeKiwi are kinematic
bodies so each copy can have its own table height and slope, and its own arm place on the plate.
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.utils import clone
from isaaclab.utils.configclass import configclass
from isaaclab_assets.robots import so101
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

from mahjong import config
from sim_twin import arm_asset, spec
from sim_twin.rl import mdp

ASSETS = mdp.ASSETS.parent.parent / "assets"
TILE_FRICTION_SELF = 0.25       # the tile's own: pairs take the larger, so tile-on-mat and tile-on-jaw are the mat's
                                # and the jaws' (randomised); tile on tile is this (not measured)
ARM_EFFORT_NM = 3.35            # the asset's measured servo cap (sim_twin/scene.py TWIN_ARM)
GRIPPER_EFFORT_FRACTION = 0.5   # the real follower caps its gripper at half torque (Max_Torque_Limit 500)


def _keep_jaw_colliders_only(robot_prim) -> None:
    """Only the fixed jaw (gripper link) and moving jaw collide, as IsaacLabTutorial's task: the jaws are what reach
    the tiles, and every other link's meshes would only cost contacts."""
    from pxr import Usd, UsdPhysics

    root = robot_prim.GetPath()
    for prim in Usd.PrimRange(robot_prim):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        link = prim.GetPath().MakeRelativePath(root).pathString.split("/", 1)[0]
        if link not in ("gripper", "moving_jaw_so101_v1"):
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
            prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
            prim.RemoveProperty("physics:collisionEnabled")
            prim.RemoveProperty("physics:approximation")


@clone
def _spawn_so101(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    _keep_jaw_colliders_only(prim)
    return prim


ROBOT = so101.SO101_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=so101.SO101_CFG.spawn.replace(func=_spawn_so101, make_uninstanceable=True, activate_contact_sensors=True),
    init_state=so101.SO101_CFG.init_state.replace(
        pos=arm_asset.asset_position(), rot=arm_asset.asset_quat_xyzw(),
        joint_pos=dict(zip(config.JOINTS, arm_asset.lerobot_to_rad({**config.RAISED_REST, "gripper": 20.0}), strict=True))),
    # Stiff drives under the servo model (mdp.ServoJointAction does the real servos' deadband and lag), no stronger
    # than the real servos. The gripper keeps the asset's servo, its effort capped in the env's __post_init__.
    actuators={"arm": ImplicitActuatorCfg(joint_names_expr=list(config.ARM_JOINTS), stiffness=400.0, damping=40.0,
                                          effort_limit_sim=ARM_EFFORT_NM, velocity_limit_sim=10.0),
               "gripper": ImplicitActuatorCfg(joint_names_expr=["gripper"], stiffness=None, damping=None)},
)


def _jaw_sensor(link, other):
    # one filter each: a sensor with two orders them by name, not as given
    return ContactSensorCfg(prim_path=f"{{ENV_REGEX_NS}}/Robot/{link}", history_length=1,
                            filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/{other}"])


def _tile(k):
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Tile_{k}",
                          spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS / "tile_face_down.usda"),
                                                     activate_contact_sensors=(k == 0)),
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, 0.3 + 0.04 * k, spec.TILE_SIZE_M[2] / 2)))


@configclass
class PickupSceneCfg(InteractiveSceneCfg):
    robot = ROBOT
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(1.2, 1.0, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=spec.TILE_FRICTION,
                                                            dynamic_friction=spec.TILE_FRICTION),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.12, 0.12))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.15, 0.0, -0.02)))
    lekiwi = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/LeKiwi",
        spawn=sim_utils.CylinderCfg(
            radius=spec.LEKIWI_RADIUS_M, height=float(spec.base_position()[2]), axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=3.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.03, 0.03, 0.03))),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(*spec.base_to_world([*spec.LEKIWI_CENTRE_XY, 0.0])[:2].tolist(),
                 float(spec.base_position()[2]) / 2 + 0.001)))
    fixed_jaw_tile = _jaw_sensor("gripper", "Tile_0")
    moving_jaw_tile = _jaw_sensor("moving_jaw_so101_v1", "Tile_0")
    fixed_jaw_table = _jaw_sensor("gripper", "Table")
    moving_jaw_table = _jaw_sensor("moving_jaw_so101_v1", "Table")
    dome = AssetBaseCfg(prim_path="/World/Dome", spawn=sim_utils.DomeLightCfg(intensity=800.0))

    def __post_init__(self):
        for k in range(mdp.N_TILES):
            setattr(self, f"tile_{k}", _tile(k))


@configclass
class ActionsCfg:
    arm = mdp.ServoJointActionCfg()


@configclass
class TeacherObsCfg(ObsGroup):
    joints = ObsTerm(func=mdp.obs_joints)
    tool = ObsTerm(func=mdp.obs_tool)
    tiles = ObsTerm(func=mdp.obs_tiles, params={"neighbours": 4})
    progress = ObsTerm(func=mdp.obs_progress)
    last_action = ObsTerm(func=base_mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class CriticObsCfg(TeacherObsCfg):
    privileged = ObsTerm(func=mdp.obs_privileged)


@configclass
class ObservationsCfg:
    policy: TeacherObsCfg = TeacherObsCfg()
    critic: CriticObsCfg = CriticObsCfg()


NOMINAL_RANGES = {"lay_m": 0.0015, "lay_deg": 2.0}
# training episodes starting low (open, at the tile) instead of at the hover: mdp.reset_pickup, hover_pool.py
LOW_SHARE = (0.2, 0.2, 0.2)  # low open, low at the tile, mid; for targets turned under 8 degrees (about 45%)
# docs/sim_rl_pickup.md "Reset events", accepted by the owner 2026-12-11
RANDOM_RANGES = {**NOMINAL_RANGES, "offset_deg": 1.0, "grip_shift": (4.0, 6.0), "servo_scale": 0.3,
                 "table_dz_m": 0.003, "table_slope": 0.01, "hover_grip_pct": 2.0, "plate_x_m": 0.030, "plate_y_m": 0.010}
# SIMTWIN_PACE=demo: the hover turned off its tile for the policy to correct, as the demos do (jitter_v3's hovers were up
# to 15 mm off, 3-4 deg of pan at the near spots; the fwd demos turn the roll 4 deg median, 11 at p90)
if spec.PACE == "demo":
    RANDOM_RANGES.update({"hover_pan_deg": 4.0, "hover_roll_deg": 6.0})
    if spec.MAT_SOURCE == "contact":        # its pool has the hover's whole offset already (real_hovers.py): a pan would add 14 mm
        RANDOM_RANGES["hover_pan_deg"] = 0.0
# The evaluation draws the joint offsets within the arm check's own error of its fit (mdp.ARM_CHECK_OFFSETS), as the
# real arm is; training keeps RANDOM_RANGES' 1 deg so the policy is robust past it (owner, 2026-12-12)
EVAL_OFFSET_DEG = 0.3
# ... and the true table within 1 mm of config's, as a touch test should put it; training keeps RANDOM_RANGES' 3 mm
# (owner, 2026-12-12). The touch test (2026-12-21) put the real mat 2-18 mm above it in the twin's measure, tilted 0.18 in
# x: a pass here doesn't describe the arm (docs/sim_rl_pickup.md, "The touch test of the remounted table")
EVAL_TABLE_DZ_M = 0.001
FRICTION = spec.TILE_FRICTION


def _material(asset_cfg, lo, hi, mode="reset"):
    return EventTerm(func=base_mdp.randomize_rigid_body_material, mode=mode,
                     params={"asset_cfg": asset_cfg, "static_friction_range": (lo, hi), "dynamic_friction_range": (lo, hi),
                             "restitution_range": (0.0, 0.0), "num_buckets": 64, "make_consistent": True})


@configclass
class EventsCfg:
    """Nominal: the target and its neighbours vary (that is the task), the physics doesn't."""

    reset = EventTerm(func=mdp.reset_pickup, mode="reset",
                      params={"split": "train", "ranges": NOMINAL_RANGES, "low_share": LOW_SHARE})
    jaw_friction = _material(SceneEntityCfg("robot", body_names=["gripper", "moving_jaw_so101_v1"]), FRICTION, FRICTION,
                             mode="startup")
    mat_friction = _material(SceneEntityCfg("table"), FRICTION, FRICTION, mode="startup")
    gripper_effort = EventTerm(func=mdp.cap_gripper_effort, mode="startup",
                               params={"fraction": GRIPPER_EFFORT_FRACTION})

    def __post_init__(self):
        for k in range(mdp.N_TILES):
            setattr(self, f"tile_{k}_friction", _material(SceneEntityCfg(f"tile_{k}"), TILE_FRICTION_SELF,
                                                          TILE_FRICTION_SELF, mode="startup"))


@configclass
class RandomEventsCfg(EventsCfg):
    """The physics and the setup randomised as the spec's "Reset events" lists (the student adds appearance)."""

    jaw_friction = _material(SceneEntityCfg("robot", body_names=["gripper", "moving_jaw_so101_v1"]),
                             0.7 * FRICTION, 1.3 * FRICTION)
    mat_friction = _material(SceneEntityCfg("table"), 0.7 * FRICTION, 1.3 * FRICTION)

    def __post_init__(self):
        super().__post_init__()
        self.reset.params["ranges"] = RANDOM_RANGES
        for k in range(mdp.N_TILES):
            setattr(self, f"tile_{k}_mass", EventTerm(
                func=base_mdp.randomize_rigid_body_mass, mode="reset",
                params={"asset_cfg": SceneEntityCfg(f"tile_{k}"), "mass_distribution_params": (0.9, 1.1),
                        "operation": "scale"}))


@configclass
class RewardsCfg:
    approach = RewTerm(func=mdp.approach, weight=3.0, params={"scale": 0.005, "lineup_weight": 0.5})
    close_progress = RewTerm(func=mdp.close_progress, weight=5.0, params={"scale": 5.0})
    # x15 from the tutorial's 10, and full marks only at the band's middle, 0.55 at its edges, none 3 mm outside: at 10
    # the nominal teacher closed anywhere from -3 to +7 mm by the bench's measure; at 60 the randomised one still closed
    # 1.5 mm over the band at the near spots, where scripted closes in the band were clean
    # (20261211_153822_simrl_eval_random); paid alike anywhere in the band, its medians came inside but 15-45% a spot
    # spilled over the edges (20261211_162043_simrl_eval_random); full marks from 1 to 4 mm, it settled at 4-5 mm with
    # 2-45% over (20261211_180425_simrl_eval_random)
    close_height = RewTerm(func=mdp.close_height, weight=150.0,
                           params={"below_m": 0.003, "above_m": 0.003, "margin_m": 0.0025})
    # closing on the way down put a step's 1-4 mm of descent into the close height (20261211_164214_simrl_eval_random);
    # at 60 and 3 mm the descent at the close halved in 50 iterations but the band stopped at 65-98% a spot
    # (20261211_172425_simrl_eval_random), so as much as the close height, and none at 2 mm a step
    close_still = RewTerm(func=mdp.close_still, weight=150.0, params={"speed_m": 0.002})
    milestones = RewTerm(func=mdp.milestones, weight=10.0)
    # the tile 55 mm up puts the tip at the success rule's 60 mm (FK of readings): pay a little past it
    lift = RewTerm(func=mdp.lift, weight=8.0, params={"scale": 0.005, "top": 0.080})
    success = RewTerm(func=mdp.success, weight=200.0)
    # at -2 a sixth of the nominal teacher's clean picks shoved the tile past the 3 mm allowed (p90 3.6 mm)
    shove = RewTerm(func=mdp.growth, weight=-30.0, params={"what": "shove_m", "free_m": mdp.SHOVE_FREE_M})
    neighbour = RewTerm(func=mdp.growth, weight=-2.0, params={"what": "neighbour_m", "free_m": mdp.NEIGHBOUR_FREE_M})
    bumped = RewTerm(func=mdp.bumped, weight=-10.0)
    # a close at half torque squeezes 20-35 N here: free to 20 N, then the cost rises to 40 (the policy may grip
    # lighter); at -5 from 10 N a grasp cost more than a success paid, and the teacher learned not to close
    squeeze = RewTerm(func=mdp.squeeze, weight=-2.0, params={"cap_n": 20.0, "span_n": 20.0})
    table = RewTerm(func=mdp.table_press, weight=-8.0)
    failed = RewTerm(func=mdp.failed, weight=-50.0)
    action_rate = RewTerm(func=mdp.action_rate, weight=-0.002)
    joint_speed = RewTerm(func=mdp.joint_speed, weight=-0.0002)
    joint_limits = RewTerm(func=mdp.command_at_limit, weight=-0.1)
    # SIMTWIN_PACE=demo only (None otherwise: the terms every earlier policy trained without). Pan and roll stay in the
    # action, as the demos correct with them; turning them back, turning them in the lift, the lift wandering toward or
    # away from the base or rising past 75 mm, and moving faster than the demos cost. The first demo-paced teacher
    # (lift charged inward only, no pace term) lifted 192 mm up and 91 mm out at 4.1 deg a step
    # (sessions/20261223_160000_simrl_demo_nominal_eval): a growth term at -2 a mm puts that swing at about one success
    turn_reversal = RewTerm(func=mdp.turn_reversal, weight=-1.0)
    turn_after_close = RewTerm(func=mdp.turn_after_close, weight=-0.5)
    lift_drift = RewTerm(func=mdp.lift_drift, weight=-2.0, params={"free_mm": 7.0})
    # lift still pays 1.6 a mm up to a tile 80 mm up (the tip ~85), so a mm from 75 to 85 nets +0.6 and only past that costs:
    # it stops the 192 mm swing, not the last 10 mm. For the next teacher: lift's top at 0.070
    lift_overshoot = RewTerm(func=mdp.lift_overshoot, weight=-1.0, params={"top_m": 0.075})
    # at -0.3, resumed 50 iterations, the teacher's speed fell only 4.1 to 3.7 deg a step and pace cost a quarter of
    # success (sessions/20261223_170000_simrl_lift_pace_check): discounting pays a quick pick more than that
    pace = RewTerm(func=mdp.pace_excess, weight=-1.0, params={"free_deg": 1.0})
    turn_rate = RewTerm(func=mdp.action_rate_joint, weight=-0.02, params={"weights": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)})

    def __post_init__(self):
        if spec.PACE != "demo":
            self.turn_reversal = self.turn_after_close = self.lift_drift = self.lift_overshoot = self.pace = None
            self.turn_rate = None


@configclass
class TerminationsCfg:
    # first: the tracker every other term reads
    success = DoneTerm(func=mdp.track, params={"hold_force_n": 0.0})
    dropped = DoneTerm(func=mdp.dropped)
    shoved = DoneTerm(func=mdp.shoved)
    knocked = DoneTerm(func=mdp.knocked)
    pressed = DoneTerm(func=mdp.pressed)
    unstable = DoneTerm(func=mdp.unstable)
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)


def physics():
    """IsaacLabTutorial's MJWarp settings for its SO-101 grasp, with room for 14 tiles' contacts. Two changed: the data
    refreshed every step (not every 2nd) and an elliptic friction cone; with the tutorial's, the jaw forces read 0 for
    several steps at a time and squeezed tiles slid out during the lift (5 of 11 scripted grasps, 0 of 9 after)."""
    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(solver="newton", integrator="implicitfast", njmax=1200, nconmax=320,
                                   cone="elliptic", impratio=10.0, update_data_interval=1, iterations=50,
                                   ls_iterations=50, use_mujoco_contacts=False, ccd_iterations=35),
        collision_cfg=NewtonCollisionPipelineCfg(), num_substeps=2, debug_mode=False)


@configclass
class PickupEnvCfg(ManagerBasedRLEnvCfg):
    """The teacher's task on the nominal scene: only the layout varies."""

    scene: PickupSceneCfg = PickupSceneCfg(num_envs=4096, env_spacing=1.5, replicate_physics=True)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 4                     # 120 Hz physics, the policy at 30 Hz as on the arm
        self.episode_length_s = config.ACT_DURATION_S
        self.is_finite_horizon = False
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.sim.physics = physics()
        self.viewer.eye = (0.55, 0.35, 0.35)
        self.viewer.lookat = (0.17, 0.0, 0.0)


@configclass
class PickupRandomEnvCfg(PickupEnvCfg):
    """The teacher's task under the physics and setup randomisation, with the test of the hold."""

    events: RandomEventsCfg = RandomEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.terminations.success.params["hold_force_n"] = 0.15

