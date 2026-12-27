"""The pickup task's pieces for Isaac Lab's manager-based env (docs/sim_rl_pickup.md): the episode start, the arm's
servos, what happens each step (one tracker every term reads), observations, rewards and terminations.

Runs in Isaac Lab's venv. Units: lerobot degrees and gripper percent for joints (as the bench), metres, the arm's base
frame unless a name says _w (the sim's world, per copy: env origin + spec's world).

Readings and truth. The sim's joints are the arm's true angles. The bench reads them through its servos' zero offsets
(reading = true - offset; the arm check's elbow -7.7 degrees, spec "Reset events") and its gripper through a shifted zero
(reading = sim percent - shift). The policy sees and commands readings; the physics, the rewards and the grip are judged
on the truth. The bench's own rules (the table floor on commands, the 60 mm lift of the stop rule) use FK of readings
and config's table, as they do on the arm.
"""
from __future__ import annotations

import functools
import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from isaaclab.managers import ActionTerm, ActionTermCfg, ManagerTermBase
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

from mahjong import config
from sim_twin import arm_asset, servo, servo_response, spec
from sim_twin.rl import kin, layouts

ASSETS = Path(__file__).resolve().parent / "assets"
JOINTS = list(config.JOINTS)
ARM = list(config.ARM_JOINTS)
N_TILES = layouts.MAX_TILES
TILE_H = spec.TILE_SIZE_M[2]

# --- the bench's numbers ---
FPS = config.FPS
STEP_DEG = kin.STEP_DEG                         # most a command moves a joint per step
GRIPPER_STEP_PCT = kin.GRIPPER_STEP_PCT         # ... and the gripper's
HOVER_GRIPPER = kin.HOVER_GRIPPER               # v13's hover opening, or the fwd demos' (SIMTWIN_PACE=demo)
# SIMTWIN_PACE=demo: the servos act on the command DEMO_DELAY_STEPS late, at a rate drawn per joint between servo.json's
# fit (smooth ACT commands) and the 2026-12-22 arm run's (sessions/20261222_200000_simrl_swing_causes, delay_fit.py:
# 1-2 steps of dead time, then pan 0.54, lift 0.22, elbow 0.53, wrist flex 0.58, roll 0.46 of the gap a step). The owner
# chose drawing over that range to an arm step-response run (2026-12-22).
DEMO_DELAY_STEPS = (1, 2)
DEMO_SERVO_RATE = {"shoulder_pan": (0.15, 0.54), "shoulder_lift": (0.22, 1.0), "elbow_flex": (0.30, 0.53),
                   "wrist_flex": (0.30, 0.58), "wrist_roll": (0.46, 1.0)}
MAX_DELAY_STEPS = max(DEMO_DELAY_STEPS)
MOTOR_BACK_STEPS = 4                            # SIMTWIN_SERVO=measured: commands kept, for dead times up to 4 steps
CLOSED_BELOW = config.GRIP_CLOSED_BELOW         # a command under this is a close (kinematics.grasp_frame)
CLOSING_BELOW = kin.CLOSING_BELOW               # commanded narrower than a tile (held ones read 8-11): closing on it.
# The moving jaw slides the tile onto the fixed one as it closes, so the shove rule stops counting here. Narrowing the
# jaws above it (for the neighbours, as the DAgger demos do) isn't closing.
LIFTED_M = 0.060                                # policy.LIFTED_M: the tip this far above the grasp point, by FK of readings
HOLD_STEPS = int(1.5 * FPS)                     # policy.HOLD_CONFIRM_S
FLOOR_BELOW_M = config.TIP_FLOOR_BELOW_TABLE_M  # policy.tip_floor
GRASP_ABOVE_TABLE_M = config.GRASP_POINT_ABOVE_TABLE_M
# The arm as it is now: the arm check after the 2026-12-10 remount (20261210_100223_jointcheck; one standard error 0.3,
# 0.3 and 0.5 deg). replay.py keeps the one before it, which its older sessions were recorded with. Training's ±1 deg
# draws centre here too, as the evaluation's ±0.3 do: since 67cf1aa (2026-12-12), before it the pre-remount fit
# (shoulder lift +1.84, elbow -7.66, wrist flex -0.13), which every earlier run trained around.
ARM_CHECK_OFFSETS = {"shoulder_lift": 1.9, "elbow_flex": -8.2, "wrist_flex": 0.5}
COMMAND_LIMITS = kin.COMMAND_LIMITS
SIM_LIMIT_MARGIN_DEG = 15.0     # the sim's joints may go this far past the command limits (offsets, sag; twin's widen)

# --- the task's numbers (docs/sim_rl_pickup.md, "Rewards" and "Termination conditions") ---
CLOSE_BAND_M = (0.0, 0.005)     # the tip above the grasp point when closing, as the bench measures it (FK of readings)
CLOSE_XY_M = 0.008              # ... with the jaws' centre this near the tile's, or the close earns nothing
SHOVE_FREE_M, SHOVE_END_M = 0.003, 0.010
TIP_END_DEG = 20.0
NEIGHBOUR_FREE_M, NEIGHBOUR_FREE_DEG, NEIGHBOUR_END_M = 0.001, 1.0, 0.005
TOUCH_N = 0.05                  # a jaw touches the tile above this force
LIFT_TILE_M = 0.015             # the tile's bottom this far up: lifted (the drop rule)
HELD_TILE_M = 0.030             # ... and this far up for the stop rule's hold
DROP_STEPS = 6                  # untouched by a jaw this many steps after a lift: dropped
# The jaws reach 7-9 mm below kinematics.pincer_tip in this asset (check.py --jaws, 2026-12-11), so a close in the
# band touches the table: a light touch is free, pressing costs, and pressing hard for PRESS_STEPS ends the episode.
TABLE_FREE_N, TABLE_SPAN_N, PRESS_END_N, PRESS_STEPS = 1.0, 5.0, 12.0, 4
GRIP_ALONG_FULL_M, GRIP_ALONG_ZERO_M = 0.005, 0.015
GRIP_DEPTH_FULL_M = 0.010
GRIP_QUALITY_FLOOR = 0.3

# Where the asset's fingertip pads are on its jaws (IsaacLabTutorial's task.py; the same so101_new_calib asset).
FIXED_PAD = (-0.01289, -0.00022, -0.0986)       # in the gripper link
MOVING_PAD = (-0.0068, -0.0766, 0.0189)         # in the moving jaw link

GRIP_POINT_TOOL = json.loads((ASSETS.parent.parent / "assets" / "jaw_centre.json").read_text())["centre_tool_m"]

OUTCOMES = ["clean", "dropped", "shoved", "knocked", "pressed", "unstable", "time_out"]


def _ids(env, env_ids):
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def tiles(env):
    return [env.scene[f"tile_{k}"] for k in range(N_TILES)]


# ------------------------------------------------------------------------------------------------------------------
# frames

class Frames:
    """The base frame in each copy's world (fixed: the arm doesn't move), and the robot's joint and body indices."""

    def __init__(self, env):
        dev = env.device
        self.R = torch.as_tensor(spec.base_rotation(), dtype=torch.float32, device=dev)          # base -> world
        self.p = torch.as_tensor(spec.base_position(), dtype=torch.float32, device=dev)
        self.origins = env.scene.env_origins
        robot = env.scene["robot"]
        self.joint_ids = torch.as_tensor(robot.find_joints(JOINTS, preserve_order=True)[0], device=dev)
        self.gripper_body = robot.find_bodies("gripper")[0][0]
        self.moving_body = robot.find_bodies("moving_jaw_so101_v1")[0][0]

    def to_base(self, p_w):
        """World points (n x ... x 3, each copy's own) in the base frame."""
        shape = [p_w.shape[0]] + [1] * (p_w.dim() - 2) + [3]
        return (p_w - self.origins.view(shape) - self.p) @ self.R

    def to_world(self, p_b):
        shape = [p_b.shape[0]] + [1] * (p_b.dim() - 2) + [3]
        return p_b @ self.R.T + self.p + self.origins.view(shape)

    def vec_to_base(self, v_w):
        return v_w @ self.R


def frames(env) -> Frames:
    if not hasattr(env, "_pickup_frames"):
        env._pickup_frames = Frames(env)
    return env._pickup_frames


# ------------------------------------------------------------------------------------------------------------------
# what each copy is, this episode

class Episode:
    """Per copy: the episode's draws (offsets, servo, table, layout), and what has happened so far."""

    def __init__(self, env):
        n, dev = env.num_envs, env.device
        z = lambda *s: torch.zeros(n, *s, device=dev)  # noqa: E731
        b = lambda *s: torch.zeros(n, *s, dtype=torch.bool, device=dev)  # noqa: E731
        # draws
        self.offsets = z(5)                     # true = reading + offset, arm joints (degrees)
        self.grip_shift = z()                   # sim percent = reading + shift
        self.band, self.lean, self.rate = z(5), z(5), z(5)
        self.delay = torch.zeros(n, dtype=torch.long, device=dev)    # steps the servos act late (SIMTWIN_PACE=demo)
        self.motor = {k: z(6) for k in servo_response.PARAMS}        # SIMTWIN_SERVO=measured: each motor's draw
        self.stick = z(6)                       # SIMTWIN_STICK: what more each takes to start
        self.table = z(3)                       # the true table off the bench's: z = dz + sx * x + sy * y (world)
        self.plane = z()                        # the bench's table (config's) moved up this far, the true one with it
        self.tiles0_w = z(N_TILES, 7)           # where every tile started (world pose, xyzw)
        self.present = b(N_TILES)
        self.level = z(N_TILES)                 # how many tiles each lies on (a wall: evaluation only)
        self.spot = torch.full((n,), -1, dtype=torch.long, device=dev)     # even-hand14 spot in evaluation, else -1
        self.hover_off = torch.zeros(n, 3, device=dev)    # the hover's error as the pool has it (hover_pool.py: ex, ey, ez), m
        self.start_phase = torch.zeros(n, dtype=torch.long, device=dev)    # 0 hover, 1 low open, 2 low at tile, 3 mid
        self.anchor = z(6)                      # the readings at the hover (the policy's deltas are from these)
        self.start = z(6)                       # the first command: the hover's, or a low start's (training only)
        self.hold_force = z(3)
        # what happened
        self.closing = b()                      # the gripper has been commanded narrower than a tile
        self.closed = b()                       # the gripper has been commanded shut (< CLOSED_BELOW)
        self.close_clearance = torch.full((n,), float("nan"), device=dev)
        self.close_clearance_true = torch.full((n,), float("nan"), device=dev)
        self.close_xy_err = torch.full((n,), float("nan"), device=dev)
        self.grasped = b()                      # both jaws have touched the target
        self.lifted = b()                       # ... and lifted it LIFT_TILE_M
        self.held_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.untouched_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.press_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.shove_m = z()                      # the target's move before the close
        self.neighbour_m = z()                  # the most any neighbour has moved
        self.neighbour_moved = b()
        self.max_squeeze = z()
        self.quality = z(3)                     # at success: along (m), depth (m), the bonus' factor
        self.outcome = torch.full((n,), -1, dtype=torch.long, device=dev)
        # finished episodes, for evaluation (evaluate.py reads and clears it)
        self.log = []

    def reset(self, ids):
        for name in ("closing", "closed", "grasped", "lifted", "neighbour_moved"):
            getattr(self, name)[ids] = False
        for name in ("held_steps", "untouched_steps", "press_steps"):
            getattr(self, name)[ids] = 0
        for name in ("shove_m", "neighbour_m", "max_squeeze", "quality", "hold_force"):
            getattr(self, name)[ids] = 0.0
        self.close_clearance[ids] = float("nan")
        self.close_clearance_true[ids] = float("nan")
        self.close_xy_err[ids] = float("nan")
        self.outcome[ids] = -1


def episode(env) -> Episode:
    if not hasattr(env, "_pickup"):
        env._pickup = Episode(env)
    return env._pickup


# ------------------------------------------------------------------------------------------------------------------
# geometry, read fresh from the scene

def readings(env):
    """n x 6: the joints as the bench reads them (degrees, gripper percent)."""
    f, ep = frames(env), episode(env)
    rad = _t(env.scene["robot"].data.joint_pos)[:, f.joint_ids]
    deg = torch.rad2deg(rad[:, :5]) - ep.offsets
    pct = (rad[:, 5] - arm_asset.GRIPPER_RAD_AT_0) / arm_asset.GRIPPER_RAD_PER_PCT - ep.grip_shift
    return torch.cat([deg, pct[:, None]], -1)


def true_arm_deg(env):
    f = frames(env)
    return torch.rad2deg(_t(env.scene["robot"].data.joint_pos)[:, f.joint_ids[:5]])


def table_z_w(env, xy_w):
    """The table's top under copy-frame world xy (n x ... x 2)."""
    ep = episode(env)
    t = ep.table
    shape = [xy_w.shape[0]] + [1] * (xy_w.dim() - 2)
    return (t[:, 0] + ep.plane).view(shape) + t[:, 1].view(shape) * xy_w[..., 0] + t[:, 2].view(shape) * xy_w[..., 1]


def bench_table_z(env, xy):
    """The bench's table under base-frame xy (n x 2): config's, moved by the episode's `plane`."""
    return layouts.table_z_base(xy) + episode(env).plane


def pads_w(env):
    """(fixed pad, moving pad) centres in the world (n x 3 each)."""
    f = frames(env)
    data = env.scene["robot"].data
    pos, quat = _t(data.body_pos_w), _t(data.body_quat_w)
    out = []
    for body, offset in ((f.gripper_body, FIXED_PAD), (f.moving_body, MOVING_PAD)):
        p, q = pos[:, body], quat[:, body]
        out.append(p + quat_apply(q, p.new_tensor(offset).expand_as(p)))
    return out


class Geometry:
    """Everything the terms need about the scene now, in the base frame unless named _w."""

    def __init__(self, env):
        f, ep = frames(env), episode(env)
        self.reading = readings(env)
        q_true = true_arm_deg(env)
        self.tool_p, self.tool_R = kin.forward(q_true)
        self.tip = kin.pincer_tip(q_true)
        tip_w = f.to_world(self.tip)
        self.tip_clearance = tip_w[:, 2] - env.scene.env_origins[:, 2] - table_z_w(env, (tip_w - env.scene.env_origins)[:, :2]) \
            - GRASP_ABOVE_TABLE_M
        # the bench's view: FK of readings over config's table
        tip_r = kin.pincer_tip(self.reading[:, :5])
        self.tip_clearance_readings = tip_r[:, 2] - bench_table_z(env, tip_r[:, :2]) - GRASP_ABOVE_TABLE_M
        fixed, moving = pads_w(env)
        closing_w = moving - fixed
        self.jaw_gap = closing_w.norm(dim=-1)
        closing_w = closing_w / self.jaw_gap.clamp_min(1e-6)[:, None]
        self.closing = f.vec_to_base(closing_w)
        # The grip point: where a squeezed tile's centre ends up (the twin's jaw probe, assets/jaw_centre.json), fixed
        # in the tool frame. The moving jaw pushes the tile onto the fixed one, so the open jaws' midpoint is up to
        # 13 mm off it, and the fixed pad's centre (FIXED_PAD) is inside the jaw, not on its face.
        self.centre = kin.point_in_tool(q_true, GRIP_POINT_TOOL)
        self.centre_w = f.to_world(self.centre) - env.scene.env_origins
        self.approach = self.tool_R[:, :, 0]            # straight_up's axis: the jaws' pointing direction
        side = torch.linalg.cross(self.approach, self.closing)
        self.side = side / side.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        # tiles
        pos = torch.stack([_t(t.data.root_pos_w) for t in tiles(env)], 1)        # n x 14 x 3
        quat = torch.stack([_t(t.data.root_quat_w) for t in tiles(env)], 1)
        self.tile_pos_w, self.tile_quat_w = pos, quat
        self.tile_pos = f.to_base(pos)
        long_w = quat_apply(quat, pos.new_tensor((1.0, 0.0, 0.0)).expand_as(pos))
        up_w = quat_apply(quat, pos.new_tensor((0.0, 0.0, 1.0)).expand_as(pos))
        self.tile_long = f.vec_to_base(long_w)
        self.tile_up = f.vec_to_base(up_w)
        self.tile_up_w = up_w
        local = pos - env.scene.env_origins[:, None]
        self.tile_local = local
        self.tile_lift = local[..., 2] - TILE_H / 2 - table_z_w(env, local[..., :2]) - ep.level * TILE_H    # bottom above what it lay on (flat)
        start = ep.tiles0_w
        self.tile_moved = (local[..., :2] - (start[..., :2] - env.scene.env_origins[:, None, :2])).norm(dim=-1)
        start_long = quat_apply(start[..., 3:], pos.new_tensor((1.0, 0.0, 0.0)).expand_as(pos))
        self.tile_turned_deg = torch.rad2deg(torch.acos((start_long * long_w).sum(-1).clamp(-1.0, 1.0)))
        self.tile_tilt_deg = torch.rad2deg(torch.acos(up_w[..., 2].clamp(-1.0, 1.0)))

    def target_xy_error(self):
        """How far the jaws' centre is from the target's, across the (level) table."""
        return (self.centre_w[:, :2] - self.tile_local[:, 0, :2]).norm(dim=-1)

    def target_in_jaws(self):
        """The target's centre relative to the jaws' centre, in the jaws' axes (closing, side, approach)."""
        d = self.tile_pos[:, 0] - self.centre
        return torch.stack([(d * self.closing).sum(-1), (d * self.side).sum(-1), (d * self.approach).sum(-1)], -1)

    def tiles_in_jaws(self):
        """Every tile relative to the jaws: n x 14 x 6 (position in the jaws' axes; cos 2a, sin 2a of its long side
        against the closing direction, 180-degree symmetric as a tile is; its up axis along the approach)."""
        d = self.tile_pos - self.centre[:, None]
        axes = (self.closing, self.side, self.approach)
        p = torch.stack([(d * a[:, None]).sum(-1) for a in axes], -1)
        c = (self.tile_long * self.closing[:, None]).sum(-1)
        s = (self.tile_long * self.side[:, None]).sum(-1)
        a2 = 2 * torch.atan2(s, c)
        up = (self.tile_up * self.approach[:, None]).sum(-1)
        return torch.cat([p, torch.cos(a2)[..., None], torch.sin(a2)[..., None], up[..., None]], -1)

    def lineup(self):
        """How square the jaws close across the target's short side: 1 square, 0 along its long side."""
        long_h = self.tile_long[:, 0]
        return 1.0 - (long_h * self.closing).sum(-1).abs()


def _filtered(env, name):
    """The largest force (N) between the sensor's body and its one filter."""
    forces = torch.linalg.vector_norm(_t(env.scene.sensors[name].data.force_matrix_w), dim=-1)    # n x bodies x 1
    return forces.reshape(env.num_envs, -1).amax(dim=1)


def jaw_forces(env):
    """(fixed jaw on target, moving jaw on target, either jaw on the table), N."""
    table = torch.maximum(_filtered(env, "fixed_jaw_table"), _filtered(env, "moving_jaw_table"))
    return _filtered(env, "fixed_jaw_tile"), _filtered(env, "moving_jaw_tile"), table


def cap_gripper_effort(env, env_ids, fraction: float = 0.5):
    """The gripper's torque at `fraction` of the asset's: the real follower's gripper runs at half torque
    (Max_Torque_Limit 500, docs/sim_rl_pickup.md "Rewards")."""
    robot = env.scene["robot"]
    j = frames(env).joint_ids[5:6]
    limits = _t(robot.data.joint_effort_limits)[:, j].clone()
    if not hasattr(env, "_pickup_gripper_effort"):
        env._pickup_gripper_effort = limits.clone()
    robot.write_joint_effort_limit_to_sim_index(limits=env._pickup_gripper_effort * fraction, joint_ids=j)


# ------------------------------------------------------------------------------------------------------------------
# the episode's start

def _yaw_quat_deg(deg):
    z = torch.zeros_like(deg)
    return quat_from_euler_xyz(z, z, torch.deg2rad(deg))


LOW_OPEN_PCT, LOW_AT_TILE_PCT = 15.0, 12.0     # a low start's gripper: narrowed as the demos do, or at the tile


def place_arm(env, ids, q_true_deg, grip_pct):
    """The arm still at true joints (n x 5, degrees) and the gripper at `grip_pct` (the sim's own opening: a reading
    plus the episode's grip_shift)."""
    robot, f = env.scene["robot"], frames(env)
    grip_rad = arm_asset.GRIPPER_RAD_AT_0 + arm_asset.GRIPPER_RAD_PER_PCT * grip_pct
    q_rad = torch.cat([torch.deg2rad(q_true_deg), grip_rad[:, None]], -1)
    joint_pos = _t(robot.data.default_joint_pos)[ids].clone()
    joint_pos[:, f.joint_ids] = q_rad
    robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=ids)
    robot.set_joint_position_target_index(target=joint_pos, env_ids=ids)


def place_table(env, ids, t):
    """The true table (kinematic) at t = (dz, slope x, slope y) off config's, n x 3: world z, at each copy's origin."""
    origins = env.scene.env_origins[ids]
    table = env.scene["table"]
    pose = _t(table.data.default_root_pose)[ids].clone()
    # it tilts about its centre (x 0.15 m), so the centre goes up by the slope there: the top then passes through
    # dz at the copy's origin, as the tiles and table_z_w have it (else up to 1.5 mm off at a 0.01 slope)
    pose[:, 2] += t[:, 0] + t[:, 1] * pose[:, 0] + t[:, 2] * pose[:, 1]
    pose[:, :3] += origins
    pose[:, 3:] = quat_from_euler_xyz(torch.atan(t[:, 2]), -torch.atan(t[:, 1]), torch.zeros_like(t[:, 0]))
    table.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)


def place_tiles(env, ids, laid, present, t, plane, level=None):
    """The tiles (n x N_TILES x [x, y, yaw_deg], base frame) lying on the true table t, the absent ones parked far from
    the arm; their world poses (n x N_TILES x 7). plane: n, the bench's table raised by it (the pool's). level: n x N_TILES, how many
    tiles each lies on."""
    device = laid.device
    origins = env.scene.env_origins[ids]
    n = len(ids)
    xyz_b = torch.cat([laid[..., :2], (layouts.mat_z_base(laid[..., :2]) + plane[:, None])[..., None]], -1)
    pos_w = layouts.base_to_world(xyz_b)                                    # on the mat (spec.MAT_PLANE), copy frame
    pos_w[..., 2] = t[:, :1] + t[:, 1:2] * pos_w[..., 0] + t[:, 2:3] * pos_w[..., 1] + TILE_H / 2 + 0.0002
    yaw_w = layouts.yaw_to_world_deg(laid[..., 2])
    k = torch.arange(N_TILES, device=device)
    park = torch.stack([0.55 + 0.045 * (k % 4), 0.25 + 0.04 * (k // 4), torch.full_like(k, 0.0, dtype=torch.float)],
                       -1).float()
    park[:, 2] = TILE_H / 2 + 0.0002
    pos_w = torch.where(present[..., None], pos_w, park[None] + torch.zeros_like(pos_w))
    pos_w[..., 2] = torch.where(present, pos_w[..., 2],
                                t[:, :1] + t[:, 1:2] * pos_w[..., 0] + t[:, 2:3] * pos_w[..., 1] + TILE_H / 2 + 0.0002)
    if level is not None:
        pos_w[..., 2] += level * (TILE_H + 0.0001)
    quat = _yaw_quat_deg(yaw_w)
    start = torch.cat([pos_w + origins[:, None], quat], -1)
    for j, tile in enumerate(tiles(env)):
        tile.write_root_pose_to_sim_index(root_pose=start[:, j], env_ids=ids)
        tile.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=device), env_ids=ids)
        tile.permanent_wrench_composer.reset(env_ids=ids)
    return start


class reset_pickup(ManagerTermBase):
    """Each copy's start: a target and its neighbours laid on the table, the arm at the bench's hover over the target
    (hover_pool.npz), and this episode's draws. `ranges` widen the draws from nominal (docs: "Reset events");
    `split` is train (anywhere) or eval (even-hand14's spots, each copy given one by `spot_of_env`).

    `low_share` (training): the shares of episodes that start low instead (the pool's low pose: the jaws over the tile,
    the tip at the close), open and with the jaws at the tile, and part-way down (the pool's mid pose, 25 mm, narrowed). Only for a target turned under LOW_TURN_DEG, as the
    hover's roll squares the jaws to an unturned tile. The policy's reference stays the hover's command."""

    LOW_TURN_DEG = 8.0

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        data = np.load(ASSETS / spec.POOL_FILE)
        self.train = torch.as_tensor(data["train"], device=env.device)
        self.eval = torch.as_tensor(data[spec.EVAL_HOVERS], device=env.device)
        self.eval_spot = torch.as_tensor(data[f"{spec.EVAL_HOVERS}_spot"], device=env.device)
        self.spot_rows = [torch.nonzero(self.eval_spot == s).flatten() for s in range(N_TILES)]
        self.servo = servo.load() if servo.SERVO_JSON.exists() else None
        self.spot_of_env = None             # evaluation sets it: a spot index per copy
        self.lay = None                     # evaluation: (ids, pool, laid, present) to the last three and each tile's level: other tiles, another place (scripted.py)
        self.lone = False                   # evaluation: the target alone, its neighbours parked
        self.generator = None               # evaluation seeds it

    def _u(self, lo, hi, *shape):
        return torch.rand(*shape, device=self.device, generator=self.generator) * (hi - lo) + lo

    def __call__(self, env, env_ids, split: str = "train", ranges: dict | None = None,
                 low_share: tuple[float, ...] = (0.0, 0.0, 0.0)):
        ids = _ids(env, env_ids)
        n, r = len(ids), ranges or {}
        ep = episode(env)

        # where: the pool's row (target xy and the hover over it), and the layout around it
        if split == "eval":
            spots = (self.spot_of_env[ids] if self.spot_of_env is not None
                     else torch.randint(0, N_TILES, (n,), device=self.device))
            rows = torch.stack([self.spot_rows[int(s)][torch.randint(0, len(self.spot_rows[int(s)]), (1,),
                                                                     device=self.device, generator=self.generator)]
                                for s in spots.tolist()]).flatten()
            pool = self.eval[rows]
            laid, present = layouts.even_hand(spots, jitter_m=r.get("lay_m", 0.0015), jitter_deg=r.get("lay_deg", 2.0),
                                              generator=self.generator, device=self.device)
            laid[:, 0, :2] = pool[:, :2]
            ep.spot[ids] = spots
            if self.lone:
                present[:, 1:] = False
            ep.level[ids] = 0.0
            if self.lay is not None:
                pool, laid, present, ep.level[ids] = self.lay(ids, pool, laid, present)
        else:
            pool = self.train[torch.randint(0, len(self.train), (n,), device=self.device)]
            laid, present = layouts.training_layouts(pool[:, :2], generator=self.generator)
            ep.spot[ids] = -1
        q_true = pool[:, 5:10]
        ep.hover_off[ids] = pool[:, 2:5]
        # the pool's rows are solved over config's table raised by `plane` (a pool built before it has none)
        ep.plane[ids] = pool[:, 20] if pool.shape[1] > 20 else torch.zeros(n, device=self.device)
        ep.present[ids] = present
        phase = torch.zeros(n, dtype=torch.long, device=self.device)
        if split != "eval" and sum(low_share) > 0:
            u = self._u(0, 1, n)
            edges = torch.tensor(low_share, device=self.device).cumsum(0)
            phase = torch.where(u < edges[-1], torch.searchsorted(edges, u.contiguous(), right=True) + 1, 0)
            turn = (laid[:, 0, 2] + 90.0) % 180.0 - 90.0
            ok = turn.abs() < self.LOW_TURN_DEG
            ok &= torch.where(phase == 3, torch.isfinite(pool[:, 15:20]).all(-1), torch.isfinite(pool[:, 10:15]).all(-1))
            phase = torch.where(ok, phase, torch.zeros_like(phase))
        q_start = torch.where((phase == 3)[:, None], pool[:, 15:20].nan_to_num(0.0),
                              torch.where((phase > 0)[:, None], pool[:, 10:15].nan_to_num(0.0), q_true))

        # the draws
        nominal_off = torch.tensor([ARM_CHECK_OFFSETS.get(j, 0.0) for j in ARM], device=self.device)
        ep.offsets[ids] = nominal_off + self._u(-1, 1, n, 5) * r.get("offset_deg", 0.0)
        ep.grip_shift[ids] = self._u(*r.get("grip_shift", (5.0, 5.0)), n)
        for k, j in enumerate(ARM):
            p = (self.servo or {}).get(j, {"band": 0.0, "lean": 0.0, "rate": 1.0})
            scale = r.get("servo_scale", 0.0)
            ep.band[ids, k] = p["band"] * self._u(1 - scale, 1 + scale, n)
            ep.lean[ids, k] = p["lean"] * self._u(1 - scale, 1 + scale, n)
            if spec.PACE == "demo":         # the rate anywhere between the smooth fit and the arm run's (DEMO_SERVO_RATE)
                ep.rate[ids, k] = self._u(*DEMO_SERVO_RATE[j], n)
            else:
                ep.rate[ids, k] = (p["rate"] * self._u(1 - scale, 1 + scale, n)).clamp(0.05, 1.0)
        if spec.PACE == "demo":
            lo, hi = DEMO_DELAY_STEPS
            ep.delay[ids] = torch.randint(lo, hi + 1, (n,), device=self.device, generator=self.generator)
        if spec.SERVO == "measured":
            scale = r.get("servo_scale", 0.0)
            for k, v in servo_response.table().items():
                ep.motor[k][ids] = torch.tensor(v, dtype=torch.float, device=self.device) * self._u(1 - scale, 1 + scale, n, 6)
        if spec.STICK:
            ep.stick[ids] = spec.STICK * torch.tensor(spec.STICK_DEG, device=self.device) * self._u(0.3, 1.5, n, 6)
        # a hover off its tile, for the policy to correct with pan and roll as the demos do (hover_pan_deg: training and the evaluation both)
        turn = torch.zeros(n, 5, device=self.device)
        turn[:, 0] = self._u(-1, 1, n) * r.get("hover_pan_deg", 0.0)
        turn[:, 4] = self._u(-1, 1, n) * r.get("hover_roll_deg", 0.0)
        q_true = q_true + turn
        # ... a low start is already corrected: turned too, its open jaws would begin inside the tile (4 deg is 14 mm at 0.2 m)
        q_start = q_start + turn * (phase == 0)[:, None]
        dz, slope = r.get("table_dz_m", 0.0), r.get("table_slope", 0.0)
        ep.table[ids] = torch.stack([self._u(-dz, dz, n), self._u(-slope, slope, n), self._u(-slope, slope, n)], -1)
        hover_grip = HOVER_GRIPPER + self._u(-1, 1, n) * r.get("hover_grip_pct", 0.0)

        # the arm: true joints at the hover (or the low start); the gripper at the hover opening (or the low start's)
        grip = torch.where((phase == 1) | (phase == 3), LOW_OPEN_PCT,
                           torch.where(phase == 2, LOW_AT_TILE_PCT, hover_grip))
        place_arm(env, ids, q_start, grip + ep.grip_shift[ids])
        ep.anchor[ids] = torch.cat([q_true - ep.offsets[ids], hover_grip[:, None]], -1)
        ep.start[ids] = torch.cat([q_start - ep.offsets[ids], grip[:, None]], -1)
        ep.start_phase[ids] = phase

        # the table (kinematic: its height and slope) and the LeKiwi's place against the arm
        origins = env.scene.env_origins[ids]
        t = ep.table[ids].clone()
        # the true table rides on the bench's, raised `plane` along base z: world z, to within 1% (the base's 8 deg tilt)
        t[:, 0] += ep.plane[ids]
        place_table(env, ids, t)
        lekiwi = env.scene["lekiwi"]
        pose = _t(lekiwi.data.default_root_pose)[ids].clone()
        pose[:, :3] += origins
        pose[:, 0] += self._u(-1, 1, n) * r.get("plate_x_m", 0.0)
        pose[:, 1] += self._u(-1, 1, n) * r.get("plate_y_m", 0.0)
        lekiwi.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)

        # the tiles: laid on the table, the absent ones parked far from the arm
        ep.tiles0_w[ids] = place_tiles(env, ids, laid, present, t, ep.plane[ids], ep.level[ids])

        ep.reset(ids)
        env.sim.forward()


# ------------------------------------------------------------------------------------------------------------------
# the arm's servos

class ServoJointAction(ActionTerm):
    """The policy's command, as the bench sends it, through the real servos.

    Each step the policy gives a change to each joint's command (readings' units), at most kin.STEP's; the command is kept
    inside the bench's joint limits and above its table floor (policy.tip_floor: FK of the command over config's table).
    The arm's servos then answer it as servo.py's fit says the real ones do: a deadband around the reading, a lean
    against gravity, and a rate (servo.Servo, batched), on the command sent ep.delay steps ago (0 unless
    SIMTWIN_PACE=demo; each joint's step is kin.STEP's). The gripper has no fitted servo: its command goes to the sim's
    drive, whose squeeze on a tile is what holds it.
    """

    cfg: ServoJointActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._f = frames(env)
        self._raw = torch.zeros(self.num_envs, 6, device=self.device)
        self.command = torch.zeros(self.num_envs, 6, device=self.device)       # readings' units
        self.setpoint = torch.zeros(self.num_envs, 5, device=self.device)      # the arm servos' (true degrees)
        self.floored = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.step = torch.tensor(kin.STEP, device=self.device)
        # the commands sent, newest first: the servos act on the one ep.delay steps back (SIMTWIN_PACE=demo)
        self.sent = torch.zeros(self.num_envs, MAX_DELAY_STEPS + 1, 5, device=self.device)
        # SIMTWIN_SERVO=measured: all six motors, stepped with the physics; readings' units
        self.motor_at = torch.zeros(self.num_envs, 6, device=self.device)
        self.sent6 = torch.zeros(self.num_envs, MOTOR_BACK_STEPS + 1, 6, device=self.device)
        self.going = torch.zeros(self.num_envs, 6, dtype=torch.bool, device=self.device)        # SIMTWIN_STICK: which are moving
        self.since = 0                                      # physics steps since the last command
        self.lo = torch.tensor([COMMAND_LIMITS[j][0] for j in JOINTS], device=self.device)
        self.hi = torch.tensor([COMMAND_LIMITS[j][1] for j in JOINTS], device=self.device)
        robot = self._asset
        limits = _t(robot.data.joint_pos_limits).clone()
        ids = self._f.joint_ids
        m = math.radians(SIM_LIMIT_MARGIN_DEG)
        arm_lo = torch.deg2rad(self.lo[:5]) - m
        arm_hi = torch.deg2rad(self.hi[:5]) + m
        limits[:, ids[:5], 0] = torch.minimum(limits[:, ids[:5], 0], arm_lo)
        limits[:, ids[:5], 1] = torch.maximum(limits[:, ids[:5], 1], arm_hi)
        robot.write_joint_position_limit_to_sim_index(limits=limits, warn_limit_violation=False)

    @property
    def action_dim(self):
        return 6

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self.command

    def _below_floor(self, cmd):
        tip = kin.pincer_tip(cmd[:, :5])
        return tip[:, 2] < bench_table_z(self._env, tip[:, :2]) - FLOOR_BELOW_M

    def process_actions(self, actions):
        self._raw[:] = actions
        last = self.command.clone()
        cmd = torch.minimum(torch.maximum(last + actions.clamp(-1, 1) * self.step, self.lo), self.hi)
        # policy.tip_floor: a step that would press the tip into the table is scaled back toward the last command
        below = self._below_floor(cmd)
        self.floored = below
        if below.any():
            lo = torch.zeros(self.num_envs, device=self.device)
            hi = torch.ones(self.num_envs, device=self.device)
            for _ in range(8):
                mid = (lo + hi) / 2
                trial = last + mid[:, None] * (cmd - last)
                bad = self._below_floor(trial)
                hi = torch.where(bad, mid, hi)
                lo = torch.where(bad, lo, mid)
            floored = last + lo[:, None] * (cmd - last)
            floored[:, 5] = cmd[:, 5]
            cmd = torch.where(below[:, None], floored, cmd)
        self.send(cmd)

    def send(self, cmd):
        """This step's command (n x 6, readings' units) to the servos, as given."""
        ep = episode(self._env)
        self.command[:] = cmd
        self.sent6 = torch.cat([cmd[:, None], self.sent6[:, :-1]], 1)
        self.since = 0
        self.sent = torch.cat([cmd[:, None, :5], self.sent[:, :-1]], 1)
        acting = self.sent[torch.arange(self.num_envs, device=self.device), ep.delay]
        # servo.Servo.step, batched, in true degrees, on the command the servos have now (the last one, or one late)
        e = acting + ep.offsets + ep.lean - self.setpoint
        move = e.abs() > ep.band
        self.setpoint += torch.where(move, ep.rate * (e - torch.sign(e) * ep.band), torch.zeros_like(e))

    def apply_actions(self):
        ep = episode(self._env)
        target = _t(self._asset.data.joint_pos_target).clone()
        ids = self._f.joint_ids
        if spec.SERVO == "measured":
            self._step_motors(target, ids, ep)
            return
        target[:, ids[:5]] = torch.deg2rad(self.setpoint)
        target[:, ids[5]] = arm_asset.GRIPPER_RAD_AT_0 + arm_asset.GRIPPER_RAD_PER_PCT * (self.command[:, 5] + ep.grip_shift)
        self._asset.set_joint_position_target_index(target=target)

    def _step_motors(self, target, ids, ep):
        """One physics step of servo_response.py's model. The sim's drives are given its speed as well as its place: they are
        damped to follow a still target 0.1 s late, which would be added to the lag the model already has."""
        dt = self._env.physics_dt
        back = torch.ceil((ep.motor["delay"] / dt).round() / self._env.cfg.decimation - self.since / self._env.cfg.decimation)
        back = back.clamp(0, MOTOR_BACK_STEPS).long()
        acting = self.sent6.gather(1, back[:, None])[:, 0]
        self.since += 1
        e = acting + ep.motor["lean"] - self.motor_at
        gap = torch.sign(e) * (e.abs() - ep.motor["band"]).clamp_min(0.0)
        if spec.STICK:
            over = e.abs() - ep.motor["band"]
            self.going = (over > ep.stick) | (self.going & (over > 0.1 * ep.stick))
            gap = torch.where(self.going, gap, torch.zeros_like(gap))
        most = ep.motor["top"] * dt
        move = torch.minimum(torch.maximum(gap * (1 - torch.exp(-ep.motor["rate"] * dt)), -most), most)
        self.motor_at += move
        self.setpoint[:] = self.motor_at[:, :5] + ep.offsets
        speed = torch.zeros_like(target)
        target[:, ids[:5]] = torch.deg2rad(self.setpoint)
        target[:, ids[5]] = arm_asset.GRIPPER_RAD_AT_0 + arm_asset.GRIPPER_RAD_PER_PCT * (self.motor_at[:, 5] + ep.grip_shift)
        speed[:, ids[:5]] = torch.deg2rad(move[:, :5]) / dt
        speed[:, ids[5]] = arm_asset.GRIPPER_RAD_PER_PCT * move[:, 5] / dt
        self._asset.set_joint_position_target_index(target=target)
        self._asset.set_joint_velocity_target_index(target=speed)

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = _ids(self._env, env_ids)
        ep = episode(self._env)
        self.motor_at[ids] = ep.start[ids]
        self.sent6[ids] = ep.start[ids, None]
        self.going[ids] = False
        self._raw[ids] = 0.0
        self.command[ids] = ep.start[ids]                   # the policy's first command: the start's reading
        self.sent[ids] = ep.start[ids, None, :5]
        self.setpoint[ids] = ep.start[ids, :5] + ep.offsets[ids]
        self.floored[ids] = False


@configclass
class ServoJointActionCfg(ActionTermCfg):
    class_type: type = ServoJointAction
    asset_name: str = "robot"


def action_term(env) -> ServoJointAction:
    return env.action_manager.get_term("arm")


# ------------------------------------------------------------------------------------------------------------------
# each step: what happened (the first termination term, so rewards and the rest read it)

class track(ManagerTermBase):
    """Update the episode's record from the scene, apply the test of the hold, and end it on success."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.geometry = None
        self.forces = None

    def __call__(self, env, hold_force_n: float = 0.0, hold_period: int = 9):
        ep, g = episode(env), Geometry(env)
        self.geometry = g
        fixed, moving, table = jaw_forces(env)
        self.forces = torch.stack([fixed, moving, table], -1)
        touching = (fixed > TOUCH_N) & (moving > TOUCH_N)
        cmd = action_term(env).command
        # the close: the first command under CLOSED_BELOW, and how high the tip was then
        closing = (cmd[:, 5] < CLOSED_BELOW) & ~ep.closed
        xy_err = g.target_xy_error()
        # the band is the bench's, measured as the bench does: FK of the readings, which puts the tip 4-7 mm below its
        # true place; truly at 5 mm the jaws (reaching 7-9 mm below kinematics.pincer_tip) are on the table
        ep.close_clearance = torch.where(closing, g.tip_clearance_readings, ep.close_clearance)
        ep.close_clearance_true = torch.where(closing, g.tip_clearance, ep.close_clearance_true)
        ep.close_xy_err = torch.where(closing, xy_err, ep.close_xy_err)
        self.just_closed = closing
        ep.closed |= closing
        # shoves (until the jaws start to close) and knocks
        ep.closing |= cmd[:, 5] < CLOSING_BELOW
        ep.shove_m = torch.where(ep.closing, ep.shove_m, torch.maximum(ep.shove_m, g.tile_moved[:, 0]))
        nb = ep.present.clone()
        nb[:, 0] = False
        moved = torch.where(nb, g.tile_moved, torch.zeros_like(g.tile_moved)).amax(-1)
        turned = torch.where(nb, g.tile_turned_deg, torch.zeros_like(g.tile_turned_deg)).amax(-1)
        ep.neighbour_m = torch.maximum(ep.neighbour_m, moved)
        self.newly_bumped = ~ep.neighbour_moved & ((moved > NEIGHBOUR_FREE_M) | (turned > NEIGHBOUR_FREE_DEG))
        ep.neighbour_moved |= self.newly_bumped
        ep.max_squeeze = torch.maximum(ep.max_squeeze, torch.minimum(fixed, moving))
        # grasp, lift, the stop rule's hold
        self.newly_grasped = touching & ~ep.grasped
        ep.grasped |= touching
        up = touching & (g.tile_lift[:, 0] > LIFT_TILE_M)
        self.newly_lifted = up & ~ep.lifted
        ep.lifted |= up
        ep.untouched_steps = torch.where(touching, torch.zeros_like(ep.untouched_steps), ep.untouched_steps + 1)
        holding = touching & (g.tile_lift[:, 0] > HELD_TILE_M) & (g.tip_clearance_readings >= LIFTED_M)
        ep.held_steps = torch.where(holding, ep.held_steps + 1, torch.zeros_like(ep.held_steps))
        success = ep.held_steps >= HOLD_STEPS
        # grip quality, kept from the hold's first step (where it was gripped, before the test shakes it)
        first = holding & (ep.held_steps == 1)
        if first.any():
            d = g.centre - g.tile_pos[:, 0]
            along = (d * g.tile_long[:, 0]).sum(-1).abs()
            top = g.tile_pos[:, 0] + g.tile_up[:, 0] * TILE_H / 2
            depth = ((top - g.tip) * g.tile_up[:, 0]).sum(-1).clamp(0.0, TILE_H)
            q_along = (1 - (along - GRIP_ALONG_FULL_M) / (GRIP_ALONG_ZERO_M - GRIP_ALONG_FULL_M)).clamp(0.0, 1.0)
            q_depth = (depth / GRIP_DEPTH_FULL_M).clamp(0.0, 1.0)
            q = (GRIP_QUALITY_FLOOR + (1 - GRIP_QUALITY_FLOOR) * q_along * q_depth)
            ep.quality = torch.where(first[:, None], torch.stack([along, depth, q], -1), ep.quality)
        # the test of the hold: a small push on the tile, a new direction every hold_period steps
        if hold_force_n > 0:
            redraw = holding & ((ep.held_steps % hold_period) == 1)
            if redraw.any():
                d = torch.randn(env.num_envs, 3, device=env.device)
                d = d / d.norm(dim=-1, keepdim=True)
                ep.hold_force = torch.where(redraw[:, None], d * hold_force_n, ep.hold_force)
            ep.hold_force = torch.where(holding[:, None], ep.hold_force, torch.zeros_like(ep.hold_force))
            tiles(env)[0].permanent_wrench_composer.set_forces_and_torques_index(
                forces=ep.hold_force[:, None], body_ids=[0], is_global=True)
        # how it ends (the other terms read these)
        self.dropped = ep.lifted & (ep.untouched_steps >= DROP_STEPS) & ~success
        # shoved off (before the jaws start to close; once they do, a tile tipped or pushed off ends as a drop or a time out)
        self.shoved = ~ep.closing & ((g.tile_moved[:, 0] > SHOVE_END_M) | (g.tile_tilt_deg[:, 0] > TIP_END_DEG))
        self.knocked = ep.neighbour_m > NEIGHBOUR_END_M
        ep.press_steps = torch.where(table > PRESS_END_N, ep.press_steps + 1, torch.zeros_like(ep.press_steps))
        self.pressed = ep.press_steps >= PRESS_STEPS
        bad = ~torch.isfinite(g.tile_pos).all(-1).all(-1) | ~torch.isfinite(g.reading).all(-1)
        bad |= g.tile_pos.abs().amax(-1).amax(-1) > 5.0
        self.unstable = bad
        self.success = success & ~bad
        # the outcome of each copy that ends now, first rule first
        ended = torch.stack([self.success, self.dropped, self.shoved, self.knocked, self.pressed, self.unstable], -1)
        code = torch.where(ended.any(-1), ended.float().argmax(-1), torch.full_like(ep.outcome, -1))
        timeout = env.episode_length_buf >= env.max_episode_length - 1
        code = torch.where((code < 0) & timeout, torch.full_like(code, OUTCOMES.index("time_out")), code)
        ep.outcome = code
        done = code >= 0
        if done.any() and getattr(env, "_pickup_logging", False):
            ids = torch.nonzero(done).flatten()
            ep.log.append({"env": ids.cpu(), "spot": ep.spot[ids].cpu(), "outcome": code[ids].cpu(),
                           "close_clearance": ep.close_clearance[ids].cpu(),
                           "close_clearance_true": ep.close_clearance_true[ids].cpu(), "close_xy": ep.close_xy_err[ids].cpu(),
                           "along": ep.quality[ids, 0].cpu(), "depth": ep.quality[ids, 1].cpu(),
                           "quality": ep.quality[ids, 2].cpu(), "shove": ep.shove_m[ids].cpu(),
                           "neighbour": ep.neighbour_m[ids].cpu(), "squeeze": ep.max_squeeze[ids].cpu(),
                           "steps": env.episode_length_buf[ids].cpu(),
                           "lone": (~ep.present[ids, 1:]).all(-1).cpu(), "start": ep.start_phase[ids].cpu(),
                           "closed": ep.closed[ids].cpu(), "grasped": ep.grasped[ids].cpu(),
                           "lifted": ep.lifted[ids].cpu(),
                           "off_tile": ep.hover_off[ids, :2].norm(dim=-1).cpu(), "up": ep.hover_off[ids, 2].cpu()})
        return self.success


def tracker(env) -> track:
    return env.termination_manager.get_term_cfg("success").func


def _ended(name):
    def term(env):
        return getattr(tracker(env), name)
    term.__name__ = name
    return term


dropped, shoved, knocked, pressed, unstable = (_ended(n) for n in ("dropped", "shoved", "knocked", "pressed", "unstable"))


# ------------------------------------------------------------------------------------------------------------------
# observations

def _geometry_now(env):
    """The scene as it is now (after any reset), for observations."""
    return Geometry(env)


def obs_joints(env):
    """The readings (degrees and percent, /90), their change from the hover, the command's (/10), and the tip's height
    as the bench measures it (FK of the readings over config's table, /0.05 m).

    The last is the close band's measure and needs nothing the arm lacks. Without it the randomised teacher closed at a
    steady true height while the bench's measure of it spread over 6-8 mm a spot, the readings' error under the zero
    offsets' ±1° (session 20261211_151246_simrl_eval_random)."""
    return kin.joint_inputs(readings(env), episode(env).anchor, action_term(env).command,
                            _geometry_now(env).tip_clearance_readings)


def obs_tool(env):
    """The tool's true pose in the base frame: position (/0.1 m) and two axes."""
    g = _geometry_now(env)
    return torch.cat([g.tool_p / 0.1, g.tool_R[:, :, 0], g.tool_R[:, :, 1], g.tip_clearance[:, None] / 0.05,
                      g.jaw_gap[:, None] / 0.03], -1)


def obs_tiles(env, neighbours: int = 4):
    """The target, and the `neighbours` nearest to it (or a far, absent placeholder), relative to the jaws."""
    g = _geometry_now(env)
    ep = episode(env)
    rel = g.tiles_in_jaws()
    rel = torch.cat([rel[..., :3] / 0.05, rel[..., 3:]], -1)
    target = torch.cat([rel[:, 0], g.tile_lift[:, :1] / 0.05], -1)
    dist = (g.tile_pos[:, 1:, :2] - g.tile_pos[:, :1, :2]).norm(dim=-1)
    dist = torch.where(ep.present[:, 1:], dist, torch.full_like(dist, 1e3))
    order = torch.argsort(dist, dim=1)[:, :neighbours]
    near = rel[:, 1:].gather(1, order[..., None].expand(-1, -1, rel.shape[-1]))
    there = ep.present[:, 1:].gather(1, order)
    near = torch.where(there[..., None], near, torch.zeros_like(near))
    return torch.cat([target, near.flatten(1), there.float()], -1)


def obs_progress(env):
    ep = episode(env)
    return torch.stack([ep.closed, ep.grasped, ep.lifted], -1).float()


def obs_privileged(env):
    """What only the simulator knows: contact forces and the episode's physics draws."""
    ep = episode(env)
    fixed, moving, table = jaw_forces(env)
    g = _geometry_now(env)
    return torch.cat([torch.stack([fixed, moving, table], -1).clamp(max=20.0) / 5.0, ep.offsets,
                      ep.motor["lean"][:, :5] if spec.SERVO == "measured" else ep.lean,
                      ep.grip_shift[:, None] / 5.0, ep.table * torch.tensor([100.0, 10.0, 10.0], device=env.device),
                      g.tile_moved[:, :1] / 0.005, ep.neighbour_m[:, None] / 0.005, ep.hold_force,
                      ep.held_steps[:, None].float() / HOLD_STEPS], -1)


# ------------------------------------------------------------------------------------------------------------------
# rewards (each is multiplied by its weight and the step's 1/30 s)

class approach(ManagerTermBase):
    """The jaws' centre moving toward the grasp point (the tile's centre, at the close-height band's middle), paid as
    progress (in `scale` steps, at most 1 a step) until the first grasp."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.full((env.num_envs,), float("nan"), device=env.device)
        self.previous_line = torch.full((env.num_envs,), float("nan"), device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = float("nan")
        self.previous_line[ids] = float("nan")

    def __call__(self, env, scale: float = 0.005, lineup_weight: float = 0.5):
        g, ep = tracker(env).geometry, episode(env)
        band = (CLOSE_BAND_M[0] + CLOSE_BAND_M[1]) / 2
        d = torch.hypot(g.target_xy_error(), g.tip_clearance_readings - band)
        progress = ((self.previous - d) / scale).clamp(-1, 1).nan_to_num(0.0)
        self.previous = d
        line = g.lineup()
        line_progress = ((line - self.previous_line) / 0.02).clamp(-1, 1).nan_to_num(0.0)
        self.previous_line = line
        return torch.where(ep.grasped, torch.zeros_like(d), progress + lineup_weight * line_progress)


class close_progress(ManagerTermBase):
    """The gripper command's fall while the jaws are in place to close (their centre within CLOSE_XY_M of the tile's,
    the tip under the band's top + 3 mm by the bench's measure), before the close. Paid on new lows only, in
    `scale`-point steps, so opening and closing again earns nothing."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.lowest = torch.full((env.num_envs,), float("nan"), device=env.device)

    def reset(self, env_ids=None):
        self.lowest[slice(None) if env_ids is None else env_ids] = float("nan")

    def __call__(self, env, scale: float = 5.0):
        t, ep = tracker(env), episode(env)
        g = t.geometry
        cmd = action_term(env).command[:, 5]
        in_place = (g.target_xy_error() < CLOSE_XY_M) & (g.tip_clearance_readings < CLOSE_BAND_M[1] + 0.003) \
            & ~ep.grasped & (~ep.closed | t.just_closed)
        gain = torch.relu(self.lowest - cmd).nan_to_num(0.0) / scale
        self.lowest = torch.where(in_place, torch.fmin(self.lowest, cmd), self.lowest)
        self.lowest = torch.where(in_place & self.lowest.isnan(), cmd, self.lowest)
        return torch.where(in_place, gain.clamp(max=2.0), torch.zeros_like(gain))


def close_height(env, below_m: float = 0.003, above_m: float = 0.007, margin_m: float = 0.0):
    """Paid once, at the close: 1 with the tip `margin_m` inside the band over the tile, falling to 0 `below_m` under
    the band or `above_m` over it, 0 if the jaws aren't over the tile."""
    t, ep = tracker(env), episode(env)
    c = ep.close_clearance
    lo, hi = CLOSE_BAND_M
    lo_full, hi_full = lo + margin_m, hi - margin_m
    score = (1 - torch.relu(lo_full - c) / (below_m + margin_m) - torch.relu(c - hi_full) / (above_m + margin_m)).clamp(0, 1)
    over = ep.close_xy_err < CLOSE_XY_M
    return torch.where(t.just_closed & over, score.nan_to_num(0.0), torch.zeros_like(c))


class close_still(ManagerTermBase):
    """Paid once, at the close: 1 with the tip still by the bench's measure (FK of the readings), falling to 0 at
    `speed_m` a step; 0 if the jaws aren't over the tile. The teacher closed on the way down, 1-4 mm a step, so a step
    early or late moved its close by as much (model_500, 20261211_164214_simrl_eval_random); the bench settles first."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.full((env.num_envs,), float("nan"), device=env.device)

    def reset(self, env_ids=None):
        self.previous[slice(None) if env_ids is None else env_ids] = float("nan")

    def __call__(self, env, speed_m: float = 0.003):
        t, ep = tracker(env), episode(env)
        h = t.geometry.tip_clearance_readings
        score = (1 - (h - self.previous).abs() / speed_m).clamp(0, 1).nan_to_num(0.0)
        self.previous = h.clone()
        return torch.where(t.just_closed & (ep.close_xy_err < CLOSE_XY_M), score, torch.zeros_like(score))


def milestones(env):
    """Grasp (1) and lift (2), once each."""
    t = tracker(env)
    return t.newly_grasped.float() + 2 * t.newly_lifted.float()


class lift(ManagerTermBase):
    """While both jaws hold the target: its new highs off the table, in `scale` steps, up to `top`. Paid once per
    height: paid every step for the height (the first version), holding a tile at 30 mm all episode earned more than a
    clean pick, which ends the episode (session 20261211_132742_simrl_nominal)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.best = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.best[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, scale: float = 0.005, top: float = 0.080):
        t = tracker(env)
        f = t.forces
        touching = (f[:, 0] > TOUCH_N) & (f[:, 1] > TOUCH_N)
        h = torch.where(touching, t.geometry.tile_lift[:, 0].clamp(0, top), torch.zeros_like(self.best))
        gain = torch.relu(h - self.best) / scale
        self.best = torch.maximum(self.best, h)
        return gain.clamp(max=2.0)


def success(env):
    """Once, at a clean pick: scaled by the grip's quality."""
    t, ep = tracker(env), episode(env)
    return torch.where(t.success, ep.quality[:, 2], torch.zeros_like(ep.quality[:, 2]))


class growth(ManagerTermBase):
    """The growth of something that only grows (a tile's move past what's free, in mm), paid once as it grows."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.previous[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, what: str, free_m: float):
        value = (getattr(episode(env), what) - free_m).clamp_min(0.0) * 1000
        out = value - self.previous
        self.previous = value
        return out


def bumped(env):
    return tracker(env).newly_bumped.float()


def squeeze(env, cap_n: float = 10.0, span_n: float = 10.0):
    f = tracker(env).forces
    return ((torch.minimum(f[:, 0], f[:, 1]) - cap_n) / span_n).clamp(0, 1)


def table_press(env):
    f = tracker(env).forces
    return ((f[:, 2] - TABLE_FREE_N) / TABLE_SPAN_N).clamp(0, 1)


def failed(env):
    t = tracker(env)
    return (t.dropped | t.shoved | t.knocked | t.pressed).float()


def action_rate(env):
    am = env.action_manager
    return (am.action - am.prev_action).square().sum(-1)


def joint_speed(env):
    f = frames(env)
    return _t(env.scene["robot"].data.joint_vel)[:, f.joint_ids[:5]].square().sum(-1)


# --- SIMTWIN_PACE=demo: move as the fwd demos do (owner, 2026-12-22; sim_twin/rl/README.md "The demo pace") ---
TURN = [0, 4]                   # shoulder pan and wrist roll in the action


def turn_reversal(env):
    """Pan or roll turned back: the product of this step's and the last step's action where their signs differ. The demos
    correct a hover with 2-5 deg of pan and roll and never turn back (0 reversals in 70 fwd episodes); the arm's swing on
    2026-12-22 was 15 reversals in 10 steps. A steady correction costs nothing."""
    am = env.action_manager
    return torch.relu(-(am.action[:, TURN] * am.prev_action[:, TURN])).sum(-1)


def turn_after_close(env):
    """Degrees of pan and roll commanded after the close: the demos lift without turning (pan 0, roll a few degrees)."""
    a = action_term(env)
    moved = (env.action_manager.action[:, TURN].clamp(-1, 1).abs() * a.step[TURN]).sum(-1)
    return torch.where(episode(env).closed, moved, torch.zeros_like(moved))


class lift_drift(ManagerTermBase):
    """After the close, the tip's farthest distance toward or away from the base from where it closed (FK of the
    readings, mm) past `free_mm`, paid once as it grows. The demos lift straight up (3 mm outward, p90 7). Charged only
    inward (the first version), the demo-paced teacher swung 91 mm outward instead of folding back
    (sessions/20261223_160000_simrl_demo_nominal_eval; the fold-back: sessions/20261222_230000_simrl_clips_current)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.r0 = torch.full((env.num_envs,), float("nan"), device=env.device)
        self.paid = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.r0[ids] = float("nan")
        self.paid[ids] = 0.0

    def __call__(self, env, free_mm: float = 7.0):
        tip = kin.pincer_tip(readings(env)[:, :5])
        r = tip[:, :2].norm(dim=-1) * 1000
        closed = episode(env).closed
        self.r0 = torch.where(closed & ~torch.isfinite(self.r0), r, self.r0)
        drift = torch.where(closed & torch.isfinite(self.r0), (r - self.r0).abs(), torch.zeros_like(r))
        owed = torch.maximum((drift - free_mm).clamp_min(0.0), self.paid)
        out = owed - self.paid
        self.paid = owed
        return out


class lift_overshoot(ManagerTermBase):
    """After the close, the tip's highest clearance past `top_m` (mm), paid once as it grows. Success asks 60 mm held
    1.5 s, as on the arm; nothing charged the hold, and the demo-paced teacher carried the tile 192 mm up in it."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.paid = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.paid[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, top_m: float = 0.075):
        h = tracker(env).geometry.tip_clearance_readings
        over = torch.where(episode(env).closed, (h - top_m).clamp_min(0.0) * 1000, torch.zeros_like(h))
        owed = torch.maximum(over, self.paid)
        out = owed - self.paid
        self.paid = owed
        return out


def pace_excess(env, free_deg: float = 1.0):
    """The arm joints' commanded degrees this step, summed, past `free_deg`: the fwd demos move 0.6-1.0 deg a step
    (p10-p90, readings); at the step cap alone the demo-paced teacher moved 4.1 and shut the jaws at 0.7 s, not 8."""
    a = action_term(env)
    moved = (env.action_manager.action[:, :5].clamp(-1, 1).abs() * a.step[:5]).sum(-1)
    return (moved - free_deg).clamp_min(0.0)


def action_rate_joint(env, weights: tuple = (1.0,) * 6):
    """action_rate with a weight per joint (config.JOINTS order): pan and roll's changes cost more."""
    am = env.action_manager
    w = torch.as_tensor(weights, device=am.action.device, dtype=am.action.dtype)
    return ((am.action - am.prev_action).square() * w).sum(-1)


def command_at_limit(env):
    """The command pressed against the bench's joint limits (degrees past 2 short of them)."""
    a = action_term(env)
    over = torch.relu(a.command - (a.hi - 2.0)) + torch.relu((a.lo + 2.0) - a.command)
    return over[:, :5].sum(-1)



# Every reward finite: a copy whose physics blew up (it ends "unstable" this step) can carry NaN geometry into a term,
# and one NaN reward stops RSL-RL (session 20261211_134903_simrl_nominal, iteration 131).
def _finite(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        return fn(*args, **kwargs).nan_to_num(0.0, posinf=0.0, neginf=0.0)
    return wrapped


for _name in ("close_height", "milestones", "success", "bumped", "squeeze", "table_press", "failed", "action_rate",
              "joint_speed", "command_at_limit", "turn_reversal", "turn_after_close", "action_rate_joint",
              "pace_excess"):
    globals()[_name] = _finite(globals()[_name])
for _cls in (approach, close_progress, close_still, lift, growth, lift_drift, lift_overshoot):
    _cls.__call__ = _finite(_cls.__call__)
