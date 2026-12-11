"""Checks of the pickup task before training: that the physics can pick a tile at all, and that the task sees it.

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.check --num_envs 14 [--random] [--steps 300]

A scripted pick at each of even-hand14's spots (one copy each): from the hover, the tool point straight down over the
tile to a tip CLOSE_AT_M above the grasp point (the bench's IK, true joints, less the episode's offsets as the
commands are readings), the gripper commanded shut, then straight up. It prints what the task's tracker records: the
close height, the grasp, the lift, how the episode ended and its grip quality, and the step's time.
"""
import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=14)
parser.add_argument("--random", action="store_true", help="the randomised task (else nominal)")
parser.add_argument("--steps", type=int, default=240)
parser.add_argument("--aim", type=float, default=0.004, help="aim the tile this far toward the moving jaw")
parser.add_argument("--trace", type=int, help="print this copy's every step")
parser.add_argument("--narrow", type=float, default=12.0, help="the gripper reading to narrow to before going down")
parser.add_argument("--close-at", type=float, default=0.010, help="the tip's height above the grasp point to close at")
parser.add_argument("--low", choices=["open", "tile"],
                    help="start every copy at a training low start (open, or the jaws at the tile) and just close and lift")
parser.add_argument("--speed", type=int, default=0, help="time only: this many steps of zero actions, no script")
parser.add_argument("--jaws", action="store_true", help="where each jaw collider's lowest point is against the tip")
add_launcher_args(parser)
args = parser.parse_args()


def main():
    import gymnasium as gym
    import numpy as np
    import torch

    import sim_twin.rl.tasks  # noqa: F401
    from mahjong import config, kinematics
    from sim_twin.rl import env_cfg as cfgs, mdp

    task = "Mahjong-Pickup-FaceDown-SO101" if args.random else "Mahjong-Pickup-FaceDown-SO101-Nominal"
    cfg = (cfgs.PickupRandomEnvCfg if args.random else cfgs.PickupEnvCfg)()
    cfg.scene.num_envs = args.num_envs
    cfg.events.reset.params["split"] = "train" if args.low else "eval"
    if args.low:
        cfg.events.reset.params["low_share"] = (1.0, 0.0, 0.0) if args.low == "open" else (0.0, 1.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg).unwrapped
        term = env.event_manager.get_term_cfg("reset").func
        term.spot_of_env = torch.arange(env.num_envs, device=env.device) % mdp.N_TILES
        term.generator = torch.Generator(device=env.device).manual_seed(0)      # the same draws every run
        env._pickup_logging = True
        robot = env.scene["robot"]
        print("joints", robot.joint_names, "bodies", robot.body_names)
        print("stiffness", mdp._t(robot.data.joint_stiffness)[0].tolist())
        print("damping", mdp._t(robot.data.joint_damping)[0].tolist())
        print("effort", mdp._t(robot.data.joint_effort_limits)[0].tolist())
        print("limits", mdp._t(robot.data.joint_pos_limits)[0].tolist())
        env.reset()
        n = env.num_envs
        zeros = torch.zeros(n, 6, device=env.device)
        if args.speed:
            for _ in range(10):
                env.step(zeros)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(args.speed):
                env.step(zeros)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / args.speed
            print(f"{n} copies: {dt * 1000:.1f} ms a step, {n / dt:.0f} steps/s")
            return
        ep = mdp.episode(env)
        g = mdp.Geometry(env)
        if args.jaws:
            jaw_colliders(env, g)
            return
        print("at the hover: tip clearance (mm)", (g.tip_clearance * 1000).round().tolist())
        print("  jaws' centre to tile (mm)", (g.target_xy_error() * 1000).round().tolist())
        print("  line-up", g.lineup().round(decimals=2).tolist(), "jaw gap (mm)", (g.jaw_gap * 1000).round().tolist())
        print("  target in jaws (mm)", (g.target_in_jaws() * 1000).round().tolist())

        closing = g.closing[:, :2].tolist()

        corr = np.zeros((n, 2))
        corr_z = np.zeros(n)
        fixes = [0] * n

        def plan(offset_m, only=None):
            """Per copy: the command (readings) with the grip point over the target, AIM_M toward the moving jaw (at
            the grip point the fixed jaw's face is at the tile's side; the closing jaw slides the tile onto it), the tip
            offset_m above the grasp point. The grip point is off the tool point by an amount that turns with the
            wrist, so the tool's target is corrected until the planned pose's grip point lands."""
            out = []
            for k in range(n) if only is None else [only]:
                want = np.array(g.tile_pos[k, 0, :2].tolist()) - args.aim * np.array(closing[k]) + corr[k]
                aim, q = want.copy(), None
                for _ in range(4):
                    q, _ = kinematics.hover_command(float(aim[0]), float(aim[1]), offset_m + corr_z[k], 0.0)
                    if q is None:
                        break
                    qa = {j: q[j] for j in config.ARM_JOINTS}
                    qa["wrist_roll"] = ep.anchor[k, 4].item() + ep.offsets[k, 4].item()
                    grip = mdp.kin.point_in_tool(torch.tensor([[qa[j] for j in config.ARM_JOINTS]], dtype=torch.float64),
                                                 mdp.GRIP_POINT_TOOL)[0, :2].numpy()
                    aim = aim + (want - grip)
                anchor = ep.anchor[k].tolist()
                if q is None:
                    print(f"copy {k}: no pose with the tip {offset_m * 1000:.0f} mm over the tile")
                    out.append(anchor)
                    continue
                arm = [q[j] - ep.offsets[k, i].item() for i, j in enumerate(config.ARM_JOINTS)]
                arm[4] = anchor[4]      # the hover's roll: the jaws already square to a square tile
                out.append(arm + [anchor[5]])
            return torch.tensor(out, device=env.device)

        stage_m = 0.030                 # the hover's height: the jaws reach 7-9 mm below the tip, the tile top is 15 mm up
        stage, down, up = plan(stage_m), plan(args.close_at), plan(0.09)
        a = mdp.action_term(env)
        # per copy: 0 narrow the jaws at the hover (the real DAgger demos do, for the neighbours), 1 to the hover height
        # correcting what the grip point misses there, 2 straight down, 3 close, 4 up
        phase = torch.zeros(n, dtype=torch.long, device=env.device)
        since = torch.zeros(n, dtype=torch.long, device=env.device)
        if args.low:
            down = ep.start.clone()
            phase[:] = 3
            print("low starts:", torch.nonzero((ep.start - ep.anchor).abs().amax(-1) > 0.5).flatten().tolist())
        names = ["narrow", "stage", "down", "close", "up"]
        down_fixes = [0] * n
        t0 = time.time()
        for step in range(args.steps):
            cmd = a.command.clone()
            goal = torch.where((phase == 0)[:, None], ep.anchor, stage)
            goal = torch.where((phase >= 2)[:, None], down, goal)
            goal = torch.where((phase >= 4)[:, None], up, goal)
            goal[:, 5] = torch.where(phase >= 3, 0.0, args.narrow)
            reached = (goal - cmd).abs().amax(-1) < 0.05
            settled = reached & (since > 15)          # the servos lag their commands: wait for the arm
            # closed loop, as the bench's measured correction: once settled, move by what the grip point missed
            gnow = mdp.tracker(env).geometry
            for k in torch.nonzero((phase == 1) & settled).flatten().tolist():
                want_k = np.array(gnow.tile_pos[k, 0, :2].tolist()) - args.aim * np.array(closing[k])
                err = want_k - np.array(gnow.centre[k, :2].tolist())
                err_z = stage_m - float(gnow.tip_clearance[k])
                if (np.hypot(*err) > 0.0015 or abs(err_z) > 0.0015) and fixes[k] < 4:
                    fixes[k] += 1
                    corr[k] += err
                    corr_z[k] += err_z
                    stage[k] = plan(stage_m, only=k)[0]
                    down[k] = plan(args.close_at, only=k)[0]
                    settled[k] = False
                    since[k] = 0
            for k in torch.nonzero((phase == 2) & settled).flatten().tolist():
                err_z = args.close_at - float(gnow.tip_clearance[k])
                if abs(err_z) > 0.0015 and down_fixes[k] < 2:
                    down_fixes[k] += 1
                    corr_z[k] += err_z
                    down[k] = plan(args.close_at, only=k)[0]
                    settled[k] = False
                    since[k] = 0
            advance = ((phase == 0) & reached) | (((phase == 1) | (phase == 2)) & settled) | ((phase == 3) & (since > 20))
            phase = phase + advance.long()
            since = torch.where(advance, torch.zeros_like(since), since + 1)
            action = ((goal - cmd) / mdp.action_term(env).step).clamp(-1, 1)
            finished = torch.zeros(n, dtype=torch.bool, device=env.device)
            for e in ep.log:
                finished[e["env"].to(env.device)] = True
            action[finished] = 0.0          # each copy's first episode only: the plan was made for it
            obs, rew, term_, trunc, info = env.step(action)
            if args.trace is not None and not finished[args.trace]:
                k, t = args.trace, mdp.tracker(env)
                gk = t.geometry
                print(f"  [{k}] {step:3d} {names[int(phase[k])]:6s} cmd {a.command[k, 5]:5.1f} grip {gk.reading[k, 5]:5.1f} "
                      f"tip {gk.tip_clearance[k] * 1000:5.1f} forces {t.forces[k].round(decimals=1).tolist()} "
                      f"lift {gk.tile_lift[k, 0] * 1000:5.1f} moved {gk.tile_moved[k, 0] * 1000:4.1f} "
                      f"tilt {gk.tile_tilt_deg[k, 0]:4.1f} in jaws {(gk.target_in_jaws()[k] * 1000).round().tolist()} "
                      f"held {int(ep.held_steps[k])}")
                rm = env.reward_manager
                terms = {nm: round(float(rm._step_reward[k, i]), 2) for i, nm in enumerate(rm._term_names)
                         if float(rm._step_reward[k, i]) != 0.0}
                print(f"       rewards {terms} tip_r {gk.tip_clearance_readings[k] * 1000:.1f} xy {gk.target_xy_error()[k] * 1000:.1f}")
            if args.trace is None and (step % 10 == 0 or term_.any()):
                t = mdp.tracker(env)
                print(f"step {step:3d} {[names[int(p)] for p in phase[:4]]} tip {t.geometry.tip_clearance[:4].mul(1000).round().tolist()} mm "
                      f"forces {t.forces[:2].round(decimals=2).tolist()} lift {t.geometry.tile_lift[:4, 0].mul(1000).round().tolist()} "
                      f"held {ep.held_steps[:4].tolist()} reward {rew[:4].round(decimals=2).tolist()}")
            if finished.all():
                break
        print(f"{(time.time() - t0) / (step + 1) * 1000:.0f} ms a step")
        seen = set()
        for e in ep.log:
            for k in range(len(e["outcome"])):
                if int(e["env"][k]) in seen:
                    continue
                seen.add(int(e["env"][k]))
                print({key: (round(float(v[k]), 4) if v.dtype.is_floating_point else int(v[k])) for key, v in e.items()},
                      mdp.OUTCOMES[int(e["outcome"][k])])
        _ = np


def jaw_colliders(env, g):
    """Each collider of the jaws: its lowest point's height above the grasp point, beside the pincer tip's."""
    import numpy as np
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab.sim import SimulationContext
    from isaaclab.utils.math import quat_apply
    from sim_twin.rl import mdp

    stage = SimulationContext.instance().stage
    cache = UsdGeom.XformCache()
    robot = env.scene["robot"]
    f = mdp.frames(env)
    for link, body in (("gripper", f.gripper_body), ("moving_jaw_so101_v1", f.moving_body)):
        link_prim = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/{link}")
        T_link = np.array(cache.GetLocalToWorldTransform(link_prim)).T
        pos = mdp._t(robot.data.body_pos_w)[:, body]
        quat = mdp._t(robot.data.body_quat_w)[:, body]
        for prim in Usd.PrimRange(link_prim):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if prim.IsA(UsdGeom.Mesh):
                pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
            else:
                lo, hi = UsdGeom.Boundable(prim).ComputeLocalBound(0, "default").GetRange().GetMin(), \
                    UsdGeom.Boundable(prim).ComputeLocalBound(0, "default").GetRange().GetMax()
                pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            T = np.linalg.inv(T_link) @ np.array(cache.GetLocalToWorldTransform(prim)).T
            local = (T[:3, :3] @ pts.T).T + T[:3, 3]                  # in the link frame
            local_t = torch.tensor(local, dtype=torch.float32, device=env.device)
            world = pos[:, None] + quat_apply(quat[:, None].expand(-1, len(local), -1), local_t[None].expand(len(pos), -1, -1))
            world = world - env.scene.env_origins[:, None]
            lowest = world[..., 2].amin(-1) - mdp.table_z_w(env, world[:, :1, :2])[:, 0] - mdp.GRASP_ABOVE_TABLE_M
            print(f"{link}: {prim.GetPath()} ({prim.GetTypeName()}, {len(pts)} points) lowest above the grasp point "
                  f"{(lowest[:6] * 1000).round().tolist()} mm; tip {(g.tip_clearance[:6] * 1000).round().tolist()}")


if __name__ == "__main__":
    main()
