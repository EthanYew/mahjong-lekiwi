"""Checks of the pickup task before training: that the physics can pick a tile at all, and that the task sees it.

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.check --num_envs 14 [--random] [--steps 300]

A scripted pick at each of even-hand14's spots (one copy each): from the hover, the tool point straight down over the
tile to a tip CLOSE_AT_M above the grasp point (the bench's IK, true joints, less the episode's offsets as the
commands are readings), the gripper commanded shut, then straight up. It prints what the task's tracker records: the
close height, the grasp, the lift, how the episode ended and its grip quality, and the step's time.
"""
import argparse
import json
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
parser.add_argument("--touches", type=Path, help="a touch_test.py session: the arm at each of its touches (readings plus the arm "
                    "check's offsets), and how far the jaws' lowest point is from the mat there. On the arm that was 0")
parser.add_argument("--control", choices=["still", "narrow"], help="no pick: 1.5 s holding the hover, or only narrowing the jaws to "
                    "NARROW_TO; which tiles move, and from what start height (the evaluation's draws)")
add_launcher_args(parser)
args = parser.parse_args()
CONTROL_STEPS, NARROW_TO = 45, 14.0


def main():
    import gymnasium as gym
    import numpy as np
    import torch

    import sim_twin.rl.tasks  # noqa: F401
    from mahjong import config, kinematics
    from sim_twin.rl import env_cfg as cfgs, mdp

    task = "Mahjong-Pickup-FaceDown-SO101" if args.random else "Mahjong-Pickup-FaceDown-SO101-Nominal"
    cfg = (cfgs.PickupRandomEnvCfg if args.random else cfgs.PickupEnvCfg)()
    touches = None
    if args.touches:
        events = [json.loads(line) for line in (args.touches / "events.jsonl").read_text().splitlines()]
        undone = {e["n"] for e in events if e["type"] == "touch_undone"}
        touches = [e for e in events if e["type"] == "touch" and e.get("n") not in undone]
        args.num_envs = len(touches)
    cfg.scene.num_envs = args.num_envs
    cfg.events.reset.params["split"] = "train" if args.low else "eval"
    if args.low:
        cfg.events.reset.params["low_share"] = (1.0, 0.0, 0.0) if args.low == "open" else (0.0, 1.0, 0.0)
    if args.control:
        from sim_twin.rl.evaluate import eval_ranges
        cfg.events.reset.params["ranges"] = eval_ranges(cfgs.PickupRandomEnvCfg().events.reset.params.get("ranges"), 0.3, 0.001)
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
        if touches:
            touch_heights(env, touches)
            return
        if args.control:
            control(env, args.control == "narrow")
            return
        if args.jaws:
            for path, lowest in jaw_colliders(env):
                print(f"{path} lowest above the grasp point {(lowest[:6] * 1000).round().tolist()} mm; "
                      f"tip {(g.tip_clearance[:6] * 1000).round().tolist()}")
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
            obs, rew, term_, trunc, info = env.step(action.float())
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


def control(env, narrow):
    """Hold the hover, or narrow the jaws and nothing else, and report the tiles that moved. Nothing here is a pick, so a
    knock is the start's fault, not a policy's."""
    import torch

    from sim_twin.rl import mdp

    ep, n = mdp.episode(env), env.num_envs
    spot = ep.spot.clone()
    start = mdp.Geometry(env).tip_clearance_readings.clone() * 1000
    first = torch.full((n,), -1, device=env.device)                 # the step a neighbour first moved 1 mm
    most = torch.zeros(n, device=env.device)
    live = torch.ones(n, dtype=torch.bool, device=env.device)
    ended = torch.full((n,), -1, device=env.device)
    ep.log.clear()
    for step in range(CONTROL_STEPS):
        a = torch.zeros(n, 6, device=env.device)
        if narrow:
            a[:, 5] = ((NARROW_TO - mdp.action_term(env).command[:, 5]) / mdp.GRIPPER_STEP_PCT).clamp(-1, 1)
        env.step(a)
        for e in ep.log:                                            # a copy that ended was reset: its last values are here
            k = e["env"].to(env.device)
            new = live[k]
            most[k[new]] = torch.maximum(most[k[new]], e["neighbour"].to(env.device)[new])
            ended[k[new]] = e["outcome"].to(env.device)[new]
            first[k[new]] = torch.where(first[k[new]] < 0, step, first[k[new]])
            live[k] = False
        ep.log.clear()
        most = torch.where(live, torch.maximum(most, ep.neighbour_m), most)
        first = torch.where(live & (first < 0) & (ep.neighbour_m > 0.001), step, first)
    moved = most > 0.001
    print(f"control {'narrow' if narrow else 'still'}: {n} copies, neighbour moved over 1 mm in {int(moved.sum())}, over 5 mm "
          f"in {int((ended == mdp.OUTCOMES.index('knocked')).sum())}; endings "
          f"{ {mdp.OUTCOMES[int(c)]: int((ended == c).sum()) for c in ended.unique() if c >= 0} }")
    for lo, hi in ((-50, 18), (18, 22), (22, 26), (26, 90)):
        i = (start >= lo) & (start < hi)
        print(f"  start {lo} to {hi} mm (readings): {int((moved & i).sum())}/{int(i.sum())} moved")
    print("  by spot", {f"S{s + 1}": int((moved & (spot == s)).sum()) for s in range(mdp.N_TILES) if (moved & (spot == s)).any()},
          "; first at step", first[moved].float().quantile(torch.tensor([0.1, 0.5, 0.9], device=env.device)).tolist() if moved.any() else None)


def touch_heights(env, touches):
    """The arm at each recorded touch: where the jaws' lowest point and the pincer tip are over the twin's mat. The real
    jaws were on the mat, so the lowest point should be at 0: below it, the twin's mat is too high for the arm."""
    import numpy as np
    import torch

    from mahjong import config
    from sim_twin import spec
    from sim_twin.rl import mdp

    ids = torch.arange(env.num_envs, device=env.device)
    ep = mdp.episode(env)
    reading = torch.tensor([[t["joints"][j] for j in config.JOINTS] for t in touches], device=env.device, dtype=torch.float32)
    mdp.place_arm(env, ids, reading[:, :5] + ep.offsets, reading[:, 5] + ep.grip_shift)
    env.sim.forward()
    env.scene.update(0.0)
    points = []
    lowest = torch.stack([h for _, h in jaw_colliders(env, points)]).amin(0) + mdp.GRASP_ABOVE_TABLE_M
    world = torch.stack(points)                                      # colliders x copies x 3: each one's lowest point
    contact = world[world[..., 2].argmin(0), ids].cpu().numpy()
    base = (contact - spec.base_position()) @ spec.base_rotation()   # base_to_world's inverse
    G = np.column_stack([np.ones(len(base)), base[:, :2]])
    plane = np.linalg.lstsq(G, base[:, 2], rcond=None)[0]
    left = (base[:, 2] - G @ plane) * 1000
    tip = mdp.Geometry(env).tip_clearance + mdp.GRASP_ABOVE_TABLE_M
    low_mm, tip_mm = (1000 * lowest).cpu().numpy(), (1000 * tip).cpu().numpy()
    for t, a, b in zip(touches, low_mm, tip_mm, strict=True):
        print(f"touch {t['n']:2d} {t['spot']:3s} jaws' lowest {a:+5.1f} mm over the mat, pincer tip {b:+5.1f}")
    print(f"{len(touches)} touches: jaws' lowest median {np.median(low_mm):+.1f} mm ({low_mm.min():+.1f} to {low_mm.max():+.1f}), "
          f"pincer tip {np.median(tip_mm):+.1f} ({tip_mm.min():+.1f} to {tip_mm.max():+.1f})")
    print(f"the mat through the jaws' lowest points, base frame: z0 {plane[0]:.4f} slope_x {plane[1]:.4f} slope_y {plane[2]:.4f}, "
          f"rms {np.sqrt((left ** 2).mean()):.2f} mm, worst {np.abs(left).max():.2f}")


def jaw_colliders(env, points=None):
    """Each collider of the jaws: (its prim, its lowest point's height above the grasp point in every copy, m). points: a list
    to add each one's lowest point to (copies x 3, the copy's frame)."""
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
    out = []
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
            if points is not None:
                points.append(world[torch.arange(len(pos), device=env.device), world[..., 2].argmin(-1)])
            lowest = world[..., 2].amin(-1) - mdp.table_z_w(env, world[:, :1, :2])[:, 0] - mdp.GRASP_ABOVE_TABLE_M
            out.append((f"{link}: {prim.GetPath()} ({prim.GetTypeName()}, {len(pts)} points)", lowest))
    return out


if __name__ == "__main__":
    main()
