"""The scripted pick (mahjong/scripted_pick.py) in the simulator: how good is a script? (Gate 2; no policy, no training)

    export SIMTWIN_MAT=contact SIMTWIN_SERVO=measured SIMTWIN_PACE=demo SIMTWIN_HOVERS=measured|wide
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.scripted [--per-spot 32] [--seed 0] [--scan-mm 3] [--fault high] --out FILE

The picker gets what the arm would give it: the readings, the tile where a scan would put it (up to --scan-mm off, its turn the layout's,
not its own) and nothing else. The starts, tiles, motors, friction and mat are the evaluation's draws, the jaws' opening what it read on
tiles between 2026-12-24 and 12-26 (replay_real.held_shift).

A pick is clean when it holds the tile up for 1.5 s AND passes what the simulator can't be trusted to punish: closed at or under 5 mm (over it the arm
loses tiles the simulator holds), the tile not moved over 5 mm or turned over 10 degrees before the close, no neighbour moved over 5 mm, the
mat not pushed harder than the arm's own good picks do (PUSH_N), one close and no erratic command (demo_ref.screen). --fault does it wrong on purpose; every one must come out unclean.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from mahjong import config, scripted_pick  # noqa: E402
from sim_twin import spec  # noqa: E402

FAULTS = ("high", "early", "flap", "aside", "shut")
# the arm's command less its reading at a settled hover: p10 and p90 of the first 36 scripted picks (2026-12-27). Each copy starts somewhere between
HANG = np.array([[0.4, -0.8, -2.2, -0.8, -0.9, 0.0], [0.8, -0.3, 0.2, -0.6, 0.8, 0.0]])
GRIP_SHIFT = (2.2, 4.2)
PUSH_N = 66.0            # on the mat, at most. Training ends an episode at 12 N, but the arm's 37 good v18/v19 picks, replayed, break that in 80% of copies:
                        # they push 46 N (median), 66 N (90th percentile). So this fails only what pushes harder than they did
CLOSE_LIMIT_M, MOVED_M, TURNED_DEG, NEIGHBOUR_M = 0.005, 0.005, 10.0, 0.005
SECONDS = 12


def plan(job):
    tile, deg, reading, command, close_up, aside, narrow = job
    p = scripted_pick.Picker(tile, deg, close_up, aside, narrow)
    p.start(reading, command)
    return p


def spoil(fault, picker, command, k):
    """The command as a faulty picker would send it."""
    c = command.copy()
    if fault == "flap" and picker.phase in ("down", "feel"):
        c[5] = 12.0 if (k // 3) % 2 else 26.0
    if fault == "early" and picker.phase in ("down", "feel") and picker.k > picker.steps // 3:
        c[5] = 0.0
    if fault == "shut" and picker.phase in ("align", "settle over", "down", "feel", "ease"):
        c[5] = 0.0
    return c


def verdict(r):
    """Why this pick isn't clean, or None. r: one copy's record."""
    if r["outcome"] != "clean":
        return r["why"] or r["outcome"]
    if not r["close_m"] <= CLOSE_LIMIT_M:
        return "closed high"
    if r["shove_m"] > MOVED_M or r["turned_deg"] > TURNED_DEG:
        return "moved the tile before the close"
    if r["neighbour_m"] > NEIGHBOUR_M:
        return "moved a neighbour"
    if r["push_n"] > PUSH_N:
        return "pushed the mat hard"
    return "erratic" if r["erratic"] else None


def summarize(rows):
    why = [verdict(r) for r in rows]
    spots = {}
    for s in sorted({r["spot"] for r in rows}):
        mine = [w is None for w, r in zip(why, rows, strict=True) if r["spot"] == s]
        spots[f"S{s + 1}"] = round(100 * float(np.mean(mine)), 1)
    count = {}
    for w in why:
        if w:
            w = w.split(":")[0].split(" (")[0] if "stopped" not in w else "too high to close"
            count[w] = count.get(w, 0) + 1
    good = [r for r in rows if r["outcome"] == "clean"]
    mid = lambda k: [round(float(v), 4) for v in np.percentile([r[k] for r in good], [5, 50, 95])] if good else None  # noqa: E731
    return {"n": len(rows), "clean_pct": round(100 * float(np.mean([w is None for w in why])), 1), "held_pct": round(100 * len(good) / len(rows), 1),
            "worst_spot": min(spots.items(), key=lambda kv: kv[1]), "spots": spots, "unclean": count, "close_m": mid("close_m"), "seconds": mid("seconds"),
            "shove_m": mid("shove_m"), "turned_deg": mid("turned_deg"), "push_n": mid("push_n"),
            "neighbour_over": {f"{m} mm": sum(r["neighbour_m"] > m / 1000 for r in rows) for m in (1, 3, 5)}}


def main():
    from isaaclab.app import add_launcher_args, launch_simulation
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-spot", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scan-mm", type=float, default=3.0)
    parser.add_argument("--close-mm", type=float, default=1000 * scripted_pick.CLOSE_UP_M)
    parser.add_argument("--aside-mm", type=float, default=1000 * scripted_pick.ASIDE_M)
    parser.add_argument("--narrow", type=float, default=scripted_pick.NARROW)
    parser.add_argument("--fault", choices=FAULTS)
    parser.add_argument("--trace", type=Path, help="every step of every copy: the commands, readings, true height and force on the mat (npz)")
    parser.add_argument("--out", type=Path)
    add_launcher_args(parser)
    args = parser.parse_args()
    if spec.MAT_SOURCE != "contact" or spec.SERVO != "measured" or spec.PACE != "demo":
        parser.error("set SIMTWIN_MAT=contact, SIMTWIN_SERVO=measured and SIMTWIN_PACE=demo: the twin as measured, and the fwd demos' opening")

    import gymnasium as gym
    import torch

    import sim_twin.rl.tasks  # noqa: F401
    from sim_twin.rl import demo_ref, env_cfg as cfgs, mdp
    from sim_twin.rl.evaluate import eval_ranges

    cfg = cfgs.PickupRandomEnvCfg()
    cfg.scene.num_envs = n = args.per_spot * mdp.N_TILES
    ranges = eval_ranges(cfg.events.reset.params.get("ranges"), cfgs.EVAL_OFFSET_DEG, cfgs.EVAL_TABLE_DZ_M)
    cfg.events.reset.params.update(split="eval", ranges={**ranges, "grip_shift": GRIP_SHIFT})
    cfg.seed, cfg.episode_length_s = args.seed, SECONDS
    rng = np.random.default_rng(args.seed)
    mdp.PRESS_END_N = 1e9
    with launch_simulation(cfg, args):
        env = gym.make("Mahjong-Pickup-FaceDown-SO101", cfg=cfg).unwrapped
        dev = env.device
        reset = env.event_manager.get_term_cfg("reset").func
        reset.spot_of_env = torch.arange(n, device=dev) % mdp.N_TILES
        reset.generator = torch.Generator(device=dev).manual_seed(args.seed)
        env._pickup_logging = True
        env.reset()
        ep, term, g = mdp.episode(env), mdp.action_term(env), mdp.Geometry(env)
        ep.log.clear()
        spot, off, up = ep.spot.cpu().numpy(), ep.hover_off[:, :2].norm(dim=-1).cpu().numpy(), ep.hover_off[:, 2].cpu().numpy()
        read = mdp.readings(env).cpu().numpy().astype(float)
        a, r = rng.uniform(0, 2 * np.pi, n), args.scan_mm / 1000 * np.sqrt(rng.uniform(0, 1, n))
        seen = g.tile_pos[:, 0, :2].cpu().numpy() + np.column_stack([r * np.cos(a), r * np.sin(a)])
        if args.fault == "aside":               # half a tile's length off: the jaws land on it
            seen += 0.016 * np.column_stack([np.cos(a), np.sin(a)])
        deg = json.loads(spec.REAL_HOVERS.read_text())["yaw_deg"]
        close_up = 0.009 if args.fault == "high" else args.close_mm / 1000
        command = read + rng.uniform(*HANG, (n, 6))
        with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as pool:
            pickers = list(pool.map(plan, [(seen[k], deg, read[k], command[k], close_up, args.aside_mm / 1000, args.narrow) for k in range(n)], chunksize=8))
        term.sent6[:] = torch.tensor(command, dtype=torch.float32, device=dev)[:, None]
        sent, sending, trace = [], [None], []
        term.process_actions = lambda _: term.send(sending[0])
        done, rows, missed = np.zeros(n, dtype=bool), [None] * n, np.full(n, np.nan)
        turned, pushed = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        for k in range(SECONDS * config.FPS + 5):
            for i in np.flatnonzero(~done):
                if pickers[i].phase != "new" and hasattr(pickers[i], "points"):
                    was = pickers[i].phase
                    c = pickers[i].step(read[i])
                    if pickers[i].phase == "close" != was:
                        missed[i] = pickers[i]._missed(read[i])[0]
                    command[i] = spoil(args.fault, pickers[i], c, k) if args.fault else c
            sent.append(command.copy())
            sending[0] = torch.tensor(command, dtype=torch.float32, device=dev)
            env.step(torch.zeros(n, 6, device=dev))
            now = mdp.tracker(env).geometry
            turned = torch.where(ep.closing | torch.tensor(done, device=dev), turned, torch.maximum(turned, now.tile_turned_deg[:, 0]))
            pushed = torch.where(torch.tensor(done, device=dev), pushed, torch.maximum(pushed, mdp.tracker(env).forces[:, 2]))
            if args.trace:
                trace.append((command.copy(), read.copy(), now.tip_clearance.cpu().numpy(), mdp.jaw_forces(env)[2].cpu().numpy(), [p.phase for p in pickers]))
            for e in ep.log:
                for x, i in enumerate(e["env"].tolist()):
                    if done[i]:
                        continue
                    done[i] = True
                    track = np.array([c[i] for c in sent])
                    rows[i] = {"spot": int(spot[i]), "off_m": float(off[i]), "up_m": float(up[i]), "outcome": mdp.OUTCOMES[int(e["outcome"][x])],
                               "why": pickers[i].why, "phase": pickers[i].phase, "close_m": float(e["close_clearance_true"][x]), "shove_m": float(e["shove"][x]),
                               "turned_deg": float(turned[i]), "push_n": float(pushed[i]), "neighbour_m": float(e["neighbour"][x]), "seconds": len(track) / config.FPS,
                               "erratic": bool(demo_ref.erratic(track)), "stops_m": [float(s) for s in getattr(pickers[i], "stops", [])], "missed_m": float(missed[i])}
            ep.log.clear()
            if done.all():
                break
            read = mdp.readings(env).cpu().numpy().astype(float)
    rows = [r for r in rows if r]
    report = {**summarize(rows), "seed": args.seed, "scan_mm": args.scan_mm, "close_mm": args.close_mm, "fault": args.fault, "hovers": spec.HOVERS, "stick": spec.STICK or None,
              "high_stop_pct": round(100 * float(np.mean([any(s > 0.005 for s in r["stops_m"]) for r in rows])), 1),      # by the readings, 5 mm up or more
              "gave_up_pct": round(100 * float(np.mean([r["phase"] == "gave up" for r in rows])), 1),
              "missed_mm": [round(1000 * float(v), 1) for v in np.nanpercentile([r["missed_m"] for r in rows], (50, 95, 100))],
              "by_off_mm": {f"{lo}-{hi}": round(100 * float(np.mean([verdict(r) is None for r in rows if lo <= 1000 * r["off_m"] < hi])), 1)
                            for lo, hi in ((0, 7), (7, 14), (14, 21), (21, 29)) if any(lo <= 1000 * r["off_m"] < hi for r in rows)}}
    print("RESULT", json.dumps(report))
    if args.trace:
        np.savez_compressed(args.trace, **{k: np.array(v) for k, v in zip(("command", "read", "height", "force", "phase"), zip(*trace, strict=True), strict=True)})
    if args.out:
        args.out.write_text(json.dumps({**report, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
