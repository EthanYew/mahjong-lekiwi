"""What the arm really did, done again in Isaac: does the twin answer and pick as the arm did? (Gate 1)

    export SIMTWIN_MAT=contact SIMTWIN_SERVO=measured
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.replay_real response SESSION       # a scripts/response_test.py session
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.replay_real picks BENCH [BENCH ...] [--arm commands|readings]

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.replay_real grips SESSION [SESSION ...] [--higher 0,2,4]

response: each of the session's jaw and joint moves, one copy each, the sim's readings against the arm's.
picks: every attempt with a trace. The arm starts at the attempt's first reading; the tiles lie where the scan before it saw them
(real_hovers.json's fit of the layout, moved as one piece), never where the jaws closed. --arm commands sends the logged commands
through the motors' model; readings takes the arm through the logged readings and only the gripper by command, which leaves the
tile and the jaws as the only thing tested. Each attempt runs in --copies copies, its tiles laid up to --lay-mm and --lay-deg off
(what the scan can't tell), and counts as picked in the sim when most copies hold the tile up at the trace's last step. grips: the last close of each session's tile part (response_test.py), then its lift, the arm led through its readings; the same again with the
jaws --higher mm over the tile, to find where the twin starts to lose it. The arm's own end is the reading in the air.
No rule
ends a copy early: a pick that moved a neighbour is still a pick here, and the most a neighbour moved is reported beside it.
"""
import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from mahjong import config  # noqa: E402
from mahjong.scripted_pick import scan_map  # noqa: E402
from sim_twin import servo_response, spec  # noqa: E402

FPS = 30
SAME_TILE_M, FOUND_M = 0.024, 0.020     # two scan reads closer than this are one tile; the target's read is this near its detection
HELD_SIM_PCT = 12.05                    # the sim's own opening on a tile (its reading plus grip_shift: 7.05 + 5.0, every good pick, 2026-12-26)
GRIP_UP_M = 0.012                       # grips lift 25 mm: up this far and in the jaws, it held
FOLLOW = {"delay": 0.0, "band": 0.0, "lean": 0.0, "rate": 80.0, "top": servo_response.NO_TOP}      # a joint led by its readings


def tiles_of(scan, detection):
    """The scan's tiles, the one picked first, each read once: [xy]. None if the picked one isn't in it."""
    reads = [np.array(t["xy"]) for t in sorted(scan["tiles"], key=lambda t: -t["confidence"])]
    reads.sort(key=lambda p: np.hypot(*(p - detection)) > 1e-9 and np.hypot(*(p - detection)))
    if not reads or np.hypot(*(reads[0] - detection)) > FOUND_M:
        return None
    kept = []
    for p in reads:
        if all(np.hypot(*(p - q)) > SAME_TILE_M for q in kept):
            kept.append(p)
    return kept


def attempts(session):
    """[{name, spot, policy, ok, readings, commands, tiles}] of a bench session, in order."""
    events = [json.loads(line) for line in (session / "events.jsonl").read_text().splitlines()]
    out = []
    for e in events:
        trace = session / str(e.get("attempt_dir")) / "act_trace.npz"
        if e["type"] != "attempt" or not trace.exists():
            continue
        # the folder's name says when it started; the scan logged last before this event was taken after the pickup
        hms = e["attempt_dir"].split("_")[1]
        day = e["time"][:10]            # when it ended: a session can cross midnight, and so can an attempt
        if hms > e["time"][11:19].replace(":", ""):
            day = str(date.fromisoformat(day) - timedelta(days=1))
        began = f"{day}T{hms[:2]}:{hms[2:4]}:{hms[4:]}"
        # the newest that saw the tile: 3 of 20 attempts' last scan missed it
        scans = [x for x in reversed(events) if x["type"] == "detections" and x["time"] <= began]
        tiles = next((t for t in (tiles_of(x, np.array(e["detection_xy"])) for x in scans) if t), None)
        if tiles is None:
            print(f"skipped {session.name}/{e['attempt_dir']}: no scan before it has a tile at its detection")
            continue
        with np.load(trace) as z:
            out.append({"session": session.name, "name": e["attempt_dir"], "spot": e["spot"], "policy": e["policy"], "ok": bool(e["success"]),
                        "readings": z["state"], "commands": z["action"], "tiles": tiles})
    return out


def held_shift(jobs):
    """Each attempt's grip_shift from what its session's jaws read on the tiles they did pick: the reading differs by day (9.8 on
    2026-12-24, 8.0-9.0 on 12-26), and a shift too big opens the sim's jaws wider than the arm's at the same reading."""
    held = {}
    for j in jobs:
        if j["ok"]:
            held.setdefault(j["session"], []).append(j["readings"][-1, 5])
    if not held:
        raise SystemExit("no attempt here held its tile, so what the jaws read on one is unknown: give --grip-shift")
    every = np.median([np.median(v) for v in held.values()])            # a session without a good pick: the others'
    return [float(HELD_SIM_PCT - (np.median(held[j["session"]]) if j["session"] in held else every)) for j in jobs]


def moves(session):
    """The response test's jaw and joint moves on a 30 Hz grid: [{name, joint, rep, start, commands, t, readings}]."""
    out = []
    for line in (session / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["type"] != "response" or e["part"] not in ("jaws", "joints"):
            continue
        with np.load(session / e["file"]) as z:
            t, n = z["t_reading"], int(z["t_reading"][-1] * FPS) + 1
            at = np.clip(np.searchsorted(z["t_command"], (np.arange(n) + 0.5) / FPS, side="right") - 1, 0, len(z["commands"]) - 1)
            out.append({"name": e["file"], "joint": e.get("joint", "gripper"), "rep": e["rep"], "readings": z["readings"], "t": t,
                        "commands": z["commands"][at]})
    return out


def grips(session, higher=(0.0,)):
    """The tile part's lifted close, at 30 Hz: the close, 1 s up (response_test's move_to) and the hold. [attempts' fields, + higher]"""
    events = [json.loads(line) for line in (session / "events.jsonl").read_text().splitlines()]
    out, close = [], None
    for e in events:
        if e["type"] != "response" or e["part"] not in ("tile", "tile_held"):
            continue
        with np.load(session / e["file"]) as z:
            n = int(z["t_reading"][-1] * FPS)
            q = np.stack([np.interp(np.arange(n) / FPS, z["t_reading"], z["readings"][:, k]) for k in range(6)], 1)
            at = np.clip(np.searchsorted(z["t_command"], (np.arange(n) + 0.5) / FPS, side="right") - 1, 0, len(z["commands"]) - 1)
            now = q, z["commands"][at]
        if e["part"] == "tile":
            close = now
            continue
        s = (1 - np.cos(np.pi * np.arange(1, FPS + 1) / FPS))[:, None] / 2
        lift = [a[-1:] + s * (b[:1] - a[-1:]) for a, b in zip(close, now, strict=True)]
        lift[1][:, 5] = 0.0
        q, c = (np.concatenate([a, m, b]) for a, m, b in zip(close, lift, now, strict=True))
        spot = next(x for x in json.loads(config.LAYOUTS.read_text())["even-hand14-fwd"]["spots"] if x["id"] == e["spot"])
        held = float(np.median(now[0][-10:, 5]))
        out += [{"session": session.name, "name": f"{h:+.0f}mm", "spot": e["spot"], "policy": "grip", "ok": held > 5.0, "readings": q, "commands": c,
                 "tiles": [np.array(spot["xy"])], "higher": h, "gripped": float(close[0][-1, 5])} for h in higher]
    return out


def padded(rows):
    """(steps x n x 6, each one's length): each row held at its last."""
    n = max(map(len, rows))
    return np.stack([np.concatenate([r, np.repeat(r[-1:], n - len(r), 0)]) for r in rows], 1), [len(r) for r in rows]


def verdicts(rows, copies):
    """Print each attempt's real and simulated end; the gate's two counts."""
    for r in rows:
        r["sim_ok"] = r["picked"] > 0.5
        print(f"{r['session'][:15]} {r['name'][:3]} {r['spot']:4s}{r['policy'][-4:]} arm {'picked' if r['ok'] else 'MISSED'}  sim {100 * r['picked']:3.0f}% of {copies}"
              f"{'' if r['sim_ok'] == r['ok'] else '  <- differs'}  held reads arm {r['held_arm']:.1f} sim {r['held_sim']:.1f}; tile up {r['up_mm']:.0f} mm; "
              f"neighbour {r['neighbour_mm']:.1f} mm; arm off {r['joint_rms']}"
              + (f"; {r['unstable']} copies unstable" if r["unstable"] else ""))
    good, bad = [r for r in rows if r["ok"]], [r for r in rows if not r["ok"]]
    return {"good": len(good), "good_picked": sum(r["sim_ok"] for r in good), "misses": len(bad), "misses_missed": sum(not r["sim_ok"] for r in bad)}


def main():
    from isaaclab.app import add_launcher_args, launch_simulation
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["response", "picks", "grips"])
    parser.add_argument("sessions", type=Path, nargs="+")
    parser.add_argument("--arm", choices=["commands", "readings"], default="commands")
    parser.add_argument("--higher", default="0", help="grips: the jaws this many mm further over the tile than they were, comma separated")
    parser.add_argument("--copies", type=int, default=32)
    parser.add_argument("--lay-mm", type=float, default=3.0)
    parser.add_argument("--lay-deg", type=float, default=3.0)
    parser.add_argument("--grip-shift", type=float, help="the sim's jaws open this many points past the reading (default: from "
                        "each session's held readings, held_shift)")
    parser.add_argument("--jaw-friction", type=float, help="tile on jaw (default: the mat's 0.39, never measured on the jaws)")
    parser.add_argument("--out", type=Path)
    add_launcher_args(parser)
    args = parser.parse_args()
    if spec.MAT_SOURCE != "contact" or spec.SERVO != "measured":
        parser.error("set SIMTWIN_MAT=contact and SIMTWIN_SERVO=measured: the twin as measured is what's tested")

    import gymnasium as gym
    import torch

    import sim_twin.rl.tasks  # noqa: F401
    from sim_twin.rl import env_cfg as cfgs, mdp

    gripping, picks = args.what == "grips", args.what != "response"
    load = {"picks": attempts, "response": moves, "grips": lambda s: grips(s, [float(v) for v in args.higher.split(",")])}[args.what]
    jobs = [j for s in args.sessions for j in load(s)]
    copies = args.copies if picks else 1
    led = gripping or (picks and args.arm == "readings")
    rows = []
    for j in jobs:
        c = j["commands"].astype(np.float32).copy()
        if led:
            c[:, :5] = np.concatenate([j["readings"][1:, :5], j["readings"][-1:, :5]])
        rows.append(c)
    commands, lengths = padded(rows)
    cfg = cfgs.PickupEnvCfg()
    cfg.scene.num_envs = len(jobs) * copies
    cfg.events.reset.params.update(split="eval", ranges={"offset_deg": 0.3, "table_dz_m": 0.001} if picks else {})
    cfg.episode_length_s = 1000.0
    for rule in ("dropped", "shoved", "knocked", "pressed", "unstable"):
        setattr(cfg.terminations, rule, None)
    if args.jaw_friction is not None:   # a pair takes the larger of its two, so the tiles' own goes under it
        cfg.events.jaw_friction.params.update(static_friction_range=(args.jaw_friction,) * 2, dynamic_friction_range=(args.jaw_friction,) * 2)
        for k in range(mdp.N_TILES):
            getattr(cfg.events, f"tile_{k}_friction").params.update(static_friction_range=(0.05, 0.05), dynamic_friction_range=(0.05, 0.05))
    mdp.HOLD_STEPS = 10 ** 9            # the tracker's own end: a held tile stays held to the trace's end
    with launch_simulation(cfg, args):
        env = gym.make("Mahjong-Pickup-FaceDown-SO101-Nominal", cfg=cfg).unwrapped
        dev, n = env.device, env.num_envs
        gen = torch.Generator(device=dev).manual_seed(0)
        env.event_manager.get_term_cfg("reset").func.generator = gen
        env.reset()
        ids, job = torch.arange(n, device=dev), torch.arange(n, device=dev) // copies
        ep, term = mdp.episode(env), mdp.action_term(env)
        start = torch.tensor(np.stack([j["readings"][0] for j in jobs]), dtype=torch.float32, device=dev)[job]
        laid = torch.zeros(n, mdp.N_TILES, 3, device=dev)
        present = torch.zeros(n, mdp.N_TILES, dtype=torch.bool, device=dev)
        if picks:
            (R, t, _), yaw = scan_map(), json.loads(spec.REAL_HOVERS.read_text())["yaw_deg"]
            for k, j in enumerate(jobs):
                for m, p in enumerate(j["tiles"][:mdp.N_TILES]):
                    laid[job == k, m] = torch.tensor([*(R @ p + t), yaw], dtype=torch.float32, device=dev)
                    present[job == k, m] = True
            noise = torch.rand(n, mdp.N_TILES, 3, device=dev, generator=gen) * 2 - 1
            laid += noise * torch.tensor([args.lay_mm / 1000, args.lay_mm / 1000, args.lay_deg], device=dev)
        if led:
            for name, v in FOLLOW.items():
                ep.motor[name][:, :5] = v
            ep.stick[:, :5] = 0.0
        if picks:
            if args.grip_shift is not None:
                shift = [args.grip_shift] * len(jobs)
            elif gripping:
                shift = [HELD_SIM_PCT - np.median([j["gripped"] for j in jobs])] * len(jobs)
            else:
                shift = held_shift(jobs)
            ep.grip_shift[ids] = torch.tensor(shift, dtype=torch.float32, device=dev)[job]
        table = ep.table.clone()
        if gripping:
            ep.table[:, 0] -= torch.tensor([j["higher"] / 1000 for j in jobs], dtype=torch.float32, device=dev)[job]
            table = ep.table.clone()
        table[:, 0] += ep.plane
        if gripping:
            mdp.place_table(env, ids, table)
        mdp.place_arm(env, ids, start[:, :5] + ep.offsets, start[:, 5] + ep.grip_shift)
        ep.tiles0_w[ids] = mdp.place_tiles(env, ids, laid, present, table, ep.plane)
        ep.present[ids], ep.start[ids], ep.anchor[ids] = present, start, start
        ep.reset(ids)
        term.reset(ids)
        env.sim.forward()
        sent = torch.tensor(commands, device=dev)
        now = [0]
        term.process_actions = lambda _: term.send(sent[now[0]][job])
        last = torch.tensor(lengths, device=dev)[job] - 1
        seen, up, touching = [], torch.zeros(n, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        moved, pushed, pressed = torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        for k in range(len(commands)):
            now[0] = k
            env.step(torch.zeros(n, 6, device=dev))
            track = mdp.tracker(env)
            g = track.geometry
            on = last >= k
            pushed = torch.where(on, torch.maximum(pushed, track.forces[:, 2]), pushed)
            pressed |= on & track.pressed
            seen.append(mdp.readings(env).cpu().numpy())
            end = last == k
            up = torch.where(end, g.tile_lift[:, 0], up)
            touching |= end & (track.forces[:, 0] > mdp.TOUCH_N) & (track.forces[:, 1] > mdp.TOUCH_N)
            moved = torch.where(last >= k, ep.neighbour_m, moved)
        seen = np.stack(seen)
    if not picks:
        report = {}
        for joint in config.JOINTS:
            q = config.JOINTS.index(joint)
            for rep in (0, 1):
                off = np.concatenate([np.abs(np.interp(j["t"], np.arange(len(seen) + 1) / FPS, np.r_[j["readings"][0, q], seen[:, i, q]])
                                             - j["readings"][:, q]) for i, j in enumerate(jobs) if j["joint"] == joint and j["rep"] == rep])
                report[f"{joint} {rep}"] = [round(float(v), 2) for v in (np.median(off), np.sqrt((off ** 2).mean()), np.percentile(off, 95))]
                print(f"{joint:14s} go {rep + 1}: off by median {report[f'{joint} {rep}'][0]}, rms {report[f'{joint} {rep}'][1]}, p95 {report[f'{joint} {rep}'][2]}")
    else:
        held = (touching & (up > (GRIP_UP_M if gripping else mdp.HELD_TILE_M))).cpu().numpy().reshape(len(jobs), copies)
        up, moved = (v.cpu().numpy().reshape(len(jobs), copies) * 1000 for v in (up, moved))
        pushed, pressed = (v.cpu().numpy().reshape(len(jobs), copies) for v in (pushed, pressed))
        out = []
        for i, j in enumerate(jobs):
            m = lengths[i]
            mine = seen[:m, i * copies:(i + 1) * copies]
            off = mine[:-1, :, :5] - j["readings"][1:, None, :5]
            out.append({k: j[k] for k in ("session", "name", "spot", "policy", "ok")} | {
                "picked": float(held[i].mean()), "held_arm": float(j["readings"][-1, 5]), "held_sim": float(np.nanmedian(mine[-1, :, 5])),
                "pressed": float(pressed[i].mean()), "push_n": float(np.nanmedian(pushed[i])),
                "up_mm": float(np.nanmedian(up[i])), "neighbour_mm": float(np.nanmedian(moved[i])),
                "unstable": int((~np.isfinite(mine).all((0, 2))).sum()), "joint_rms": np.sqrt(np.nanmean(off ** 2, (0, 1))).round(1).astype(float).round(1).tolist()})
        report = {"arm": args.arm, "copies": copies, "lay_mm": args.lay_mm, "lay_deg": args.lay_deg, "jaw_friction": args.jaw_friction, "grip_shift": [round(float(v), 2) for v in shift], "gate": verdicts(out, copies), "attempts": out}
        print(json.dumps(report["gate"]))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
