"""Step 5: v13 closed-loop in the twin. The real bench and policy run against the Isaac scene; this file makes the scene's
layout from a reference session and scores a twin session against the references.

    python -m sim_twin.twin layout OUT/twin_layout.json [--session 20261129_100338_bench]     # lerobot env
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --serve OUT/twin_layout.json --renderer ovrtx   # leave running
    python scripts/bench.py --sim --twin OUT/twin_layout.json --face-down --layout even-hand14 \\
        --policy pickup_mat_cl_v13 --trials 2 --unattended
    python -m sim_twin.twin report sessions/<the twin session>

The layout, from the reference session (the same reasoning as step 4's replays, sim_twin/replay.py):
- each spot's tile where it lay in the sim arm's frame: a rigid map from the RealSense's detection to where the jaws
  closed (plus half the jaws' slack toward the moving jaw) fitted on every attempt, at the spot's median detection;
- `realsense_to_sim`, that map: the twin's mat reports tiles where the RealSense would see them, and a --twin bench
  applies the real hover correction, so it hovers where the real one did; the wrist camera's model, fitted with tiles
  where the RealSense saw them (step 3), is carried into the sim by it too;
- the table plane, the arm check's joint offsets and the gripper's shift, as the replays use them;
- the servos' response (`servo`, sim_twin/servo.py): a deadband per joint fitted to the real traces, so the twin's
  readings stay still under small commands and settle short of them as the arm's do. Step 5's layouts had instead the
  sag (`sag_by_spot`, `sag_deg`), added to every command; it stays in the layout for reference and for those layouts.

The report is the plan's step-5 measure: per spot, the median close height (`grasp_clearance_m`, the pincer tip above
the grasp point when the jaws were commanded shut) against each reference session's v13 attempts. Spearman's rank
correlation (gate 0.7; real against real is 0.84-0.89), the constant offset between them and the mean difference left
after it. And the sim's clean rate (held and lifted, no neighbour moved over 5 mm or turned over 5 degrees by the sim's
ground truth) with its 95% range beside the real ones. Step 4 found the sim's neighbour contact unreliable attempt by
attempt, so read its bump count as rough.

Beside the gate, the report gives where the jaws' centre was at each attempt's first close, minus its tile (x and y in
the sim's frame, for the twin and both references). The close height mixes in regrasps after a dropped tile; this says
whether the jaws were over the tile (step 5's runs: +10-12 mm in y, the arm +1-2; docs/sim_twin_step5_findings.md).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config  # noqa: E402
from sim_twin import replay, servo, spec, wrist_camera  # noqa: E402

REFERENCES = ["20261118_221723_bench", "20261129_100338_bench"]
SPEARMAN_GATE = 0.7
LIFTED_MM = 40.0        # the sim's target tile this far above its rest at the end: it left the table in the jaws
PRECARIOUS_Y_MM = 6.0   # the jaws' centre this far off the tile's, across the jaws, at the first close: an edge pinch


CAMERA = "jaws_2026_12_10"      # the wrist camera the layout carries (fit_jaw_camera.py); round 2 ran bench_frames_2026_12_04


def layout(sessions, out, session=replay.SESSION, policy=replay.POLICY, camera=True):
    """The twin's layout from a reference session, written to `out` (if given). camera: the wrist_camera.json model it
    carries (True: CAMERA, if it's fitted; False: none). A model with a `tile_shift_m` moves the tiles and table by it."""
    sdir = sessions / session
    events = replay._events(sdir)
    attempts = [e for e in events if e["type"] == "attempt" and e.get("grasp_step") is not None]
    rows = [{"event": e, **{k: v for k, v in np.load(sdir / e["attempt_dir"] / "act_trace.npz").items() if k in ("state", "action")}}
            for e in attempts]
    grip = json.loads(replay.JAW_CENTRE.read_text())
    centre = grip["centre_tool_m"]
    real_held = float(np.median([r["state"][-1][5] for r in rows]))
    plane, _ = replay.table_plane(rows)
    det = np.array([r["event"]["detection_xy"] for r in rows])
    lay = np.array([replay.grip_point(replay._q(r["state"][r["event"]["grasp_step"]]), centre)[:2]
                    + replay.centring_shift(r, r["event"]["grasp_step"], centre, real_held) for r in rows])
    R, t = replay.rigid_fit(det, lay)
    fit_mm = np.linalg.norm(det @ R.T + t - lay, axis=1) * 1000
    turn = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    fits = json.loads((wrist_camera.ASSETS / "wrist_camera.json").read_text())["fits"]
    name = CAMERA if camera is True else camera
    if camera and camera is not True and name not in fits:
        raise SystemExit(f"no wrist camera {name!r} in wrist_camera.json: {', '.join(fits)}")
    fit = fits.get(name) if camera else None
    # Where the tiles sit against a camera measured on the gripper (fit_jaw_camera.py's tile_shift)
    shift = np.array((fit or {}).get("tile_shift_m", [0.0, 0.0, 0.0]))
    t = t + shift[:2]
    plane = [plane[0] + float(shift[2]), plane[1], plane[2]]
    nominal = spec.spots()
    spots = []
    for s in sorted({e["spot"] for e in (r["event"] for r in rows)}, key=lambda s: int(s[1:])):
        mine = [r["event"] for r in rows if r["event"]["spot"] == s]
        d = np.median([e["detection_xy"] for e in mine], axis=0)
        spots.append({"id": s, "true_xy": [float(v) for v in R @ d + t],
                      "yaw_deg": float(replay.nearest_yaw(d, nominal) + turn)})
    # The wrist camera's model was fitted with tiles where the RealSense saw them, on config's table (step 3), so the
    # camera it places is in that frame: the server carries it into the sim's by the same map, the table's height too
    dz = float(np.median([plane[0] + plane[1] * s["true_xy"][0] + plane[2] * s["true_xy"][1]
                          - config.table_z(*np.linalg.solve(R, np.array(s["true_xy"]) - t)) for s in spots]))
    result = {"session": session, "policy": policy, "table_plane": plane, "arm_offsets_deg": replay.ARM_OFFSETS_DEG,
              "realsense_to_sim": {"R": R.tolist(), "t": [float(v) for v in t], "dz": dz},
              "gripper_shift_pct": round(grip["sim_gripper_reading_on_tile"] - real_held, 2),
              "sag_deg": sag(rows), "sag_by_spot": sag_by_spot(rows),
              "tile_shift_m": shift.tolist(),
              "map_fit_mm": {"median": round(float(np.median(fit_mm)), 1), "p90": round(float(np.percentile(fit_mm, 90)), 1)},
              "spots": spots}
    if servo.SERVO_JSON.exists():       # the real servos' deadband: the twin's readings answer as the arm's do
        result["servo"] = servo.load()
    if fit:                             # in the sim's frame; without one the server carries the older model over
        result["wrist_camera"] = {**fit, "name": name}
    if out is None:
        return result
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{len(spots)} spots from {session} in {out}: tiles placed by a map fitting the closes within "
          f"{result['map_fit_mm']['median']} mm median, the gripper shifted {result['gripper_shift_pct']:+.1f} points; "
          f"wrist camera {result.get('wrist_camera', {}).get('name', 'bench_2026_12_03, carried over by the map')}")
    return result


SAG_JOINTS = ("shoulder_lift", "elbow_flex")


def sag(rows):
    """{joint: degrees}: how far the arm's reading sits from its command, median over every policy step of the session
    (the reading a step after each command). The servos hold against gravity with no integral term, so the lift and
    elbow read 1-3 degrees off what they're told (2026-11-29: lift 0.9, elbow 2.9; 2026-11-18: 1.1, 2.7), and a policy
    learned on those readings."""
    lag = np.concatenate([r["state"][1:] - r["action"][:-1] for r in rows])
    return {j: round(float(np.median(lag[:, config.JOINTS.index(j)])), 2) for j in SAG_JOINTS}


def sag_by_spot(rows):
    """[{xy (the bench's hover there), joint: degrees}]: sag as above, per spot, over each attempt's descent (hover to
    close). It isn't one number: the elbow reads ~3 degrees off on most spots and ~0 at S6 and S8, where the forearm
    stands near upright (both sessions; also S10 and S12 in the evening one, 2026-12-04), which a moment-of-gravity model
    didn't reproduce. A constant hovered the near spots 6 mm off where the arm did, and v13 closed high there. The twin
    drives each joint to its command plus this, blended over the nearest spots (isaac_twin.sag_at), so it reads as the arm."""
    per = {}
    for r in rows:
        e, g = r["event"], r["event"]["grasp_step"]
        lag = r["state"][1:g] - r["action"][:g - 1]
        if len(lag):
            per.setdefault(e["spot"], {"xy": [], "lag": []})
            per[e["spot"]]["xy"].append(e["hover_xy"])
            per[e["spot"]]["lag"].append(np.median(lag, axis=0))
    return [{"spot": s, "xy": [round(float(v), 4) for v in np.median(d["xy"], axis=0)],
             **{j: round(float(np.median([v[config.JOINTS.index(j)] for v in d["lag"]])), 2) for j in SAG_JOINTS}}
            for s, d in sorted(per.items(), key=lambda kv: int(kv[0][1:]))]


def ranks(values):
    """Ranks from 1, ties sharing their mean rank."""
    values = np.asarray(values, float)
    order = np.argsort(values, kind="mergesort")
    r = np.empty(len(values))
    r[order] = np.arange(1, len(values) + 1)
    for v in np.unique(values):
        same = values == v
        r[same] = r[same].mean()
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def wilson(k, n, z=1.96):
    """95% range of a rate k/n (Wilson score interval)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, mid - half), min(1.0, mid + half))


def per_spot_close_mm(attempts):
    """{spot: median close height, mm} over attempts that closed."""
    by = {}
    for e in attempts:
        if e.get("grasp_clearance_m") is not None and e.get("spot"):
            by.setdefault(e["spot"], []).append(e["grasp_clearance_m"] * 1000)
    return {s: float(np.median(v)) for s, v in by.items()}


def compare(sim, real):
    """Spearman, offset (sim minus real, median over spots) and mean |difference| after it, over the spots both have."""
    common = sorted(set(sim) & set(real), key=lambda s: int(s[1:]))
    a, b = np.array([sim[s] for s in common]), np.array([real[s] for s in common])
    offset = float(np.median(a - b)) if common else float("nan")
    return {"spots": len(common), "spearman": spearman(a, b) if len(common) >= 3 else float("nan"),
            "offset_mm": offset, "mean_abs_after_mm": float(np.mean(np.abs(a - offset - b))) if common else float("nan")}


def twin_attempts(session_dir, policy=replay.POLICY):
    events = replay._events(session_dir)
    out = []
    for e in events:
        if e["type"] != "attempt" or e.get("policy") != policy:
            continue
        truth = session_dir / e["attempt_dir"] / "twin_truth.json"
        t = json.loads(truth.read_text()) if truth.exists() else None
        out.append({**e, "truth": t, "clean": bool(e.get("success")) and t is not None and not t["bumped"]})
    return out


def real_attempts(sessions, session, policy=replay.POLICY):
    events = replay._events(sessions / session)
    outcomes = replay.real_outcomes(events)
    return [{**e, "clean": outcomes.get(e["attempt_dir"], {}).get("clean", False)}
            for e in events if e["type"] == "attempt" and e.get("policy") == policy]


def _trace_q_at(session_dir, attempt, step):
    trace = np.load(session_dir / attempt["attempt_dir"] / "act_trace.npz")
    return replay._q(trace["state"][min(step, len(trace["state"]) - 1)])


def close_offsets(session_dir, attempts, tile_xy, centre=None):
    """{spot: [(dx, dy) mm]}: where the jaws' centre was at each attempt's first close, minus its tile, in the sim's
    frame (the arm check's offsets on the readings, the jaw probe's centre). The close height mixes in the regrasps
    after a dropped tile; this says whether the jaws were over the tile at all (step 5's twin: +10-12 mm in y).
    tile_xy(attempt) gives the tile's place, or None to leave the attempt out."""
    centre = json.loads(replay.JAW_CENTRE.read_text())["centre_tool_m"] if centre is None else centre
    out = {}
    for a in attempts:
        if a.get("grasp_step") is None or not a.get("spot"):
            continue
        tile = tile_xy(a)
        if tile is None:
            continue
        jaws = replay.grip_point(_trace_q_at(session_dir, a, a["grasp_step"]), centre)[:2]
        out.setdefault(a["spot"], []).append(tuple(float(v) for v in (jaws - np.asarray(tile, float)) * 1000))
    return out


def lift_outcomes(attempts, offsets=None):
    """[{spot, picked, lifted, precarious}] from the sim's own truth, apart from the bench's gripper-reading call
    (`arm.holds_tile`: a tile pinched off centre still lets the jaws close to their command, so the bench reads empty,
    as 20261204_131543_bench's S2 did while lifting the tile 67 mm). lifted: the target rose LIFTED_MM or more.
    precarious: lifted but called a miss, or the jaws' centre was PRECARIOUS_Y_MM or more off the tile's in y at the
    first close (offsets: {spot: [(dx, dy) mm]} in attempt order from `close_offsets`, which keeps only the attempts
    that closed; left out, only the first test)."""
    seen = {}
    out = []
    for a in attempts:
        t = a.get("truth")
        if t is None:
            continue
        lifted = t["lifted_mm"] >= LIFTED_MM
        dy = None
        if a.get("grasp_step") is not None:            # close_offsets' attempts: the ones that closed
            k = seen.get(a.get("spot"), 0)
            seen[a.get("spot")] = k + 1
            if offsets and a.get("spot") in offsets and k < len(offsets[a["spot"]]):
                dy = offsets[a["spot"]][k][1]
        off_centre = dy is not None and abs(dy) >= PRECARIOUS_Y_MM
        picked = bool(a.get("success"))
        out.append({"spot": a.get("spot"), "picked": picked, "lifted": lifted,
                    "precarious": lifted and (not picked or off_centre)})
    return out


def twin_tile_xy(layout_dict):
    """A twin attempt's target before it: twin_truth's target_xy, or (older sessions) its spot in the layout."""
    def at(a):
        t = a.get("truth")
        if t is None:
            return None
        if "target_xy" in t:
            return t["target_xy"]
        return layout_dict["spots"][t["target"]]["true_xy"]
    return at


def real_tile_xy(layout_dict):
    """A real attempt's tile: its detection carried into the sim's frame by the layout's map."""
    m = layout_dict["realsense_to_sim"]
    R, t = np.array(m["R"], float), np.array(m["t"], float)
    return lambda a: None if a.get("detection_xy") is None else R @ np.asarray(a["detection_xy"], float) + t


def summarise_offsets(by_spot):
    """{n, x and y: median and spread (std) over every attempt, by_spot: {spot: [dx, dy] medians}}."""
    every = np.array([v for vs in by_spot.values() for v in vs]).reshape(-1, 2)
    if not len(every):
        return {"n": 0}
    return {"n": len(every), "x_median_mm": round(float(np.median(every[:, 0])), 1),
            "x_spread_mm": round(float(every[:, 0].std()), 1), "y_median_mm": round(float(np.median(every[:, 1])), 1),
            "y_spread_mm": round(float(every[:, 1].std()), 1),
            "by_spot": {s: [round(float(np.median([v[0] for v in vs])), 1), round(float(np.median([v[1] for v in vs])), 1)]
                        for s, vs in sorted(by_spot.items(), key=lambda kv: int(kv[0][1:]))}}


def report(session_dir, sessions, references=REFERENCES):
    sim = twin_attempts(session_dir)
    if not sim:
        sys.exit(f"no {replay.POLICY} attempts in {session_dir}")
    sim_close = per_spot_close_mm(sim)
    k, n = sum(a["clean"] for a in sim), len(sim)
    lo, hi = wilson(k, n)
    print(f"Twin session {session_dir.name}: {n} attempts, picked {sum(bool(a.get('success')) for a in sim)}, "
          f"clean {k} ({k / n:.0%}, 95% {lo:.0%}-{hi:.0%}); "
          f"bumps by the sim's truth {sum(1 for a in sim if a['truth'] and a['truth']['bumped'])} (rough: step 4)")
    stops = {}
    for a in sim:
        stops[a.get("stop_reason")] = stops.get(a.get("stop_reason"), 0) + 1
    print(f"  stop reasons: {stops}")
    results = {"session": session_dir.name, "attempts": n, "clean": k, "clean_range": [lo, hi], "references": {}}
    print(f"\n{'spot':>5}{'twin':>8}" + "".join(f"{r[:8]:>11}" for r in references) + "   (close height, mm)")
    reals = {r: real_attempts(sessions, r) for r in references}
    real_close = {r: per_spot_close_mm(a) for r, a in reals.items()}
    for s in sorted(set(sim_close) | set().union(*real_close.values()), key=lambda s: int(s[1:])):
        cells = [sim_close.get(s)] + [real_close[r].get(s) for r in references]
        print(f"{s:>5}" + "".join(f"{c:8.1f}" if i == 0 and c is not None else f"{c:11.1f}" if c is not None
                                  else " " * (8 if i == 0 else 11) for i, c in enumerate(cells)))
    print()
    for r in references:
        c = compare(sim_close, real_close[r])
        rk, rn = sum(a["clean"] for a in reals[r]), len(reals[r])
        rlo, rhi = wilson(rk, rn)
        overlap = not (hi < rlo or rhi < lo)
        c.update(real_clean=rk, real_attempts=rn, real_range=[rlo, rhi], clean_ranges_overlap=overlap,
                 passes=bool(c["spearman"] >= SPEARMAN_GATE))
        results["references"][r] = c
        print(f"against {r}: Spearman {c['spearman']:+.2f} over {c['spots']} spots ({'PASS' if c['passes'] else 'FAIL'}, "
              f"gate {SPEARMAN_GATE}); the twin closes {c['offset_mm']:+.1f} mm from it (median), then within "
              f"{c['mean_abs_after_mm']:.1f} mm on average; real clean {rk}/{rn} (95% {rlo:.0%}-{rhi:.0%}), "
              f"{'overlapping' if overlap else 'NOT overlapping'} the twin's")
    layout_path = session_dir / "twin_layout.json"
    if layout_path.exists():
        lay = json.loads(layout_path.read_text())
        jaw = {"twin": summarise_offsets(close_offsets(session_dir, sim, twin_tile_xy(lay)))}
        for r in references:
            jaw[r] = summarise_offsets(close_offsets(sessions / r, reals[r], real_tile_xy(lay)))
        results["jaws_minus_tile_at_close"] = jaw
        print("\nJaws' centre minus the tile at each attempt's first close (mm, sim frame; a diagnostic, not the gate):")
        for name, s in jaw.items():
            if s["n"]:
                print(f"  {name[:22]:22} x {s['x_median_mm']:+5.1f} (spread {s['x_spread_mm']:.1f})  "
                      f"y {s['y_median_mm']:+5.1f} (spread {s['y_spread_mm']:.1f})  over {s['n']} closes")
    off = close_offsets(session_dir, sim, twin_tile_xy(json.loads(layout_path.read_text()))) if layout_path.exists() else None
    lifts = lift_outcomes(sim, off)
    by_spot = {sp: [sum(x["lifted"] for x in lifts if x["spot"] == sp), sum(x["precarious"] for x in lifts if x["spot"] == sp),
                    sum(1 for x in lifts if x["spot"] == sp)]
               for sp in sorted({x["spot"] for x in lifts}, key=lambda v: int(v[1:]))}
    results["lifted"] = {"attempts": len(lifts), "lifted": sum(x["lifted"] for x in lifts),
                         "picked": sum(x["picked"] for x in lifts), "precarious": sum(x["precarious"] for x in lifts),
                         "by_spot": by_spot}
    print(f"\nBy the sim's truth (tile left the table by {LIFTED_MM:.0f} mm): lifted {results['lifted']['lifted']} of "
          f"{len(lifts)}, the bench called {results['lifted']['picked']} picked, {results['lifted']['precarious']} "
          f"precarious (lifted but called a miss, or the jaws {PRECARIOUS_Y_MM:.0f} mm+ off the tile's centre)")
    odd = [f"{sp} {v[0]}/{v[2]} lifted, {v[1]} precarious" for sp, v in by_spot.items() if v[1] or v[0] < v[2]]
    if odd:
        print("  spots that aren't plain lifts: " + "; ".join(odd))
    (session_dir / "twin_report.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nwrote {session_dir / 'twin_report.json'}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["layout", "report"])
    parser.add_argument("path", type=Path, help="layout: the JSON to write; report: the twin's session folder")
    parser.add_argument("--sessions", type=Path, default=config.REPO / "sessions")
    parser.add_argument("--session", default=replay.SESSION, help="layout: the reference session it comes from")
    parser.add_argument("--camera", default=True, help=f"layout: the wrist_camera.json model (default {CAMERA}; round 2: "
                        "bench_frames_2026_12_04, which hides the sim's jaws and pastes the real ones; none: no camera, "
                        "the server's older model)")
    args = parser.parse_args()
    if args.step == "layout":
        layout(args.sessions, args.path, args.session, camera=False if args.camera == "none" else args.camera)
    else:
        report(args.path, args.sessions)


if __name__ == "__main__":
    main()
