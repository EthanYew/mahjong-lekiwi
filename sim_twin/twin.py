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
- the servos' sag (`sag_by_spot`): what the lift and elbow read past their command on each spot's descent, which the
  stiff sim arm doesn't do (`sag_deg`, one number for the session, is kept for reference).

The report is the plan's step-5 measure: per spot, the median close height (`grasp_clearance_m`, the pincer tip above
the grasp point when the jaws were commanded shut) against each reference session's v13 attempts. Spearman's rank
correlation (gate 0.7; real against real is 0.84-0.89), the constant offset between them and the mean difference left
after it. And the sim's clean rate (held and lifted, no neighbour moved over 5 mm or turned over 5 degrees by the sim's
ground truth) with its 95% range beside the real ones. Step 4 found the sim's neighbour contact unreliable attempt by
attempt, so read its bump count as rough.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config  # noqa: E402
from sim_twin import replay, spec, wrist_camera  # noqa: E402

REFERENCES = ["20261118_221723_bench", "20261129_100338_bench"]
SPEARMAN_GATE = 0.7


CAMERA = "bench_frames_2026_12_04"      # the wrist camera the layout carries (fit_bench_camera.py)


def layout(sessions, out, session=replay.SESSION, policy=replay.POLICY, camera=True):
    """The twin's layout from a reference session, written to `out` (if given). camera: carry CAMERA, if it's fitted."""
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
              "map_fit_mm": {"median": round(float(np.median(fit_mm)), 1), "p90": round(float(np.percentile(fit_mm, 90)), 1)},
              "spots": spots}
    fits = json.loads((wrist_camera.ASSETS / "wrist_camera.json").read_text())["fits"]
    if camera and CAMERA in fits:       # fitted in the sim's frame; without it the server carries the older model over
        result["wrist_camera"] = {**fits[CAMERA], "name": CAMERA}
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
    (session_dir / "twin_report.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nwrote {session_dir / 'twin_report.json'}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["layout", "report"])
    parser.add_argument("path", type=Path, help="layout: the JSON to write; report: the twin's session folder")
    parser.add_argument("--sessions", type=Path, default=config.REPO / "sessions")
    parser.add_argument("--session", default=replay.SESSION, help="layout: the reference session it comes from")
    args = parser.parse_args()
    if args.step == "layout":
        layout(args.sessions, args.path, args.session)
    else:
        report(args.path, args.sessions)


if __name__ == "__main__":
    main()
