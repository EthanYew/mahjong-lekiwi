"""Step 4: replay real bench attempts in the twin, and compare what happened to the tiles.

    python -m sim_twin.replay jobs OUT_DIR [--sessions DIR]          # lerobot env: what to replay
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --jaw-probe OUT_DIR/replay_jobs.json   # once: where the jaws grip
    python -m sim_twin.replay jobs OUT_DIR [--sessions DIR]          # again, now that the grip point is known
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --replay OUT_DIR/replay_jobs.json
    python -m sim_twin.replay report OUT_DIR

The sim arm follows each attempt's measured joints (act_trace.npz `state`, 30 Hz, the real sag already in them) with
stiff drives. The gripper keeps the asset's measured servo: it follows the measured opening until the close, then the
real command (shut), so it squeezes as the real one did. Its percent-to-angle map is IsaacLabTutorial's, unchecked: a
squeezed tile reads 14 in the sim against 8 on the arm (2026-11-29), so it is driven shifted by the difference. The trace runs from the hover to the lift, so it alone says whether the tile was held and lifted.

The arm: the measured joints plus the arm check's offsets (ARM_OFFSETS_DEG), so the sim arm is the arm as measured,
not the bench's arm model.

Where the tiles go: the target where its own jaws closed (the grip point, assets/jaw_centre.json from `--jaw-probe`:
where the sim's jaws hold a squeezed tile, in the tool frame, at the measured joints of the close), half the jaws'
slack back toward the moving jaw (centring_shift). The others at their places relative to it in the RealSense's scan
before the attempt, turned into the sim arm's frame by a rigid map from detection to where the jaws closed, fitted on
the session's other attempts. The map alone would place a tile within about 4 mm (median, held out); the jaws pass
neighbours with a few mm to spare, so it can't place the target. That makes "lifted" a check of the sim's grip, not a
prediction: the question a replay answers is neighbour contact.

Scored per attempt, against the real one:
- held and lifted: the target ended at least 30 mm above where it lay;
- touched a neighbour: a neighbour moved 1 mm or turned 1 degree. Not "moved 5 mm": the real bumps (a person's `b`)
  moved no neighbour more than 4 mm in the scans (20261129_100338_bench), so contact is what they were.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config, kinematics  # noqa: E402
from sim_twin import spec  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
JAW_CENTRE = ASSETS / "jaw_centre.json"
SESSION = "20261129_100338_bench"       # the daylight reference: v13's weakest light, 5 bumps in 28
POLICY = "pickup_mat_cl_v13"
# the plan's ten (ROADMAP's sim twin row): every bump, and a clean attempt at each other priority spot
GATE_ATTEMPTS = ["003", "006", "026", "034", "050", "010", "022", "030", "038", "055"]
# The arm check's joint offsets (20261203_204604_jointcheck, sim_twin/README.md "Wrist camera"): added to the measured
# joints before they drive the sim arm. Without them the arm model's frame is squeezed against the RealSense's: a free
# map from detection to where the jaws closed shrinks the mat 13-14% across, and a rigid one misses by 13 mm; with them a
# rigid map (which keeps the real 51 mm spacing) does as well as the free one, 4.2 and 3.6 mm (2026-12-03).
ARM_OFFSETS_DEG = {"shoulder_lift": 1.84, "elbow_flex": -7.66, "wrist_flex": -0.13}
# The jaw tips' gap per gripper point, measured on the sim gripper's mesh between 0 and 20% (2026-12-03). Its travel
# per point matches the arm's calibrated range (127.5 degrees: 0.02225 rad a point, ethan_lekiwi_arm.json).
JAW_MM_PER_PCT = 1.5
TOUCH_MM, TOUCH_DEG = 1.0, 1.0
LIFTED_MM = 30.0
PROBE_ATTEMPTS = ["011", "030", "047"]  # clean picks near, middle and far, to see whether the grip point is one point


def tool_pose(q):
    p, R = kinematics.forward(q)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def grip_point(q, centre_tool):
    return (tool_pose(q) @ np.r_[centre_tool, 1.0])[:3]


def nearest_yaw(xy, layout_spots):
    return min(layout_spots, key=lambda s: np.hypot(s["base_xy"][0] - xy[0], s["base_xy"][1] - xy[1]))["yaw_deg"]


def _events(sdir):
    from mahjong.session import read_events
    return read_events(sdir)


def real_outcomes(events):
    """attempt_dir -> {clean, kinds, success}: the scorecard's own verdict."""
    from mahjong import interventions, scorecard
    found = interventions.derive(events)
    clean = scorecard.clean_flags(events, found)
    kinds = {}
    for i in found:
        kinds.setdefault(i["attempt_dir"], []).append(i["kind"])
    return {d: {"clean": c, "kinds": kinds.get(d, [])} for d, c in clean.items()}


def rigid_fit(src, dst):
    """R (2x2 rotation), t with dst ~ R src + t, least squares (Kabsch)."""
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - cd).T @ (src - cs))
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, cd - R @ cs


def jobs(sessions, out, session=SESSION, policy=POLICY):
    from sim_twin import wrist_overlay as wo
    sdir = sessions / session
    events = _events(sdir)
    attempts = [e for e in events if e["type"] == "attempt" and e.get("grasp_step") is not None]
    layout = spec.spots()
    outcomes = real_outcomes(events)
    rows = []
    for e in attempts:
        t = np.load(sdir / e["attempt_dir"] / "act_trace.npz")
        rows.append({"event": e, "state": t["state"], "action": t["action"]})
    centre = json.loads(JAW_CENTRE.read_text())["centre_tool_m"] if JAW_CENTRE.exists() else None
    out.mkdir(parents=True, exist_ok=True)
    jobs_out = {"session": session, "policy": policy, "probe": [], "replays": []}
    for r in rows:
        e = r["event"]
        if e["policy"] == policy and e["attempt_dir"][:3] in PROBE_ATTEMPTS:
            g = e["grasp_step"]
            jobs_out["probe"].append({"name": e["attempt_dir"], "spot": e["spot"], "q": _q(r["state"][g]),
                                      "gripper_open": float(r["state"][g][5]),
                                      "yaw_deg": nearest_yaw(e["detection_xy"], layout)})
    if centre is None:
        (out / "replay_jobs.json").write_text(json.dumps(jobs_out, indent=1))
        print(f"No grip point yet ({JAW_CENTRE.name}): wrote only the probe's {len(jobs_out['probe'])} poses to "
              f"{out / 'replay_jobs.json'}. Run scene.py --jaw-probe on it, then this again.")
        return jobs_out
    grip = json.loads(JAW_CENTRE.read_text())
    real_held = float(np.median([r["state"][-1][5] for r in rows]))      # every trace ends lifted, the tile held
    shift = grip["sim_gripper_reading_on_tile"] - real_held
    jobs_out["gripper"] = {"real_reading_on_tile": round(real_held, 1), "sim_reading_on_tile": grip["sim_gripper_reading_on_tile"],
                           "shift_pct": round(shift, 1)}
    print(f"gripper: a held tile reads {real_held:.1f} on the arm and {grip['sim_gripper_reading_on_tile']} in the sim, "
          f"so the sim's gripper is driven {shift:+.1f} points from the real readings")
    plane, worst = table_plane(rows)
    jobs_out["table_plane"] = plane
    print(f"table plane for the offset arm: z0 {plane[0]:.4f}, slopes {plane[1]:.4f}, {plane[2]:.4f} (config "
          f"{config.TABLE_Z0}, {config.TABLE_SLOPE_X}, {config.TABLE_SLOPE_Y}); every hover and close within {worst * 1000:.1f} mm")
    det = np.array([r["event"]["detection_xy"] for r in rows])
    closed = np.array([grip_point(_q(r["state"][r["event"]["grasp_step"]]), centre)[:2] for r in rows])
    held_out = []
    for i, r in enumerate(rows):
        e = r["event"]
        keep = np.arange(len(rows)) != i
        R, t = rigid_fit(det[keep], closed[keep])
        held_out.append(np.linalg.norm(R @ det[i] + t - closed[i]) * 1000)
        if e["policy"] != policy:
            continue
        scan = wo.scan_before(events, e["attempt_dir"])
        target = int(np.argmin([np.hypot(x - e["detection_xy"][0], y - e["detection_xy"][1]) for x, y in scan]))
        # The target where its own jaws closed; the rest at their places relative to it, as the scan saw them (the
        # RealSense's spacing is good to ~1 mm, the map to 4 mm, and the jaws pass neighbours with a few mm to spare)
        lay = closed[i] + centring_shift(r, e["grasp_step"], centre, real_held)
        placed = lay + (np.array(scan) - np.array(scan[target])) @ R.T
        off_centre = closed[i] - (R @ det[i] + t)
        turn = np.degrees(np.arctan2(R[1, 0], R[0, 0]))       # tiles laid square in the RealSense's frame
        tiles = [[float(x), float(y), float(nearest_yaw(s, layout) + turn)] for (x, y), s in zip(placed, scan, strict=True)]
        real = outcomes[e["attempt_dir"]]
        jobs_out["replays"].append({
            "name": e["attempt_dir"], "spot": e["spot"],
            "gate": session == SESSION and e["attempt_dir"][:3] in GATE_ATTEMPTS,
            "states": [[_q(row)[j] for j in config.JOINTS] for row in r["state"]],
            "gripper_command": gripper_drive(r, e["grasp_step"], shift),
            "grasp_step": e["grasp_step"],
            "tiles": tiles, "target": target, "placement_error_mm": round(float(held_out[i]), 1),
            "close_off_map_mm": [round(float(v) * 1000, 1) for v in off_centre],
            "real": {"success": bool(e.get("success")), "clean": real["clean"], "kinds": real["kinds"],
                     "bumped": "collided" in real["kinds"], "grasp_clearance_mm": round(e["grasp_clearance_m"] * 1000, 1)}})
    jobs_out["placement_error_mm"] = {"median": round(float(np.median(held_out)), 1),
                                      "p90": round(float(np.percentile(held_out, 90)), 1)}
    (out / "replay_jobs.json").write_text(json.dumps(jobs_out))
    print(f"{len(jobs_out['replays'])} replays of {policy} in {out / 'replay_jobs.json'}; tiles placed by a map fitted "
          f"without each attempt, held out {jobs_out['placement_error_mm']['median']} mm median, "
          f"{jobs_out['placement_error_mm']['p90']} mm 90th percentile (over {len(rows)} attempts)")
    return jobs_out


def centring_shift(row, grasp_step, centre, held_reading):
    """Base xy, m, from the squeezed tile (pressed on the fixed jaw) to where it lay: the middle of the jaws' slack at
    the opening they closed from, toward the moving jaw (no `p`, pushed its own, was pressed, so they came down around
    it). The moving jaw is on kinematics.pincer_tip's side of the grip point, whatever that function's name says: on
    the sim gripper it lands inside the moving jaw, and real wrist frames have the still jaw toward base +y, away from
    it (2026-12-03). The slack is the points over a held tile's reading times the jaw tip's travel per point."""
    q = _q(row["state"][grasp_step])
    toward_moving = kinematics.pincer_tip(q)[:2] - grip_point(q, centre)[:2]
    toward_moving /= np.linalg.norm(toward_moving)
    slack_mm = max(0.0, float(row["state"][grasp_step][5]) - held_reading) * JAW_MM_PER_PCT
    return toward_moving * slack_mm / 2 / 1000


def gripper_drive(row, grasp_step, shift):
    """The sim gripper's targets: the measured opening until the close (what the jaws really did on the way down),
    then the real command (shut: the squeeze). Shifted so a held tile reads in the sim as it did on the arm."""
    measured, command = row["state"][:, 5], row["action"][:, 5]
    return [float(v + shift) for v in np.r_[measured[:grasp_step], command[grasp_step:]]]


def table_plane(rows):
    """The table (z0, slope x, slope y) in the frame of the offset arm: at every hover and close, the pincer tip keeps the
    height above config's table that the bench's arm model gives it (that plane was touch-tested against that model;
    the arm check, with the RealSense's pose free, can't set heights). 2026-12-03: fits each session's hovers and
    closes within 3 mm, and 20261118_221723 and 20261129_100338 agree to 1 mm."""
    pts = []
    for r in rows:
        for k in (0, r["event"]["grasp_step"]):
            plain = kinematics.pincer_tip(_q(r["state"][k], {}))
            off = kinematics.pincer_tip(_q(r["state"][k]))
            pts.append([off[0], off[1], off[2] - (plain[2] - config.table_z(*plain[:2]))])
    pts = np.array(pts)
    A = np.c_[np.ones(len(pts)), pts[:, :2]]
    plane = np.linalg.lstsq(A, pts[:, 2], rcond=None)[0]
    return [float(v) for v in plane], float(np.abs(pts[:, 2] - A @ plane).max())


def _q(row, offsets=ARM_OFFSETS_DEG):
    """A trace row as a lerobot pose dict, the arm check's offsets added: the joints the sim arm is driven to."""
    q = dict(zip(config.JOINTS, (float(v) for v in row), strict=True))
    return {j: v + offsets.get(j, 0.0) for j, v in q.items()}


def judge(result, real):
    """The sim's outcome in the bench's terms, and whether it matches the real one."""
    lifted = result["target_rise_mm"] >= LIFTED_MM
    touched = [n for n in result["neighbours"] if n["moved_mm"] >= TOUCH_MM or n["turned_deg"] >= TOUCH_DEG]
    sim_clean = lifted and not touched
    return {"lifted": lifted, "touched": [n["index"] for n in touched], "clean": sim_clean,
            "matches": sim_clean == real["clean"] and lifted == real["success"]}


def report(out):
    jobs_in = json.loads((out / "replay_jobs.json").read_text())
    results = {json.loads(line)["name"]: json.loads(line) for line in open(out / "replay_results.jsonl")}
    rows = []
    print(f"{'attempt':16}{'spot':>5}  {'real':14}{'sim':30}{'match':>6}  {'tile placed ±':>13}")
    for job in jobs_in["replays"]:
        res = results.get(job["name"])
        if res is None:
            continue
        verdict = judge(res, job["real"])
        real = "clean" if job["real"]["clean"] else ("bumped" if job["real"]["bumped"] else "not clean")
        moved = max((n["moved_mm"] for n in res["neighbours"]), default=0.0)
        sim = ("lifted" if verdict["lifted"] else "NOT lifted") + (
            f", touched {len(verdict['touched'])} ({moved:.1f}mm)" if verdict["touched"] else ", clean")
        rows.append({**verdict, "gate": job["gate"], "bumped": job["real"]["bumped"], "name": job["name"], "moved": moved})
        print(f"{job['name'][:15]:16}{job['spot']:>5}  {real:14}{sim:30}{'yes' if verdict['matches'] else 'NO':>6}"
              f"  {job['placement_error_mm']:10.1f}mm{'  (gate)' if job['gate'] else ''}")
    gate = [r for r in rows if r["gate"]]
    bumps = [r for r in gate if r["bumped"]]
    print(f"\nAll: outcome matches on {sum(r['matches'] for r in rows)} of {len(rows)}; "
          f"lifted in sim {sum(r['lifted'] for r in rows)} of {len(rows)}.")
    if gate:                    # the plan's gate is set on one session's attempts (SESSION)
        passed = sum(r["matches"] for r in gate) >= 8 and sum(r["matches"] for r in bumps) >= 4
        print(f"Gate (the plan's ten): {sum(r['matches'] for r in gate)} of {len(gate)} match (needs 8), "
              f"bumps {sum(r['matches'] for r in bumps)} of {len(bumps)} (needs 4).\nGate: {'PASS' if passed else 'FAIL'}")
    untouched = [r for r in rows if not r["bumped"]]
    print(f"Contact: real bumps touched {sum(bool(r['touched']) for r in rows if r['bumped'])} of "
          f"{sum(r['bumped'] for r in rows)}; others touched {sum(bool(r['touched']) for r in untouched)} of {len(untouched)}.")
    # Threshold-free: does the sim shove neighbours further in the attempts a person called bumps?
    bumped = [r["moved"] for r in rows if r["bumped"]]
    clean = [r["moved"] for r in rows if not r["bumped"]]
    if bumped and clean:
        auc = np.mean([(b > c) + 0.5 * (b == c) for b in bumped for c in clean])
        print(f"Ranking: the sim's largest neighbour move is bigger in a real bump than in a clean attempt {auc:.0%} of "
              f"the time (50% is chance; bumps {sorted(bumped)} mm, others median {np.median(clean):.1f} mm)")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["jobs", "report"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--sessions", type=Path, default=config.REPO / "sessions")
    parser.add_argument("--session", default=SESSION)
    args = parser.parse_args()
    if args.step == "jobs":
        jobs(args.sessions, args.out, args.session)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
