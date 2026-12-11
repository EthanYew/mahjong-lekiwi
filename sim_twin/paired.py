"""The co-training gate: does v13 plan the same moves from a twin frame as from the real one, at the same joints?

    python -m sim_twin.paired jobs OUT [--sessions DIR]     # lerobot env: a layout and render jobs per session
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --wrist-jobs OUT/<session>/jobs.json \\
        --layout OUT/<session>/twin_layout.json --renderer ovrtx --light 0.3          # once per session
    python -m sim_twin.paired score OUT [--sessions DIR]    # lerobot env, GPU: v13 on both, the table
    python -m sim_twin.paired why OUT --model so101_new_calib.xml    # which part of the picture the gap comes from

Open loop: each pair is one moment of a real v13 attempt. Both frames go to `Policy.plan` with the attempt's own state;
only the picture differs. Five moments: the hover, half way down, just before the close, just after it, and the lift
(picks only). After the close the picked tile is at the jaws' centre, where the squeeze takes it, and goes up with them.

Compared: where the jaws' centre would be 1 s out (mm apart), and the gripper command over that second (mean percent
apart). Two yardsticks from the same moments:
- `jitter`: the real frame against itself at the brightness v13 was trained to ignore (make_policy.AUGMENT);
- `other spot`: the twin's frame from another spot at the same moment. A gap near this means the twin's picture carries
  nothing about where this tile is.

The rule, fixed before the first run: in each session and moment, a spot agrees if its median twin gap is no larger
than the 95th percentile of all spots' jitter gaps there, in both measures. A spot passes if it agrees at every moment
of both sessions. Spots that don't pass stay out of the sim data.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config, kinematics  # noqa: E402
from sim_twin import probe, replay, spec, twin, wrist_sheet  # noqa: E402
from sim_twin import wrist_overlay as wo  # noqa: E402

SESSIONS_USED = ("20261129_100338_bench", "20261118_221723_bench")   # bright daylight; ceiling light
PHASES = ("hover", "descent", "preclose", "close", "lift")
BEFORE_CLOSE = 10       # steps before the command to shut
LIFTED_AFTER = 45       # steps after it: 1.5 s, the tile off the table
BRIGHTNESS = (0.6, 0.8, 1.2, 1.4)   # across make_policy.AUGMENT's range
AHEAD = probe.AHEAD
MEASURES = ("tool_mm", "grip_pct")
YARDSTICK = 95          # percentile of the jitter gaps
GRIP = config.JOINTS.index("gripper")
JAW_RAD = (-0.103, 0.0224)      # jaw joint = a + b x gripper reading (fit_jaw_camera.py, 2026-12-10)
JAW_GROW_PX = 31                # `why`: the outline grown by this, to cover the tape on the 11-29 tips


def phase_steps(grasp_step, steps, picked):
    """{moment: step} of one attempt; `lift` only for a pick that ran long enough."""
    out = {"hover": 0, "descent": grasp_step // 2, "preclose": max(grasp_step - BEFORE_CLOSE, 0),
           "close": min(grasp_step + wrist_sheet.CLOSE_AFTER, steps - 1)}
    if picked and grasp_step + LIFTED_AFTER < steps:
        out["lift"] = grasp_step + LIFTED_AFTER
    return out


def tool_pose(state):
    """(p, R) of the tool in the base frame at lerobot readings, with the arm check's offsets."""
    q = {j: float(v) + replay.ARM_OFFSETS_DEG.get(j, 0.0) for j, v in zip(config.JOINTS, state, strict=True)}
    return kinematics.forward(q)


def resting(tile):
    """(centre, R) in the base frame of a tile [x, y, yaw_deg] lying on the table."""
    x, y, yaw = tile
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return (np.array([x, y, spec.table_z(x, y) + spec.TILE_SIZE_M[2] / 2]),
            np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))


def carried(tile, grasp_state, state):
    """(centre, R) of a tile gripped where it lay at grasp_state, once the arm is at state."""
    p, R = resting(tile)
    p0, R0 = tool_pose(grasp_state)
    p1, R1 = tool_pose(state)
    return p1 + R1 @ R0.T @ (p - p0), R1 @ R0.T @ R


def jobs_for(sdir, layout_path, out, target_from_close=False):
    """Render jobs for every v13 attempt's moments in one session, as OUT/jobs.json. target_from_close: the picked tile
    lies where the attempt's own close says it did (picks only), not where the scan put it."""
    events = [json.loads(line) for line in open(sdir / "events.jsonl")]
    layout = json.loads(Path(layout_path).read_text())
    spec.set_table_plane(*layout["table_plane"])
    spots = spec.spots()
    centre = probe.jaw_centre_tool()
    rows = []
    closed = [e for e in events if e["type"] == "attempt" and e.get("grasp_step") is not None
              and e.get("policy") == probe.POLICY]
    # held: the reading at the end of a pick (as replay.py has it); a miss ends with the jaws shut on nothing
    picks = [e for e in closed if e.get("success")]
    held_reading = (float(np.median([np.load(sdir / e["attempt_dir"] / "act_trace.npz")["state"][-1][GRIP]
                                     for e in picks])) if picks else None)
    for e in closed:
        name = e["attempt_dir"]
        state = np.load(sdir / name / "act_trace.npz")["state"]
        scan = wo.scan_before(events, name)
        if e.get("detection_xy") is None or not scan:
            print(f"{name}: no detection or no scan before it, left out")
            continue
        tiles = wrist_sheet.mapped([[float(x), float(y), float(wrist_sheet.nearest_yaw((x, y), spots))] for x, y in scan],
                                   layout_path)
        target = int(np.argmin([np.hypot(x - e["detection_xy"][0], y - e["detection_xy"][1]) for x, y in scan]))
        picked = bool(e.get("success"))
        steps = phase_steps(e["grasp_step"], len(state), picked)
        if target_from_close and picked:
            xy = (replay.grip_point(replay._q(state[e["grasp_step"]]), centre)[:2]
                  + replay.centring_shift({"state": state}, e["grasp_step"], centre, held_reading))
            tiles = [*tiles]
            tiles[target] = [float(xy[0]), float(xy[1]), tiles[target][2]]
        for phase, k in steps.items():
            job = {"name": f"{name[:3]}_{e['spot']}_{phase}", "attempt": name, "spot": e["spot"], "phase": phase,
                   "frame": int(k), "picked": picked, "tiles": tiles,
                   "q": dict(zip(config.JOINTS, state[k].tolist(), strict=True))}
            if phase in ("close", "lift"):      # pinned there: in the jaws, physics would only shove or drop it
                # the squeeze takes it to the jaws' centre, wherever the scan had it
                xy = replay.grip_point(replay._q(state[steps["close"]]), centre)[:2]
                gripped = [float(xy[0]), float(xy[1]), tiles[target][2]]
                p, R = resting(gripped) if phase == "close" else carried(gripped, state[steps["close"]], state[k])
                job["held"] = {"tile": target, "pos": p.tolist(), "R": R.tolist()}
            rows.append(job)
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def brightened(frame, factor):
    return np.clip(frame.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def planned(chunk, anchor, centre):
    """(jaw centre in the base frame AHEAD steps out, mm; gripper commands up to then) of a planned chunk."""
    anchor = np.asarray(anchor, float)
    p, R = tool_pose(anchor + chunk[AHEAD])
    return (p + R @ centre) * 1000, anchor[GRIP] + chunk[:AHEAD + 1, GRIP]


def gap(a, b):
    """{measure: how far two plans are apart} of two `planned` results."""
    return {"tool_mm": float(np.linalg.norm(a[0] - b[0])), "grip_pct": float(np.mean(np.abs(a[1] - b[1])))}


def other_spot(rows, i):
    """The job at the same moment from the next spot round (same session), whose twin frame is the wrong one."""
    spots = sorted({r["spot"] for r in rows}, key=lambda s: int(s[1:]))
    phase = rows[i]["phase"]
    at = spots.index(rows[i]["spot"])
    for step in range(1, len(spots)):
        for r in rows:
            if r["phase"] == phase and r["spot"] == spots[(at + step) % len(spots)]:
                return r
    return None


def pasted(onto, source, mask):
    """`onto` with `source`'s pixels where the mask is, the seam feathered a few pixels."""
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2)[..., None]
    return np.clip(source * a + onto * (1 - a), 0, 255).astype(np.uint8)


def colour_matched(sim, real):
    """The twin's frame with each channel's mean and spread set to the real one's: exposure and colour cast."""
    s, r = sim.astype(np.float32), real.astype(np.float32)
    out = (s - s.mean((0, 1))) / (s.std((0, 1)) + 1e-6) * r.std((0, 1)) + r.mean((0, 1))
    return np.clip(out, 0, 255).astype(np.uint8)


def swaps(real, sim, jaws):
    """The twin's frame with one thing at a time taken from the real one: which of them is the gap?"""
    tiles = (probe.tile_mask(real) | probe.tile_mask(sim)).astype(bool) & ~jaws
    rest = ~(jaws | tiles)
    return {"twin": sim, "real jaws": pasted(sim, real, jaws), "real tiles": pasted(sim, real, tiles),
            "real surroundings": pasted(sim, real, rest), "real jaws and tiles": pasted(sim, real, jaws | tiles),
            "colour matched": colour_matched(sim, real)}


def jaw_outline(model_xml):
    """gripper reading -> the jaws' pixels, from the sweep's fitted pose, grown to take in what was taped on them."""
    from sim_twin import fit_jaw_camera as fit
    from sim_twin import wrist_camera
    from scipy.spatial.transform import Rotation
    camera = wrist_camera.load()
    stored = json.loads((wrist_camera.ASSETS / "wrist_camera.json").read_text())["fits"][twin.CAMERA]
    T = kinematics._TOOL @ np.array(stored["T_tool_cam"])
    pose = np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]
    lens, gripper = wrist_camera.Lens(camera), fit.Gripper(model_xml)
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (JAW_GROW_PX, JAW_GROW_PX))

    def outline(reading):
        mask = fit.silhouette(gripper.triangles(JAW_RAD[0] + JAW_RAD[1] * reading), pose, lens, scale=1.0)
        return cv2.dilate(mask.astype(np.uint8), grow).astype(bool)

    return outline


def why(policy, sdir, out, outline):
    """[{phase, variant, tool_mm, grip_pct}]: every job's swaps against the plan on the real frame."""
    centre = probe.jaw_centre_tool()
    rows = []
    for job in json.loads((out / "jobs.json").read_text()):
        trace = np.load(sdir / job["attempt"] / "act_trace.npz")
        anchor = trace["anchor"]
        delta = (trace["state"][job["frame"]] - anchor).astype(np.float32)
        real = wo.frame(sdir / job["attempt"], job["frame"])
        sim = cv2.imread(str(out / f"{job['name']}_sim.png"))
        if real is None or sim is None:
            continue
        base = planned(policy.plan(real, delta), anchor, centre)
        for name, img in swaps(real, sim, outline(trace["state"][job["frame"]][GRIP])).items():
            rows.append({"phase": job["phase"], "variant": name,
                         **gap(base, planned(policy.plan(img, delta), anchor, centre))})
    return rows


def why_report(results):
    lines = []
    for m, label in zip(MEASURES, ("jaw centre mm", "gripper %"), strict=True):
        for session, rows in results.items():
            lines.append(f"\n{session}: median {label} from the real frame's plan")
            lines.append(f"{'variant':20} " + " ".join(f"{p:>9}" for p in PHASES))
            for name in dict.fromkeys(r["variant"] for r in rows):
                cells = [[r[m] for r in rows if r["variant"] == name and r["phase"] == p] for p in PHASES]
                lines.append(f"{name:20} " + " ".join(f"{np.median(c):9.1f}" if c else f"{'-':>9}" for c in cells))
    return "\n".join(lines)


def score_session(policy, sdir, out):
    """One row per job: the twin gap, the jitter gaps and the other-spot gap."""
    jobs = json.loads((out / "jobs.json").read_text())
    centre = probe.jaw_centre_tool()
    rows = []
    for i, job in enumerate(jobs):
        trace = np.load(sdir / job["attempt"] / "act_trace.npz")
        anchor = trace["anchor"]
        delta = (trace["state"][job["frame"]] - anchor).astype(np.float32)
        real = wo.frame(sdir / job["attempt"], job["frame"])
        sim = cv2.imread(str(out / f"{job['name']}_sim.png"))
        if real is None or sim is None:
            print(f"{job['name']}: {'no real frame' if real is None else 'not rendered'}")
            continue

        def plan(img, delta=delta, anchor=anchor):
            return planned(policy.plan(img, delta), anchor, centre)

        base = plan(real)
        wrong = other_spot(jobs, i)
        wrong_img = cv2.imread(str(out / f"{wrong['name']}_sim.png")) if wrong else None
        rows.append({"spot": job["spot"], "phase": job["phase"], "attempt": job["attempt"], "sim": gap(base, plan(sim)),
                     "jitter": [gap(base, plan(brightened(real, f))) for f in BRIGHTNESS],
                     "other_spot": gap(base, plan(wrong_img)) if wrong_img is not None else None})
    return rows


def by_phase(rows):
    """{moment: {n, yardstick, sim, jitter, other_spot}} per measure: medians, and the jitter's 95th percentile."""
    out = {}
    for phase in PHASES:
        at = [r for r in rows if r["phase"] == phase]
        if not at:
            continue
        cell = {"n": len(at)}
        for m in MEASURES:
            jitter = [j[m] for r in at for j in r["jitter"]]
            wrong = [r["other_spot"][m] for r in at if r["other_spot"]]
            cell[m] = {"sim": float(np.median([r["sim"][m] for r in at])), "jitter": float(np.median(jitter)),
                       "yardstick": float(np.percentile(jitter, YARDSTICK)),
                       "other_spot": float(np.median(wrong)) if wrong else None}
        out[phase] = cell
    return out


def verdicts(rows):
    """{spot: {moment: {measure: (median twin gap, agrees)}}} of one session, by the rule in the module's docstring."""
    table = by_phase(rows)
    out = {}
    for spot in sorted({r["spot"] for r in rows}, key=lambda s: int(s[1:])):
        for phase, cell in table.items():
            at = [r for r in rows if r["spot"] == spot and r["phase"] == phase]
            for m in MEASURES:
                if at:
                    value = float(np.median([r["sim"][m] for r in at]))
                    out.setdefault(spot, {}).setdefault(phase, {})[m] = (value, value <= cell[m]["yardstick"])
    return out


ALWAYS = PHASES[:4]     # every attempt has these; `lift` only a pick


def passing(sessions_verdicts):
    """Spots that agree at every moment of every session, in both measures. A spot missing from a session, or without
    one of the moments every attempt has there, doesn't pass: unchecked isn't agreeing."""
    spots = sorted({s for v in sessions_verdicts for s in v}, key=lambda s: int(s[1:]))

    def agrees(v, s):
        ms = v.get(s)
        return (ms is not None and all(p in ms for p in ALWAYS)
                and all(ok for m in ms.values() for _, ok in m.values()))
    return [s for s in spots if all(agrees(v, s) for v in sessions_verdicts)]


def report(results):
    lines = []
    for session, rows in results.items():
        lines.append(f"\n{session}: median gap from v13's plan on the real frame ({AHEAD} steps out)")
        lines.append(f"{'moment':9} {'n':>3} | {'jaw centre mm: twin':>20} {'jitter':>7} {'(95th)':>7} {'other':>6} | "
                     f"{'gripper %: twin':>16} {'jitter':>7} {'(95th)':>7} {'other':>6}")
        for phase, cell in by_phase(rows).items():
            t, g = cell["tool_mm"], cell["grip_pct"]
            lines.append(f"{phase:9} {cell['n']:3} | {t['sim']:20.1f} {t['jitter']:7.1f} {t['yardstick']:7.1f} "
                         f"{t['other_spot'] or 0:6.1f} | {g['sim']:16.1f} {g['jitter']:7.1f} {g['yardstick']:7.1f} "
                         f"{g['other_spot'] or 0:6.1f}")
        lines.append("by spot, jaw centre mm (* outside the yardstick, + gripper outside):")
        lines.append(f"{'spot':5} " + " ".join(f"{p:>10}" for p in PHASES))
        for spot, phases in verdicts(rows).items():
            cells = []
            for p in PHASES:
                if p not in phases:
                    cells.append(f"{'-':>10}")
                    continue
                mm, mm_ok = phases[p]["tool_mm"]
                _, grip_ok = phases[p]["grip_pct"]
                cells.append(f"{mm:8.1f}{' ' if mm_ok else '*'}{' ' if grip_ok else '+'}")
            lines.append(f"{spot:5} " + " ".join(cells))
    spots = passing([verdicts(rows) for rows in results.values()])
    lines.append(f"\nSpots that pass: {', '.join(spots) if spots else 'none'}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["jobs", "score", "why"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, help="why: the SO-101 MJCF (so101_new_calib.xml), for the jaws' outline")
    parser.add_argument("--target-from-close", action="store_true",
                        help="jobs: lay the picked tile where the attempt's close says it was, not where the scan did")
    parser.add_argument("--sessions", type=Path, default=probe.SESSIONS, help="the main checkout's sessions/ (default %(default)s)")
    args = parser.parse_args()
    if args.step == "jobs":
        for session in SESSIONS_USED:
            out = args.out / session
            out.mkdir(parents=True, exist_ok=True)
            twin.layout(args.sessions, out / "twin_layout.json", session=session)
            rows = jobs_for(args.sessions / session, out / "twin_layout.json", out, args.target_from_close)
            print(f"{len(rows)} jobs in {out / 'jobs.json'}; render with\n  ~/IsaacLabTutorial/.venv/bin/python -m "
                  f"sim_twin.scene --wrist-jobs {out / 'jobs.json'} --layout {out / 'twin_layout.json'} "
                  f"--renderer ovrtx --light 0.3     # or the session's --lighting (fit_lighting.py) and --base (fit_base.py)")
        return
    if args.step == "why" and not args.model:
        parser.error("why needs --model so101_new_calib.xml")
    from mahjong.policy import Policy
    policy = Policy(probe.POLICY)
    if args.step == "why":
        outline = jaw_outline(args.model)
        results = {s: why(policy, args.sessions / s, args.out / s, outline) for s in SESSIONS_USED}
        text = why_report(results)
        print(text)
        (args.out / "step4_why.json").write_text(json.dumps(results, indent=1) + "\n")
        (args.out / "step4_why.txt").write_text(text + "\n")
        return
    results = {s: score_session(policy, args.sessions / s, args.out / s) for s in SESSIONS_USED}
    text = report(results)
    print(text)
    (args.out / "step4.json").write_text(json.dumps(results, indent=1) + "\n")
    (args.out / "step4.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
