"""What v13 does with real and twin wrist frames, and what in a frame or in the arm moves it: step 5's gap, without Isaac.

    python -m sim_twin.probe mat  [--sessions DIR] [--out DIR]     # frame 0 only: the chunk v13 plans
    python -m sim_twin.probe loop [--sessions DIR] [--steps 60]    # a closed loop: frame 0 warped as the arm moves
    python -m sim_twin.probe jobs --out DIR                         # the twin's frame 0s to render again (Isaac)
    python -m sim_twin.probe loop --twin-frames DIR                 # the loop on them

Why: in step 5's closed-loop runs v13 turned the pan negative from its first step at every spot (−2.5° by 1 s, against
~0 on the arm), closed 10-12 mm sideways of the tile, pinched its edge and dropped it. Four scene fixes didn't touch it.
A closed-loop Isaac run takes ~25 min and folds everything into one noisy number; these take a minute or two and ask v13
directly. Findings: docs/sim_twin_step5_findings.md.

`mat`: each attempt's frame 0 with its state, through `Policy.plan` (the whole chunk, before ensembling). It reports the
chunk's pan and roll 30 steps out and how far the jaws' centre would move, as each frame is, with only its mat changed:
- `slide±N`: the mat moved N px across its stripes (they run top to bottom in the frame), tiles and jaws kept in place;
- `black`, `green`, `grey`: a plain surface, shaded by the mat's own light;
- `real-mat` / `twin-mat`: the other session's mat under this frame's tiles, at the same spot.
Compare twin with real **by spot**: the planned sideways move runs from +20 mm at S1 to −11 mm at S14, and the twin
sessions don't have every spot twice.

`loop`: v13 steered in a closed loop with no physics and no renderer. The frame is frame 0 warped to the camera's pose
at each step through the twin's camera model (`wrist_camera.pose_base`), as seen on a plane 10 mm above the table, with
the jaws (fixed to the camera) pasted back. The readings come from a simple arm: `follow` (the twin's: it moves at once,
0.3 of the way to command plus sag each step) or `lag6` (the arm's readings don't move for the first ~7 steps; this one
follows the command of 6 steps before). It runs real and twin frame 0s from the same spots, as they are, on the other's
mat, and on plain black. With `follow` and the twin's frame it reproduces the twin's logged drift (−2.7° at 2 s,
against about −3° logged at 1 s).

The masks: tile tops by their green (the olive stripe is yellower and brighter), grown to take in their white sides; the
jaws from `assets/jaw_layer_hover.png`, which sits at the same pixels in every frame. The mat under them is filled down
each column (the stripes run along the columns), so a slid mat has no ghost tiles. Twin tiles' grey sides are caught
only partly.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config, kinematics  # noqa: E402
from sim_twin import replay, servo, wrist_camera  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
SESSIONS = Path.home() / "Projects/mahjong-lekiwi/sessions"
REAL = ("20261129_100338_bench", "20261118_221723_bench")
TWIN = ("20261204_001806_bench", "20261204_004731_bench")
POLICY = "pickup_mat_cl_v13"
AHEAD = 30                  # chunk steps (1 s): early enough to be frame 0's intent, late enough to show it
SLIDES = (-40, -20, -10, -5, 5, 10, 20, 40)
PLAIN = {"black": (25, 25, 25), "green": (60, 110, 50), "grey": (140, 140, 140)}     # BGR
TILE_MIN_PX = 1500
GROW = (13, 41)             # a tile top's mask grown this much (w, h px) takes in its white sides, with a thin ring of mat
PLANE_ABOVE_TABLE_M = 0.010     # the warp's one plane: between the mat and the tile tops (20 mm)
FOLLOW = 0.3                # of the way to the target per step, in the arm models
LAG_STEPS = 6
LOOP_SHOW = (10, 20, 30, 45, 59, 90, 120, 149)    # those within the run's steps
PAN, ROLL = config.JOINTS.index("shoulder_pan"), config.JOINTS.index("wrist_roll")
LIFT, ELBOW = config.JOINTS.index("shoulder_lift"), config.JOINTS.index("elbow_flex")


# --- frames ---

def jaw_mask(path=ASSETS / "jaw_layer_hover.png"):
    layer = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return (layer[..., 3] > 20).astype(np.uint8)


def tile_mask(frame_bgr, grow=None):
    """1 on the face-down tiles (green tops, grown over their sides), 0 on the mat."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = ((h >= 27) & (h <= 50) & (s > 70) & (v < 150)).astype(np.uint8)
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(green)
    keep = np.isin(labels, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > TILE_MIN_PX]).astype(np.uint8)
    return cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, grow or GROW))


def fill_columns(frame, mask):
    """The frame with masked pixels filled down each column, between the nearest mat pixels above and below."""
    out = frame.astype(np.float32).copy()
    rows = np.arange(frame.shape[0])
    for x in range(frame.shape[1]):
        hole = mask[:, x] > 0
        if not hole.any():
            continue
        if hole.all():
            out[:, x] = out[:, x - 1] if x else out[:, x]
            continue
        for c in range(frame.shape[2]):
            out[hole, x, c] = np.interp(rows[hole], rows[~hole], out[~hole, x, c])
    return out.astype(np.uint8)


def keep_over(frame, mask, background):
    return np.where(mask[..., None] > 0, frame, background).astype(np.uint8)


def slide(frame, mask, px):
    """The mat moved px across the frame (border reflected), the tiles and jaws where they were."""
    mat = fill_columns(frame, mask)
    moved = cv2.warpAffine(mat, np.float32([[1, 0, px], [0, 1, 0]]), (frame.shape[1], frame.shape[0]),
                           borderMode=cv2.BORDER_REFLECT)
    return keep_over(frame, mask, moved)


def plain(frame, mask, bgr):
    """A plain surface in place of the mat, shaded by the mat's own light (its blurred brightness)."""
    grey = cv2.cvtColor(fill_columns(frame, mask), cv2.COLOR_BGR2GRAY).astype(np.float32)
    shade = cv2.GaussianBlur(grey, (0, 0), 40)
    shade /= max(float(shade.mean()), 1.0)
    return keep_over(frame, mask, np.clip(np.array(bgr, np.float32) * shade[..., None], 0, 255))


def other_mat(frame, mask, donor, donor_mask):
    """This frame's tiles and jaws over the donor frame's mat."""
    return keep_over(frame, mask, fill_columns(donor, donor_mask))


def first_frame(attempt_dir):
    cap = cv2.VideoCapture(str(attempt_dir / "wrist.mp4"))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else cv2.imread(str(attempt_dir / "wrist_0000.jpg"))


def attempts(session_dir, policy=POLICY):
    """(spot, attempt dir) of each of the policy's attempts, in order."""
    out = []
    for line in (session_dir / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["type"] == "attempt" and e.get("policy") == policy and (session_dir / e["attempt_dir"]).is_dir():
            out.append((e["spot"], session_dir / e["attempt_dir"]))
    return out


def first_by_spot(session_dir):
    """{spot: its first attempt's dir}."""
    out = {}
    for spot, d in attempts(session_dir):
        out.setdefault(spot, d)
    return out


# --- frame 0: the planned chunk ---

def jaw_centre_tool():
    return np.array(json.loads(replay.JAW_CENTRE.read_text())["centre_tool_m"])


def planned(chunk, anchor, ahead=AHEAD, centre=None):
    """{pan, roll, dx_mm, dy_mm}: the chunk's pan and roll (degrees from the anchor) `ahead` steps out, and how far the
    jaws' centre would have moved in the base frame by then (the arm check's offsets on both poses)."""
    centre = jaw_centre_tool() if centre is None else centre

    def at(row):
        q = {j: float(v) + replay.ARM_OFFSETS_DEG.get(j, 0.0) for j, v in zip(config.JOINTS, row, strict=True)}
        p, R = kinematics.forward(q)
        return p + R @ centre

    anchor = np.asarray(anchor, float)
    move = (at(anchor + chunk[ahead]) - at(anchor))[:2] * 1000
    return {"pan": float(chunk[ahead, PAN]), "roll": float(chunk[ahead, ROLL]),
            "dx_mm": float(move[0]), "dy_mm": float(move[1])}


def mat_variants(frame, mask, donor=None, donor_mask=None, donor_name=None):
    out = {"as is": frame}
    out.update({f"slide{px:+d}": slide(frame, mask, px) for px in SLIDES})
    out.update({name: plain(frame, mask, bgr) for name, bgr in PLAIN.items()})
    if donor is not None:
        out[donor_name] = other_mat(frame, mask, donor, donor_mask)
    return out


def mat_test(policy, sessions_dir, out_dir=None):
    """Every variant of every attempt's frame 0: {session: {variant: [{spot, pan, roll, dx_mm, dy_mm} per attempt]}}."""
    jaws = jaw_mask()
    frames = {}
    for s in REAL + TWIN:
        for spot, d in attempts(sessions_dir / s):
            trace = np.load(d / "act_trace.npz")
            f = first_frame(d)
            frames.setdefault(s, []).append((spot, d, f, tile_mask(f) | jaws, trace["state"][0], trace["anchor"]))
    donors = {s: {spot: (f, m) for spot, _, f, m, _, _ in reversed(rows)} for s, rows in frames.items()}
    results = {}
    for s, rows in frames.items():
        donor_session, donor_name = (REAL[0], "real-mat") if s in TWIN else (TWIN[-1], "twin-mat")
        sheets = set()
        for spot, _, f, m, state, anchor in rows:
            donor = donors[donor_session].get(spot)
            vs = mat_variants(f, m, *(donor or (None, None)), donor_name)
            if out_dir is not None and spot in ("S1", "S9") and spot not in sheets:
                sheets.add(spot)
                sheet = np.vstack([np.hstack([vs[k] for k in ks]) for ks in
                                   (("as is", "slide-20", "slide+20"), ("black", "green", donor_name if donor else "grey"))])
                cv2.imwrite(str(out_dir / f"{s[:15]}_{spot}.jpg"), cv2.resize(sheet, None, fx=0.5, fy=0.5))
            delta = (state - anchor).astype(np.float32)
            for name, img in vs.items():
                results.setdefault(s, {}).setdefault(name, []).append({"spot": spot, **planned(policy.plan(img, delta), anchor)})
    return results


def by_spot(plans):
    """{spot: {pan, roll, dx_mm, dy_mm}}, averaged over a spot's attempts."""
    out = {}
    for p in plans:
        out.setdefault(p["spot"], []).append(p)
    return {s: {k: float(np.mean([p[k] for p in ps])) for k in ("pan", "roll", "dx_mm", "dy_mm")} for s, ps in out.items()}


def against(plans, reference):
    """The median over shared spots of plans minus reference (both by spot), and how many spots."""
    a, b = by_spot(plans), by_spot(reference)
    spots = sorted(set(a) & set(b))
    if not spots:
        return None, 0
    return {k: float(np.median([a[s][k] - b[s][k] for s in spots])) for k in ("pan", "roll", "dx_mm", "dy_mm")}, len(spots)


def mat_report(results, reference=REAL[0]):
    """Rows: each session and variant against the reference session as it is, paired by spot."""
    rows = []
    for s, by in results.items():
        for name, plans in by.items():
            gap, n = against(plans, results[reference]["as is"])
            if gap is not None:
                rows.append({"session": s, "variant": name, "spots": n, **{k: round(v, 2) for k, v in gap.items()}})
    return rows


# --- a closed loop without Isaac ---

class FrameWarp:
    """Frame 0 as the camera would see it from another pose: each pixel's ray meets one plane (the table, raised), and
    is looked up where frame 0's camera saw that point. The jaws ride the camera, so their pixels are kept."""

    def __init__(self, frame0, q0, model, table_plane, keep=None, above_m=PLANE_ABOVE_TABLE_M):
        self.frame0, self.model, self.keep = frame0, model, keep
        h, w = frame0.shape[:2]
        self.shape = (h, w)
        self.K = model["K"]
        u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        self.rays = np.linalg.inv(self.K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
        z0, sx, sy = table_plane
        self.normal, self.level = np.array([-sx, -sy, 1.0]), z0 + above_m      # z - sx x - sy y = level
        self.T0_inv = np.linalg.inv(wrist_camera.pose_base(q0, model))

    def at(self, q):
        T = wrist_camera.pose_base(q, self.model)
        origin, rays = T[:3, 3], T[:3, :3] @ self.rays
        reach = (self.level - self.normal @ origin) / (self.normal @ rays)
        points = origin[:, None] + reach * rays
        cam0 = self.T0_inv @ np.vstack([points, np.ones(points.shape[1])])
        uv = self.K @ cam0[:3]
        uv = uv[:2] / uv[2]
        mx, my = (c.reshape(self.shape).astype(np.float32) for c in uv)
        out = cv2.remap(self.frame0, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if self.keep is not None:
            out[self.keep > 0] = self.frame0[self.keep > 0]
        return out


def servo_step(state, command, params):
    """The next reading from the fitted servo deadband (sim_twin/servo.py), joints in config.JOINTS order; the gripper
    reads its command. Its lean stands in for the sag."""
    out = np.asarray(command, float).copy()
    for i, j in enumerate(config.JOINTS):
        p = params.get(j)
        if p is None:
            continue
        e = command[i] + p["lean"] - state[i]
        out[i] = state[i] + (p["rate"] * (e - np.sign(e) * p["band"]) if abs(e) > p["band"] else 0.0)
    return out


def arm_step(arm, state, commands, k, sag, servo_params=None):
    """The next reading from simple arm models (`follow`: the twin's in step 5; `lag6`: the arm's late start;
    `servo`: the deadband fitted to the arm's traces, the twin's from round 2)."""
    if arm == "servo":
        return servo_step(state, commands[k], servo_params if servo_params is not None else servo.load())
    if arm == "follow":
        return state + FOLLOW * (commands[k] + sag - state)
    if arm == "lag6":
        return state if k < LAG_STEPS else state + FOLLOW * (commands[k - LAG_STEPS] + sag - state)
    raise ValueError(f"unknown arm model {arm!r}")


def closed_loop(policy, warp, state0, anchor, arm, sag, steps=60):
    """Readings minus anchor (steps x joints) as the policy steers the arm model and sees the warped frame."""
    params = servo.load() if arm == "servo" else None
    policy.reset()
    state, anchor = np.asarray(state0, float).copy(), np.asarray(anchor, float)
    frame, commands, out = warp.frame0, [], []
    for k in range(steps):
        delta = policy.step(frame, (state - anchor).astype(np.float32))
        commands.append(anchor + np.asarray(delta, float))
        out.append(state - anchor)
        state = arm_step(arm, state, commands, k, sag, params)
        frame = warp.at(dict(zip(config.JOINTS, state, strict=True)))
    return np.array(out)


def render_jobs(sessions_dir, out_dir, twin=TWIN[-1]):
    """Wrist jobs for scene.py --wrist-jobs --layout: each spot's frame 0 in `twin` (its first attempt's starting
    readings), with every tile on its spot in the session's layout. Rendered again after a change to the scene, they
    stand in for the twin's frame 0s in `loop --twin-frames` (scene.py writes <spot>_sim.png beside the jobs)."""
    layout = json.loads((sessions_dir / twin / "twin_layout.json").read_text())
    tiles = [[*s["true_xy"], s["yaw_deg"]] for s in layout["spots"]]
    jobs = []
    for spot, d in sorted(first_by_spot(sessions_dir / twin).items(), key=lambda kv: int(kv[0][1:])):
        state = np.load(d / "act_trace.npz")["state"][0]
        jobs.append({"name": spot, "q": {j: float(v) for j, v in zip(config.JOINTS, state, strict=True)}, "tiles": tiles})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "jobs.json").write_text(json.dumps(jobs, indent=1) + "\n")
    (out_dir / "twin_layout.json").write_text(json.dumps(layout, indent=1) + "\n")
    return jobs


def twin_frame(spot, attempt_dir, twin_frames=None):
    """The twin's frame 0 at a spot: as rendered again into twin_frames (render_jobs), else as the session logged it."""
    if twin_frames is not None:
        f = cv2.imread(str(Path(twin_frames) / f"{spot}_sim.png"))
        if f is None:
            raise FileNotFoundError(f"no {spot}_sim.png in {twin_frames}: render the jobs first")
        return f
    return first_frame(attempt_dir)


def loop_test(policy, sessions_dir, steps=60, real=REAL[0], twin=TWIN[-1], arms=("follow", "lag6", "servo"),
              twin_frames=None):
    """{(frame source, variant, arm): [readings minus anchor per spot]} for real and twin frame 0s at their shared spots.
    twin_frames: a folder of the twin's frame 0s rendered again (render_jobs), in place of the logged ones."""
    layout = json.loads((sessions_dir / twin / "twin_layout.json").read_text())
    model = wrist_camera.from_fit(layout["wrist_camera"])
    sag = np.array([layout.get("sag_deg", {}).get(j, 0.0) for j in config.JOINTS])
    jaws = jaw_mask()
    r_by, t_by = first_by_spot(sessions_dir / real), first_by_spot(sessions_dir / twin)
    results = {}
    for spot in sorted(set(r_by) & set(t_by), key=lambda s: int(s[1:])):
        fr, ft = first_frame(r_by[spot]), twin_frame(spot, t_by[spot], twin_frames)
        mr, mt = tile_mask(fr) | jaws, tile_mask(ft) | jaws
        variants = {("real", "as is"): (fr, r_by[spot]), ("real", "twin mat"): (other_mat(fr, mr, ft, mt), r_by[spot]),
                    ("real", "black"): (plain(fr, mr, PLAIN["black"]), r_by[spot]),
                    ("twin", "as is"): (ft, t_by[spot]), ("twin", "real mat"): (other_mat(ft, mt, fr, mr), t_by[spot]),
                    ("twin", "black"): (plain(ft, mt, PLAIN["black"]), t_by[spot])}
        for (source, name), (f0, d) in variants.items():
            trace = np.load(d / "act_trace.npz")
            q0 = dict(zip(config.JOINTS, trace["state"][0].astype(float), strict=True))
            warp = FrameWarp(f0, q0, model, layout["table_plane"], keep=jaws)
            for arm in arms:
                results.setdefault((source, name, arm), []).append(
                    closed_loop(policy, warp, trace["state"][0], trace["anchor"], arm, sag, steps))
    return results


def loop_report(results, show=LOOP_SHOW):
    rows = []
    for (source, name, arm), runs in sorted(results.items(), key=lambda kv: (kv[0][2], kv[0][0])):
        m = np.median(np.stack(runs), 0)
        at = [k for k in show if k < len(m)]
        rows.append({"arm": arm, "frame": source, "variant": name, "spots": len(runs), "steps": at,
                     "pan": m[at, PAN].round(2).tolist(), "roll": m[at, ROLL].round(2).tolist(),
                     "lift": m[at, LIFT].round(2).tolist(), "elbow": m[at, ELBOW].round(2).tolist()})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("test", choices=["mat", "loop", "jobs"])
    p.add_argument("--sessions", type=Path, default=SESSIONS, help="the main checkout's sessions/ (default %(default)s)")
    p.add_argument("--out", type=Path, help="with mat: write probe.json and example sheets here; with jobs: the jobs")
    p.add_argument("--steps", type=int, default=60, help="with loop: policy steps (default %(default)s, 2 s)")
    p.add_argument("--twin-frames", type=Path, help="with loop: the twin's frame 0s rendered again here (jobs, then "
                   "scene.py --wrist-jobs DIR/jobs.json --layout DIR/twin_layout.json)")
    p.add_argument("--arms", default="follow,lag6,servo", help="with loop: the arm models (default %(default)s)")
    args = p.parse_args()
    if args.test == "jobs":
        if not args.out:
            p.error("jobs needs --out DIR")
        jobs = render_jobs(args.sessions, args.out)
        print(f"{len(jobs)} jobs in {args.out / 'jobs.json'}; render them with\n  ~/IsaacLabTutorial/.venv/bin/python -m "
              f"sim_twin.scene --wrist-jobs {args.out / 'jobs.json'} --layout {args.out / 'twin_layout.json'} "
              f"--renderer ovrtx --light 0.3")
        return
    from mahjong.policy import Policy
    policy = Policy(POLICY)
    if args.test == "mat":
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
        results = mat_test(policy, args.sessions, args.out)
        rows = mat_report(results)
        print(f"Against {REAL[0]} as it is, by spot (median of the spot differences); 30 steps out")
        print(f"{'session':16} {'variant':10} {'spots':>5} {'pan':>6} {'roll':>6} {'dx mm':>6} {'dy mm':>6}")
        for r in rows:
            print(f"{r['session'][:15]:16} {r['variant']:10} {r['spots']:5} {r['pan']:+6.2f} {r['roll']:+6.2f} "
                  f"{r['dx_mm']:+6.1f} {r['dy_mm']:+6.1f}")
        if args.out:
            (args.out / "probe.json").write_text(json.dumps({"results": results, "report": rows}, indent=1) + "\n")
    else:
        rows = loop_report(loop_test(policy, args.sessions, args.steps, arms=tuple(args.arms.split(",")),
                                     twin_frames=args.twin_frames))
        print(f"Readings minus anchor, median over spots, at steps {rows[0]['steps'] if rows else []}")
        for r in rows:
            print(f"{r['arm']:6} {r['frame']} frame 0, {r['variant']:8} ({r['spots']} spots): pan {r['pan']}  roll {r['roll']}  "
                  f"lift {r['lift']}  elbow {r['elbow']}")


if __name__ == "__main__":
    main()
