"""Fit the wrist camera's place on the gripper to the real jaws' outlines at several openings (`scripts/jaw_sweep.py`).

    python -m sim_twin.fit_jaw_camera SWEEP_SESSION --model so101_new_calib.xml [--out DIR] [--held-out]
    python -m sim_twin.fit_jaw_camera SWEEP_SESSION --model ... --write --sessions DIR        # store it for the twin

The camera rides the gripper body, so the jaws' outline at each opening fixes the camera relative to the gripper, whatever
the arm's pose: no joint offsets are involved. Fitted: the camera's pose in the gripper body's frame (6 numbers) and a
line from lerobot's gripper 0-100 to the jaw joint (2 numbers). The lens is wrist_camera.json's, fixed.

The real outlines: pixels teal in most frames of one opening, refined by GrabCut on the two plain sheets. The model's:
the stock SO-101 gripper meshes' triangles, projected through the real lens (no renderer). Score: overlap over union (IoU).

--write stores the pose in wrist_camera.json with the shift the sim's tiles need against it: the camera held there, the one
move of the tiles that best matches the bench's first frames' tile tops (fit_bench_camera.py's measure; sim_twin/README.md).
"""
import argparse
import json
import multiprocessing
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config, kinematics  # noqa: E402
from sim_twin import wrist_camera  # noqa: E402

MODEL = "jaws_2026_12_10"

TEAL = ((75, 130, 70), (100, 255, 255))     # the printed jaws in HSV
PLAIN_BACKGROUNDS = (2, 3)                  # jaw_sweep's black and white sheets
JAW_MESHES = ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1")
SCALE = 0.5                                 # the fit's resolution against 640x480
NEAR_M, MAX_RADIUS = 0.005, 1.8             # vertices closer, or further off the axis, are not drawn


def real_masks(session):
    """{opening: 640x480 bool mask of the jaws}, from a jaw sweep session."""
    events = [json.loads(line) for line in open(session / "events.jsonl")]
    frames = {}
    for e in events:
        if e["type"] == "jaw_frame":
            frames.setdefault(e["opening_command"], []).append((e["background"], e["opening_measured"], session / e["file"]))
    out = {}
    for command, rows in frames.items():
        votes = sum((cv2.inRange(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2HSV), *TEAL) > 0).astype(int)
                    for _, _, f in rows)
        rough = filled(((votes > len(rows) * 0.7) * 255).astype(np.uint8))
        refined = 0
        missing = [bg for bg in PLAIN_BACKGROUNDS if not any(k == bg for k, _, _ in rows)]
        if missing:
            sys.exit(f"{session}: opening {command} has no frame on background(s) {missing}; the fit needs "
                     f"{list(PLAIN_BACKGROUNDS)} (jaw_sweep.py --backgrounds 3 or more)")
        for bg in PLAIN_BACKGROUNDS:
            img = cv2.imread(str(next(f for k, _, f in rows if k == bg)))
            g = np.full(rough.shape, cv2.GC_BGD, np.uint8)
            g[cv2.dilate(rough, np.ones((31, 31), np.uint8)) > 0] = cv2.GC_PR_BGD
            g[rough > 0] = cv2.GC_PR_FGD
            g[cv2.erode(rough, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_FGD
            cv2.setRNGSeed(0)
            cv2.grabCut(img, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
            refined = refined + np.isin(g, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(int)
        reading = float(np.median([m for _, m, _ in rows]))
        out[reading] = filled(((refined == len(PLAIN_BACKGROUNDS)) * 255).astype(np.uint8)) > 0
    return out


def filled(mask):
    """The mask's large outer contours, holes filled."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, [c for c in contours if cv2.contourArea(c) > 800], -1, 255, -1)
    return out


class Gripper:
    """The jaw meshes in the gripper body's frame, at a jaw joint angle."""

    def __init__(self, model_xml):
        import mujoco
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_xml))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.joint = m.joint("gripper").qposadr[0]
        self.body = m.body("gripper").id
        self.geoms = []
        for g in range(m.ngeom):
            mesh = m.geom_dataid[g]
            if mesh >= 0 and m.mesh(mesh).name in JAW_MESHES and m.geom_group[g] != 3:
                if any(m.mesh(mesh).name == m.mesh(m.geom_dataid[o]).name for o in self.geoms):
                    continue        # the visual and collision geoms are the same mesh
                self.geoms.append(g)
        assert len(self.geoms) == 2, "the model needs both jaw meshes"

    def triangles(self, jaw_rad):
        """[(vertices Nx3 in the gripper body's frame, faces Mx3)] for the two meshes."""
        m, d = self.model, self.data
        d.qpos[self.joint] = jaw_rad
        self.mj.mj_forward(m, d)
        R_body, p_body = d.xmat[self.body].reshape(3, 3), d.xpos[self.body]
        out = []
        for g in self.geoms:
            mesh = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            f = m.mesh_face[m.mesh_faceadr[mesh]:m.mesh_faceadr[mesh] + m.mesh_facenum[mesh]]
            world = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            out.append(((world - p_body) @ R_body, f.copy()))
        return out


def silhouette(meshes, pose, lens, scale=SCALE):
    """The meshes' outline as a bool image. pose: the camera in the gripper frame (rotation vector, position; OpenCV axes)."""
    R, c = Rotation.from_rotvec(pose[:3]).as_matrix(), pose[3:6]
    img = np.zeros((int(480 * scale), int(640 * scale)), np.uint8)
    for v, faces in meshes:
        p = (v - c) @ R
        z = np.maximum(p[:, 2], 1e-9)
        ok = (p[:, 2] > NEAR_M) & (np.hypot(p[:, 0] / z, p[:, 1] / z) < MAX_RADIUS)
        px = lens.project(np.c_[p[:, 0], p[:, 1], z]) * scale
        tri = np.round(np.clip(px, -5000, 5000)[faces[ok[faces].all(1)]] * 16).astype(np.int32)
        lo, hi = tri.min(1), tri.max(1)
        seen = (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < img.shape[1] * 16) & (lo[:, 1] < img.shape[0] * 16)
        for t in tri[seen]:
            cv2.fillConvexPoly(img, t, 255, cv2.LINE_8, 4)
    return img > 0


def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 0.0


class Fit:
    def __init__(self, gripper, lens, masks, scale=SCALE):
        self.gripper, self.lens, self.scale = gripper, lens, scale
        size = (int(640 * scale), int(480 * scale))
        self.openings = sorted(masks)
        self.targets = {g: cv2.resize(masks[g].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for g in masks}

    def scores(self, x, openings=None, scale=None):
        return {g: iou(silhouette(self.gripper.triangles(x[6] + x[7] * g), x[:6], self.lens, self.scale), self.targets[g])
                for g in (openings or self.openings)}

    def cost(self, x, openings=None):
        return 1 - float(np.mean(list(self.scores(x, openings).values())))

    def refine(self, x0, openings=None, iterations=1500):
        """Nelder-Mead from x0, restarted until it stops improving."""
        steps = np.array([0.08, 0.08, 0.08, 0.008, 0.008, 0.008, 0.05, 0.002])
        x, best = np.array(x0, float), self.cost(x0, openings)
        for _ in range(4):
            simplex = np.vstack([x, x + np.diag(steps)])
            r = minimize(self.cost, x, args=(openings,), method="Nelder-Mead",
                         options={"initial_simplex": simplex, "maxiter": iterations, "xatol": 1e-5, "fatol": 1e-6})
            if r.fun > best - 0.002:
                return (r.x, r.fun) if r.fun < best else (x, best)
            x, best = r.x, r.fun
        return x, best


def starts(n, seed=0):
    """Camera poses to search from: each stored fit's mount, and random moves about them."""
    data = json.loads((wrist_camera.ASSETS / "wrist_camera.json").read_text())["fits"]
    mounts = [kinematics._TOOL @ np.array(f["T_tool_cam"]) for f in data.values()]
    jaw = [-0.1745, 0.0192]                     # the model's joint range over lerobot's 0-100
    out = [np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3], jaw] for T in mounts]
    rng = np.random.default_rng(seed)
    for i in range(n):
        T = mounts[i % len(mounts)]
        R = Rotation.from_rotvec(rng.uniform(-0.5, 0.5, 3)) * Rotation.from_matrix(T[:3, :3])
        out.append(np.r_[R.as_rotvec(), T[:3, 3] + rng.uniform(-0.04, 0.04, 3), jaw])
    return out


_FITS = {}          # the forked workers' copies, by name


def _job(job):
    name, method, args = job
    return getattr(_FITS[name], method)(*args)


def spread(jobs):
    """[Fit.method(*args)] for jobs (fit name in _FITS, method, args), one worker a core."""
    cv2.setNumThreads(1)
    with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
        return pool.map(_job, jobs, chunksize=1)


def search(fit, n, keep=24, log=print):
    """A coarse search at a quarter size on three openings, then the best refined on all of them."""
    up = int(1 / fit.scale)
    coarse = Fit(fit.gripper, fit.lens, {g: np.repeat(np.repeat(m, up, 0), up, 1) for g, m in fit.targets.items()}, scale=0.25)
    _FITS.update(coarse=coarse, fine=fit)
    three = [coarse.openings[0], coarse.openings[len(coarse.openings) // 2], coarse.openings[-1]]
    candidates = starts(n)
    costs = spread([("coarse", "cost", (x, three)) for x in candidates])
    ranked = [candidates[i] for i in np.argsort(costs)[:keep]]
    log(f"search: {len(candidates)} starts, best {1 - min(costs):.2f} IoU before refining")
    rough = sorted(spread([("coarse", "refine", (x, three, 600)) for x in ranked]), key=lambda r: r[1])
    log(f"  refined at quarter size: IoU {[round(float(1 - c), 3) for _, c in rough[:8]]}")
    fine = sorted(spread([("fine", "refine", (x,)) for x, _ in rough[:8]]), key=lambda r: r[1])
    log(f"  refined on every opening: IoU {[round(float(1 - c), 3) for _, c in fine]}")
    return fine


def overlay(fit, x, session, path):
    """Each opening: the black-sheet frame with the real outline (red) and the model's (yellow)."""
    events = [json.loads(line) for line in open(session / "events.jsonl")]
    cells = []
    for g in fit.openings:
        e = min((e for e in events if e["type"] == "jaw_frame" and e["background"] == PLAIN_BACKGROUNDS[0]),
                key=lambda e: abs(e["opening_measured"] - g))
        img = cv2.imread(str(session / e["file"]))
        model = silhouette(fit.gripper.triangles(x[6] + x[7] * g), x[:6], fit.lens, 1.0)
        for mask, colour in ((cv2.resize(fit.targets[g].astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST), (0, 0, 255)),
                             (model.astype(np.uint8), (0, 255, 255))):
            cv2.drawContours(img, cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, colour, 2)
        cv2.putText(img, f"gripper {g:.1f}  IoU {fit.scores(x, [g])[g]:.2f}", (10, 30), 0, 0.8, (255, 255, 255), 2)
        cells.append(img)
    cells += [np.zeros_like(cells[0])] * (-len(cells) % 3)
    cv2.imwrite(str(path), np.vstack([np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)]))


def result(x, fit):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6]
    return {"x": x.tolist(), "T_gripper_cam": T.tolist(), "T_tool_cam": (np.linalg.inv(kinematics._TOOL) @ T).tolist(),
            "jaw_rad": [float(x[6]), float(x[7])], "iou": {f"{g:.1f}": round(float(v), 3) for g, v in fit.scores(x).items()}}


def tile_shift(sessions, T_tool_cam):
    """(shift m in the sim's frame, {before, after} median px): the move of the scanned tiles that brings their tops to
    where the bench's first frames show them, the camera held at T_tool_cam."""
    from sim_twin import fit_bench_camera as bench
    from sim_twin import twin
    lens = wrist_camera.Lens(wrist_camera.load())
    frames = bench.samples(sessions, [twin.layout(sessions, None, s, camera=False) for s in twin.REFERENCES], whole_only=False)
    x = np.r_[Rotation.from_matrix(T_tool_cam[:3, :3]).as_rotvec(), T_tool_cam[:3, 3]]

    def errors(v):
        return bench.residuals(x, [{**s, "quads": s["quads"] + v} for s in frames], lens, True, bench.GATE_PX)

    v = np.zeros(3)
    for _ in range(3):
        v = least_squares(errors, v, loss="soft_l1", f_scale=8.0, diff_step=1e-3, x_scale=[0.01] * 3).x
    return v, {"before": round(float(np.median(errors(np.zeros(3)))), 1), "after": round(float(np.median(errors(v))), 1)}


def write(r, session, sessions, path=wrist_camera.ASSETS / "wrist_camera.json"):
    from sim_twin import replay
    base = wrist_camera.load()
    shift, px = tile_shift(sessions, np.array(r["T_tool_cam"]))
    data = json.loads(path.read_text())
    data["fits"][MODEL] = {
        "label": "on the gripper, from the real jaws' outlines; the arm check's joint offsets", "own_jaws": True,
        "K": base["K"].tolist(), "dist": [*base["dist"].tolist(), 0.0, 0.0, 0.0], "T_tool_cam": r["T_tool_cam"],
        "joint_offsets_deg": dict(replay.ARM_OFFSETS_DEG), "tile_shift_m": [round(float(v), 4) for v in shift],
        "session": session.name, "jaw_iou": r["iou"], "tile_top_error_px": px}
    path.write_text(json.dumps(data, indent=1))
    print(f"wrote {MODEL}: tiles shifted {np.round(shift * 1000, 1)} mm, tile tops {px['before']} -> {px['after']} px")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path, help="a scripts/jaw_sweep.py session folder")
    parser.add_argument("--model", type=Path, required=True, help="the SO-101 MJCF (so101_new_calib.xml) with its meshes")
    parser.add_argument("--out", type=Path, help="where the overlay and fit.json go (default: the session folder)")
    parser.add_argument("--starts", type=int, default=6000, help="random camera poses searched (default 6000)")
    parser.add_argument("--held-out", action="store_true", help="also refit without each opening in turn and score it")
    parser.add_argument("--write", action="store_true", help=f"store the pose as {MODEL} in assets/wrist_camera.json")
    parser.add_argument("--sessions", type=Path, default=config.REPO / "sessions", help="with --write: the bench sessions")
    args = parser.parse_args()
    out = args.out or args.session
    out.mkdir(parents=True, exist_ok=True)
    masks = real_masks(args.session)
    lens = wrist_camera.Lens(wrist_camera.load())
    fit = Fit(Gripper(args.model), lens, masks)
    found = search(fit, args.starts)
    x, cost = found[0]
    r = result(x, fit)
    r["runners_up"] = [{"iou": round(float(1 - c), 3), "mm": np.round((v[3:6] - x[3:6]) * 1000, 1).tolist(),
                        "deg": round(float(np.degrees((Rotation.from_rotvec(v[:3]) * Rotation.from_rotvec(x[:3]).inv()).magnitude())), 1)}
                       for v, c in found[1:]]
    print(f"IoU {1 - cost:.3f} mean; by opening {r['iou']}")
    print(f"camera in the gripper frame, mm {np.round(x[3:6] * 1000, 1)}; jaw rad = {x[6]:+.3f} {x[7]:+.4f} x gripper")
    print(f"other minima, against the best: {r['runners_up'][:4]}")
    if args.held_out:
        refits = spread([("fine", "refine", (x, [o for o in fit.openings if o != g])) for g in fit.openings])
        r["held_out"] = {f"{g:.1f}": round(float(fit.scores(xh, [g])[g]), 3) for g, (xh, _) in zip(fit.openings, refits, strict=True)}
        print(f"held out: {r['held_out']}")
    overlay(fit, x, args.session, out / "jaw_fit.jpg")
    (out / "jaw_fit.json").write_text(json.dumps(r, indent=1) + "\n")
    print(f"wrote {out / 'jaw_fit.json'} and jaw_fit.jpg")
    if args.write:
        write(r, args.session, args.sessions)


if __name__ == "__main__":
    main()
