"""Fit the sim twin's wrist camera from checkerboard runs at the bench's own hover (`grid_capture.py --bench-poses`).

    python -m sim_twin.fit_wrist_camera [SESSION ...] [--sessions DIR] [--write]

Each whole-board frame gives the board's 54 inner corners in the wrist image; the RealSense look before it gives the same
corners on the mat (base frame); the measured joints give the wrist's pose through mahjong.kinematics. A least-squares
fit finds what carries every corner to where the wrist saw it.

The model (sim_twin/README.md, "Wrist camera", has the evidence): the joint readings are first corrected by where the
servo calibration puts each joint's zero (lerobot's degrees mode reads 0 at the middle of the range swept when the
servos were calibrated, not at the arm model's zero; ethan_lekiwi_arm.json), plus small extra per-joint offsets with a
3-degree prior, and the camera is rigid on the gripper body: lens (fx, fy, cx, cy, k1, k2) and mount (pose in the tool
frame). Fitted on bench-pose runs only, it describes the camera at bench poses; it is not a correction of the arm model.

Printed: the same fit under simpler models (no correction; the calibration's offsets alone), each placement held out in
turn, and how far the corrections move the pincer tip from where the arm model puts it. --write stores the model as
"bench_2026_12_03" in sim_twin/assets/wrist_camera.json, which sim_twin/wrist_camera.py reads.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config, kinematics, wrist_grid  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
MODEL = "bench_2026_12_03"
SESSIONS = ["20261203_110954_gridcal", "20261203_112840_gridcal"]   # 110120's 3 frames: a first, aborted run
CALIBRATION = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower" / f"{config.FOLLOWER_ID}.json"
OFFSET_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
# One radial term (k1): the board reached a distorted radius of 0.98 and the frame's corners are at 1.26, and with k2
# free the fit (k1 +0.062, k2 -0.098) folded back past r 1.07, so the corners had no inverse (2026-12-03).
FIT_K2 = False
# The fixed jaw's tip (kinematics.PINCER_TOOL_OFFSET in the tool frame) sits at this pixel in every wrist frame: it
# stays put while the other jaw swings in as the gripper closes (20261118_221723_bench attempt 015), and the jaw is at
# the same pixels on every day checked. Printed as a check, not fitted: the fit puts the tip far off (the mount trades
# against the joint offsets, so the camera isn't where it really is on the gripper), and forcing it there (weight 5,
# plain least squares, 2026-12-03) wrecked the lens (fx 181 against ~330) and doubled the board error. So the sim
# hides its gripper from the wrist camera and pastes the real jaws (sim_twin/jaw_layer.py).
JAW_TIP_PX = (290.0, 328.0)
JAW_TIP_WEIGHT = 0.0
PRIOR_DEG = 3.0                    # the extra offsets' prior: a 3-degree offset costs as much as 3px on one corner
COLS, ROWS = wrist_grid.GRID_CORNERS
GRID = np.zeros((COLS * ROWS, 3))   # the inner corners in squares, centred on the board
GRID[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2)
GRID -= GRID.mean(0)


def calibration_offsets(path=CALIBRATION):
    """Degrees from the servos' calibrated zero (the middle of each swept range) to their homing pose, per joint."""
    cal = json.loads(Path(path).read_text())
    return {j: ((cal[j]["range_min"] + cal[j]["range_max"]) / 2 - 2047) * 360 / 4095 for j in OFFSET_JOINTS}


def corrected(q, offsets_deg):
    return {**q, **{j: q[j] + d for j, d in offsets_deg.items()}}


def tool_pose(q):
    p, R = kinematics.forward(q)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def similarity(A, B):
    """s, R, t with B ~ s R A + t (Umeyama)."""
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((B - cb).T @ (A - ca))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((A - ca) ** 2).sum()
    return s, R, cb - s * R @ ca


def to_T(v):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6]
    return T


def from_T(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def load(sessions_dir, names):
    """Whole-board frames [{session, board, q, corners}] and the RealSense's boards {(session, i): {T, station, ...}}."""
    frames, boards = [], {}
    for s in names:
        key = None
        for e in (json.loads(line) for line in open(Path(sessions_dir) / s / "events.jsonl")):
            if e["type"] == "grid_located" and e.get("corners_base_xyz"):
                X = np.array(e["corners_base_xyz"])
                sq, R, t = similarity(GRID, X)
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, t
                key = (s, len(boards))
                boards[key] = {"T": T, "station": e.get("station"), "square_mm": sq * 1000,
                               "residual_mm": float(np.linalg.norm(sq * GRID @ R.T + t - X, axis=1).mean() * 1000)}
            elif e["type"] == "grid_pose" and e.get("found") and key is not None:
                frames.append({"session": s, "board": key, "q": e["measured"],
                               "corners": np.array(e["corners"], float).reshape(-1, 2)})
    return frames, boards


def project(cam, T_board, q):
    """Pixels of the board's corners. cam: fx fy cx cy k1 k2, then the mount (rotation vector, position)."""
    fx, fy, cx, cy, k1, k2 = cam[:6]
    T_cam_base = np.linalg.inv(tool_pose(q) @ to_T(cam[6:12]))
    X = (T_cam_base @ T_board @ np.c_[GRID * wrist_grid.SQUARE_M, np.ones(len(GRID))].T).T[:, :3]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    return cv2.projectPoints(X.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, np.array([k1, k2, 0, 0]))[0].reshape(-1, 2)


def jaw_tip_px(cam):
    """Where the camera (fx fy cx cy k1 k2, mount) sees the fixed jaw's tip."""
    fx, fy, cx, cy, k1, k2 = cam[:6]
    p = (np.linalg.inv(to_T(cam[6:12])) @ np.r_[kinematics.PINCER_TOOL_OFFSET, 1.0])[:3]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    return cv2.projectPoints(p.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, np.array([k1, k2, 0, 0]))[0].ravel()


def corner_error(pred, corners):
    """Mean px error, the detector's corners taken either way round (the pattern reads the same turned 180 degrees)."""
    return min(np.linalg.norm(pred - c, axis=1).mean() for c in (corners, corners[::-1]))


def fit(frames, boards, x0, base_offsets, extra):
    """Least squares over the camera (12) and, if extra, 4 extra joint offsets. Returns (x, per-frame errors)."""
    def offsets(x):
        add = dict(zip(OFFSET_JOINTS, x[12:16], strict=True)) if extra else {}
        return {j: base_offsets.get(j, 0.0) + add.get(j, 0.0) for j in OFFSET_JOINTS}

    def pred(x, f):
        return project(x[:12], boards[f["board"]]["T"], corrected(f["q"], offsets(x)))

    x = np.array(x0, float)
    free = np.ones(len(x), bool)
    if not FIT_K2:
        x[5], free[5] = 0.0, False

    def full(v):
        y = x.copy()
        y[free] = v
        return y

    def residuals(v):
        y = full(v)
        r = [(pred(y, f) - f["obs"]).ravel() for f in frames]
        r.append((jaw_tip_px(y) - JAW_TIP_PX) * JAW_TIP_WEIGHT)
        if extra:
            r.append(y[12:16] / PRIOR_DEG * 3.0)
        return np.concatenate(r)

    for _ in range(3):              # pick each frame's corner order against the current fit, then refit
        for f in frames:
            p = pred(x, f)
            f["obs"] = min((f["corners"], f["corners"][::-1]), key=lambda c: np.linalg.norm(p - c, axis=1).mean())
        x = full(least_squares(residuals, x[free], loss="soft_l1", f_scale=3.0, x_scale="jac").x)
    return x, np.array([corner_error(pred(x, f), f["corners"]) for f in frames]), offsets(x)


def start(path=ASSETS / "wrist_camera.json"):
    """The 2026-11-23 calibration's lens and mount, as the fit's starting point."""
    f = json.loads(Path(path).read_text())["fits"]["board_19"]
    K, d = np.array(f["K"]), f["dist"]
    return np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], d[0], d[1], from_T(np.array(f["T_tool_cam"]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gridcal", nargs="*", default=SESSIONS)
    parser.add_argument("--sessions", type=Path, default=config.REPO / "sessions")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    frames, boards = load(args.sessions, args.gridcal)
    used = sorted({f["board"] for f in frames})
    print(f"{len(frames)} whole-board frames over {len(used)} board placements")
    for k in used:
        print(f"  {k[0]} {boards[k]['station'] or ''}: {sum(f['board'] == k for f in frames)} frames; RealSense square "
              f"{boards[k]['square_mm']:.2f}mm (printed {wrist_grid.SQUARE_M * 1000:.0f}), flat-board fit {boards[k]['residual_mm']:.1f}mm")
    cal = calibration_offsets()
    x0 = start()
    for label, base, extra in (("plain joints", {}, False), ("calibration offsets", cal, False)):
        x, errs, _ = fit(frames, boards, x0, base, extra)
        print(f"{label:>22}: corner error median {np.median(errs):.1f}px")
    x, errs, offsets = fit(frames, boards, np.r_[x0, np.zeros(4)], cal, True)
    print(f"{'+ extra offsets (used)':>22}: corner error median {np.median(errs):.2f}px, 90th pct {np.percentile(errs, 90):.1f}px")
    print(f"  joint offsets deg: calibration {np.round([cal[j] for j in OFFSET_JOINTS], 2)} + extra "
          f"{np.round(x[12:16], 2)} = {np.round([offsets[j] for j in OFFSET_JOINTS], 2)}")
    T = to_T(x[6:12])
    print(f"  lens fx {x[0]:.0f} fy {x[1]:.0f} cx {x[2]:.0f} cy {x[3]:.0f} k1 {x[4]:+.3f} k2 {x[5]:+.3f}; "
          f"mount mm {np.round(T[:3, 3] * 1000, 1)}; fixed jaw tip at {np.round(jaw_tip_px(x[:12]))}px (seen at {JAW_TIP_PX})")
    print("Each placement held out (fit without its frames, scored on them):")
    held = {}
    for k in used:
        train = [f for f in frames if f["board"] != k]
        xh, _, off_h = fit(train, boards, x, cal, True)
        held[f"{k[0]} {boards[k]['station'] or ''}".strip()] = round(float(np.median(
            [corner_error(project(xh[:12], boards[k]["T"], corrected(f["q"], off_h)), f["corners"])
             for f in frames if f["board"] == k])), 2)
    for name, v in held.items():
        print(f"  {name}: {v:.1f}px")
    hovers = []
    bench = args.sessions / "20261118_221723_bench"
    if bench.exists():
        for p in sorted(bench.iterdir()):
            if (p / "act_trace.npz").exists():
                q = dict(zip(config.JOINTS, np.load(p / "act_trace.npz")["state"][0], strict=True))
                hovers.append((kinematics.pincer_tip(corrected(q, offsets)) - kinematics.pincer_tip(q)) * 1000)
        print(f"At 20261118_221723_bench's hovers the corrections put the pincer tip {np.round(np.median(hovers, 0), 1)}mm "
              "(base x, y, z, median) from the arm model's: a camera model, not checked as the arm's true tip")
    if args.write:
        path = ASSETS / "wrist_camera.json"
        data = json.loads(path.read_text())
        data["fits"][MODEL] = {
            "label": "the camera at bench poses: lens, mount, and the joint corrections it is fitted with",
            "K": [[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1]], "dist": [x[4], x[5], 0.0, 0.0, 0.0],
            "T_tool_cam": T.tolist(), "joint_offsets_deg": offsets,
            "calibration_offsets_deg": cal, "extra_offsets_deg": dict(zip(OFFSET_JOINTS, x[12:16].tolist(), strict=True)),
            "sessions": args.gridcal, "frames": len(frames),
            "corner_error_px": {"median": round(float(np.median(errs)), 2), "p90": round(float(np.percentile(errs, 90)), 2),
                                "held_out_by_placement": held}}
        path.write_text(json.dumps(data, indent=1))
        print(f"wrote {MODEL} to {path}")


if __name__ == "__main__":
    main()
