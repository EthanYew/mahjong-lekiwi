"""Fit the twin's wrist camera mount to the bench's own frames: where the green tile tops are in each attempt's first wrist
frame, against where the tiles the RealSense scanned project, with the arm as the arm check measured it.

    python -m sim_twin.fit_bench_camera [--sessions DIR] [--write]        # lerobot env

Why (2026-12-04, step 5): the board-fitted model (fit_wrist_camera.py, `bench_2026_12_03`) puts the camera right at the
far row but a few cm off at the near one, where its four free joint offsets extrapolate: v13 then saw near tiles small and
far away and closed 6-12 mm high there. A fit on the boards with the arm check's offsets instead didn't carry to bench
views either. The bench's frames are the views the policy sees, so they decide.

The model: the joints plus the arm check's offsets (replay.ARM_OFFSETS_DEG), mahjong.kinematics, then a mount (6 numbers,
fitted); the lens is bench_2026_12_03's. The tiles: each attempt's last scan before it, carried into the sim's frame by
the session's map (twin.py's layout: `realsense_to_sim`, table plane), the top face 20 mm up. Frames from both reference
sessions. Two stages: first only tops wholly in the frame, each matched to the nearest projected top (from the old
mount, a few heights); then tops cut by the frame's edge too, against the projected top clipped the same way, matches
gated at 45 px (a mat stripe the colour of a tile top matches nothing). --write stores it as `bench_frames_2026_12_04`.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config, kinematics  # noqa: E402
from sim_twin import replay, spec, twin, wrist_camera  # noqa: E402
from sim_twin import wrist_overlay as wo  # noqa: E402

MODEL = "bench_frames_2026_12_04"
W, H = wrist_camera.SIZE
JAW_Y = 330                 # tops whose centre is lower than this are partly behind the jaws
GATE_PX = 45.0
NEAR = {"S2", "S4", "S6", "S8", "S10", "S12", "S14"}


def tops(img, whole_only):
    """Centroids (px) of green tile tops in a wrist frame."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.morphologyEx(cv2.inRange(hsv, (18, 110, 50), (42, 255, 180)), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    found = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 1500:
            continue
        if whole_only and (x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1):
            continue            # stage 1: a top cut by the frame's edge has its centre elsewhere
        if not whole_only and (cents[i][1] > JAW_Y or y + h > 400):
            continue            # stage 2: partly behind the jaws
        cnt, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt[0])
        if max(rw, rh) / max(1, min(rw, rh)) > (2.0 if whole_only else 2.5) or area / (rw * rh + 1) < (0.75 if whole_only else 0.7):
            continue            # a stripe, or tops run together
        found.append(cents[i])
    return np.array(found)


def clip(poly):
    """A polygon clipped to the frame (Sutherland-Hodgman), or None."""
    def cut(pts, inside, cross):
        out = []
        for i in range(len(pts)):
            a, b = pts[i - 1], pts[i]
            if inside(b):
                if not inside(a):
                    out.append(cross(a, b))
                out.append(b)
            elif inside(a):
                out.append(cross(a, b))
        return out

    def at_x(x0):
        return lambda a, b: (x0, a[1] + (b[1] - a[1]) * (x0 - a[0]) / (b[0] - a[0]))

    def at_y(y0):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (y0 - a[1]) / (b[1] - a[1]), y0)
    pts = [tuple(p) for p in poly]
    for inside, cross in ((lambda p: p[0] >= 0, at_x(0)), (lambda p: p[0] <= W, at_x(W)),
                          (lambda p: p[1] >= 0, at_y(0)), (lambda p: p[1] <= H, at_y(H))):
        pts = cut(pts, inside, cross)
        if not pts:
            return None
    return np.array(pts)


def centroid(poly):
    x, y = poly[:, 0], poly[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = cross.sum() / 2
    if abs(a) < 200:
        return None
    return np.array([((x + np.roll(x, -1)) * cross).sum() / (6 * a), ((y + np.roll(y, -1)) * cross).sum() / (6 * a)])


def samples(sessions_dir, layouts, whole_only):
    nominal = spec.spots()
    out = []
    for lay in layouts:
        sdir = sessions_dir / lay["session"]
        events = replay._events(sdir)
        m = lay["realsense_to_sim"]
        R, t = np.array(m["R"]), np.array(m["t"])
        turn = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        z0, sx, sy = lay["table_plane"]
        for e in events:
            if e["type"] != "attempt" or e.get("grasp_step") is None:
                continue
            img = cv2.imread(str(sdir / e["attempt_dir"] / "wrist_0000.jpg"))
            seen = tops(img, whole_only) if img is not None else []
            if len(seen) < (2 if whole_only else 1):
                continue
            quads = []
            for d in wo.scan_before(events, e["attempt_dir"]):
                c = R @ np.array(d) + t
                yaw = math.radians(replay.nearest_yaw(d, nominal) + turn)
                u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
                a, b = config.TILE_FACE_M[0] / 2, config.TILE_FACE_M[1] / 2
                quads.append([[*(c + su * a * u + sv * b * v), 0.0] for su, sv in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
            quads = np.array(quads)
            quads[..., 2] = z0 + sx * quads[..., 0] + sy * quads[..., 1] + config.TILE_THICKNESS_M
            state = np.load(sdir / e["attempt_dir"] / "act_trace.npz")["state"][0]
            q = {j: float(v) + replay.ARM_OFFSETS_DEG.get(j, 0.0) for j, v in zip(config.JOINTS, state, strict=True)}
            out.append({"session": lay["session"], "spot": e["spot"], "q": q, "quads": quads, "seen": seen, "img": img})
    return out


def T_tool(x):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6]
    return T


def projected(x, s, lens, clipped):
    """[(centre px, corners px)] of the scanned tops the camera sees, for mount x."""
    p, R = kinematics.forward(s["q"])
    Tb = np.eye(4)
    Tb[:3, :3], Tb[:3, 3] = R, p
    inv = np.linalg.inv(Tb @ T_tool(x))
    out = []
    for quad in s["quads"]:
        if not clipped:             # stage 1: the top's centre
            c = (inv @ np.r_[quad.mean(0), 1.0])[:3]
            if c[2] > 0.01:
                out.append((lens.project(c[None])[0], None))
            continue
        cam = (inv @ np.c_[quad, np.ones(4)].T).T[:, :3]
        if (cam[:, 2] < 0.02).any():
            continue
        px = lens.project(cam)
        poly = clip(px)
        c = centroid(poly) if poly is not None and len(poly) >= 3 else None
        if c is not None:
            out.append((c, px))
    return out


def residuals(x, frames, lens, clipped, gate=None):
    r = []
    for s in frames:
        cents = np.array([c for c, _ in projected(x, s, lens, clipped)])
        for seen in s["seen"]:
            d = float(np.linalg.norm(cents - seen, axis=1).min()) if len(cents) else (gate or 200.0)
            r.append(min(d, gate) if gate else d)
    return np.array(r)


def fit(sessions_dir, layouts, base):
    lens = wrist_camera.Lens(base)
    T0 = base["T_tool_cam"]
    x0 = np.r_[Rotation.from_matrix(T0[:3, :3]).as_rotvec(), T0[:3, 3]]
    whole = samples(sessions_dir, layouts, whole_only=True)
    frames = samples(sessions_dir, layouts, whole_only=False)
    best = None
    for dz in (0.0, -0.02, 0.02):       # each start through both stages: the matching has local minima
        x = x0 + np.r_[0, 0, 0, 0, 0, dz]
        for _ in range(3):              # stage 1
            x = least_squares(residuals, x, args=(whole, lens, False), loss="soft_l1", f_scale=10.0).x
        for _ in range(3):              # stage 2
            x = least_squares(residuals, x, args=(frames, lens, True, GATE_PX), loss="soft_l1", f_scale=8.0,
                              diff_step=1e-3).x
        err = residuals(x, frames, lens, True, GATE_PX)
        print(f"  from {dz * 1000:+.0f} mm: median {np.median(err):.1f} px")
        if best is None or np.median(err) < np.median(best[1]):
            best = (x, err)
    x, err = best
    k, by = 0, {"near": [], "far": []}
    for s in frames:
        by["near" if s["spot"] in NEAR else "far"].extend(err[k:k + len(s["seen"])])
        k += len(s["seen"])
    stats = {"median": round(float(np.median(err)), 1), "p90": round(float(np.percentile(err, 90)), 1), "tops": int(len(err)),
             "frames": len(frames), "unmatched": round(float(np.mean(err >= GATE_PX)), 2),
             **{r: round(float(np.median(v)), 1) for r, v in by.items() if v}}
    return T_tool(x), stats, frames, lens


def sheet(T, frames, lens, path, spots=("S1", "S3", "S7", "S8", "S12", "S14")):
    x = np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]
    rows = []
    for s in [s for s in frames if s["spot"] in spots][::3][:8]:
        img = s["img"].copy()
        for _, quad in projected(x, s, lens, True):
            cv2.polylines(img, [np.round(quad).astype(np.int32)], True, (0, 0, 255), 2)
        for c in s["seen"]:
            cv2.circle(img, tuple(int(v) for v in c), 6, (255, 0, 255), -1)
        cv2.putText(img, f"{s['session'][4:8]} {s['spot']}", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        rows.append(cv2.resize(img, (320, 240)))
    while len(rows) % 4:
        rows.append(np.zeros_like(rows[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(rows[i:i + 4]) for i in range(0, len(rows), 4)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", type=Path, default=config.REPO / "sessions")
    parser.add_argument("--sheet", type=Path, help="write a sheet of real frames with the fitted tops drawn on")
    parser.add_argument("--write", action="store_true", help=f"store the fit as {MODEL} in assets/wrist_camera.json")
    args = parser.parse_args()
    layouts = [twin.layout(args.sessions, None, s, camera=False) for s in twin.REFERENCES]
    base = wrist_camera.load()
    T, stats, frames, lens = fit(args.sessions, layouts, base)
    print(f"tile tops: {stats}; mount mm {np.round(T[:3, 3] * 1000, 1)}")
    if args.sheet:
        sheet(T, frames, lens, args.sheet)
        print(f"wrote {args.sheet}")
    if args.write:
        path = wrist_camera.ASSETS / "wrist_camera.json"
        data = json.loads(path.read_text())
        data["fits"][MODEL] = {
            "label": "the bench's first wrist frames: tile tops against the scans, the arm check's joint offsets, in the sim's frame",
            "K": base["K"].tolist(), "dist": [*base["dist"].tolist(), 0.0, 0.0, 0.0], "T_tool_cam": T.tolist(),
            "joint_offsets_deg": dict(replay.ARM_OFFSETS_DEG), "sessions": twin.REFERENCES, "tile_top_error_px": stats}
        path.write_text(json.dumps(data, indent=1))
        print(f"wrote {MODEL} to {path}")


if __name__ == "__main__":
    main()
