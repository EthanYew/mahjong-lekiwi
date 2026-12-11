"""Where the LeKiwi's front is, from the wrist frames that see it: a dark body and two grey omniwheels, fitted to the
real hovers' bottom rows. For paired.py: at the near row (S2, S4 ... S14) the real camera sees the base's dark rim and
its front wheels under the jaws, and the twin saw mat there.

    python -m sim_twin.fit_base PAIRED_OUT --model so101_new_calib.xml     # lerobot env; prints and writes base.json

The model (base frame, m): a cylinder of radius `body_r` round (cx, cy) up to `top`, black; two wheels of radius
WHEEL_R and width WHEEL_W, their axles level at WHEEL_R over the table, `rho` from (cx, cy) at +-WHEEL_ANGLE_DEG from
straight ahead (LeKiwi's three 4" omniwheels, one at the back). The real outline is the frame's near-black (the body,
the wheels' dark side, the shade under the base), outside the jaws, in the bottom rows. Fitted on all v13 hovers and half-way-downs of both
sessions (the far row's frames, where little of the base shows, keep it from growing).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_twin import paired, probe, spec, wrist_camera  # noqa: E402
from sim_twin import wrist_overlay as wo  # noqa: E402

WHEEL_R = 0.050
WHEEL_W = 0.040
WHEEL_ANGLE_DEG = 60.0
DARK_V = 70
ROWS_FROM = 300                 # the bottom rows: the base is never higher in the frame
START = {"cx": -0.02, "cy": -0.015, "body_r": 0.10, "top": -0.03, "rho": 0.15}    # from the overview (2026-12-11)
NAMES = tuple(START)


def real_mask(frame, jaws):
    m = (cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2] < DARK_V) & ~jaws      # near black: its colour reading is noise
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)
    m[:ROWS_FROM] = False
    return m


def solids(p, table):
    """[(points (n, 3))] of each convex part in the base frame: the body, then the wheels."""
    cx, cy, r, top, rho = (p[k] for k in NAMES)
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    body = np.array([[cx + r * np.cos(t), cy + r * np.sin(t), z] for z in (table, top) for t in a])
    parts = [body]
    for side in (-1, 1):
        th = np.radians(side * WHEEL_ANGLE_DEG)
        c = np.array([cx + rho * np.cos(th), cy + rho * np.sin(th), table + WHEEL_R])
        axle = np.array([np.cos(th), np.sin(th), 0.0])          # the wheel rolls tangent to the base: axle radial
        u, v = np.cross(axle, [0, 0, 1.0]), np.array([0, 0, 1.0])
        rim = [c + s * axle * WHEEL_W / 2 + WHEEL_R * (np.cos(t) * u + np.sin(t) * v) for s in (-1, 1) for t in a]
        parts.append(np.array(rim))
    return parts


def silhouette(p, T, lens, table):
    m = np.zeros((480, 640), np.uint8)
    Tinv = np.linalg.inv(T)
    for pts in solids(p, table):
        cam = (Tinv @ np.c_[pts, np.ones(len(pts))].T)[:3].T
        cam = cam[cam[:, 2] > 0.02]
        if len(cam) < 3:
            continue
        uv = lens.project(cam)
        if not np.isfinite(uv).all():
            continue
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(np.clip(uv, -4000, 4000)).astype(np.int32)), 1)
    m[:ROWS_FROM] = 0
    return m.astype(bool)


def samples(out, outline):
    rows = []
    for session in paired.SESSIONS_USED:
        layout = json.loads((out / session / "twin_layout.json").read_text())
        spec.set_table_plane(*layout["table_plane"])
        model = wrist_camera.from_fit(layout["wrist_camera"])
        lens = wrist_camera.Lens(model)
        for j in json.loads((out / session / "jobs.json").read_text()):
            if j["phase"] not in ("hover", "descent"):
                continue
            real = wo.frame(probe.SESSIONS / session / j["attempt"], j["frame"])
            rows.append({"session": session, "name": j["name"], "T": wrist_camera.pose_base(j["q"], model), "lens": lens,
                         "table": float(spec.table_z(0.05, 0.0)), "real": real_mask(real, outline(j["q"]["gripper"]))})
    return rows


def cost(x, rows):
    p = dict(zip(NAMES, x, strict=True))
    if not (0.05 < p["body_r"] < 0.2 and 0.08 < p["rho"] < 0.25 and p["top"] > rows[0]["table"] + 0.01):
        return 2.0
    out = 0.0
    for r in rows:
        m = silhouette(p, r["T"], r["lens"], r["table"])
        union = (m | r["real"]).sum()
        out += 1.0 - ((m & r["real"]).sum() / union if union > 300 else 1.0)
    return out / len(rows)


def fit(rows):
    x0 = np.array([START[k] for k in NAMES])
    best = (cost(x0, rows), x0)
    for dx in (-0.03, 0.0, 0.03):
        for r in (0.08, 0.11, 0.14):
            for rho in (0.12, 0.15, 0.18):
                x = x0.copy()
                x[0] += dx
                x[2], x[4] = r, rho
                c = cost(x, rows)
                if c < best[0]:
                    best = (c, x)
    simplex = [best[1] + d for d in np.vstack([np.zeros(5), np.diag([0.01, 0.01, 0.01, 0.01, 0.01])])]
    res = minimize(cost, best[1], args=(rows,), method="Nelder-Mead",
                   options={"initial_simplex": simplex, "xatol": 5e-4, "fatol": 1e-4, "maxiter": 400})
    return dict(zip(NAMES, res.x.tolist(), strict=True)), float(cost(x0, rows)), float(res.fun)


def sheet(p, rows, path):
    tiles = []
    for r in [r for r in rows if r["name"].endswith("hover")][::7][:8]:
        img = np.zeros((480, 640, 3), np.uint8)
        img[r["real"]] = (0, 0, 255)
        img[silhouette(p, r["T"], r["lens"], r["table"])] += np.array((255, 0, 0), np.uint8)
        cv2.putText(img, f"{r['session'][4:8]} {r['name']}", (8, 24), 0, 0.7, (255, 255, 255), 2)
        tiles.append(img[200:])
    cv2.imwrite(str(path), cv2.resize(np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), None,
                                      fx=0.5, fy=0.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="paired.py's folder")
    parser.add_argument("--model", type=Path, required=True, help="the SO-101 MJCF, to leave the jaws out")
    args = parser.parse_args()
    rows = samples(args.out, paired.jaw_outline(args.model))
    p, before, after = fit(rows)
    print(f"{len(rows)} frames; 1 - overlap {before:.3f} at the start, {after:.3f} fitted")
    print({k: round(v, 4) for k, v in p.items()})
    (args.out / "base.json").write_text(json.dumps({**p, "wheel_r": WHEEL_R, "wheel_w": WHEEL_W,
                                                    "wheel_angle_deg": WHEEL_ANGLE_DEG, "cost": after}, indent=1) + "\n")
    sheet(p, rows, args.out / "base_fit.jpg")
    print(f"red real, blue model, magenta both: {args.out / 'base_fit.jpg'}")


if __name__ == "__main__":
    main()
