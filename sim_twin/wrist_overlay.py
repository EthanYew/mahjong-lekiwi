"""Which wrist-camera model matches real wrist frames: draw where each model says the tiles are, over the frames.

    python -m sim_twin.wrist_overlay --sessions ~/Projects/mahjong-lekiwi/sessions --out OUT_DIR

For each chosen attempt and frame it takes the measured joints (act_trace.npz `state`), places every tile where the
RealSense saw it in the scan before the attempt, and projects each tile's top outline through each fit in
sim_twin/assets/wrist_camera.json (lens and mount from the 2026-11-23 calibration). The score is how far the
projected outline lies from the frame's edges: the median, over the outline's points, of the distance to the nearest
Canny edge, in px at 640x480. Edges the jaws hide add a floor of a few px to every fit alike.

The joints are the real ones, sag included. Bending that FK can't see (far spots sit 10-15 mm below it) still shows,
as a spot-dependent offset.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config, kinematics  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
TILE_X, TILE_Y = config.TILE_FACE_M
TILE_Z = config.TILE_THICKNESS_M
# near, middle and far of both rows, the priority spots S1 and S8 among them, from the evening session (steady light)
DEFAULT_ATTEMPTS = {"20261118_221723_bench": ["001_221906_back", "007", "011", "015", "020", "026"]}


def load_fits(path=ASSETS / "wrist_camera.json"):
    data = json.loads(Path(path).read_text())
    return {k: (np.array(f["K"]), np.array(f["dist"]), np.array(f["T_tool_cam"])) for k, f in data["fits"].items()}


def tool_pose(q):
    p, R = kinematics.forward(q)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def tile_outline(x, y, z_top, yaw_deg=0.0, per_side=12):
    """Points along the top face's edge, in the base frame."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    corners = [(-TILE_X / 2, -TILE_Y / 2), (TILE_X / 2, -TILE_Y / 2), (TILE_X / 2, TILE_Y / 2), (-TILE_X / 2, TILE_Y / 2)]
    pts = []
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1], strict=True):
        for t in np.linspace(0, 1, per_side, endpoint=False):
            u, v = ax + t * (bx - ax), ay + t * (by - ay)
            pts.append((x + c * u - s * v, y + s * u + c * v, z_top))
    return np.array(pts)


def project(points_base, q, fit):
    """Pixels (N x 2) of base-frame points seen from the wrist at joints q; NaN behind the camera."""
    K, dist, T_tool_cam = fit
    T_cam_base = np.linalg.inv(tool_pose(q) @ T_tool_cam)
    cam = (T_cam_base @ np.c_[points_base, np.ones(len(points_base))].T).T[:, :3]
    px = cv2.projectPoints(cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
    px[cam[:, 2] <= 0.01] = np.nan
    return px


def edge_distance(frame_bgr):
    gray = cv2.GaussianBlur(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    return cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)


def score(px, dist_map):
    h, w = dist_map.shape
    ok = np.isfinite(px).all(1) & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    if ok.sum() < 8:
        return None
    p = px[ok].astype(int)
    return float(np.median(dist_map[p[:, 1], p[:, 0]]))


def frame(attempt_dir, k):
    cap = cv2.VideoCapture(str(attempt_dir / "wrist.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def scan_before(events, attempt_name):
    """The last scan's tiles before an attempt started (its folder name carries the start time)."""
    day = next(e for e in events if e["type"] == "session_start")["time"][:10]
    start = datetime.fromisoformat(f"{day}T{attempt_name[4:6]}:{attempt_name[6:8]}:{attempt_name[8:10]}")
    scans = [e for e in events if e["type"] == "detections" and datetime.fromisoformat(e["time"]) <= start]
    return [t["xy"] for t in scans[-1]["tiles"]] if scans else []


def attempts(session_dir, wanted):
    names = sorted(p.name for p in session_dir.iterdir() if p.is_dir() and (p / "act_trace.npz").exists())
    for w in wanted:
        yield next(n for n in names if n.startswith(w))


def run(sessions, out, which=None, colours=((0, 255, 255), (255, 0, 255))):
    fits = load_fits()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for session, wanted in (which or DEFAULT_ATTEMPTS).items():
        sdir = sessions / session
        events = [json.loads(line) for line in open(sdir / "events.jsonl")]
        by_dir = {e["attempt_dir"]: e for e in events if e["type"] == "attempt"}
        for name in attempts(sdir, wanted):
            trace = np.load(sdir / name / "act_trace.npz")
            attempt = by_dir.get(name, {})
            closing = int(attempt.get("grasp_step") or len(trace["state"]) // 2) - 15
            tiles = scan_before(events, name)
            for k, label in ((0, "hover"), (max(closing, 1), "descending")):
                img = frame(sdir / name, k)
                if img is None:
                    continue
                q = dict(zip(config.JOINTS, trace["state"][k], strict=True))
                dist_map = edge_distance(img)
                sheet = img.copy()
                row = {"attempt": name, "spot": attempt.get("spot"), "frame": label, "k": k}
                for (fit_name, fit), colour in zip(fits.items(), colours, strict=False):
                    pts = [project(tile_outline(x, y, config.table_z(x, y) + TILE_Z), q, fit) for x, y in tiles]
                    scores = [s for s in (score(p, dist_map) for p in pts) if s is not None]
                    row[fit_name] = round(float(np.median(scores)), 1) if scores else None
                    for p in pts:
                        p = p[np.isfinite(p).all(1)].astype(np.int32)
                        if len(p):
                            cv2.polylines(sheet, [p.reshape(-1, 1, 2)], True, colour, 1)
                cv2.putText(sheet, f"{name} {attempt.get('spot')} {label}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1)
                cv2.imwrite(str(out / f"{name}_{label}.jpg"), np.hstack([img, sheet]))
                rows.append(row)
                print(json.dumps(row))
    for fit_name in fits:
        vals = [r[fit_name] for r in rows if r.get(fit_name) is not None]
        print(f"{fit_name}: median {np.median(vals):.1f} px over {len(vals)} frames (lower is closer)")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", type=Path, default=config.REPO / "sessions")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.sessions, args.out)


if __name__ == "__main__":
    main()
