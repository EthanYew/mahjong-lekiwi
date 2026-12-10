"""Real wrist frames beside the sim twin's, at the same joints, for step 3's gate (the owner judges the sheet).

    python -m sim_twin.wrist_sheet jobs OUT_DIR [--sessions DIR]          # lerobot env: what to render
    python -m sim_twin.wrist_sheet jobs OUT_DIR --layout twin.json [--at-close]   # as the twin: pass scene.py --layout too
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --wrist-jobs OUT_DIR/jobs.json --renderer ovrtx
    python -m sim_twin.wrist_sheet sheet OUT_DIR [--sessions DIR]         # lerobot env: real | sim | blend

`jobs` takes each chosen bench attempt's first frame (the hover, as ACT first sees it): the measured joints from
act_trace.npz, and the tiles where the RealSense's scan before the attempt put them (yaw from the nearest layout spot:
the tiles are laid square). --layout carries the tiles into the twin's frame (twin.py's map and shift), as `scene.py
--layout` renders them; --at-close adds each attempt's frame just after the policy commanded the jaws shut. The Isaac side (it has no OpenCV to read the videos) renders them; `sheet` sets each
beside the real frame. Two sessions by default, the evening (ceiling light) and the bright-daylight reference.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config  # noqa: E402
from sim_twin import spec  # noqa: E402
from sim_twin import wrist_overlay as wo  # noqa: E402

ATTEMPTS = {"20261118_221723_bench": ["001", "004", "007", "011", "015", "020", "023", "026"],
            "20261129_100338_bench": ["002", "006", "010", "014", "018", "022", "026"]}


def nearest_yaw(xy, layout_spots):
    return min(layout_spots, key=lambda s: np.hypot(s["base_xy"][0] - xy[0], s["base_xy"][1] - xy[1]))["yaw_deg"]


CLOSE_AFTER = 8      # frames after the command to shut: the jaws are most of the way in


def mapped(tiles, layout_path):
    """Tiles [x, y, yaw_deg] as the RealSense saw them, in a twin layout's frame."""
    if layout_path is None:
        return tiles
    m = json.loads(Path(layout_path).read_text())["realsense_to_sim"]
    R, t = np.array(m["R"]), np.array(m["t"])
    turn = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return [[*(R @ [x, y] + t).tolist(), float(yaw + turn)] for x, y, yaw in tiles]


def jobs(sessions, out, which=ATTEMPTS, layout_path=None, at_close=False):
    layout = spec.spots()
    rows = []
    for session, wanted in which.items():
        sdir = sessions / session
        events = [json.loads(line) for line in open(sdir / "events.jsonl")]
        attempt = {e["attempt_dir"]: e for e in events if e["type"] == "attempt"}
        for name in wo.attempts(sdir, wanted):
            state = np.load(sdir / name / "act_trace.npz")["state"]
            tiles = [[float(x), float(y), float(nearest_yaw((x, y), layout))] for x, y in wo.scan_before(events, name)]
            tiles = mapped(tiles, layout_path)
            e = attempt.get(name, {})
            frames = {"": 0}
            if at_close and e.get("grasp_step") is not None:
                frames["_close"] = min(e["grasp_step"] + CLOSE_AFTER, len(state) - 1)
            for tag, k in frames.items():
                q = dict(zip(config.JOINTS, state[k].tolist(), strict=True))
                rows.append({"name": f"{session[:15]}_{name[:3]}_{e.get('spot')}{tag}", "session": session,
                             "attempt": name, "frame": k, "q": q, "tiles": tiles})
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} jobs in {out / 'jobs.json'}")


def sheet(sessions, out):
    rows = json.loads((out / "jobs.json").read_text())
    panels = []
    for job in rows:
        real = wo.frame(sessions / job["session"] / job["attempt"], job["frame"])
        sim_path = out / f"{job['name']}_sim.png"
        if real is None or not sim_path.exists():
            print(f"{job['name']}: {'no real frame' if real is None else 'not rendered'}")
            continue
        sim = cv2.imread(str(sim_path))
        blend = cv2.addWeighted(real, 0.5, sim, 0.5, 0)
        panel = np.hstack([real, sim, blend])
        for x, label in ((8, f"real {job['name']}"), (648, "sim"), (1288, "both, 50/50")):
            cv2.putText(panel, label, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"{job['name']}_sheet.jpg"), panel)
        panels.append(cv2.resize(panel, (960, 240)))
    if panels:
        cv2.imwrite(str(out / "sheet.jpg"), np.vstack(panels))
        print(f"{len(panels)} panels; contact sheet {out / 'sheet.jpg'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["jobs", "sheet"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--sessions", type=Path, default=config.REPO / "sessions")
    parser.add_argument("--layout", type=Path, help="jobs: the twin layout the tiles are carried into")
    parser.add_argument("--at-close", action="store_true", help="jobs: also each attempt just after the close command")
    args = parser.parse_args()
    if args.step == "jobs":
        jobs(args.sessions, args.out, layout_path=args.layout, at_close=args.at_close)
    else:
        sheet(args.sessions, args.out)


if __name__ == "__main__":
    main()
