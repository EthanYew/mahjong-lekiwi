"""Real wrist frames beside the sim twin's, at the same joints, for step 3's gate (the owner judges the sheet).

    python -m sim_twin.wrist_sheet jobs OUT_DIR [--sessions DIR]          # lerobot env: what to render
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --wrist-jobs OUT_DIR/jobs.json --renderer ovrtx
    python -m sim_twin.wrist_sheet sheet OUT_DIR [--sessions DIR]         # lerobot env: real | sim | blend

`jobs` takes each chosen bench attempt's first frame (the hover, as ACT first sees it): the measured joints from
act_trace.npz, and the tiles where the RealSense's scan before the attempt put them (yaw from the nearest layout spot:
the tiles are laid square). The Isaac side (it has no OpenCV to read the videos) renders them; `sheet` sets each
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


def jobs(sessions, out, which=ATTEMPTS):
    layout = spec.spots()
    rows = []
    for session, wanted in which.items():
        sdir = sessions / session
        events = [json.loads(line) for line in open(sdir / "events.jsonl")]
        spot_of = {e["attempt_dir"]: e.get("spot") for e in events if e["type"] == "attempt"}
        for name in wo.attempts(sdir, wanted):
            q = dict(zip(config.JOINTS, np.load(sdir / name / "act_trace.npz")["state"][0].tolist(), strict=True))
            tiles = [[float(x), float(y), float(nearest_yaw((x, y), layout))] for x, y in wo.scan_before(events, name)]
            rows.append({"name": f"{session[:15]}_{name[:3]}_{spot_of.get(name)}", "session": session, "attempt": name,
                         "frame": 0, "q": q, "tiles": tiles})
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
    args = parser.parse_args()
    (jobs if args.step == "jobs" else sheet)(args.sessions, args.out)


if __name__ == "__main__":
    main()
