"""Where the real tiles lie and where the real hovers sit, in the twin's frame, from the forward demos.

    python -m sim_twin.rl.real_hovers       # the repo's env; writes sim_twin/assets/real_hovers.json

The twin's arm is the arm check's: true joints = readings + mdp.ARM_CHECK_OFFSETS. In that frame:
- a tile lies where the layout has it, moved and turned as one piece (never stretched: the first forward test, 2026-12-26, let
  the fit stretch the hand, which put the tiles 55 mm apart along the rows where they're 51), fitted to where the jaws closed;
- a hover is the jaws' centre (assets/jaw_centre.json) against that tile, and the pincer tip's height over the grasp point on the
  mat the twin's jaws touch (spec's "contact" plane).

Fitted on the 54 training demos of Yewy/mahjong_facedown_fwd; its 14 held-out ones and v18/v19's good bench picks only check it.
hover_pool.py (SIMTWIN_MAT=contact) draws the evaluation's starts from `offset` + a demo's own residual, and training's, and the
wide evaluation's, from the whole of `wide`: the bench's hovers sit elsewhere than the demos' (12 mm from the fit, against 7), so
a policy has to take a tile anywhere in there, not learn one pattern.
"""
import ast
import json
import re
from pathlib import Path

import numpy as np

from mahjong import config, kinematics
from sim_twin import spec
from sim_twin.replay import rigid_fit

DATASET, LAYOUT = "Yewy/mahjong_facedown_fwd", "even-hand14-fwd"
BENCHES = ("20261224_234908_bench", "20261225_000612_bench", "20261225_004832_bench")
OUT = spec.REAL_HOVERS
CENTRE = np.array(json.loads((spec.ASSETS / "jaw_centre.json").read_text())["centre_tool_m"])
OFFSETS = ast.literal_eval(re.search(r"^ARM_CHECK_OFFSETS = (\{.*\})$", (Path(__file__).parent / "mdp.py").read_text(), re.M).group(1))
SETTLE = 3                      # steps after the close command: the jaws are on the tile
WIDE_MM = {"radius": 28.0, "low": 26.0, "high": 58.0}       # the demos' 24 mm and 34-51 mm, and more


def true_joints(q):
    """Readings (config.JOINTS order) as the twin's joints."""
    return {j: float(v) + OFFSETS.get(j, 0.0) for j, v in zip(config.JOINTS, q, strict=True)}


def jaws(q):
    """(the jaws' centre x, y; the tip's height over the grasp point on the contact mat, m) at true joints."""
    p, R = kinematics.forward(q)
    tip = kinematics.pincer_tip(q)
    z0, sx, sy = spec.touched_mat_plane(source="contact")
    return (p + R @ CENTRE)[:2], float(tip[2] - (z0 + sx * tip[0] + sy * tip[1]) - config.GRASP_POINT_ABOVE_TABLE_M)


def pick(spot, readings, commands):
    """One pick's hover and close, or None if it never closed."""
    shut = np.flatnonzero(commands[:, 5] < config.GRIP_CLOSED_BELOW)
    if not len(shut):
        return None
    (hover, up), (close, low) = jaws(true_joints(readings[0])), jaws(true_joints(readings[min(shut[0] + SETTLE, len(readings) - 1)]))
    return {"spot": spot, "hover": hover, "up": up, "close": close, "low": low}


def demos():
    from sim_twin.rl import demo_ref
    held, out = demo_ref.heldout(DATASET), ([], [])
    for i, readings, commands in demo_ref.dataset_episodes(DATASET):
        p = pick(f"S{i // 5 + 1}", readings, commands)          # five episodes a spot, in order
        if p:
            out[i in held].append(p)
    return out


def bench_picks():
    from mahjong.session import read_events
    out = []
    for s in BENCHES:
        for e in read_events(config.SESSIONS / s):
            if e["type"] == "attempt" and e["success"]:
                with np.load(config.SESSIONS / s / e["attempt_dir"] / "act_trace.npz") as z:
                    out.append(pick(e["spot"], z["state"], z["action"]))
    return [p for p in out if p]


def describe(picks, tiles, W):
    x = np.array([[1, *tiles[p["spot"]]] for p in picks])
    off = np.array([[*(p["hover"] - tiles[p["spot"]]), p["up"]] for p in picks]) * 1000
    close = np.array([p["close"] - tiles[p["spot"]] for p in picks]) * 1000

    def spread(v):
        return [round(float(a), 1) for a in np.percentile(v, [0, 50, 100])]
    return {"n": len(picks), "close_from_tile_mm": spread(np.hypot(*close.T)), "close_height_mm": spread([1000 * p["low"] for p in picks]),
            "hover_from_tile_mm": spread(np.hypot(*off[:, :2].T)), "hover_height_mm": spread(off[:, 2]),
            "hover_from_fit_mm": spread(np.hypot(*(off - x @ W)[:, :2].T))}, off - x @ W


def build():
    from mahjong import layout          # needs cv2, which Isaac's venv (scripted_pick's jaws) has not
    train, held = demos()
    spots = {s["id"]: s for s in layout.load(LAYOUT)["spots"]}
    R, t = rigid_fit(np.array([spots[p["spot"]]["xy"] for p in train]), np.array([p["close"] for p in train]))
    tiles = {k: R @ np.array(s["xy"]) + t for k, s in spots.items()}
    turn = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    x = np.array([[1, *tiles[p["spot"]]] for p in train])
    off = np.array([[*(p["hover"] - tiles[p["spot"]]), p["up"]] for p in train]) * 1000
    W = np.linalg.lstsq(x, off, rcond=None)[0]
    fit, residuals = describe(train, tiles, W)
    out = {"what": "sim_twin/rl/real_hovers.py: the forward hand's tiles and the real hovers over them, in the twin's frame (true joints)",
           "layout": LAYOUT, "yaw_deg": round(next(iter(spots.values()))["yaw_deg"] + turn, 2),
           "spots": {k: [round(float(v), 4) for v in xy] for k, xy in tiles.items()},
           "offset": {"what": "[jaws' centre less the tile's, x, y; tip over the grasp point], mm = [1, x, y] of the tile @ this", "affine": W.round(3).tolist()},
           "residuals_mm": residuals.round(2).tolist(), "wide_mm": WIDE_MM,
           "check": {"train": fit, "held_out": describe(held, tiles, W)[0], "bench_v18_v19": describe(bench_picks(), tiles, W)[0]}}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["check"], indent=1), "\nyaw", out["yaw_deg"], "->", OUT)


if __name__ == "__main__":
    build()
