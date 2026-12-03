"""The real jaws as a layer for the sim twin's wrist frames: cut from bench hover frames, pasted over the sim render.

    python -m sim_twin.jaw_layer [--sessions DIR] [--out sim_twin/assets/jaw_layer_hover.png]

Why: the camera model (sim_twin/fit_wrist_camera.py) puts the camera where the board views say at bench poses, but
not where it really is on the gripper, so the simulated jaws come out in the wrong place in the sim's wrist frame.
The real jaws sit at the same pixels in every frame (the camera rides the gripper body; checked across 11-18 to 12-03),
so the sim hides its own gripper from the wrist camera and pastes this layer instead.

How: the first frame (the hover, gripper ~20) of every attempt in one session (one light: the jaws are translucent
and change colour with it). Their median is the jaws on a blurred mat; the steady pixels that reach the frame's bottom
edge are the layer's opaque part. Only the hover's opening: the moving jaw swings as the gripper closes, which needs a
layer per opening (later).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config  # noqa: E402
from sim_twin import wrist_overlay as wo  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
SESSION = "20261118_221723_bench"   # the evening reference: ceiling light only, steady
STEADY = 12.0           # a pixel whose median spread between attempts is under this (0-255 grey) belongs to the jaws


def hover_frames(sessions_dir, names, per_session=28):
    for s in names:
        sdir = Path(sessions_dir) / s
        if not sdir.exists():
            continue
        dirs = [d for d in sorted(sdir.iterdir()) if (d / "wrist.mp4").exists() and (d / "act_trace.npz").exists()]
        for d in dirs[:per_session]:
            if abs(np.load(d / "act_trace.npz")["state"][0][config.GRIPPER] - 20.6) < 3:
                img = wo.frame(d, 0)
                if img is not None:
                    yield img


def build(frames):
    """frames: hover frames from one session (one light: the translucent jaws change colour with it)."""
    stack = np.stack(frames).astype(np.float32)
    median = np.median(stack, axis=0)
    spread = np.median(np.abs(stack - median), axis=0).max(axis=2)       # per pixel, the worst channel
    mask = (spread < STEADY).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros_like(mask)
    h = mask.shape[0]
    for i in range(1, n):
        # the jaws and the gripper's base reach the frame's bottom edge; the tile under the hover is steady too, but
        # sits mid-frame
        if stats[i, cv2.CC_STAT_AREA] > 800 and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] >= h - 2:
            keep[labels == i] = 255
    alpha = cv2.GaussianBlur(keep, (5, 5), 0)                           # soft edges
    return np.dstack([median.astype(np.uint8), alpha])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", type=Path, default=config.REPO / "sessions")
    parser.add_argument("--session", default=SESSION, help=f"one bench session, its light the layer's (default {SESSION})")
    parser.add_argument("--out", type=Path, default=ASSETS / "jaw_layer_hover.png")
    args = parser.parse_args()
    frames = list(hover_frames(args.sessions, [args.session]))
    layer = build(frames)
    cv2.imwrite(str(args.out), layer)
    print(f"{len(frames)} hover frames; {(layer[..., 3] > 128).mean() * 100:.1f}% of the frame is jaw; wrote {args.out}")


if __name__ == "__main__":
    main()
