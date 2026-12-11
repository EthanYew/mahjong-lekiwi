"""A progress reel: the same spots' clips from successive checkpoints, joined in order and labelled
(docs/sim_rl_pickup.md, "Video recordings").

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.reel CLIPS_FOLDER [CLIPS_FOLDER ...] --out reel.mp4
        [--spots 1 7 13]

Each folder is one `clips.py` run (one checkpoint; the same --seed gives the same starting scenes). Every clip gets a
caption: the policy and its checkpoint's iteration, the spot, how the episode ended and the close height by the bench's
measure. Default spots: a near, a middle and a far one.
"""
import argparse
import json
import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

CAPTION_PX = 22


def caption(meta: dict, clip: dict) -> str:
    m = re.search(r"model_(\d+)", meta["checkpoint"])
    it = f"iteration {m.group(1)}" if m else Path(meta["checkpoint"]).stem
    close = clip.get("close_clearance")
    close = f", closed at {close * 1000:.1f} mm" if close is not None and close == close else ""
    return f"{meta['policy']} {it} | spot {clip['spot']} | {clip['outcome_name']}{close}"


def labelled(frames, text):
    out = []
    for f in frames:
        img = Image.new("RGB", (f.shape[1], f.shape[0] + CAPTION_PX))
        img.paste(Image.fromarray(f[..., :3]), (0, CAPTION_PX))
        ImageDraw.Draw(img).text((6, 5), text, fill=(255, 255, 255))
        out.append(np.asarray(img))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--spots", type=int, nargs="+", default=[1, 7, 13])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    frames = []
    for folder in map(Path, a.folders):
        meta = json.loads((folder / "clips.json").read_text())
        by_spot = {c["spot"]: c for c in meta["clips"]}
        for spot in a.spots:
            clip = dict(by_spot[spot])
            clip["outcome_name"] = clip["clip"].split("_", 2)[2].removesuffix(".mp4")
            video = [f for f in imageio.get_reader(folder / clip["clip"])]
            frames += labelled(video, caption(meta, clip))
    imageio.mimwrite(a.out, frames, fps=30, macro_block_size=2)
    print(f"{len(a.folders)} checkpoints x {len(a.spots)} spots, {len(frames) / 30:.0f} s: {a.out}")


if __name__ == "__main__":
    main()
