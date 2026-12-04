"""Make the twin's mat texture from the owner's straight-down photo of the standard mat.

    python -m sim_twin.make_mat PHOTO.jpg

The photo's stripes run along its width, and on the bench they run along the arm's x (away from the base). So image
columns become base x and image rows base y. The photo is MAT_PHOTO_PX_PER_MM, from a second photo with a ruler
(spec.py). It covers ~237 mm along the stripes, so it repeats along x to cover MAT_X_RANGE_M. Along the stripes the
pattern doesn't change, so the repeat shows only as a seam in the weave. Which way round y goes, and which stripe sits
under which spot, comes from real wrist frames: run sim_twin.fit_mat after this (it writes both into the json,
which this rewrites without them).

Writes sim_twin/assets/standard_mat.jpg and standard_mat.json (its size in metres).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_twin import spec  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
EDGE_TRIM_PX = 40           # the photo's border: lens falloff and the mat's hem


def make(photo_bgr, px_per_mm=spec.MAT_PHOTO_PX_PER_MM, out_px_per_mm=spec.MAT_TEXTURE_PX_PER_MM,
         x_range_m=spec.MAT_X_RANGE_M):
    """The texture (BGR) and its size in metres (along base x, along base y)."""
    photo = photo_bgr[EDGE_TRIM_PX:-EDGE_TRIM_PX, EDGE_TRIM_PX:-EDGE_TRIM_PX]
    scale = out_px_per_mm / px_per_mm
    tile = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    width_px = int(round((x_range_m[1] - x_range_m[0]) * 1000 * out_px_per_mm))
    repeats = -(-width_px // tile.shape[1])
    texture = np.concatenate([tile] * repeats, axis=1)[:, :width_px]
    size_m = (texture.shape[1] / out_px_per_mm / 1000, texture.shape[0] / out_px_per_mm / 1000)
    return texture, size_m


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", type=Path, help="straight-down photo of the mat, stripes along its width")
    args = parser.parse_args()
    photo = cv2.imread(str(args.photo))
    if photo is None:
        sys.exit(f"can't read {args.photo}")
    texture, size_m = make(photo)
    ASSETS.mkdir(exist_ok=True)
    cv2.imwrite(str(ASSETS / "standard_mat.jpg"), texture, [cv2.IMWRITE_JPEG_QUALITY, 88])
    meta = {"size_m": list(size_m), "x_range_m": list(spec.MAT_X_RANGE_M), "y_centre_m": spec.MAT_Y_CENTRE_M,
            "px_per_mm": spec.MAT_TEXTURE_PX_PER_MM, "source_px_per_mm": spec.MAT_PHOTO_PX_PER_MM,
            "columns": "base x", "rows": "base y (sign not yet registered)"}
    (ASSETS / "standard_mat.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("now line the stripes up: python -m sim_twin.fit_mat, then build_usd")
    print(f"standard_mat.jpg: {texture.shape[1]}x{texture.shape[0]} px, {size_m[0] * 1000:.0f} x {size_m[1] * 1000:.0f} mm")


if __name__ == "__main__":
    main()
