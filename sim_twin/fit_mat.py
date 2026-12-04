"""Line the twin's mat stripes up with the real ones, from real wrist frames: no Isaac.

    python -m sim_twin.fit_mat [--sessions DIR] [--layout sessions/<a twin session>/twin_layout.json]

Why: step 5's probe found the twin's mat doubles v13's sideways drift under real tiles, and no stripe phase had been
set: which way round the texture runs across the stripes (base y), and which stripe lies under which spot, were left
for later (make_mat.py). This sets both.

How: the stripes run along base x, so across them the mat is a colour profile in y (the texture's median along its
rows' length). For each real frame 0 of the reference sessions, every pixel of mat (tiles and jaws masked as the probe
masks them) is traced through the wrist camera's model (the twin layout's, fitted in the sim's frame) onto the table
plane, giving its base y. A candidate (direction, offset) gives each such pixel the profile's colour at its y; its score
is the correlation of those colours with the real pixels' (per channel, so the light's level and colour don't count).
One offset fits the whole mat (it is one piece); each spot's own best offset is reported as the check.

The texture's coordinates follow build_usd.build_mat: v = (y + offset - tex_y0) / width, flipped to 1 - v if
`y_flip`, and v = 0 is the image's bottom row (USD's convention); past [0, 1] it mirrors. Along x the texture repeats a
photo of the same stripes, so x isn't fitted.

Writes y_flip and y_offset_m into assets/standard_mat.json (build_usd.py reads them).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_twin import probe, spec, wrist_camera  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
MAT_JSON = ASSETS / "standard_mat.json"
REFERENCES = probe.REAL
LAYOUT_FROM = probe.TWIN[-1]       # a twin session whose layout carries the camera fitted in the sim's frame
OFFSETS_M = np.round(np.arange(-0.060, 0.0601, 0.0005), 4)
SUBSAMPLE = 4                       # every 4th pixel each way: plenty for a profile


def profile(texture_bgr):
    """(rows, 3) float: the texture's colour across the stripes, row 0 the image's top."""
    return np.median(texture_bgr.astype(np.float32), axis=1)


def v_of(y, width, offset=0.0, flip=False, tex_y0=None):
    """build_usd.build_mat's texture v for base y, mirrored into [0, 1]."""
    tex_y0 = spec.MAT_Y_CENTRE_M - width / 2 if tex_y0 is None else tex_y0
    v = (np.asarray(y, float) + offset - tex_y0) / width
    v = np.abs(np.mod(v + 1, 2) - 1)        # mirror: ... 1 -> 0 -> 1 ...
    return 1 - v if flip else v


def colour_at(prof, v):
    """The profile's colour at texture v (v = 0 the bottom row)."""
    rows = np.clip(np.round((1 - v) * (len(prof) - 1)).astype(int), 0, len(prof) - 1)
    return prof[rows]


def mat_points(frame, q0, model, lens, table_plane, mask):
    """(base y of each unmasked, subsampled pixel on the table, its BGR) for one frame."""
    f = lens.K_render[0, 0]
    xu = (lens.map_x - lens.width / 2) / f
    yu = (lens.map_y - lens.height / 2) / f
    keep = np.zeros(mask.shape, bool)
    keep[::SUBSAMPLE, ::SUBSAMPLE] = True
    keep &= mask == 0
    rays = np.stack([xu[keep], yu[keep], np.ones(keep.sum())])
    T = wrist_camera.pose_base(q0, model)
    origin, rays = T[:3, 3], T[:3, :3] @ rays
    z0, sx, sy = table_plane
    normal = np.array([-sx, -sy, 1.0])
    reach = (z0 - normal @ origin) / (normal @ rays)
    points = origin[:, None] + reach * rays
    ok = reach > 0
    return points[1, ok], frame[keep][ok].astype(np.float32)


def score(y, colours, prof, width, offset, flip):
    """Correlation of the real colours with the profile's at each pixel's y, averaged over the three channels."""
    c = colour_at(prof, v_of(y, width, offset, flip))
    out = []
    for k in range(3):
        a, b = colours[:, k], c[:, k]
        if a.std() == 0 or b.std() == 0:
            out.append(0.0)
        else:
            out.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(out))


def frames(sessions_dir, sessions=REFERENCES):
    """[(session, spot, frame 0, state 0)] of every v13 attempt."""
    out = []
    for s in sessions:
        for spot, d in probe.attempts(sessions_dir / s):
            f = probe.first_frame(d)
            if f is not None:
                out.append((s, spot, f, np.load(d / "act_trace.npz")["state"][0]))
    return out


def fit(sessions_dir, layout, texture_bgr, width):
    model = wrist_camera.from_fit(layout["wrist_camera"])
    lens = wrist_camera.Lens(model)
    jaws = probe.jaw_mask()
    prof = profile(texture_bgr)
    per_frame = []
    for s, spot, f, state in frames(sessions_dir):
        q0 = dict(zip(probe.config.JOINTS, state.astype(float), strict=True))
        y, colours = mat_points(f, q0, model, lens, layout["table_plane"], probe.tile_mask(f) | jaws)
        per_frame.append((s, spot, y, colours))
    y_all = np.concatenate([p[2] for p in per_frame])
    c_all = np.concatenate([p[3] for p in per_frame])
    grid = {(flip, float(o)): score(y_all, c_all, prof, width, o, flip) for flip in (False, True) for o in OFFSETS_M}
    (flip, offset), best = max(grid.items(), key=lambda kv: kv[1])
    by_spot = {}
    for s, spot, y, colours in per_frame:
        by_spot.setdefault(spot, []).append((y, colours))
    spots = {}
    for spot, parts in sorted(by_spot.items(), key=lambda kv: int(kv[0][1:])):
        y = np.concatenate([p[0] for p in parts])
        colours = np.concatenate([p[1] for p in parts])
        own = max(OFFSETS_M, key=lambda o: score(y, colours, prof, width, o, flip))
        spots[spot] = {"score": round(score(y, colours, prof, width, offset, flip), 3),
                       "own_best_offset_mm": round(float(own) * 1000, 1)}
    unfitted = grid[(False, 0.0)]
    return {"y_flip": bool(flip), "y_offset_m": float(offset), "score": round(best, 3),
            "score_unfitted": round(unfitted, 3), "frames": len(per_frame), "spots": spots}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sessions", type=Path, default=probe.SESSIONS)
    p.add_argument("--layout", type=Path, help=f"a twin layout with the camera (default {LAYOUT_FROM}'s)")
    args = p.parse_args()
    layout = json.loads((args.layout or args.sessions / LAYOUT_FROM / "twin_layout.json").read_text())
    meta = json.loads(MAT_JSON.read_text())
    texture = cv2.imread(str(ASSETS / "standard_mat.jpg"))
    result = fit(args.sessions, layout, texture, meta["size_m"][1])
    print(f"{result['frames']} real frame 0s: best y_flip {result['y_flip']}, offset {result['y_offset_m'] * 1000:+.1f} mm, "
          f"correlation {result['score']:+.3f} (as built before: {result['score_unfitted']:+.3f})")
    for spot, r in result["spots"].items():
        print(f"  {spot:>4}: {r['score']:+.3f} at the fitted offset; its own best {r['own_best_offset_mm']:+.1f} mm")
    meta.update(y_flip=result["y_flip"], y_offset_m=result["y_offset_m"],
                rows="base y: v = (y + y_offset_m - tex_y0) / width, 1 - v if y_flip (sim_twin/fit_mat.py)",
                stripe_fit={k: result[k] for k in ("score", "score_unfitted", "frames", "spots")})
    MAT_JSON.write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {MAT_JSON}")


if __name__ == "__main__":
    main()
