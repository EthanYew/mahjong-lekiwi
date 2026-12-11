"""The starts of the sim's episodes: a tile's place and the arm's hover over it, solved with the bench's own IK.

    python -m sim_twin.rl.hover_pool            # the repo's env; writes sim_twin/rl/assets/hover_pool.npz

Each row is one start: the target tile at base (x, y), and the arm's joints at the hover over it as the bench puts it
(kinematics.hover_command: the tool point over the tile, the pincer tip HOVER_CLEARANCE_M above the grasp point, v13's
hover), with the real hover's error added (HOVER_ERROR_M each way: the recordings' +-6 mm). These are the arm's true
joints: the bench's closed-loop hover settles the real tip over the tile whatever the joints' zero offsets are, so the
readings the policy sees are these less the offsets (sim_twin/rl/mdp.py).

`train` rows have the target anywhere the arm can hover over, close at and lift from (docs/sim_rl_pickup.md, "Reset
events"); `eval` rows have it at even-hand14's spots, with their own errors (another seed), for the evaluation.
Solving in Isaac's loop would cost ~2 ms a copy at every reset, so it's done once here.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong import config, kinematics  # noqa: E402
from sim_twin import spec  # noqa: E402

OUT = Path(__file__).resolve().parent / "assets" / "hover_pool.npz"
HOVER_CLEARANCE_M = 0.040       # v13's hover (data/policies.json): commanded at 45 mm, settled until it measures 40
HOVER_ERROR_M = 0.006
LIFT_CHECK_M = 0.070            # the success rule lifts the tip 60 mm; the pose 70 mm up must be reachable too
X_RANGE, Y_RANGE, R_RANGE = (0.10, 0.28), (-0.27, 0.25), (0.125, 0.275)
ROLL_RANGE_DEG = (-150.0, 155.0)    # the hover's own roll; the tile's turn adds to it (mdp keeps the sum inside +-165)
COLUMNS = ["x", "y", "ex", "ey", "ez", *config.ARM_JOINTS]


def solve(row):
    """One start (x, y, ex, ey, ez) -> the row with its hover joints, or None if the arm can't hover, close or lift."""
    x, y, ex, ey, ez = row
    hover, _ = kinematics.hover_command(x + ex, y + ey, HOVER_CLEARANCE_M + ez, 0.0)
    if hover is None or not ROLL_RANGE_DEG[0] <= hover["wrist_roll"] <= ROLL_RANGE_DEG[1]:
        return None
    for offset in (0.0, LIFT_CHECK_M):
        if kinematics.hover_command(x, y, offset, 0.0)[0] is None:
            return None
    return [x, y, ex, ey, ez, *(hover[j] for j in config.ARM_JOINTS)]


def draws(n, rng):
    x, y = rng.uniform(*X_RANGE, n), rng.uniform(*Y_RANGE, n)
    keep = (np.hypot(x, y) >= R_RANGE[0]) & (np.hypot(x, y) <= R_RANGE[1])
    err = rng.uniform(-HOVER_ERROR_M, HOVER_ERROR_M, (n, 3))
    return np.column_stack([x, y, err])[keep]


def eval_draws(per_spot, rng):
    rows = []
    for s in spec.spots():
        err = rng.uniform(-HOVER_ERROR_M, HOVER_ERROR_M, (per_spot, 3))
        rows.append(np.column_stack([np.tile(s["base_xy"], (per_spot, 1)), err]))
    return np.concatenate(rows)


def build(n_train, per_spot, workers):
    with Pool(workers) as pool:
        train = [r for r in pool.map(solve, draws(n_train, np.random.default_rng(0)), chunksize=256) if r is not None]
        ev = pool.map(solve, eval_draws(per_spot, np.random.default_rng(1)), chunksize=64)
    if any(r is None for r in ev):
        raise RuntimeError("an even-hand14 spot's hover isn't reachable with the error added")
    spot = np.repeat(np.arange(len(spec.spots())), per_spot)
    return np.asarray(train, np.float32), np.asarray(ev, np.float32), spot


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=120000, help="training draws before the reach filter")
    parser.add_argument("--per-spot", type=int, default=512, help="evaluation starts at each even-hand14 spot")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    train, ev, spot = build(args.n, args.per_spot, args.workers)
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, columns=np.array(COLUMNS), train=train, eval=ev, eval_spot=spot,
                        spot_ids=np.array([s["id"] for s in spec.spots()]),
                        hover_clearance_m=HOVER_CLEARANCE_M, hover_error_m=HOVER_ERROR_M)
    print(f"{len(train)} training starts (x {train[:, 0].min():.3f}-{train[:, 0].max():.3f}, "
          f"y {train[:, 1].min():.3f}-{train[:, 1].max():.3f}), {len(ev)} evaluation starts -> {OUT}")


if __name__ == "__main__":
    main()
