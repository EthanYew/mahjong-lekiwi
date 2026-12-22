"""The starts of the sim's episodes: a tile's place and the arm's hover over it, solved with the bench's own IK.

    python -m sim_twin.rl.hover_pool            # the repo's env; writes sim_twin/rl/assets/hover_pool.npz
    SIMTWIN_MAT=touched python -m sim_twin.rl.hover_pool    # hover_pool_touched.npz: low poses over the touched mat

Each row is one start: the target tile at base (x, y), and the arm's joints at the hover over it as the bench puts it
(kinematics.hover_command: the tool point over the tile, the pincer tip HOVER_CLEARANCE_M above the grasp point, v13's
hover), with the real hover's error added (HOVER_ERROR_M each way: the recordings' +-6 mm). These are the arm's true
joints: the bench's closed-loop hover settles the real tip over the tile whatever the joints' zero offsets are, so the
readings the policy sees are these less the offsets (sim_twin/rl/mdp.py).

`train` rows have the target anywhere the arm can hover over, close at and lift from (docs/sim_rl_pickup.md, "Reset
events"); `eval` rows have it at even-hand14's spots, with their own errors (another seed), for the evaluation.
Solving in Isaac's loop would cost ~2 ms a copy at every reset, so it's done once here.

`train` rows also carry a low pose (`low_*`): the jaws' centre (assets/jaw_centre.json) over the tile within
LOW_ERROR_M, the true tip LOW_CLEARANCE_M over the grasp point, the hover's roll. Some training episodes start there,
open or with the jaws at the tile, as IsaacLabTutorial's grasp starts some of its episodes part-way through the task:
from the hover alone PPO found that keeping still paid better than the failures on the way to a first grasp. NaN where
there's no such pose. The evaluation always starts at the hover.

`train` rows also carry `plane`: config's table moved this far up in the arm's base frame for that start, the true table
and the tiles with it (mdp.py), and the hover, low and mid poses solved over it. The bench's table is a calibration:
main's 2026-12-10 remount moved it 3.5 mm, and policies trained over one plane closed 1-2 mm higher over the moved one
(sim_twin/rl/README.md). `eval` rows have it at 0: the evaluation is over config's table as it stands.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong import config, kinematics  # noqa: E402
from sim_twin import spec  # noqa: E402

OUT = Path(__file__).resolve().parent / "assets" / spec.POOL_FILE      # hover_pool_touched.npz under SIMTWIN_MAT=touched
TOUCHED_MARGIN_M = 0.020       # under the touched mat, training targets stay this near the touched region: past it the
                               # plane is extrapolated (a 0.18 slope against config's: 31 mm at x 0.28)
HOVER_CLEARANCE_M = 0.040       # v13's hover (data/policies.json): commanded at 45 mm, settled until it measures 40
HOVER_ERROR_M = 0.006
LIFT_CHECK_M = 0.070            # the success rule lifts the tip 60 mm; the pose 70 mm up must be reachable too
X_RANGE, Y_RANGE, R_RANGE = (0.10, 0.28), (-0.27, 0.25), (0.125, 0.275)
ROLL_RANGE_DEG = (-150.0, 155.0)    # the hover's own roll; the tile's turn adds to it (mdp keeps the sum inside +-165)
LOW_CLEARANCE_M = 0.010        # the true tip over the grasp point: the bench's 0-5 mm by FK of readings (mdp.py)
LOW_ERROR_M = 0.0025
PLANE_M = 0.005                # the bench's table plane, +- this in the base frame (training rows)
MID_CLEARANCE_M = 0.025        # a start between: the jaws' bottoms (7-9 mm under the tip) clear the tile tops (15 mm)
GRIP_POINT_TOOL = np.array(json.loads((Path(__file__).resolve().parents[1] / "assets" / "jaw_centre.json").read_text())
                           ["centre_tool_m"])
COLUMNS = ["x", "y", "ex", "ey", "ez", *config.ARM_JOINTS, *(f"low_{j}" for j in config.ARM_JOINTS),
           *(f"mid_{j}" for j in config.ARM_JOINTS), "plane"]


def low_pose(x, y, roll, rng, clearance=LOW_CLEARANCE_M):
    """The arm's true joints with the jaws' centre over (x, y) within LOW_ERROR_M and the tip `clearance` (+-2 mm)
    over the grasp point, the wrist at `roll`; None if there's none."""
    want = np.array([x, y]) + rng.uniform(-LOW_ERROR_M, LOW_ERROR_M, 2)
    height = clearance + rng.uniform(-0.002, 0.002)
    aim, q = want.copy(), None
    for _ in range(5):
        q, _ = kinematics.hover_command(float(aim[0]), float(aim[1]), height, 0.0)
        if q is None:
            return None
        q = {**q, "wrist_roll": roll}
        p, R = kinematics.forward(q)
        aim = aim + (want - (p + R @ GRIP_POINT_TOOL)[:2])
    p, R = kinematics.forward(q)
    if np.hypot(*(want - (p + R @ GRIP_POINT_TOOL)[:2])) > 0.0005:
        return None
    return [q[j] for j in config.ARM_JOINTS]


def mat_rise(x, y):
    """How far the twin's mat (spec.MAT_PLANE) sits over config's table at base (x, y): 0 unless SIMTWIN_MAT=touched."""
    return spec.mat_z(x, y) - config.table_z(x, y)


def solve(row, low=True):
    """One start (x, y, ex, ey, ez, plane) -> the row with its hover and low joints, or None if the arm can't hover,
    close or lift. The hover is over config's table raised by `plane`, as the bench's (hover_command's offset is over
    config's); the low and mid poses are true heights over the mat (mat_rise), raised by `plane` too."""
    x, y, ex, ey, ez, plane = row
    hover, _ = kinematics.hover_command(x + ex, y + ey, HOVER_CLEARANCE_M + ez + plane, 0.0)
    if hover is None or not ROLL_RANGE_DEG[0] <= hover["wrist_roll"] <= ROLL_RANGE_DEG[1]:
        return None
    for offset in (0.0, LIFT_CHECK_M):
        if kinematics.hover_command(x, y, offset + plane, 0.0)[0] is None:
            return None
    rng = np.random.default_rng(int(abs(x * 1e9 + y * 1e5)) % 2**32)
    rise = mat_rise(x, y)
    rest = low_pose(x, y, hover["wrist_roll"], rng, LOW_CLEARANCE_M + plane + rise) if low else None
    mid = low_pose(x, y, hover["wrist_roll"], rng, MID_CLEARANCE_M + plane + rise) if low else None
    return [x, y, ex, ey, ez, *(hover[j] for j in config.ARM_JOINTS), *(rest or [np.nan] * 5), *(mid or [np.nan] * 5),
            plane]


def solve_eval(row):
    return solve(row, low=False)


def draws(n, rng):
    x, y = rng.uniform(*X_RANGE, n), rng.uniform(*Y_RANGE, n)
    keep = (np.hypot(x, y) >= R_RANGE[0]) & (np.hypot(x, y) <= R_RANGE[1])
    err = rng.uniform(-HOVER_ERROR_M, HOVER_ERROR_M, (n, 3))
    plane = rng.uniform(-PLANE_M, PLANE_M, n)
    if spec.MAT_SOURCE == "touched":
        region = json.loads(spec.TOUCHED_TABLE.read_text())["region_base_m"]
        (x0, x1), (y0, y1) = region["x"], region["y"]
        keep &= (x >= x0 - TOUCHED_MARGIN_M) & (x <= x1 + TOUCHED_MARGIN_M) \
            & (y >= y0 - TOUCHED_MARGIN_M) & (y <= y1 + TOUCHED_MARGIN_M)
    return np.column_stack([x, y, err, plane])[keep]


def eval_draws(per_spot, rng):
    rows = []
    for s in spec.spots():
        err = rng.uniform(-HOVER_ERROR_M, HOVER_ERROR_M, (per_spot, 3))
        rows.append(np.column_stack([np.tile(s["base_xy"], (per_spot, 1)), err, np.zeros(per_spot)]))
    return np.concatenate(rows)


def build(n_train, per_spot, workers):
    with Pool(workers) as pool:
        train = [r for r in pool.map(solve, draws(n_train, np.random.default_rng(0)), chunksize=256) if r is not None]
        ev = pool.map(solve_eval, eval_draws(per_spot, np.random.default_rng(1)), chunksize=64)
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
    print(f"{np.isfinite(train[:, 10]).sum()} with a low pose, {np.isfinite(train[:, 15]).sum()} with a mid one")
    print(f"{len(train)} training starts (x {train[:, 0].min():.3f}-{train[:, 0].max():.3f}, "
          f"y {train[:, 1].min():.3f}-{train[:, 1].max():.3f}), {len(ev)} evaluation starts -> {OUT}")


if __name__ == "__main__":
    main()
