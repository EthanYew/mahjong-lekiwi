"""After the arm is moved on its base: the new camera-to-arm transform from two joint_check.py runs, one from before the
move and one from after, and the tile spots moved to match, as new layouts. No hardware, no arm.

    python scripts/remount_shift.py OLD_SESSION NEW_SESSION --forward-mm -30 --suffix=-mid           # report only
    python scripts/remount_shift.py OLD_SESSION NEW_SESSION --forward-mm -30 --suffix=-mid --apply   # write it

OLD_SESSION and NEW_SESSION are sessions/<time>_jointcheck folders. The marker may be mounted differently in each (each
fit finds its place), and the RealSense may have been moved too. --forward-mm is how far the arm moved toward the tiles
on its plate, by ruler (negative: back): it moves only the spots, never the camera transform, so 2mm there is harmless.

Both runs are fitted on the poses both saw, with one set of joint offsets (the old run's fitted ones), and the new
transform is stored @ inverse(old fit) @ new fit: only the change between the runs is used, so the arm model's own
errors cancel. --apply writes assets/T_cam_to_base.npy, and each layout's moved spots to data/layouts.json with --suffix in
place of the last move's (even-hand14-fwd -> even-hand14-mid; refused if that name is taken): the ones moved from stay, since old
recordings are matched against them. Then set markers.MOVED_SUFFIX to it, which the scripts' defaults and status.py read. The new transform
sets the hover and return corrections and the drop zone aside, so run collect_corrections.py before saving a new setup
reference. The table plane (config.TABLE_Z0) is not changed: the
report says what to check.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.spatial.transform import Rotation

from mahjong import config, joint_check, kinematics, layout, markers, wall_test
from mahjong.hover_correction import HoverCorrection
from mahjong.session import is_sim, read_events

MAX_FIT_PX = 2.0          # 2026-12-03's run fitted to under 1px: past this the marker flexed or something moved mid-run
MAX_DISAGREE_MM = 5.0     # between the two arm models' answers
LAYOUTS = ",".join(name + markers.MOVED_SUFFIX for name in (markers.ZONE_TEST_LAYOUT, markers.PLAY_LAYOUT, wall_test.LAYOUT, wall_test.ALONE))  # on the mat now


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("old", type=Path, help="joint_check session from before the move")
    p.add_argument("new", type=Path, help="joint_check session from after it")
    p.add_argument("--forward-mm", type=float, required=True, help="how far the arm moved toward the tiles, by ruler")
    p.add_argument("--layouts", default=LAYOUTS, help=f"layouts whose spots move with it (default {LAYOUTS})")
    p.add_argument("--suffix", required=True, help="names the new position in each moved copy, in place of "
                   f"{markers.MOVED_SUFFIX}: --suffix=-mid (with the =, for its dash)")
    p.add_argument("--apply", action="store_true", help="write the transform and the spots")
    return p.parse_args(argv)


def load_run(folder):
    """(joint_check_start event, {pose: sample}) of a real arm's saved run. A pose is its hover target and height, not
    its number: --poses changes which hover a number names."""
    if is_sim(folder):
        sys.exit(f"{folder} is a --sim run: its pixels are made up.")
    events = read_events(folder)
    start = next((e for e in events if e["type"] == "joint_check_start"), None)
    if start is None:
        sys.exit(f"{folder} has no joint_check_start event: not a joint_check run.")
    return start, {(*e["hover_xy"], e["target_clearance_m"]): {"q": e["measured"], "corners": np.array(e["corners"], float)}
                   for e in events if e["type"] == "joint_pose" and e.get("corners")}


def fitted_camera(fit, offsets):
    """(camera-to-base, median error px) of one run with the joint offsets held."""
    x = fit.solve(offsets).x
    return fit._unpack(x, offsets)[1], float(np.median(fit.errors_px(x, offsets, fit.samples)))


def change(old, new):
    """The new transform from two runs: {"T", "T_plain", "px": (old, new), "poses", "stored"}."""
    (old_start, old_seen), (new_start, new_seen) = old, new
    common = sorted(set(old_seen) & set(new_seen))
    if len(common) < joint_check.MIN_POSES:
        sys.exit(f"Only {len(common)} poses saw the marker in both runs: at least {joint_check.MIN_POSES} are needed. "
                 "Move the marker so the RealSense sees it at more poses, and run joint_check.py again.")
    stored = np.array(old_start["T_cam_to_base"])
    fits = [joint_check.Fit([seen[n] for n in common], start["intrinsics"], stored, start["marker_m"])
            for start, seen in ((old_start, old_seen), (new_start, new_seen))]
    offsets = fits[0]._unpack(fits[0].solve(None).x, None)[3]
    out = {"poses": len(common), "stored": stored}
    for key, held in (("T", offsets), ("T_plain", joint_check.MODELS["plain"])):
        (before, before_px), (after, after_px) = (fitted_camera(f, held) for f in fits)
        out[key] = stored @ np.linalg.inv(before) @ after
        if key == "T":
            out["px"] = (before_px, after_px)
    return out


def table_reading(xy, intrinsics, stored, T):
    """Where the camera pixel that the stored transform calls `xy` (a tile's face) comes out through T."""
    pixel = layout.table_to_pixel(np.array([[*xy, layout.face_z(*xy)]]), intrinsics, stored)
    return layout.pixel_to_table(pixel, intrinsics, T)[0][:2]


def shifted(xy, forward_m):
    """A place that stayed put while the arm moved forward_m toward it, in the arm's new frame."""
    return [xy[0] - forward_m, xy[1]]


def stretch(xy):
    """(reach from the pan axis in mm, the jaws' tilt at the hover in degrees or None if out of reach)."""
    pan = kinematics.joint_frame("shoulder_pan", 0.0)[:2, 3]
    command, tilt = kinematics.hover_command(*xy, config.HOVER_OFFSET_M, config.HOVER_GRIPPER)
    return math.dist(xy, pan) * 1000, None if command is None else tilt


def crowded(spot, stations):
    """The wall station a spot's tile would lie on, or None."""
    return next((w["id"] for w in stations if math.dist(spot, w["xy"]) < config.TILE_FACE_M[0]), None)


def main(argv=None):
    args = parse_args(argv)
    old, new = load_run(args.old), load_run(args.new)
    same = args.old.resolve() == args.new.resolve()
    if same and args.apply:                 # the transform wouldn't change, and the spots would move again on every repeat
        sys.exit("Not applied: OLD_SESSION and NEW_SESSION are the same run.")
    if new[0]["time"] <= old[0]["time"] and not same:
        sys.exit("The runs are the wrong way round: OLD_SESSION (before the move) comes first.")
    layouts = layout.load_layouts()
    names = list(dict.fromkeys(n for n in args.layouts.split(",") if n))     # named twice would move twice
    missing = [n for n in names if n not in layouts]
    if missing or not names:
        sys.exit(f"no layout {missing} in {config.LAYOUTS}")
    if not args.suffix:
        sys.exit("--suffix can't be empty: the original layouts are kept.")
    moved = {name: name.removesuffix(markers.MOVED_SUFFIX) + args.suffix for name in names}
    if len(set(moved.values())) < len(names):
        sys.exit(f"--layouts names one layout at two positions: both would be saved as {', '.join(sorted(set(moved.values())))}")
    result = change(old, new)
    stored, T, forward = result["stored"], result["T"], args.forward_mm / 1000
    spots = layouts[names[0]]["spots"]
    intrinsics = old[0]["intrinsics"]

    reads, plain = (np.array([table_reading(s["xy"], intrinsics, stored, through) - s["xy"] for s in spots]) * 1000
                    for through in (T, result["T_plain"]))
    disagree = float(np.linalg.norm(reads - plain, axis=1).max())
    turn = Rotation.from_matrix(T[:3, :3] @ stored[:3, :3].T).magnitude()
    print(f"{result['poses']} poses seen in both runs; fit error {result['px'][0]:.2f}px old, {result['px'][1]:.2f}px new.")
    print(f"The same camera pixel now reads, over {len(spots)} spots: x {np.median(reads[:, 0]):+.1f}mm "
          f"({reads[:, 0].min():+.1f} to {reads[:, 0].max():+.1f}), y {np.median(reads[:, 1]):+.1f}mm "
          f"({reads[:, 1].min():+.1f} to {reads[:, 1].max():+.1f}); transform turned {math.degrees(turn):.2f} deg.")
    beyond = np.median(reads, axis=0) - [-args.forward_mm, 0.0]
    print(f"The arm's move alone ({args.forward_mm:+.0f}mm forward) would read x {-args.forward_mm:+.0f}, y +0; the other "
          f"x {beyond[0]:+.1f}, y {beyond[1]:+.1f}mm is the RealSense or the base having moved, a twist, or the ruler.")
    print(f"The plain arm model's answer differs by up to {disagree:.1f}mm.")

    correction = HoverCorrection.load()
    stations = [] if wall_test.MOVED_LAYOUT in names else layouts.get(wall_test.MOVED_LAYOUT, {}).get("spots", [])     # left where it is
    unreachable, on_a_station = [], []
    print(f"\nAt the hover target, old -> new:\n{'spot':20}{'reach mm':>16}{'jaw tilt deg':>16}")
    for name in names:
        for spot in layouts[name]["spots"]:
            label = f"{name} {spot['id']}"
            target = correction.apply(*spot["xy"], log=lambda *_: None)
            (r0, t0), (r1, t1) = stretch(target), stretch(shifted(target, forward))
            tilt = " -> ".join("none" if t is None else f"{t:+d}" for t in (t0, t1))
            print(f"{label:20}{f'{r0:.0f} -> {r1:.0f}':>16}{tilt:>16}" + ("   OUT OF REACH" if t1 is None else ""))
            if t1 is None:
                unreachable.append(label)
            station = crowded(shifted(spot["xy"], forward), stations)
            if station:
                on_a_station.append(f"{label} on {station}")
    print(f"Every existing layout keeps its arm coordinates, so it lies elsewhere on the mat now; --apply adds "
          f"{', '.join(moved.values())}.")
    print(f"\nTable: config.TABLE_Z0 ({config.TABLE_Z0}) is not changed. Don't shift it by the plane's x slope times the "
          "move: that slope is mostly the arm model's own error (about 3.5mm lower for 2026-12-10's 110mm move). Touch the "
          "mat to check it.")

    problems = [f"the {name} run's fit error is {px:.1f}px (over {MAX_FIT_PX})"
                for name, px in zip(("old", "new"), result["px"]) if px > MAX_FIT_PX]
    if disagree > MAX_DISAGREE_MM:
        problems.append(f"the two arm models disagree by {disagree:.1f}mm (over {MAX_DISAGREE_MM:.0f})")
    if unreachable:
        problems.append(f"out of reach after the move: {', '.join(unreachable)}")
    if on_a_station:
        problems.append(f"a moved spot would lie on a wall station: {', '.join(on_a_station)}")
    for problem in problems:
        print(f"WARNING: {problem}.")
    if not args.apply:
        print("Nothing written (add --apply).")
        return result
    if problems:
        sys.exit("Not applied: see the warnings above.")
    if not np.allclose(np.load(config.T_CAM_TO_BASE), stored):
        sys.exit(f"Not applied: {config.T_CAM_TO_BASE} isn't the transform the old run was made with (already applied?).")
    taken = [n for n in moved.values() if n in layouts]
    if taken:               # a move before this one's: recordings are matched against them, as against the originals
        sys.exit(f"Not applied: {', '.join(taken)} already in {config.LAYOUTS}, from an earlier move, and would be written over. "
                 "Give this position a --suffix of its own.")
    np.save(config.T_CAM_TO_BASE, T)
    for name in names:
        layout.save(moved[name], [{**s, "xy": shifted(s["xy"], forward)} for s in layouts[name]["spots"]],
                    note=f"{name} with its spots {abs(args.forward_mm):.0f}mm {'closer to' if forward > 0 else 'further from'} the arm, after the arm was moved on its "
                         f"base ({args.new.name})")
    print(f"Wrote {config.T_CAM_TO_BASE} and the layouts {', '.join(moved.values())}. Next: set markers.MOVED_SUFFIX to {args.suffix}, then collect_corrections.py, then "
          "setup_check.py --save-reference (it stores the correction it hovers with). Before the arm is moved again, run "
          "joint_check.py once: that is the next move's OLD_SESSION.")
    return result


if __name__ == "__main__":
    main()
