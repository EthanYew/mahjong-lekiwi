"""Check the arm's joint zeros: a printed marker on the gripper, watched by the RealSense while the arm hovers at spread-out
poses, then a fit of which joint offsets explain what it saw. About 6 minutes on the arm.

    python scripts/joint_check.py --make-marker marker.png     # print it, then measure the black square with a ruler
    python scripts/joint_check.py --marker-mm 30               # the run: 36 poses, fitted at the end
    python scripts/joint_check.py --analyze sessions/<time>_jointcheck     # fit a saved run again, no hardware
    python scripts/joint_check.py --sim                        # simulated arm and camera

Before the run: take every tile and ruler off the mat in front of the arm, and every other print of the marker out of the
RealSense's view (one on the desk was read in place of the gripper's, 2026-12-03). Print the marker (ArUco 4X4_50, id 7) so
its black square is about 30mm, keep the white border round it, and mount it on a stiff flag fixed to the fixed jaw: with
the jaws pointing straight down, as at a hover, the flag sticks out AWAY from the arm, about 10cm, level, marker face up.
The RealSense looks down from behind the arm, so the jaws' own faces are edge-on or turned away from it, and a flag that
points back toward the arm puts the marker under the wrist, which hides a corner (2026-12-03: 5 of 34 poses read). Not
on the moving jaw, and it mustn't flex or shift during the run. The RealSense must not move either.

The run: rest, then 36 hovers (3 distances x 4 across x 3 heights of 40, 90 and 140mm above the grasp point, the wrist
roll turned -45, 0 or +45 deg), each the usual measured hover settled from above. At each the marker's corners are read
from a few RealSense frames, and the joints as measured. It stops if none of the first 5 poses sees the marker. Ends at
rest.

The fit (mahjong/joint_check.py) leaves the marker's place on the gripper and the RealSense's pose free, and compares the
arm model as it is with shoulder lift, elbow and wrist flex offsets: the servo calibration's, the wrist camera fit's, and
free ones, each also scored on poses held out of it. Pan and roll offsets can't be seen this way. It changes nothing: the
bench keeps its arm model and calibration.

Saved to sessions/<time>_jointcheck/: realsense/NNN.jpg, an event per pose (`joint_pose`) and the result (`joint_fit`).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from mahjong import config, hardware, joint_check
from mahjong.session import Session, read_events
from wrist_capture import roll_to

XS_M = (0.17, 0.215, 0.26)
YS_M = (-0.13, -0.055, 0.02, 0.095)
CLEARANCES_M = (0.040, 0.090, 0.140)
ROLLS_DEG = (-45.0, 0.0, 45.0)      # a wide turn is what tells a wrist flex offset from the marker's place on the gripper
FLUSH_FRAMES = 10               # RealSense frames queued during the move
FRAMES = 5
MIN_SEEN = 3                    # of FRAMES, for a pose to count
GIVE_UP_AFTER = 5               # poses without one sighting before the run stops
STILL_S = 0.7
STILL_MARKER_PX = 8             # the first sightings this close together, across poses: a marker lying in view, not on the arm


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--marker-mm", type=float, default=None, help="the printed black square's side, measured with a ruler")
    p.add_argument("--marker-id", type=int, default=joint_check.MARKER_ID, help="its id in ArUco's 4X4_50 (default 7)")
    p.add_argument("--poses", type=int, default=36, help="poses to try, at most 36 (default 36)")
    p.add_argument("--make-marker", type=Path, metavar="PNG", help="write the marker to print, and stop")
    p.add_argument("--analyze", type=Path, metavar="SESSION", help="fit a saved run again, and stop")
    p.add_argument("--sim", action="store_true", help="simulated arm and camera, with the calibration's offsets built in")
    return p.parse_args(argv)


def plan_poses(n):
    """(x, y, clearance, roll) for n of the 36: across the mat in a serpentine at each height, the roll cycled so that each
    height and distance meet every roll. A shorter run takes poses spread over the whole list."""
    poses = []
    for h, clearance in enumerate(CLEARANCES_M):
        for i, x in enumerate(XS_M):
            row = YS_M if (i + h) % 2 == 0 else YS_M[::-1]
            for y in row:
                poses.append((x, y, clearance, ROLLS_DEG[(YS_M.index(y) + i + h) % len(ROLLS_DEG)]))
    if n >= len(poses):
        return poses
    return [poses[int(k)] for k in np.linspace(0, len(poses) - 1, n).round()]


def look(realsense, marker_id):
    """(the marker's corners as the median over FRAMES, or None; one frame to save; frames that saw it)."""
    for _ in range(FLUSH_FRAMES):
        realsense.snapshot()
    seen, frame = [], None
    for _ in range(FRAMES):
        frame = realsense.snapshot()
        try:
            corners = joint_check.detect(frame, marker_id)
        except joint_check.SeveralMarkers as error:
            raise joint_check.SeveralMarkers(f"{error}. Take every other print of it out of the RealSense's view.") from None
        if corners is not None:
            seen.append(corners)
    return (np.median(seen, axis=0) if len(seen) >= MIN_SEEN else None), frame, len(seen)


def capture(arm, realsense, session, poses, marker_id, samples=None):
    """Hover at each pose and read the marker. Returns the samples that saw it. Pass `samples` to keep what was read
    when the run is cut short (Ctrl-C, a second marker coming into view at pose 30 of 36): they are appended as read."""
    samples = [] if samples is None else samples
    extra = config.HOVER_OFFSET_M - config.HOVER_CLEARANCE_M
    (session.dir / "realsense").mkdir(exist_ok=True)
    for n, (x, y, clearance, roll) in enumerate(poses, 1):
        arm.lift()
        result = arm.hover(x, y, clearance + extra, clearance, config.HOVER_GRIPPER, log=lambda *_: None)
        if result is None:
            print(f"  pose {n}: out of reach, skipped")
            session.event("joint_pose", n=n, skipped="unreachable", hover_xy=[x, y], target_clearance_m=clearance)
            continue
        recoveries = getattr(arm, "recoveries", 0)
        applied = roll_to(arm, roll)
        arm.sleep(STILL_S)
        corners, frame, count = look(realsense, marker_id)
        measured = arm.measured()
        if getattr(arm, "recoveries", 0) != recoveries:     # nothing measured counts across a lost arm (motion.md)
            print(f"  pose {n}: the arm stopped answering during it, skipped")
            session.event("joint_pose", n=n, skipped="arm_lost", hover_xy=[x, y], target_clearance_m=clearance)
            continue
        name = f"realsense/{n:03d}.jpg"
        cv2.imwrite(str(session.dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        session.event("joint_pose", n=n, found=corners is not None, frames_seen=count, file=name, hover_xy=[x, y],
                      clearance_m=result["clearance_m"], target_clearance_m=clearance, roll_offset_deg=applied,
                      commanded=arm.commanded(), measured=measured, corners=None if corners is None else corners.tolist())
        print(f"  pose {n}/{len(poses)}: marker {'seen' if corners is not None else 'not seen'} "
              f"(height {clearance * 1000:.0f}mm, roll {applied:+.0f}deg)")
        if corners is not None:
            samples.append({"q": measured, "corners": corners})
            centres = np.array([s["corners"].mean(axis=0) for s in samples])
            if len(samples) == GIVE_UP_AFTER and np.ptp(centres, axis=0).max() < STILL_MARKER_PX:
                print(f"The marker sat at the same pixels ({centres[0][0]:.0f}, {centres[0][1]:.0f}) at {len(samples)} different "
                      f"poses, so it isn't the one on the gripper: take any other print out of view. Stopping. "
                      f"Look at {session.dir / name}.")
                session.event("joint_check_stopped", reason="marker_still", pixel=centres[0].tolist())
                samples.clear()         # they are a print lying in view, not the gripper's marker
                return samples
        elif n >= GIVE_UP_AFTER and not samples:
            print(f"No marker in any of the first {n} poses, so stopping. Look at {session.dir / name}: stick it where the "
                  "RealSense sees it at a hover, flat, with its white border.")
            break
    return samples


def load(folder):
    """(samples, intrinsics, T_cam_to_base, marker side m) of a saved run."""
    events = read_events(Path(folder))
    start = next((e for e in events if e["type"] == "joint_check_start"), None)
    if start is None:
        sys.exit(f"{folder} has no joint_check_start event: not a joint_check run.")
    samples = [{"q": e["measured"], "corners": np.array(e["corners"], float)}
               for e in events if e["type"] == "joint_pose" and e.get("corners")]
    return samples, start["intrinsics"], np.array(start["T_cam_to_base"]), start["marker_m"]


def make_marker(path, marker_id):
    if not cv2.imwrite(str(path), joint_check.marker_image(marker_id)):
        sys.exit(f"couldn't write {path}")
    print(f"Wrote {path}. Print it so the BLACK square is about 30mm (the whole picture then about 42mm), keep the white "
          "border, measure the black square's side with a ruler and pass it as --marker-mm.")


def main(argv=None, ask=input):
    args = parse_args(argv)
    if args.make_marker:
        return make_marker(args.make_marker, args.marker_id)
    if args.analyze:
        return joint_check.analyse(*load(args.analyze))
    if args.marker_mm is None and not args.sim:
        sys.exit("Give --marker-mm: the printed black square's side, measured with a ruler (--make-marker writes the print).")
    side = (args.marker_mm or joint_check.MARKER_M * 1000) / 1000
    if not 0.015 <= side <= 0.080:
        sys.exit(f"--marker-mm {side * 1000:g} isn't a marker that fits on the gripper (15-80).")
    if not 1 <= args.poses <= 36:
        sys.exit("--poses must be from 1 to 36.")
    if args.sim:
        from mahjong import sim
        devices = sim.connect(tiles=[])
        arm = devices["arm"]
        realsense = joint_check.SimMarkerView(arm, marker_id=args.marker_id, side_m=side)
    else:
        devices = hardware.connect(["arm", "realsense"])
        arm, realsense = devices["arm"], devices["realsense"]
    session = Session("jointcheck", ask_setup=not args.sim, sim=args.sim)
    session.event("joint_check_start", marker_m=side, marker_id=args.marker_id, poses=args.poses,
                  intrinsics=realsense.intrinsics, T_cam_to_base=realsense.T_cam_to_base.tolist())
    if arm.at_connect:
        session.event("connect", **arm.at_connect)
    samples = []
    try:
        if not args.sim:
            ask("Mat clear of tiles and rulers in front of the arm, marker stuck on the gripper facing the RealSense: "
                "press Enter. ")
        arm.rest()
        capture(arm, realsense, session, plan_poses(args.poses), args.marker_id, samples)
    except KeyboardInterrupt:
        print(f"Interrupted, with {len(samples)} poses read.")
    except joint_check.SeveralMarkers as error:
        print(f"Stopping: {error} ({len(samples)} poses read before it.)")
        session.event("joint_check_stopped", reason="several_markers", detail=str(error))
    finally:
        try:                    # the shared shutdown: a rest that fails asks before the motors go off, and still frees the camera
            hardware.shut_down(
                arm.rest if args.sim else lambda: hardware.put_arm_away(arm),
                lambda: session.event("joint_check_done", seen=len(samples)),
                *([] if args.sim else [realsense.close]))
        except BaseException:   # no fit after a failed close: end the session and say so
            session.close()
            raise
    try:                        # after the arm is put away: the fit takes a minute or so
        print("Fitting (about a minute)...")
        result = joint_check.analyse(samples, realsense.intrinsics, realsense.T_cam_to_base, side)
        if result:
            session.event("joint_fit", **result)
    finally:
        session.close()
    return session.dir


if __name__ == "__main__":
    main()
