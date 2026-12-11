"""Photograph the gripper's jaws from the wrist camera at every opening, over several backgrounds, so the sim twin's camera can
be fitted to them (sim_twin/README.md, "Wrist camera"). The arm holds one hover; only the gripper moves.

    python scripts/jaw_sweep.py                            # 4 backgrounds, the gripper stepped 20, 16, 12, 8, 4, 0
    python scripts/jaw_sweep.py --backgrounds 3 --openings 20,14,8,0
    python scripts/jaw_sweep.py --sim                      # simulated arm and camera, no hardware

Why: the camera rides the gripper, so the jaws sit at the same pixels in every frame at a given opening, whatever is under them. The
steady pixels across several backgrounds are the jaws alone (`sim_twin/jaw_layer.py`'s median), which bench frames can't give: a
tile sits between the jaws on a close, and the one session with many empty closes had torn camera frames. Nothing here touches the mat.

A run: the arm rests and asks you to lay a background (nothing but the sheet under the jaws: no tile, no hand, the lighting as the
bench has it and unchanged between backgrounds). Then it lifts, hovers at the bench's 40mm over the place it names, and for each
opening commands the gripper there, waits for the jaws to stop, and saves the wrist frame with the measured joints. It rests before
each new background. The jaws shut on nothing at the last opening, which the bench does on every empty close.

Saved to sessions/<time>_jawsweep/frames/bg<k>_g<opening>_f<j>.jpg, with a `jaw_frame` event for each (background, its label, the
commanded and measured gripper, the measured joints, how far the other joints drifted during the sweep).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2

from mahjong import config, hardware, perception
from mahjong.camera import grab_frames
from mahjong.session import Session

import grid_capture      # the bench's hover and the middle of the tile rows

LABELS = ("the mat as it is", "a black sheet", "a white sheet", "a patterned cloth or paper", "something coloured", "a grey sheet")
DEFAULT_XY = grid_capture.STATIONS[1][1]        # the middle of even-hand14's rows, in reach
LEAD_M = grid_capture.BENCH_LEAD_M          # the camera looks ahead of the jaws: the background goes this far beyond them
STOP_DEG = 0.3                              # the gripper reading changing less than this between polls: the jaws have stopped
POLL_S = 0.1
POLLS = 15
DRIFT_WARN_DEG = 2.0                        # the other joints moved this far during a sweep: the jaws' pixels won't be steady


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--backgrounds", type=int, default=4, help="backgrounds to sweep over, a person laying each (default 4)")
    p.add_argument("--openings", default="20,16,12,8,4,0", help="gripper openings, 0-100, in the order they're commanded (default 20,16,12,8,4,0)")
    p.add_argument("--frames", type=int, default=2, help="wrist frames saved at each opening (default 2)")
    p.add_argument("--xy", default=None, metavar="X,Y", help="where the jaws hover, base frame, m (default: the middle of the tile rows)")
    p.add_argument("--sim", action="store_true", help="simulated arm and camera")
    return p.parse_args(argv)


def parse_openings(text):
    """The openings as floats, or SystemExit for a value outside 0-100 or an empty list (before any hardware connects)."""
    try:
        values = [float(v) for v in text.split(",") if v.strip()]
    except ValueError:
        sys.exit(f"--openings wants numbers separated by commas, got {text!r}")
    if not values or not all(0 <= v <= 100 for v in values):
        sys.exit("--openings wants one or more gripper values between 0 and 100")
    return values


def settle_gripper(arm):
    """Wait for the jaws to stop (the reading steady within STOP_DEG), at most POLLS polls. Returns the measured reading."""
    last = arm.measured()["gripper"]
    for _ in range(POLLS):
        arm.sleep(POLL_S)
        now = arm.measured()["gripper"]
        if abs(now - last) < STOP_DEG:
            return now
        last = now
    return last


def drift(first, now):
    """The largest move of any joint but the gripper between two measured poses, degrees."""
    return max(abs(now[j] - first[j]) for j in config.ARM_JOINTS)


def sweep(arm, camera, session, folder, k, label, xy, openings, n_frames):
    """One background: lift, hover over xy at the bench's 40mm, then every opening in turn with its frames saved.
    Returns (frames saved, the camera: reopened if it was lost); None for the frames if the hover was out of reach."""
    extra, _ = grid_capture.bench_hover()
    clearance = grid_capture.BENCH_CLEARANCES_M[0]
    arm.lift()
    if arm.hover(xy[0], xy[1], clearance + extra, clearance, openings[0], log=lambda *_: None) is None:
        print(f"  background {k}: the hover at ({xy[0] * 1000:.0f}, {xy[1] * 1000:.0f}) mm is out of reach")
        session.event("jaw_sweep_unreachable", background=k, hover_xy=list(xy))
        return None, camera
    settle_gripper(arm)
    anchor = arm.measured()
    saved = 0
    for value in openings:
        arm.set_gripper(value)
        reading = settle_gripper(arm)
        frames = grab_frames(camera, n_frames)
        if not frames:
            camera = hardware.reopen_wrist_camera(camera)
            session.event("wrist_camera_reopened", background=k, opening=value)
            frames = grab_frames(camera, n_frames)
        measured = arm.measured()
        moved = drift(anchor, measured)
        if moved > DRIFT_WARN_DEG:
            print(f"  background {k}, opening {value:g}: the arm drifted {moved:.1f} deg from the hover")
        for j, frame in enumerate(frames):
            name = f"frames/bg{k}_g{value:04.1f}_f{j}.jpg"
            (folder / name).parent.mkdir(exist_ok=True)
            cv2.imwrite(str(folder / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            session.event("jaw_frame", background=k, label=label, opening_command=value, opening_measured=reading,
                          file=name, measured=measured, drift_deg=moved)
            saved += 1
        print(f"  background {k}: opening {value:g} read {reading:.1f}, {len(frames)} frame(s)")
    return saved, camera


def main(argv=None, ask=input):
    args = parse_args(argv)
    openings = parse_openings(args.openings)
    if args.backgrounds < 1 or args.frames < 1:
        sys.exit("--backgrounds and --frames must be at least 1")
    try:                                                # a malformed value stops before the arm moves
        xy = tuple(float(v) for v in args.xy.split(",")) if args.xy else DEFAULT_XY
    except ValueError:
        sys.exit("--xy wants X,Y")
    if len(xy) != 2:
        sys.exit("--xy wants X,Y")
    if args.sim:
        from mahjong import sim
        devices = sim.connect()
    else:
        devices = hardware.connect(["arm", "wrist_camera"])
    arm, camera = devices["arm"], devices["wrist_camera"]
    session = Session("jawsweep", ask_setup=not args.sim, sim=args.sim)
    session.event("jaw_sweep_start", backgrounds=args.backgrounds, openings=openings, frames=args.frames, hover_xy=list(xy))
    if arm.at_connect:
        session.event("connect", **arm.at_connect)
    total = done = 0
    try:
        for k in range(1, args.backgrounds + 1):
            label = LABELS[(k - 1) % len(LABELS)]
            arm.rest()          # the person reaches in: the arm is out of the way
            if not args.sim:
                perception.drain_stdin()
                ask(f"Background {k} of {args.backgrounds}: lay {label}, flat, covering the mat from about "
                    f"{(xy[0] - 0.04) * 1000:.0f} to {(xy[0] + LEAD_M + 0.09) * 1000:.0f} mm out and {(xy[1] - 0.08) * 1000:.0f} to "
                    f"{(xy[1] + 0.08) * 1000:.0f} mm across, with no tile, hand or anything else under the jaws, then press Enter. ")
            saved, camera = sweep(arm, camera, session, session.dir, k, label, xy, openings, args.frames)
            if saved is None:
                break
            total += saved
            done += 1
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        hardware.shut_down(
            arm.rest if args.sim else lambda: hardware.put_arm_away(arm),
            lambda: session.event("jaw_sweep_done", backgrounds=done, frames=total),
            session.close,
            *([] if args.sim else [lambda: camera.release()]))
    print(f"{total} frame(s) over {done} background(s) in {session.dir}/frames")
    return session.dir


if __name__ == "__main__":
    main()
