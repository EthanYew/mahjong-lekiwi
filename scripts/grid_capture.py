"""Drive the arm over a checkerboard on the mat and photograph it from the wrist camera at many poses, so the wrist
camera's calibration (its lens and where it sits on the arm) can be checked against the RealSense's view of the same board.

    python scripts/grid_capture.py                         # find the board with the RealSense, then 24 poses over it
    python scripts/grid_capture.py --poses 36 --clearances-mm 60,80,100,120
    python scripts/grid_capture.py --grid-xy 0.17,-0.14    # the board's centre (base frame, m), no RealSense look
    python scripts/grid_capture.py --bench-poses --stations 3   # at the bench's own hover, the board moved along the rows
    python scripts/grid_capture.py --sim                   # simulated arm and cameras, no hardware

Lay the 10x7-square board flat on the mat (nothing else under the arm's path: no tiles near it) and don't move it, or the
RealSense, until the run ends. The arm rests, the RealSense finds the board's 54 inner corners and computes where they lie on the
mat (`grid_located` event). Then for every pose it lifts, hovers over the board (the usual measured hover, settled from above)
moved by an offset that spreads over a disc, at a height and with a wrist roll that cycle so every height meets every roll,
and saves the wrist frame if the whole board is in it. Poses are spread by a fixed rule, not drawn at random, so a run can't
come out short of variety. The jaws never touch anything: no height may be under the policies' 40mm above the grasp point (lower is refused). Not seen from a low pose is normal (the board is 80mm wide): those are listed and left out. The heights only decide how
much of the board the camera sees; the calibration doesn't depend on them.

--bench-poses hovers the way the bench does before ACT takes over: the default policy's hover (its height above the
clearance and its gripper opening) at 40mm and 50mm, no added roll, over a 35mm disc centred 45mm beyond the board (the wrist camera looks ahead of the jaws), so the board falls in view
from that low. The 2026-11-23 run's poses (60-120mm up, rolled, gripper 90) put bench tiles 20-30 degrees off in the
wrist frames (sim_twin/README.md), so the camera is measured here at the poses the sim twin must match. --stations N
repeats the run with the board moved along the tile rows (S1's end, the middle, S13's end), since the hover's wrist roll
changes along them: between stations the arm rests, the person moves the board and presses Enter, and the RealSense
finds it again.

Saved to sessions/<time>_gridcal/: frames/NNN.jpg (the board whole), frames_partial/NNN.jpg (it wasn't), and an event per pose
(`grid_pose`: commanded and measured joints, the hover, roll, whether found, the file). `grid_located` holds the RealSense's pixels
and the corners' base-frame positions. Ends at rest. If fewer than --min-found poses saw the board it says so and how to widen.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2

from mahjong import config, hardware, wrist_grid
from mahjong.camera import grab_frames
from mahjong.session import Session
from wrist_capture import roll_to

GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))
SIM_GRID_XY = (0.17, -0.14)
MIN_CLEARANCE_M = config.HOVER_CLEARANCE_M      # no hover lower than the policies' own
ROLL_STEPS = 3                  # rolls cycled: -roll, 0, +roll (coprime with the usual 4 heights, so all 12 pairs appear)
BENCH_CLEARANCES_M = (0.040, 0.050)
BENCH_JITTER_M = 0.035
# At 40-50mm the whole board was only in view with the hover 25-60mm beyond it in x (2026-12-03, 20261203_110954_gridcal:
# 9 of 72): the camera looks ahead of the jaws, which hide the frame's bottom. So the disc is centred this far beyond the board.
BENCH_LEAD_M = 0.045
FLUSH_FRAMES = 15               # RealSense frames dropped before a look, so a board moved meanwhile is seen where it is now
STATION_TOLERANCE_M = 0.06      # the board found further than this from its station: the person is asked again
STATION_TRIES = 3
# Where the board goes at each station (said to the person) and, in --sim, its centre (base frame): even-hand14's rows.
STATIONS = (("at S1's end of the tile rows, where S1-S4 go", (0.167, 0.105)),
            ("in the middle of the rows, where S5-S9 go", (0.167, -0.012)),
            ("at S13's end of the rows, where S11-S14 go", (0.167, -0.13)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--poses", type=int, default=24, help="poses to try (default 24; about 12 usually see the whole board)")
    p.add_argument("--clearances-mm", default="60,80,100,120", help="hover heights above the grasp point, cycled (default 60,80,100,120)")
    p.add_argument("--jitter-mm", type=float, default=30.0, help="the hover moves over a disc of this radius round the board (default 30)")
    p.add_argument("--roll-deg", type=float, default=25.0, help="wrist roll cycled through -x, 0, +x from the hover's (default 25)")
    p.add_argument("--frames", type=int, default=3, help="wrist frames tried at each pose, the first with the whole board is kept (default 3)")
    p.add_argument("--grid-xy", default=None, metavar="X,Y", help="the board's centre in the base frame, m (default: found by the RealSense)")
    p.add_argument("--min-found", type=int, default=15, help="poses that must see the board for the run to be enough (default 15)")
    p.add_argument("--bench-poses", action="store_true",
                   help="hover as the bench does: the default policy's hover at 40 and 50mm, no roll, a 35mm disc 45mm beyond the board "
                        "(replaces --clearances-mm, --roll-deg and --jitter-mm)")
    p.add_argument("--stations", type=int, default=1, choices=range(1, len(STATIONS) + 1),
                   help="board positions along the tile rows, a person moving the board between them (default 1)")
    p.add_argument("--sim", action="store_true", help="simulated arm and cameras")
    return p.parse_args(argv)


def plan_poses(n, jitter_m, clearances_m, roll_deg):
    """n poses as (dx, dy, clearance, roll offset): the first centred and unrolled; offsets on a golden-angle spiral over the
    disc (even coverage for any n), heights and rolls cycled so each height meets each roll."""
    poses = []
    for i in range(n):
        r, a = (0.0, 0.0) if i == 0 else (jitter_m * math.sqrt(i / max(n - 1, 1)), i * GOLDEN_ANGLE)
        roll = (-roll_deg, 0.0, roll_deg)[i % ROLL_STEPS] if i else 0.0
        poses.append((r * math.cos(a), r * math.sin(a), clearances_m[i % len(clearances_m)], roll))
    return poses


def bench_hover():
    """The default policy's hover as (height above the clearance, gripper opening): what the bench uses."""
    from mahjong import policy
    hover = {**config.DEFAULT_HOVER, **policy.spec()[1].get("hover", {})}
    return hover["offset_m"] - hover["clearance_m"], hover["gripper"]


def locate_grid(realsense, session, args, station=None):
    """The board's centre (x, y) on the mat: --grid-xy, or found in a RealSense frame (its corners are saved as the ground truth)."""
    where = station[0] if station else None
    if args.grid_xy and not station:
        x, y = (float(v) for v in args.grid_xy.split(","))
        session.event("grid_located", source="--grid-xy", centre_xy=[x, y])
        return x, y
    if args.sim:
        centre = station[1] if station else SIM_GRID_XY
        session.event("grid_located", source="sim", centre_xy=list(centre), station=where)
        return centre
    for _ in range(FLUSH_FRAMES):       # frames queued while nothing read them: the board where it was before it was moved
        image = realsense.snapshot()
    n = sum(1 for _ in session.dir.glob("realsense_*.jpg")) + 1
    cv2.imwrite(str(session.dir / f"realsense_{n}.jpg"), image)
    found = wrist_grid.locate_on_mat(image, realsense.intrinsics, realsense.T_cam_to_base)
    if found is None:
        return None
    pixels, points = found
    centre = points[:, :2].mean(axis=0)
    session.event("grid_located", source="realsense", centre_xy=[float(v) for v in centre], pixels=pixels.tolist(), station=where,
                  corners_base_xyz=points.tolist(), square_m=wrist_grid.SQUARE_M, grid_corners=list(wrist_grid.GRID_CORNERS),
                  file=f"realsense_{n}.jpg")
    return float(centre[0]), float(centre[1])


def drop_typed_ahead():
    """Throw away keys pressed before a prompt: on 2026-12-03 (20261203_112840_gridcal) an Enter typed during station 2's
    poses answered station 3's prompt 5s after it appeared, before the board was moved."""
    if sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


def place_board(realsense, session, args, k, stations, ask):
    """Ask for the board at station k and find it; ask again while the RealSense sees it far from that station.
    The board's centre, or None if it isn't found after STATION_TRIES."""
    station = stations[k]
    if not station:
        return locate_grid(realsense, session, args)
    prompt = f"Station {k + 1} of {len(stations)}: lay the board flat {station[0]}, no tiles near it, then press Enter. "
    for _ in range(STATION_TRIES):
        if not args.sim:
            drop_typed_ahead()
            ask(prompt)
        centre = locate_grid(realsense, session, args, station)
        if centre is None:
            prompt = "The RealSense can't see the whole board: lay it flat, clear of the arm and the rulers' shadows, then press Enter. "
            continue
        off = math.hypot(centre[0] - station[1][0], centre[1] - station[1][1])
        if off <= STATION_TOLERANCE_M:
            return centre
        print(f"The RealSense sees the board at ({centre[0] * 1000:.0f}, {centre[1] * 1000:.0f}) mm, {off * 1000:.0f}mm from "
              f"station {k + 1}'s place.")
        session.event("station_off", station=station[0], centre_xy=list(centre), off_m=off)
        prompt = f"Move the board {station[0]} (about {station[1][0] * 1000:.0f}, {station[1][1] * 1000:.0f} mm), then press Enter. "
    return None


def capture_pose(arm, camera, session, folder, n, pose, centre, n_frames, hover=None, station=None):
    """One pose: lift, hover, roll, photograph. Returns (found, the camera: reopened if it was lost); found is None if the pose was out of reach.
    hover: (height above the clearance, gripper opening), the usual hover's by default."""
    dx, dy, clearance, roll = pose
    hx, hy = centre[0] + dx, centre[1] + dy
    extra, gripper = hover or (config.HOVER_OFFSET_M - config.HOVER_CLEARANCE_M, config.HOVER_GRIPPER)
    arm.lift()
    result = arm.hover(hx, hy, clearance + extra, clearance, gripper, log=lambda *_: None)
    if result is None:
        print(f"  pose {n}: out of reach, skipped")
        session.event("grid_pose", n=n, skipped="unreachable", hover_xy=[hx, hy], target_clearance_m=clearance, station=station)
        return None, camera
    applied = roll_to(arm, roll)
    frames = grab_frames(camera, n_frames)
    if not frames:
        camera = hardware.reopen_wrist_camera(camera)
        session.event("wrist_camera_reopened", n=n)
        frames = grab_frames(camera, n_frames)
    kept, found, corners = (frames[0] if frames else None), False, None
    for frame in frames:
        corners = wrist_grid.find_grid(frame)
        if corners is not None:
            kept, found = frame, True
            break
    name = None
    if kept is not None:
        name = f"{'frames' if found else 'frames_partial'}/{n:03d}.jpg"
        (folder / name).parent.mkdir(exist_ok=True)
        cv2.imwrite(str(folder / name), kept, [cv2.IMWRITE_JPEG_QUALITY, 95])
    session.event("grid_pose", n=n, found=found, file=name, hover_xy=[hx, hy], clearance_m=result["clearance_m"],
                  target_clearance_m=clearance, gripper=gripper, station=station, roll_offset_deg=applied, commanded=arm.commanded(), measured=arm.measured(),
                  corners=corners.tolist() if found else None)       # in the detector's own order: a check pairs them with the RealSense's
    print(f"  pose {n}: {'board whole' if found else 'board not whole' if kept is not None else 'no wrist frame'} "
          f"(height {clearance * 1000:.0f}mm, roll {applied:+.0f}deg)")
    return found, camera


def main(argv=None, ask=input):
    args = parse_args(argv)
    clearances = [float(c) / 1000 for c in args.clearances_mm.split(",")]
    hover = None
    if args.bench_poses:
        clearances, args.roll_deg, args.jitter_mm = list(BENCH_CLEARANCES_M), 0.0, BENCH_JITTER_M * 1000
        hover = bench_hover()
    if args.stations > 1 and args.grid_xy:
        sys.exit("--stations moves the board, so the RealSense finds it each time: leave out --grid-xy.")
    if min(clearances) < MIN_CLEARANCE_M:
        sys.exit(f"--clearances-mm must all be at least {MIN_CLEARANCE_M * 1000:.0f} (the policies hover at 40): "
                 "a lower hover could press the jaws into the board.")
    if args.grid_xy:
        float(args.grid_xy.split(",")[1])            # a malformed value stops before the arm moves
    if args.sim:
        from mahjong import sim
        devices = sim.connect()
    else:
        devices = hardware.connect(["arm", "wrist_camera", "realsense"])
    arm, camera, realsense = devices["arm"], devices["wrist_camera"], devices["realsense"]
    session = Session("gridcal", ask_setup=not args.sim, sim=args.sim)
    session.event("grid_capture_start", poses=args.poses, clearances_m=clearances, jitter_mm=args.jitter_mm, roll_deg=args.roll_deg,
                  frames=args.frames, grid_xy=args.grid_xy, bench_poses=args.bench_poses, stations=args.stations,
                  hover_extra_m=hover and hover[0], hover_gripper=hover and hover[1])
    if arm.at_connect:
        session.event("connect", **arm.at_connect)
    found_count = skipped = tried = 0
    stations = STATIONS[:args.stations] if args.stations > 1 else [None]
    try:
        for k, station in enumerate(stations):
            arm.rest()          # the RealSense must see the board with the arm out of the way
            centre = place_board(realsense, session, args, k, stations, ask)
            if centre is None:
                print("The RealSense can't see the whole board. Lay it flat in view, clear of the arm, or give --grid-xy." +
                      (" Skipping this station." if station else ""))
                if station:
                    continue
                return session.dir
            print(f"Board centre ({centre[0] * 1000:.0f}, {centre[1] * 1000:.0f}) mm; {args.poses} poses.")
            # the wrist camera looks ahead of the jaws: bench poses hover beyond the board so it's in the middle of the view
            aim = (centre[0] + BENCH_LEAD_M, centre[1]) if args.bench_poses else centre
            for pose in plan_poses(args.poses, args.jitter_mm / 1000, clearances, args.roll_deg):
                tried += 1
                found, camera = capture_pose(arm, camera, session, session.dir, tried, pose, aim, args.frames, hover,
                                             station[0] if station else None)
                found_count += bool(found)
                skipped += found is None
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        try:
            arm.rest()
        finally:                # a rest that fails (the servo bus dropped) still frees the cameras and closes the session
            session.event("grid_capture_done", found=found_count, skipped=skipped)
            session.close()
            if not args.sim:
                camera.release()
                realsense.close()
                arm.disconnect()
    if not tried:               # every station skipped: say so, not "0 of 0 poses" with a hint to raise --poses
        print("No station found the whole board, so no poses were tried.")
        return session.dir
    enough = found_count >= args.min_found
    print(f"{found_count} of {tried} poses saw the whole board" + (f" ({skipped} out of reach)" if skipped else "") +
          ("." if enough else f", fewer than {args.min_found}: lay the board nearer the arm's reach, " +
           ("or raise --poses (bench poses stay low, so the jaws hide more of the board)." if args.bench_poses else
            "add --clearances-mm 80,100,120,140, or raise --poses.")))
    if (session.dir / "frames").exists():
        print(f"Frames in {session.dir}/frames")
    return session.dir


if __name__ == "__main__":
    main()
