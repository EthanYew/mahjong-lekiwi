"""Record pickup demonstrations: closed-loop hover over a chosen tile, then gamepad teleop.

Each episode: the arm rests, the RealSense detects tiles, you pick one, the arm hovers over it
(measured hover correction, settled from above to the clearance), and holds. → hands you the gamepad
and starts recording from exactly that pose; → again saves, ← discards, Esc ends. After a discard that
moved nothing, Enter at "Same tile, same hover again?" lifts and hovers over the same tile again, skipping
the trip to rest and the tile choice. A tile still in the jaws when an episode ends is set back down at its
home, where it was first seen this session (as bench.py's return, aimed with the return model), and a
RealSense scan logs where it landed, a sample for data/return_corrections.jsonl; then the arm rests.
--no-return drops it at rest instead.

The hover settings (offset, clearance, gripper opening) are written per episode to
<dataset>/episode_log.jsonl; make_policy.py stores them with the trained policy so it's deployed from
the same hover. Only the wrist camera is recorded (the policy's only input). Each record also carries
the session's setup answers (lighting etc.) and the episode's --slice, so offline evaluation can break
scores down by them.

With --layout NAME (taught with scripts/layout.py), the RealSense view shows where the next tile goes —
an outline that turns green once the tile is within 5mm / 6° — and the tile at that spot is picked
without asking. Each spot is recorded --repeats times in a row; the episode log stores the spot and
where the tile actually was.

Hover jitter (ROADMAP 7): --hover-jitter-mm R moves each episode's hover by a random offset within R mm
(uniform over the disc; --jitter-zero-fraction of episodes stay clean), so the demos have to steer to the
tile from wherever the hover lands, not repeat one move per mat position (what v2 learned). For an eval
slice, --hover-offsets-mm cycles a fixed list instead, so the set can be recorded again identically. An
episode keeps its offset through ← re-hovers and discards — rejecting the hard ones would bias the
dataset back toward the clean hover. Each episode log row has hover_jitter_xy and the unjittered target.

DAgger (ROADMAP 9): with --policy ID the policy drives from its own hover once → starts the episode, and
pressing A (the rightmost face button) hands it to you, from the pose the policy last commanded
(gripper held); sticks and other buttons do nothing until then. Every frame is recorded; the episode log row has the policy and takeover_frame,
and training (make_policy.py --add) keeps only your frames, as deltas from the hover like every other
episode. Record these into a dataset of their own.

Wall picks (docs/face_down_plan.md, "The wall: one station"): --wall-station L2 aims at that saved station, because the detector can't see a
green back, and walks --wall-layers in turn. Each episode says what to lay, in words and a side view, from the same hovers wall_test.py uses: a top
tile's is one tile higher and --wall-top-back-mm nearer the robot, a bottom tile's is the policy's own. A tile still held afterwards goes in the discard
container, since it can't be put back on a stack. Each log row has wall_layer, hover_raise_m and hover_back_m.
--wall-station zone aims at the drop zone's saved position instead (data/drop_zone.json), with --wall-layers flat: a green-back tile on the
zone among the green hand, where crude_run.py picks the drawn tile up again and v9 missed 6 of 8 (20261110_111307_crude, 20261111_161703_crude).

Face-down spots (--layout NAME --face-down): the same for every spot of a layout, in --repeats / --start-spot order. Each episode says which spot
to lay a tile on, green side up, and aims at the spot's saved position; a tile still held afterwards goes in the discard container, because a
scan can't see a green back to check where a return landed. Lay the rest of the layout as it would be, green side up too.

    python scripts/record.py --dataset Yewy/mahjong_mat_pickup_v3 --task "Pick up the mahjong tile from the mat"
    python scripts/record.py --dataset Yewy/mahjong_mat_eval_v1 --slice new --layout eval_new --repeats 2
    python scripts/record.py --dataset Yewy/mahjong_mat_pickup_v3_jitter --hover-jitter-mm 6
    python scripts/record.py --dataset Yewy/mahjong_mat_eval_v1 --slice jitter --layout eval_new --repeats 2 \
        --hover-offsets-mm 6x,-6y
    python scripts/record.py --dataset Yewy/mahjong_facedown_fwd_turned --layout even-hand14-fwd --hover-gripper 27.2 --turn-hover
    python scripts/record.py --dataset Yewy/mahjong_mat_dagger_v3c --policy pickup_mat_cl_v3c
    python scripts/record.py --dataset Yewy/mahjong_wall_dagger_v8 --policy pickup_mat_cl_v8 --wall-station L2 --hover-jitter-mm 6
    python scripts/record.py --dataset Yewy/mahjong_zone_dagger_<v> --policy <ID> --wall-station zone --wall-layers flat --hover-jitter-mm 6
    python scripts/record.py --dataset Yewy/mahjong_facedown_dagger_<v> --policy <ID> --layout even-hand14 --face-down --start-spot S11 --repeats 3 --hover-jitter-mm 6
    python scripts/record.py --dataset Yewy/mahjong_facedown_eval_v1 --slice facedown --layout even-hand14 --face-down
"""
import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from mahjong import config, face_down_rig, hardware, kinematics, layout, markers, return_place, wall_test, window_input
from mahjong.arm import holds_tile
from mahjong.camera import LOST_S, TORN_STOP_FRAMES, torn
from mahjong.dataset import EPISODE_LOG, episode_log, turned
from mahjong.gamepad import DEADZONE, LEFT_STICK_MAX_MM_S, draw_input, warn_if_at_reach, warn_off_centre
from mahjong.hover_correction import HoverCorrection, parse_offsets, random_offset
from mahjong.interventions import SCAN_MEMORY
from mahjong.perception import choose_tile, drain_stdin
from mahjong.return_correction import Homes, ReturnCorrection, check_landing
from mahjong.session import Session, append_jsonl, ask_one
from mahjong.takeover import open_dataset

DISCARD_REASONS = ["bad demo", "knocked a tile", "hover was wrong", "other"]    # asked after ←, Enter skips
SAME_TILE_NO = {"knocked a tile", "hover was wrong"}      # discards after which a same-tile retry defaults to no
FACEDOWN_SLICE = "facedown"     # face-down demos on the hand's spots, never trained on (docs/scorecard.md)
SLICES = ["train", "familiar", "new", "dim", "tilt", "jitter", FACEDOWN_SLICE]   # train: for training; the rest: eval-only (offline_eval.py)


ZONE = markers.ZONE_ID     # --wall-station zone: the drop zone's saved position, not a station of the layout
FACE_DOWN = layout.FACE_DOWN


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, help="repo id to create or append to, e.g. Yewy/mahjong_mat_pickup_v3")
    p.add_argument("--task", default="Pick up the mahjong tile from the mat", help="task text stored with the episodes")
    p.add_argument("--episodes", type=int, default=200, help="stop after this many saved episodes")
    p.add_argument("--hover-offset-mm", type=float, default=config.HOVER_OFFSET_M * 1000,
                   help="pincer tip commanded this far above the grasp point (default %(default)s)")
    p.add_argument("--clearance-mm", type=float, default=config.HOVER_CLEARANCE_M * 1000,
                   help="...then settled until it measures this far above it (default %(default)s)")
    p.add_argument("--hover-gripper", type=float, default=config.HOVER_GRIPPER,
                   help="gripper opening at the hover (%%). Every dataset so far used 90 and spent ~3.5s narrowing "
                        "before descending; v2n's trimmed episodes start at 27.2 (record at that to compare with v2n)")
    p.add_argument("--stick-commit-s", type=float, default=0.1,
                   help="a gamepad stick moves the arm only once held this long, so flicks don't (default %(default)s)")
    p.add_argument("--deadzone", type=float, default=DEADZONE,
                   help="stick deadzone, fraction of full travel (default %(default)s, as collect_corrections: a resting "
                        "thumb past XLeRobot's 0.15 pulled the arm 87mm; lower it if gentle pushes don't register)")
    p.add_argument("--left-stick-max-mm-s", type=float, default=LEFT_STICK_MAX_MM_S,
                   help="the jaws' speed at full push of the left stick (pan, reach); a lighter push scales down from it "
                        "(default %(default)s, 0 for no cap)")
    p.add_argument("--turn-hover", action="store_true",
                   help="turn the jaws at the hover to how each spot's tile lies (its yaw plus config.JAW_OFFSET_DEG; ~8 deg on the "
                        "-fwd layouts), so you don't roll the wrist by hand. Needs --layout or --wall-station, and a new dataset: a "
                        "policy trained on it hovers the same way. Not with --policy, whose own hover decides. Off by default")
    p.add_argument("--no-correction", action="store_true", help="hover over the raw detection")
    p.add_argument("--slice", choices=SLICES, default="train",
                   help="what these episodes are for: train, or an eval slice (familiar spots / new spots / dim light / "
                        "tilted tiles / jittered hovers / face-down demos, with --face-down) — eval datasets are never trained on")
    jitter = p.add_mutually_exclusive_group()
    jitter.add_argument("--hover-jitter-mm", type=float, default=0.0,
                        help="move each episode's hover by a random offset within this radius (mm), so the policy "
                             "learns to steer to the tile")
    jitter.add_argument("--hover-offsets-mm", type=parse_offsets, default=None,
                        help="cycle these hover offsets through the saved episodes instead, e.g. 0,6x,-6y (an eval "
                             "slice that can be recorded again identically)")
    p.add_argument("--jitter-zero-fraction", type=float, default=0.2,
                   help="with --hover-jitter-mm: share of episodes recorded from the unjittered hover")
    p.add_argument("--jitter-seed", type=int, default=None, help="with --hover-jitter-mm: random seed")
    p.add_argument("--layout", default=None, help="place tiles to this layout's spots (scripts/layout.py)")
    p.add_argument("--face-down", action="store_true",
                   help="with --layout: tiles lie green side up, so aim at each spot's saved position (the detector can't see backs); "
                        "a tile still held afterwards goes in the discard container")
    p.add_argument("--repeats", type=int, default=2, help="with --layout: episodes per spot")
    p.add_argument("--start-spot", default=None, help="with --layout: start at this spot id")
    p.add_argument("--device", default=None, help="gamepad evdev path")
    p.add_argument("--no-view", action="store_true", help="no wrist camera window, and what to lay is asked in the terminal only (but --layout's placing window, for face-up tiles, always opens)")
    p.add_argument("--policy", default=None,
                   help="DAgger: this registered policy drives from its own hover (replacing --hover-offset-mm, "
                        "--clearance-mm, --hover-gripper) until you press A on the gamepad; only your frames are trained on")
    p.add_argument("--no-return", action="store_true",
                   help="don't set a held tile back down after an episode: it's released at rest, as before")
    p.add_argument("--wall-station", default=None, metavar="ID",
                   help=f"record wall picks at this station of --wall-layout (e.g. L2), or {ZONE} for the drop zone, aiming at its saved position: the detector can't see green backs")
    p.add_argument("--wall-layout", default=wall_test.MOVED_LAYOUT, help=wall_test.LAYOUT_HELP)
    p.add_argument("--wall-layers", default="top,bottom",
                   help="with --wall-station: the layers to record (top, bottom, flat: one tile alone), taken in turn; repeat one to get more of it, e.g. top,top,bottom (default %(default)s)")
    p.add_argument("--wall-top-back-mm", type=float, default=0.0,
                   help="with --wall-station: start a top tile's hover this much nearer the robot, as wall_test.py --top-back-mm (default %(default)s; 10 was for v8 at F)")
    return p.parse_args(argv)


def wall_setup(args):
    """What --wall-station records, checked before anything connects: {"station", "layers", "back_m"}, or None without it."""
    if not args.wall_station:
        return None
    if args.layout:
        raise SystemExit("--wall-station or --layout, not both: a wall station is its own saved spot")
    spots = {s["id"]: s for s in layout.load(args.wall_layout)["spots"]}
    if args.wall_station == ZONE:
        spots[ZONE] = markers.zone_spot()
        if spots[ZONE] is None:
            raise SystemExit("No drop zone saved for this RealSense calibration: teach it with play.py --teach-zone")
    if args.wall_station not in spots:
        raise SystemExit(f"layout {args.wall_layout} has no station {args.wall_station} (has: {', '.join(spots)}; or {ZONE})")
    layers = wall_test.parse_list(args.wall_layers)
    if not layers or set(layers) - {"top", "bottom", "flat"}:
        raise SystemExit("--wall-layers takes top, bottom and flat, comma separated")
    if abs(args.wall_top_back_mm) > wall_test.MAX_HOVER_BACK_MM:
        raise SystemExit(f"--wall-top-back-mm is at most {wall_test.MAX_HOVER_BACK_MM:.0f}mm either way")
    config.discard_pose(why="A drawn tile can't be put back on a stack")
    return {"station": spots[args.wall_station], "layout": args.wall_layout, "layers": layers, "back_m": args.wall_top_back_mm / 1000}


def laying_view(realsense, no_view, spots, **how):
    """What a question about laying tiles on `spots` is asked inside: their outlines on the live mat (window_input)."""
    return window_input.showing(None if no_view else layout.live_view(realsense, spots, **how))


def wall_placement(wall, saved, episodes, realsense=None, no_view=True):
    """Says what to lay for episode number `saved` and waits for it. (tile, placement) as the detector and a layout give them,
    or (None, None) to quit. A layer changes only when an episode is saved, so a discarded one is tried again."""
    layer, station = wall["layers"][saved % len(wall["layers"])], wall["station"]
    step = wall_test.lay_step(layer, station["id"], f"{layer}, episode {saved + 1}/{episodes}")
    print(wall_test.step_text(step))
    drain_stdin()
    with laying_view(realsense, no_view, [station], by_eye=True, stacked=layer == "top",
                     overlay=lambda frame: face_down_rig.draw_picture(frame, step["picture"])):
        answer = window_input.ask("\nEnter once it's laid (q = quit): ").strip().lower()
    if answer == "q":
        return None, None
    return (layout.saved_target(station, "wall"),
            {"layout": wall["layout"], "spot": station["id"], "spot_xy": station["xy"], "spot_yaw_deg": station.get("yaw_deg", 0.0), "wall_layer": layer,
             "hover_raise_m": wall_test.HOVER_RAISE_M[layer], "hover_back_m": wall["back_m"] if layer == "top" else 0.0})


def face_down_placement(layout_name, spot, to_go, realsense=None, no_view=True):
    """--face-down: says which spot to lay a green-back tile on and waits. (tile, placement) aimed at the spot's saved
    position, or ("skip", None) / ("quit", None)."""
    print(f"\nSpot {spot['id']} ({to_go} episodes to go): lay a tile GREEN side up on {spot['id']}, square to the layout, "
          "with the layout's other tiles where they'd be (green side up too)")
    drain_stdin()
    with laying_view(realsense, no_view, [spot], by_eye=True):
        answer = window_input.ask("Enter once it's laid (s = skip this spot, q = quit): ").strip().lower()
    if answer in ("q", "s"):
        return ("quit" if answer == "q" else "skip"), None
    return (layout.saved_target(spot, FACE_DOWN),
            {"layout": layout_name, "spot": spot["id"], "spot_xy": spot["xy"], "spot_yaw_deg": spot.get("yaw_deg", 0.0),
             "placement_status": "saved_position", "placed_xy": None, "placed_yaw_deg": None, "face_down": True,
             "wall_layer": "flat", "hover_raise_m": 0.0, "hover_back_m": 0.0})


def check_one_turn(repo_id, hover):
    """Refuse to add turned episodes to a dataset of unturned ones, or the reverse: a policy starts from one hover."""
    from lerobot.utils.constants import HF_LEROBOT_HOME
    records = episode_log(repo_id)
    info = Path(HF_LEROBOT_HOME) / repo_id / "meta" / "info.json"
    if hover.get("turned") and not records and info.exists() and json.loads(info.read_text()).get("total_episodes", 0):
        raise SystemExit(f"{repo_id} has episodes but no {EPISODE_LOG}, so how its hovers were turned is unknown: use a new --dataset")
    if records and turned(records) is not bool(hover.get("turned")):
        raise SystemExit(f"{repo_id} was recorded with the hover {'not ' if hover.get('turned') else ''}turned to the tiles "
                         "(--turn-hover), unlike this run: use a new --dataset")


def discard_tile(arm):
    """A wall tile still held goes in the discard container, as wall_test.py's do. True if there was one."""
    if not arm.holding()[0]:
        return False
    arm.discard(config.discard_pose())
    return True


def main(argv=None):
    args = parse_args(argv)
    from lerobot.common.control_utils import init_keyboard_listener
    hover = {"offset_m": args.hover_offset_mm / 1000, "clearance_m": args.clearance_mm / 1000, "gripper": args.hover_gripper}
    if args.turn_hover:
        if args.policy:
            raise SystemExit("--turn-hover is for your own demos: with --policy, the policy's own hover decides (data/policies.json)")
        hover["turned"] = True
    policy = None
    if args.policy:             # before connecting anything, so a typo fails fast
        if args.slice != "train":
            raise SystemExit("--policy records DAgger corrections, which are training data: leave --slice at train")
        from mahjong.policy import Policy, next_command
        from mahjong.scripted_pick import ScriptedPick
        if args.policy == ScriptedPick.id:
            raise SystemExit(f"--policy records corrections for a policy to train on, and {ScriptedPick.id} learns nothing: run it with bench.py")
        policy = Policy(args.policy)
        hover = dict(policy.hover)
        print(f"DAgger: {policy.id} drives from its hover {hover}; press A on the gamepad to take over")
    if hover.get("turned") and not (args.layout or args.wall_station):
        raise SystemExit("A hover turned to the tile needs --layout or --wall-station: the turn comes from the spot's yaw")
    check_one_turn(args.dataset, hover)
    wall = wall_setup(args)    # before connecting anything, so a typo fails fast
    if args.face_down and not args.layout:
        raise SystemExit("--face-down needs --layout: it aims at the layout's saved spots")
    if args.slice == FACEDOWN_SLICE and not args.face_down:
        raise SystemExit(f"--slice {FACEDOWN_SLICE} is face-down demos: add --face-down --layout even-hand14")
    if args.face_down:
        config.discard_pose(why="A face-down tile goes in the container afterwards")
    spots, todo, ghost = [], [], None
    if args.layout:            # before connecting anything, so a typo fails fast
        spots = layout.load(args.layout)["spots"]
        todo = layout.schedule(spots, args.repeats, args.start_spot)
        ghost = layout.load_ghost(args.layout)
    layout.check_turnable(hover, [wall["station"]] if wall else spots)
    devices = hardware.connect(["arm", "wrist_camera", "realsense", "gamepad"],
                               gamepad_kwargs={"device": args.device, "commit_s": args.stick_commit_s,
                                               "deadzone": args.deadzone,
                                               "left_stick_max_mm_s": args.left_stick_max_mm_s})
    arm, camera, realsense, gamepad = (devices[k] for k in ("arm", "wrist_camera", "realsense", "gamepad"))
    print(f"Gamepad: {gamepad.name}")
    dataset = open_dataset(args.dataset)      # before the session folder: it refuses a dataset of another layout
    session = Session("record", dataset=args.dataset, task=args.task, hover=hover, stick_commit_s=args.stick_commit_s,
                      deadzone=args.deadzone, left_stick_max_mm_s=args.left_stick_max_mm_s,
                      slice=args.slice, layout=args.layout, hover_jitter_mm=args.hover_jitter_mm,
                      hover_offsets_m=args.hover_offsets_mm, jitter_zero_fraction=args.jitter_zero_fraction,
                      jitter_seed=args.jitter_seed, policy=args.policy, wall_station=args.wall_station, face_down=args.face_down,
                      wall_layers=wall["layers"] if wall else None, wall_top_back_m=wall["back_m"] if wall else None)
    session.event("connect", **arm.at_connect)
    correction = None if args.no_correction else HoverCorrection.load()
    print(f"Hover correction: {correction.summary() if correction else 'off'}")
    returns, homes = None if args.no_return else ReturnCorrection.load(), Homes()
    if returns:
        print(f"Return correction: {returns.summary()}")
    listener, events = init_keyboard_listener()
    saved, dt = 0, 1.0 / config.FPS
    put_back = None            # where the tile on the layout spot being recorded goes back (return_place.choose)
    rng, offset = random.Random(args.jitter_seed), None     # offset: the next saved episode's, kept until it's saved
    retry = None               # (tile, placement) to hover over again after a discard, skipping rest
    try:
        while saved < args.episodes:
            for k in ("exit_early", "rerecord_episode", "stop_recording"):
                events[k] = False
            retrying = retry is not None
            if retrying:               # ← on a demo that moved nothing: straight back to the same hover (straight up first)
                tile, placement = retry
                retry = None
            else:
                rest_and_release(arm, hover)
                placement = {}
                if wall:
                    tile, placement = wall_placement(wall, saved, args.episodes, realsense, args.no_view)
                    for k in ("exit_early", "rerecord_episode", "stop_recording"):   # keys pressed while laying
                        events[k] = False
                    if tile is None:
                        break
                elif args.layout and args.face_down:
                    if not todo:
                        print(f"Every spot of layout {args.layout} recorded.")
                        break
                    spot = next(s for s in spots if s["id"] == todo[0])
                    tile, placement = face_down_placement(args.layout, spot, len(todo), realsense, args.no_view)
                    for k in ("exit_early", "rerecord_episode", "stop_recording"):   # keys pressed while laying
                        events[k] = False
                    if tile == "quit":
                        break
                    if tile == "skip":
                        todo = [s for s in todo if s != spot["id"]]
                        continue
                elif args.layout:
                    if not todo:
                        print(f"Every spot of layout {args.layout} recorded.")
                        break
                    spot = next(s for s in spots if s["id"] == todo[0])
                    print(f"Spot {spot['id']} ({len(todo)} episodes to go): {layout.PLACE_HELP}")
                    placed = layout.place(realsense.snapshot, spots, spot["id"], realsense.intrinsics,
                                          realsense.T_cam_to_base, ghost=ghost, boxes=realsense.tile_boxes)
                    cv2.destroyWindow("layout")
                    for k in ("exit_early", "rerecord_episode", "stop_recording"):   # keys pressed while placing
                        events[k] = False
                    if placed["action"] == "quit":
                        break
                    if placed["action"] == "skip":
                        todo = [s for s in todo if s != spot["id"]]
                        continue
                    found = placed["found"]
                    tiles = realsense.detect_tiles()
                    tile = layout.nearest_tile(tiles, found["xy"] if found else spot["xy"])
                    if tile is None:
                        print(f"No tile detected at {spot['id']} — place it again.")
                        continue
                    if placed["status"] != "ok":
                        print(f"  (placed {placed['status']}, not within tolerance — logged)")
                    placement = {"layout": args.layout, "spot": spot["id"], "spot_xy": spot["xy"],
                                 "spot_yaw_deg": spot.get("yaw_deg", 0.0), "placement_status": placed["status"],
                                 "placed_xy": found["xy"] if found else None,
                                 "placed_yaw_deg": found["yaw_deg"] if found else None}
                    if returns:         # where it goes back, settled while the arm is out of the picture (return_place)
                        put_back = return_place.settle(spot, spots, [t for t in tiles if t is not tile], realsense, back_unseen=False)
                        if put_back["blocked"]:
                            print(f"The tiles round {spot['id']} leave no room to set it back down: straighten them, then place it again.")
                            continue
                else:
                    tiles = realsense.detect_tiles()
                    tile = choose_tile(tiles)
                if tile is None:
                    if input("No tile chosen. q to quit, Enter to scan again: ").strip().lower() == "q":
                        break
                    session.event("attempt_skipped", reason="cancelled" if tiles else "no_tiles")
                    continue
            x, y = tile["xy"]
            beside = None              # for return_tile: the layout spot, and what lies round it
            home = homes(tile, {"id": placement["spot"], "xy": placement["spot_xy"]} if placement.get("spot_xy") else None)
            if put_back and "placed_xy" in placement and not args.face_down:
                home, beside = put_back["xy"], (spot, spots, put_back["neighbours"])
            hx, hy = correction.apply(x, y) if correction else (x, y)
            hx -= placement.get("hover_back_m", 0.0)            # a wall's top tile
            raise_m = placement.get("hover_raise_m", 0.0)
            if offset is None:
                offset = next_offset(args, rng, saved)
            if any(offset):
                print(f"  hover jittered by ({offset[0] * 1000:+.1f}, {offset[1] * 1000:+.1f})mm on purpose")
            heading = layout.hover_heading(hover, {"yaw_deg": placement.get("spot_yaw_deg")})
            result = arm.hover(hx + offset[0], hy + offset[1], hover["offset_m"] + raise_m, hover["clearance_m"] + raise_m,
                               hover["gripper"], heading_deg=heading)
            if result is None:
                print("Unreachable from the closed-loop hover — choose another tile.")
                session.event("attempt_skipped", reason="unreachable", tile=tile["tile_name"],
                              hover_xy=[hx + offset[0], hy + offset[1]], hover_jitter_xy=list(offset))
                if args.hover_jitter_mm:
                    offset = None          # a random draw may be what put it out of reach: draw again
                continue
            session.event("hover", tile=tile["tile_name"], detection_xy=[x, y], hover_jitter_xy=list(offset),
                          same_tile_retry=retrying, heading_deg=heading, **result)
            warn_if_at_reach(*result["hover_xy"])

            print(f"Hovering. → {'START recording with ' + policy.id + ' driving' if policy else 'take control and START recording'}"
                  f", ← re-hover, Esc quit")
            while not events["exit_early"]:
                show(camera, args.no_view, "hovering: → to record")
                time.sleep(dt)
            if events["stop_recording"]:
                break
            if events["rerecord_episode"]:     # the hover looked wrong: worth knowing how often (ROADMAP 1, 3)
                session.intervention("hover_rejected", tile=tile["tile_name"], detection_xy=[x, y],
                                     hover_xy=result["hover_xy"], clearance_m=result["clearance_m"])
                continue
            events["exit_early"] = False

            if policy is None:
                gamepad.start(arm)
                warn_off_centre(gamepad, session, tile["tile_name"])
            else:
                policy.reset()
                camera.flush()
                limits, last_safe = arm.joint_limits(), arm.commanded()
                gamepad.arm_takeover()
            anchor = np.array([arm.measured()[j] for j in config.JOINTS], dtype=np.float32)
            print("RECORDING — → save, ← discard, Esc save nothing and quit"
                  + (f"; {policy.id} drives, A on the gamepad takes over" if policy else ""))
            frames, roll, actions, states, takeover = 0, RollTrace(), [], [], None
            started = time.time()
            failed_reads, camera_lost = 0, False
            previous, torn_frames, ever_held = None, 0, False     # camera.torn: frames the USB link corrupted, all trained on
            recoveries = arm.recoveries
            while arm.recoveries == recoveries:      # an episode with a person at the cable in it can't be trained on
                if events["exit_early"]:
                    if time.time() - started >= KEY_REPEAT_S or events["rerecord_episode"] or events["stop_recording"]:
                        break
                    events["exit_early"] = False      # the → that started it, counted twice: not a save
                t0 = time.time()
                if policy is not None and takeover is None and gamepad.takeover_pressed():
                    takeover = frames
                    gamepad.start(arm)          # from the policy's last command: no drop, the gripper held
                    warn_off_centre(gamepad, session, tile["tile_name"])
                    print(f"  t={frames / config.FPS:4.1f}s you have it")
                    session.intervention("takeover", tile=tile["tile_name"], frame=frames)
                if policy is not None and takeover is None:
                    ok, frame = camera.read()
                else:
                    command = gamepad.step(arm, dt)
                    ok, frame = camera.read()
                if not ok:             # an episode with a gap in its frames can't be trained on
                    failed_reads += 1
                    if failed_reads >= LOST_S * config.FPS:
                        print(f"  no wrist camera frames for {LOST_S:.0f}s — the episode is discarded")
                        camera_lost = events["rerecord_episode"] = True
                        break
                    continue
                failed_reads = 0
                # counted until the jaws first hold, as policy.run does: a fast lift after it blurs 1-3 frames into a tear's numbers
                torn_frames += not ever_held and torn(previous, frame)
                previous = frame
                state = np.array([arm.measured()[j] for j in config.JOINTS], dtype=np.float32)
                if arm.recoveries != recoveries:      # nothing more is driven from the frame read before the pause
                    break
                if policy is not None and takeover is None:
                    command, _ = next_command(policy, frame, state, anchor, limits, last_safe)
                    arm.send(command)
                    last_safe = command
                action = np.array([command[j] for j in config.JOINTS], dtype=np.float32)
                ever_held = ever_held or holds_tile(command["gripper"], float(state[GRIPPER]))
                roll.add(command["wrist_roll"], float(state[ROLL]))
                actions.append(action)
                states.append(state)
                dataset.add_frame({"observation.state": state - anchor, "action": action - anchor,
                                   "observation.state_raw": state, "action_raw": action,
                                   "observation.images.wrist": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "task": args.task})
                frames += 1
                driver = "" if policy is None else (" POLICY drives: A takes over" if takeover is None else " YOU")
                yours = policy is None or takeover is not None
                show(camera, args.no_view, f"REC {frames / config.FPS:4.1f}s{driver}", frame,
                     getattr(gamepad, "last", None) if yours else None)
                time.sleep(max(0.0, dt - (time.time() - t0)))
            arm_lost = arm.recoveries != recoveries
            if arm_lost:
                print("  the arm stopped answering during it — the episode is discarded")
                events["rerecord_episode"] = True
            roll.report()
            fps = round(frames / max(time.time() - started, 1e-6), 1)
            if frames and fps < 0.9 * config.FPS:     # the policy and the gamepad both assume 30 steps a second
                print(f"  recorded at {fps:.0f} fps, not {config.FPS}: the loop is running slow")
            held = {"tile_name": tile["tile_name"], "detection_xy": [x, y], "home_xy": home, "attempt_dir": None,
                    "spot": placement.get("spot"), "beside": beside, "yaw_deg": placement.get("spot_yaw_deg"),
                    "heading_deg": layout.jaw_heading({"yaw_deg": placement.get("spot_yaw_deg")})}
            arm.squeeze()              # jaws a person stopped closing on the tile: shut, so holding() sees it
            if wall or args.face_down:
                returned = discard_tile(arm)       # it can't go back on a stack, and a scan can't see a green back land
            else:
                returned = not args.no_return and return_tile(arm, actions, result, held, returns, realsense, session,
                                                              correction, hover, args.policy or "teleop", states, args.no_view)
            dagger = {"policy": policy.id, "takeover_frame": takeover, "fps": fps} if policy else {}
            if events["stop_recording"] or events["rerecord_episode"]:
                dataset.clear_episode_buffer()
                reason = "wrist camera lost" if camera_lost else "arm stopped answering" if arm_lost else None
                if not events["stop_recording"] and not reason:
                    drain_stdin()
                    reason = ask_one({"ask": "Why discard it", "choices": DISCARD_REASONS}, None, input)
                session.event("episode_discarded", tile=tile["tile_name"], frames=frames, reason=reason, **dagger,
                              **roll.summary())
                if camera_lost:
                    camera = hardware.reopen_wrist_camera(camera)
                if events["stop_recording"]:
                    break
                if not returned and ask_same_tile(arm, reason):      # a returned tile has moved
                    retry = (tile, placement)
                continue
            episode = dataset.meta.total_episodes
            dataset.save_episode()
            saved += 1
            record = {"episode_index": episode, "timestamp": datetime.now().isoformat(timespec="seconds"),
                      "tile_name": tile["tile_name"], "detection_xy": [x, y],
                      "hover_xy": result["hover_xy"], "hover_unjittered_xy": [hx, hy], "hover_jitter_xy": list(offset),
                      "hover": hover, "hover_heading_deg": heading, "hover_clearance_m": result["clearance_m"],
                      "hover_correction": correction.name if correction else "off", "stick_commit_s": args.stick_commit_s,
                      "left_stick_max_mm_s": args.left_stick_max_mm_s, "frames": frames, "torn_frames": torn_frames,
                      "session": session.dir.name, "slice": args.slice,
                      "conditions": session.conditions, **placement, **dagger, **roll.summary()}
            append_jsonl(Path(dataset.root) / EPISODE_LOG, [record])
            session.event("episode_saved", **record)
            print(f"Saved episode {episode} ({frames / config.FPS:.1f}s"
                  + (")" if not policy else f", yours from {takeover / config.FPS:.1f}s)" if takeover is not None
                     else f", no takeover: {policy.id}'s alone, not trained on)"))
            # a fast move blurs 1-3 frames into a tear's numbers, before the hold too, and a person's close may never read as
            # a hold (jaws stopped short): warn from policy.run's stop, which no blur reached; the row keeps any count
            if torn_frames >= TORN_STOP_FRAMES:
                print(f"  {torn_frames} torn wrist camera frames in it (USB data lost): look at it before training on it")
            offset = None          # the next episode draws its own
            if placement and args.layout:
                todo.pop(0)
    except KeyboardInterrupt:          # Esc and q are the ways out; Ctrl-C is stepping in
        print("Interrupted.")
        session.intervention("interrupted", command="record")
    finally:
        hardware.shut_down(
            lambda: dataset.has_pending_frames() and dataset.clear_episode_buffer(),
            dataset.finalize,
            lambda: hardware.put_arm_away(arm, rest=lambda: rest_and_release(arm, hover)),
            lambda: camera.release(), realsense.close, gamepad.close, lambda: listener.stop(), cv2.destroyAllWindows,
            lambda: print(f"{saved} episode(s) saved this session; {args.dataset} has {dataset.meta.total_episodes}."),
            session.close)


ROLL = config.JOINTS.index("wrist_roll")
GRIPPER = config.JOINTS.index("gripper")
KEY_REPEAT_S = 0.3     # a → this soon after the → that started recording is the same press counted twice


class RollTrace:
    """Wrist roll over an episode: how far the command moved (only the right stick's left/right moves it)
    and how far the servo strayed from the command (pushed or twisted). Tells a stick leak from the
    wrist being turned when the roll changes without being asked for (2026-10-27, 7B)."""

    def __init__(self):
        self.first = self.last = None
        self.travel = self.lag = 0.0

    def add(self, commanded, measured):
        if self.last is not None:
            self.travel += abs(commanded - self.last)
        self.first = commanded if self.first is None else self.first
        self.last = commanded
        self.lag = max(self.lag, abs(measured - commanded))

    def report(self):
        s = self.summary()
        if s and (s["roll_command_travel_deg"] >= 2 or s["roll_lag_max_deg"] >= 6):
            print(f"  wrist roll: command moved {s['roll_command_travel_deg']:.0f}deg (net {s['roll_command_change_deg']:+.0f}), "
                  f"servo up to {s['roll_lag_max_deg']:.0f}deg off its command")

    def summary(self):
        if self.first is None:
            return {}
        return {"roll_command_change_deg": round(self.last - self.first, 1),
                "roll_command_travel_deg": round(self.travel, 1), "roll_lag_max_deg": round(self.lag, 1)}


RETURN_TOWARD_HOVER = (0.0, 0.25, 0.5, 0.75, 1.0)     # fractions of the way from the return target to the hover


def return_tile(arm, actions, hovered, held, returns, realsense, session, correction, hover, policy_id, states=(),
                no_view=True):
    """Set a tile still in the jaws back down so it lands at its home (held["home_xy"]: where it was first
    seen this session), aimed with the return model from where the jaws closed (the first command shut; the
    hover if none was), then check where it landed. Returning to the grasp point instead walked tiles 25-31mm
    in one recording (2026-10-28). Teleop reaches further than the IK plans (9B at the left edge, 29cm out,
    2026-10-27), so an unreachable target walks back toward the hover, which the IK reached. True if it was
    set down. It's let go just above where the jaws closed on it (states: the measured joints per frame)."""
    if not arm.holding()[0]:
        return False
    _, grasp_xy = kinematics.grasp_point(actions)
    closed_at = kinematics.grasp_clearance(states, actions)
    held = {**held, "grasp_xy": grasp_xy or hovered["hover_xy"]}
    home, name = held["home_xy"], held["tile_name"]
    if held.get("beside"):          # chosen before the hover, blind to the arm's reach, which the grasp decides: again, with it
        spot, spots, neighbours = held["beside"]
        held.update(approach_offset_m=hovered["offset_m"], grasp_clearance_m=closed_at)
        place = return_place.choose_beside(spot, spots, neighbours, reachable=lambda xy: return_place.can_put_down(arm, returns, held, xy))
        if place["blocked"]:
            print(f"  {return_place.no_room(name, spot['id'])}, where the arm can reach: it's released at rest instead.")
            session.event("return_skipped", reason="no_room", tile=name, xy=place["xy"])
            return False
        return_place.say(place, spot["id"])
        home = held["home_xy"] = place["xy"]
    print(f"Returning {name} home, to ({home[0]:.3f}, {home[1]:+.3f}) as the RealSense sees it")
    tx, ty = returns.target(home, held["detection_xy"], held["grasp_xy"])
    hx, hy = hovered["hover_xy"]
    for k in RETURN_TOWARD_HOVER:
        x, y = tx + (hx - tx) * k, ty + (hy - ty) * k
        placed = arm.place(x, y, hovered["offset_m"], log=print if k == 0 else lambda *a: None,
                           grasp_clearance_m=closed_at, heading_deg=held.get("heading_deg", 0.0))
        if placed is not None:
            break
    else:
        print("  Out of reach even at the hover: it's released at rest instead.")
        session.event("return_skipped", reason="unreachable", tile=name, xy=[tx, ty])
        return False
    if k:
        print(f"  set down {np.hypot(x - tx, y - ty) * 1000:.0f}mm toward the hover, at ({x:.3f}, {y:+.3f})")
    session.event("return", tile=name, asked_xy=[tx, ty], home_xy=home, toward_hover=k, grasp_clearance_m=closed_at,
                  return_correction=returns.name, **placed)
    tiles = realsense.detect_tiles()
    session.event("detections", label="after_return", target_xy=home, **SCAN_MEMORY,
                  tiles=[{f: t[f] for f in ("tile_name", "xy", "confidence") if f in t} for t in tiles])
    _, reset = check_landing(held, placed["xy"], tiles, session, config.RETURN_CORRECTIONS, correction, hover,
                             policy=policy_id, source="record", return_correction=returns.name, heading_deg=placed["heading_deg"])
    if reset:
        drain_stdin()
        with laying_view(realsense, no_view, [{"id": name, "xy": home, "yaw_deg": held.get("yaw_deg") or 0.0}]):
            window_input.ask(f"  Put {name} back on its home, ({home[0]:.3f}, {home[1]:+.3f}), then Enter: ")
        session.intervention("tile_reset", tile=name, home_xy=home)
    return True


def rest_and_release(arm, hover):
    """Rest, then let go of a tile still held (--no-return, or a return out of reach) by opening to the hover
    gripper: a gripper left stalled on it at 0 overloads."""
    arm.rest()
    arm.squeeze()
    if arm.holding()[0]:
        print("Releasing the tile from the last episode at rest.")
        arm.set_gripper(hover["gripper"])


def ask_same_tile(arm, reason):
    """After ←: hover over the same tile again without going to rest and choosing it? Only offered with the
    jaws empty (a held tile is released at rest). Enter says yes unless the reason says the mat changed."""
    if arm.holding()[0]:
        print("Holding the tile: back to rest to release it.")
        return False
    drain_stdin()          # after a lost camera nothing has flushed the ← / → pressed while recording
    return ask_one({"ask": "Same tile, same hover again (nothing moved)", "choices": "yn"},
                   reason not in SAME_TILE_NO, input)


def next_offset(args, rng, saved):
    """The hover offset (m) for saved episode number `saved`."""
    if args.hover_offsets_mm:
        return args.hover_offsets_mm[saved % len(args.hover_offsets_mm)]
    return random_offset(rng, args.hover_jitter_mm / 1000, args.jitter_zero_fraction)


def show(camera, disabled, text, frame=None, last=None):
    """The wrist frame with `text`, and under it what the gamepad reads (`last`) while you drive."""
    if disabled:
        return
    if frame is None:
        ok, frame = camera.read()
        if not ok:
            return
    frame = frame.copy()
    cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    if last:
        draw_input(frame, last)
    cv2.imshow("wrist", frame)
    cv2.waitKey(1)


if __name__ == "__main__":
    main()
