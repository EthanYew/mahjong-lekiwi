"""Collect the base camera's training photos with the arm: pick up a tile a person laid face down on a layout spot, hold it up
to the base camera at the taught poses, save frames, set it back down (docs/face_down_plan.md). base_cam_train.py trains on them.

    python scripts/base_cam_collect.py --empty                      # first: visit the saved poses with NOTHING in the jaws
    python scripts/base_cam_collect.py                              # collect what's short: every tile name, 6 holds per way up
    python scripts/base_cam_collect.py --tiles 1B,EW,7C --spots S5,S9 --rounds 3
    python scripts/base_cam_collect.py --sim                        # simulated arm and cameras, no hardware

`--empty` is the safety pass: for each pose a held tile is shown at (base_cam_collect.READ_POSES, or --poses) it asks, moves there, and saves a base
and a wrist frame to the session's `dry_run/`, with the pose's height above the table, its reach and its joint margins printed
(a pose with the tip under 30mm up is flagged). Look at the sheet before putting a tile in play: are the jaws in the base
view, does the arm clear the base on the way? A tile is never in the jaws.

The collecting run reads what the interleaved hold-up sessions already hold (earlier ones let the scene name the tile, so they
don't count), works out which tiles are furthest short
of `--target-holds`, and has you lay them all at once, one per spot (14 on the default layout; with more, a second lot when the
first is done). Each round the arm picks every tile still short once (pick, rest,
every pose with a small random nudge, rest, set it back down, `--frames` frames at each pose), so holds of different tiles
alternate. A tile is laid once: when one way up has its holds, one window asks you to turn round where they lie the ones short of the other, and
the arm goes on. Collected a tile at a time, its holds came in a row, and the scene named the tile better than its face did
(2026-11-06: 99% with the tile blacked out; `base_cam_train.py`'s control), so never collect one tile alone. Before each pickup the
overhead camera reads where the tile lies, so returns don't drift, and you're asked to straighten one only when it has strayed or
can't be read. A tile is laid one of two ways: as the layout's face-up tile would lie (flipped
sideways about its long edge, so the top of its picture stays at the same end), or that turned 180 degrees on the mat. The arm
can't turn a tile, so that is what decides the way up the camera sees, and which is which depends on the poses: after the first
hold of the session it shows you the photo and asks whether the picture reads right way up (`upright`) or upside down
(`turned`), and labels every later hold from that. A live RealSense window
shows where to lay the tiles: each one's outline, its name and, in yellow, the end where the picture's top goes (`--layout-top`
says which end of a spot a face-up layout tile's picture points to). Nothing turns green, since the detector can't see a back. A miss, a drop or an unreachable spot stops that tile and asks you, since nothing can
see where a face-down tile is. Esc during a pickup stops the policy. Photos go to
`sessions/<time>_holdup/photos/<NAME>/` with `holdup_shot` events, which `base_cam_train.py` reads.
Run `setup_check.py` first, and from the main checkout (sessions are per-checkout).
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from mahjong import camera, camera_poses, config, base_cam, base_cam_collect, drift_guard, kinematics, lay, layout, markers, privacy, scripted_aim, takeover
from mahjong.camera import grab_frames
from mahjong.face_down_rig import Rig, close_windows, guide, table_of
from mahjong.scripted_pick import ScriptedPick

STRAYED_M, STRAYED_DEG = 0.008, 10.0         # a tile further off its outline than this is a person's to straighten. Guesses: returns land about 3mm off
BLIND_PICKUPS = 2           # pickups going by memory (no RealSense, or no frames from it) before a person is asked: each return adds its error
LOW_POSE_M = 0.030          # the plan's floor for a pose's tip above the table (docs/face_down_plan.md, "What the base camera sees")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--empty", action="store_true", help="the safety pass: visit the saved poses with nothing in the jaws, no policy")
    p.add_argument("--tiles", default=None,
                   help="tiles to collect, comma separated (default: every tile name, flowers too; only the ones short of "
                        "--target-holds are laid, furthest short first)")
    p.add_argument("--target-holds", type=int, default=base_cam_collect.DEFAULT_TARGET_HOLDS,
                   help="holds per tile and way up to reach, counting every hold-up session (default %(default)s)")
    p.add_argument("--rounds", type=int, default=None,
                   help="at most this many pickups of each tile each way up in this run (default: all that are short)")
    p.add_argument("--layout", default=markers.ZONE_TEST_LAYOUT + markers.MOVED_SUFFIX,
                   help="the layout whose spots you lay tiles on (default %(default)s, where the arm is now)")
    p.add_argument("--spots", default=None,
                   help="spot ids to lay tiles on, one each, filled in this order (default: every spot of the layout, the far row's middle first)")
    p.add_argument("--max-misses", type=int, default=2,
                   help="misses in a row on a spot before the tile is given up for this run (default %(default)s)")
    p.add_argument("--poses", default=None, help="saved poses to visit, comma separated (default: the ones the reading scripts use, base_cam_collect.READ_POSES)")
    p.add_argument("--frames", type=int, default=3, help="frames saved at each pose (default %(default)s)")
    p.add_argument("--settle-s", type=float, default=1.0, help="seconds at a pose before its frames, for the tile to stop swinging (default %(default)s)")
    p.add_argument("--gap-s", type=float, default=0.25, help="seconds between a pose's frames (default %(default)s)")
    p.add_argument("--jitter-deg", type=float, default=base_cam_collect.DEFAULT_JITTER_DEG,
                   help="each pose is nudged by up to this many degrees of pan, wrist flex and wrist roll; 0 = exactly as taught (default %(default)s)")
    p.add_argument("--seed", type=int, default=0, help="seed of the nudges (default %(default)s)")
    p.add_argument("--layout-top", choices=("far", "near"), default="far",
                   help="which end of a spot the top of a face-up layout tile's picture points to, far = away from the robot "
                        "(default %(default)s); the window marks it TOP for the as-layout laying, the other end for rotated")
    p.add_argument("--no-view", action="store_true", help="no RealSense window: the terminal prompt only (--sim never opens one)")
    p.add_argument("--hover-lower-mm", type=float, default=None,
                   help="hover this many mm lower than the policy's own, as bench.py --hover-lower-mm (for a spot where it closes high)")
    p.add_argument("--policy", default=None, help="policy id (default: the registry's default), or scripted_pick: the pick with no learning, with the default layout only")
    p.add_argument("--no-look", dest="look", action="store_false", help=scripted_aim.NO_LOOK_HELP)
    p.add_argument("--sim", action="store_true", help="simulated arm, cameras and policy: no hardware")
    takeover.add_argument(p)
    p.set_defaults(script_ok=True)
    args = p.parse_args(argv)
    if args.policy == ScriptedPick.id:
        if not args.sim and args.layout != p.get_default("layout"):
            p.error(f"--policy {ScriptedPick.id} needs --layout {p.get_default('layout')}: where the arm goes for a place on the mat was measured there")
        if args.dagger_dataset or args.hover_lower_mm:
            p.error(f"--policy {ScriptedPick.id} goes to the tile itself: no --dagger-dataset or --hover-lower-mm")
    return args


def put_back_by_hand(rig, placement, spot, ask, why, prompt):
    """The tile has to go back on its spot by hand (a miss, a drop): the same window as when it was first laid, same TOP end,
    so it goes back as it was. Returns "" (back, go on), "s" or "q"; the terminal prompt `prompt` without the RealSense."""
    rig.laid(spot["id"])
    if rig.realsense is None:
        return ask(prompt).strip().lower()
    print(f"{why}\n  (the RealSense window shows where: Space/Enter when it is back, s skip this tile, q quit)")
    sign = base_cam_collect.top_end_sign(placement["laying"], rig.args.layout_top)
    answer = guide(rig.realsense, placement, spot, sign,
                   text=f"{why}: put {placement['tile']} back FACE DOWN on {spot['id']}, TOP end as marked")
    close_windows()
    return answer


def ask_view(rig, laying, frame, ask):
    """Once per session: show the first photo and ask what the camera sees, which fixes upright / turned for both layings.
    Returns the way up this laying shows, or None if the person quit."""
    path = rig.session.dir / "view_check.jpg"
    cv2.imwrite(str(path), privacy.blur_faces(frame)[0])        # the file is blurred; the window below is your own screen
    question = "Does the tile's picture read right way up (u) or upside down (d) in this photo? (q = quit)"
    in_window = not rig.args.sim and not rig.args.no_view
    if in_window:
        shown = frame.copy()
        cv2.putText(shown, question, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv2.imshow("base camera: the first hold", shown)
    print(f"First photo of the session: {path}")
    while True:
        if in_window:           # keys in the window: nothing else pumps it while the terminal waits
            key = cv2.waitKey(100) & 0xFF
            answer = chr(key) if key != 255 else ""
        else:
            answer = ask(question + ": ").strip().lower()
        if answer in ("u", "d"):
            break
        if answer in ("q", "\x1b"):
            close_windows()
            return None
    close_windows()
    rig.view_map = base_cam_collect.learn_view(laying, "upright" if answer == "u" else "turned")
    rig.session.event("holdup_view_map", view=rig.view_map, answered=answer, frame=path.name)
    print(f"So {laying} shows {rig.view_map[laying]} and the other laying shows "
          f"{rig.view_map[base_cam_collect.LAYINGS[1 - base_cam_collect.LAYINGS.index(laying)]]}.")
    return rig.view_map[laying]


def save_hold(rig, counters, pick, spot, tile, kind, frames, from_pose):
    session = rig.session
    hold = counters["holds"][(tile, kind)] = counters["holds"].get((tile, kind), 0) + 1
    counters["shots"] += 1
    files = base_cam.save_shot(session.dir, {"tile": tile, "kind": kind, "hold": hold}, frames)
    session.event("holdup_shot", **base_cam_collect.shot_event(
        tile, kind, hold, files, from_pose, shot=counters["shots"], spot=spot["id"], attempt_dir=pick["attempt"].name,
        grasp_clearance_m=pick["run"].get("grasp_clearance_m"), jitter_deg=rig.args.jitter_deg))
    print(f"{tile} {kind} hold {hold}: {len(frames)} frames from {len(set(from_pose))} pose(s) saved.")


def find_tile(rig, placement, spot, ask, counters):
    """Where the tile lies before a pickup, by the overhead camera with the arm at rest, so the return is aimed from there and errors don't add up.
    A person straightens one that has strayed or can't be found, until it's right; with no picture to go by, every BLIND_PICKUPS pickups. One a
    person has just put on its outline is taken to be there if the camera can't find it, but for the scripted pick, which can't see: that asks until it's read
    (--no-look: by memory). Returns (what Rig.pick is told of it, {} to go by memory; "" to go on, "s" or "q")."""
    flat = {"stack": {"level_m": 0.0, "beside_m": 0.0}} if rig.scripted else {}
    blind = rig.scripted and rig.args.look          # the script goes just where it's told
    if rig.scripted and not drift_guard.grips_ok(rig.policy, rig.arm, table_of(rig), ask, rig.session, rig.args.sim):
        return {}, "q"
    unseen, name = counters.setdefault("unseen", {}), spot["id"]        # pickups since a person or the camera last had each tile in place
    while True:
        xy, why, since = None, None, unseen.get(name, 0)
        seen = overhead_look(rig, placement, spot)
        if seen is None:
            if since >= BLIND_PICKUPS:
                why = f"{since} pickups by memory"
            elif blind:
                why = "the camera gave no picture"
        elif seen["read"].get("past"):
            why = seen["read"]["why"]
        elif seen["xy"] is None:
            if since or blind:
                why = f"the camera can't find it: {seen['read'].get('why', 'not read')}"
        else:
            xy = seen["xy"]
            off = math.dist(xy, rig.beside.get(name, spot["xy"]))       # from where it was set down, which can be beside its spot on purpose
            if off > STRAYED_M or abs(seen["turned_deg"]) > STRAYED_DEG:
                why = f"it lies {off * 1000:.0f} mm off, turned {seen['turned_deg']:+.0f} degrees"
        if why is None:
            unseen[name] = 1 if xy is not None else since + 1
            return flat if xy is None else {**flat, "aim_xy": xy, **({"yaw_deg": seen["yaw_deg"]} if rig.scripted else {})}, ""
        why = f"{placement['tile']} may have strayed ({why})"
        answer = put_back_by_hand(rig, placement, spot, ask, why,
                                  f"{why}. Straighten it on {name}, face down, the same way round, then Enter (s = skip this tile, q = quit): ")
        if answer in ("s", "q"):
            return {}, answer
        unseen[name] = 0


def overhead_look(rig, placement, spot):
    """How the spot's tile lies in a picture taken now (lay.flat), or None with no RealSense or no frames."""
    table = None if rig.scripted and not rig.args.look else table_of(rig) if rig.scripted else rig.realsense       # the script's look doesn't need the window
    if table is None:
        return None
    if rig.scripted and rig.args.sim:           # the sim's tiles lie face up: turned over for the look to find
        for tile in rig.mat.tiles:
            tile["back_up_m"] = 0.0
    try:
        for _ in range(2):          # one may have been waiting since before the arm was out of it
            table.snapshot()
        seen = lay.flat(lay.pictures(table), rig.beside.get(spot["id"], spot["xy"]), spot.get("yaw_deg") or 0.0, True,
                        table.intrinsics, table.T_cam_to_base, saved=True)
    except RuntimeError as exc:         # frames that didn't come: by memory, as Rig.look
        print(f"  The RealSense gave no picture ({exc}).")
        return None
    rig.session.event("holdup_look", tile=placement["tile"], spot=spot["id"], **seen)
    return seen


def do_placement(rig, rng, placement, spot, ask, counters):
    """Pick the laid tile up `holds` times, showing it each time. Returns "ok", "skip" or "quit"."""
    tile, laying = placement["tile"], placement["laying"]
    session = rig.session
    done = misses = 0
    camera_reruns = camera.RERUNS
    while done < placement["holds"]:
        aim, answer = find_tile(rig, placement, spot, ask, counters)
        if answer:
            return "quit" if answer == "q" else "skip"
        pick = rig.pick(tile, spot, **aim)
        if pick.get("unreachable"):
            session.event("holdup_pick", tile=tile, spot=spot["id"], success=False, reason="unreachable")
            print(f"{spot['id']} is out of the hover's reach: skipping this tile.")
            return "skip"
        run = pick["run"]
        session.event("holdup_pick", tile=tile, spot=spot["id"], spot_xy=spot["xy"], attempt_dir=pick["attempt"].name,
                      success=pick["holding"], stop_reason=run["stop_reason"], grasp_clearance_m=run.get("grasp_clearance_m"),
                      gripper_command=pick["gripper_command"], gripper_measured=pick["gripper_measured"],
                      policy=rig.policy.id, hover_clearance_m=pick["hover"]["clearance_m"],
                      **({"arm_lost": True} if pick.get("arm_lost") else {}))
        if (run["stop_reason"] == "camera" or pick.get("arm_lost")) and not pick["holding"]:
            if run["stop_reason"] == "camera":
                from mahjong import hardware
                rig.wrist = hardware.reopen_wrist_camera(rig.wrist)
            if pick.get("arm_lost"):      # a person was at the prompt: as often as it happens
                print("The arm stopped answering: trying this pickup again.")
                continue
            if camera_reruns:       # once per try, as the bench does; a camera that keeps tearing reopens with no prompt
                camera_reruns -= 1
                print("The wrist camera dropped out, tore or went blank and was reopened: trying this pickup again.")
                continue
            print("The wrist camera failed again: counted as a miss.")
        camera_reruns = camera.RERUNS
        if not pick["holding"]:
            misses += 1
            if misses >= rig.args.max_misses:       # a spot the policy can't pick from stalls the whole run (S8, 2026-11-05)
                session.event("holdup_gave_up", tile=tile, spot=spot["id"], misses=misses)
                print(f"{tile}: missed {misses} times in a row on {spot['id']}: giving this tile up for this run. Take it off "
                      f"{spot['id']}. If the spot keeps failing, name the others with --spots.")
                return "skip"
            answer = put_back_by_hand(
                rig, placement, spot, ask, f"{tile}: missed (stop: {run['stop_reason']})",
                f"{tile}: missed (stop: {run['stop_reason']}). Check the tile on {spot['id']} (face down, where it was). "
                "Enter = try again, s = skip this tile, q = quit: ")
            if answer == "q":
                return "quit"
            if answer == "s":
                return "skip"
            counters["unseen"][spot["id"]] = 0
            continue
        misses = 0
        frames, from_pose, problem = rig.show(rng)
        holding = placed = asked = None
        if problem:
            rig.arm.rest()
            session.event("holdup_stopped", tile=tile, reason=problem)
            holding = rig.arm.holding()[0]
            print(f"Stopped: {problem}." + (" The jaws still read as holding it." if holding else " Find the tile before going on."))
        else:
            placed, asked, where = rig.set_down(pick, spot, ask=ask)        # before the question, so the arm isn't left holding while you look
            if placed is None:
                session.event("holdup_stopped", tile=tile, reason="return out of reach")
                print("Couldn't set the tile back down (out of reach): it is still in the jaws.")
        if frames:
            kind = rig.view_map[laying] if rig.view_map else ask_view(rig, laying, frames[0], ask)
            if kind is None:
                return "quit"
            save_hold(rig, counters, pick, spot, tile, kind, frames, from_pose)
        if problem:
            answer = "q" if holding else put_back_by_hand(
                rig, placement, spot, ask, f"Stopped: {problem}",
                "Enter = carry on once the tile is back face down on its spot, s = skip this tile, q = quit: ")
            if holding:
                return "quit"           # putting it down is the return below, not a recovery from here
            return "quit" if answer == "q" else "skip" if answer == "s" else "ok"
        if placed is None:
            return "quit"
        session.event("holdup_return", tile=tile, asked_xy=list(asked), attempt_dir=pick["attempt"].name, **where, **placed)
        done += 1
    return "ok"


def ask_all(rig, laid, laying, where, title, how, done, skip, ask):
    """Asks a person to do something to every tile at once: one RealSense window with each outlined and named, or the terminal. Returns "", "s" or "q"."""
    names = ", ".join(f"{spot['id']} {tile}" for spot, tile in laid)
    text = f"[{where}] {title}: {names}\n  {how}"
    if rig.realsense is None:
        answer = ask(f"{text}\n  Enter when all are {done} (s = {skip}, q = quit): ").strip().lower()
        return answer if answer in ("s", "q") else ""
    print(f"{text}\n  (the RealSense window shows each: Space/Enter when all are {done}, s = {skip}, q = quit)")
    rs, sign = rig.realsense, base_cam_collect.top_end_sign(laying, rig.args.layout_top)
    answer = guide(rs, {"tile": "", "laying": laying}, {**laid[0][0], "id": ""}, None, text=f"[{where}] {title}\nYellow end = the top of the picture",
                   overlay=lambda frame: base_cam_collect.mark_tiles(frame, laid, rs.intrinsics, rs.T_cam_to_base, sign))
    close_windows()
    return answer


def lay_group(rig, group, laying, spots, where, ask):
    """Asks for the group's tiles to be laid face down, all at once. Returns ([(spot, tile)], answer)."""
    laid = list(zip(spots, group["tiles"]))
    answer = ask_all(rig, laid, laying, where, f"Lay {'these ' + str(len(laid)) + ' tiles' if len(laid) > 1 else 'this tile'} FACE DOWN",
                     base_cam_collect.lay_text(laying), "laid", "skip these tiles", ask)
    if not answer:
        for spot, _ in laid:
            rig.laid(spot["id"])
    return laid, answer


def turn_group(rig, laid, laying, where, ask):
    """Asks once for these tiles to be turned round where they lie. Returns "" (go on), "s" (leave this way up out) or "q"."""
    answer = ask_all(rig, laid, laying, where, "Turn each of these 180 degrees where it is, still FACE DOWN",
                     "Leave any other tile as it is.", "turned", "leave this way up out", ask)
    if not answer:
        for spot, _ in laid:
            rig.laid(spot["id"])
    return answer


def left_alone(group, laid):
    """Whether just one tile of a group of several is still in it. Says so."""
    if len(laid) != 1 or len(group["tiles"]) < 2:
        return False
    print(f"Only {laid[0][1]} is left of this group, and a tile alone isn't collected (the light and the room would name it): on to the next. "
          "A next run picks up what's still short.")
    return True


def run_rounds(rig, rng, group, laying, laid, ask, counters):
    """Each round picks every laid tile that's still short this way up once, so holds of different tiles alternate, until none is. A tile given
    up (misses, out of reach, skipped) is out for good, and a tile left on its own isn't collected: alone, its holds come in a row.
    Returns the (spot, tile)s still on the mat, or None to quit."""
    counters["unseen"] = {}         # just laid, or turned, on their outlines
    got, last, n = {tile: 0 for _, tile in laid}, None, 0

    def short(tile):
        return got[tile] < base_cam_collect.rounds_for(group["missing"][tile], laying, rig.view_map, rig.args.rounds)
    while True:
        at = {tile: spot for spot, tile in laid}
        due = {t for t in at if short(t)}
        if not due:
            return laid
        for tile in base_cam_collect.next_round(list(at), due, last, n):
            if tile in due and not short(tile):         # the first photo has just said this way up isn't what it's short of
                continue
            result = do_placement(rig, rng, {"tile": tile, "laying": laying, "holds": 1}, at[tile], ask, counters)
            if result == "quit":
                return None
            if result == "skip":
                laid = [kept for kept in laid if kept[1] != tile]
                if left_alone(group, laid):
                    return []
                if len(due) == 1:           # the one picked in between is gone: another has to be, before the short one again
                    break
                continue
            got[tile] += 1
            last = tile
        n += 1


def collect_group(rig, rng, group, spots, where, ask, counters):
    """One group of tiles, laid once: every hold one way up, then the ones short of the other turned round once. False if a person quit."""
    laid = None
    for laying in base_cam_collect.LAYINGS:
        rounds = {t: base_cam_collect.rounds_for(m, laying, rig.view_map, rig.args.rounds) for t, m in group["missing"].items()}
        if not any(rounds.values()):            # this way up isn't short
            continue
        if laid is None:
            laid, answer = lay_group(rig, group, laying, spots, where, ask)
        else:
            to_turn = base_cam_collect.next_round([t for _, t in laid], {t for t, need in rounds.items() if need})      # one alone takes another with it
            laid = [kept for kept in laid if kept[1] in to_turn]
            if not laid:
                return True
            answer = turn_group(rig, laid, laying, where, ask)
        if answer:
            return answer != "q"
        counters["laid"] = counters.get("laid", 0) + 1
        rig.session.event("holdup_arrangement", n=counters["laid"], laying=laying, rounds=max(rounds.values()),
                          tiles={spot["id"]: tile for spot, tile in laid})
        laid = run_rounds(rig, rng, group, laying, laid, ask, counters)
        if laid is None:
            return False
    return True


def empty_pass(rig, ask):
    """Visit each saved pose with nothing in the jaws, one Enter at a time; save a base and a wrist frame at each."""
    out = rig.session.dir / "dry_run"
    out.mkdir(exist_ok=True)
    limits = rig.arm.joint_limits()
    print(f"{len(rig.pose_list)} pose(s). The jaws hold nothing; the gripper stays as it is.")
    tiles = []
    for name in rig.pose_list:
        entry = camera_poses.get(name)
        pose = entry["pose"]
        tip = kinematics.pincer_tip(pose)
        up = kinematics.tip_clearance(pose)
        reach = float(np.hypot(tip[0] - kinematics.SHOULDER_PAN_X, tip[1]))
        margin = min(min(pose[j] - limits[j][0], limits[j][1] - pose[j]) for j in config.ARM_JOINTS)
        flag = f"  <-- under {LOW_POSE_M * 1000:.0f}mm" if up < LOW_POSE_M else ""
        print(f"{name}: tip x {tip[0] * 100:+.1f} y {tip[1] * 100:+.1f} cm, {up * 1000:.0f}mm above the table, "
              f"{reach * 100:.0f}cm from the shoulder, nearest joint limit {margin:.0f} deg{flag}")
        answer = ask("  Enter = move there, s = skip, q = stop: ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            continue
        rig.arm.go_to_pose(pose)
        rig.arm.sleep(rig.args.settle_s)
        base, wrist = (grab_frames(c, 1) for c in (rig.base, rig.wrist))
        base = [privacy.blur_faces(frame)[0] for frame in base]     # the base camera sees the room
        for label, got in (("base", base), ("wrist", wrist)):
            if got:
                cv2.imwrite(str(out / f"{name}_{label}.jpg"), got[0])
        tiles.append(np.hstack([cv2.resize(g[0], (320, 240)) for g in (base, wrist) if g]) if base or wrist else None)
        rig.session.event("holdup_empty_pose", pose=name, tip_xyz_m=[float(v) for v in tip], tip_above_table_m=float(up),
                          reach_m=reach, joint_margin_deg=float(margin), base_frame=bool(base), wrist_frame=bool(wrist))
        rig.arm.rest()          # each pose is reached from rest, as in a run
    sheet = [t for t in tiles if t is not None]
    if sheet:
        cv2.imwrite(str(rig.session.dir / "dry_run_sheet.jpg"), np.vstack(sheet))
        print(f"Base (left) and wrist (right) frames: {out}, one sheet at {rig.session.dir / 'dry_run_sheet.jpg'}")


def main(argv=None, ask=input):
    args = parse_args(argv)
    privacy.require()           # the weights that blur faces in the base camera's photos: before any hardware
    if args.hover_lower_mm is not None and not -15 <= args.hover_lower_mm <= 10:
        raise SystemExit("--hover-lower-mm is from -15 (higher) to 10 (lower): the settle only goes 10mm under the hover's offset")
    layout_spots = {s["id"]: s for s in layout.load(args.layout)["spots"]}
    spot_ids = ([s.strip() for s in args.spots.split(",") if s.strip()] if args.spots
                else base_cam_collect.default_spots(layout_spots))
    if len(set(spot_ids)) < len(spot_ids):
        raise SystemExit("--spots names a spot twice")
    unknown = [s for s in spot_ids if s not in layout_spots]
    if unknown:
        raise SystemExit(f"layout {args.layout} has no spot {', '.join(unknown)} (has: {', '.join(layout_spots)})")
    spots = [layout_spots[s] for s in spot_ids]
    names = [n.strip() for n in args.poses.split(",")] if args.poses else base_cam_collect.read_poses()
    for n in names:
        camera_poses.get(n)             # a wrong name fails before any hardware
    tiles = (list(dict.fromkeys(t.strip().upper() for t in args.tiles.split(",") if t.strip())) if args.tiles
             else list(base_cam_collect.DEFAULT_TILES))
    unknown = [t for t in tiles if t not in base_cam_collect.DEFAULT_TILES]
    if unknown:
        raise SystemExit(f"not a tile name: {', '.join(unknown)} (names: {', '.join(base_cam_collect.DEFAULT_TILES)})")
    if args.rounds is not None and args.rounds < 1:
        raise SystemExit("--rounds has to be at least 1")
    if not args.empty and len(tiles) > 1 and len(spots) < 2:
        raise SystemExit("--spots needs two or more spots: with one, each tile's holds come in a row, and the light and the room name the tile")
    plan = [] if args.empty else base_cam_collect.arrangements(
        base_cam_collect.wanted(tiles, base_cam_collect.hold_counts(), args.target_holds), tiles, len(spots))
    if not args.empty and not plan:
        return print(f"Every tile in {', '.join(tiles)} already has {args.target_holds} holds each way up: nothing to collect.")
    if plan:
        spots = spots[:max(len(g["tiles"]) for g in plan)]          # a spot with no tile on it is no neighbour to keep clear of
    rig = Rig(args, spots, names)
    rng = base_cam_collect.rng_for(args.seed)
    counters = {"shots": 0, "holds": {}}
    try:
        if args.empty:
            rig.open_session("holdup_dry")
            empty_pass(rig, ask)
            return rig.session.dir
        conditions = base_cam.ask_lighting(ask)
        rig.open_session("holdup")
        rig.session.conditions = conditions
        pickups = [{k: [base_cam_collect.rounds_for({k: m[k]}, None, None, args.rounds) for m in g["missing"].values()] for k in base_cam.KINDS} for g in plan]
        rig.session.event("holdup_conditions", conditions=conditions, shots=sum(sum(n) for g in pickups for n in g.values()),
                          source="arm", poses=names, jitter_deg=args.jitter_deg, target_holds=args.target_holds,
                          spots=[s["id"] for s in spots], order="interleaved")
        print("To collect: " + ("all the tiles laid at once" if len(plan) == 1 else f"{len(plan)} lots of tiles (there are {len(spots)} spots)")
              + ". You lay a lot once, and turn it round once:")
        for i, (g, n) in enumerate(zip(plan, pickups)):
            print(f"  {i + 1}. {len(g['tiles'])} tile(s), about {sum(map(sum, n.values()))} pickups: "
                  + ", ".join(f"{t} ({' + '.join(f'{count[at]} {k}' for k, count in n.items())})" for at, t in enumerate(g["tiles"])))
        if len(plan) > 1:
            print("  Quit any time (q): the next run counts what's saved and carries on")
        rig.arm.rest()
        if rig.scripted and drift_guard.camera_ok(rig.arm, table_of(rig), ask, rig.session, args.sim) == "quit":       # it goes just where the camera says
            plan = []
        for i, group in enumerate(plan, 1):
            if not collect_group(rig, rng, group, spots, f"{i}/{len(plan)}", ask, counters):
                break
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        folder = rig.session.dir if rig.session else None
        try:
            rig.close()
        finally:                # a device that failed to close still leaves the count and an ended session
            if rig.session:
                rig.session.event("holdup_done", shots_taken=counters["shots"])
                print(f"{counters['shots']} hold(s) saved in {folder}" + ("" if args.empty else
                      "\nScore a reader trained on them: python scripts/base_cam_train.py (--history lists every result)"))
                rig.session.close()
    return folder


if __name__ == "__main__":
    main()
