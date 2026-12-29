"""Face-down play on the arm: the robot reads its own face-down hand, then plays turns from the wall until a win or the wall
runs out. Built on the crude run's turn (mahjong/crude_run.py), with every tile found by its saved position.

    python scripts/play_face_down.py                         # even-hand13-fwd, the wall at L2 (wall-stations-fwd); you check the hand and every draw
    python scripts/play_face_down.py --unattended            # the reader's name is taken: you only lay the hand and feed the wall
    python scripts/play_face_down.py --unattended --reveal   # the quick start: lay the 13 FACE UP, check the names once, turn them over
    python scripts/play_face_down.py --resume                # carry on the latest hand from its last finished turn
    python scripts/play_face_down.py --end-check             # the end check the latest hand never got (a stop there), no hardware
    python scripts/play_face_down.py --report                # the latest hand's reads against your review of its photos
    python scripts/play_face_down.py --policy scripted_pick  # the pick with no learning: the overhead camera looks before each pick
    python scripts/play_face_down.py --sim                   # simulated arm and cameras, no hardware

1. A RealSense window outlines the 13 slots (green), the wall's station (blue, --station) and the drop zone (orange, kept
   clear). Lay any 13 tiles GREEN side up on the outlines, and the wall: --wall-stacks stacks of 2 from the station outward.
2. The arm picks up each slot's tile, holds it up to the base camera at the reading pose (base_cam_collect.READ_POSES), and puts it back on its slot.
   --reveal instead: lay the 13 FACE UP. The overhead camera names them all at once, you check the names against the table (step 3,
   --unattended too), then turn them over where they lie, and a scan checks every slot shows a back. The arm picks none of them up.
3. You check the 13 names in one window (Enter, or the wrong ones as S3=5C S9=EW). A hand with five of a tile isn't taken.
4. Each turn: you push the wall's next stack onto the station when asked (once the station is empty; e there = the wall's empty, end
   the hand). The arm draws the top tile, then the bottom one (a stack is taken to be two high; one that's only one high it finds out and goes lower), shows it, and you confirm its name with the tile still in the
   jaws. game.py chooses the discard: the drawn tile goes from the base camera straight to the container, or it's set on the
   drop zone, a hand tile goes and the drawn tile takes its slot. Where the photos can't name it for you (X, --no-view, no
   read), it's set on the drop zone for you to look at. After the turn: Enter, a correction (S3=5C), `end`, or a note of what went wrong.
5. At the end, turn the 13 over and check them against the robot's hand: a tile it had wrong is a silent error.

A read under --reshow-below is no name, attended or not: a tile gripped badly can have its back to the camera, and the reader
still says something. The arm sets the tile down (a drawn one on the drop zone), picks it up again and shows it again,
once, and then a person names it from the last look's photos, which are saved as any hold's are. X there says the face isn't
visible: they're dropped, and the person looks at the tile itself (--no-view too).

--unattended: the reader's name is taken, and none is asked but for a tile it still can't read after that. Play goes on with a
read that makes a fifth copy (logged). What else asks: the wall's feed, and a step the arm couldn't do (a pick missed twice, a
tile lost), which a person has to put right. It needs a reader. Silent
wrong names are possible by design (the owner's choice, 2026-11-17), so they are caught after the hand: an unattended hand
counts toward play-ready (2026-11-20) once every hold is reviewed (base_cam_review.py --play, then --report) and the end check
matched. A wrong name found there is a silent error and stops play.

Every hold's photos are saved as the reader's training photos, filed under the name the hand used, and wait out of training
until you review them (python scripts/base_cam_review.py --play). --report then scores every read against your review,
discards too, and lists the discards a wrong read changed. Results in sessions/<time>_play_fd/: the crude run's events,
fd_* events, holdup_shot events and photos/, checkpoint.json, play_fd_summary.json. Run setup_check.py first, and from the
main checkout.
"""
import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from mahjong import (base_cam, base_cam_collect, config, crude_run, desk_video, drift_guard, hardware, face_down_play, face_down_rig, game, hand_view,
                     interventions, lay, layout, markers, play_log, privacy, return_place, takeover, wall_test)
from mahjong.identity import Votes, parse_fixes
from mahjong.perception import drain_stdin, sees_backs
from mahjong.scripted_pick import ScriptedPick, met_nothing
from mahjong.session import Session, is_sim, read_events

LAY_WINDOW = "lay the hand and the wall (RealSense view)"
ZONE = play_log.ZONE.upper()     # what a person types for the drop zone in the end check: a win's drawn tile lies there


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layout", default=markers.PLAY_LAYOUT + markers.MOVED_SUFFIX, help="the hand's 13 slots (default %(default)s)")
    p.add_argument("--station", default="L2", help="the wall's station in --wall-layout (default %(default)s)")
    p.add_argument("--wall-layout", default=wall_test.MOVED_LAYOUT, help=wall_test.LAYOUT_HELP)
    p.add_argument("--wall-stacks", type=int, default=4, help="stacks of 2 to lay the wall with at the start (default %(default)s)")
    p.add_argument("--top-back-mm", type=float, default=0.0, help="a top tile's hover starts this much nearer the robot (default %(default)s)")
    p.add_argument("--unattended", action="store_true", help="take the reader's names: what's asked is the wall's feed, steps the arm couldn't do, and tiles it "
                                                                   "can't read after another try")
    p.add_argument("--reveal", action="store_true",
                   help="lay the starting hand FACE UP: the overhead camera names all 13 at once, you check them and turn them over, and the "
                        "arm doesn't pick each one up to read it (works with --unattended)")
    p.add_argument("--reshow-below", type=float, default=face_down_play.RESHOW_BELOW,
                   help="a read under this confidence is no name: the tile is set down, picked up again and shown again (default %(default)s)")
    p.add_argument("--resume", nargs="?", const="latest", default=None, metavar="SESSION",
                   help="carry on a hand (default: the latest) from its last finished turn; the tiles stay where they are")
    p.add_argument("--end-check", nargs="?", const="latest", default=None, metavar="SESSION",
                   help="do the end check a finished hand (default: the latest) never got, e.g. the script stopped at it: no hardware")
    p.add_argument("--on-my-word", default=None, metavar="WHY",
                   help="with --end-check: take the hand as right without turning the tiles over, and log why (they're gone, say)")
    p.add_argument("--report", nargs="?", const="latest", default=None, metavar="SESSION",
                   help="score a hand's reads (default: the latest) against your review of its photos, and stop: no hardware")
    p.add_argument("--policy", default=None, help="policy id (default: the registry's default), or scripted_pick: the pick with no learning, "
                   "with the default layouts only")
    p.add_argument("--no-look", dest="look", action="store_false",
                   help="scripted_pick: don't look with the overhead camera where each tile lies before its pick: go by its saved place")
    p.add_argument("--no-view", action="store_true", help="no windows: the hand to lay and the hand check in the terminal only")
    p.add_argument("--record-desk", action="store_true",
                   help="keep a slow video of the desk from the RealSense (desk.mp4, 2 fps) for scripts/game_video.py")
    p.add_argument("--via-rest", action="store_true", help=crude_run.VIA_REST_HELP)
    p.add_argument("--sim", action="store_true", help="simulated arm, cameras and policy: no hardware")
    takeover.add_argument(p)
    p.set_defaults(script_ok=True, empty=False, hover_lower_mm=None, frames=1, settle_s=1.0, gap_s=0.25, jitter_deg=0.0, stacked=True)     # what face_down_rig's Rig and crude_run's Run read
    args = p.parse_args(argv)
    if args.on_my_word is not None and (args.end_check is None or not args.on_my_word.strip()):
        p.error("--on-my-word goes with --end-check and says why")
    if args.reveal and any(a is not None for a in (args.resume, args.end_check, args.report)):
        p.error("--reveal starts a new hand: not with --resume, --end-check or --report")
    if args.policy == ScriptedPick.id:
        fwd = markers.PLAY_LAYOUT + markers.MOVED_SUFFIX, wall_test.MOVED_LAYOUT
        if (args.layout, args.wall_layout) != fwd:
            p.error(f"--policy {ScriptedPick.id} needs --layout {fwd[0]} --wall-layout {fwd[1]}: where the arm goes for a place on the mat was measured there")
        if args.dagger_dataset or args.top_back_mm:
            p.error(f"--policy {ScriptedPick.id} goes to the tile itself: no --dagger-dataset or --top-back-mm")
    return args


def play_sessions():
    return sorted(config.SESSIONS.glob(f"*_{face_down_play.PLAY_KIND}"))


def find_session(arg, need_checkpoint=False, sim=None):
    if arg != "latest":
        folder = Path(arg) if Path(arg).is_dir() else config.SESSIONS / arg
        if not folder.is_dir():
            raise SystemExit(f"no session {arg}")
        return folder
    folders = [f for f in play_sessions() if (not need_checkpoint or (f / "checkpoint.json").exists())
               and (sim is None or is_sim(f) == sim)]
    if not folders:
        raise SystemExit(f"no face-down play session{' with a checkpoint' if need_checkpoint else ''} under {config.SESSIONS}")
    return folders[-1]


def read_checkpoint(arg, sim=None):
    """(session folder, its checkpoint) of the hand named, or the latest with one (sim: the latest simulated or real one)."""
    folder = find_session(arg, need_checkpoint=True, sim=sim)
    if arg == "latest":     # the table holds the last hand laid: a newer one that stopped early has no checkpoint
        newer = [f for f in play_sessions() if f.name > folder.name and is_sim(f) == bool(sim)
                 and next((e.get("resumed_from") for e in read_events(f) if e["type"] == "session_start"), None) != folder.name]
        if newer:
            raise SystemExit(f"{newer[-1].name} is newer than the latest hand with a checkpoint, {folder.name}: if that's the "
                             f"one you mean, name it")
    state = json.loads((folder / "checkpoint.json").read_text()) if (folder / "checkpoint.json").exists() else None
    if state is None:
        raise SystemExit(f"{folder.name} has no checkpoint.json: it stopped before the hand was checked, so start a new one")
    return folder, state


def load_checkpoint(arg, sim=False):
    """The hand --resume carries on."""
    folder, state = read_checkpoint(arg, sim=sim)
    if state["phase"] != "play":
        ended = any(e["type"] == "hand_end" for e in read_events(folder))
        raise SystemExit(f"{folder.name}'s hand is over ({state['phase']})"
                         + ("" if ended else f": its end check never ran, do it with --end-check {folder.name}"))
    return folder, state


def check_same_table(folder, args):
    """A resumed hand and its wall are still where they were laid, and --resume may show no window: the layout and the station
    have to be the stopped session's, not today's defaults. The slots have the same names in even-hand13 and even-hand13-fwd,
    where one's S2 is 3mm from the other's S1. A session with no wall_layout is from before there were two."""
    start = next(e for e in read_events(folder) if e["type"] == "session_start")
    layout_then, station_then = start.get("wall_layout", wall_test.LAYOUT), start.get("station", args.station)
    hand_then = start.get("layout", args.layout)
    if (hand_then, layout_then, station_then) != (args.layout, args.wall_layout, args.station):
        raise SystemExit(f"{folder.name}'s hand was laid on {hand_then}, its wall at {station_then} of {layout_then}: "
                         f"resume with --layout {hand_then} --wall-layout {layout_then} --station {station_then}")


class Player(crude_run.Run):
    """One hand: the crude run's turn, a hand the arm reads for itself, no end until a win or the wall runs out."""

    def __init__(self, rig, args, ask, slots, station, zone_spot, reader, boxes, window=None):
        super().__init__(rig, args, ask, slots, {}, station, zone_spot, reader, boxes)
        self.unattended, self.window = args.unattended, window
        self.shots, self.holds, self.corrected, self.registered = 0, {}, 0, 0
        self.wall_left = 2          # tiles on the station: a stack is taken to be two high until a draw finds it isn't
        self.wall_read = False      # whether the camera placed the stack the last wall pick went for
        self.phase = "register"
        self.unsure = None          # the reader's last answer, when it was too unsure to be a name
        self.regrips = 0            # how often the tile being read has been picked up again for another look
        self.view_emptied = None    # the slot already empty (`emptied`) when they were taken
        self.view, self.moved = None, set()     # the overhead pictures the scripted pick goes by, and the spots with a tile set down since

    # --- where the scripted pick is told to go ---

    def look_over(self):
        """Pictures of the whole table, with the arm parked out of the way: good for every tile not touched since."""
        self.rig.arm.rest()
        table = face_down_rig.table_of(self.rig)
        for _ in range(2):          # one may have been waiting since before the arm was out of it
            table.snapshot()
        self.view, self.moved, self.view_emptied = lay.pictures(table), set(), self.emptied

    def sim_table(self, layer):
        """The sim's mat has one tile to a spot, face up: turned over for the look to find, with another on the wall for each draw."""
        mat, at = self.rig.mat, tuple(self.station["xy"])
        if mat.nearest(*at, within_m=0.03) is None:
            mat.tiles.append({"tile_name": "5C", "xy": list(at), "yaw_deg": self.station.get("yaw_deg") or 0.0})
        wall = mat.nearest(*at, within_m=0.03)
        for tile in mat.tiles:
            tile["back_up_m"] = wall_test.LEVEL_M[layer] if tile is wall else 0.0

    def aim(self, step, spot, layer, again):
        """For the scripted pick, which can't see: what the tile lies on, and where and how it lies. A policy is told nothing."""
        if not self.rig.scripted:
            return {}
        if layer != "flat" and self.args.look:
            self.rig.session.event("fd_wall_look", turn=self.turn_no, step=step, layer=layer)     # a stop from here on: the wall's been fed
        if not drift_guard.grips_ok(self.rig.policy, self.rig.arm, face_down_rig.table_of(self.rig), self.asked_about_the_camera, self.rig.session, self.args.sim):
            self.quitting = True
            return None
        if self.args.sim:
            self.sim_table(layer)
        if layer != "flat":
            self.wall_read = False
            stack = {"level_m": wall_test.LEVEL_M[layer], "beside_m": config.TILE_THICKNESS_M if layer == "bottom" else 0.0}
            if not self.args.look:
                return {"stack": stack}
            if self.view is None or again:
                self.look_over()
            asked = []
            seen = face_down_rig.look_at_wall(self.rig, spot, layer, lambda text: (asked.append(text), self.ask(text))[1])
            if asked:
                self.view = None        # a person moved the wall, beside S1 and S2
            if seen is None:
                self.quitting = True
                return None
            placed = seen["across_m"] is not None and not seen["far"]
            self.wall_read = placed and (self.args.sim or seen.get("along_m") is not None or spot["id"] not in lay.WALL_ALONG_AT)       # not a "g"
            return {"stack": stack, "aim_xy": seen["xy"]}
        flat = {"stack": {"level_m": 0.0, "beside_m": 0.0}}
        if not self.args.look:
            return flat
        table, looked_again = face_down_rig.table_of(self.rig), False
        while True:
            if again or self.view is None or spot["id"] in self.moved:
                self.look_over()
            left = self.rig.beside.get(spot["id"], spot["xy"])          # looked for where it was set down
            zone = spot["id"] == markers.ZONE_ID
            taken = self.beside_zone(table) if zone else []
            seen = lay.flat(self.view, left, spot.get("yaw_deg") or 0.0, True, table.intrinsics, table.T_cam_to_base, saved=True,
                            **({"reach_m": lay.ZONE_REACH_M, "taken": [at for _, at in taken]} if zone else {}))
            tight = self.no_room_for_jaws(seen, taken) if zone and seen["xy"] and not seen["read"].get("past") else None
            self.rig.session.event("lay_check", turn=self.turn_no, step=step, spot=spot["id"], layout_yaw_deg=spot.get("yaw_deg") or 0.0, **seen)
            why = seen["read"].get("why")
            if seen["xy"] and not seen["read"].get("past") and not tight:
                self.hover_over(spot, seen, left)
                off = math.dist(seen["xy"], spot["xy"]) * 1000
                print(f"  {spot['id']}'s tile lies {off:.0f} mm off its place" + (f", turned {seen['turned_deg']:+.0f} degrees" if seen["turned_deg"] else ""))
                return {**flat, "aim_xy": seen["aim_xy"], "yaw_deg": seen["yaw_deg"]}
            if zone and not tight and not looked_again:         # one more picture before a person is called
                looked_again = again = True
                continue
            if zone:
                self.keep_view(spot["id"])
            # 1 of 2,600 saved readings of a back in a slot (2026-12-27): something is likely wrong there, so not gone for blind
            drain_stdin()
            why = tight or why
            answer = self.ask((f"The arm can't get its jaws round the tile on the {spot['id']}: {tight}. " if tight else f"The camera can't tell where {spot['id']}'s tile lies ({why}). ")
                              + "Lay it straight on its place, then Enter to look again "
                              f"(g = go to {'it' if tight else 'its saved place'} anyway, h = do this one by hand, q = quit): ").strip().lower()
            if answer == "g" and tight:         # it's known where it lies
                self.broke(step, f"{spot['id']} gone to with little room ({tight})")
                self.hover_over(spot, seen, left)
                return {**flat, "aim_xy": seen["aim_xy"], "yaw_deg": seen["yaw_deg"]}
            if answer == "g":
                self.broke(step, f"{spot['id']} not read from above ({why}): gone to by its saved place")
                return flat
            if answer in ("h", "q"):
                self.quitting = answer == "q"
                return None
            self.broke(step, f"{spot['id']}'s tile straightened ({why})", by_hand=True)
            self.rig.laid(spot["id"])
            again = True

    def asked_about_the_camera(self, text):
        """ask, for drift_guard: whatever they moved, the pictures from before it are no good."""
        answer = self.ask(text)
        self.reached_in()
        return answer

    def hover_over(self, spot, seen, left):
        """The hover starts over the zone's tile, not over where it was meant to land (`left`), when that's far off it."""
        if spot["id"] == markers.ZONE_ID and math.dist(seen["xy"], left) > lay.HOVER_OVER_M:
            self.rig.beside[spot["id"]] = list(seen["xy"])

    def beside_zone(self, table):
        """How the hand's tiles near the drop zone lie in this look: [(slot, (xy, yaw_deg))]. One the look can't place is taken to lie where it was last
        put, and one turned too far to say how counts lying both ways (as return_place.read_turns). The slot emptied for the zone's tile counts only in a
        picture from before that, and only if it's read: in a later one, a tile near it is the zone's own."""
        out = []
        for spot in self.spot_of.values():
            emptied = spot["id"] == self.emptied
            if math.dist(spot["xy"], self.zone_spot["xy"]) > return_place.NEAR_M or emptied and self.view_emptied == self.emptied:
                continue
            yaw = spot.get("yaw_deg") or 0.0
            at = self.rig.beside.get(spot["id"]) or self.rig.where.get(spot["id"]) or spot["xy"]
            seen = lay.flat(self.view, at, yaw, True, table.intrinsics, table.T_cam_to_base, saved=True)
            if seen["xy"] or not emptied:
                at = list(seen["xy"] or at)
                out += [(spot["id"], (at, seen["yaw_deg"]))] + ([(spot["id"], (at, seen["yaw_deg"] + 90.0))] if seen["read"].get("past") else [])
        return out

    def no_room_for_jaws(self, seen, taken):
        """Why the jaws don't go down round the zone's tile without landing on one beside it, or None. A near thing is gone for: the script feels
        what it comes down on, and lifts without closing."""
        there = [(slot, at) for slot, at in taken if slot != self.emptied]
        room, which = return_place.jaw_room(seen["xy"], seen["yaw_deg"], [at for _, at in there])
        slot = None if which is None else there[which][0]
        self.rig.session.event("zone_room", turn=self.turn_no, room_m=None if which is None else room, beside=slot)
        return f"{slot}'s tile is about {-room * 1000:.0f} mm too close" if room < -lay.JAWS_INTO_M else None

    def keep_view(self, name):
        """The picture a person was asked about, for finding out why."""
        if self.view:
            cv2.imwrite(str(self.rig.session.dir / f"unread_t{self.turn_no}_{name}_{time.strftime('%H%M%S')}.jpg"), self.view[-1])

    def goes_again(self, pick, layer):
        """The scripted pick's miss on the mat: looked for again and tried once more. A person is asked after an Esc or a lost camera, for a tile it wouldn't
        go down on, and at the wall, but for a stack that shows itself one tile high (shows_one_high)."""
        return self.rig.scripted and self.args.look and layer == "flat" and pick["run"]["stop_reason"] not in ("aborted", "camera") and not self.rig.policy.refused

    KNOWS_ONE_HIGH = True

    def shows_one_high(self, pick):
        """The script went down to the top tile's height right where the camera had the stack, shut its jaws and they met, with nothing
        between them on the way: no tile stands that high. A policy's miss doesn't say so, nor a pick that never closed or squeezed a tile out, nor one sent
        to the station without a reading: then a person is asked."""
        if not (self.rig.scripted and self.wall_read and pick["run"]["stop_reason"] == "gave up" and not self.rig.policy.refused
                    and pick["gripper_command"] < config.GRIP_CLOSED_BELOW and pick["gripper_measured"] <= config.HOLDING_MARGIN):
            return False
        with np.load(pick["attempt"] / "act_trace.npz") as trace:
            return met_nothing(trace["state"][:, config.JOINTS.index("gripper")])

    def found_one_high(self, by):
        self.wall_left = 1
        self.rig.session.event("fd_one_high", turn=self.turn_no, station=self.station["id"], by=by)

    def set_down(self, step, pick, picked_from, spot, layer="flat", ask=True):
        self.moved.add(spot["id"])
        return super().set_down(step, pick, picked_from, spot, layer, ask)

    def reached_in(self):
        self.view = None

    def by_hand(self, step, what, instruction=None, spot=None, where=None):
        if self.quitting:
            return False
        self.reached_in()
        return super().by_hand(step, what, instruction, spot, where)

    # --- what a person did, for the grade ---

    def broke(self, step, what, by_hand=False):
        super().broke(step, what, by_hand)
        if by_hand:
            self.rig.session.intervention("fd_by_hand", step=step, what=what, turn=self.turn_no)

    def correct(self, slot, read, name, at):
        """A person gave a name the reader didn't (an `ask`, as play.py's questions are); pressing Enter on its read isn't one."""
        self.corrected += 1
        self.rig.session.intervention("name_corrected", slot=slot, read=read, name=name, at=at, turn=self.turn_no)

    # --- reading ---

    def guess(self, frames, from_pose, **fields):
        """The reader's name, or None when it's under --reshow-below: it always answers with some tile, a hidden face's too, so an
        unsure answer (kept in `unsure`, and in the log) isn't a name."""
        guess = super().guess(frames, from_pose, **fields)
        self.unsure = guess if guess is not None and guess["confidence"] < self.args.reshow_below else None
        return None if self.unsure else guess

    def read_or_regrip(self, frames, from_pose, spot, **fields):
        """The held tile's name. While the reader is too unsure for one, the tile goes down on `spot` (a slot's is back there already),
        and is picked up and shown again, REGRIPS times at most: the same grip shown twice never changed an answer (4 of 4). Returns
        (frames, poses, guess) of the last look that has photos, for a person to name it from when there's no guess (--no-view: no frames,
        they look at the tile), or None if one quit."""
        self.regrips = 0
        while True:
            guess = self.guess(frames, from_pose, **fields, **({"regrip": self.regrips} if self.regrips else {}))
            if self.unsure is None:
                return frames, from_pose, guess
            self.broke("read", f"the reader couldn't name the tile (best guess {self.unsure['name']}, {self.unsure['confidence']:.0%})")
            if self.regrips >= crude_run.REGRIPS:
                return self.still_unsure(frames, from_pose)
            if not self.onto_zone():
                return None
            self.regrips += 1
            got = self.regrip(spot, self.regrips)
            if got is None:
                return None
            if not got[0]:                  # not picked again: the look before is the one there is
                return self.still_unsure(frames, from_pose)
            frames, from_pose = got

    def still_unsure(self, frames, from_pose):
        """What read_or_regrip gives for a tile the reader never named: unsure isn't faceless (`20261229_224836_play_fd`, S10: a 6C plain
        in all 9 photos), so a person gets the photos, and says if they show no face. With --no-view nobody could, so none are kept."""
        return ([], [], None) if self.args.no_view else (frames, from_pose, None)

    def name_from_photos(self, frames, where):
        """A person's name for `where`'s tile from its photos, the arm at rest: nobody has to touch the tile. "X" if they show no face,
        None if they quit."""
        while True:
            if self.rig.realsense is not None:
                print(f"The reader has no name for {where}: type it in the photo window (X = face not visible, Esc = quit).")
                self.rig.arm.rest()
                name = crude_run.type_in_window(frames, None, about=where)
                face_down_rig.close_windows()
            else:
                name = self.ask(f"The reader has no name for {where}. Type it from the photos, X = face not visible, q = quit: ").strip().upper()
                name = None if name == "Q" else name
            if name is None or name == "X" or game.is_playable(name):
                return name
            print(f"  '{name}' isn't a tile name (for example 5C, 3D, 9B, EW, RD).")

    def ask_name(self, why):
        """A name only a person can give (the camera never saw the tile, or there's no reader)."""
        drain_stdin()
        while True:
            name = self.ask(f"{why}. Type its name (q = quit): ").strip().upper()
            if name == "Q":
                return None
            if game.is_playable(name):
                return name
            print(f"  '{name}' isn't a tile name (for example 5C, 3D, 9B, EW, RD).")

    def save_hold(self, frames, from_pose, name, guess, where, filed_by):
        """The hold's photos as the reader's training photos, filed under `name`, waiting for a person's review."""
        if not frames:
            return
        self.shots += 1
        hold = self.holds[name] = self.holds.get(name, 0) + 1
        files = base_cam.save_shot(self.rig.session.dir, {"tile": name, "kind": base_cam.UNKNOWN_KIND, "hold": hold}, frames)
        self.rig.session.event("holdup_shot", **base_cam_collect.shot_event(
            name, base_cam.UNKNOWN_KIND, hold, files, from_pose, shot=self.shots, spot=where, turn=self.turn_no,
            review_first=True, filed_by=filed_by, guess=guess["name"] if guess else None,
            guess_confidence=guess["confidence"] if guess else None))

    def copies_over(self, name=None):
        """Tiles with more than 4 copies in the hand, the robot's discards and `name`."""
        return game.too_many([*self.hand.values(), *self.discards, *([name] if name else [])])

    def read(self, frames, from_pose):
        """The drawn tile's name: a person's word on the reader's (crude_run's window), or unattended the reader's own."""
        got = self.read_or_regrip(frames, from_pose, self.zone_spot)
        if got is None:
            return None
        frames, from_pose, guess = got
        where = f"draw t{self.turn_no}"
        if self.unattended and guess is not None:
            name = guess["name"]
            print(f"  Read {name} ({guess['confidence']:.0%})")
            row = {"turn": self.turn_no, "guess": name, "name": name, "face_hidden": False, "guess_confidence": guess["confidence"], "by": "reader"}
            self.reads.append(row)
            self.rig.session.event("crude_read", **row)
            extra = self.copies_over(name)
            if extra:
                self.rig.session.intervention("fd_conflict", turn=self.turn_no, name=name, over=extra)
            self.save_hold(frames, from_pose, name, guess, where, "reader")
            return name
        if self.unattended:     # no read to take: the camera never saw it, the photos had no tile box, or it's still unsure
            if not self.onto_zone():        # still held if its photos had no tile box: a gripped tile can't wait on a person (HELD_WAIT_S)
                return None
            name = self.name_from_photos(frames, "the drawn tile") if frames and not self.args.no_view else "X"
            hidden = bool(frames) and name == "X" and not self.args.no_view
            if hidden:
                frames, from_pose = [], []          # faceless: they'd teach the reader nothing
            if name == "X":
                if not self.onto_zone_to_look():        # not in the jaws, its face underneath
                    return None
                name = self.ask_name("The reader has no name for the drawn tile on the drop zone: lift it, look, put it back face down")
            if name is not None:
                self.reads.append({"turn": self.turn_no, "guess": None, "name": name, "face_hidden": hidden, "guess_confidence": None, "by": "person"})
                self.rig.session.event("crude_read", **self.reads[-1])
        else:
            got = self.confirm(frames, guess, from_pose, self.zone_spot, self.regrips)     # X: picked up again from the zone, new photos
            if got is None:
                return None
            name, frames, from_pose, guess = got
        if self.in_jaws is None:
            self.view = None        # it's on the drop zone, where a person may have lifted it to look
        if name is None:
            return None
        if self.reads[-1]["guess"] != name:
            self.correct(where, guess["name"] if guess else None, name, "draw")
        self.save_hold(frames, from_pose, name, guess, where, "person")
        return name

    # --- the hand ---

    def lay_hand(self):
        """The window that shows where the 13 tiles, the wall and the clear zone go. False if they quit."""
        lines = face_down_play.reveal_lines if self.args.reveal else face_down_play.lay_lines
        return self.show_outlines(lines(self.station["id"], self.args.wall_stacks, self.slots))

    def show_outlines(self, lines):
        """`lines` over the live mat with every outline, until a person has done what they say. False if they quit."""
        spots = [self.spot_of[s] for s in self.slots]
        drain_stdin()
        if self.rig.realsense is None or self.args.no_view:
            return self.ask("\n".join(lines) + "\nEnter when done (q = quit): ").strip().lower() != "q"
        print("\n".join(lines) + "\n  (in the RealSense window: Space/Enter when done, q quit)")
        rs = self.rig.realsense
        try:
            while True:
                cv2.imshow(LAY_WINDOW, face_down_play.lay_hand_frame(rs.snapshot(), spots, self.station, self.zone_spot,
                                                                    rs.intrinsics, rs.T_cam_to_base, lines))
                key = cv2.waitKey(30) & 0xFF
                if key in (13, 10, 32):
                    return True
                if key in (ord("q"), 27):
                    return False
        finally:
            face_down_rig.close_windows()

    def register_slot(self, slot):
        """Pick the slot's tile, show it, put it back. Returns (frames, poses), or None if a person quit."""
        spot = self.spot_of[slot]
        pick = self.pick("register", spot, f"reg_{slot}")
        if pick is None:
            return ([], []) if self.by_hand("register", f"{slot} wasn't picked", f"Leave the tile on {slot}: you'll be asked its name") else None
        frames, from_pose = self.show_held(pick, "register_show")
        if not self.rig.direct:
            self.rig.arm.rest()
        if not self.jaws_have_tile():
            done = self.by_hand("register_show", f"{slot}'s tile came out of the jaws", spot=spot, where=slot)
        elif not self.set_down("register_return", pick, spot, spot):
            done = self.by_hand("register_return", "not set back", spot=spot, where=slot)
        else:
            done = True
        return (frames, from_pose) if done else None

    def register(self):
        """Every slot picked, shown and put back, then read. Returns {slot: (frames, poses, guess)}, or None if a person quit."""
        self.turn_no = 0
        seen = {}
        for n, slot in enumerate(self.slots, 1):
            print(f"\n--- Reading the hand: {slot} ({n} of {len(self.slots)})")
            got = self.register_slot(slot)
            if got is None:
                return None
            frames, from_pose = got
            got = self.read_or_regrip(frames, from_pose, self.spot_of[slot], slot=slot) if frames else (frames, from_pose, None)
            if got is None:
                return None
            frames, from_pose, guess = got
            self.rig.session.event("fd_register_read", slot=slot, guess=guess, photos=len(frames))
            if guess is not None:
                print(f"  {slot}: {guess['name']} ({guess['confidence']:.0%})")
            seen[slot] = (frames, from_pose, guess)
            self.registered += 1
        return seen

    def name_the_hand(self, seen):
        """The 13 names: the reader's, and a person's where it has none (from the photos, or the tile if they don't show it). Then, attended, the hand check on all 13. False if they quit."""
        for slot in self.slots:
            frames, _, guess = seen[slot]
            if guess is not None:
                self.hand[slot] = guess["name"]
                continue
            name = self.name_from_photos(frames, slot) if frames and not self.args.no_view else "X"
            if name == "X":
                if frames and not self.args.no_view:
                    seen[slot] = ([], [], None)     # faceless: they'd teach the reader nothing
                name = self.ask_name(f"The reader has no name for {slot}: lift its tile, look, put it back face down on its outline")
                if name is not None:
                    self.rig.laid(slot)         # back on its outline, wherever the arm had left it
                    self.reached_in()
            if name is None:
                return False
            self.hand[slot] = name
            self.correct(slot, None, name, "register")
        if self.unattended:
            extra = self.copies_over()
            if extra:
                self.rig.session.intervention("fd_conflict", turn=0, name=None, over=extra)
            fixed = {}
        else:
            photos = {slot: face_down_play.tile_photo(frames, poses, self.boxes) for slot, (frames, poses, _) in seen.items()}
            guesses = {slot: guess for slot, (_, _, guess) in seen.items()}
            fixed = self.confirm_hand(guesses, lambda: face_down_play.hand_sheet(self.slots, photos, self.hand, guesses), "the photos")
            if fixed is None:
                return False
        for slot in self.slots:
            frames, from_pose, guess = seen[slot]
            by = "reader" if self.unattended and guess is not None else "person"       # a name a person typed isn't the reader's
            self.save_hold(frames, from_pose, self.hand[slot], guess, slot, by)
        self.rig.session.event("fd_hand_confirmed", hand=dict(self.hand), fixed=fixed, by="reader" if self.unattended else "person")
        return True

    # --- the hand revealed at the start (--reveal) ---

    def scan_slots(self):
        """What the overhead camera sees on each slot, with the arm out of its way."""
        self.rig.arm.rest()
        table = face_down_rig.table_of(self.rig)
        tiles = table.detect_tiles()
        return face_down_play.at_slots([self.spot_of[s] for s in self.slots], tiles, table.faint)

    def keep_frame(self, name):
        """The overhead picture in the session's folder: what the hand's names, or its turning over, went by."""
        frame = face_down_rig.table_of(self.rig).snapshot()
        cv2.imwrite(str(self.rig.session.dir / name), frame)
        return frame

    def scan_revealed(self):
        """The 13 lying face up, by the votes of a few scans. Asked about until every slot has a face showing: (seen, votes), or None if they quit."""
        while True:
            votes, seen = Votes(), dict.fromkeys(self.slots)
            for _ in range(face_down_play.REVEAL_SCANS):
                for slot, tile in self.scan_slots().items():
                    if tile is not None and not tile.get("faint"):
                        seen[slot] = tile
                        votes.add(slot, tile)
                    else:
                        seen[slot] = seen[slot] or tile
            wrong = face_down_play.not_revealed(seen)
            self.rig.session.event("fd_reveal_scan", wrong=wrong, votes={s: dict(votes.totals[s]) for s in self.slots if s in votes.totals})
            if not wrong:
                return seen, votes
            drain_stdin()
            if self.ask(f"Not ready to read: {face_down_play.problem_text(wrong)}. Lay each FACE UP on its outline, then Enter to look again "
                        "(q = quit): ").strip().lower() == "q":
                return None

    def reveal(self):
        """The whole hand named at once from above while it lies face up, checked by a person, then turned over by them. A person is
        there for it either way, so --unattended has the check too: no name in the starting hand is only the camera's. False if they quit."""
        self.turn_no = 0
        table = face_down_rig.table_of(self.rig)
        spots = [self.spot_of[s] for s in self.slots]
        backs = sees_backs(table)       # loads the detector now, not once the tiles are down
        if self.args.sim:
            face_down_play.sim_reveal(self.rig.mat, spots)
        if not self.lay_hand():
            return False
        print("\nReading the hand from above...")
        got = self.scan_revealed()
        if got is None:
            return False
        seen, votes = got
        frame = self.keep_frame("reveal.jpg")
        guesses = {slot: face_down_play.reveal_guess(votes, slot) for slot in self.slots}
        self.hand.update({slot: guess["name"] for slot, guess in guesses.items() if guess is not None})
        self.rig.session.event("fd_reveal_read", guesses=guesses)

        def picture():
            return face_down_play.reveal_frame(frame, spots, seen, self.hand, votes, table.intrinsics, table.T_cam_to_base)
        for slot in self.slots:
            if guesses[slot] is None:
                if self.window is not None:
                    self.window.show(picture())
                name = self.ask_name(f"The camera can't name the tile on {slot}")
                if name is None:
                    return False
                self.hand[slot] = name
                self.correct(slot, None, name, "reveal")
        fixed = self.confirm_hand(guesses, picture, "the table")
        if fixed is None:
            return False
        self.rig.session.event("fd_hand_confirmed", hand={s: self.hand[s] for s in self.slots}, fixed=fixed, by="person", revealed=True)
        if not self.turned_over(backs):
            return False
        if self.unattended and self.window is not None:     # nothing more to show in it
            self.window.close()
            self.window = None
        return True

    def turned_over(self, backs):
        """A person turns the 13 over where they lie, and a scan checks every slot shows a back before the arm goes near. False if they quit."""
        if not self.show_outlines(face_down_play.flip_lines(self.slots)):
            return False
        if self.args.sim:
            face_down_play.sim_flip(self.rig.mat, [self.spot_of[s] for s in self.slots])
        while True:
            scans = [self.scan_slots() for _ in range(face_down_play.REVEAL_SCANS)]
            wrong = face_down_play.not_flipped(scans, [self.spot_of[s] for s in self.slots], backs)
            self.rig.session.event("fd_reveal_flipped", wrong=wrong, sees_backs=backs)
            self.keep_frame("flipped.jpg")
            if not wrong:
                return True
            drain_stdin()
            answer = self.ask(f"Not all turned over: {face_down_play.problem_text(wrong)}. Put it right, then Enter to look again "
                              "(g = go on as it is, q = quit): ").strip().lower()
            if answer == "q":
                return False
            if answer == "g":
                self.broke("reveal", f"gone on with {face_down_play.problem_text(wrong)}")
                return True

    def confirm_hand(self, guesses, picture, against):
        """A person's check of all 13 `against` the photos or the table before the first draw, with `picture()` in the window.
        guesses: {slot: the read, or None}. {slot: name} fixed, or None if they quit."""
        ids = {s.upper(): s for s in self.slots}
        fixed = {}
        while True:
            if self.window is not None:
                self.window.show(picture())
            print("\nThe robot's hand: " + "  ".join(
                f"{s}={self.hand[s]}" + (f"({guesses[s]['confidence']:.0%})" if guesses[s] and guesses[s]["name"] == self.hand[s] else "") for s in self.slots))
            drain_stdin()
            answer = self.ask(f"Check it against {against}. Enter if every name is right, or the wrong ones as SLOT=NAME (S3=5C S9=EW), q = quit: ").strip()
            if answer.lower() == "q":
                return None
            fixes = parse_fixes(answer, ids) if answer else {}
            if fixes is None or face_down_play.bad_names(fixes):
                print(f"  As SLOT=NAME, slots {self.slots[0]}-{self.slots[-1]}, names like 5C, 3D, 9B, EW, RD"
                      + (f" ({', '.join(face_down_play.bad_names(fixes))} isn't one)" if fixes else ""))
                continue
            for slot, name in fixes.items():
                if name != self.hand[slot]:
                    self.correct(slot, self.hand[slot], name, "hand check")
                    self.hand[slot] = fixed[slot] = name
            extra = self.copies_over()
            if extra:
                print(f"  That's more than {game.COPIES} of {', '.join(extra)}: one of them is misread. Correct it to go on.")
                continue
            if not fixes:
                return fixed

    # --- the turns ---

    def checkpoint(self, phase="play"):
        self.phase = phase
        state = {"phase": phase, "hand": self.hand, "discards": self.discards, "turn": self.turn_no, "unattended": self.unattended,
                 "wall_left": self.wall_left, "beside": self.rig.beside}        # tiles set down beside their spots: a resume picks them from there
        path = self.rig.session.dir / "checkpoint.json"
        path.with_suffix(".tmp").write_text(json.dumps(state, indent=2) + "\n")
        path.with_suffix(".tmp").replace(path)

    def record_win(self):
        self.checkpoint("won")      # --end-check takes it from here if the script stops before the end check

    def tidy_unfinished(self, left):
        """Before a resume goes on from a turn that stopped part-way (face_down_play.unfinished_turn): a person puts the table
        right, and a chosen discard is taken into the hand. False if they quit."""
        self.rig.session.event("fd_resume_unfinished", turn=left["turn"], layer=left["layer"], choice=left["choice"], drawn=left["drawn"])
        lines = face_down_play.unfinished_lines(left, self.station["id"])
        if not lines:           # its draw only missed: the tile is still on the wall
            print(f"Turn {left['turn']} stopped at a missed draw: it's drawn again")
            return True
        drain_stdin()
        if self.ask("\n".join(lines) + "\nEnter when done (q = quit): ").strip().lower() == "q":
            return False
        c = left["choice"]
        if c is not None:
            if c["slot"]:
                self.hand[c["slot"]] = c["drawn"]
                self.rig.laid(c["slot"])
            self.discards.append(c["discard"])
        return True

    def feed_wall(self):
        """The wall's next stack onto the station. Returns "" (fed), "e" (the wall's empty) or "q"."""
        answer = face_down_rig.prompt(self.rig, self.station, face_down_play.feed_step(self.station["id"]), self.ask, keys=face_down_play.END_KEY)
        return answer if answer in ("e", "q") else ""

    def after_turn(self):
        """Attended: a person's word after the turn. None to go on, or "end" / "quit"."""
        ids = {s.upper(): s for s in self.slots}
        drain_stdin()
        while True:
            answer = self.ask("Enter = next turn; S3=5C corrects a tile; end = the wall's empty; q = quit; or say what went wrong (a bump, a bad landing): ").strip()
            if not answer:
                return None
            if answer.lower() in ("end", "q"):
                return {"end": "end", "q": "quit"}[answer.lower()]
            fixes = parse_fixes(answer, ids) if "=" in answer else None
            if fixes is None:
                self.broke("person", answer)
                return None
            if face_down_play.bad_names(fixes):
                print(f"  {', '.join(face_down_play.bad_names(fixes))} isn't a tile name")
                continue
            tried = game.too_many([*{**self.hand, **fixes}.values(), *self.discards])
            if tried:
                print(f"  That would be more than {game.COPIES} of {', '.join(tried)} with the discards: not taken. Correct the other one too, in one answer.")
                continue
            for slot, name in fixes.items():
                if name != self.hand[slot]:
                    self.correct(slot, self.hand[slot], name, "after turn")
                    self.hand[slot] = name
            self.rig.session.event("fd_hand_fixed", turn=self.turn_no, fixes=fixes)
            self.checkpoint()

    def left_on_station(self):
        """After a top tile drawn by hand: how many are left there, which only a person has seen. None: quit."""
        drain_stdin()
        while True:
            answer = self.ask(f"Is there a tile left on {self.station['id']}? Enter = yes, one; 0 = none (the stack was one tile high); q = quit: ").strip().lower()
            if answer in ("", "1", "0", "q"):
                return None if answer == "q" else 0 if answer == "0" else 1

    def turn(self, plan):
        """One draw to its discard. Returns None to go on, or "win", "end" or "quit"."""
        self.turn_no = plan["turn"]
        print(f"\n=== Turn {self.turn_no}: {crude_run.hand_text(self.slots, self.hand)}")
        self.rig.session.event("fd_turn_start", turn=self.turn_no, slots=self.slots, hand=dict(self.hand), discards=list(self.discards))
        if plan["feed_before"]:
            answer = self.feed_wall()
            if answer:
                return {"e": "end", "q": "quit"}[answer]
            self.wall_left = 2
        self.view = None        # a new picture each turn: a person fed the wall, or set something right
        got = self.draw(plan)
        if got is None:
            return "quit"
        if plan["layer"] == "top" and self.in_jaws is None and not got[0]:         # by hand: how high it was is a person's word, whatever the misses said
            left = self.left_on_station()
            if left is None:
                return "quit"
            self.rig.session.event("fd_wall_left", turn=self.turn_no, left=left)           # for a resume of this turn
            self.wall_left = left + 1
        self.wall_left -= 1         # drawn, by the arm or by hand
        name = self.read(*got)
        if name is None:
            return "quit"
        outcome = self.play_it(name)
        if outcome == "quit":
            return "quit"
        self.done += 1
        if outcome == "win":        # record_win has checkpointed it
            return "win"
        self.checkpoint()
        return None if self.unattended else self.after_turn()

    def play(self, resumed=None):
        """The whole hand. Returns how it ended: "win", "end" (the wall's empty), or "quit"."""
        if resumed is None:
            if self.args.reveal:
                if not self.reveal():
                    return "quit"
            else:
                if not self.lay_hand():
                    return "quit"
                seen = self.register()
                if seen is None or not self.name_the_hand(seen):
                    return "quit"
            self.checkpoint()
            start = 1
        else:
            folder, state = resumed
            self.hand, self.discards = dict(state["hand"]), list(state["discards"])
            for known in (self.rig.beside, self.rig.where):
                known.update(state.get("beside", {}))
            start = state["turn"] + 1
            self.rig.session.event("fd_resumed", from_session=folder.name, turn=state["turn"], hand=self.hand)
            self.wall_left = state.get("wall_left", face_down_play.wall_left_after(state["turn"]))
            left = face_down_play.unfinished_turn(read_events(folder), state["turn"], self.wall_left)
            if left is not None:
                if not self.tidy_unfinished(left):
                    return "quit"
                self.wall_left = 1 if left["layer"] == "bottom" else 2         # its feed was done before the stop: not asked again
                if left["choice"] is not None:      # the table now matches the choice: on to the next turn
                    start += 1
                    self.wall_left -= 1
            print(f"Resuming {folder.name} at turn {start}: {crude_run.hand_text(self.slots, self.hand)}")
            self.turn_no = start - 1        # the checkpoint's turn is the last one finished: a stop in the next resumes from here
            self.checkpoint()
        for turn in itertools.count(start):
            result = self.turn(face_down_play.next_draw(turn, self.wall_left))
            if result is not None:
                if result == "end":
                    self.checkpoint("end")
                return result

    def played(self):
        """What this hand did, for finish_hand (face_down_play.played reads the same from a log)."""
        return {"turns": self.done, "reads": self.registered + len(self.reads), "corrected": self.corrected, "breaks": self.breaks,
                "slots": self.slots, "hand": self.hand, "winning": self.winning, "discards": self.discards}


def end_check(session, ask, slots, hand, winning, on_word=None):
    """A person turns the 13 over, and after a win the drawn tile on the drop zone too (as play.py's audit shows it: a win is
    only as good as all 14 names), and says which the robot had wrong (silent errors). Returns {grade, checked, wrong,
    covers, found}. on_word: why the person takes the hand as right without turning it over (--on-my-word): nothing is
    asked, and the log says that's what it rests on. It comes after the arm is closed, so `ask` is the bare one: Player's rests the arm first (2026-11-25:
    every finished hand crashed here, `20261125_214715_play_fd`)."""
    if not hand:
        return {"grade": None, "checked": False, "wrong": {}, "covers": [], "found": []}
    believed = {**hand, **({play_log.ZONE: winning} if winning else {})}
    print("\nThe robot's hand: " + "  ".join(f"{s}={hand[s]}" for s in slots)
          + (f"\n  and {winning} on the drop zone, the tile it won on ({ZONE})" if winning else ""))
    ids = {s.upper(): s for s in believed}
    what = f"the {len(believed)} (the drop zone's too, as {ZONE}=NAME)" if winning else f"the {len(slots)}"
    drain_stdin()
    while True:
        if on_word:
            print(f"Taken as right on your word, without a tile-by-tile check: {on_word}")
            checked, wrong = True, {}
            break
        answer = ask(f"Turn {what} over and check them. Enter if every one matches, the wrong ones as SLOT=NAME (S3=5C), or s to skip: ").strip()
        if answer.lower() == "s":
            checked, wrong = False, {}
            break
        wrong = parse_fixes(answer, ids) if answer else {}
        if wrong is not None and not face_down_play.bad_names(wrong):
            checked = True
            break
        print(f"  As SLOT=NAME, slots {slots[0]}-{slots[-1]}" + (f", or {ZONE}=NAME for the drop zone" if winning else ""))
    wrong = {slot: name for slot, name in wrong.items() if name != believed[slot]}
    for slot, name in wrong.items():
        session.intervention("silent_error", slot=slot, robot=believed[slot], table=name)
    covers = list(believed) if checked else []
    session.event("fd_audit", checked=checked, wrong=wrong, hand=dict(hand), won_on=winning, covers=covers,
                  **({"on_word": on_word} if on_word else {}))
    found = [i for i in interventions.derive(read_events(session.dir)) if i["kind"] != "killed"]
    return {"grade": interventions.hand_grade(found), "checked": checked, "wrong": wrong, "covers": covers, "found": found}


def finish_hand(session, ask, result, unattended, played, on_word=None):
    """What follows a hand, with the arm closed: the end check (a win or the wall run out), the summary, play_fd_summary.json
    and hand_end. played: Player.played's dict; on_word: end_check's."""
    folder = session.dir
    if result in ("win", "end"):
        check = end_check(session, ask, played["slots"], played["hand"], played["winning"], on_word)
    else:                   # no end check, but what a person did still counts in the hand's asks and rescues
        found = [i for i in interventions.derive(read_events(folder)) if i["kind"] != "killed"]
        check = {"grade": None, "checked": False, "wrong": {}, "covers": [], "found": found}
    waiting = len(base_cam.waiting_for_review(folder))
    s = face_down_play.summary(played["turns"], result, check["grade"], unattended, played["reads"], played["corrected"],
                               sum(bool(b["by_hand"]) for b in played["breaks"]), len(check["wrong"]), check["checked"], waiting,
                               on_word=on_word)
    print("\n" + "\n".join(face_down_play.summary_lines(s) + face_down_play.break_lines(played["breaks"])))
    (folder / "play_fd_summary.json").write_text(json.dumps({**s, "breaks_list": played["breaks"], "hand": played["hand"],
                                                             "winning": played["winning"], "discards": played["discards"]}, indent=2) + "\n")
    play_log.hand_end(session, result=result, turns=s["turns"], grade=s["grade"], found=check["found"],
                      slots=played["slots"], hand=played["hand"], discards=played["discards"], wrong=check["wrong"],
                      checked=check["checked"], covers=check["covers"], winning=played["winning"], on_word=on_word,
                      **{k: v for k, v in s.items() if k not in ("result", "turns", "grade", "silent_errors")})


def late_end_check(arg, ask=input, on_word=None, sim=False):
    """--end-check: finish a hand that was won, or ran out of wall, but never reached its hand_end (the script stopped at the
    end check). No hardware; the tiles have to be as the hand left them, unless on_word (--on-my-word) says why they're
    taken as right without looking."""
    folder, state = read_checkpoint(arg, sim=sim)
    if not folder.name.endswith(f"_{face_down_play.PLAY_KIND}"):
        raise SystemExit(f"{folder.name} isn't a face-down hand")
    if state["phase"] not in ("won", "end"):
        raise SystemExit(f"{folder.name}'s hand isn't over ({state['phase']}): carry it on with --resume")
    events = read_events(folder)
    if any(e["type"] == "hand_end" for e in events):
        raise SystemExit(f"{folder.name} already has its end: score it with --report")
    session = Session.reopen(folder)
    try:
        print(f"End check for {folder.name} ({state['phase']})." + ("" if on_word else " The tiles have to be where the hand left them."))
        finish_hand(session, ask, "win" if state["phase"] == "won" else "end", state["unattended"], face_down_play.played(events, state),
                    on_word)
    finally:
        session.close(reason="quit")        # a Ctrl-C here isn't the hand's: it ran to its end, and this can be run again
    return folder


def report(arg):
    folder = find_session(arg)
    reads = face_down_play.scored_reads(folder)
    changes = face_down_play.changed_choices(folder, reads)
    print("\n".join(face_down_play.report_lines(folder, reads, changes)))
    return {"reads": reads, "changes": changes}


def check_zone(zone, spots, layout_name):
    """play.py refuses a hand whose drop zone the bench hasn't checked; face down, scans can't check a carry, so this only warns."""
    name = markers.zone_test_layout(layout_name)
    test = markers.zone_test(zone["xy"], spots, layout.load(name)["spots"], play_layout=layout_name, test_layout=name)
    if not test["ok"]:
        print("WARNING: the drop zone isn't checked on the bench (markers.zone_test): " + "; ".join(test["problems"]))
    return test


def main(argv=None, ask=input):
    args = parse_args(argv)
    if args.report is not None:
        return report(args.report)
    if args.end_check is not None:
        return late_end_check(args.end_check, ask, args.on_my_word, args.sim)
    privacy.require()           # the weights that blur faces in the base camera's photos: before any hardware
    spots = layout.load(args.layout)["spots"]
    slots = [s["id"] for s in spots]
    if len(slots) != game.HAND_SIZE:
        raise SystemExit(f"layout {args.layout} has {len(slots)} spots: a hand has {game.HAND_SIZE}")
    stations = {s["id"]: s for s in layout.load(args.wall_layout)["spots"]}
    if args.station not in stations:
        raise SystemExit(f"layout {args.wall_layout} has no station {args.station} (has: {', '.join(stations)})")
    if args.wall_stacks < 1:
        raise SystemExit("--wall-stacks has to be at least 1")
    poses = base_cam_collect.read_poses()
    config.discard_pose(why="The discards go in the container")
    zone = markers.zone_spot()
    if zone is None:
        raise SystemExit("No drop zone saved for this RealSense calibration: teach it with play.py --teach-zone")
    reader = base_cam.load_reader()
    if reader is None and args.unattended:
        raise SystemExit(f"--unattended takes the reader's names, and there's no reader ({base_cam.READER}): base_cam_train.py --save-reader")
    boxes = base_cam.tile_boxes()
    if reader and (problem := base_cam_collect.no_box_problem(poses, boxes)):
        if args.unattended:
            raise SystemExit(f"--unattended takes the reader's names: {problem}")
        print(f"You'll name every tile: {problem}")
    if reader and (unused := base_cam_collect.unused_poses(poses, boxes)):
        print(f"WARNING: tiles are shown there but named from the other pose(s) only: {unused}")
    resumed = load_checkpoint(args.resume, args.sim) if args.resume else None
    if resumed:
        check_same_table(resumed[0], args)
    revealed = args.reveal or bool(resumed and next((e.get("reveal") for e in read_events(resumed[0]) if e["type"] == "session_start"), False))
    station = stations[args.station]
    print(f"Reader: {base_cam.READER.name}, knows {len(reader.classes)} names" if reader else f"No reader ({base_cam.READER}): you'll name every tile")
    rig = face_down_rig.Rig(args, [station, zone, *spots], poses, sim_empty=[zone])   # the sim's zone starts clear, as the real one does
    rig.direct = not args.via_rest
    player, window, result, desk = None, None, "quit", None
    try:
        conditions = base_cam.ask_lighting(ask)
        rig.open_session(face_down_play.PLAY_KIND, station=args.station, wall_layout=args.wall_layout, unattended=args.unattended, reveal=revealed, zone_xy=zone["xy"],
                         reader=base_cam.READER.name if reader else None, wall_stacks=args.wall_stacks,
                         resumed_from=resumed[0].name if resumed else None)
        rig.session.conditions = conditions
        rig.session.event("holdup_conditions", conditions=conditions, source="arm", order="play")     # base_cam._shots reads the light from it
        rig.session.event("zone_test", **check_zone(zone, spots, args.layout))
        if args.record_desk:
            desk = desk_video.start(rig.session, rig.desk_camera)
        if not (args.sim or args.no_view or args.unattended and not args.reveal):
            window = hand_view.Window()
        rig.arm.rest()
        # before the hand is laid by its outlines: they're drawn, and the tiles found, by where the camera was
        if drift_guard.camera_ok(rig.arm, face_down_rig.table_of(rig), ask, rig.session, args.sim) != "quit":
            player = Player(rig, args, ask, slots, station, zone, reader, boxes, window)
            print("\n" + (face_down_play.REVEAL_FLOW if args.reveal else face_down_play.FLOW) + "\n")
            result = player.play(resumed)
    except KeyboardInterrupt:
        print("Interrupted.")
        if rig.session:
            rig.session.intervention("interrupted", command="play_face_down")
    finally:
        folder = rig.session.dir if rig.session else None
        try:
            hardware.shut_down(
                *([window.close] if window is not None else []),
                *([lambda: desk_video.stop(rig.session, rig.desk_camera, desk)] if desk is not None else []),  # before the camera closes
                *([player.put_down_held] if player else []),      # the held tile down before the torque goes off
                rig.close)
        finally:                # a device that failed to close still leaves the hand finished and the session ended
            if rig.session and player:
                if player.winning and result != "win":      # stopped while the winning tile was set down: the hand is still won
                    player.done, result = player.done + 1, "win"
                finish_hand(rig.session, ask, result, args.unattended, player.played())
            if rig.session:
                rig.session.close()
    return folder


if __name__ == "__main__":
    main()
