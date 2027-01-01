"""The arm's side of a hand against a person, for scripts/play_match.py: face-down play's moves (play_face_down.Player: draw, show, throw, set
down), with every question on the game's page and nothing said that gives the robot's tiles away. Not run by itself.

    table = ArmTable(args, screen, secret=True)     # connects the arm
    reads = table.deal(rule_set)                    # the person lays the tiles; the arm reads its 13

The page's Stop interrupts a move as Ctrl-C does; `close` then sets a held tile down and folds the arm.
"""
import contextlib
import copy
import functools
import math
import re
import signal
import sys
import threading
import time

import cv2
import numpy as np

import play_face_down
from mahjong import base_cam, camera_poses, config, drift_guard, face_down_play, face_down_rig, game, hardware, identity, kinematics, lay, layout, perception, privacy, rules, sort_hand, wall_test
from mahjong.crude_run import HELD_WAIT_S
from mahjong.match import CLAIMED, DRAWN
from mahjong.match_screen import Stopped
from mahjong.scripted_pick import ScriptedPick

KIND = "match"
EMPTY = "empty"             # play_match.EMPTY
# without a container: where the arm drops what it throws, in the area the discards go in (all of it in the overhead camera's view). Computed (2027-01-01), not
# tried on the arm: DROP_M up it reaches x 0.33 there, 140 mm past the hand's front row, and its way there from any slot stays over 75 mm.
PILE = {"id": "discard", "xy": [0.30, -0.05], "yaw_deg": 2.7}
DROP_M = 0.09               # the commanded tip above the grasp point at the drop, for about 70 mm over the table (the owner's height): the arm hangs under its command, a median
                            # 1-13 mm in the 12-20 to 12-30 logs (23 at most, none further out than x 0.20), 25 in the sim
AREA = {"x": (0.27, 0.47), "y": (-0.24, 0.08)}
AREA_MARGIN_M = 0.02
PILE_CLEAR_M = 0.045        # a tile nearer PILE than this lies on it
SAME_PLACE_M = 0.01         # a tile of the same name this near where one lay hasn't been moved
STILL_S, STILL_LEVELS, STILL_SHARE = 1.5, 30, 0.004      # the picture round the wall counts as still, no hand at it, when no more than that share of it has changed by so many levels for so
                                                          # long. Judgments: not tried on the arm's table
WALL_ROUND_M = {"along": (-0.07, 0.30), "across": (-0.06, 0.10)}        # what's watched for that: the station, the stacks behind it and where a hand comes in
LOOKS_S = 1.0               # two looks further apart than this don't say what happened between them
HOLD_CONFIRM_S = 0.5        # the scripted pick's wait with the tile lifted, policy.HOLD_CONFIRM_S elsewhere: none of its 345 picks to 2027-01-01 lost one in that wait
SURE = 0.8                  # a discard's name is taken without asking when it has this share of the scan's votes. A judgment
TILE_NAME = re.compile(r"\b(?:" + "|".join(game.NAMES) + r")\b")
ANSWER = r"(?:\b(?:Enter|[A-Za-z0-9]) = |(?<=\()[a-z]: )"            # "h = by hand", "(g: go ahead anyway)"
OPTION = re.compile(rf"({ANSWER})([^,;():.]+)")
HOW_TO_ANSWER = re.compile(rf"\s*\(?{ANSWER}.*$|,? then Enter\b.*$|\s*Enter when done.*$|\s*y/n: *$", re.S)


def choices(question):
    """A question written for the terminal, as (what it says, the page's buttons for its answers). Quitting is the page's Stop."""
    if wall_test.LEGEND in question:        # a drawing of the stacks in letters: the page has the live picture instead
        said, answers = question.split(wall_test.LEGEND)
        question = said.strip().split("\n\n")[0] + answers
    if re.search(r"y/n\b", question):
        buttons = [("Yes", "y"), ("No", "n")]
    else:
        found = [(key.rstrip(" =:"), label.strip().capitalize()) for key, label in OPTION.findall(question)]
        found = [("" if key == "Enter" else key, label) for key, label in found if key not in ("q", "s")]
        buttons = [(label, key) for key, label in found]
        if "" not in [key for key, _ in found]:
            buttons.insert(0, ("Done", ""))
    return HOW_TO_ANSWER.sub("", question).strip(), buttons


class Masked:
    """The terminal, with every tile's name blotted out while `on`: face-down play prints what it reads. The session's log, which is
    written beside it, keeps them."""

    def __init__(self, out):
        self.out, self.on = out, True

    def write(self, text):
        return self.out.write(TILE_NAME.sub("??", text) if self.on else text)

    def __getattr__(self, name):
        return getattr(self.out, name)


def drop_pose():
    """The arm over PILE, where it lets a discard fall: for Arm.discard, as the taught pose over a container is."""
    pose, _ = kinematics.hover_command(*PILE["xy"], DROP_M, 0.0, heading_deg=layout.jaw_heading(PILE))
    return pose


class MatchPlayer(play_face_down.Player):
    """Face-down play that knows of every tile it carries where it came from, so a stop mid-carry can put it back."""
    carried = None          # (the pick, the spot it was picked at, its layer)
    sorter = None           # the sort_hand.HandSort, when the 13 were laid roughly

    def aim(self, step, spot, layer, again):
        return self.sorter.aim(spot, again) if "loose" in spot else super().aim(step, spot, layer, again)

    def pick(self, step, spot, *args, **kwargs):
        self.carried = None
        got = super().pick(step, spot, *args, **kwargs)
        self.carried = got and (got, spot, got["layer"])
        return got

    def set_down(self, *args, **kwargs):
        if self.sorter and self.sorter.held:
            kwargs["neighbours"] = self.sorter.neighbours()
        done = super().set_down(*args, **kwargs)
        if done:
            self.carried = None
        return done

    def to_container(self, *args):
        """The held tile let go over the discards: the container, or PILE (`pose`). Whether it was still held on getting there."""
        held = super().to_container(*args)
        self.carried = None
        if self.rig.direct:         # still over them
            self.rig.session.event("match_let_go", tip_above_m=self.rig.arm.tip_clearance()[0], held=held)
        return held

    def put_down_held(self, onto=None):
        if self.carried and self.jaws_have_tile():      # back where it was: the drop zone may have a tile waiting. A wall's can't: that goes on the zone
            pick, spot, layer = self.carried
            self.in_jaws = pick, layer
            onto = None if spot["id"] == self.station["id"] else spot
        super().put_down_held(onto)

    def still_unsure(self, frames, from_pose):
        """The photos are kept: an operator names the tile from them."""
        return frames, from_pose, None


class ArmTable:
    """The real tiles, as play_match.SimTable has the simulated ones. The person's hand isn't known (`yours` None)."""
    yours = None
    robot = {}          # what the tiles really are: nobody knows
    kind = "arm"
    sorted = False      # the 13 are on their slots

    def __init__(self, args, screen, secret, on_table=True, sort=False, state=None, **setup):
        """secret: no operator, so nothing on the terminal or the page may name the robot's tiles. state: to_dict's, of a stopped hand.
        on_table: no container. The arm drops what it throws over PILE, and the camera reads the person's discards in AREA.
        sort: the robot's 13 are laid roughly and the arm puts them on their slots (sort_hand.py): the scripted pick only, with its look."""
        self.on_table = state.get("on_table", False) if state else on_table
        self.sort = sort
        self.stillness = None           # (the wall's picture as it became still, when that was, when it was last looked at): stack_seen
        self.by_itself = self.on_table and setup.get("seat") != "left"           # the arm may go to a new stack it sees. Not beside a person, nor where they reach over to a container: they press the button
        self.must_ask = False           # the last name your_discard gave may be another tile's than the new one
        self.before, self.on_pile, self.before_of = [], [], None      # the tiles in AREA before the person's discard, those on PILE, and which turn that was
        self.screen, self.secret, self.moving, self.rig, self.player = screen, secret, False, None, None
        self.mask = Masked(sys.stdout) if secret else None
        options = ["--unattended", "--no-view", *(["--policy", args.policy] if args.policy else []), *(["--sim"] if args.sim_arm else []),
                   *(["--via-rest"] if args.via_rest else []), *([] if args.look else ["--no-look"])]
        options = play_face_down.parse_args(options)
        options.record_desk = True      # opens the overhead camera, for room at a set-down and the page's picture: no video is kept here
        setup_ = play_face_down.table_setup(options)
        self.slots, self.zone, self.boxes = setup_["slots"], setup_["zone"], setup_["boxes"]
        self.seen, self.shown_since = {}, None
        self.ahead = None               # {"read": its name or None}: the robot's next tile, drawn while the person had their turn (draw_ahead)
        self.last = None                # the drawn tile's (frames, poses, guess), to file once its name is settled
        if self.mask:
            sys.stdout = self.mask          # before the session opens: its log goes on around it
        try:
            self.rig = face_down_rig.Rig(options, [setup_["station"], self.zone, *setup_["spots"]], setup_["poses"], sim_empty=[self.zone])
            try:
                self.rig.direct = not options.via_rest
                self.rig.open_session(KIND, **setup, station=options.station, wall_layout=options.wall_layout, zone_xy=self.zone["xy"], sort=sort,
                                      reader=base_cam.READER.name)
                conditions = base_cam.previous_conditions()     # not asked again: the photos are filed under the last answers
                self.rig.session.conditions = conditions
                self.rig.session.event("holdup_conditions", conditions=conditions, source="arm", order="play", asked=False)
                self.rig.session.event("zone_test", **play_face_down.check_zone(self.zone, setup_["spots"], options.layout))
                self.player = MatchPlayer(self.rig, options, self.ask, self.slots, setup_["station"], self.zone, setup_["reader"], self.boxes)
                self.rig.enough = lambda frames, poses: base_cam.photos_agree(self.player.reader, frames, poses, self.boxes)
                if isinstance(self.rig.policy, ScriptedPick):
                    self.rig.policy.hold_confirm_s = HOLD_CONFIRM_S
                if self.on_table:
                    self.player.pose = drop_pose()
                    if args.sim_arm:
                        self.rig.mat.lands_below_m = DROP_M
                self.player.hardware_ask = self.hardware_ask
                self.rig.arm.on_lost = functools.partial(hardware.recover_arm, ask=self.hardware_ask)
                if state:
                    self.ahead = state.get("ahead")
                    self.put_places(state.get("places", {}))
                    self.player.wall_left, self.player.turn_no = state["wall_left"], state["turn"]
                    for known in (self.rig.beside, self.rig.where):
                        known.update(state["beside"])
            except BaseException:
                self.rig.close()
                raise
        except BaseException:
            self.unmask()
            raise
        self.session = self.rig.session

    # --- moving, and asking a person ---

    def unmask(self):
        """The terminal as it was. After the session's close, which puts back what it found."""
        if self.mask and sys.stdout is self.mask:
            sys.stdout = self.mask.out

    def tell(self, line):
        """A line that's public, tiles and all."""
        if self.mask:
            self.mask.on = False
        try:
            print(line)
        finally:
            if self.mask:
                self.mask.on = True

    @contextlib.contextmanager
    def arm_moves(self):
        """Around the arm's moves: the page's Stop breaks in here (`stop`)."""
        self.moving = True          # first: a Stop from here on breaks in, and one from before is seen next
        try:
            self.screen.check_stop()
            yield self.player
        finally:
            self.moving = False

    def stop(self):
        """The page's Stop, from its thread: Ctrl-C to the move under way. A real signal, which wakes a blocked read too."""
        if self.moving:
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    def ask(self, question):
        """A question of face-down play's, on the page, over the live picture of the table. The arm is at rest (crude_run.Run.resting)."""
        if self.secret:
            question = TILE_NAME.sub("tile", question)
        text, buttons = choices(question)
        moving, self.moving = self.moving, False
        try:
            answer = self.screen.ask("The robot needs a hand", text, buttons=buttons, picture=self.picture)
        finally:
            self.moving = moving
        self.screen.check_stop()        # pressed since the answer, before `moving` was back
        return answer

    def hardware_ask(self, prompt):
        """A cable or a camera to see to, on the page. Its Stop is the prompts' own "q": the arm is then given up on as they do it."""
        try:
            return self.ask(prompt)
        except Stopped:
            return "q"

    def picture(self):
        """The table from above with every outline, as a JPEG. None when the camera has none."""
        camera = self.rig.desk_camera
        try:
            image = face_down_play.lay_hand_frame(camera.snapshot(), [self.player.spot_of[s] for s in self.slots], self.player.station, self.zone,
                                                  camera.intrinsics, camera.T_cam_to_base, [], keys=False)
            if self.sort and not self.sorted:
                sort_hand.outline(image, self.player.sorter.tiles if self.player.sorter else [], camera.intrinsics, camera.T_cam_to_base)
            if self.on_table:
                for (x0, x1), (y0, y1), name in ((AREA["x"], AREA["y"], "DISCARDS"), (*(((v - 0.02, v + 0.02)) for v in PILE["xy"]), "robot's discard")):
                    corners = [(x, y, config.table_z(x, y)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
                    px = layout.table_to_pixel(corners, camera.intrinsics, camera.T_cam_to_base).round().astype(np.int32)
                    cv2.polylines(image, [px], True, (255, 120, 255), 2)
                    cv2.putText(image, name, tuple(int(v) for v in px.min(axis=0) - (0, 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 255), 1)
        except (RuntimeError, AttributeError):
            return None
        done, jpeg = cv2.imencode(".jpg", image)
        return jpeg.tobytes() if done else None

    def must(self, done):
        """Face-down play's None or False: a person quit, which here only Stop does."""
        if done is None or done is False:
            raise Stopped
        return done

    def person_next(self):
        """Before a person is asked for something: a drawn tile set on the drop zone, the arm folded out of the way."""
        with self.arm_moves() as p:
            self.must(p.onto_zone())
            self.rig.arm.rest()
            p.reached_in()

    def waiting(self):
        """While the operator decides: a held tile isn't gripped for longer than HELD_WAIT_S."""
        if self.player.in_jaws is not None and time.monotonic() - self.shown_since > HELD_WAIT_S:
            self.person_next()

    # --- what's on the table ---

    def map(self):
        """Where everything lies, for the page's map: metres from the arm, x away from it and y to its left."""
        return {"slots": {s: self.player.spot_of[s]["xy"] for s in self.slots}, "zone": self.zone["xy"], "wall": self.player.station["xy"],
                **({"pile": PILE["xy"], "area": AREA} if self.on_table else {})}

    def scan(self):
        """The overhead camera's tiles, or [] when it gave no frames. The arm has to be at rest."""
        camera = face_down_rig.table_of(self.rig)
        try:
            return camera.detect_tiles()
        except RuntimeError as exc:
            print(f"  The overhead camera gave no picture ({exc}).")
            return []

    @staticmethod
    def in_area(tiles):
        """Those of `tiles` lying face up in AREA."""
        def inside(v, span):
            return span[0] - AREA_MARGIN_M <= v <= span[1] + AREA_MARGIN_M
        return [t for t in tiles if not perception.is_back(t) and inside(t["xy"][0], AREA["x"]) and inside(t["xy"][1], AREA["y"])]

    def your_turn_began(self, turn):
        """What lies in AREA before the person discards. `turn` says which turn it is: asked something else in between, they may have discarded
        already. What lies on PILE is kept apart (`on_pile`): the robot's last discard, turned up or not, which they may move from there now, or older ones nobody moved."""
        if self.before_of == turn:
            return
        tiles, self.before_of = self.in_area(self.look()), turn
        self.on_pile = [t for t in tiles if math.dist(t["xy"], PILE["xy"]) <= PILE_CLEAR_M]
        self.before = [t for t in tiles if t not in self.on_pile]

    def look(self):
        """scan, the arm folded first."""
        with self.arm_moves():
            self.rig.arm.rest()
            return self.scan()

    def your_discard(self, robots, yours=(), claimed=None):
        """(the person's new discard as the camera names it, whether that's sure), or (None, False). Not sure, it's still likely right, unless `must_ask`. `robots`, `yours`: the names each has thrown so far.
        Only the newest has to be in view: the area holds few tiles, so an older one may be gone, or the new one lie where it was. The robot's
        last they may only now have turned up and put there, the one they `claimed` too, which isn't among `robots`."""
        robots = [*robots, claimed] if claimed else robots
        thrown = robots[-1] if robots else None
        seen = self.in_area(self.look())
        lay_there = [(t, was) for t in seen for was in self.on_pile if math.dist(t["xy"], was["xy"]) < SAME_PLACE_M]
        seen = [t for t in seen if not any(t is at and t["tile_name"] == was["tile_name"] for at, was in lay_there)]       # still there, unmoved
        before = [t["tile_name"] for t in self.before]
        why, gone, now, swapped = [], [], list(seen), []
        for was in self.before:             # by place first
            tile = layout.nearest_tile(now, was["xy"])
            if tile is not None:
                now.remove(tile)
            if tile is None or tile["tile_name"] != was["tile_name"]:
                gone.append(was)
                if tile is not None:
                    swapped.append((was, tile))

        def moved_along(tile):
            """Whether it's one that was there before, by its name: that one is then accounted for."""
            was = next((w for w in gone if w["tile_name"] == tile["tile_name"]), None)
            if was is None:
                return False
            gone.remove(was)
            if any(was is w for w, _ in swapped):
                why.append(f"the {was['tile_name']} there before was moved aside, or reads as another tile now")
            return True
        new = [t for t in now if not moved_along(t)]
        swapped = [(was, t) for was, t in swapped if not moved_along(t)]
        found = [*new, *(tile for _, tile in swapped)]
        names = [t["tile_name"] for t in found]
        if len(found) > 1 and thrown in names and thrown not in before:
            found.pop(names.index(thrown))
            if gone:
                why.append(f"the {thrown} may be theirs, and one there before may read as another tile now")
        if len(found) > 1 and len(new) == 1:
            why.append("a tile there before reads as another now")
            found = new
        self.must_ask = False
        if not found and len(seen) == 1:  # the same kind again, where the last one was
            why.append("it may be the one from before")
            found, self.must_ask = seen, True
        name = found[0]["tile_name"] if len(found) == 1 else None
        if name:
            if any(found[0] is at for at, _ in lay_there):
                why.append("one lay right there on the robot's spot, and may read as another now")
                self.must_ask = True
            why += self.doubts(found[0])
            # one tile read two ways looks the same as a new one: in its place, or slid along
            if any(name in identity.scan_votes(was) or name in identity.misread_from(was["tile_name"]) or was["tile_name"] in identity.scan_votes(found[0]) for was in gone) or \
                    any(tile is found[0] and self.doubts(was) for was, tile in swapped):
                why.append("one there before may be this one")
                self.must_ask = True
            if [*robots, *yours].count(name) > before.count(name):      # out of view, or missed: an old GD was, and then read as the new tile (20270101_114413_match)
                why.append("one thrown before wasn't seen, and may be this one")
                self.must_ask |= name == thrown        # the robot's last, turned up just now
        self.session.event("match_discard_read", before=before, new=names, thrown=thrown, name=name, unsure=why, must_ask=self.must_ask)
        return name, bool(name) and not why

    @staticmethod
    def doubts(tile):
        """Why a tile's name isn't to be taken without asking."""
        name, votes, why = tile["tile_name"], identity.scan_votes(tile), []
        if votes.get(name, 0.0) < SURE * sum(votes.values()):
            why.append("other names have votes too")
        if name in identity.ALWAYS_ASK_READS or tile["confidence"] < identity.CONFIDENCE_FLOOR:
            why.append("a read play.py asks about too")
        return why

    # --- the hand ---

    def check_camera(self):
        """Whether the overhead camera is still where it was: every pick is aimed by it."""
        with self.arm_moves() as p:
            if drift_guard.camera_ok(self.rig.arm, face_down_rig.table_of(self.rig), self.ask, self.session, self.rig.args.sim) == "quit":
                raise Stopped
            self.rig.arm.rest()
            p.reached_in()

    def deal(self, rule_set):
        """The person lays the hand and the walls, the arm picks up each of its 13 and reads it. {slot: name, or None if it couldn't}."""
        self.check_camera()
        if self.sort:
            return self.deal_rough(rule_set)
        out = [label for key, label in rules.GROUPS.items() if key not in rule_set.tiles]
        self.screen.ask("Lay the tiles", "\n".join([
            f"Take out all the {' and '.join(out)}, and the flowers." if out else "Take out the flowers.",
            "Shuffle the rest GREEN side up.",
            *face_down_play.lay_lines(self.player.station["id"], self.player.args.wall_stacks, self.slots),
            f"The robot's whole wall is {rule_set.wall_tiles()} tiles: keep the rest in stacks of 2 behind that. Yours is {rule_set.wall_tiles()} too, on your side.",
            "Take 13 tiles for yourself.",
            "Your discards go FACE UP in the area marked DISCARDS, off the robot's spot in it. Keep your own wall and melds out of it." if self.on_table else "Everything thrown goes in the discard container.",
            "If you sit beside the robot, check that you can't see the tile it holds up."]), buttons=[("Everything is laid", True)], picture=self.picture)
        with self.arm_moves() as p:
            self.seen = self.must(p.register())
            return {slot: guess and guess["name"] for slot, (_, _, guess) in self.seen.items()}

    def deal_rough(self, rule_set):
        """deal, with the 13 laid roughly: the arm puts each on a slot, reading it on the way, while the person builds the walls on their own side.
        Its wall stands beside S1 and S2, so it goes in once the arm is done."""
        out = [label for key, label in rules.GROUPS.items() if key not in rule_set.tiles]
        area, n = sort_hand.LAY, len(self.slots)
        ask = functools.partial(self.screen.ask, picture=self.picture)
        ask("Lay the robot's tiles", "\n".join([
            f"Take out all the {' and '.join(out)}, and the flowers." if out else "Take out the flowers.",
            "Shuffle the rest GREEN side up.",
            f"Put {n} of them roughly in the robot's area (light blue), GREEN side up: its {100 * (area['y'][1] - area['y'][0]):.0f} x {100 * (area['x'][1] - area['x'][0]):.0f} cm in front of it. They needn't be on the outlines.",
            "Long side pointing away from the robot, more or less. Leave two fingers' width between tiles side by side, one between their ends.",
            "At the robot's left, lay them straight or turned anticlockwise: its wrist can't follow the other way.",
            "No other tiles in there, and keep your hands out once you've pressed the button: the arm starts.",
            *(["Then build your own wall and hand, clear of the area marked DISCARDS: the arm drops tiles there."] if self.on_table else [])]), buttons=[("They're there", True)])
        sorter = self.player.sorter = sort_hand.HandSort(self.player, self.scan)
        if self.rig.args.sim:
            sort_hand.sim_lay(self.rig.mat, sort_hand.scatter(np.random.default_rng(0), n))
        while True:
            with self.arm_moves():
                wrong = sorter.find()
            fixes = [("It isn't a tile", "nothing")] if sorter.up else [("Go on: I'll lay those the arm can't", True)] if len(sorter.tiles) <= n else []
            answer = not wrong or ask("Check the robot's tiles", wrong, buttons=[("Look again", False)], fixes=fixes)
            if answer == "nothing":
                sorter.not_tiles += sorter.up
            elif answer:
                break
        with self.arm_moves():
            self.seen, empty = self.must(sorter.run())
            self.rig.arm.rest()
        if empty:
            ask(f"Put {'a tile' if len(empty) == 1 else f'{len(empty)} tiles'} on {' and '.join(empty)}",
                f"The arm can't get at {'it' if len(empty) == 1 else 'them'}. Without looking at the faces, lay what's left in its area (numbered in the picture) on "
                f"{'that outline' if len(empty) == 1 else 'those outlines'}, GREEN side up, and take your hands away. If there aren't enough, one may have fallen off: look for it, or take one from the rest.", buttons=[("Done", True)], mark=empty)
            self.sorted = True
            self.player.reached_in()
            for slot in empty:
                self.read_slot(slot)
        self.sorted = True
        self.person_next()
        ask("Build the robot's wall", "\n".join([
            "The robot has read its tiles.",
            *face_down_play.lay_lines(self.player.station["id"], self.player.args.wall_stacks, self.slots)[1:],
            f"The robot's whole wall is {rule_set.wall_tiles()} tiles: keep the rest in stacks of 2 behind that. Yours is {rule_set.wall_tiles()} too, on your side.",
            "Take 13 tiles for yourself.",
            "Your discards go FACE UP in the area marked DISCARDS, off the robot's spot in it. Keep your own wall and melds out of it." if self.on_table else "Everything thrown goes in the discard container.",
            "If you sit beside the robot, check that you can't see the tile it holds up."]), buttons=[("Everything is laid", True)])
        self.player.reached_in()
        return {slot: self.seen[slot][2] and self.seen[slot][2]["name"] for slot in self.slots}

    def sheet(self, reads, seen=None):
        """The photos of its tiles beside the reads, faces of people blurred, for the operator: the file's path."""
        seen = self.seen if seen is None else seen
        photos = {s: face_down_play.tile_photo([privacy.blur_faces(f)[0] for f in frames], poses, self.boxes) for s, (frames, poses, _) in seen.items()}
        path = self.session.dir / ("hand_check.jpg" if seen is self.seen else "tile_check.jpg")
        cv2.imwrite(str(path), face_down_play.hand_sheet(list(seen), photos, {s: n or "?" for s, n in reads.items()}, {s: g for s, (_, _, g) in seen.items()}))
        return path

    def photo(self, read, slot=None):
        """The same for one tile: the drawn one, or the one just laid at `slot`."""
        got = self.seen.get(slot) if slot else self.last
        return self.sheet({slot or DRAWN: read}, {slot or DRAWN: got}) if got and got[0] else None

    def hand_named(self, names, by):
        """The 13 names as settled: the photos are filed under them, for a person's review (base_cam_review.py --play)."""
        for slot, (frames, poses, guess) in self.seen.items():
            if frames and names.get(slot):
                self.player.save_hold(frames, poses, names[slot], guess, slot, by)
        self.seen = {}

    def swap(self, slot):
        """The person has laid another tile at `slot`: read."""
        return self.read_slot(slot)

    def read_slot(self, slot):
        """Picks up the tile a person laid at `slot`, reads it and puts it back: its name, or None."""
        with self.arm_moves() as p:
            self.rig.laid(slot)
            frames, poses = self.must(p.register_slot(slot))
            if frames:
                frames, poses, guess = self.must(p.read_or_regrip(frames, poses, p.spot_of[slot], slot=slot))
            else:
                guess = None
            self.seen[slot] = (frames, poses, guess)
            return guess and guess["name"]

    def needs_stack(self):
        """Whether the wall's station is empty, and the next tile not drawn yet."""
        return self.ahead is None and self.player.wall_left == 0

    def stack_text(self):
        """What a person does about that."""
        return ". ".join([" ".join(wall_test.feed_step(self.player.station["id"])["lines"][1:3]), *wall_test.feed_step(self.player.station["id"])["lines"][3:], ""]).strip()

    def stack_seen(self):
        """Whether the next stack stands on the station and nothing has moved round the wall for STILL_S: one look, with the arm folded, to be taken over and over.
        It sees no hand that holds still, which is why the page says first that the arm will move."""
        station, camera, now = self.player.station, face_down_rig.table_of(self.rig), time.monotonic()
        try:
            frame = camera.snapshot()
        except RuntimeError:
            self.stillness = None
            return False
        if not lay.stands(frame, station, "top", camera.intrinsics, camera.T_cam_to_base):
            self.stillness = None
            return False
        (x0, x1), (y0, y1) = WALL_ROUND_M["along"], WALL_ROUND_M["across"]
        x, y = station["xy"]
        px = layout.table_to_pixel([(x + a, y + b, config.table_z(x + a, y + b)) for a, b in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], camera.intrinsics, camera.T_cam_to_base)
        (u0, v0), (u1, v1) = np.maximum(px.min(axis=0), 0).astype(int), px.max(axis=0).astype(int)
        small = cv2.GaussianBlur(frame[v0:v1, u0:u1], (0, 0), 2)
        was, since, at = self.stillness or (None, now, now)
        if was is None or now - at > LOOKS_S or (cv2.absdiff(was, small).max(axis=2) > STILL_LEVELS).mean() > STILL_SHARE:
            was, since = small, now         # kept until then: against the look just before, a slow hand never changes enough
        self.stillness = was, since, now
        return now - since >= STILL_S

    def stack_there(self):
        """stack_seen, waited for: False as soon as there's no stack, or something keeps moving there."""
        self.stillness, until = None, time.monotonic() + 2 * STILL_S
        while time.monotonic() < until:
            if self.stack_seen():
                return True
            if self.stillness is None:
                return False
            time.sleep(0.1)
        return False

    def stack_laid(self):
        """A person has put the next stack on the station."""
        self.player.wall_left = 2
        self.player.reached_in()

    def draw_ahead(self, off_the_wall=lambda: None):
        """The robot's next tile, drawn and read while the person has their turn (the owner's call, 2027-01-01), a question to them already up
        (Screen.post). Its name waits for `draw`: nothing the robot decides before then may go by it. Afterwards the arm is folded, the tile in
        its jaws for as long as HELD_WAIT_S allows, then on the drop zone. Until the robot's turn every fold goes past the base camera (Arm.fold_by):
        straight from the far slots, where the zone can be now (trade), the jaws swing out to x 0.27, the edge of AREA. `off_the_wall`: called once the tile is, for the checkpoint."""
        self.rig.arm.fold_by = camera_poses.get(self.rig.pose_list[-1])["pose"]
        self.ahead = {"read": self.take_next()}
        off_the_wall()
        with self.arm_moves():
            self.rig.arm.rest()
        if self.player.in_jaws is not None and not self.screen.answered(self.may_hold_s()):
            with self.arm_moves() as p:
                self.must(p.onto_zone())
                self.rig.arm.rest()
                p.reached_in()

    def may_hold_s(self):
        """How much longer the tile in the jaws may be gripped while a person answers."""
        return max(HELD_WAIT_S - (time.monotonic() - self.shown_since), 0)

    def robots_turn(self):
        """After a turn of the person's the arm drew in: their hands are out of the way, and no picture from before it is good."""
        if self.rig.arm.fold_by is not None:
            self.rig.arm.fold_by = None
            self.player.reached_in()

    def has_next(self):
        """Whether the robot's next tile is in the jaws: any question to the person has it set down first (person_next)."""
        return self.ahead is not None and self.player.in_jaws is not None

    def draw(self):
        """The robot's next tile: the one drawn ahead, or the wall's. As take_next."""
        self.robots_turn()
        if self.ahead is None:
            return self.take_next()
        ahead, self.ahead = self.ahead, None
        return ahead["read"]

    def take_next(self):
        """The wall's next tile, shown and read: its name, None if it can't be read, or EMPTY when the person says the wall is."""
        with self.arm_moves() as p:
            p.turn_no += 1
            p.view = None
            self.last = None
            plan = face_down_play.next_draw(p.turn_no, p.wall_left)
            if plan["feed_before"]:
                self.rig.arm.rest()
                if self.by_itself and self.stack_there():        # laid while they played, whether they said so or not
                    p.reached_in()
                elif p.feed_wall() == "e":
                    p.turn_no -= 1
                    return EMPTY
                p.wall_left = 2
            frames, poses = self.must(p.draw(plan))
            if plan["layer"] == "top" and p.in_jaws is None and not frames:     # by hand: only a person saw how high the stack was
                p.wall_left = self.must_count(p.left_on_station()) + 1
            p.wall_left -= 1
            if not frames:              # it's on the drop zone, and the camera hasn't seen it
                self.must(p.onto_zone())        # or still in the jaws, if the base camera gave no picture
                frames, poses = self.must(p.regrip(self.zone, 1))
            guess = None
            if frames:
                frames, poses, guess = self.must(p.read_or_regrip(frames, poses, self.zone))
            self.last, self.shown_since = (frames, poses, guess), time.monotonic()
            return guess and guess["name"]

    @staticmethod
    def must_count(left):
        if left is None:
            raise Stopped
        return left

    def drawn_named(self, name, by):
        frames, poses, guess = self.last or ([], [], None)
        if frames and name:
            self.player.save_hold(frames, poses, name, guess, f"draw t{self.player.turn_no}", by)
        self.last = None

    def discard(self, slot, claimed=None):
        """The tile at `slot` among the discards. A drawn tile that's kept stays where it is, on the drop zone: its place is `slot`'s now, and the emptied one
        is the drop zone (`trade`). `claimed`: the person's tile the robot took, which they lay in the emptied place: the drop zone may have
        the robot's next one."""
        self.robots_turn()
        with self.arm_moves() as p:
            p.emptied = None
            if slot == DRAWN and p.in_jaws is not None:         # straight from the base camera to the discards
                p.in_jaws = None
                if p.jaws_have_tile():
                    self.let_go()
                else:
                    self.must(p.by_hand("discard", "the drawn tile came out of the jaws", f"Find the robot's drawn tile and put it {self.pile_text()}"))
                return
            self.must(p.onto_zone())
            if slot == DRAWN:
                self.throw("pick_from_zone", self.zone, "the drop zone")
                return
            self.throw("pick_from_hand", p.spot_of[slot], slot)
            if claimed is None:
                self.trade(slot)
                return
        self.person_next()
        self.screen.ask(f"Put your {claimed} where the robot's tile was", f"On the outline of {slot}, marked on the map, FACE UP: it stays there, in the robot's meld.",
                        buttons=[("Done", True)], picture=self.picture, mark=[slot])
        self.rig.laid(slot)
        self.player.reached_in()

    def trade(self, slot):
        """`slot` and the drop zone change places: the tile on the zone is `slot`'s, where it lies, and the next one goes where `slot` was. It saves
        carrying it over (25-38 s each, 20270101_114413_match)."""
        a, b = self.place_of(slot), self.place_of(self.zone["id"])
        self.put_places({slot: b, self.zone["id"]: a})
        for known in (self.rig.where, self.rig.beside):
            at = known.pop(self.zone["id"], None)
            known.pop(slot, None)
            if at is not None:
                known[slot] = at
        self.player.reached_in()        # the pictures are good, but not the names of the places in them

    def spots(self, name):
        """Every copy of spot `name`: the rig's, the player's and the zone."""
        found = [s for s in (*self.rig.spots, self.player.spot_of.get(name), self.zone, self.player.zone_spot) if s is not None and s["id"] == name]
        return list({id(s): s for s in found}.values())

    def place_of(self, name):
        return {k: v for k, v in self.spots(name)[0].items() if k != "id"}

    def put_places(self, places):
        """{spot: where it is from now on}."""
        for name, place in places.items():
            for spot in self.spots(name):
                spot.clear()
                spot.update(copy.deepcopy(place), id=name)

    def throw(self, step, spot, where):
        p = self.player
        pick = p.pick(step, spot, f"t{p.turn_no}_{where.replace(' ', '_')}")
        if pick is None:
            self.must(p.by_hand(step, f"the tile at {where} wasn't picked", f"Put the tile at {where} {self.pile_text()}"))
        else:
            self.let_go()

    def pile_text(self):
        return "with the discards" if self.on_table else "in the discard container"

    def let_go(self):
        """The held tile, dropped among the discards."""
        p = self.player
        if not p.jaws_have_tile() or not p.to_container("discard", "the tile"):
            p.carried = None
            self.must(p.by_hand("discard", "the discard came out of the jaws", f"The robot dropped its discard on the way: find it and put it {self.pile_text()}"))

    def claimed(self, tile, aside=None):
        """The robot's claim stands. The person's `tile` stays where it lies until the robot has thrown one (`discard`); a kong's extra tile goes
        aside, and the drawn one has its slot."""
        if aside is None:
            return
        self.person_next()
        where = {CLAIMED: f"your {tile} back", DRAWN: "the robot's tile on the drop zone"}.get(aside, f"the robot's tile at {aside}")
        self.screen.ask("Put the kong's fourth tile aside", f"Take {where} and lay it face up out of the arm's way.", buttons=[("Done", True)], picture=self.picture,
                        mark=[aside] if aside != CLAIMED else [])
        if aside not in (CLAIMED, DRAWN):
            self.trade(aside)

    def turned_back(self, places):
        """What the robot said of its turned-up tiles was wrong: they're hidden again before the arm moves."""
        where = " and ".join("the drop zone" if p == DRAWN else p for p in places)
        self.person_next()
        self.screen.ask("Turn its tiles back over", f"Lay the ones at {where} GREEN side up again, on their outlines, and take your hands away.",
                        buttons=[("Done", True)], picture=self.picture, mark=["zone" if p == DRAWN else p for p in places])

    def resumed(self, match):
        """The table as it was when the step that was stopped began. While tiles are being shown, that's before the match counted them out."""
        before = match.pending["snapshot"] if match.phase == "show" else {"holding": match.holding, "taken": match.taken}
        holding, taken = before["holding"], before["taken"]
        self.check_camera()
        left = self.player.wall_left
        on_zone = "the robot's drawn tile, GREEN side up" if holding or self.ahead else None
        self.person_next()
        self.screen.ask("Put the table back as it was", "\n".join([
            "The step the hand stopped in is done again:",
            *([f"Your {taken}, which the robot took, lies out of its hand until it has thrown a tile."] if taken else []),
            f"One tile on each of {self.slots[0]}-{self.slots[-1]}. One the robot has thrown since goes back in its slot, GREEN side up.",
            f"On the drop zone: {on_zone}." if on_zone else "The drop zone is clear: a tile the robot had drawn goes back on its wall.",
            f"On {self.player.station['id']}: {('nothing yet', 'one tile', 'a stack of 2')[left]}."]), buttons=[("Done", True)], picture=self.picture)

    def to_dict(self):
        return {"kind": self.kind, "wall_left": self.player.wall_left, "turn": self.player.turn_no, "beside": self.rig.beside,
                "on_table": self.on_table, "ahead": self.ahead, "places": {name: self.place_of(name) for name in [*self.slots, self.zone["id"]]}}

    def close(self):
        hardware.shut_down(self.player.put_down_held, self.rig.close)


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="The arm's side of scripts/play_match.py. Run that: this does nothing by itself.").parse_args()
