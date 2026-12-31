"""The arm's side of a hand against a person, for scripts/play_match.py: face-down play's moves (play_face_down.Player: draw, show, throw, set
down), with every question on the game's page and nothing said that gives the robot's tiles away. Not run by itself.

    table = ArmTable(args, screen, secret=True)     # connects the arm
    reads = table.deal(rule_set)                    # the person lays the tiles; the arm reads its 13

The page's Stop interrupts a move as Ctrl-C does; `close` then sets a held tile down and folds the arm.
"""
import contextlib
import functools
import re
import signal
import sys
import threading
import time

import cv2

import play_face_down
from mahjong import base_cam, drift_guard, face_down_play, face_down_rig, game, hardware, privacy, rules, wall_test
from mahjong.crude_run import HELD_WAIT_S
from mahjong.match import CLAIMED, DRAWN
from mahjong.match_screen import Stopped

KIND = "match"
EMPTY = "empty"             # play_match.EMPTY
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


class MatchPlayer(play_face_down.Player):
    """Face-down play that knows of every tile it carries where it came from, so a stop mid-carry can put it back."""
    carried = None          # (the pick, the spot it was picked at, its layer)

    def pick(self, step, spot, *args, **kwargs):
        self.carried = None
        got = super().pick(step, spot, *args, **kwargs)
        self.carried = got and (got, spot, got["layer"])
        return got

    def set_down(self, *args, **kwargs):
        done = super().set_down(*args, **kwargs)
        if done:
            self.carried = None
        return done

    def to_container(self, *args):
        super().to_container(*args)
        self.carried = None

    def put_down_held(self, onto=None):
        if self.in_jaws is None and self.carried and self.jaws_have_tile():      # not a drawn tile: back where it was, but a wall's stack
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

    def __init__(self, args, screen, secret, state=None, **setup):
        """secret: no operator, so nothing on the terminal or the page may name the robot's tiles. state: to_dict's, of a stopped hand."""
        self.screen, self.secret, self.moving, self.rig, self.player = screen, secret, False, None, None
        self.mask = Masked(sys.stdout) if secret else None
        options = ["--unattended", "--no-view", *(["--policy", args.policy] if args.policy else []), *(["--sim"] if args.sim_arm else []),
                   *(["--via-rest"] if args.via_rest else []), *([] if args.look else ["--no-look"])]
        options = play_face_down.parse_args(options)
        options.record_desk = True      # opens the overhead camera, for room at a set-down and the page's picture: no video is kept here
        setup_ = play_face_down.table_setup(options)
        self.slots, self.zone, self.boxes = setup_["slots"], setup_["zone"], setup_["boxes"]
        self.seen, self.shown_since = {}, None
        self.last = None                # the drawn tile's (frames, poses, guess), to file once its name is settled
        if self.mask:
            sys.stdout = self.mask          # before the session opens: its log goes on around it
        try:
            self.rig = face_down_rig.Rig(options, [setup_["station"], self.zone, *setup_["spots"]], setup_["poses"], sim_empty=[self.zone])
            try:
                self.rig.direct = not options.via_rest
                self.rig.open_session(KIND, **setup, station=options.station, wall_layout=options.wall_layout, zone_xy=self.zone["xy"],
                                      reader=base_cam.READER.name)
                conditions = base_cam.previous_conditions()     # not asked again: the photos are filed under the last answers
                self.rig.session.conditions = conditions
                self.rig.session.event("holdup_conditions", conditions=conditions, source="arm", order="play", asked=False)
                self.rig.session.event("zone_test", **play_face_down.check_zone(self.zone, setup_["spots"], options.layout))
                self.player = MatchPlayer(self.rig, options, self.ask, self.slots, setup_["station"], self.zone, setup_["reader"], self.boxes)
                self.player.hardware_ask = self.hardware_ask
                self.rig.arm.on_lost = functools.partial(hardware.recover_arm, ask=self.hardware_ask)
                if state:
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
        out = [label for key, label in rules.GROUPS.items() if key not in rule_set.tiles]
        self.screen.ask("Lay the tiles", "\n".join([
            f"Take out all the {' and '.join(out)}, and the flowers." if out else "Take out the flowers.",
            "Shuffle the rest GREEN side up.",
            *face_down_play.lay_lines(self.player.station["id"], self.player.args.wall_stacks, self.slots),
            f"The robot's whole wall is {rule_set.wall_tiles()} tiles: keep the rest in stacks of 2 behind that. Yours is {rule_set.wall_tiles()} too, on your side.",
            "Take 13 tiles for yourself. Everything thrown goes in the discard container.",
            "If you sit beside the robot, check that you can't see the tile it holds up."]), buttons=[("Everything is laid", True)], picture=self.picture)
        with self.arm_moves() as p:
            self.seen = self.must(p.register())
            return {slot: guess and guess["name"] for slot, (_, _, guess) in self.seen.items()}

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
        with self.arm_moves() as p:
            self.rig.laid(slot)
            frames, poses = self.must(p.register_slot(slot))
            if frames:
                frames, poses, guess = self.must(p.read_or_regrip(frames, poses, p.spot_of[slot], slot=slot))
            else:
                guess = None
            self.seen[slot] = (frames, poses, guess)
            return guess and guess["name"]

    def draw(self):
        """The wall's next tile, shown and read: its name, None if it can't be read, or EMPTY when the person says the wall is."""
        with self.arm_moves() as p:
            p.turn_no += 1
            p.view = None
            self.last = None
            plan = face_down_play.next_draw(p.turn_no, p.wall_left)
            if plan["feed_before"]:
                if p.feed_wall() == "e":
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

    def discard(self, slot):
        """The tile at `slot` into the container; the one on the drop zone, drawn or claimed, takes its place."""
        with self.arm_moves() as p:
            p.emptied = None
            if slot == DRAWN and p.in_jaws is not None:         # straight from the base camera to the container
                p.in_jaws = None
                if p.jaws_have_tile():
                    p.to_container("discard", "the drawn tile")
                else:
                    self.must(p.by_hand("discard", "the drawn tile came out of the jaws", "Find the robot's drawn tile and put it in the discard container"))
                return
            self.must(p.onto_zone())
            if slot == DRAWN:
                self.throw("pick_from_zone", self.zone, "the drop zone")
                return
            self.throw("pick_from_hand", p.spot_of[slot], slot)
            p.emptied = slot
            self.fill(slot)

    def throw(self, step, spot, where):
        p = self.player
        if p.pick(step, spot, f"t{p.turn_no}_{where.replace(' ', '_')}") is None:
            self.must(p.by_hand(step, f"the tile at {where} wasn't picked", f"Put the tile at {where} in the discard container"))
        else:
            p.to_container("discard", "the tile")

    def fill(self, slot):
        """The tile on the drop zone into the empty `slot`."""
        p, spot = self.player, self.player.spot_of[slot]
        pick = p.pick("pick_from_zone", self.zone, f"t{p.turn_no}_zone")
        p.emptied = None
        if pick is None:
            self.must(p.by_hand("pick_from_zone", "the tile wasn't picked off the drop zone", spot=spot, where=slot))
        elif not p.set_down("place_in_hand", pick, self.zone, spot):
            self.must(p.by_hand("place_in_hand", "not set down", spot=spot, where=slot))

    def claimed(self, tile, aside=None):
        """The robot's claim stands. The person's `tile` goes on the drop zone, for its next throw to make room for; a kong's extra tile goes aside,
        and the drawn tile into the slot that leaves."""
        self.person_next()
        if aside is None:
            self.screen.ask(f"Put your {tile} on the drop zone", "Take it back out of the container and lay it GREEN side up on the orange outline. "
                            "The arm puts it in its hand.", buttons=[("Done", True)], picture=self.picture)
            self.rig.laid(self.zone["id"])
            return
        where = {CLAIMED: f"your {tile} from the container", DRAWN: "the robot's tile on the drop zone"}.get(aside, f"the robot's tile at {aside}")
        self.screen.ask("Put the kong's fourth tile aside", f"Take {where} and lay it face up out of the arm's way.", buttons=[("Done", True)], picture=self.picture)
        if aside not in (CLAIMED, DRAWN):
            with self.arm_moves() as p:
                p.emptied = aside
                self.fill(aside)

    def turned_back(self, places):
        """What the robot said of its turned-up tiles was wrong: they're hidden again before the arm moves."""
        where = " and ".join("the drop zone" if p == DRAWN else p for p in places)
        self.person_next()
        self.screen.ask("Turn its tiles back over", f"Lay the ones at {where} GREEN side up again, on their outlines, and take your hands away.",
                        buttons=[("Done", True)], picture=self.picture)

    def resumed(self, match):
        """The table as it was when the step that was stopped began. While tiles are being shown, that's before the match counted them out."""
        before = match.pending["snapshot"] if match.phase == "show" else {"holding": match.holding, "taken": match.taken}
        holding, taken = before["holding"], before["taken"]
        self.check_camera()
        left = self.player.wall_left
        on_zone = "the robot's drawn tile" if holding else f"your {taken}" if taken else None
        self.person_next()
        self.screen.ask("Put the table back as it was", "\n".join([
            "The step the hand stopped in is done again:",
            f"One tile on each of {self.slots[0]}-{self.slots[-1]}. One the robot has thrown since goes back in its slot, GREEN side up.",
            f"On the drop zone: {on_zone}, GREEN side up." if on_zone else "The drop zone is clear: a tile the robot had drawn goes back on its wall.",
            f"On {self.player.station['id']}: {('nothing yet', 'one tile', 'a stack of 2')[left]}."]), buttons=[("Done", True)], picture=self.picture)

    def to_dict(self):
        return {"kind": self.kind, "wall_left": self.player.wall_left, "turn": self.player.turn_no, "beside": self.rig.beside}

    def close(self):
        hardware.shut_down(self.player.put_down_held, self.rig.close)


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="The arm's side of scripts/play_match.py. Run that: this does nothing by itself.").parse_args()
