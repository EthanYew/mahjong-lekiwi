"""play_match.py as on the arm (scripts/match_arm.py), with the simulated arm and cameras: the arm's moves, the page's questions, and that
neither the page nor the terminal gives the robot's tiles away."""
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import match_arm  # noqa: E402  (scripts/ has to be on the path first)
import play_match  # noqa: E402
from test_play_face_down import script_in  # noqa: E402
from test_play_match import MENU, TILE, fetch  # noqa: E402

from mahjong import config, face_down_play, face_down_rig, return_place, sort_hand, wall_test, wrist_shadow  # noqa: E402
from mahjong.session import read_events  # noqa: E402

HAND = ["1C", "2C", "3C", "5C", "5C", "7D", "7D", "9D", "9D", "1B", "1B", "EW", "SW"]
CLAIM = ["WD", "WD", "1C", "2C", "3C", "7D", "8D", "9D", "2B", "3B", "5D", "5D", "9C"]


class Person(threading.Thread):
    """At the page and the simulated mat (a tile claimed is laid where the robot threw one from): throws the tiles in `throws`, then says their wall is empty. `on`: {a question's title: its answer}."""

    def __init__(self, url, throws=(), on=None, menu=None, stop_at=None):
        super().__init__(daemon=True)
        self.url, self.throws, self.on, self.menu, self.stop_at = url, list(throws), on or {}, {**MENU, "on_table": 0, "sort": 0, **(menu or {})}, stop_at
        self.laid = 0
        self.states, self.asked, self.error, self.pictures = [], [], None, 0

    def run(self):
        seen, last = -1, None
        try:
            while True:
                _, raw = fetch(self.url, "/state", seen=seen)
                state = json.loads(raw)
                self.states.append(state)
                seen, q = state["version"], state["question"]
                if q is None or q["id"] == last:
                    continue
                last = q["id"]
                self.asked.append(q)
                if q["title"] == self.stop_at:
                    fetch(self.url, "/stop", {})
                    return
                if q["title"] == "Lay the tiles":       # the page asks until there's one
                    while fetch(self.url, "/picture")[0] != 200 and self.pictures > -100:
                        self.pictures -= 1
                        time.sleep(0.02)
                status, _ = fetch(self.url, "/answer", {"id": q["id"], "answer": self.answer(q)})
                assert status == 200, q
        except OSError:         # the game closed its server
            return
        except Exception as e:  # kept for the test's own thread
            self.error = e
            fetch(self.url, "/stop", {})         # or the game waits for an answer for ever

    def lay(self, name):
        """A tile face up in the discard area."""
        self.tables[0].rig.mat.tiles.append({"tile_name": name, "xy": [0.36 + 0.05 * (self.laid // 5), 0.05 - 0.05 * (self.laid % 5)], "yaw_deg": 0.0})
        self.laid += 1

    def answer(self, q):
        assert len(self.asked) < 60, f"asked over and over: {q['title']}: {q['text']}"
        if at := re.search(r"Take the robot's tile at (S\d+) and", q["text"]):       # as a person would, off the simulated mat
            table = self.tables[0]
            table.rig.mat.tiles.remove(table.rig.mat.nearest(*table.player.spot_of[at[1]]["xy"], within_m=0.03))
        table = self.tables[0] if self.tables else None
        if table and table.on_table:
            mat = table.rig.mat
            if q["title"] == "Put the table back as it was":        # the simulated mat starts anew
                mat.tiles[:] = [{"tile_name": "5C", "xy": list(table.player.spot_of[s]["xy"]), "yaw_deg": 2.7} for s in table.slots]
                if "On the drop zone: the robot's" in q["text"]:
                    mat.tiles.append({"tile_name": "5C", "xy": list(table.zone["xy"]), "yaw_deg": 2.7})
            if q["title"] == "Your discard" and (tile := mat.nearest(*match_arm.PILE["xy"], within_m=0.05)):        # not while the arm was bringing it
                mat.tiles.remove(tile)                          # turned up and slid in with the others
                self.lay(next(a["title"].split()[-1] for a in reversed(self.asked) if a["title"].startswith("The robot discarded")))
            if put := re.match(r"Put your (\w+) where the robot's tile was", q["title"]):
                mat.tiles.remove(next(t for t in reversed(mat.tiles) if t["tile_name"] == put[1]))
                mat.tiles.append({"tile_name": put[1], "xy": list(table.player.spot_of[q["mark"][0]]["xy"]), "yaw_deg": 2.7})
            if "The robot's stack is laid" in q["buttons"] and q["title"] not in self.on:
                return {"button": q["buttons"].index("The robot's stack is laid")}
        if q["form"]:
            return {"form": self.menu}
        if q["title"] in self.on:
            return self.on[q["title"]]
        if q["title"] == "Your discard" and "I've discarded" in q["buttons"]:
            if not self.throws:
                return {"button": q["buttons"].index("My wall is empty")}
            self.lay(self.throws.pop(0))
            return {"button": 0}
        if q["title"] == "Your discard":
            return {"pick": [self.throws.pop(0)]} if self.throws else {"button": q["buttons"].index("My wall is empty")}
        if q["pick"]:
            return {"pick": [q["pick"]["from"][0]] * q["pick"]["count"]}
        return {"button": 0}


def hand(monkeypatch, tmp_path, reads, *argv, ask=None, **person):
    """Plays one; returns (session folder, the person, the arm's table)."""
    script_in(monkeypatch, tmp_path, reads)
    people, tables = [], []
    init = match_arm.ArmTable.__init__
    monkeypatch.setattr(match_arm.ArmTable, "__init__", lambda self, *a, **k: (tables.append(self), init(self, *a, **k))[1])

    def on_screen(screen):
        people.append(Person(screen.url(), **person))
        people[0].tables = tables
        people[0].start()

    folder = play_match.main(["--sim-arm", "--no-browser", *argv], on_screen, ask or (lambda prompt, stopped: ""))
    people[0].join(timeout=30)
    if people[0].error:
        raise people[0].error
    return folder, people[0], tables[0]


def events(folder, kind):
    return [e for e in read_events(folder) if e["type"] == kind]


def shown_to_the_person(person):
    """All of it but the claims on offer ("Chow with 3D 4D"), which are whatever the tiles in public leave possible."""
    return " ".join(json.dumps([s["now"], s["question"] and [s["question"]["title"], s["question"]["text"],
                    [b for b in s["question"]["buttons"] if " with " not in b]]]) for s in person.states
                    if not s["view"].get("showing") and not s["view"].get("result"))


def test_a_hand_on_the_arm(monkeypatch, tmp_path, capsys):
    """The 13 read, three turns with a stack fed, the person's wall empty at the end, the robot's tiles checked."""
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D", "6B"], throws=["RD", "GD"])
    assert events(folder, "match_match_over")[0]["public"]["result"]["winner"] is None
    assert len(events(folder, "fd_register_read")) == 13
    assert len(events(folder, "match_robot_discarded")) == 3
    assert not events(folder, "crude_break")
    titles = [q["title"] for q in person.asked]
    assert titles[1] == "Lay the tiles" and person.pictures > -100
    stacks = [q for q in person.asked if "The robot's stack is laid" in q["buttons"]]
    assert len(stacks) == 1 and "L2" in stacks[0]["text"] and {q["title"] for q in stacks} == {"Your discard"}         # asked for on the page of their turn
    assert "The robot needs a hand" not in titles
    assert titles[-1] == "Turn up the robot's tiles" and events(folder, "match_end_check")[0]["wrong"] == {}
    out = capsys.readouterr().out
    before_the_end = out.split("Nobody won")[0]
    said = {t for line in before_the_end.splitlines() if not re.match(r"(The robot|You) discarded", line) for t in TILE.findall(line)}
    assert said == set()                        # face-down play prints its reads: masked
    assert "??" in out
    public = {"RD", "GD", *(e["public"]["tile"] for e in events(folder, "match_robot_discarded"))}
    assert set(TILE.findall(shown_to_the_person(person))) <= public
    assert len(events(folder, "holdup_shot")) == 16         # every hold filed for the reader's review


def places(table):
    return {s["id"]: tuple(s["xy"]) for s in match_arm.play_face_down.layout.load(table.player.args.layout)["spots"]}


def test_the_robot_takes_a_discard(monkeypatch, tmp_path):
    """A pong: the person lays their WD where the robot's thrown tile was, and the arm never touches it."""
    folder, person, table = hand(monkeypatch, tmp_path, CLAIM, throws=["WD"], menu={"first": 1})
    (said,) = events(folder, "match_robot_declared")
    assert said["public"]["what"] == "pong"
    (pick,) = [e for e in events(folder, "crude_pick") if e["step"].startswith("pick_from")]
    (put,) = [q for q in person.asked if q["title"] == "Put your WD where the robot's tile was"]
    assert put["mark"] == [pick["spot"]] and pick["step"] == "pick_from_hand"
    state = json.loads((folder / "checkpoint.json").read_text())["match"]
    assert state["laid"][pick["spot"]] == "WD" and len(state["laid"]) == 3 and len(state["hand"]) == 10
    assert tuple(table.player.spot_of[pick["spot"]]["xy"]) == places(table)[pick["spot"]] and not events(folder, "crude_break")


@pytest.mark.parametrize("policy", ["sim", "scripted_pick"])
def test_a_claim_with_the_next_tile_drawn_already(monkeypatch, tmp_path, policy):
    """It waits on the drop zone while the robot throws one from its hand, and is the robot's next draw: the wall isn't gone to again for it."""
    folder, person, table = hand(monkeypatch, tmp_path, [*CLAIM, "EW", "SW", "NW"], "--policy", policy, throws=["WD", "GD"])
    kinds = [e["type"] for e in read_events(folder) if e["type"] in ("match_robot_drew", "match_robot_declared", "match_human_discarded") or e.get("step") == "draw" and e["type"] == "crude_pick"]
    assert kinds[:5] == ["crude_pick", "match_robot_drew", "crude_pick", "match_human_discarded", "match_robot_declared"]
    assert [e["private"]["read"] for e in events(folder, "match_robot_drew")][:2] == ["EW", "SW"]
    assert not events(folder, "crude_break")


def test_a_kept_tile_stays_where_it_lies_and_the_emptied_place_is_the_drop_zone(monkeypatch, tmp_path):
    """5C 5C 5C and a pair: the drawn one is kept, EW or SW thrown. One pick, no carrying over, and the page's map has the change."""
    folder, person, table = hand(monkeypatch, tmp_path, [*HAND, "5C", "RD"], throws=["GD"])        # one kept: the plain simulated policy has one real tile on its wall
    first = events(folder, "match_robot_discarded")[0]["private"]["slot"]
    assert first != "drawn"
    steps = [e["step"] for e in events(folder, "crude_pick") if e["step"] != "register"]
    assert "pick_from_zone" not in steps and "place_in_hand" not in [e["step"] for e in events(folder, "crude_set_down")]
    was, maps = places(table), [s["map"] for s in person.states if s["map"]]
    after = next(m for m in maps if m["zone"] != maps[0]["zone"])
    assert tuple(after["zone"]) == was[first] and after["slots"][first] == maps[0]["zone"]
    ids = sorted(s["id"] for s in table.rig.spots)
    assert len(ids) == len(set(ids)) == 15 and len({tuple(s["xy"]) for s in table.rig.spots}) == 15
    mat = table.rig.mat
    off = {s: min(math.dist(t["xy"], table.player.spot_of[s]["xy"]) for t in mat.tiles) for s in table.slots}
    assert max(off.values()) < 0.03, off          # a tile on every slot, wherever it is now


def test_the_robot_draws_while_the_person_has_their_turn(monkeypatch, tmp_path):
    """Told of first, done before their discard is looked at, and kept from the match until the robot's turn."""
    ahead, asked = match_arm.ArmTable.draw_ahead, []

    def during(self, *args):
        asked.append(self.screen._posted.shown)
        ahead(self, *args)
    monkeypatch.setattr(match_arm.ArmTable, "draw_ahead", during)
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D", "6B"], throws=["RD"])
    assert asked[0]["title"] == "Your discard" and asked[0]["text"].startswith("THE ARM IS MOVING")
    order = [e["type"] for e in read_events(folder) if e["type"] in ("match_robot_drew", "match_human_discarded") or e["type"] == "crude_guess" and e["turn"] > 0]
    assert order[:5] == ["crude_guess", "match_robot_drew", "crude_guess", "match_human_discarded", "match_robot_drew"]


def test_the_early_draw_stays_clear_of_the_discard_area():
    """Where the person's hands may be as the arm moves: every move of it, to a drop zone at any of the 14 places and a second grip there, by the FK of its
    commands. Sideways too: a person may sit beside the robot's wall, which it has to go to."""
    from mahjong import camera_poses, kinematics, layout, sim
    poses = ("base_view_5", "base_view_6", "base_view_7")
    arm, far, aside, quiet = sim.connect(tiles=[])["arm"], [], [], {"log": lambda *_: None}
    arm.sleep, send = (lambda s: None), arm.send

    def watched(*args, **kwargs):
        out = send(*args, **kwargs)
        x, y = kinematics.pincer_tip(arm.commanded())[:2]
        far.append(x)
        aside.append(y)
        return out
    arm.send = watched
    arm.fold_by = camera_poses.get(poses[-1])["pose"]
    wall = next(s for s in layout.load("wall-stations-fwd")["spots"] if s["id"] == "L2")["xy"]

    def show():
        for name in poses:
            arm.go_to_pose(camera_poses.get(name)["pose"], direct=True)
    for spot in layout.load("even-hand14-fwd")["spots"]:
        x, y = spot["xy"]
        arm.rest()
        arm.step_aside()
        arm.step_back()
        arm.hover(wall[0] + 0.031, wall[1] - 0.005, 0.06, 0.045, 26, direct=True, **quiet)        # with the hover corrections of 20270101_114413_match
        show()
        arm.place(x + 0.048, y + 0.036, 0.045, direct=True, rest_after=False, **quiet)
        arm.rest()                                                                              # look_over, before it grips it again
        arm.place(x + 0.048, y + 0.036, 0.045, direct=True, rest_after=False, **quiet)          # held folded until HELD_WAIT_S was up
        arm.rest()
        arm.hover(x + 0.048, y + 0.036, 0.06, 0.045, 26, direct=True, **quiet)
        arm.rest()                                                                              # a miss
        arm.hover(x + 0.048, y + 0.036, 0.06, 0.045, 26, direct=True, **quiet)
        show()
        arm.place(x + 0.048, y + 0.036, 0.045, direct=True, rest_after=False, **quiet)
        arm.rest()
        assert max(far) < match_arm.AREA["x"][0] - 0.04, (spot["id"], max(far))
    assert max(aside) < wall[1] + 0.03, max(aside)


def test_until_the_robots_turn_the_arm_folds_past_the_base_camera(monkeypatch, tmp_path):
    from mahjong.arm import Arm
    rest, folds = Arm.rest, []
    monkeypatch.setattr(Arm, "rest", lambda self: (folds.append((persons[-1], self.fold_by is not None)), rest(self))[1])
    persons, ahead, draw = [False], match_arm.ArmTable.draw_ahead, match_arm.ArmTable.draw
    monkeypatch.setattr(match_arm.ArmTable, "draw_ahead", lambda self, *a: (persons.append(True), ahead(self, *a))[1])
    monkeypatch.setattr(match_arm.ArmTable, "draw", lambda self: (persons.append(False), draw(self))[1])
    hand(monkeypatch, tmp_path, [*HAND, "5C", "NW", "4D"], throws=["RD", "GD"])
    assert any(theirs for theirs, _ in folds) and all(past for theirs, past in folds if theirs)
    assert not any(past for theirs, past in folds if not theirs)


def test_a_person_beside_the_robots_wall_is_told_of_it(monkeypatch, tmp_path):
    from mahjong.match_screen import Screen
    post, posted = Screen.post, []
    monkeypatch.setattr(Screen, "post", lambda self, title, text="", **kwargs: (posted.append(text), post(self, title, text, **kwargs))[1])
    hand(monkeypatch, tmp_path, [*HAND, "NW"], stop_at="Your discard", menu={"seat": 1})
    assert play_match.BESIDE_WALL in posted[-1]


def test_naming_a_discard_doesnt_make_the_arm_set_its_tile_down(monkeypatch, tmp_path):
    """Two tiles new: a question, answered with a click. The tile drawn ahead goes from the jaws to the discards, or on the zone once it has been held for long enough."""
    lay = Person.lay

    def two(self, name):
        lay(self, name)
        if name == "RD":
            lay(self, "GD")
    monkeypatch.setattr(Person, "lay", two)
    monkeypatch.setattr(match_arm, "HELD_WAIT_S", 600)          # however slow the test's machine is
    on = {"Which tile did you discard?": {"pick": ["RD"]}}
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "EW", "6B"], throws=["RD"], on=on)
    assert "Which tile did you discard?" in [q["title"] for q in person.asked]
    log = read_events(folder)
    asked, answered = (next(i for i, e in enumerate(log) if e["type"] == kind and e["title"] == "Which tile did you discard?") for kind in ("page_asked", "page_answered"))
    assert not [e for e in log[:answered] if e["type"] == "crude_set_down" and e["step"] == "set_on_zone"] and asked < answered
    monkeypatch.setattr(match_arm, "HELD_WAIT_S", 0.0)
    monkeypatch.setattr("mahjong.match_screen.Screen.answered", lambda self, timeout=0: False)
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "EW", "6B"], throws=["RD"], on=on)
    assert "set_on_zone" in [e["step"] for e in events(folder, "crude_set_down")]


def test_an_unsure_name_is_asked_about_only_if_the_robot_would_take_it(monkeypatch, tmp_path):
    """"RD" read with a doubt: nothing hangs on it, so the page only says so, and has a button. The pair of WDs wants a WD."""
    monkeypatch.setattr(match_arm.ArmTable, "doubts", staticmethod(lambda tile: ["a doubt"]))
    title = "Which tile did you discard?"
    folder, person, _ = hand(monkeypatch, tmp_path, [*CLAIM, "NW", "SW"], throws=["RD"], stop_at="The robot discarded SW")
    assert title not in [q["title"] for q in person.asked] and "My RD is another tile" in person.asked[-1]["buttons"]
    assert [e["public"]["tile"] for e in events(folder, "match_human_discarded")] == ["RD"]
    folder, person, _ = hand(monkeypatch, tmp_path, [*CLAIM, "NW"], throws=["WD"], stop_at=title)
    assert "Yes, WD" in person.asked[-1]["buttons"] and not events(folder, "match_robot_declared")
    must = match_arm.ArmTable.your_discard
    monkeypatch.setattr(match_arm.ArmTable, "your_discard", lambda self, *a: (must(self, *a), setattr(self, "must_ask", True))[0])
    _, person, _ = hand(monkeypatch, tmp_path, [*CLAIM, "NW"], throws=["RD"], stop_at=title)
    assert person.asked[-1]["title"] == title


def test_a_discard_the_camera_named_wrong_is_put_right_at_the_robots_next(monkeypatch, tmp_path):
    answer = Person.answer

    def puts_right(self, q):
        if "My RD is another tile" in q["buttons"]:
            return {"button": q["buttons"].index("My RD is another tile")}
        return answer(self, q)
    monkeypatch.setattr(Person, "answer", puts_right)
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D"], throws=["RD"], on={"Which tile did you discard?": {"pick": ["GD"]}})
    assert {"tile": "GD", "read": "RD"} in [e["public"] for e in events(folder, "match_discard_named")]
    assert json.loads((folder / "checkpoint.json").read_text())["match"]["discards"]["human"] == ["GD"]
    assert "My GD is another tile" in [b for q in person.asked for b in q["buttons"]]


def stack_appears(monkeypatch, seen=True):
    """The person never presses "The robot's stack is laid"; the camera sees it (`seen`)."""
    from mahjong import wall_test
    answer, waited = Person.answer, []

    def plays_on(self, q):
        if q["title"] == "Your discard" and "The robot's stack is laid" in q["buttons"]:
            if seen:
                while "THE ARM IS MOVING" not in json.loads(fetch(self.url, "/state", seen=-1)[1])["question"]["text"]:
                    time.sleep(0.02)
            waited.append(q)
            q = {**q, "buttons": [b.replace("The robot's stack", "-") for b in q["buttons"]]}
        return answer(self, q)
    monkeypatch.setattr(Person, "answer", plays_on)
    monkeypatch.setattr(match_arm.lay, "stands", lambda *_: seen)
    monkeypatch.setattr(match_arm, "STILL_S", 0.05)
    assert wall_test.LEGEND
    return waited


def test_the_arm_draws_from_a_stack_it_sees_without_being_told(monkeypatch, tmp_path):
    waited = stack_appears(monkeypatch)
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D", "6B", "8C"], throws=["RD", "GD"])
    assert waited and "THE ARM MOVES by itself" in waited[0]["text"]
    assert "The robot needs a hand" not in [q["title"] for q in person.asked]
    order = [e["type"] for e in read_events(folder) if e["type"] == "match_human_discarded" or e["type"] == "crude_guess" and e["turn"] == 3]
    assert order[:2] == ["match_human_discarded", "crude_guess"]        # turn 3's came in the person's second turn


def test_a_stack_it_doesnt_see_is_asked_for_after_their_turn(monkeypatch, tmp_path):
    waited = stack_appears(monkeypatch, seen=False)
    _, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D", "6B", "8C"], throws=["RD", "GD"])
    assert waited and "The robot needs a hand" in [q["title"] for q in person.asked]


def test_beside_the_robots_wall_the_arm_waits_for_the_button(monkeypatch, tmp_path):
    monkeypatch.setattr(match_arm.ArmTable, "stack_seen", lambda self: pytest.fail("looked"))
    _, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D", "6B"], throws=["RD", "GD"], menu={"seat": 1})
    assert any('press "The robot\'s stack is laid"' in q["text"] and "by itself" not in q["text"] for q in person.asked)


def test_beside_the_robots_wall_a_stack_not_told_of_is_asked_for(monkeypatch, tmp_path):
    waited = stack_appears(monkeypatch, seen=False)
    monkeypatch.setattr(match_arm.ArmTable, "stack_seen", lambda self: pytest.fail("looked"))
    _, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D", "6B", "8C"], throws=["RD", "GD"], menu={"seat": 1})
    assert waited and "The robot needs a hand" in [q["title"] for q in person.asked]


def test_the_button_pressed_once_the_arm_has_drawn_costs_nothing(monkeypatch, tmp_path):
    """And why the last thing wasn't allowed stays on the page when the stack is seen."""
    answer, late = Person.answer, []

    def presses_late(self, q):
        if q["title"] == "Your discard" and "The robot's stack is laid" in q["buttons"] and not late:
            while "THE ARM IS MOVING" not in (shown := json.loads(fetch(self.url, "/state", seen=-1)[1])["question"])["text"]:
                time.sleep(0.02)
            late.append(shown)
        return answer(self, q)
    monkeypatch.setattr(Person, "answer", presses_late)
    monkeypatch.setattr(match_arm.lay, "stands", lambda *_: True)
    monkeypatch.setattr(match_arm, "STILL_S", 0.05)
    monkeypatch.setattr(match_arm, "HELD_WAIT_S", 600)
    ask = play_match.Play.ask_discard

    def refused_before(self, draws):
        if self.table.needs_stack():
            self.refused = "Not that."
        return ask(self, draws)
    monkeypatch.setattr(play_match.Play, "ask_discard", refused_before)
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D", "6B", "8C"], throws=["RD", "GD"])
    assert late and "Not that." in late[0]["text"]
    assert not [e for e in events(folder, "crude_set_down") if e["step"] == "set_on_zone" and e["turn"] == 3]
    assert len([e for e in events(folder, "crude_pick") if e["step"] == "draw" and e["turn"] == 3]) == 1


def test_a_hand_moving_at_the_wall_keeps_the_arm_waiting(monkeypatch, tmp_path):
    _, _, table = hand(monkeypatch, tmp_path, [*HAND, "NW"], stop_at="Your discard")
    camera, now = face_down_rig.table_of(table.rig), [100.0]
    empty = camera.snapshot()
    station = np.array(table.player.station["xy"])
    u, v = match_arm.layout.table_to_pixel([(*(station + (0.12, 0.05)), 0.0)], camera.intrinsics, camera.T_cam_to_base)[0].astype(int)
    monkeypatch.setattr(match_arm.time, "monotonic", lambda: now[0])
    standing = [True]
    monkeypatch.setattr(match_arm.lay, "stands", lambda *_: standing[0])

    def look(hand_at=None, after=0.5):
        now[0] += after
        frame = empty.copy()
        if hand_at is not None:
            frame[v - 8:v + 8, u + hand_at - 8:u + hand_at + 8] = (90, 120, 200)
        monkeypatch.setattr(camera, "snapshot", lambda: frame)
        return table.stack_seen()
    assert [look() for _ in range(5)] == [False, False, False, True, True]
    assert [look(at) for at in (0, 10, 20, 30)] == [False] * 4                  # a hand comes in, and moves
    assert [look() for _ in range(4)] == [False, False, False, True]
    assert [look(at) for at in range(40, 52, 2)] == [False] * 6                 # slowly: too little from one look to the next
    assert [look() for _ in range(4)] == [False, False, False, True]
    assert not look(after=5)                                                    # nobody looked in between
    standing[0] = False
    assert not look() and table.stillness is None


def test_a_tile_drawn_ahead_isnt_held_for_long(monkeypatch, tmp_path):
    monkeypatch.setattr(match_arm, "HELD_WAIT_S", 0.0)
    monkeypatch.setattr("mahjong.match_screen.Screen.answered", lambda self, timeout=0: False)
    folder, _, table = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D"], throws=["RD"])
    assert [e["step"] for e in events(folder, "crude_set_down")].count("set_on_zone") >= 1
    assert "pick_from_zone" in [e["step"] for e in events(folder, "crude_pick")]        # the robot threw it from there


def test_a_stop_with_the_next_tile_drawn_carries_on_with_it(monkeypatch, tmp_path):
    """Stop is pressed once the arm has the tile, the person still thinking."""
    stop = match_arm.ArmTable.stop
    monkeypatch.setattr(match_arm.ArmTable, "stop", lambda self: None)          # not in the middle of the draw
    folder, _, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D"], stop_at="Your discard")
    monkeypatch.setattr(match_arm.ArmTable, "stop", stop)
    assert json.loads((folder / "checkpoint.json").read_text())["table"]["ahead"] == {"read": "4D"}
    assert events(folder, "crude_set_down")[-1]["step"] == "set_on_zone_at_stop"
    folder.rename(folder.with_name("20200101_000000_match"))
    again, person, _ = hand(monkeypatch, tmp_path, [], "--resume", throws=["RD"])
    assert "On the drop zone: the robot's drawn tile" in person.asked[0]["text"]
    assert events(again, "match_robot_drew")[0]["private"]["read"] == "4D"


def test_the_robots_discard_is_named_before_the_arm_has_thrown_it(monkeypatch, tmp_path):
    from mahjong.match_screen import Screen
    post, posted = Screen.post, {}
    monkeypatch.setattr(Screen, "post", lambda self, title, text="", **kwargs: (posted.update({title: text}), post(self, title, text, **kwargs))[1])
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D"], throws=["RD"])
    seen = [(e["type"], e.get("title")) for e in read_events(folder)]
    assert seen.index(("page_asked", "The robot discarded NW")) < seen.index(("match_let_go", None))
    assert "The arm is bringing it" in posted["The robot discarded NW"]
    assert "The robot left your RD: put it in with the earlier discards." in posted["The robot discarded 4D"]


def test_places_traded_are_kept_over_a_stop(monkeypatch, tmp_path):
    folder, _, table = hand(monkeypatch, tmp_path, [*HAND, "5C", "7D"], stop_at="Your discard")
    saved = json.loads((folder / "checkpoint.json").read_text())["table"]["places"]
    assert saved["zone"]["xy"] == table.zone["xy"] and tuple(table.zone["xy"]) in places(table).values()
    folder.rename(folder.with_name("20200101_000000_match"))
    _, _, again = hand(monkeypatch, tmp_path, [], "--resume")
    assert {s: again.place_of(s) for s in saved} == saved and len({tuple(p["xy"]) for p in saved.values()}) == 14


def test_discards_in_a_container(monkeypatch, tmp_path):
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D"], throws=["RD"], menu={"on_table": 1})
    assert not events(folder, "match_discard_read") and "discard" not in [e["step"] for e in events(folder, "crude_set_down")]
    assert events(folder, "match_human_discarded")[0]["public"]["tile"] == "RD"
    assert not any("THE ARM IS MOVING" in q["text"] for q in person.asked)          # the robot doesn't draw while they reach to the container
    order = [e["type"] for e in read_events(folder) if e["type"] == "match_human_discarded" or e["type"] == "crude_guess" and e["turn"] > 0]
    assert order[:3] == ["crude_guess", "match_human_discarded", "crude_guess"]


def test_the_page_warns_before_the_arm_sets_down_what_it_drew(monkeypatch, tmp_path):
    """Their answer came while the tile was still in the jaws, and there's another question for them."""
    onto, said = match_arm.ArmTable.person_next, []

    def person_next(self):
        if self.has_next():
            said.append(str(self.screen._now))
        onto(self)
    monkeypatch.setattr(match_arm.ArmTable, "person_next", person_next)
    monkeypatch.setattr(match_arm, "HELD_WAIT_S", 600)          # still gripped as they say what happened
    _, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D"], on={"Your discard": {"button": 2}}, stop_at="Which tile is your kong of?")
    assert said and all("keep your hands" in s.lower() for s in said)


def test_pictures_from_before_the_persons_turn_arent_aimed_by_after_it(monkeypatch, tmp_path):
    """They laid a tile meanwhile, and may have nudged another."""
    views, turn = [], match_arm.ArmTable.robots_turn

    def robots_turn(self):
        theirs = self.rig.arm.fold_by is not None
        if theirs:
            self.player.view = "from before"
        turn(self)
        if theirs:
            views.append(self.player.view)
    monkeypatch.setattr(match_arm.ArmTable, "robots_turn", robots_turn)
    hand(monkeypatch, tmp_path, [*HAND, "NW", "4D"], throws=["RD"])
    assert views == [None]


def test_a_discard_the_camera_cant_be_sure_of_is_asked_about(monkeypatch, tmp_path):
    """Two new tiles (one from a meld, say), then the robot's own discard turned up late and read as the only new one."""
    folder, person, table = hand(monkeypatch, tmp_path, [*HAND, "NW"], throws=[], stop_at="Your discard")
    seen = []
    monkeypatch.setattr(table, "arm_moves", __import__("contextlib").nullcontext)
    monkeypatch.setattr(table.rig.arm, "rest", lambda: None)
    monkeypatch.setattr(table, "session", type("S", (), {"event": lambda *a, **k: None}))
    monkeypatch.setattr(table, "scan", lambda: list(seen))

    def tile(name, x=0.3, y=0.0, votes=None):
        return {"tile_name": name, "xy": (x, y), "confidence": 0.9, "votes": votes or {name: 1.0}}
    table.before = [tile("1C")]

    def read(*now, yours=("1C",), robots=("NW",), claimed=None):
        seen[:] = now
        return table.your_discard(robots, yours, claimed)
    assert read(tile("1C"), tile("SW", 0.35), robots=(), claimed="SW") == ("SW", False)                            # the robot's they took, for the meld: theirs isn't seen
    assert read(tile("1C"), tile("SW", 0.35), tile("5D", 0.4), robots=(), claimed="SW") == ("5D", True)
    assert read(tile("1C"), tile("5D", 0.35)) == ("5D", True)
    assert read(tile("1C"), tile("1C", 0.35)) == ("1C", True)                       # another copy of one that's there
    assert read(tile("1C", 0.45), tile("5D", 0.35)) == ("5D", True)                 # the old one nudged along
    assert read(tile("1C"), tile("5D", 0.35), tile("6D", 0.4)) == (None, False)
    assert read(tile("1C"), tile("5D", 0.35), tile("NW", 0.4)) == ("5D", True)      # the robot's, turned up late
    assert read(tile("1C"), tile("NW", 0.4)) == ("NW", False)
    assert read(tile("6D"), tile("5D", 0.35)) == ("5D", False)                      # the one that stayed put reads as another, or they moved two
    assert read(tile("1C"), tile("5D", 0.35, votes={"5D": 1.0, "6D": 0.9})) == ("5D", False)
    assert read(tile("1C"), tile("7C", 0.35)) == ("7C", False)                      # identity.ALWAYS_ASK_READS
    assert read(tile("1C"), tile("8D", 0.35), yours=("1C", "8D")) == ("8D", False)  # an 8D from before the first scan missed
    assert read(tile("1C"), tile("8D", 0.35), yours=("8D", "1C")) == read(tile("1C"), tile("8D", 0.35), robots=("8D", "NW")) == ("8D", False)     # an older one too, whoever's
    assert read() == (None, False)
    # the new one replaces the last, which may be out of view
    assert read(tile("5D", 0.35)) == ("5D", True)
    assert read(tile("5D")) == ("5D", True)                                         # right where it lay
    assert read(tile("5D"), tile("NW", 0.4)) == ("5D", False)                       # or the NW is theirs, and the 1C reads 5D
    assert read(tile("5D", 0.35), tile("NW", 0.4)) == ("5D", False)
    assert read(tile("5D", votes={"5D": 0.85, "1C": 0.15})) == ("5D", False)        # the 1C still has votes
    assert read(tile("5D"), tile("1C", 0.35)) == ("5D", False)                      # the 1C slid aside, or read as 5D with a second 1C thrown
    assert read(tile("1C")) == ("1C", False)                                        # the same kind again, or nothing thrown yet
    assert read(tile("1C"), tile("1C", 0.35), yours=("1C", "1C")) == ("1C", False)  # the first scan saw one of two
    table.before = [tile("1C"), tile("NW", 0.4)]
    assert read(tile("6D"), tile("NW", 0.4), tile("NW", 0.35)) == ("NW", False)     # theirs is the robot's kind, and the 1C reads 6D
    table.before = [tile("1C"), tile("5D", 0.4)]
    assert read(tile("5D")) == ("5D", False)                                        # an old one slid to where another was
    assert read(tile("5D"), tile("8D", 0.45)) == ("8D", True)
    table.before = [tile("1C", votes={"1C": 1.0, "5D": 0.9})]
    assert read(tile("5D")) == read(tile("5D", 0.35)) == ("5D", False)              # the same tile, maybe, read two ways
    assert read(tile("6D", 0.35)) == ("6D", True)
    # two turns of 20270101_114413_match, asked about with the old tile's name suggested: theirs lay where a WW had been, then where a 5D had
    table.before = [tile("WW"), tile("9C", 0.4)]
    assert read(tile("5D"), tile("9C", 0.4), tile("WW", 0.35), yours=("WW",)) == ("5D", False)
    table.before = [tile("5D"), tile("9C", 0.4)]
    assert read(tile("8B"), tile("9C", 0.4), tile("5D", 0.35), yours=("5D",)) == ("8B", False)
    table.before, (x, y) = [], match_arm.PILE["xy"]
    table.on_pile = [tile("3B", x, y), tile("NW", x + 0.03, y)]                     # nobody moved the robot's from its spot
    assert read(tile("3B", x, y), tile("NW", x + 0.03, y), tile("5D", 0.4), yours=()) == ("5D", True)
    assert read(tile("3B", x, y), tile("NW", x + 0.03, y), yours=()) == (None, False)
    assert read(tile("8B", x, y), tile("NW", x + 0.03, y), yours=()) == ("8B", False) and table.must_ask       # that 3B read another way, or theirs right on it
    table.on_pile = []
    table.before = [tile("7C")]
    assert read(tile("8C", 0.35)) == ("8C", False)                                  # identity.ALWAYS_ASK_READS: that 7C may have been an 8C


def test_each_discard_may_replace_the_last_one(monkeypatch, tmp_path):
    """One place for the person's discards, all others off the table: every read is sure and nothing is asked."""
    def lay(self, name):
        tiles = self.tables[0].rig.mat.tiles
        tiles[:] = [t for t in tiles if t["xy"] != [0.40, 0.0]]
        if not self.asked[-1]["title"].startswith("The robot discarded"):
            tiles.append({"tile_name": name, "xy": [0.40, 0.0], "yaw_deg": 0.0})
    monkeypatch.setattr(Person, "lay", lay)
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D", "6B"], throws=["RD", "GD"])
    assert [(e["name"], e["unsure"]) for e in events(folder, "match_discard_read")] == [("RD", []), ("GD", [])]
    assert "Which tile did you discard?" not in [q["title"] for q in person.asked]


def test_a_claim_on_a_misread_discard_is_taken_back(monkeypatch, tmp_path):
    reads = ["WD", "WD", "1C", "2C", "3C", "7D", "8D", "9D", "2B", "3B", "5D", "5D", "9C"]
    folder, person, _ = hand(monkeypatch, tmp_path, [*reads, "EW"], throws=["WD"], menu={"first": 1},
                             on={"The robot says pong": {"button": 2}, "Which tile did you discard?": {"pick": ["NW"]}})
    named = [e["public"] for e in events(folder, "match_discard_named")]
    assert named[0] == {"tile": "NW", "read": "WD"}
    assert "Turn its tiles back over" in [q["title"] for q in person.asked] and events(folder, "match_robot_passed")


def test_a_discard_is_dropped_from_7_cm_up_on_its_spot(monkeypatch, tmp_path):
    folder, _, table = hand(monkeypatch, tmp_path, [*HAND, "NW"], stop_at="Your discard")
    (let_go,) = events(folder, "match_let_go")
    assert 0.06 < let_go["tip_above_m"] < 0.09
    assert table.rig.mat.nearest(*match_arm.PILE["xy"], within_m=0.02) and "discard" not in [e["step"] for e in events(folder, "crude_set_down")]
    (x0, x1), (y0, y1) = match_arm.AREA["x"], match_arm.AREA["y"]
    assert x0 < match_arm.PILE["xy"][0] < x1 and y0 < match_arm.PILE["xy"][1] < y1


def test_a_robots_discard_taken_off_the_table_holds_nothing_up(monkeypatch, tmp_path):
    lay = Person.lay
    monkeypatch.setattr(Person, "lay", lambda self, name: None if self.asked[-1]["title"].startswith("The robot discarded") else lay(self, name))
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D", "6B"], throws=["RD", "GD"])
    titles = [q["title"] for q in person.asked]
    assert "Move the robot's discard off its spot" not in titles and "Which tile did you discard?" not in titles
    assert [e["unsure"] for e in events(folder, "match_discard_read")] == [[], []]


def test_a_stop_before_the_drop_puts_the_tile_back_in_its_slot(monkeypatch, tmp_path):
    """Not on the drop zone, where the robot's next tile may lie."""
    def stopped(self, *args):
        raise KeyboardInterrupt
    monkeypatch.setattr(match_arm.MatchPlayer, "to_container", stopped)
    folder, _, table = hand(monkeypatch, tmp_path, CLAIM, throws=["WD"], menu={"first": 1})
    slot = events(folder, "crude_pick")[-1]["spot"]
    down = events(folder, "crude_set_down")[-1]
    assert down["step"] == "set_on_zone_at_stop" and down["asked_xy"] == pytest.approx(table.player.spot_of[slot]["xy"], abs=0.04)


def test_a_discard_that_slips_on_the_way_is_asked_about(monkeypatch, tmp_path):
    let_go = match_arm.ArmTable.let_go

    def slips(self, *args):
        monkeypatch.setattr(self.player, "jaws_have_tile", lambda: False)
        try:
            let_go(self, *args)
        finally:
            monkeypatch.setattr(self.player, "jaws_have_tile", lambda: self.rig.arm.holding()[0])
    monkeypatch.setattr(match_arm.ArmTable, "let_go", slips)
    folder, person, _ = hand(monkeypatch, tmp_path, CLAIM, throws=["WD"], menu={"first": 1})
    assert any("dropped its discard" in q["text"] for q in person.asked) and events(folder, "crude_break")


def test_a_discard_lost_on_the_swing_to_its_spot_is_asked_about(monkeypatch, tmp_path):
    from mahjong.arm import Arm
    go, lost = Arm.go_to_pose, []

    def slips(self, pose, *args, **kwargs):
        go(self, pose, *args, **kwargs)
        if pose == match_arm.drop_pose() and not lost:
            lost.append(1)
            self.robot.holding = False
    monkeypatch.setattr(Arm, "go_to_pose", slips)
    folder, person, _ = hand(monkeypatch, tmp_path, CLAIM, throws=["WD"], menu={"first": 1})
    assert lost and any("dropped its discard" in q["text"] for q in person.asked)
    assert events(folder, "match_let_go")[0]["held"] is False


def test_tiles_on_the_robots_spot_hold_nothing_up(monkeypatch, tmp_path):
    """The owner's call (2027-01-01): the person's discard, or the robot's last, may lie where the next one drops."""
    lay = Person.lay
    monkeypatch.setattr(Person, "lay", lambda self, name: self.tables[0].rig.mat.tiles.append({"tile_name": name, "xy": [match_arm.PILE["xy"][0] + 0.02, match_arm.PILE["xy"][1]], "yaw_deg": 0.0})
                        if self.asked[-1]["title"] == "Your discard" and name == "RD" else lay(self, name))
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW", "4D"], throws=["RD"])
    titles = [q["title"] for q in person.asked]
    assert not [t for t in titles if "spot" in t or t.startswith("Take the robot's")] and "Which tile did you discard?" not in titles
    assert [e["public"]["tile"] for e in events(folder, "match_human_discarded")] == ["RD"] and len(events(folder, "match_let_go")) == 2


def test_the_page_says_which_tiles_to_turn_up_and_where(monkeypatch, tmp_path):
    reads = ["WD", "WD", "1C", "2C", "3C", "7D", "8D", "9D", "2B", "3B", "5D", "5D", "9C"]
    folder, person, table = hand(monkeypatch, tmp_path, reads, throws=["WD"], menu={"first": 1, "seat": 1})
    q = next(q for q in person.asked if q["title"] == "The robot says pong")
    assert q["mark"] == ["S1", "S2"] and "S1 (the row further from the robot, 1st from the robot's left); S2 (the row nearer the robot, 1st from the robot's left)" in q["text"]
    got = person.states[-1]["map"]
    assert got["seat"] == "left" and len(got["slots"]) == 13 and got["area"] and got["zone"] == table.zone["xy"]


def test_a_kong_of_the_robots_own(monkeypatch, tmp_path):
    """Four WD in its hand: the person takes one aside, and the drawn tile on the zone has its slot."""
    reads = ["WD", "WD", "WD", "WD", "1C", "2C", "3C", "7D", "8D", "9D", "2B", "3B", "5D"]
    folder, person, _ = hand(monkeypatch, tmp_path, [*reads, "EW", "SW"])
    (said,) = events(folder, "match_robot_declared")
    assert said["public"]["what"] == "kong"
    assert "Take the robot's tile at S1 and" in next(q["text"] for q in person.asked if q["title"] == "Put the kong's fourth tile aside")
    assert "pick_from_zone" not in [e["step"] for e in events(folder, "crude_pick")]
    drew = [e for e in events(folder, "match_robot_drew")]
    assert len(drew) == 2 and not events(folder, "crude_break")
    state = json.loads((folder / "checkpoint.json").read_text())["match"]
    assert len(state["laid"]) == 3 and "S1" not in state["laid"] and len(state["hand"]) == 10


def test_an_operator_at_the_terminal(monkeypatch, tmp_path):
    prompts, answers = [], iter(["S2=4C", "", "9B"])

    def ask(prompt, stopped):
        prompts.append(prompt)
        assert not stopped()
        return next(answers)
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW"], ask=ask, menu={"table": 1})
    assert len(prompts) == 3 and "drew NW" in prompts[2] and "simulated" not in "".join(prompts)
    assert (folder / "hand_check.jpg").exists()
    assert events(folder, "match_operator_hand")[0]["named"] == {"S2": "4C"}
    shots = events(folder, "holdup_shot")
    assert next(s for s in shots if s["spot"] == "S2")["tile"] == "4C" and shots[-1]["tile"] == "9B"


def test_a_tile_the_operator_thinks_about_isnt_held_for_long(monkeypatch, tmp_path):
    monkeypatch.setattr(match_arm, "HELD_WAIT_S", 0.0)
    held = []

    def ask(prompt, stopped):
        stopped()
        held.append(True)
        return ""
    folder, _, _ = hand(monkeypatch, tmp_path, [*HAND, "NW"], ask=ask, menu={"table": 1})
    assert held and "set_on_zone" in [e["step"] for e in events(folder, "crude_set_down")]


def test_an_unread_tile_is_thrown_and_an_unread_slot_swapped(monkeypatch, tmp_path):
    reads = [None, None, *HAND[1:], "1C", None, None]         # S1 and S2 unread, then both swapped; the draw twice
    folder, person, _ = hand(monkeypatch, tmp_path, reads)
    titles = [q["title"] for q in person.asked]
    assert "Swap the robot's tiles at S1 and S2" in titles
    assert "Which tile did the robot discard?" in titles


def test_stop_then_resume(monkeypatch, tmp_path, capsys):
    folder, _, _ = hand(monkeypatch, tmp_path, [*HAND, "NW"], "--policy", "sim", stop_at="Your discard")
    assert "play_match.py --sim-arm --policy sim --resume" in capsys.readouterr().out
    assert not events(folder, "match_match_over")
    folder.rename(folder.with_name("20200101_000000_match"))
    again, person, table = hand(monkeypatch, tmp_path, [], "--resume")
    assert person.asked[0]["title"] == "Put the table back as it was" and "The drop zone is clear" in person.asked[0]["text"]
    assert events(again, "match_match_over")


def test_stop_breaks_into_a_move(monkeypatch, tmp_path):
    """Pressed while the arm is moving, not at a question: the hand ends, and the arm is folded and closed."""
    from mahjong import crude_run
    draw = crude_run.Run.draw
    urls = []

    def stopped_in(self, plan):
        fetch(urls[0], "/stop", {})
        for _ in range(100):
            time.sleep(0.01)
        return draw(self, plan)
    monkeypatch.setattr(crude_run.Run, "draw", stopped_in)
    start = Person.start
    monkeypatch.setattr(Person, "start", lambda self: (urls.append(self.url), start(self))[1])
    folder, _, table = hand(monkeypatch, tmp_path, [*HAND, "NW"])
    assert not events(folder, "match_robot_drew") and not table.moving
    assert (folder / "checkpoint.json").exists()


@pytest.mark.parametrize("question, text, buttons", [
    ("Is there a tile left on L2? Enter = yes, one; 0 = none (the stack was one tile high); q = quit: ", "Is there a tile left on L2?", [("Yes", ""), ("None", "0")]),
    ("The jaws read 3.1. Is there a tile in the jaws? y/n: ", "The jaws read 3.1. Is there a tile in the jaws?", [("Yes", "y"), ("No", "n")]),
    ("Check the tile is where it should be. Enter = try again, h = do this one by hand: ", "Check the tile is where it should be.",
     [("Try again", ""), ("Do this one by hand", "h")]),
    ("Put it on S3\nEnter when done (s = skip, q = quit): ", "Put it on S3", [("Done", "")]),
    ("Find it, then Enter (q = quit): ", "Find it", [("Done", "")]),
    (f"They're close. {return_place.STRAIGHTEN}", "They're close. Straighten them", [("Done", ""), ("Go ahead anyway", "g")]),
    ("It has moved.\n  Put it back. (g = go on anyway): ", "It has moved.\n  Put it back.", [("Done", ""), ("Go on anyway", "g")])])
def test_a_terminal_question_as_buttons(question, text, buttons):
    assert match_arm.choices(question) == (text, buttons)


def test_the_walls_question_has_no_buttons_from_its_drawing():
    step = face_down_play.feed_step("L2")
    text, buttons = match_arm.choices(f"{wall_test.step_text(step)}\nEnter when done (s = skip, q = quit): ")
    assert buttons == [("Done", ""), ("The wall's empty", "e")] and text == "\n".join(step["lines"][:-1])


def test_a_draw_the_base_camera_missed_goes_on_the_zone_before_its_picked_again(monkeypatch, tmp_path):
    show, turns = face_down_rig.Rig._show, []

    def no_picture(self, rng, still_held):
        turns.append(1)
        return ([], [], "the base camera gave no frames") if len(turns) == 14 else show(self, rng, still_held)      # 13 of the hand, then the draw
    monkeypatch.setattr(face_down_rig.Rig, "_show", no_picture)
    folder, _, _ = hand(monkeypatch, tmp_path, [*HAND, "NW"])
    steps = [e["step"] for e in read_events(folder) if e["type"] in ("crude_set_down", "crude_pick") and e["turn"] == 1]
    assert steps[:3] == ["draw", "set_on_zone", "regrip"]
    assert events(folder, "match_robot_discarded")


def test_a_wrong_claim_is_turned_back_over(monkeypatch, tmp_path):
    reads = ["WD", "WD", "1C", "2C", "3C", "7D", "8D", "9D", "2B", "3B", "5D", "5D", "9C"]
    folder, person, _ = hand(monkeypatch, tmp_path, [*reads, "EW"], throws=["WD"], menu={"first": 1},
                             on={"The robot says pong": {"button": 1}, "Which tile is S1?": {"pick": ["RD"]}})
    titles = [q["title"] for q in person.asked]
    at = titles.index("Turn its tiles back over")
    assert "S1 and S2" in person.asked[at]["text"] and not any(t.startswith("Put your WD") for t in titles)
    assert events(folder, "match_robot_drew")


def test_a_kong_stopped_at_its_check_is_laid_as_before_it(monkeypatch, tmp_path):
    reads = ["WD", "WD", "WD", "WD", "1C", "2C", "3C", "7D", "8D", "9D", "2B", "3B", "5D"]
    folder, _, _ = hand(monkeypatch, tmp_path, [*reads, "EW"], stop_at="The robot says kong")
    folder.rename(folder.with_name("20200101_000000_match"))
    checked = []
    camera_ok = match_arm.drift_guard.camera_ok
    monkeypatch.setattr(match_arm.drift_guard, "camera_ok", lambda *a, **k: (checked.append(1), camera_ok(*a, **k))[1])
    again, person, _ = hand(monkeypatch, tmp_path, ["SW"], "--resume")
    assert "On the drop zone: the robot's drawn tile" in person.asked[0]["text"] and checked
    assert events(again, "match_match_over")


def test_a_stop_while_reading_the_hand_puts_the_tile_back(monkeypatch, tmp_path):
    """Its slot, not the drop zone: the tile isn't a drawn one."""
    show, turns = face_down_rig.Rig._show, []

    def stopped(self, rng, still_held):
        turns.append(1)
        if len(turns) == 3:
            raise KeyboardInterrupt
        return show(self, rng, still_held)
    monkeypatch.setattr(face_down_rig.Rig, "_show", stopped)
    folder, _, _ = hand(monkeypatch, tmp_path, HAND)
    last = events(folder, "crude_set_down")[-1]
    assert last["step"] == "set_on_zone_at_stop" and len(events(folder, "crude_set_down")) == 3
    assert last["asked_xy"] == pytest.approx(match_arm.play_face_down.layout.load("even-hand14-fwd")["spots"][2]["xy"], abs=0.02)


def test_the_log_keeps_what_the_terminal_blots_out(monkeypatch, tmp_path, capsys):
    before = sys.stdout
    folder, _, _ = hand(monkeypatch, tmp_path, [*HAND, "NW"])
    assert sys.stdout is before
    assert "S1: ??" in capsys.readouterr().out and "S1: 1C" in (folder / "session.log").read_text()


def test_an_operator_gets_a_photo_of_a_tile_the_reader_cant_name(monkeypatch, tmp_path):
    asked = iter(["", "7B"])
    folder, _, table = hand(monkeypatch, tmp_path, [*HAND, None, None], ask=lambda prompt, stopped: next(asked), menu={"table": 1})
    assert (folder / "tile_check.jpg").exists()
    assert events(folder, "holdup_shot")[-1]["tile"] == "7B"


def test_an_arm_that_stopped_answering_is_asked_about_on_the_page(monkeypatch, tmp_path):
    from mahjong import hardware
    seen = []
    draw = match_arm.ArmTable.draw

    def lost(self):
        if not seen:
            seen.append(self.hardware_ask(hardware.ARM_PROMPT))
            assert self.rig.arm.on_lost.func is hardware.recover_arm and self.player.hardware_ask == self.hardware_ask
        return draw(self)
    monkeypatch.setattr(match_arm.ArmTable, "draw", lost)
    _, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW"])
    assert seen == [""] and any("servo cable" in q["text"] and q["buttons"] == ["Done"] for q in person.asked)


# --- the 13 laid roughly, sorted by the arm ---

def laid(seed=0, n=13):
    """Tiles laid roughly, as far apart end to end as the slots are: nearer, where the sim's jaws are is out by more than the gap. None in the near right corner,
    where the tests' table (conftest's, of before the move the script was measured after) lies above the script's."""
    rng = np.random.default_rng(seed)
    spots = [(x, y) for x in (0.105, 0.155, 0.205) for y in (0.14, 0.064, -0.012, -0.0885, -0.165) if x > 0.11 or y > -0.05]
    return [([x + rng.uniform(-0.001, 0.001), y + rng.uniform(-0.01, 0.01)], rng.uniform(0 if y > 0.05 else -25, 25)) for x, y in spots[:n]]



def rough(monkeypatch, tmp_path, lay, reads=(*HAND, "NW"), stop_at="Your discard", **person):
    """A hand with the robot's tiles laid at `lay` [(xy, yaw)], stopped at the person's first discard."""
    monkeypatch.setattr(sort_hand, "scatter", lambda rng, n: lay)
    monkeypatch.setattr(wrist_shadow.Drift, "add", lambda *a: None)        # the sim's wrist camera and jaws don't agree, so it says something has moved
    return hand(monkeypatch, tmp_path, reads, "--policy", "scripted_pick", stop_at=stop_at, menu={"sort": 1}, **person)


def on_slots(table, within_m=0.012):
    backs = [t["xy"] for t in table.rig.mat.tiles if sort_hand.in_area(t["xy"])]
    return [s for s in table.slots if any(math.dist(xy, table.player.spot_of[s]["xy"]) <= within_m for xy in backs)]


def test_tiles_laid_roughly_are_sorted_and_read(monkeypatch, tmp_path, capsys):
    """Every tile ends on a slot, straight, read once, with one trip for both; then the wall is asked for and the hand goes on."""
    folder, person, table = rough(monkeypatch, tmp_path, laid(5))
    titles = [q["title"] for q in person.asked]
    assert titles[1:3] == ["Lay the robot's tiles", "Build the robot's wall"]
    assert sorted(on_slots(table)) == sorted(table.slots)
    (done,) = events(folder, "sort_done")
    assert done["empty"] == [] and not events(folder, "crude_break")
    reads = events(folder, "fd_register_read")
    assert len(reads) == 13 and {r["slot"] for r in reads} == set(table.slots)
    state = json.loads((folder / "checkpoint.json").read_text())["match"]
    named = {r["slot"]: r["guess"]["name"] for r in reads}
    thrown = next((e["private"]["slot"] for e in events(folder, "match_robot_discarded")), None)
    assert all(state["hand"].get(s) == n for s, n in named.items() if s != thrown)        # the name went with the tile
    landed = [e for e in events(folder, "sort_landed") if not e["straightened"]]
    assert len(landed) == 13 and max(e["off_m"] for e in landed) < 0.012
    assert all(abs(t["yaw_deg"] - 2.7) < 7 for t in table.rig.mat.tiles if sort_hand.in_area(t["xy"]))        # from up to 25; the camera reads a turn to a few degrees
    assert not {t for line in capsys.readouterr().out.splitlines() if not re.match(r"(The robot|You) discarded", line) for t in TILE.findall(line)}


def test_two_tiles_touching_are_left_for_the_person(monkeypatch, tmp_path):
    """The arm sorts the rest, then asks once, for all the slots it couldn't fill."""
    tiles = [(xy, 0.0) for xy, _ in laid()]
    (x, y), _ = tiles[-1]          # the far right corner, and the one beside it pushed up against it
    tiles[-2] = ([x, y + 0.028], 0.0)
    answer = Person.answer

    def by_hand(self, q):
        if q["title"].startswith("Put "):
            table, empty = self.tables[0], q["mark"]
            loose = [t for t in table.rig.mat.tiles if sort_hand.in_area(t["xy"]) and all(math.dist(t["xy"], table.player.spot_of[s]["xy"]) > 0.014 for s in table.slots if s not in empty)]
            for tile, slot in zip(loose, empty, strict=True):
                tile.update(xy=list(table.player.spot_of[slot]["xy"]), yaw_deg=2.7)
        return answer(self, q)
    monkeypatch.setattr(Person, "answer", by_hand)
    folder, person, table = rough(monkeypatch, tmp_path, tiles)
    (asked,) = [q for q in person.asked if q["title"].startswith("Put ")]
    assert set(asked["mark"]) == set(events(folder, "sort_done")[0]["empty"]) and 1 <= len(asked["mark"]) <= 2
    assert sorted(on_slots(table)) == sorted(table.slots) and len(events(folder, "fd_register_read")) + len(asked["mark"]) >= 13


def test_the_wrong_number_of_tiles_is_asked_about(monkeypatch, tmp_path):
    lay = laid(n=12)
    _, person, _ = rough(monkeypatch, tmp_path, lay, stop_at="Check the robot's tiles")
    assert "sees 12 tiles" in person.asked[-1]["text"] and person.asked[-1]["buttons"] == ["Look again", "Go on: I'll lay those the arm can't"]


def test_a_tile_the_wrist_cant_follow_is_said_while_the_person_is_there(monkeypatch, tmp_path):
    lay = laid()
    lay[0] = (lay[0][0], -26.0)         # the robot's left, clockwise
    lay[-1] = (lay[-1][0], 84.0)
    _, person, _ = rough(monkeypatch, tmp_path, lay, stop_at="Check the robot's tiles")
    assert "is turned too far for its wrist" in person.asked[-1]["text"] and re.search(r"is turned too far[;.]", person.asked[-1]["text"])


def test_a_tile_knocked_off_its_slot_is_read_again(monkeypatch, tmp_path):
    """Which of two tiles is which isn't known once one has moved unseen: the name isn't carried over."""
    read, knocked = sort_hand.HandSort.read, []

    def then_knocked(self, tile, spot):
        done = read(self, tile, spot)
        if not knocked:
            knocked.append(spot["id"])
            mat = self.p.rig.mat
            at = mat.nearest(*spot["xy"], within_m=0.03)
            free = next(xy for xy in ([0.19, y / 100] for y in range(-17, 16)) if all(math.dist(xy, t["xy"]) > 0.05 for t in mat.tiles))
            at["xy"] = free
        return done
    monkeypatch.setattr(sort_hand.HandSort, "read", then_knocked)
    folder, _, table = rough(monkeypatch, tmp_path, [([x, y], 0.0) for x in (0.105, 0.155) for y in (-0.16, -0.11, -0.06, 0.0, 0.05, 0.10, 0.145)][:13])
    assert knocked and len(events(folder, "fd_register_read")) == 14
    assert sorted(on_slots(table)) == sorted(table.slots)


def test_the_sort_is_offered_only_with_the_scripted_pick(monkeypatch, tmp_path):
    _, person, _ = hand(monkeypatch, tmp_path, [*HAND, "NW"], stop_at="Lay the tiles")
    assert "sort" not in [f["name"] for f in person.asked[0]["form"]]


def test_tiles_the_game_leaves_out_are_swapped_in_one_go(monkeypatch, tmp_path):
    """Honours left out, two of them in the hand: one question, as it took two stops in 20270101_112506_match."""
    folder, person, _ = hand(monkeypatch, tmp_path, [*HAND[:11], "EW", "SW", "2B", "3B", "4D"], menu={"play_H": 1}, stop_at="Your discard")
    assert [q["title"] for q in person.asked if q["title"].startswith("Swap")] == ["Swap the robot's tiles at S13 and S14"]
    assert [e["slot"] for e in events(folder, "match_swapped")] == ["S13", "S14"]


def test_a_miss_is_looked_for_again_and_a_slot_filled_meanwhile_isnt_set_down_on(monkeypatch, tmp_path):
    """The first try pushes its tile 15 mm along, and another lands in the slot it was meant for: back down it goes, and every tile still finds a slot."""
    aim, pushed = sort_hand.HandSort.aim, []

    def then_pushed(self, spot, again):
        if again and not pushed:
            mat = self.p.rig.mat
            tile = mat.nearest(*spot["xy"], within_m=0.01)
            tile["xy"] = [tile["xy"][0], tile["xy"][1] + 0.015]
            pushed.append(list(tile["xy"]))
        got = aim(self, spot, again)
        if again and len(pushed) == 1:
            pushed.append((list(got["aim_xy"]), list(spot["xy"])))
        return got
    monkeypatch.setattr(sort_hand.HandSort, "aim", then_pushed)
    pick, calls, room = face_down_rig.Rig.pick, [], sort_hand.room_at

    def misses_once(self, name, spot, **how):
        calls.append(name)
        if len(calls) == 1:
            got = pick(self, name, spot, **how)
            x, y = spot["xy"]
            self.mat.release([x, y], 0.0)
            self.arm.robot.holding = False
            self.arm.rest()
            return {**got, "holding": False, "gripper_measured": 0.0, "run": {**got["run"], "stop_reason": "gave up"}}
        return pick(self, name, spot, **how)
    monkeypatch.setattr(face_down_rig.Rig, "pick", misses_once)

    def taken_once(to, spots, others, shift_m=sort_hand.SHIFT_M):
        if len(calls) == 2 and "blocked" not in calls and shift_m == sort_hand.SHIFT_LAST_M:
            calls.append("blocked")
            return None
        return room(to, spots, others, shift_m)
    monkeypatch.setattr(sort_hand, "room_at", taken_once)
    folder, _, table = rough(monkeypatch, tmp_path, laid())
    assert math.dist(pushed[1][0], pushed[0]) < 0.004 and math.dist(pushed[1][1], pushed[0]) < 0.004
    assert any("isn't clear any more" in e["what"] for e in events(folder, "crude_break"))
    assert sorted(on_slots(table)) == sorted(table.slots) and len(events(folder, "fd_register_read")) == 13


def test_a_tile_the_first_looks_missed_is_one_of_the_thirteen(monkeypatch, tmp_path):
    find = sort_hand.HandSort.find

    def misses_one(self):
        find(self)
        self.tiles.pop()
        return ""
    monkeypatch.setattr(sort_hand.HandSort, "find", misses_one)
    folder, person, table = rough(monkeypatch, tmp_path, laid())
    assert "The robot needs a hand" not in [q["title"] for q in person.asked]
    assert sorted(on_slots(table)) == sorted(table.slots) and events(folder, "sort_done")[0]["empty"] == []


def test_a_stop_while_sorting_puts_the_tile_back_where_it_was(monkeypatch, tmp_path):
    """Beside empty slots, which an ordinary set-down takes for taken."""
    at = []

    def stopped(self, *args):
        at.append(list(self.sorter.held["xy"]))
        raise match_arm.Stopped
    monkeypatch.setattr(match_arm.MatchPlayer, "show_held", stopped)
    folder, _, _ = rough(monkeypatch, tmp_path, laid())
    (down,) = events(folder, "crude_set_down")
    assert down["step"] == "set_on_zone_at_stop" and down["spot_xy"] == pytest.approx(at[0]) and down["off_spot_m"] == 0


def test_an_unsure_tile_is_shown_again_without_asking_anyone(monkeypatch, tmp_path):
    """Put back among slots still empty, with loose tiles near them."""
    folder, person, table = rough(monkeypatch, tmp_path, laid(), reads=[("1C", 0.3), "1C", ("2C", 0.3), *HAND[1:], "NW"])
    assert len(events(folder, "crude_regrip")) == 2 and "The robot needs a hand" not in [q["title"] for q in person.asked]
    assert sorted(on_slots(table)) == sorted(table.slots)


def dropped(monkeypatch, land):
    """The first tile the sort sets on a slot comes out of the jaws on the way instead: `land(mat, tile)` puts it somewhere."""
    read, done = sort_hand.HandSort.read, []

    def then_dropped(self, tile, spot):
        got = read(self, tile, spot)
        if not done:
            done.append(spot["id"])
            mat = self.p.rig.mat
            land(mat, mat.nearest(*spot["xy"], within_m=0.03))
        return got
    monkeypatch.setattr(sort_hand.HandSort, "read", then_dropped)
    return done


def test_a_tile_that_fell_off_the_mat_leaves_its_slot_to_the_person(monkeypatch, tmp_path):
    """Nothing was seen on the slot it was sent to. It's asked about before another goes beside it, and what the person lays there is read."""
    done = dropped(monkeypatch, lambda mat, tile: mat.tiles.remove(tile))
    answer = Person.answer

    def lay_it(self, q):
        if at := re.search(r"set down on (S\d+)", q["text"]):
            for s in [at[1]]:
                self.tables[0].rig.mat.tiles.append({"tile_name": config.BACK, "xy": list(self.tables[0].player.spot_of[s]["xy"]), "yaw_deg": 2.7, "back_up_m": 0.0})
        return answer(self, q)
    monkeypatch.setattr(Person, "answer", lay_it)
    folder, person, table = rough(monkeypatch, tmp_path, laid())
    (asked,) = [q for q in person.asked if "set down on" in q["text"]]
    assert f"set down on {done[0]}." in asked["text"] and events(folder, "sort_done")[0]["empty"] == []
    assert len(events(folder, "fd_register_read")) == 14
    assert sorted(on_slots(table)) == sorted(table.slots)


def test_a_tile_that_fell_face_up_is_turned_over_before_the_arm_goes_on(monkeypatch, tmp_path):
    """The sort goes by backs, so it would have set the next tile down on it."""
    done = dropped(monkeypatch, lambda mat, tile: tile.update(tile_name="5B"))
    scan, answer, sets = sort_hand.HandSort.sides, Person.answer, []
    monkeypatch.setattr(sort_hand.HandSort, "sides", lambda self: (lambda got: (sets.append(len(got[1])), got)[1])(scan(self)))

    def turn_it(self, q):
        if "face up in the robot's area" in q["text"]:
            for t in self.tables[0].rig.mat.tiles:
                if sort_hand.in_area(t["xy"]):
                    t["tile_name"] = config.BACK
        return answer(self, q)
    monkeypatch.setattr(Person, "answer", turn_it)
    folder, person, table = rough(monkeypatch, tmp_path, laid())
    assert done and sum("face up in the robot's area" in q["text"] for q in person.asked) == 1 and sum(sets) == 2
    assert sorted(on_slots(table)) == sorted(table.slots)
