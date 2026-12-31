"""play_match.py as on the arm (scripts/match_arm.py), with the simulated arm and cameras: the arm's moves, the page's questions, and that
neither the page nor the terminal gives the robot's tiles away."""
import json
import re
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import match_arm  # noqa: E402  (scripts/ has to be on the path first)
import play_match  # noqa: E402
from test_play_face_down import script_in  # noqa: E402
from test_play_match import MENU, TILE, fetch  # noqa: E402

from mahjong import face_down_play, face_down_rig, return_place, wall_test  # noqa: E402
from mahjong.session import read_events  # noqa: E402

HAND = ["1C", "2C", "3C", "5C", "5C", "7D", "7D", "9D", "9D", "1B", "1B", "EW", "SW"]


class Person(threading.Thread):
    """At the page: throws the tiles in `throws`, then says their wall is empty. `on`: {a question's title: its answer}."""

    def __init__(self, url, throws=(), on=None, menu=None, stop_at=None):
        super().__init__(daemon=True)
        self.url, self.throws, self.on, self.menu, self.stop_at = url, list(throws), on or {}, {**MENU, **(menu or {})}, stop_at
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

    def answer(self, q):
        assert len(self.asked) < 60, "asked over and over"
        if at := re.search(r"Take the robot's tile at (S\d+) and", q["text"]):       # as a person would, off the simulated mat
            table = self.tables[0]
            table.rig.mat.tiles.remove(table.rig.mat.nearest(*table.player.spot_of[at[1]]["xy"], within_m=0.03))
        if q["form"]:
            return {"form": self.menu}
        if q["title"] in self.on:
            return self.on[q["title"]]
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
    assert sum("onto L2" in q["text"] or "next stack" in q["text"].lower() for q in person.asked if q["title"] == "The robot needs a hand") == 1
    assert titles[-1] == "Turn up the robot's tiles" and events(folder, "match_end_check")[0]["wrong"] == {}
    out = capsys.readouterr().out
    before_the_end = out.split("Nobody won")[0]
    said = {t for line in before_the_end.splitlines() if not re.match(r"(The robot|You) discarded", line) for t in TILE.findall(line)}
    assert said == set()                        # face-down play prints its reads: masked
    assert "??" in out
    public = {"RD", "GD", *(e["public"]["tile"] for e in events(folder, "match_robot_discarded"))}
    assert set(TILE.findall(shown_to_the_person(person))) <= public
    assert len(events(folder, "holdup_shot")) == 16         # every hold filed for the reader's review


def test_the_robot_takes_a_discard_through_the_drop_zone(monkeypatch, tmp_path):
    """A pong: the person's WD is laid on the zone, picked off it, and set where the thrown tile was."""
    reads = ["WD", "WD", "1C", "2C", "3C", "7D", "8D", "9D", "2B", "3B", "5D", "5D", "9C"]
    folder, person, table = hand(monkeypatch, tmp_path, reads, throws=["WD"], menu={"first": 1})
    (said,) = events(folder, "match_robot_declared")
    assert said["public"]["what"] == "pong"
    assert "Put your WD on the drop zone" in [q["title"] for q in person.asked]
    picks = [e for e in events(folder, "crude_pick") if e["turn"] == 0 and e["step"].startswith("pick_from")]
    assert [p["spot"] for p in picks] == [picks[0]["spot"], table.zone["id"]] and picks[0]["spot"] != table.zone["id"]
    (down,) = [e for e in events(folder, "crude_set_down") if e["step"] == "place_in_hand"]
    state = json.loads((folder / "checkpoint.json").read_text())["match"]
    assert state["laid"][picks[0]["spot"]] == "WD" and len(state["laid"]) == 3 and len(state["hand"]) == 10


def test_a_kong_of_the_robots_own(monkeypatch, tmp_path):
    """Four WD in its hand: the person takes one aside, and the drawn tile goes from the zone into that slot."""
    reads = ["WD", "WD", "WD", "WD", "1C", "2C", "3C", "7D", "8D", "9D", "2B", "3B", "5D"]
    folder, person, _ = hand(monkeypatch, tmp_path, [*reads, "EW", "SW"])
    (said,) = events(folder, "match_robot_declared")
    assert said["public"]["what"] == "kong"
    assert "Take the robot's tile at S1 and" in next(q["text"] for q in person.asked if q["title"] == "Put the kong's fourth tile aside")
    (down,) = [e for e in events(folder, "crude_set_down") if e["step"] == "place_in_hand"][:1]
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
    assert held and [e["step"] for e in events(folder, "crude_set_down")][-1] in ("set_on_zone", "place_in_hand")


def test_an_unread_tile_is_thrown_and_an_unread_slot_swapped(monkeypatch, tmp_path):
    reads = [None, None, *HAND[1:], "1C", None, None]         # S1 twice unread (its second look too), then its swap; the draw twice
    folder, person, _ = hand(monkeypatch, tmp_path, reads)
    titles = [q["title"] for q in person.asked]
    assert "Swap the robot's tile at S1" in titles
    assert "Which tile did the robot discard?" in titles


def test_stop_then_resume(monkeypatch, tmp_path, capsys):
    folder, _, _ = hand(monkeypatch, tmp_path, [*HAND, "NW"], "--policy", "sim", stop_at="Your discard")
    assert "play_match.py --sim-arm --policy sim --resume" in capsys.readouterr().out
    assert not events(folder, "match_match_over")
    folder.rename(folder.with_name("20200101_000000_match"))
    again, person, table = hand(monkeypatch, tmp_path, [], "--resume")
    assert person.asked[0]["title"] == "Put the table back as it was" and "The drop zone is clear" in person.asked[0]["text"]
    assert events(again, "match_match_over") and table.player.wall_left == 1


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
    assert "S1 and S2" in person.asked[at]["text"] and "Put your WD on the drop zone" not in titles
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
