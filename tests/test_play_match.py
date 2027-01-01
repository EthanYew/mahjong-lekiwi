"""A whole simulated hand through the page, as a browser plays it: scripts/play_match.py and mahjong/match_screen.py end to end."""
import json
import random
import re
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import play_match  # noqa: E402  (scripts/ has to be on the path first)

from mahjong import config, game, match, match_screen  # noqa: E402
from mahjong.match_screen import Screen, Stopped  # noqa: E402
from mahjong.session import read_events  # noqa: E402

TILE = re.compile(r"\b(?:[1-9][CDB]|EW|SW|WW|NW|WD|GD|RD)\b")
MENU = {"table": 0, "rules": 0, "min_faan": 1, "chow": 0, "seven_pairs": 0, "play_C": 0, "play_D": 0, "play_B": 0, "play_H": 0, "first": 0, "seat": 0}


@pytest.fixture(autouse=True)
def own_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SESSIONS", tmp_path / "sessions")


def fetch(url, path, body=None, **query):
    """(status, answer) of a request to a page's server, with the page's own key unless `key` is given."""
    base, key = url.split("/?key=")
    query = "&".join(f"{k}={v}" for k, v in {"key": key, **query}.items())
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{base}{path}?{query}", data=data), timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class Browser(threading.Thread):
    """Plays one page: presses something allowed at each question. Keeps every state it was sent."""

    def __init__(self, url, menu=None, seed=0, stop_after=None, honest=True):
        super().__init__(daemon=True)
        self.url, self.menu, self.rng, self.stop_after, self.honest = url, {**MENU, **(menu or {})}, random.Random(seed), stop_after, honest
        self.states, self.asked, self.error = [], 0, None

    def run(self):
        seen, last = -1, None
        try:
            while True:
                status, raw = fetch(self.url, "/state", seen=seen)
                assert status == 200
                state = json.loads(raw)
                self.states.append(state)
                seen, q = state["version"], state["question"]
                if q is None or q["id"] == last:
                    continue
                last = q["id"]
                self.asked += 1
                if self.stop_after and self.asked > self.stop_after:
                    fetch(self.url, "/stop", {})
                    return
                status, _ = fetch(self.url, "/answer", {"id": q["id"], "answer": self.answer(q)})
                assert status == 200, q
                if q["buttons"] == ["Close"]:
                    return
        except OSError:         # the game closed its server
            return
        except Exception as e:  # kept for the test's own thread
            self.error = e

    def answer(self, q):
        really = re.search(r"it's (?:really )?(\w+)", q["text"])
        if q["form"]:
            return {"form": self.menu}
        if q["buttons"][:1] == ["They're right"]:
            said = dict(re.findall(r"(the drawn tile|S\d+) is (\w+)", q["text"].split("(Simulated")[0]))
            real = dict(re.findall(r"(the drawn tile|S\d+) is (\w+)", q["text"].split("(Simulated")[1]))
            return {"button": 0 if said == real else 1}
        if q["pick"] and really:
            return {"pick": [really[1]]}
        if q["title"].startswith("The robot discarded"):
            if really[1] not in q["title"] and self.honest:
                return {"button": next(i for i, b in enumerate(q["buttons"]) if b.startswith("It isn't"))}
            if "isn't" not in q["text"] and "worth" not in q["text"]:       # try to win once
                return {"button": q["buttons"].index("Win")}
            claims = [i for i, b in enumerate(q["buttons"]) if " with " in b]
            return {"button": self.rng.choice(claims) if claims and self.rng.random() < 0.4 else 0}
        if q["title"] == "Your discard":
            if "Win" in q["buttons"] and "isn't" not in q["text"] and "worth" not in q["text"]:
                return {"button": q["buttons"].index("Win")}
            if "five of" in q["text"]:      # a name left wrong earlier: throw something else
                return {"pick": [self.rng.choice(q["pick"]["from"])]}
            best, _ = game.choose_discard(q["pick"]["from"], None)
            return {"pick": [best["tile_name"]]}
        return {"button": 0}


class AtTerminal:
    """The operator: types the simulated tiles' real names, as they're printed."""

    def __init__(self):
        self.asked = 0

    def __call__(self, prompt, stopped):
        self.asked += 1
        if really := re.search(r"really (\w+)", prompt):
            return "" if f"drew {really[1]} " in prompt else really[1].lower()
        return " ".join(f"{s}={n}" for s, n in self.play.table.robot.items()) if "Name" in prompt or self.asked == 1 else ""


def play(*argv, menu=None, seed=0, stop_after=None, monkeypatch=None):
    """Plays a hand; returns (session folder, the player's browser, the operator)."""
    people, operator = [], AtTerminal()
    if monkeypatch:
        start = play_match.Play.start
        monkeypatch.setattr(play_match.Play, "start", lambda self, *args: (setattr(operator, "play", self), start(self, *args))[1])

    def on_screen(screen):
        people.append(Browser(screen.url(), menu, seed, stop_after))
        people[0].start()

    folder = play_match.main(["--sim", "--no-browser", *argv], on_screen, operator)
    people[0].join(timeout=30)
    if people[0].error:
        raise people[0].error
    return folder, people[0], operator


def result(folder):
    return next((e["public"]["result"] for e in read_events(folder) if e["type"] == "match_match_over"), None)


def leaks(states):
    """What the person was sent that names a tile not in public, theirs, or simulated truth they're told on purpose."""
    out = []
    for s in states:
        assert set(s) == {"version", "view", "now", "said", "stopped", "question", "map"}
        view, q = s["view"], s["question"] or {"title": "", "text": "", "buttons": []}
        if not view:
            assert not TILE.findall(" ".join(s["now"].get("doing", {}).values()))
            continue
        assert set(view) == {"rules", "turn", "phase", "seats", "melds", "discards", "left", "offered", "robot_tiles", "human_tiles", "showing", "result", "yours", "laid", "taken"}
        ok = {*view["yours"], *view["discards"]["robot"], *view["discards"]["human"], *(t for m in view["melds"].values() for d in m for t in d["tiles"])}
        ok |= set((view["showing"] or {}).get("names", {}).values()) | {t for g in (view["result"] or {}).get("groups", []) for t in g}
        text = " ".join([q["title"], q["text"].split("(Simulated")[0], *q["buttons"], *s["now"]["doing"].values()])
        if extra := set(TILE.findall(text)) - ok:
            out.append((q["title"], extra))
    return out


@pytest.mark.parametrize("seed, menu, options", [
    (1, {}, ()),
    (2, {"first": 1}, ("--misread", "0.08", "--unread", "0.08")),
    (3, {"rules": 1, "min_faan": 3}, ("--misread", "0.05")),
    (4, {"rules": 1, "chow": 1, "seven_pairs": 1}, ("--unread", "0.1")),
    (5, {}, ("--misread", "0.15")),
])
def test_a_whole_hand_through_the_page(seed, menu, options, capsys):
    folder, person, operator = play("--seed", str(seed), *options, menu=menu, seed=seed)
    assert result(folder) and operator.asked == 0
    assert leaks(person.states) == []
    assert "operator" not in capsys.readouterr().out.lower()
    start = read_events(folder)[0]
    assert start["sim"] and start["rules"]["name"] == ("hk" if menu.get("rules") else "chicken")


def test_with_an_operator_every_misread_is_caught_at_the_terminal(monkeypatch):
    folder, person, operator = play("--seed", "6", "--misread", "0.2", "--unread", "0.1", menu={"table": 1}, seed=6, monkeypatch=monkeypatch)
    assert result(folder) and leaks(person.states) == []
    events = read_events(folder)
    assert next(e for e in events if e["type"] == "match_match_over")["private"]["silent_errors"] == []
    assert any(e["read"] != e["name"] for e in events if e["type"] == "match_operator_drawn")
    assert any(s["now"].get("on") == "operator" and s["question"] is None for s in person.states)


def test_the_operators_answers(capsys):
    typed = iter(["S2=5c", "nonsense", "S3=EW", "", "", "zz", "9d"])
    operator = play_match.Operator(lambda prompt: next(typed))
    reads = {"S1": "1C", "S2": None, "S3": "2C"}
    assert operator.hand(reads, reads) == {"S1": "1C", "S2": "5C", "S3": "EW"} and reads["S2"] is None
    assert operator.drawn("7B", "7B") == "7B"
    assert operator.drawn(None, "9D") == "9D"
    with pytest.raises(Stopped):
        play_match.Operator(lambda prompt: "q").drawn("7B", "7B")
    assert "five of" not in capsys.readouterr().out


def test_stop_on_the_page_ends_the_operators_question(monkeypatch):
    """The terminal is waiting for a line nobody types."""
    import os
    r, w = os.pipe()
    with os.fdopen(r) as stdin, os.fdopen(w, "w") as keys:
        monkeypatch.setattr(sys, "stdin", stdin)
        answers = iter([False, False, True])
        with pytest.raises(Stopped):
            play_match.terminal_ask("? ", lambda: next(answers))
        keys.write("5C\n")
        keys.flush()
        assert play_match.terminal_ask("? ", lambda: False) == "5C"


def test_the_page_says_whose_turn_it_is_and_what_to_do():
    _, person, _ = play("--seed", "1", seed=1)
    for s in person.states:
        q, now = s["question"], s["now"]
        if q and s["view"]:
            assert now["on"] == "you" and now["doing"]["you"] and now["doing"]["robot"]
            if q["title"] == "Your discard":
                assert now["turn"] == "human"
            if q["title"].startswith("The robot discarded"):
                assert now["turn"] == "robot"
                assert q["buttons"][0] == "Pass" and q["fixes"] == 2


def test_a_stopped_hand_carries_on_to_the_same_table():
    folder, _, _ = play("--seed", "1", stop_after=9, seed=1)
    assert result(folder) is None
    folder = folder.rename(folder.with_name("20260101_000000_match"))       # folders are named to the second, and this plays two in one
    left = json.loads((folder / play_match.CHECKPOINT).read_text())
    again, person, _ = play("--resume", seed=1)
    assert again != folder and result(again)
    first = next(s["view"] for s in person.states if s["view"])
    assert first["discards"] == left["match"]["discards"]
    with pytest.raises(SystemExit, match="is finished"):
        play_match.find_checkpoint(again.name, True, "sim")
    with pytest.raises(SystemExit, match="No stopped hand"):        # the first one was carried on: not offered twice
        play_match.find_checkpoint("latest", True, "sim")


def test_a_suit_left_out_makes_a_shorter_hand():
    folder, person, _ = play("--seed", "3", "--misread", "0.05", menu={"play_D": 1, "play_B": 1}, seed=3)
    assert result(folder) and leaks(person.states) == []
    seen = {t for s in person.states if s["view"] for t in s["view"]["yours"]}
    assert seen and not any(t[1] in "DB" for t in seen if t[0].isdigit())
    assert person.states[-1]["view"]["left"]["robot"] <= 19


def test_too_few_tiles_are_asked_about_again():
    class Asked:
        def __init__(self):
            self.why = []

        def ask(self, title, text="", form=None):
            self.why.append(text)
            chosen = {f["name"]: f["default"] for f in form}
            return {**chosen, "play_D": False, "play_B": False, "play_H": len(self.why) > 1}
    asked = Asked()
    _, got = play_match.menu(asked)
    assert got.tiles == ("C", "H") and asked.why[0] == "" and asked.why[1].startswith("Play with at least 2")


def test_a_wrong_tile_in_the_persons_meld_can_be_put_right():
    """The answers a person would press, straight to the script's own questions."""
    answers = iter(["melds", 0, ["5D", "6D", "7D"]])

    class Asked:
        def ask(self, title, text="", **kwargs):
            answer = next(answers)
            assert "pick" in kwargs if isinstance(answer, list) else answer in [v for _, v in kwargs["buttons"]], title
            return answer
    play = play_match.Play(Asked(), None, play_match.SimTable())
    play.match = match.Match(dict(zip(play_match.SLOTS, game.NAMES)))
    play.match.melds["human"] = [{"kind": "chow", "tiles": ["4D", "5D", "6D"], "concealed": False}]
    play.rename()
    assert play.match.melds["human"][0]["tiles"] == ["5D", "6D", "7D"]


# --- the screen ---

@pytest.fixture
def screen():
    s = Screen()
    yield s
    s.close()



def asking(screen, *args, **kwargs):
    """`screen.ask` in a thread, once the question is up: (its result's list, the thread)."""
    got = []

    def go():
        try:
            got.append(screen.ask(*args, **kwargs))
        except Stopped:
            got.append(Stopped)
    t = threading.Thread(target=go, daemon=True)
    before = screen._question_id
    t.start()
    with screen._news:
        assert screen._news.wait_for(lambda: screen._question_id > before and screen._up, timeout=5)
    return got, t


def test_no_page_without_its_key(screen):
    base = screen.url().split("?")[0]
    for path in ("", "state?key=", "state?key=nope"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + path, timeout=5)
        assert e.value.code == 403
    assert fetch(base + "?key=nope", "/stop", {})[0] == 403 and not screen.stopped


def test_only_an_answer_to_the_question_counts(screen):
    got, t = asking(screen, "Which?", buttons=[("A", "a"), ("B", "b")], pick={"count": 2})
    q = screen._up.shown["id"]
    bad = [{"button": 2}, {"button": -1}, {"button": True}, {"button": "0"}, {"pick": ["5C"]}, {"pick": ["5C", "nope"]}, {"pick": "5C"}, {"form": {}}, {}, None]
    for answer in bad:
        assert fetch(screen.url(), "/answer", {"id": q, "answer": answer})[0] == 409, answer
    assert fetch(screen.url(), "/answer", {"id": q + 1, "answer": {"button": 0}})[0] == 409
    assert fetch(screen.url(), "/answer", {"id": q, "answer": {"pick": ["5C", "5C"]}})[0] == 200
    t.join(5)
    assert got == [["5C", "5C"]]


def test_stop_ends_the_question_and_tells_the_arm(screen):
    told = []
    screen.on_stop = lambda: told.append(True)
    got, t = asking(screen, "Your turn", buttons=[("Done", True)])
    assert fetch(screen.url(), "/stop", {})[0] == 200
    t.join(5)
    assert got == [Stopped] and told == [True]
    with pytest.raises(Stopped):
        screen.ask("Another", buttons=[("Done", True)])


def press(screen, title, button=0):
    up = screen._up.shown
    assert up["title"] == title
    return fetch(screen.url(), "/answer", {"id": up["id"], "answer": {"button": button}})[0]


def test_a_posted_question_is_answered_before_anyone_waits_for_it(screen):
    """The arm is moving: the answer comes off the page at once, and is there when it's asked for. Each question is logged, with how long it took."""
    log = []
    screen.log = lambda kind, **fields: log.append((kind, fields))
    screen.post("Pass?", "The arm is moving.", buttons=[("Pass", "pass"), ("Win", "win")])
    assert not screen.answered()
    assert press(screen, "Pass?", 1) == 200 and screen._up is None and screen.answered()
    assert screen.collect("Now.") == "win"
    assert [k for k, _ in log] == ["page_asked", "page_answered"] and log[1][1]["pressed"] == "Win" and log[1][1]["after_s"] >= 0
    screen.post("Another", buttons=[("A", "a")])          # the last one is done with
    with pytest.raises(RuntimeError):
        screen.post("A third", buttons=[("A", "a")])


def test_the_arms_question_takes_a_posted_ones_place_and_gives_it_back(screen):
    screen.post("Pass?", "The arm is moving.", buttons=[("Pass", "pass")])
    got, t = asking(screen, "The robot needs a hand", buttons=[("Done", "done")])
    assert press(screen, "The robot needs a hand") == 200
    t.join(5)
    assert got == ["done"] and screen._up.shown["title"] == "Pass?"
    done = []
    t = threading.Thread(target=lambda: done.append(screen.collect("It has folded.")), daemon=True)
    t.start()
    with screen._news:
        assert screen._news.wait_for(lambda: screen._up.shown["text"] == "It has folded.", timeout=5)
    assert press(screen, "Pass?") == 200
    t.join(5)
    assert done == ["pass"]


def test_stop_ends_a_posted_question(screen):
    screen.post("Pass?", buttons=[("Pass", "pass")])
    screen.stop()
    assert screen.answered()
    with pytest.raises(Stopped):
        screen.collect()


@pytest.mark.parametrize("kind, phase, replacement, melds, claimed, expected", [
    ("a pong", "discard", False, 1, 0, "NW"), ("a kong, drawing again", "draw", True, 1, 0, "NW"), ("an ordinary turn", "draw", False, 1, 0, None),
    ("a kong of their own, after an older claim", "draw", True, 2, 0, None), ("no claims", "draw", False, 0, None, None)])
def test_which_of_the_robots_discards_they_took_this_turn(kind, phase, replacement, melds, claimed, expected):
    play = play_match.Play.__new__(play_match.Play)
    play.match = type("M", (), {"phase": phase, "replacement": replacement, "melds": {play_match.HUMAN: [{}] * melds},
                                "claimed": [] if claimed is None else [{"meld": claimed, "name": "NW"}]})()
    assert play.just_claimed() == expected, kind


def test_the_page_draws_every_tile():
    page = match_screen.PAGE.read_text()
    for name in game.HONORS:
        assert re.search(rf"\b{name}: ", page)
    assert match.DRAWN == "drawn"
