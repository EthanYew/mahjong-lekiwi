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
from mahjong.match_screen import OPERATOR, PERSON, Screen, Stopped  # noqa: E402
from mahjong.session import read_events  # noqa: E402

TILE = re.compile(r"\b(?:[1-9][CDB]|EW|SW|WW|NW|WD|GD|RD)\b")
MENU = {"table": 0, "rules": 0, "min_faan": 1, "chow": 0, "seven_pairs": 0, "first": 0}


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
        if q["buttons"] == ["They're right", "One is another tile"]:
            said = dict(re.findall(r"(the drawn tile|S\d+) is (\w+)", q["text"].split("(Simulated")[0]))
            real = dict(re.findall(r"(the drawn tile|S\d+) is (\w+)", q["text"].split("(Simulated")[1]))
            return {"button": 0 if said == real else 1}
        if q["buttons"][:2] == ["Yes", "No"]:
            return {"button": 0 if really[1] in q["title"] else 1}
        if q["pick"] and really:
            return {"pick": [really[1]]}
        if q["title"].startswith("The robot discarded"):
            if really[1] not in q["title"] and self.honest:
                return {"button": q["buttons"].index("It's another tile")}
            if "isn't" not in q["text"] and "worth" not in q["text"]:       # try to win once
                return {"button": q["buttons"].index("Win")}
            claims = [i for i, b in enumerate(q["buttons"]) if " with " in b]
            return {"button": self.rng.choice(claims) if claims and self.rng.random() < 0.4 else 0}
        if q["title"] == "Your turn":
            if "Win" in q["buttons"] and "isn't" not in q["text"] and "worth" not in q["text"]:
                return {"button": q["buttons"].index("Win")}
            if "five of" in q["text"]:      # a name left wrong earlier: throw something else
                return {"pick": [self.rng.choice(q["pick"]["from"])]}
            best, _ = game.choose_discard(q["pick"]["from"], None)
            return {"pick": [best["tile_name"]]}
        return {"button": 0}


def play(*argv, menu=None, seed=0, stop_after=None, operator=False):
    """Plays a hand; returns (session folder, the person's browser, the operator's or None)."""
    people = {}

    def on_screen(screen):
        people["person"] = Browser(screen.url(PERSON), menu, seed, stop_after)
        people["person"].start()
        add = screen.add_operator

        def add_and_play():
            add()
            people["operator"] = Browser(screen.url(OPERATOR), seed=seed)
            people["operator"].start()
        screen.add_operator = add_and_play

    folder = play_match.main(["--sim", "--no-browser", *argv], on_screen)
    for who in people.values():
        who.join(timeout=30)
        if who.error:
            raise who.error
    return folder, people["person"], people.get("operator")


def result(folder):
    return next((e["public"]["result"] for e in read_events(folder) if e["type"] == "match_match_over"), None)


def leaks(states):
    """What the person was sent that names a tile not in public, theirs, or simulated truth they're told on purpose."""
    out = []
    for s in states:
        assert "private" not in s and s["who"] == PERSON
        view, q = s["view"], s["question"]
        if not view or not q:
            continue
        assert set(view) == {"rules", "turn", "phase", "seats", "melds", "discards", "left", "offered", "robot_tiles", "human_tiles", "showing", "result", "yours"}
        ok = {*view["yours"], *view["discards"]["robot"], *view["discards"]["human"], *(t for m in view["melds"].values() for d in m for t in d["tiles"])}
        ok |= set((view["showing"] or {}).get("names", {}).values()) | {t for g in (view["result"] or {}).get("groups", []) for t in g}
        text = " ".join([q["title"], q["text"].split("(Simulated")[0], *q["buttons"]])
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
    assert result(folder) and operator is None
    assert leaks(person.states) == []
    assert "operator" not in capsys.readouterr().out
    start = read_events(folder)[0]
    assert start["sim"] and start["rules"]["name"] == ("hk" if menu.get("rules") else "chicken")


def test_with_an_operator_every_misread_is_caught(capsys):
    folder, person, operator = play("--seed", "6", "--misread", "0.2", "--unread", "0.1", menu={"table": 1}, seed=6)
    assert result(folder) and leaks(person.states) == []
    over = next(e for e in read_events(folder) if e["type"] == "match_match_over")
    assert over["private"]["silent_errors"] == []
    assert any(e["type"] == "match_operator_named" for e in read_events(folder))
    assert any(s["private"].get("hand") for s in operator.states)
    assert "Open the operator's page" in capsys.readouterr().out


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
        play_match.find_checkpoint(again.name)
    with pytest.raises(SystemExit, match="No stopped hand"):        # the first one was carried on: not offered twice
        play_match.find_checkpoint("latest")


def test_a_wrong_tile_in_the_persons_meld_can_be_put_right():
    """The answers a person would press, straight to the script's own questions."""
    answers = iter(["melds", 0, ["5D", "6D", "7D"]])

    class Asked:
        def ask(self, title, text="", **kwargs):
            answer = next(answers)
            assert "pick" in kwargs if isinstance(answer, list) else answer in [v for _, v in kwargs["buttons"]], title
            return answer
    play = play_match.Play(Asked(), None, None, False)
    play.match = match.Match(dict(zip(play_match.SLOTS, game.NAMES)))
    play.match.melds["human"] = [{"kind": "chow", "tiles": ["4D", "5D", "6D"], "concealed": False}]
    play.rename()
    assert play.match.melds["human"][0]["tiles"] == ["5D", "6D", "7D"]


def test_only_sim_so_far():
    with pytest.raises(SystemExit, match="Only --sim"):
        play_match.main([])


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
        assert screen._news.wait_for(lambda: screen._question_id > before, timeout=5)
    return got, t


def test_no_page_without_its_key(screen):
    base = screen.url().split("?")[0]
    for path in ("", "state?key=", "state?key=nope"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + path, timeout=5)
        assert e.value.code == 403
    assert fetch(base + "?key=nope", "/stop", {})[0] == 403 and not screen.stopped
    assert screen.url(OPERATOR) is None


def test_only_an_answer_to_the_question_counts(screen):
    got, t = asking(screen, "Which?", buttons=[("A", "a"), ("B", "b")], pick={"count": 2})
    q = screen._question["id"]
    bad = [{"button": 2}, {"button": -1}, {"button": True}, {"button": "0"}, {"pick": ["5C"]}, {"pick": ["5C", "nope"]}, {"pick": "5C"}, {"form": {}}, {}, None]
    for answer in bad:
        assert fetch(screen.url(), "/answer", {"id": q, "answer": answer})[0] == 409, answer
    assert fetch(screen.url(), "/answer", {"id": q + 1, "answer": {"button": 0}})[0] == 409
    assert fetch(screen.url(), "/answer", {"id": q, "answer": {"pick": ["5C", "5C"]}})[0] == 200
    t.join(5)
    assert got == [["5C", "5C"]]


def test_a_person_cant_answer_the_operators_question(screen):
    screen.add_operator()
    screen.show({"a": 1}, {"hand": {"S1": "5C"}})
    got, t = asking(screen, "Is it a 5C?", buttons=[("Yes", True)], who=OPERATOR)
    q = screen._question["id"]
    state = json.loads(fetch(screen.url(), "/state")[1])
    assert state["question"] is None and state["waiting"] and "5C" not in json.dumps(state)
    assert fetch(screen.url(), "/answer", {"id": q, "answer": {"button": 0}})[0] == 409
    assert fetch(screen.url(OPERATOR), "/answer", {"id": q, "answer": {"button": 0}})[0] == 200
    t.join(5)
    assert got == [True]


def test_the_player_is_told_when_the_operators_page_isnt_open(screen):
    screen.add_operator()
    got, t = asking(screen, "Is it a 5C?", buttons=[("Yes", True)], who=OPERATOR)
    before = json.loads(fetch(screen.url(), "/state")[1])
    assert before["waiting"] and before["unopened"]
    fetch(screen.url(OPERATOR), "/state")
    after = json.loads(fetch(screen.url(), "/state", seen=before["version"])[1])        # told at once, not at the next question
    assert after["waiting"] and not after["unopened"]
    fetch(screen.url(OPERATOR), "/answer", {"id": screen._question["id"], "answer": {"button": 0}})
    t.join(5)
    assert got == [True]


def test_only_the_players_page_opens_by_itself(monkeypatch):
    """The operator's would come up on the player's screen, over their page."""
    opened, people = [], []

    def on_screen(screen):
        monkeypatch.setattr(play_match.webbrowser, "open", lambda url: opened.append(url) or people.append(screen.url(PERSON)))
        Browser(screen.url(PERSON), {"table": 1}).start()
        add = screen.add_operator
        screen.add_operator = lambda: (add(), Browser(screen.url(OPERATOR), stop_after=2).start())
    play_match.main(["--sim"], on_screen)
    assert len(opened) == 1 and opened == people


def test_stop_ends_the_question_and_tells_the_arm(screen):
    told = []
    screen.on_stop = lambda: told.append(True)
    got, t = asking(screen, "Your turn", buttons=[("Done", True)])
    assert fetch(screen.url(), "/stop", {})[0] == 200
    t.join(5)
    assert got == [Stopped] and told == [True]
    with pytest.raises(Stopped):
        screen.ask("Another", buttons=[("Done", True)])


def test_the_page_draws_every_tile():
    page = match_screen.PAGE.read_text()
    for name in game.HONORS:
        assert re.search(rf"\b{name}: ", page)
    assert match.DRAWN == "drawn"
