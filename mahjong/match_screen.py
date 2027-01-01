"""The monitor's page for a hand against a person (scripts/play_match.py): a small web server on this computer only.

One page, the player's: whose turn it is, who has to do what, one question at a time, and what's on the table. It only ever gets
`Match.public_view` and public lines: the robot's tiles never reach this file (an operator checks them in the terminal). The page has no
game logic: a question arrives with its buttons, and the answer has to be one of them.

    screen = Screen()
    screen.now(ROBOT, you="Keep your hands off the table", robot="Draws a tile", on="robot")
    screen.show(match.public_view())
    answer = screen.ask("Your turn", buttons=[("Done", "done")])     # blocks until the player answers

`post` puts up a question without waiting, for one answered while the arm moves; `collect` then waits for its answer. An `ask` in between takes its
place for as long as it's up.

Stop (the button, or Esc) raises Stopped at the question being asked, or the next one, and calls `on_stop` at once.
"""
import contextlib
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from mahjong import game

PAGE = Path(__file__).with_name("match_screen.html")
POLL_S = 20                 # how long a page's request waits for news
SAID = 8                    # lines of what happened kept on the page
PICTURE_S = 0.3         # between a question's live pictures
MAX_BODY = 20_000


class Stopped(Exception):
    """Someone pressed Stop."""


class Question:
    """One on the page: `shown`, what the page gets; `buttons`, [(label, value)]; `picture`, as `ask` has it; its `answer`, as the page sent it."""

    def __init__(self, shown, buttons, picture):
        self.shown, self.buttons, self.picture, self.answer, self.since = shown, buttons, picture, None, None


class Screen:
    def __init__(self, port=0, on_stop=None):
        self.key = secrets.token_urlsafe(12)
        self.on_stop = on_stop or (lambda: None)
        self._news = threading.Condition()
        self._version, self._question_id = 0, 0
        self._view, self._now, self._said, self._map = {}, {}, [], None
        self._up = None             # the question on the page (Question)
        self._posted = None         # the one `post` put up, until it's collected
        self.log = lambda kind, **fields: None      # told of each question as it's put up and as it's answered (the session's event)
        self._picture = None
        self.stopped = False
        self._server = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def url(self):
        return f"http://127.0.0.1:{self._server.server_port}/?key={self.key}"

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    # --- what the game calls ---

    def show(self, view):
        """The table as the player may see it."""
        with self._news:
            self._view = view
            self._changed()

    def map(self, places, seat):
        """Where things lie, for the map: {"slots": {name: (x, y)}, "zone", "wall", "pile": (x, y), "area": {"x", "y"}} as far as there are
        any, x away from the robot and y to its left. `seat`: the side the player sits at, which the map is drawn from ("across", "left", "right")."""
        with self._news:
            self._map = {**places, "seat": seat}
            self._changed()

    def now(self, turn, on, **doing):
        """Whose `turn` it is ("robot", "human" or None), what each of `doing` has to do ({"you", "robot", "operator"}: text), and
        which of them the game is waiting `on`."""
        with self._news:
            self._now = {"turn": turn, "on": on, "doing": doing}
            self._changed()

    def say(self, line):
        """One more line of what happened: public things only."""
        with self._news:
            self._said = [*self._said, line][-SAID:]
            self._changed()

    def ask(self, title, text="", buttons=(), fixes=(), pick=None, form=None, picture=None, mark=()):
        """One question. Returns the answer once there is one:
        - `buttons` [(label, value)]: the value of the one pressed. `fixes`: more of them, shown apart, for putting a mistake right
        - `pick` {"count", "from": the tiles held, or "names": the kinds to choose from (all 34 if left out), "label"}: the list of tiles picked
        - `form` [{"name", "label", "options": [(label, value)], "default", "only_if": (name, value)}]: {name: value}
        - `picture`: called over and over while it waits, on this thread, for a JPEG to show with it (None: no picture this time)
        - `mark`: the places on the map it's about (a slot's name, "zone")"""
        question = self._make(title, text, buttons, fixes, pick, form, picture, mark)
        with self._news:
            self._put_up(question)
        return self._wait(question)

    def post(self, title, text="", **kwargs):
        """A question like `ask`'s, put up without waiting: the arm moves while the person reads and answers it. One at a time."""
        with self._news:
            if self._posted:
                raise RuntimeError("one posted question at a time")
            self._posted = self._make(title, text, **kwargs)
            self._put_up(self._posted)

    def answered(self, timeout=0):
        """Whether the posted question has its answer, or Stop was pressed: waits up to `timeout` s for it."""
        with self._news:
            return self._news.wait_for(lambda: self.stopped or self._posted.answer is not None, timeout=timeout)

    def reword(self, text):
        """What the posted question says from now on, if it's still up."""
        with self._news:
            if self._posted.answer is None:
                self._posted.shown["text"] = text
                self._changed()

    def collect(self, text=None):
        """The posted question's answer, waited for. `text`: what it says from now on, if it's still up."""
        question = self._posted
        if text is not None:
            self.reword(text)
        try:
            return self._wait(question)
        finally:
            self._posted = None

    def _make(self, title, text="", buttons=(), fixes=(), pick=None, form=None, picture=None, mark=()):
        fields = [{**f, "options": [list(o) for o in f["options"]]} for f in form or ()]
        if pick:
            pick = {"count": pick["count"], "from": list(pick.get("from") or pick.get("names") or game.NAMES), "once": "from" in pick, "label": pick.get("label", "OK")}
        buttons = [*buttons, *fixes]
        self._question_id += 1
        return Question({"id": self._question_id, "title": title, "text": text, "buttons": [label for label, _ in buttons], "fixes": len(fixes),
                         "pick": pick, "form": fields or None, "picture": picture is not None, "mark": list(mark)}, buttons, picture)

    def _put_up(self, question):
        self._up = question
        if question.since is None:
            question.since = time.monotonic()
            self.log("page_asked", id=question.shown["id"], title=question.shown["title"])
        self._changed()

    def _wait(self, question):
        answered = lambda: question.answer is not None or self.stopped  # noqa: E731
        while question.picture and not answered():
            self._picture = question.picture() or self._picture
            with self._news:
                if self._news.wait_for(answered, timeout=PICTURE_S):
                    break
        with self._news:
            self._news.wait_for(answered)
            self._picture = None
            if self._up is question or self._up is None:        # the posted one it had taken the place of is back
                self._up = self._posted if self._posted and self._posted is not question and self._posted.answer is None else None
            self._changed()
            if self.stopped:
                raise Stopped
        answer = question.answer
        return question.buttons[answer["button"]][1] if "button" in answer else answer["pick"] if "pick" in answer else self._filled(question.shown, answer["form"])

    def check_stop(self):
        """Raise Stopped if Stop was pressed: between moves, where nothing is asked."""
        if self.stopped:
            raise Stopped

    # --- the page's side ---

    def _changed(self):
        self._version += 1
        self._news.notify_all()

    def stop(self):
        with self._news:
            self.stopped = True
            self._changed()
        self.on_stop()

    @staticmethod
    def _filled(question, chosen):
        """A form's choices as values: a field that doesn't apply keeps its default."""
        out = {f["name"]: f["default"] for f in question["form"]}
        for f in question["form"]:
            out[f["name"]] = f["options"][chosen[f["name"]]][1]
        for f in question["form"]:
            if f.get("only_if") and out[f["only_if"][0]] != f["only_if"][1]:
                out[f["name"]] = f["default"]
        return out

    @staticmethod
    def _valid(question, answer):
        def index(value, options):
            return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(options)

        if set(answer) == {"button"}:
            return index(answer["button"], question["buttons"])
        if set(answer) == {"pick"} and question["pick"]:
            tiles, ask = answer["pick"], question["pick"]
            if not isinstance(tiles, list) or len(tiles) != ask["count"] or not all(isinstance(t, str) and t in ask["from"] for t in tiles):
                return False
            return all(tiles.count(t) <= (ask["from"].count(t) if ask["once"] else game.COPIES) for t in tiles)
        if set(answer) == {"form"} and question["form"] and isinstance(answer["form"], dict):
            return all(index(answer["form"].get(f["name"]), f["options"]) for f in question["form"])
        return False

    def _take(self, body):
        """An answer from the page. False if it isn't one to the question being asked."""
        with self._news:
            up = self._up
            if not isinstance(body, dict) or not isinstance(body.get("answer"), dict) or up is None or up.answer is not None \
                    or body.get("id") != up.shown["id"] or not self._valid(up.shown, body["answer"]):
                return False
            up.answer = body["answer"]
            # a question's words are public, and so is a button's; the tiles a person picks are in the game's own events
            pressed = up.shown["buttons"][up.answer["button"]] if "button" in up.answer else next(iter(up.answer))
            self.log("page_answered", id=up.shown["id"], title=up.shown["title"], pressed=pressed, after_s=round(time.monotonic() - up.since, 1))
            if up is self._posted:          # nobody may be waiting for it yet: it's off the page now
                self._up = None
                self._changed()
            self._news.notify_all()
            return True

    def _state(self, seen):
        """What the page draws, once it's newer than `seen` (or after POLL_S)."""
        with self._news:
            self._news.wait_for(lambda: self._version != seen, timeout=POLL_S)
            return json.dumps({"version": self._version, "view": self._view, "now": self._now, "map": self._map, "said": self._said, "stopped": self.stopped,
                               "question": self._up and self._up.shown}).encode()

    def _handler(screen):
        class Handler(BaseHTTPRequestHandler):
            def reply(self, code, body=b"", kind="application/json"):
                with contextlib.suppress(ConnectionError):      # the tab was closed while it waited
                    self.send_response(code)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.end_headers()
                    self.wfile.write(body)

            def allowed(self, query):
                return secrets.compare_digest(query.get("key", [""])[0].encode(), screen.key.encode())

            def do_GET(self):
                url = urlparse(self.path)
                query = parse_qs(url.query)
                if not self.allowed(query):
                    return self.reply(403, b"{}")
                if url.path == "/":
                    return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/state":
                    seen = query.get("seen", ["-1"])[0]
                    return self.reply(200, screen._state(int(seen) if seen.isdigit() else -1))
                if url.path == "/picture" and (picture := screen._picture):
                    return self.reply(200, picture, "image/jpeg")
                self.reply(404, b"{}")

            def do_POST(self):
                url = urlparse(self.path)
                size = self.headers.get("Content-Length", "")
                # the key keeps other sites' pages out: they can't read it
                if not self.allowed(parse_qs(url.query)) or not size.isdigit() or int(size) > MAX_BODY:
                    return self.reply(403, b"{}")
                raw = self.rfile.read(int(size))
                if url.path == "/stop":
                    screen.stop()
                    return self.reply(200, b"{}")
                try:
                    body = json.loads(raw)
                except ValueError:
                    return self.reply(400, b"{}")
                if url.path != "/answer" or not screen._take(body):
                    return self.reply(409, b"{}")
                self.reply(200, b"{}")

            def log_message(self, *args):
                pass

        return Handler
