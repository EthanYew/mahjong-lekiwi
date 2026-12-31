"""The monitor's page for a hand against a person (scripts/play_match.py): a small web server on this computer only.

Two pages. The person's shows `Match.public_view`, what's been said, and one question at a time. The operator's, with its
own key, adds the robot's hand; in a game without an operator it doesn't exist. The page has no game logic: a question
arrives with its buttons, and the answer has to be one of them.

    screen = Screen()
    screen.add_operator()                   # only in a game with one
    screen.show(public, private)            # what the pages draw
    answer = screen.ask("Your turn", buttons=[("Done", "done")])     # blocks until the person answers

Stop (the button, or Esc) raises Stopped at the question being asked, or the next one, and calls `on_stop` at once.
"""
import contextlib
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from mahjong import game

PAGE = Path(__file__).with_name("match_screen.html")
PERSON, OPERATOR = "person", "operator"
POLL_S = 20                 # how long a page's request waits for news
SAID = 8                    # lines of what happened kept on the page
MAX_BODY = 20_000


class Stopped(Exception):
    """Someone pressed Stop."""


class Screen:
    def __init__(self, port=0, on_stop=None):
        self.keys = {secrets.token_urlsafe(12): PERSON}
        self.on_stop = on_stop or (lambda: None)
        self._news = threading.Condition()
        self._version, self._question_id = 0, 0
        self._public, self._private, self._said = {}, {}, []
        self._question, self._answer = None, None
        self.stopped = False
        self._opened = set()        # whose pages have been opened
        self._server = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def url(self, who=PERSON):
        """The page's address, or None if there's no such page."""
        key = next((k for k, w in self.keys.items() if w == who), None)
        return key and f"http://127.0.0.1:{self._server.server_port}/?key={key}"

    def add_operator(self):
        """A page for the operator too, once a game with one is chosen."""
        self.keys = {**self.keys, secrets.token_urlsafe(12): OPERATOR}

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    # --- what the game calls ---

    def show(self, public, private=None):
        """`public` goes to both pages, `private` to the operator's only."""
        with self._news:
            self._public, self._private = public, private or {}
            self._changed()

    def say(self, line):
        """One more line of what happened, on both pages: public things only."""
        with self._news:
            self._said = [*self._said, line][-SAID:]
            self._changed()

    def ask(self, title, text="", buttons=(), pick=None, form=None, who=PERSON):
        """One question on `who`'s page; the other page says it's waiting. Returns the answer once there is one:
        - `buttons` [(label, value)]: the value of the one pressed
        - `pick` {"count", "from": tile names (all 34 kinds if left out), "label"}: the list of tiles picked
        - `form` [{"name", "label", "options": [(label, value)], "default", "only_if": (name, value)}]: {name: value}"""
        fields = [{**f, "options": [list(o) for o in f["options"]]} for f in form or ()]
        if pick:
            pick = {"count": pick["count"], "from": list(pick.get("from") or game.NAMES), "once": "from" in pick, "label": pick.get("label", "OK")}
        if who not in self.keys.values():
            raise ValueError(f"there's no {who}'s page to ask on")
        with self._news:
            self._question_id += 1
            self._question = {"id": self._question_id, "who": who, "title": title, "text": text, "buttons": [label for label, _ in buttons],
                              "pick": pick, "form": fields or None}
            self._answer = None
            self._changed()
            self._news.wait_for(lambda: self._answer is not None or self.stopped)
            question, answer = self._question, self._answer
            self._question = None
            self._changed()
            if self.stopped:
                raise Stopped
        return buttons[answer["button"]][1] if "button" in answer else answer["pick"] if "pick" in answer else self._filled(question, answer["form"])

    def check_stop(self):
        """Raise Stopped if Stop was pressed: between moves, where nothing is asked."""
        if self.stopped:
            raise Stopped

    # --- the pages' side ---

    def _changed(self):
        self._version += 1
        self._news.notify_all()

    def _stop(self):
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

    def _take(self, who, body):
        """An answer from `who`'s page. False if it isn't one to the question being asked."""
        with self._news:
            q = self._question
            if not isinstance(body, dict) or not isinstance(body.get("answer"), dict) or q is None or self._answer is not None \
                    or q["who"] != who or body.get("id") != q["id"] or not self._valid(q, body["answer"]):
                return False
            self._answer = body["answer"]
            self._news.notify_all()
            return True

    def _state(self, who, seen):
        """What `who`'s page draws, once it's newer than `seen` (or after POLL_S)."""
        with self._news:
            if who not in self._opened:
                self._opened.add(who)
                self._changed()
            self._news.wait_for(lambda: self._version != seen, timeout=POLL_S)
            q = self._question
            out = {"version": self._version, "who": who, "view": self._public, "said": self._said, "stopped": self.stopped,
                   "question": q if q and q["who"] == who else None, "waiting": bool(q and q["who"] != who),
                   "unopened": bool(q and q["who"] not in self._opened)}
            if who == OPERATOR:
                out["private"] = self._private
            return json.dumps(out).encode()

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

            def who(self, query):
                return screen.keys.get(query.get("key", [""])[0])

            def do_GET(self):
                url = urlparse(self.path)
                query = parse_qs(url.query)
                who = self.who(query)
                if who is None:
                    return self.reply(403, b"{}")
                if url.path == "/":
                    return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/state":
                    seen = query.get("seen", ["-1"])[0]
                    return self.reply(200, screen._state(who, int(seen) if seen.isdigit() else -1))
                self.reply(404, b"{}")

            def do_POST(self):
                url = urlparse(self.path)
                who = self.who(parse_qs(url.query))
                size = self.headers.get("Content-Length", "")
                # the key keeps other sites' pages out: they can't read it
                if who is None or not size.isdigit() or int(size) > MAX_BODY:
                    return self.reply(403, b"{}")
                raw = self.rfile.read(int(size))
                if url.path == "/stop":
                    screen._stop()
                    return self.reply(200, b"{}")
                try:
                    body = json.loads(raw)
                except ValueError:
                    return self.reply(400, b"{}")
                if url.path != "/answer" or not screen._take(who, body):
                    return self.reply(409, b"{}")
                self.reply(200, b"{}")

            def log_message(self, *args):
                pass

        return Handler
