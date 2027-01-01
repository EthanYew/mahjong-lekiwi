"""A hand of mahjong against the robot, run from a page on the monitor.

    python scripts/play_match.py                        # on the arm, with the default policy
    python scripts/play_match.py --policy scripted_pick # on the arm, with the pick with no learning
    python scripts/play_match.py --resume               # carry on the latest stopped hand
    python scripts/play_match.py --sim                  # no hardware: simulated tiles, both hands dealt on the page
    python scripts/play_match.py --sim --misread 0.05   # the robot reads 1 tile in 20 wrong: see what the game does about it

1. The page asks who's at the table, which rules, and which tiles to play with (leave out a suit for a shorter hand).
   "You and the robot": nothing on the page or in the terminal gives away the robot's tiles. "With an operator": someone at the terminal,
   out of the player's sight, checks every tile the robot reads (Enter if it's right, or its name). mahjong/rules.py says what scores.
2. You lay the tiles as the page says. The arm picks up each of its 13, reads it and puts it back.
3. The robot draws, and drops its discard on its spot in the discard area. The page names it as soon as it's chosen: press Pass, a claim or Win
   while the arm brings it, or later; there's no timer. Once the arm has folded, turn it up and move it off the spot. (Or play with a
   container: the menu asks.)
4. On your turn you draw from your own wall, lay your discard face up in the area, off that spot, take your hands away and press the button: the
   overhead camera names it. MEANWHILE THE ARM DRAWS THE ROBOT'S NEXT TILE: keep your hands on your side and in the discard area. It doesn't go by
   that tile before its turn. When its wall needs a stack, the same page asks for it. If the robot takes your discard, you lay it
   where the tile it throws was.
5. It ends with a win, or when a wall runs out.

Stop (or Esc) stops the hand and the arm; --resume carries on from the start of the step it was in. In sessions/<time>_match/:
events.jsonl and checkpoint.json (both have the robot's tiles in: don't look mid-hand), session.log.
"""
import argparse
import json
import random
import select
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mahjong import config, crude_run, game, rules, scripted_aim
from mahjong.identity import parse_fixes
from mahjong.match import CLAIMED, DRAWN, HUMAN, ROBOT, Match, NotAllowed
from mahjong.match_screen import Screen, Stopped
from mahjong.perception import drain_stdin
from mahjong.scripted_pick import ScriptedPick
from mahjong.session import Session, is_sim, read_events

KIND = "match"             # base_cam_collect.PLAY_KINDS has it too
CHECKPOINT = "checkpoint.json"
NTH = {1: "st", 2: "nd", 3: "rd"}
EMPTY = "empty"             # instead of a drawn tile: the robot's wall is
SLOTS = [f"S{i}" for i in range(1, game.HAND_SIZE + 1)]
MENU = [
    {"name": "table", "label": "Who's at the table", "options": [("You and the robot", "alone"), ("With an operator", "operator")], "default": "alone"},
    {"name": "rules", "label": "Rules", "options": [("Chicken hand: any complete hand wins", "chicken"), ("Hong Kong", "hk")], "default": "chicken"},
    {"name": "min_faan", "label": "Fewest faan to win", "options": [(str(n), n) for n in (0, 1, 2, 3)], "default": rules.HK.min_faan, "only_if": ("rules", "hk")},
    {"name": "chow", "label": "Chow", "options": [("On", True), ("Off", False)], "default": rules.HK.chow, "only_if": ("rules", "hk")},
    {"name": "seven_pairs", "label": "Seven pairs", "options": [("On", True), ("Off", False)], "default": rules.HK.seven_pairs, "only_if": ("rules", "hk")},
    {"name": "five_pairs", "label": "The robot's five-pairs rule: it goes for seven pairs only once it has five", "options": [("On", True), ("Off", False)], "default": rules.CHICKEN.five_pairs},
    *({"name": f"play_{key}", "label": f"Play with {label}", "options": [("Yes", True), ("No", False)], "default": True} for key, label in rules.GROUPS.items()),
    {"name": "first", "label": "Who goes first (East)", "options": [("The robot", ROBOT), ("You", HUMAN)], "default": ROBOT},
]
SEAT = {"name": "seat", "label": "Where you sit", "options": [("Across from the robot", "across"), ("At its left", "left"), ("At its right", "right")], "default": "across"}
DISCARDS = {"name": "on_table", "label": "Where discards go", "options": [("On the table", True), ("In a container", False)], "default": True}      # the arm's only
BESIDE_WALL = "The robot's wall is on your side of the table: keep your hands and your own tiles well clear of it until the arm has folded."      # for the seat at its left
SORT = {"name": "sort", "label": "Laying the robot's tiles", "options": [("You put them on their outlines", False), ("You put them down roughly, the arm sorts them", True)], "default": False}     # on the arm with the scripted pick only


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", action="store_true", help="simulated tiles, no arm and no cameras")
    p.add_argument("--sim-arm", action="store_true", help="play as on the arm, with a simulated arm and cameras: for the tests")
    p.add_argument("--policy", default=None, help="policy id (default: the registry's default), or scripted_pick: the pick with no learning")
    p.add_argument("--no-look", dest="look", action="store_false", help=scripted_aim.NO_LOOK_HELP)
    p.add_argument("--via-rest", action="store_true", help=crude_run.VIA_REST_HELP)
    p.add_argument("--misread", type=float, default=0.0, help="--sim: how often the robot reads a tile wrong, 0 to 1 (default %(default)s)")
    p.add_argument("--unread", type=float, default=0.0, help="--sim: how often it can't read a tile at all, 0 to 1 (default %(default)s)")
    p.add_argument("--seed", type=int, default=None, help="--sim: deal the same tiles again")
    p.add_argument("--resume", nargs="?", const="latest", default=None, metavar="SESSION", help="carry on a stopped hand (default: the latest)")
    p.add_argument("--port", type=int, default=0, help="the page's port (default: any free one)")
    p.add_argument("--no-browser", action="store_true", help="print the page's address and don't open it")
    args = p.parse_args(argv)
    if not (0 <= args.misread <= 1 and 0 <= args.unread <= 1):
        p.error("--misread and --unread go from 0 to 1")
    if args.sim and args.sim_arm:
        p.error("--sim has no arm: one or the other")
    return args


class SimTable:
    """The real tiles, simulated: both walls, both hands, and a robot that reads some tiles wrong. scripts/match_arm.py's ArmTable is the
    same for the arm."""
    slots, kind = SLOTS, "sim"

    def __init__(self, misread=0.0, unread=0.0, seed=None):
        self.rng, self.misread, self.unread = random.Random(seed), misread, unread
        self.robot, self.drawn, self.yours, self.walls, self.thrown, self.names, self.zone = {}, None, [], {}, None, game.NAMES, None

    def deal(self, rule_set):
        """Deals; returns the robot's reads of its 13, None where it couldn't."""
        self.names, n = rule_set.names(), rule_set.wall_tiles()
        deck = self.names * game.COPIES
        self.rng.shuffle(deck)
        self.robot = dict(zip(SLOTS, deck))
        self.yours = sorted(deck[13:26], key=game.INDEX.get)
        self.walls = {ROBOT: deck[26:26 + n], HUMAN: deck[26 + n:]}
        return {slot: self.read(name) for slot, name in self.robot.items()}

    def read(self, name):
        if self.rng.random() < self.unread:
            return None
        return self.rng.choice(self.names) if self.rng.random() < self.misread else name

    def swap(self, slot):
        """The tile at `slot` goes back in the robot's wall, for another. Returns the new one's read."""
        wall = self.walls[ROBOT]
        new = wall.pop()
        wall.insert(self.rng.randrange(len(wall) + 1), self.robot[slot])
        self.robot[slot] = new
        return self.read(new)

    def draw(self):
        self.drawn = self.walls[ROBOT].pop()
        return self.read(self.drawn)

    def really(self, place):
        return self.drawn if place == DRAWN else self.robot[place]

    def discard(self, slot, claimed=None):
        """The tile at `slot` is thrown; the drawn one, or the one claimed, takes its place."""
        self.thrown = self.really(slot)
        if slot != DRAWN:
            self.robot[slot] = self.drawn or self.zone
        self.drawn = self.zone = None

    def claimed(self, tile, aside=None):
        """The robot's claim or kong stands: `tile` waits for a slot, or a kong's fourth goes aside."""
        if aside is None:
            self.zone = tile
        elif aside != CLAIMED:
            if aside != DRAWN:
                self.robot[aside] = self.drawn
            self.drawn = None

    def map(self):
        """The robot's hand as the arm's table has it, in two rows."""
        return {"slots": {s: (0.15 if i % 2 == 0 else 0.10, 0.14 - 0.05 * (i // 2)) for i, s in enumerate(self.slots)}}

    # what only the arm needs
    def person_next(self):
        pass

    waiting = close = unmask = person_next
    tell = staticmethod(print)

    def photo(self, read, slot=None):
        return None

    def turned_back(self, places):
        pass

    def hand_named(self, names, by):
        pass

    drawn_named = hand_named

    def sheet(self, reads):
        return None

    def you_draw(self):
        self.yours.append(self.walls[HUMAN].pop())

    def you_give(self, tiles):
        for tile in tiles:
            self.yours.remove(tile)

    def to_dict(self):
        version, inner, gauss = self.rng.getstate()
        return {"robot": self.robot, "drawn": self.drawn, "yours": self.yours, "walls": self.walls, "thrown": self.thrown, "names": self.names,
                "zone": self.zone, "kind": self.kind, "rng": [version, list(inner), gauss],
                "misread": self.misread, "unread": self.unread}

    @classmethod
    def from_dict(cls, state):
        table = cls(state["misread"], state["unread"])
        table.robot, table.drawn, table.yours, table.walls = state["robot"], state["drawn"], state["yours"], state["walls"]
        table.thrown, table.names, table.zone = state["thrown"], state["names"], state["zone"]
        version, inner, gauss = state["rng"]
        table.rng.setstate((version, tuple(inner), gauss))
        return table


def where_text(slots, places):
    """"S3 (the row further from the robot, 2nd from the robot's left)" for each of `places`, by the map's `slots`: {name: (x, y)}, x away from the robot, y to its left."""
    middle = sum(x for x, _ in slots.values()) / len(slots)
    out = []
    for place in places:
        if place not in slots:
            out.append("the drop zone" if place == DRAWN else place)
            continue
        far = slots[place][0] > middle
        row = sorted((s for s, (x, _) in slots.items() if (x > middle) == far), key=lambda s: -slots[s][1])
        n = row.index(place) + 1
        out.append(f"{place} (the row {'further from' if far else 'nearer'} the robot, {n}{NTH.get(n, 'th')} from the robot's left)")
    return "; ".join(out)


def places_text(places):
    """"S3, S8 and the drawn tile": where, never which."""
    names = ["the drawn tile" if p == DRAWN else p for p in places]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def said(kind, public):
    """An event as a line for the page and the terminal, from its public half only. None: nothing worth a line."""
    tile = public.get("tile")
    if kind == "robot_discarded":
        return f"The robot discarded {tile}"
    if kind == "robot_discarded_unread":
        return "The robot discarded a tile it couldn't read"
    if kind == "discard_named":
        return f"That discard is {tile}" + (f", not {public['read']}" if public["read"] not in (None, tile) else "")
    if kind == "meld_named":
        return f"Your meld is {' '.join(public['tiles'])}, not {' '.join(public['read'])}"
    if kind == "robot_declared":
        return "The robot says it has won" if public["what"] == "win" else f"The robot says {public['what']}: {' '.join([*public['names'].values(), *([public['claimed']] if public['claimed'] else [])])}"
    if kind == "shown_wrong":
        return "The robot had misread its tiles: " + ", ".join(f"{places_text([p])} is {n}" for p, n in public["real"].items())
    if kind == "human_discarded":
        return f"You discarded {tile}"
    if kind == "human_claimed":
        return f"You said {public['what']}: {' '.join([*public['own'], tile])}"
    if kind == "human_konged":
        return f"You said kong: {tile}"
    if kind == "match_over":
        return result_text(public["result"])
    return None


def result_text(result):
    if result["winner"] is None:
        whose = "the robot's" if result["wall"] == ROBOT else "your"
        return f"Nobody won: {whose} wall ran out"
    who = "The robot wins" if result["winner"] == ROBOT else "You win"
    how = "on its own draw" if result["winner"] == ROBOT else "on your own draw"
    items = ", ".join(f"{what} {n}" for what, n in result["items"])
    return f"{who} {how if result['how'] == 'self_draw' else 'on a discard'}: {result['faan']} faan" + (f" ({items})" if items else " (a chicken hand)")


def terminal_ask(prompt, stopped):
    """A line typed in the terminal. Raises Stopped as soon as `stopped()`: the page's Stop has to work while the operator is being asked."""
    drain_stdin()           # an Enter from before the question would take a tile's name unseen
    print(prompt, end="", flush=True)
    while not stopped():
        if select.select([sys.stdin], [], [], 0.2)[0]:
            line = sys.stdin.readline()
            if not line:            # the terminal is gone
                break
            return line.strip()
    print()
    raise Stopped


class Operator:
    """Someone at the terminal who checks every tile the robot reads. `ask(prompt)`: a line they type."""

    def __init__(self, ask):
        self.ask = ask

    def hand(self, reads, really, sheet=None):
        """The robot's hand as they checked it, from {slot: read, None where it couldn't}. `really`: the simulated tiles, to check against.
        `sheet`: the file with the photos of the real ones."""
        hand = dict(reads)
        print("\nOPERATOR: check the robot's hand, out of the player's sight.")
        if sheet:
            print(f"  Its photos: {sheet}   (open it on another screen, or lift a tile and lay it back)")
        while True:
            print("  It reads:  " + "  ".join(f"{s}={n or '??'}" for s, n in hand.items()))
            if really:
                print("  Really:    " + "  ".join(f"{s}={n}" for s, n in really.items()) + "   (simulated)")
            unread = [s for s, n in hand.items() if n is None]
            answer = self.line("  " + (f"Name {', '.join(unread)}, and any wrong ones" if unread else "Enter = all right, or the wrong ones") + ", as S3=5C S9=EW: ")
            fixes = parse_fixes(answer, {s.upper(): s for s in hand})
            if fixes is None or not all(game.is_playable(n) for n in fixes.values()):
                print("  Not understood: a slot, =, and a tile's name (5C, 3D, 7B, EW, RD).")
                continue
            hand.update(fixes)
            if extra := game.too_many(n for n in hand.values() if n):
                print(f"  That's five of {', '.join(extra)}: one of them is another tile.")
            elif not fixes and None not in hand.values():       # after a fix the hand is shown again, to be confirmed
                return hand

    def drawn(self, read, really, photo=None):
        """The drawn tile's name. `photo`: the file with its picture."""
        if photo:
            print(f"  Its photo: {photo}")
        while True:
            answer = self.line(f"OPERATOR: the robot drew {read or 'a tile it cannot read'}{f' (simulated: really {really})' if really else ''}. "
                               + ("Enter = right, or its name: " if read else "Its name: ")).upper()
            if not answer and read:
                return read
            if game.is_playable(answer):
                return answer
            print("  That isn't a tile's name (5C, 3D, 7B, EW, RD).")

    def line(self, prompt):
        answer = self.ask(prompt)
        if answer.lower() == "q":
            raise Stopped
        return answer


class Play:
    """One hand: `match` keeps the rules, `table` the tiles, `screen` asks. Each `step` starts from a checkpoint, so a stop
    anywhere in one goes back to its start."""

    def __init__(self, screen, session, table, operator=None):
        self.screen, self.session, self.table, self.operator = screen, session, table, operator
        self.match, self.seat = None, "across"
        self.posted = False         # the robot's discard is asked about already, from before the arm had thrown it
        self.passed_on = None       # the person's discard the robot has just left, until they're told where it goes
        self.refused = ""           # why the last thing asked for wasn't allowed: shown with the next question

    def on_event(self, kind, public, private):
        self.session.event(f"match_{kind}", public=public, private=private)
        if kind == "robot_passed":
            self.passed_on = public["tile"]
        if line := said(kind, public):
            self.table.tell(line)
            self.screen.say(line)

    def show(self):
        self.screen.show({**self.match.public_view(), "yours": self.table.yours and list(self.table.yours)})
        self.screen.map(self.table.map(), self.seat)        # the drop zone moves (ArmTable.trade)

    def now(self, turn, on, you, robot, operator=None):
        """Whose turn it is and who has to do what, for the top of the page."""
        self.status = (turn, on, you, robot, operator)
        self.screen.now(turn, on, you=you, robot=robot, **({"operator": operator or "Nothing now"} if self.operator else {}))

    def checkpoint(self):
        state = {"match": self.match.to_dict(), "table": self.table.to_dict(), "operator": self.operator is not None, "seat": self.seat}
        path = self.session.dir / CHECKPOINT
        new = path.with_suffix(".new")
        new.write_text(json.dumps(state))
        new.replace(path)

    def ask(self, title, text="", hold=False, **kwargs):
        """hold: nothing in it needs the arm's rows clear, so a tile drawn ahead stays in the jaws for as long as it may be held. Set down and picked up again it cost about 40 s
        on 11 of 30 turns (20270101_194027_match)."""
        text = self.with_refusal(text)
        if hold and self.table.kind != "sim" and self.table.has_next():
            self.screen.post(title, text, **kwargs)
            if not self.screen.answered(self.table.may_hold_s()):
                was = self.status
                self.now(HUMAN, "robot", "Answer, and keep your hands clear of its tiles: THE ARM IS MOVING", "Sets its next tile down")
                self.table.person_next()
                self.now(*was)
            return self.screen.collect()
        if self.table.kind != "sim" and self.table.has_next():
            was = self.status
            self.now(HUMAN, "robot", "Keep your hands clear of its tiles: THE ARM IS MOVING", "Sets its next tile down")
            self.table.person_next()
            self.now(*was)
        else:
            self.table.person_next()
        return self.screen.ask(title, text, **kwargs)

    def with_refusal(self, text):
        text = "\n".join(t for t in (self.refused, text) if t)
        self.refused = ""
        return text

    def pick_one(self, title, text="", buttons=(), hold=False, **pick):
        """One tile's name, or the value of a button pressed instead."""
        got = self.ask(title, text, hold, buttons=buttons, pick={"count": 1, "names": self.names(), **pick})
        return got[0] if isinstance(got, list) else got

    def names(self):
        return self.match.rules.names()

    def on_table(self):
        """Whether discards lie on a real table, where the camera sees them, and not in a container."""
        return getattr(self.table, "on_table", False)

    def sim(self, text):
        """What only a simulated table can tell, for the page."""
        return f"(Simulated: {text}.)" if self.table.kind == "sim" else ""

    # --- the start ---

    def start(self, rule_set, first):
        if getattr(self.table, "sort", False):
            self.now(None, "you", "Lay the robot's tiles roughly. While the arm sorts them, build the walls and your hand on your own side, out of its reach",
                     "Puts its 13 tiles on their places and reads them")
        else:
            self.now(None, "you", "Lay the tiles, then keep your hands off the table", "Picks up its 13 tiles to read them")
        reads = self.table.deal(rule_set)
        if self.operator:
            self.now(None, "operator", "Wait for the operator", "Has read its 13 tiles", "Checks them in the terminal")
            names = self.operator.hand(reads, self.table.robot, self.table.sheet(reads))
            self.session.event("match_operator_hand", read=reads, named={s: n for s, n in names.items() if n != reads[s]})
            reads = names
        while bad := [s for s in self.table.slots if reads[s] not in rule_set.names() or reads[s] in game.too_many(n for n in reads.values() if n)]:
            # those it can't name or this game leaves out, all in one go, else one of a fifth copy's: the person swaps them without looking, so nothing is given away
            bad = [s for s in bad if reads[s] not in rule_set.names()] or bad[:1]
            self.screen.check_stop()
            tiles = f"tile{'s' if len(bad) > 1 else ''} at {' and '.join(bad)}"
            self.now(None, "you", f"Swap the robot's {tiles}", f"Waits: it can't use {'those tiles' if len(bad) > 1 else 'that tile'}")
            self.table.person_next()
            self.screen.ask(f"Swap the robot's {tiles}", "Without looking at the faces, put them back in the robot's wall and lay others there face down." if len(bad) > 1 else
                            "Without looking at its face, put it back in the robot's wall and lay another there face down.", buttons=[("Done", True)], mark=bad)
            for slot in bad:
                self.session.event("match_swapped", slot=slot, read=reads[slot])
                reads[slot] = self.table.swap(slot)
                if self.operator:       # it alone, the way a drawn one is
                    self.now(None, "operator", "Wait for the operator", "Has read the new tile", "Checks its name in the terminal")
                    reads[slot] = self.operator.drawn(reads[slot], self.table.robot.get(slot), self.table.photo(reads[slot], slot))
        self.table.hand_named(reads, "person" if self.operator else "reader")
        self.match = Match(reads, rules=rule_set, first=first, on_event=self.on_event)

    # --- one step ---

    def step(self):
        """The next thing in the hand. False once it's over."""
        m = self.match
        if m.phase == "over":
            return False
        self.checkpoint()
        self.show()
        self.screen.check_stop()
        try:
            if m.phase == "show":
                self.check_shown()
            elif m.phase == "name":
                self.name_discard()
            elif m.phase == "claim":
                (self.robot_answers if m.turn == HUMAN else self.you_answer)()
            else:
                (self.robot_turn if m.turn == ROBOT else self.your_turn)()
        except NotAllowed as e:
            self.refused = f"{e}."
        return True

    def robot_turn(self):
        m = self.match
        if m.phase == "draw":
            self.now(ROBOT, "robot", "Keep your hands off the table", "Draws a tile and reads it")
            read = self.table.draw()
            if read == EMPTY:
                m.wall_empty(ROBOT)
                return
            if self.operator:
                self.now(ROBOT, "operator", "Wait for the operator", "Has drawn a tile", "Checks its name in the terminal")
                name = self.operator.drawn(read, self.table.kind == "sim" and self.table.drawn, self.table.photo(read))
                self.session.event("match_operator_drawn", read=read, name=name)
                read = name
            self.table.drawn_named(read, "person" if self.operator else "reader")
            m.robot_drew(read)
            return
        self.now(ROBOT, "robot", "Keep your hands off the table", "Chooses its move")
        move = m.robot_move()
        if move["do"] == "win":
            m.robot_wins()
        elif move["do"] == "kong":
            m.robot_kongs(move["tile"])
        else:
            self.robot_throws(move["slot"])

    def robot_throws(self, slot):
        """The robot's discard. At a real table it's named as soon as it's chosen: the person can answer while the arm carries it."""
        m, claimed = self.match, self.match.taken
        if self.table.kind == "sim":
            self.table.discard(slot, claimed)
            m.robot_discards(slot)
            return
        m.robot_discards(slot)
        self.show()
        if m.phase == "claim":
            self.now(ROBOT, "you", "Pass, or take the tile. Touch nothing until the arm has folded", f"Is discarding {m.offered()}")
            title, text, options = self.offer()
            self.screen.post(title, "The arm is bringing it. You can answer now: wait until it has folded before you touch anything.\n" + text, **options)
            self.posted = True
        self.table.discard(slot, claimed)

    def robot_answers(self):
        self.now(HUMAN, "robot", "Wait", "Decides whether to take your discard")
        offer = self.match.robot_offer()
        if offer["do"] == "win":
            self.match.robot_wins()
        elif offer["do"] == "claim":
            self.match.robot_claims(offer["kind"], offer["tiles"])
        else:
            self.match.robot_passes()

    def name_discard(self):
        self.now(ROBOT, "you", "Turn up its discard and name it" if self.on_table() else "Look in the container and name the tile",
                 "Has discarded a tile it can't name")
        self.match.name_discard(self.pick_one("Which tile did the robot discard?", self.sim_thrown()))

    def sim_thrown(self):
        return self.sim(f"it's really {getattr(self.table, 'thrown', None)}")

    def check_shown(self):
        m, shown = self.match, self.match.public_view()["showing"]
        names, win = shown["names"], shown["what"] == "win"
        text = f"You or the operator, turn these face up where they lie: {where_text(self.table.map()['slots'], names)}.\nThe robot says: " + ", ".join(f"{places_text([p])} is {n}" for p, n in names.items()) + "."
        really = {p: self.table.really(p) for p in names} if self.table.kind == "sim" else {}
        text += "\n" + self.sim(", ".join(f"{places_text([p])} is {n}" for p, n in really.items()))
        fixes = [("One is another tile", False)]
        if shown["claimed"]:
            fixes.append((f"My discard isn't {shown['claimed']}", "mine"))
        self.now(ROBOT, "you", "Turn up its tiles and check them", "Says it has won" if win else f"Says {shown['what']}")
        marks = ["zone" if p == DRAWN else p for p in names]
        right = self.ask("The robot says it has won" if win else f"The robot says {shown['what']}", text, buttons=[("They're right", True)], fixes=fixes, mark=marks)
        if right == "mine":
            name = self.pick_one("Which tile did you discard?", buttons=[("Back", None)])
            if name:
                m.claimed_is(name)
                self.table.turned_back(list(names))
            return
        if right:
            m.shown_ok()
            if not win:
                self.now(ROBOT, "you", "Do what the page says", "Waits for the tiles")
                self.table.claimed(shown["claimed"], shown["aside"])
            return
        real = {}
        for p in names:
            name = self.pick_one(f"Which tile is {places_text([p])}?", f"The robot says {names[p]}. " + self.sim(f"it's {really.get(p)}"), buttons=[("That's right", None)])
            if name not in (None, names[p]):
                real[p] = name
        m.shown_wrong(real)
        if m.phase != "over":
            self.table.turned_back(list(names))

    # --- the person's side ---

    def offer(self):
        """The question about the robot's discard: (title, text, what else Screen.ask takes)."""
        m, tile = self.match, self.match.offered()
        if self.table.yours is None:        # nobody has told the page what they hold: whatever they could
            found = rules.possible_claims(tile, m.rules, m.table()) if len(m.melds[HUMAN]) < 4 else []
        else:
            found = rules.claims(self.table.yours, tile, m.rules)
        buttons = [("Pass", ("pass",))]
        buttons += [(f"{kind.capitalize()} with {' '.join(own)}", ("claim", kind, own)) for kind, own in found]
        buttons.append(("Win", ("win",)))
        fixes = [(f"It isn't {tile}", ("name",)), ("Another tile on the table has the wrong name", ("rename",))]
        text = self.sim_thrown()
        if self.on_table():
            text = "Turn it face up and move it off its spot, or take it."
            if self.passed_on:
                text += f"\nThe robot left your {self.passed_on}: put it in with the earlier discards."
                fixes.insert(0, (f"My {self.passed_on} is another tile", ("mine",)))
        return f"The robot discarded {tile}", text, {"mark": ["pile"] if self.on_table() else [], "buttons": buttons, "fixes": fixes}

    def you_answer(self):
        """The robot's discard, on offer to the person."""
        m, tile = self.match, self.match.offered()
        self.now(ROBOT, "you", "Pass, or take the tile", f"Has discarded {tile} and waits for you")
        title, text, options = self.offer()
        if self.posted:             # up since the robot chose it
            self.posted = False
            self.table.person_next()
            do, *more = self.screen.collect(text)
        else:
            do, *more = self.ask(title, text, **options)
        passed_on, self.passed_on = self.passed_on, None
        if do == "pass":
            m.human_passes()
        elif do == "claim":
            m.human_claims(*more)
            self.you_give(more[1])
        elif do == "win":
            self.you_win()
        elif do == "rename":
            self.rename()
        elif do == "mine":          # the camera's name for it, which nobody was asked about
            name = self.pick_one("Which tile did you discard?", f"The camera took it for {passed_on}.", buttons=[("Back", None)])
            if name:
                m.rename_discard(HUMAN, len(m.discards[HUMAN]) - 1, name)
            self.passed_on = name or passed_on
        else:
            name = self.pick_one("Which tile did the robot discard?", self.sim_thrown(), buttons=[("Back", None)])
            if name:
                m.name_discard(name)

    def you_give(self, tiles):
        if self.table.yours is not None:
            self.table.you_give(tiles)

    def you_win(self):
        """The person says they've won: their tiles, which a real table has to be told."""
        m, names = self.match, self.table.yours
        if names is None:
            on_draw = m.phase == "draw"
            names = self.ask("Which tiles do you hold?", "Not your melds" + (", but the tile you drew too." if on_draw else f", nor the {m.offered()} you win on."),
                             buttons=[("Back", None)], pick={"count": m.concealed_count(HUMAN) + on_draw, "names": self.names(), "label": "Win"})
        if names:
            m.human_wins(names)

    def rename(self):
        """Put right the name of any tile in either discard pile, or of a meld of the person's."""
        m = self.match
        who = self.ask("Whose tile is it?", buttons=[("The robot's", ROBOT), ("Yours", HUMAN), *([("It's in my melds", "melds")] if m.melds[HUMAN] else []), ("Back", None)])
        if who == "melds":
            return self.rename_meld()
        if who is None or not m.discards[who]:
            return
        buttons = [(f"{i}: {n}", i) for i, n in enumerate(m.discards[who], 1)]
        index = self.ask("Which one? They're in the order they were thrown.", buttons=[*buttons, ("Back", None)])
        name = index and self.pick_one(f"Discard {index} says {m.discards[who][index - 1]}: which tile is it?", buttons=[("Back", None)])
        if name:
            m.rename_discard(who, index - 1, name)

    def rename_meld(self):
        m = self.match
        buttons = [(" ".join(d["tiles"]), i) for i, d in enumerate(m.melds[HUMAN])]
        index = self.ask("Which meld is wrong?", buttons=[*buttons, ("Back", None)])
        if index is None:
            return
        tiles = self.ask("What's really in it?", f"It says {' '.join(m.melds[HUMAN][index]['tiles'])}. Pick all its tiles.",
                         buttons=[("Back", None)], pick={"count": len(m.melds[HUMAN][index]["tiles"]), "names": self.names()})
        if tiles:
            m.rename_meld(index, tiles)

    def your_turn(self):
        m = self.match
        if self.table.yours is None:
            return self.your_real_turn()
        drew = m.phase == "draw" and len(self.table.yours) == m.concealed_count(HUMAN)
        if drew:
            self.table.you_draw()
            self.show()
        buttons = []
        if m.phase == "draw":
            buttons.append(("Win", ("win",)))
            pongs = [d["tiles"][0] for d in m.melds[HUMAN] if d["kind"] == "pong"]
            buttons += [(f"Kong {t}", ("kong", t)) for t in dict.fromkeys(self.table.yours) if self.table.yours.count(t) == game.COPIES or t in pongs]
        self.now(HUMAN, "you", "Discard a tile" + (", or say kong or win" if m.phase == "draw" else ": no draw after a claim"), "Waits for you")
        text = (f"You drew {self.table.yours[-1]}. " if m.phase == "draw" else "") + "Pick the tile to discard."
        got = self.ask("Your discard", text, buttons=buttons, fixes=[("A tile on the table has the wrong name", ("rename",))], pick={"count": 1, "from": self.table.yours, "label": "Discard"})
        if isinstance(got, list):
            m.human_discards(got[0])
            self.table.you_give(got)
            self.table.yours.sort(key=game.INDEX.get)
        elif got[0] == "win":
            self.you_win()
        elif got[0] == "rename":
            self.rename()
        else:
            m.human_kongs(got[1])
            self.table.yours = [t for t in self.table.yours if t != got[1]]

    def your_real_turn(self):
        """The person's turn at a real table: what they hold is their own business until they throw it."""
        m, draws = self.match, self.match.phase == "draw"
        if self.on_table():
            self.now(HUMAN, "robot", "Wait a moment", "Looks at the discards")
            self.table.your_turn_began([len(m.discards[HUMAN]), len(m.discards[ROBOT]), m.left[HUMAN], m.phase])
        got = self.ask_discard(draws)
        while got[0] == "stack":
            if self.table.needs_stack():        # the arm may have seen it, and drawn from it, before the button was pressed
                self.table.stack_laid()
            got = self.ask_discard(draws)
        if isinstance(got, list):
            m.human_discards(got[0])
        elif got[0] in ("read", "name"):
            if name := self.read_discard(by_hand=got[0] == "name"):
                m.human_discards(name)
        elif got[0] == "win":
            self.you_win()
        elif got[0] == "empty":
            m.wall_empty(HUMAN)
        elif got[0] == "rename":
            self.rename()
        elif tile := self.pick_one("Which tile is your kong of?", "Lay it out on your side. You draw another tile next.", buttons=[("Back", None)]):
            m.human_kongs(tile)

    def ask_discard(self, draws):
        """The question their turn comes down to. Meanwhile the arm draws the robot's next tile, if its wall has one on the station; if not, they're asked for the next stack on
        the same page, and it draws once the camera sees that stand there, nothing moving round it. Not by itself with the person beside the wall: they press the button.
        With a container it draws after their turn."""
        m, more = self.match, self.match.left[ROBOT] > 0
        stack = more and self.table.needs_stack()
        ahead = more and not stack and self.on_table() and self.table.ahead is None      # not with a container: they reach to where the arm goes
        watch = stack and self.table.by_itself
        buttons = [("Win", ("win",)), ("Kong", ("kong",)), ("My wall is empty", ("empty",))] if draws else []
        if stack:
            buttons.insert(0, ("The robot's stack is laid", ("stack",)))
        fixes = [("A tile on the table has the wrong name", ("rename",))]
        lines = ["Draw a tile from your wall." if draws else f"Take the robot's tile and lay the meld {' '.join(m.melds[HUMAN][-1]['tiles'])} face up on your side."]
        if stack:
            lines.insert(0, f"The robot needs its next stack{', to draw while you play' if self.on_table() else ''}. {self.table.stack_text()} " + (
                "Then keep your hands away from its wall: THE ARM MOVES by itself as soon as the camera sees the stack (or press \"The robot's stack is laid\")." if watch else
                "Take your hands away and press \"The robot's stack is laid\"."))
        if self.on_table():
            lines.append("Lay your discard FACE UP anywhere in the discard area but the robot's spot, and take your hands away: the arm moves next.")
            options = {"buttons": [("I've discarded", ("read",)), *buttons], "fixes": [("Name my discard myself", ("name",)), *fixes]}
        else:
            lines.append("Drop your discard in the container and take your hands away. Then press which tile it was: the arm moves next.")
            options = {"buttons": buttons, "fixes": fixes, "pick": {"count": 1, "names": self.names(), "label": "Discard"}}
        what, text = "Draw a tile, then discard one" if draws else "Lay out your meld, then discard a tile", "\n".join(lines)
        refused = self.with_refusal("")
        text = "\n".join(t for t in (refused, text) if t)
        if watch:
            self.now(HUMAN, "you", "Lay the robot's next stack. " + what, "Waits for its stack: it draws as soon as that stands there")
            self.table.person_next()
            self.screen.post("Your discard", text, **options)
            while not self.screen.answered(0.2) and not self.table.stack_seen():
                pass
            if self.screen.answered():
                return self.screen.collect()
            self.table.stack_laid()
            text = "\n".join(t for t in (refused, *lines[1:]) if t)
        elif not ahead:
            self.now(HUMAN, "you", what, "Waits for you")
            return self.ask("Your discard", text, hold=self.on_table(), **options)
        self.now(HUMAN, "you", what, "Draws its next tile: keep your hands clear of its rows and its wall")
        moving = ("THE ARM IS MOVING: it draws its next tile. " + (BESIDE_WALL if self.seat == "left" else "Keep your hands on your side and in the discard area.") + "\n" + text)
        if watch:
            self.screen.reword(moving)
        else:
            self.screen.post("Your discard", moving, **options)
        self.table.draw_ahead(self.checkpoint)          # nothing in the game has changed since this step's, but the tile has left the wall
        self.now(HUMAN, "you", what, "Has its next tile, and waits for you")
        return self.screen.collect(text)

    def read_discard(self, by_hand):
        """The person's discard: the camera's name for it, else theirs. None: they went back. One it isn't sure of is only asked about when something hangs on it: the robot would
        take it, or it may be another tile than the new one (must_ask). Otherwise the page says what it was taken for, with a button to put that right (offer)."""
        name, sure, claimed = None, False, self.match.just_claimed()
        if not by_hand:
            self.now(HUMAN, "robot", "Keep your hands off the table", "Reads your discard")
            name, sure = self.table.your_discard(self.match.discards[ROBOT], self.match.discards[HUMAN], claimed)
            name = name if name in self.names() else None
        if name and (sure or not self.table.must_ask and not self.match.robot_wants(name)):
            return name
        self.now(HUMAN, "you", "Say which tile you discarded", "Isn't sure of it" if name else "Waits for you")
        text = "" if by_hand else f"The camera thinks it's {name}." if name else "The camera can't tell which tile is new."
        return self.pick_one("Which tile did you discard?", text, hold=True, buttons=[*([(f"Yes, {name}", name)] if name else []), ("Back", None)])

    def check_end(self):
        """The robot's tiles against what it took them for, once the hand is over and there's nothing left to give away."""
        hand, wrong = dict(self.match.hand), {}
        while True:
            says = ", ".join(f"{s} is {wrong.get(s, n)}" for s, n in hand.items())
            slot = self.ask("Turn up the robot's tiles", f"It took them for: {says}." + (" The tile on the drop zone is only its next draw." if self.table.ahead else ""), buttons=[("They're all right" if not wrong else "The rest are right", None)],
                            fixes=[(f"{s} is another tile", s) for s in hand])
            if slot is None:
                break
            if name := self.pick_one(f"Which tile is {slot}?", buttons=[("Back", None)]):
                wrong[slot] = name
        wrong = {s: n for s, n in wrong.items() if n != hand[s]}
        self.session.event("match_end_check", hand=hand, wrong=wrong)

    def finish(self):
        self.checkpoint()
        self.show()
        result = self.match.result
        self.now(None, "you", "Close the hand", "Has finished")
        groups = "\n".join(" ".join(g) for g in result.get("groups", []))
        self.ask(result_text(result), groups, buttons=[("Close", True)])
        if self.table.kind == "arm" and result["winner"] != ROBOT:      # a win of the robot's was turned up to be checked
            self.check_end()


def find_checkpoint(arg, sim, kind):
    """(folder, state) of the hand to carry on."""
    if arg == "latest":
        found = [p.parent for p in sorted(config.SESSIONS.glob(f"*_{KIND}/{CHECKPOINT}")) if is_sim(p.parent) == sim]
        carried_on = {e.get("resumed_from") for f in found for e in read_events(f) if e["type"] == "session_start"}
        found = [f for f in found if f.name not in carried_on]
        states = {f: json.loads((f / CHECKPOINT).read_text()) for f in found}
        found = [f for f, s in states.items() if s["match"]["phase"] != "over" and s["table"].get("kind") == kind]
        if not found:
            raise SystemExit("No stopped hand to carry on")
        folder = found[-1]
    else:
        folder = config.SESSIONS / Path(arg).name
        if not (folder / CHECKPOINT).exists():
            raise SystemExit(f"{folder} has no {CHECKPOINT}: the hand stopped before it began, or it isn't one of this script's")
    state = json.loads((folder / CHECKPOINT).read_text())
    if state["match"]["phase"] == "over":
        raise SystemExit(f"{folder.name} is finished: nothing to carry on")
    if state["table"].get("kind") != kind or is_sim(folder) != sim:
        raise SystemExit(f"{folder.name} wasn't played this way: carry it on with the option it was started with (--sim, --sim-arm, or neither)")
    return folder, state


def rules_from(chosen):
    """The menu's answers as Rules. ValueError: too few tiles."""
    tiles = tuple(key for key in rules.GROUPS if chosen[f"play_{key}"])
    if chosen["rules"] == "chicken":
        return rules.Rules(five_pairs=chosen["five_pairs"], tiles=tiles)
    return rules.Rules("hk", chosen["min_faan"], chosen["chow"], chosen["seven_pairs"], chosen["five_pairs"], tiles)


def menu(screen, arm=False, sorts=False):
    """(the menu's answers, its Rules). sorts: the pick can take tiles laid roughly."""
    why = ""
    while True:
        chosen = screen.ask("A hand against the robot", why, form=[*MENU, SEAT, *([DISCARDS] if arm else []), *([SORT] if sorts else [])])
        try:
            return chosen, rules_from(chosen)
        except ValueError as e:
            why = f"{str(e).capitalize()}."


def main(argv=None, on_screen=lambda screen: None, ask=terminal_ask):
    """`on_screen(screen)`: told of the screen as soon as it's up (the tests play through it). `ask(prompt, stopped)`: a line from the operator."""
    args = parse_args(argv)
    kind = "sim" if args.sim else "arm"
    resumed = find_checkpoint(args.resume, args.sim or args.sim_arm, kind) if args.resume else None
    screen, session, table = Screen(port=args.port), None, None
    try:
        on_screen(screen)
        open_page(screen, args)
        if resumed:
            operator, seat, rule_set = resumed[1]["operator"], resumed[1].get("seat", "across"), rules.Rules(**resumed[1]["match"]["rules"])
        else:
            chosen, rule_set = menu(screen, kind == "arm", kind == "arm" and args.policy == ScriptedPick.id and args.look)
            operator, seat = chosen["table"] == "operator", chosen["seat"]
        about = {"operator": operator, "seat": seat, "resumed_from": resumed[0].name if resumed else None, "rules": rule_set.to_dict()}
        state = resumed[1]["table"] if resumed else None
        if args.sim:
            session = Session(KIND, ask_setup=False, sim=True, **about)
            table = SimTable.from_dict(state) if resumed else SimTable(args.misread, args.unread, args.seed)
        else:
            from match_arm import ArmTable
            screen.now(None, "robot", you="Keep your hands off the table", robot="Starts up: any question about that is in the terminal")
            table = ArmTable(args, screen, secret=not operator, on_table=resumed is not None or chosen["on_table"], sort=resumed is None and chosen.get("sort", False), state=state, **about)
            session, screen.on_stop = table.session, table.stop
        screen.log = session.event
        play = Play(screen, session, table, None)
        play.seat = seat
        screen.map(table.map(), seat)      # Play.show does from then on
        if operator:
            play.operator = Operator(lambda prompt: ask(prompt, lambda: (table.waiting(), screen.stopped)[1]))
        if resumed:
            play.match = Match.from_dict(resumed[1]["match"], play.on_event)
            if not args.sim:
                play.show()
                table.resumed(play.match)
        else:
            play.start(rule_set, chosen["first"])
        while play.step():
            pass
        play.finish()
    except (Stopped, KeyboardInterrupt):
        screen.stop()
        how = "".join([" --sim" * args.sim, " --sim-arm" * args.sim_arm, f" --policy {args.policy}" if args.policy else "", " --no-look" * (not args.look),
                       " --via-rest" * args.via_rest])       # a hand goes on with the pick it was started with
        print("Stopped." + (f" Carry on with: python scripts/play_match.py{how} --resume" if session and (session.dir / CHECKPOINT).exists() else ""))
    finally:
        try:
            if table:
                table.close()
        finally:
            screen.close()
            if session:
                session.close()
            if table:
                table.unmask()
    return session.dir if session else None


def open_page(screen, args):
    print(f"The game's page: {screen.url()}")
    if not args.no_browser:
        webbrowser.open(screen.url())


if __name__ == "__main__":
    main()
