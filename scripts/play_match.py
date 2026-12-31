"""A hand of mahjong against the robot, run from a page on the monitor. Simulated only so far: the arm isn't connected yet.

    python scripts/play_match.py --sim                  # play a whole hand in the browser against the robot's play
    python scripts/play_match.py --sim --misread 0.05   # the robot reads 1 tile in 20 wrong: see what the game does about it
    python scripts/play_match.py --sim --unread 0.05    # and here it can't read 1 in 20
    python scripts/play_match.py --sim --resume         # carry on the latest stopped hand

1. The page asks who's at the table and which rules. "You and the robot": nothing on the page or in the terminal gives away
   the robot's tiles. "With an operator": a second page opens in its own window (its address is printed too). It shows the robot's hand and has the operator
   check every tile it reads. Rules: chicken hand (any complete hand wins), or Hong Kong with a minimum of faan (points), chow
   and seven pairs on or off. mahjong/rules.py says what scores.
2. The robot draws and discards. For each discard you press Pass, Chow, Pong, Kong or Win; there's no timer.
3. On your turn you pick your discard. The robot may claim it: its tiles are turned up, and you say whether they're what it said.
4. It ends with a win, or when a wall runs out.

Stop (or Esc) stops the hand; --resume carries on from the start of the step it was in. In sessions/<time>_match/:
events.jsonl and checkpoint.json (both have the robot's tiles in: don't look mid-hand), session.log.
"""
import argparse
import json
import random
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mahjong import config, game, rules
from mahjong.match import DRAWN, HUMAN, ROBOT, WALL_TILES, Match, NotAllowed
from mahjong.match_screen import OPERATOR, PERSON, Screen, Stopped
from mahjong.session import Session, is_sim, read_events

KIND = "match"
CHECKPOINT = "checkpoint.json"
SLOTS = [f"S{i}" for i in range(1, game.HAND_SIZE + 1)]
MENU = [
    {"name": "table", "label": "Who's at the table", "options": [("You and the robot", "alone"), ("With an operator", "operator")], "default": "alone"},
    {"name": "rules", "label": "Rules", "options": [("Chicken hand: any complete hand wins", "chicken"), ("Hong Kong", "hk")], "default": "chicken"},
    {"name": "min_faan", "label": "Fewest faan to win", "options": [(str(n), n) for n in (0, 1, 2, 3)], "default": rules.HK.min_faan, "only_if": ("rules", "hk")},
    {"name": "chow", "label": "Chow", "options": [("On", True), ("Off", False)], "default": rules.HK.chow, "only_if": ("rules", "hk")},
    {"name": "seven_pairs", "label": "Seven pairs", "options": [("On", True), ("Off", False)], "default": rules.HK.seven_pairs, "only_if": ("rules", "hk")},
    {"name": "first", "label": "Who goes first (East)", "options": [("The robot", ROBOT), ("You", HUMAN)], "default": ROBOT},
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", action="store_true", help="simulated tiles, no arm: the only way to play so far")
    p.add_argument("--misread", type=float, default=0.0, help="--sim: how often the robot reads a tile wrong, 0 to 1 (default %(default)s)")
    p.add_argument("--unread", type=float, default=0.0, help="--sim: how often it can't read a tile at all, 0 to 1 (default %(default)s)")
    p.add_argument("--seed", type=int, default=None, help="--sim: deal the same tiles again")
    p.add_argument("--resume", nargs="?", const="latest", default=None, metavar="SESSION", help="carry on a stopped hand (default: the latest)")
    p.add_argument("--port", type=int, default=0, help="the page's port (default: any free one)")
    p.add_argument("--no-browser", action="store_true", help="print the pages' addresses and don't open them")
    args = p.parse_args(argv)
    if not (0 <= args.misread <= 1 and 0 <= args.unread <= 1):
        p.error("--misread and --unread go from 0 to 1")
    return args


class SimTable:
    """The real tiles, simulated: both walls, both hands, and a robot that reads some tiles wrong. What the arm and cameras will
    stand in for: `deal`, `draw`, `discard`, `bring`, `moved`, `really`."""

    def __init__(self, misread=0.0, unread=0.0, seed=None):
        self.rng, self.misread, self.unread = random.Random(seed), misread, unread
        self.robot, self.drawn, self.yours, self.walls, self.thrown = {}, None, [], {}, None

    def deal(self):
        """Deals; returns the robot's reads of its 13, None where it couldn't."""
        deck = [n for n in game.NAMES for _ in range(game.COPIES)]
        self.rng.shuffle(deck)
        self.robot = dict(zip(SLOTS, deck))
        self.yours = sorted(deck[13:26], key=game.INDEX.get)
        self.walls = {ROBOT: deck[26:26 + WALL_TILES], HUMAN: deck[26 + WALL_TILES:]}
        return {slot: self.read(name) for slot, name in self.robot.items()}

    def read(self, name):
        if self.rng.random() < self.unread:
            return None
        return self.rng.choice(game.NAMES) if self.rng.random() < self.misread else name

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

    def discard(self, slot):
        """The tile at `slot` leaves the hand and a drawn one takes its place."""
        self.thrown = self.really(slot)
        if slot != DRAWN:
            del self.robot[slot]
            if self.drawn:
                self.robot[slot] = self.drawn
        self.drawn = None

    def bring(self, places, moves_to=None):
        """The robot's tiles at `places` join its melds; `moves_to`: the slot the drawn one then takes."""
        for place in places:
            if place != DRAWN:
                del self.robot[place]
        if moves_to:
            self.robot[moves_to] = self.drawn
        self.drawn = None

    def you_draw(self):
        self.yours.append(self.walls[HUMAN].pop())

    def you_give(self, tiles):
        for tile in tiles:
            self.yours.remove(tile)

    def to_dict(self):
        version, inner, gauss = self.rng.getstate()
        return {"robot": self.robot, "drawn": self.drawn, "yours": self.yours, "walls": self.walls, "thrown": self.thrown, "rng": [version, list(inner), gauss],
                "misread": self.misread, "unread": self.unread}

    @classmethod
    def from_dict(cls, state):
        table = cls(state["misread"], state["unread"])
        table.robot, table.drawn, table.yours, table.walls = state["robot"], state["drawn"], state["yours"], state["walls"]
        table.thrown = state["thrown"]
        version, inner, gauss = state["rng"]
        table.rng.setstate((version, tuple(inner), gauss))
        return table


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


class Play:
    """One hand: `match` keeps the rules, `table` the tiles, `screen` asks. Each `step` starts from a checkpoint, so a stop
    anywhere in one goes back to its start."""

    def __init__(self, screen, session, table, operator):
        self.screen, self.session, self.table, self.operator = screen, session, table, operator
        self.match = None
        self.refused = ""           # why the last thing asked for wasn't allowed: shown with the next question

    def on_event(self, kind, public, private):
        self.session.event(f"match_{kind}", public=public, private=private)
        if line := said(kind, public):
            print(line)
            self.screen.say(line)

    def show(self):
        view = {**self.match.public_view(), "yours": list(self.table.yours)}
        self.screen.show(view, self.match.operator_view()["private"] if self.operator else None)

    def checkpoint(self):
        state = {"match": self.match.to_dict(), "table": self.table.to_dict(), "operator": self.operator}
        path = self.session.dir / CHECKPOINT
        new = path.with_suffix(".new")
        new.write_text(json.dumps(state))
        new.replace(path)

    def ask(self, title, text="", **kwargs):
        text = "\n".join(t for t in (self.refused, text) if t)
        self.refused = ""
        return self.screen.ask(title, text, **kwargs)

    def pick_one(self, title, text="", who=PERSON, buttons=(), **pick):
        """One tile's name, or the value of a button pressed instead."""
        got = self.ask(title, text, who=who, buttons=buttons, pick={"count": 1, **pick})
        return got[0] if isinstance(got, list) else got

    # --- the start ---

    def start(self, rule_set, first):
        reads = self.table.deal()
        for slot in SLOTS:
            reads[slot] = self.checked(reads[slot], slot, f"The tile at {slot}")
        while bad := [s for s in SLOTS if reads[s] is None or reads[s] in game.too_many(n for n in reads.values() if n)]:
            slot = bad[0]
            self.screen.check_stop()
            # one it can't name, or a fifth copy: the person swaps it without looking, so nothing is given away
            self.ask(f"Swap the robot's tile at {slot}", "The robot can't read it. Without looking at its face, put it back in the robot's wall and lay another there face down.",
                     buttons=[("Done", True)])
            self.session.event("match_swapped", slot=slot, read=reads[slot])
            reads[slot] = self.checked(self.table.swap(slot), slot, f"The new tile at {slot}")
        self.match = Match(reads, rules=rule_set, first=first, on_event=self.on_event)

    def checked(self, read, place, what):
        """A read the operator has checked. With no operator it's taken as it is."""
        if not self.operator:
            return read
        really = f"(Simulated: it's really {self.table.really(place)}.)"
        if read is not None and self.ask(f"{what}: {read}?", really, who=OPERATOR, buttons=[("Yes", True), ("No", False)]):
            return read
        name = self.pick_one(f"{what}: which is it?", really, who=OPERATOR)
        self.session.event("match_operator_named", place=place, read=read, name=name)
        return name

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
            m.robot_drew(self.checked(self.table.draw(), DRAWN, "The tile the robot drew"))
            return
        move = m.robot_move()
        if move["do"] == "win":
            m.robot_wins()
        elif move["do"] == "kong":
            m.robot_kongs(move["tile"])
        else:
            self.table.discard(move["slot"])
            m.robot_discards(move["slot"])

    def robot_answers(self):
        offer = self.match.robot_offer()
        if offer["do"] == "win":
            self.match.robot_wins()
        elif offer["do"] == "claim":
            self.match.robot_claims(offer["kind"], offer["tiles"])
        else:
            self.match.robot_passes()

    def name_discard(self):
        self.match.name_discard(self.pick_one("Which tile did the robot throw?", "It couldn't read it. Look in the container.\n" + self.sim_thrown()))

    def sim_thrown(self):
        return f"(Simulated: it's really {self.table.thrown}.)"

    def check_shown(self):
        m, shown = self.match, self.match.public_view()["showing"]
        names, win = shown["names"], shown["what"] == "win"
        text = "Turn up these tiles. The robot says: " + ", ".join(f"{places_text([p])} is {n}" for p, n in names.items()) + "."
        if shown["claimed"] and not win:
            text += f" Put your {shown['claimed']} with them."
        really = {p: self.table.really(p) for p in names}
        text += "\n(Simulated: " + ", ".join(f"{places_text([p])} is {n}" for p, n in really.items()) + ".)"
        if self.ask("The robot says it has won" if win else f"The robot says {shown['what']}", text, buttons=[("They're right", True), ("One is another tile", False)]):
            moves_to = next(iter(names)) if self.table.drawn and DRAWN not in names else None       # Match.robot_kongs: the drawn tile takes the first slot emptied
            m.shown_ok()
            if not win:
                self.table.bring(list(names), moves_to)
            return
        real = {}
        for p in names:
            name = self.pick_one(f"Which tile is {places_text([p])}?", f"The robot says {names[p]}. (Simulated: it's {really[p]}.)", buttons=[("That's right", None)])
            if name not in (None, names[p]):
                real[p] = name
        m.shown_wrong(real)

    # --- the person's side ---

    def you_answer(self):
        """The robot's discard, on offer to the person."""
        m, tile = self.match, self.match.offered()
        found = rules.claims(self.table.yours, tile, m.rules)
        buttons = [("Pass", ("pass",))]
        buttons += [(f"{kind.capitalize()} with {' '.join(own)}", ("claim", kind, own)) for kind, own in found]
        buttons += [("Win", ("win",)), ("It's another tile", ("name",)), ("A tile on the table has the wrong name", ("rename",))]
        do, *more = self.ask(f"The robot discarded {tile}", self.sim_thrown(), buttons=buttons)
        if do == "pass":
            m.human_passes()
        elif do == "claim":
            m.human_claims(*more)
            self.table.you_give(more[1])
        elif do == "win":
            m.human_wins(self.table.yours)
        elif do == "rename":
            self.rename()
        else:
            name = self.pick_one("Which tile did the robot throw?", self.sim_thrown(), buttons=[("Back", None)])
            if name:
                m.name_discard(name)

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
                         buttons=[("Back", None)], pick={"count": len(m.melds[HUMAN][index]["tiles"])})
        if tiles:
            m.rename_meld(index, tiles)

    def your_turn(self):
        m = self.match
        drew = m.phase == "draw" and len(self.table.yours) == m.concealed_count(HUMAN)
        if drew:
            self.table.you_draw()
            self.show()
        buttons = []
        if m.phase == "draw":
            buttons.append(("Win", ("win",)))
            pongs = [d["tiles"][0] for d in m.melds[HUMAN] if d["kind"] == "pong"]
            buttons += [(f"Kong {t}", ("kong", t)) for t in dict.fromkeys(self.table.yours) if self.table.yours.count(t) == game.COPIES or t in pongs]
        buttons.append(("A tile on the table has the wrong name", ("rename",)))
        text = (f"You drew {self.table.yours[-1]}. " if m.phase == "draw" else "") + "Pick the tile to discard."
        got = self.ask("Your turn", text, buttons=buttons, pick={"count": 1, "from": self.table.yours, "label": "Discard"})
        if isinstance(got, list):
            m.human_discards(got[0])
            self.table.you_give(got)
            self.table.yours.sort(key=game.INDEX.get)
        elif got[0] == "win":
            m.human_wins(self.table.yours)
        elif got[0] == "rename":
            self.rename()
        else:
            m.human_kongs(got[1])
            self.table.yours = [t for t in self.table.yours if t != got[1]]

    def finish(self):
        self.checkpoint()
        self.show()
        result = self.match.result
        groups = "\n".join(" ".join(g) for g in result.get("groups", []))
        self.ask(result_text(result), groups, buttons=[("Close", True)])


def find_checkpoint(arg):
    """(folder, state) of the hand to carry on."""
    if arg == "latest":
        found = [p.parent for p in sorted(config.SESSIONS.glob(f"*_{KIND}/{CHECKPOINT}")) if is_sim(p.parent)]
        carried_on = {e.get("resumed_from") for f in found for e in read_events(f) if e["type"] == "session_start"}
        found = [f for f in found if f.name not in carried_on]
        found = [f for f in found if json.loads((f / CHECKPOINT).read_text())["match"]["phase"] != "over"]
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
    return folder, state


def main(argv=None, on_screen=lambda screen: None):
    """`on_screen(screen)`: told of the screen as soon as it's up (the tests play through it)."""
    args = parse_args(argv)
    if not args.sim:
        raise SystemExit("Only --sim so far: the arm isn't connected to this script yet (ROADMAP.md, \"A hand against a person\")")
    resumed = find_checkpoint(args.resume) if args.resume else None
    screen, session = Screen(port=args.port), None
    try:
        on_screen(screen)
        open_page(screen, args)
        if resumed:
            operator = resumed[1]["operator"]
        else:
            chosen = screen.ask("A hand against the robot", form=MENU)
            operator = chosen["table"] == "operator"
            rule_set = rules.CHICKEN if chosen["rules"] == "chicken" else rules.Rules("hk", chosen["min_faan"], chosen["chow"], chosen["seven_pairs"])
        if operator:
            screen.add_operator()
            open_page(screen, args, OPERATOR)
        session = Session(KIND, ask_setup=False, sim=True, operator=operator, resumed_from=resumed[0].name if resumed else None,
                          rules=resumed[1]["match"]["rules"] if resumed else rule_set.to_dict())
        play = Play(screen, session, SimTable.from_dict(resumed[1]["table"]) if resumed else SimTable(args.misread, args.unread, args.seed), operator)
        if resumed:
            play.match = Match.from_dict(resumed[1]["match"], play.on_event)
        else:
            play.start(rule_set, chosen["first"])
        while play.step():
            pass
        play.finish()
    except (Stopped, KeyboardInterrupt):
        print("Stopped." + (" Carry on with: python scripts/play_match.py --sim --resume" if session and (session.dir / CHECKPOINT).exists() else ""))
    finally:
        screen.close()
        if session:
            session.close()
    return session.dir if session else None


def open_page(screen, args, who=PERSON):
    """The operator's opens too, in its own window: with only its address in the terminal, the game sat waiting for tiles nobody knew to check
    (20261231_222418_match)."""
    print(f"The game's page: {screen.url(who)}" if who == PERSON else f"The operator's page, with the robot's tiles on it: {screen.url(who)}")
    if not args.no_browser:
        webbrowser.open(screen.url(who), new=0 if who == PERSON else 1)


if __name__ == "__main__":
    main()
