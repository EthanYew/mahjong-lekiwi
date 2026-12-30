"""One hand of mahjong against one person: whose turn it is, claims, melds, both discard piles, the two walls and the result.
No hardware and no screen: scripts/play_match.py tells it what happened on the table and asks what the robot does.

The robot's concealed tiles are the secret here. `public_view` and the `public` half of every event are safe to show the
person playing; `operator_view` and `private` aren't. A NotAllowed message is shown to the person, so it never says anything
that depends on the robot's concealed tiles (tests/test_match.py plays whole hands looking for a leak).

Phases:
  draw     `turn` draws. The person's draw isn't seen, so theirs ends with a discard, a kong or a win, straight from here
  discard  `turn` discards: after a draw, or after a claim (no draw then)
  name     the robot threw a tile it couldn't read, or one that would be a fifth on the table: the person names it, now it's public
  claim    `turn`'s discard is on offer to the other player
  show     the robot declared a meld or a win: its tiles are turned up and a person checks them (`shown_ok`, `shown_wrong`)
  over     `result` says how it ended

Each player has their own wall, so a wall that runs out ends the hand, and a kong's replacement comes from the player's own.
The first player is East and the other South; the round is East.
"""
import copy

from mahjong import game, rules as rulebook

ROBOT, HUMAN = "robot", "human"
OTHER = {ROBOT: HUMAN, HUMAN: ROBOT}
DRAWN = "drawn"             # the drawn tile's place, beside the hand's slots
ROUND_WIND = "EW"
WALL_TILES = (34 * game.COPIES - 2 * game.HAND_SIZE) // 2       # 55 each, once both hands are dealt
STATE = ("rules", "first", "turn", "phase", "hand", "drawn", "holding", "replacement", "melds", "discards", "reads", "left", "pending", "result", "silent_errors")


class NotAllowed(ValueError):
    """The step isn't legal now. The message is for the person playing."""


class Match:
    def __init__(self, hand, rules=rulebook.CHICKEN, first=ROBOT, wall_tiles=WALL_TILES, on_event=None):
        """`hand`: {slot: tile name}, the robot's 13. `on_event(kind, public, private)`: each thing that happens, for the log."""
        if len(hand) != game.HAND_SIZE:
            raise ValueError(f"a hand has {game.HAND_SIZE} tiles, not {len(hand)}")
        if bad := [n for n in hand.values() if not game.is_playable(n)] + game.too_many(hand.values()):
            raise ValueError(f"the robot's hand can't be right: {bad}")
        self.rules, self.first, self.turn, self.phase = rules, first, first, "draw"
        self.hand = dict(hand)
        self.drawn = None           # the drawn tile's name; None with `holding` True: it couldn't be read
        self.holding = False        # the robot has a drawn tile
        self.replacement = False    # this turn's draw follows a kong
        self.melds = {ROBOT: [], HUMAN: []}
        self.discards = {ROBOT: [], HUMAN: []}
        self.reads = []             # the robot's own read of each tile in its pile, None where it had none
        self.left = {ROBOT: wall_tiles, HUMAN: wall_tiles}
        self.pending = None
        self.result = None
        self.silent_errors = []     # names the robot had wrong, found out later; `misreads` adds the discards still in its pile
        self.on_event = on_event or (lambda kind, public, private: None)

    # --- saving -------------------------------------------------------------------------------------------------------

    def to_dict(self):
        """Everything, the robot's tiles included, as plain JSON types: for a checkpoint, never for the screen."""
        out = {k: copy.deepcopy(getattr(self, k)) for k in STATE}
        out["rules"] = self.rules.to_dict()
        return out

    @classmethod
    def from_dict(cls, state, on_event=None):
        match = cls.__new__(cls)
        match.on_event = on_event or (lambda kind, public, private: None)
        match._restore(state)
        return match

    def _restore(self, state):
        for k in STATE:
            setattr(self, k, copy.deepcopy(state[k]))
        self.rules = rulebook.Rules(**state["rules"])

    # --- what can be shown --------------------------------------------------------------------------------------------

    def seat(self, who):
        return "EW" if who == self.first else "SW"

    def concealed_count(self, who):
        """Tiles `who` holds between turns."""
        return game.HAND_SIZE - 3 * len(self.melds[who])

    def table(self):
        """Every tile face up or named in public: both discard piles and the melds."""
        return [*self.discards[ROBOT], *self.discards[HUMAN], *(t for m in self.melds.values() for meld in m for t in meld["tiles"])]

    def offered(self):
        """The discard on offer, or None."""
        return self.discards[self.turn][-1] if self.phase == "claim" else None

    def public_view(self):
        """What the person playing may see."""
        shown = None
        if self.pending:
            shown = {k: self.pending[k] for k in ("what", "names", "claimed")}
        return copy.deepcopy({"rules": self.rules.to_dict(), "turn": self.turn, "phase": self.phase, "seats": {w: self.seat(w) for w in OTHER},
                              "melds": self.melds, "discards": self.discards, "left": self.left, "offered": self.offered(),
                              "robot_tiles": len(self.hand) + self.holding, "human_tiles": self.concealed_count(HUMAN), "showing": shown,
                              "result": self.result})

    def operator_view(self):
        """The public view with the robot's hand, for the operator's page only."""
        return {**self.public_view(), "private": copy.deepcopy({"hand": self.hand, "drawn": self.drawn, "holding": self.holding,
                                                                "silent_errors": self.misreads()})}

    # --- helpers ------------------------------------------------------------------------------------------------------

    def _need(self, phase, turn=None):
        phases = (phase,) if isinstance(phase, str) else phase
        if self.phase not in phases or (turn is not None and self.turn != turn):
            raise NotAllowed(f"Not now: it's the {self.turn}'s turn ({self.phase})")

    def _event(self, kind, public=None, private=None):
        self.on_event(kind, copy.deepcopy(public or {}), copy.deepcopy(private or {}))

    def _known(self):
        """The robot's concealed tiles whose names it has."""
        return [*self.hand.values(), *([self.drawn] if self.drawn else [])]

    def _check_public(self, *more):
        """None of `more` a fifth copy of a tile in public view. A fifth already there isn't their doing, and mustn't stop them."""
        for name in more:
            if not game.is_playable(name):
                raise NotAllowed(f"{name} isn't a tile in this game")
        if extra := [n for n in game.too_many([*self.table(), *more]) if n in more]:
            raise NotAllowed(f"That would make five of {', '.join(extra)}: this one or an earlier discard has the wrong name")

    def _note_copies(self):
        """A fifth copy counting the robot's hand: it has misread one. Kept to the log, as it says what the robot holds."""
        if extra := game.too_many([*self.table(), *self._known()]):
            self._event("copies_over", private={"names": extra})

    def _begin(self, who, replacement=False):
        """`who` draws next, or the hand is over: their wall is empty."""
        self.turn, self.phase, self.replacement = who, "draw", replacement
        if self.left[who] <= 0:
            self._end({"how": "wall_empty", "winner": None, "wall": who})

    def _end(self, result):
        self.phase, self.result = "over", result
        self._event("match_over", {"result": result}, {"hand": self.hand, "silent_errors": self.misreads()})

    def _score(self, who, concealed, self_draw):
        """rules.score for the hand `who` would win with. The last tile is the drawer's or, on a discard, the discarder's."""
        return rulebook.score(concealed, self.melds[who], self.rules, self.seat(who), ROUND_WIND, self_draw=self_draw,
                              replacement=self_draw and self.replacement, last_tile=self.left[self.turn] <= 0)

    def _wrong(self, where, read, name):
        self.silent_errors.append({"where": where, "read": read, "name": name})

    def misreads(self):
        """Every name the robot had wrong that has come out. A discard counts by its last name, so a person's own slip that they put right doesn't."""
        return [*self.silent_errors, *({"where": "discard", "read": read, "name": name} for read, name in zip(self.reads, self.discards[ROBOT], strict=False)
                                       if read not in (None, name))]

    def wall_empty(self, who):
        """A person says `who`'s wall has run out, whatever the count."""
        self._need("draw", who)
        self.left[who] = 0
        self._begin(who)

    # --- the robot's turn --------------------------------------------------------------------------------------------

    def robot_drew(self, name):
        """The robot drew a tile. `name` None: it couldn't read it. A name that makes a fifth copy isn't believed either."""
        self._need("draw", ROBOT)
        read = name
        if name is not None and (not game.is_playable(name) or name in game.too_many([*self.table(), *self._known(), name])):
            name = None
        self.left[ROBOT] -= 1
        self.drawn, self.holding, self.phase = name, True, "discard"
        self._event("robot_drew", {"left": self.left[ROBOT]}, {"read": read, "name": name})

    def robot_move(self):
        """What the robot does with its turn: {"do": "win"}, {"do": "kong", "tile", "bring": slots}, or {"do": "discard", "slot"}.
        A tile it couldn't read goes straight out."""
        self._need("discard", ROBOT)
        if self.holding and self.drawn is None:
            return {"do": "discard", "slot": DRAWN}
        if self.holding:
            if rulebook.may_win(self._score(ROBOT, self._known(), True), self.rules):
                return {"do": "win"}
            if kong := self._best_kong():
                return kong
        slots = list(self.hand)
        best, _ = game.choose_discard([self.hand[s] for s in slots], self.drawn, self.table(), self.rules.seven_pairs)
        return {"do": "discard", "slot": DRAWN if best["index"] == len(slots) else slots[best["index"]]}

    def _best_kong(self):
        """A kong of its own that leaves the hand no further from ready, or None."""
        if self.left[ROBOT] <= 0:
            return None
        known = self._known()
        best, _ = game.choose_discard(list(self.hand.values()), self.drawn, self.table(), self.rules.seven_pairs)
        for tile in sorted(set(known), key=game.INDEX.get):
            added = any(m["kind"] == "pong" and m["tiles"][0] == tile for m in self.melds[ROBOT])
            if not added and known.count(tile) < game.COPIES:
                continue
            rest = [t for t in known if t != tile]
            if game.shanten(game.counts(rest), self.rules.seven_pairs) <= best["shanten_after"]:
                return {"do": "kong", "tile": tile, "bring": self._places(rest_of=[tile] * known.count(tile))}
        return None

    def _places(self, rest_of):
        """Where the robot's tiles named in `rest_of` lie: slots, and DRAWN last."""
        want, out = list(rest_of), []
        for place, name in [*self.hand.items(), (DRAWN, self.drawn)]:
            if name in want:
                want.remove(name)
                out.append(place)
        if want:
            raise ValueError(f"the robot doesn't hold {want}")
        return out

    def robot_discards(self, slot):
        """The tile at `slot` (or DRAWN) went in the container. A drawn tile that's kept takes the slot."""
        self._need("discard", ROBOT)
        if slot == DRAWN:
            if not self.holding:
                raise ValueError("the robot has no drawn tile")
            name = self.drawn
        else:
            if self.holding and self.drawn is None:
                raise ValueError("a tile the robot couldn't read is discarded, not kept")
            name = self.hand.pop(slot)
            if self.holding:
                self.hand[slot] = self.drawn
        self.drawn, self.holding, self.replacement = None, False, False
        self.reads.append(name)
        if name is None or self.table().count(name) >= game.COPIES:
            self.phase = "name"
            self._event("robot_discarded_unread", private={"slot": slot, "read": name})
            return
        self.discards[ROBOT].append(name)
        self.phase = "claim"
        self._event("robot_discarded", {"tile": name}, {"slot": slot})

    def name_discard(self, name):
        """The person names the tile the robot threw: one it couldn't read, or one it said the wrong name of."""
        self._need(("name", "claim"), ROBOT)
        if self.phase == "claim":
            return self.rename_discard(ROBOT, len(self.discards[ROBOT]) - 1, name)
        if not game.is_playable(name):
            raise NotAllowed(f"{name} isn't a tile in this game")
        # a fifth is taken too: they're looking at the tile, and the wrong name may be in a meld, with no other way on from here
        self.discards[ROBOT].append(name)
        self.phase = "claim"
        self._event("discard_named", {"tile": name, "read": None}, {"read": self.reads[-1]})
        self._note_copies()

    def rename_discard(self, who, index, name):
        """A tile in `who`'s pile has another name than the one it was given, whenever that's noticed: else a wrong one left there
        would refuse the person a tile they really have."""
        self._need(("draw", "discard", "name", "claim"))
        pile = self.discards[who]
        if not 0 <= index < len(pile):
            raise NotAllowed("There's no such discard")
        was, pile[index] = pile[index], None
        try:
            self._check_public(name)
        except NotAllowed:
            pile[index] = was
            raise
        pile[index] = name
        self._event("discard_named", {"tile": name, "read": was})
        self._note_copies()

    def rename_meld(self, index, tiles):
        """The person gave a meld of theirs the wrong tiles. The kind can't change."""
        self._need(("draw", "discard", "name", "claim"))
        if not 0 <= index < len(self.melds[HUMAN]):
            raise NotAllowed("There's no such meld")
        meld = self.melds[HUMAN][index]
        if rulebook.meld_kind(tiles) != meld["kind"]:
            raise NotAllowed(f"{' '.join(tiles)} isn't a {meld['kind']}")
        was, meld["tiles"] = meld["tiles"], []
        try:
            self._check_public(*tiles)
        except NotAllowed:
            meld["tiles"] = was
            raise
        meld["tiles"] = list(tiles)
        self._event("meld_named", {"tiles": tiles, "read": was})
        self._note_copies()

    # --- what the robot declares ---------------------------------------------------------------------------------------

    def robot_wins(self):
        """The robot declares a win, on its draw or on the person's discard. Its tiles are turned up and checked next."""
        self._need(("discard", "claim"))
        on_draw = self.phase == "discard"
        if self.turn != (ROBOT if on_draw else HUMAN):
            raise NotAllowed("Not now")
        result = self._score(ROBOT, [*self._known(), *([] if on_draw else [self.offered()])], on_draw)
        if not rulebook.may_win(result, self.rules):
            raise ValueError("the robot's hand isn't a win under these rules")
        self._declare("win", list(self.hand) + [DRAWN] * on_draw, self.to_dict())

    def robot_kongs(self, tile):
        """The robot declares a kong on its own turn: four in its hand, or the fourth to a pong it has out. If the drawn tile isn't part
        of it, that tile takes the first slot emptied (`moves_to` in what's returned)."""
        self._need("discard", ROBOT)
        if not self.holding or self.left[ROBOT] <= 0:
            raise ValueError("no kong now: it needs a drawn tile and a replacement to draw")
        added = next((m for m in self.melds[ROBOT] if m["kind"] == "pong" and m["tiles"][0] == tile), None)
        bring = self._places([tile] * (1 if added else game.COPIES))
        snapshot = self.to_dict()
        for slot in bring:
            self._take(slot)
        if added:
            added.update(kind="kong", tiles=[tile] * game.COPIES)
        else:
            self.melds[ROBOT].append({"kind": "kong", "tiles": [tile] * game.COPIES, "concealed": True})
        moves_to = None
        if self.holding:
            moves_to = bring[0]
            self.hand[moves_to], self.drawn, self.holding = self.drawn, None, False
        self._declare("kong", bring, snapshot, then="draw")
        return {"bring": bring, "moves_to": moves_to}

    def robot_offer(self):
        """What the robot does about the person's discard: {"do": "win"}, {"do": "claim", "kind", "tiles": its own, "bring": slots}, or
        {"do": "pass"}. It claims only what brings it closer to a win, and only if a win it draws itself would then make the minimum."""
        self._need("claim", HUMAN)
        tile = self.offered()
        names = list(self.hand.values())
        if rulebook.may_win(self._score(ROBOT, [*names, tile], False), self.rules):
            return {"do": "win"}
        now = game.shanten(game.counts(names), self.rules.seven_pairs)
        found = []
        for kind, own in rulebook.claims(names, tile, self.rules):
            if kind == "kong" and self.left[ROBOT] <= 0:
                continue
            meld = {"kind": kind, "tiles": [*own, tile], "concealed": False}
            if rulebook.secured([*self.melds[ROBOT], meld], self.seat(ROBOT), ROUND_WIND) < self.rules.min_faan:
                continue
            rest = list(names)
            for t in own:
                rest.remove(t)
            seen = [*self.table(), *own]
            if kind == "kong":
                _, tiles, after = game.ukeire(rest, seen, self.rules.seven_pairs)
            else:
                best, _ = game.choose_discard(rest, None, seen, self.rules.seven_pairs)
                tiles, after = best["ukeire_tiles"], best["shanten_after"]
            if after < now or (kind == "kong" and after == now):
                found.append((after, -tiles, kind, own))
        if not found:
            return {"do": "pass"}
        _, _, kind, own = min(found)
        return {"do": "claim", "kind": kind, "tiles": own, "bring": self._places(own)}

    def robot_claims(self, kind, own):
        """The robot claims the person's discard with its tiles named `own`. They're turned up and checked next. Returns {"bring": slots}."""
        self._need("claim", HUMAN)
        tile = self.offered()
        if (kind, sorted(own)) not in [(k, sorted(o)) for k, o in rulebook.claims(self.hand.values(), tile, self.rules)]:
            raise ValueError(f"the robot can't {kind} {tile} with {own}")
        if kind == "kong" and self.left[ROBOT] <= 0:
            raise ValueError("no kong now: there's no replacement to draw")
        bring, snapshot = self._places(own), self.to_dict()
        for slot in bring:
            self._take(slot)
        self._meld(ROBOT, kind, own)
        self._declare(kind, bring, snapshot, then="draw" if kind == "kong" else "discard")
        return {"bring": bring}

    def robot_passes(self):
        self._need("claim", HUMAN)
        self._event("robot_passed", {"tile": self.offered()})
        self._begin(ROBOT)

    def _take(self, place):
        """A tile leaves the robot's hand."""
        if place == DRAWN:
            self.drawn, self.holding = None, False
        else:
            del self.hand[place]

    def _meld(self, who, kind, own):
        """The discard on offer joins `own` as `who`'s meld."""
        tile = self.discards[OTHER[who]].pop()
        if who == HUMAN and (read := self.reads.pop()) not in (None, tile):
            self._wrong("discard", read, tile)
        self.melds[who].append({"kind": kind, "tiles": sorted([*own, tile], key=game.INDEX.get), "concealed": False})

    def _declare(self, what, bring, snapshot, then=None):
        """The robot's tiles at `bring` are public now, place by place. `snapshot`: the state before, to go back to if they turn out to be other tiles."""
        names = {p: snapshot["drawn"] if p == DRAWN else snapshot["hand"][p] for p in bring}
        claimed = snapshot["discards"][HUMAN][-1] if snapshot["phase"] == "claim" else None
        self.pending = {"what": what, "names": names, "claimed": claimed, "snapshot": snapshot, "then": then}
        self.phase = "show"
        self._event("robot_declared", {"what": what, "names": names, "claimed": claimed})

    def shown_ok(self):
        """The robot's turned-up tiles are what it said."""
        self._need("show")
        pending, self.pending = self.pending, None
        self._event("shown_ok", {"what": pending["what"]})
        if pending["what"] == "win":
            before = pending["snapshot"]
            self.phase, self.turn = before["phase"], before["turn"]
            on_draw = self.phase == "discard"
            self._won(ROBOT, [*self._known(), *([] if on_draw else [self.offered()])], on_draw)
        elif pending["then"] == "draw":
            self._begin(ROBOT, replacement=True)
        else:
            self.turn, self.phase, self.replacement = ROBOT, "discard", False

    def shown_wrong(self, real):
        """The turned-up tiles are others: `real` is {slot or DRAWN: name} for those that differ. They go back where they were and the robot
        learns their names. A win that still is one stands. Otherwise the robot goes on with its turn, or, on the person's discard, passes."""
        self._need("show")
        pending = self.pending
        if not real or not set(real) <= set(pending["names"]):
            raise NotAllowed("Say which of the tiles shown have another name")
        if bad := [n for n in real.values() if not game.is_playable(n)]:
            raise NotAllowed(f"{', '.join(bad)}: not a tile in this game")
        now = self.to_dict()
        self._restore(pending["snapshot"])
        self.pending = None
        wrong = []
        for place, name in real.items():
            read = self.drawn if place == DRAWN else self.hand[place]
            if place == DRAWN:
                self.drawn = name
            else:
                self.hand[place] = name
            if read != name:
                wrong.append((place, read, name))
        # against the other tiles turned up only: a clash with one still face down would say what it is
        shown = [self.drawn if p == DRAWN else self.hand[p] for p in pending["names"]]
        extra = [n for n in game.too_many([*self.table(), *shown]) if n in real.values()]
        if extra or not wrong:
            self._restore(now)
            raise NotAllowed(f"That would make five of {', '.join(extra)}: check the names" if extra else "Those are the names it said")
        for one in wrong:
            self._wrong(*one)
        self._event("shown_wrong", {"what": pending["what"], "real": real})
        self._note_copies()
        if pending["what"] == "win":
            on_draw = self.phase == "discard"
            tiles = [*self._known(), *([] if on_draw else [self.offered()])]
            if rulebook.may_win(self._score(ROBOT, tiles, on_draw), self.rules):
                self._won(ROBOT, tiles, on_draw)
                return
        if self.phase == "claim":
            self.robot_passes()

    # --- the person's turn ---------------------------------------------------------------------------------------------

    def _human_draws(self):
        """Their draw isn't seen: it's counted when they do something with the tile."""
        if self.phase == "draw":
            self.left[HUMAN] -= 1

    def human_discards(self, name):
        """Their discard, its name already confirmed."""
        self._need(("draw", "discard"), HUMAN)
        self._check_public(name)
        self._human_draws()
        self.replacement = False
        self.discards[HUMAN].append(name)
        self.phase = "claim"
        self._event("human_discarded", {"tile": name, "left": self.left[HUMAN]})
        self._note_copies()

    def human_kongs(self, tile):
        """A kong on their own turn: the fourth to a pong they have out, or four from their hand. They draw a replacement next."""
        self._need("draw", HUMAN)
        if self.left[HUMAN] < 2:
            raise NotAllowed("No kong now: there's no replacement left to draw")
        pong = next((m for m in self.melds[HUMAN] if m["kind"] == "pong" and m["tiles"][0] == tile), None)
        self._check_public(*[tile] * (1 if pong else game.COPIES))
        if not pong and len(self.melds[HUMAN]) >= 4:
            raise NotAllowed("You have four melds already")
        self._human_draws()
        if pong:
            pong.update(kind="kong", tiles=[tile] * game.COPIES)
        else:
            self.melds[HUMAN].append({"kind": "kong", "tiles": [tile] * game.COPIES, "concealed": True})
        self._event("human_konged", {"tile": tile, "added": bool(pong)})
        self._note_copies()
        self._begin(HUMAN, replacement=True)

    def human_claims(self, kind, own):
        """They claim the robot's discard with their tiles `own`. A kong draws a replacement next, anything else discards."""
        self._need("claim", ROBOT)
        tile = self.offered()
        for name in own:
            if not game.is_playable(name):
                raise NotAllowed(f"{name} isn't a tile in this game")
        if kind not in ("chow", "pong", "kong") or rulebook.meld_kind([*own, tile]) != kind:
            raise NotAllowed(f"{' '.join(own)} with {tile} isn't a {kind}")
        if kind == "chow" and not self.rules.chow:
            raise NotAllowed("Chow is off in these rules")
        if len(self.melds[HUMAN]) >= 4:
            raise NotAllowed("You have four melds already")
        if kind == "kong" and self.left[HUMAN] <= 0:
            raise NotAllowed("No kong now: there's no replacement left to draw")
        self._check_public(*own)
        self._meld(HUMAN, kind, own)
        self._event("human_claimed", {"what": kind, "tile": tile, "own": own})
        self._note_copies()
        if kind == "kong":
            self._begin(HUMAN, replacement=True)
        else:
            self.turn, self.phase, self.replacement = HUMAN, "discard", False

    def human_passes(self):
        self._need("claim", ROBOT)
        self._event("human_passed", {"tile": self.offered()})
        self._begin(HUMAN)

    def human_wins(self, names):
        """They declare a win: `names` are their concealed tiles, the drawn one included, or without the robot's discard they win on."""
        if not (self.phase == "draw" and self.turn == HUMAN) and not (self.phase == "claim" and self.turn == ROBOT):
            raise NotAllowed("You can win on your own draw or on the robot's discard")
        on_draw = self.phase == "draw"
        tiles = [*names, *([] if on_draw else [self.offered()])]
        self._check_public(*names)
        before = dict(self.left)
        if on_draw:
            self._human_draws()
        result = self._score(HUMAN, tiles, on_draw)
        if not rulebook.may_win(result, self.rules):
            self.left = before
            raise NotAllowed("That isn't a complete hand" if result is None else
                             f"That hand is worth {result['faan']} faan, and the minimum is {self.rules.min_faan}")
        if extra := game.too_many([*self.table(), *names, *self._known()]):
            self._event("copies_over", private={"names": extra})
        self._won(HUMAN, tiles, on_draw, result)

    def _won(self, who, tiles, on_draw, result=None):
        result = result or self._score(who, tiles, on_draw)
        self._end({"how": "self_draw" if on_draw else "discard", "winner": who, **result})
