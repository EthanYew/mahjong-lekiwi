"""The rules of a hand against a person (mahjong/match.py): the rule sets the startup menu offers, which claims a discard
allows, and whether a hand wins and for how many faan (Hong Kong's points). No hardware here.

Two rule sets: "chicken" (any complete hand wins) and "hk" (a win needs `min_faan`; chow and seven pairs can be turned
off). No flowers in either. Whole suits, or the honours, can be left out of either (`tiles`): fewer tiles, a shorter hand. With two players each sits next to the other, so both may chow. Robbing a kong isn't played.

House rules differ, so what counts here is written out in LIMITS and `score`. Not scored: nine gates and four concealed
pongs (each still scores as the flush or all pongs it is, which clears a minimum of 3).

A meld is {"kind": "chow" / "pong" / "kong", "tiles": [names], "concealed": bool}; only a kong can be concealed.
"""
from collections import Counter
from dataclasses import asdict, dataclass

from mahjong import game

WINDS = ["EW", "SW", "WW", "NW"]
DRAGONS = ["WD", "GD", "RD"]
LIMIT = 13              # the most a hand is worth
LIMITS = {"thirteen orphans": 13, "big four winds": 13, "all honours": 10, "all terminals": 10}


GROUPS = {"C": "characters", "D": "dots", "B": "bamboo", "H": "honours"}
PAIRS_FROM = 5          # the robot's five-pairs rule: it goes for seven pairs only holding this many. That hand can't claim, so it's slower than four sets as far from
                        # ready: with four pairs it threw a third 1B (20270101_194027_match, turn 4), 33% wins to 43-44% for keeping it, 3000 simulated hands each.
                        # Over whole hands at 1 faan 51.5% wins to 50.2% without the rule (18000 each, against the robot's own play; standard error 0.4)
PAIRS_BELOW_FAAN = 3    # the rule is off from this minimum on, where few claims can be made anyway and seven pairs has the 4 faan: 41.9% wins with it to 44.7% (5000 each, standard error 0.7).
                        # At 2 faan it makes no difference (51.0 to 50.7), for a chicken hand 52.5 to 50.2
LEAST_GROUPS = 2        # one suit is 36 tiles: 5 each to draw once both hands are dealt


def group(name):
    return name[1] if name[0].isdigit() else "H"


@dataclass(frozen=True)
class Rules:
    name: str = "chicken"
    min_faan: int = 0
    chow: bool = True
    seven_pairs: bool = True
    five_pairs: bool = True             # not a rule of the game but of the robot's own play (PAIRS_FROM)
    tiles: tuple = tuple(GROUPS)        # which of GROUPS are played with

    def __post_init__(self):
        object.__setattr__(self, "tiles", tuple(g for g in GROUPS if g in self.tiles))      # a list, back from JSON
        if len(self.tiles) < LEAST_GROUPS:
            raise ValueError(f"play with at least {LEAST_GROUPS} of {', '.join(GROUPS.values())}")
        if self.name not in ("chicken", "hk"):
            raise ValueError(f"no rule set called {self.name!r}")
        if not 0 <= self.min_faan <= LIMIT:
            raise ValueError(f"a minimum of {self.min_faan} faan: 0 to {LIMIT}")

    def to_dict(self):
        return {**asdict(self), "tiles": list(self.tiles)}

    def names(self):
        """The tiles played with."""
        return [n for n in game.NAMES if group(n) in self.tiles]

    def shapes(self):
        """Which special hands the robot goes for, as game.py's options."""
        return {"seven_pairs": self.seven_pairs, "pairs_from": PAIRS_FROM if self.five_pairs and self.min_faan < PAIRS_BELOW_FAAN else 0, "orphans": len(self.tiles) == len(GROUPS)}

    def wall_tiles(self):
        """Tiles in each player's wall once both hands are dealt."""
        return (len(self.names()) * game.COPIES - 2 * game.HAND_SIZE) // 2


CHICKEN = Rules()
HK = Rules("hk", min_faan=1)
PRESETS = {"chicken": CHICKEN, "hk": HK}


def is_chow(tiles):
    """Three tiles in a row of one suit."""
    k = sorted(game.INDEX[t] for t in tiles)
    return len(k) == 3 and k[2] < 27 and k[0] // 9 == k[2] // 9 and k[1] == k[0] + 1 and k[2] == k[0] + 2


def meld_kind(tiles):
    """"chow", "pong" or "kong", or None if the tiles aren't a meld."""
    if not all(game.is_playable(t) for t in tiles):
        return None
    if len(set(tiles)) == 1 and len(tiles) in (3, 4):
        return "pong" if len(tiles) == 3 else "kong"
    return "chow" if len(tiles) == 3 and is_chow(tiles) else None


def claims(names, discard, rules):
    """The melds a hand of `names` could claim `discard` for: [(kind, the hand's own tiles for it)]. Winning is `score`'s."""
    have = Counter(names)
    out = []
    if have[discard] >= 3:
        out.append(("kong", [discard] * 3))
    if have[discard] >= 2:
        out.append(("pong", [discard] * 2))
    k = game.INDEX[discard]
    if rules.chow and k < 27:
        for low in range(k - 2, k + 1):
            run = range(low, low + 3)
            if low < 0 or low // 9 != k // 9 or run[-1] // 9 != k // 9:
                continue
            own = [game.NAMES[i] for i in run if i != k]
            if all(have[t] for t in own):
                out.append(("chow", own))
    return out


def possible_claims(discard, rules, seen):
    """`claims` for a hand nobody can see: all that the tiles not in `seen` (those in public view, the discard included) allow."""
    left = Counter(rules.names() * game.COPIES) - Counter(seen)
    return claims(list(left.elements()), discard, rules)


def splits(names):
    """Every way concealed tiles make sets and one pair: [[tiles], ...] with the pair last."""
    c = game.counts(names)

    def sets(start=0):
        k = next((i for i in range(start, 34) if c[i]), None)
        if k is None:
            yield []
            return
        shapes = [(k, k, k)] if c[k] >= 3 else []
        if k < 27 and k % 9 <= 6 and c[k + 1] and c[k + 2]:
            shapes.append((k, k + 1, k + 2))
        for shape in shapes:
            for i in shape:
                c[i] -= 1
            for rest in sets(k):
                yield [[game.NAMES[i] for i in shape]] + rest
            for i in shape:
                c[i] += 1

    out = []
    for p in range(34):
        if c[p] >= 2:
            c[p] -= 2
            out += [found + [[game.NAMES[p]] * 2] for found in sets()]
            c[p] += 2
    return out


def value_pongs(melds, seat, round_wind):
    """[(what, faan)] for the pongs and kongs worth something by themselves: dragons, and the seat's and the round's winds."""
    out = []
    for meld in melds:
        tile = meld["tiles"][0]
        if meld["kind"] == "chow":
            continue
        if tile in DRAGONS:
            out.append((f"pong of {tile}", 1))
        if tile == seat:
            out.append((f"seat wind {tile}", 1))
        if tile == round_wind:
            out.append((f"round wind {tile}", 1))
    return out


def _flush(names):
    suits = {game.INDEX[t] // 9 for t in names if game.INDEX[t] < 27}
    honours = any(game.INDEX[t] >= 27 for t in names)
    if len(suits) != 1:
        return []
    return [("half flush", 3)] if honours else [("full flush", 7)]


def _shape(groups, seat, round_wind):
    """[(what, faan)] for four melds and a pair."""
    *melds, pair = groups
    names = [t for g in groups for t in g["tiles"]]
    pongs = [g["tiles"][0] for g in melds if g["kind"] != "chow"]
    head = pair["tiles"][0]
    ends = {game.NAMES[k] for k in game.TERMINALS}
    honours = set(game.HONORS)
    if sum(t in WINDS for t in pongs) == 4:
        return [("big four winds", LIMITS["big four winds"])]
    if set(names) <= honours:
        return [("all honours", LIMITS["all honours"])]
    if len(pongs) == 4 and set(names) <= ends - honours:
        return [("all terminals", LIMITS["all terminals"])]
    out = value_pongs(melds, seat, round_wind)
    dragons = sum(t in DRAGONS for t in pongs)
    if dragons == 3:
        out.append(("big three dragons", 5))            # 8 with the three pongs
    elif dragons == 2 and head in DRAGONS:
        out.append(("small three dragons", 3))          # 5 with the two
    if sum(t in WINDS for t in pongs) == 3 and head in WINDS:
        out.append(("small four winds", 6))
    if len(pongs) == 4:
        out.append(("all pongs", 3))
        if set(names) <= ends:
            out.append(("mixed terminals", 1))
    elif not pongs:
        out.append(("all chows", 1))
    return out + _flush(names)


def score(concealed, melds, rules, seat="EW", round_wind="EW", self_draw=False, replacement=False, last_tile=False):
    """What a finished hand is worth, at its best split: {"faan", "items": [[what, faan], ...], "groups": [[tiles], ...]}, or
    None if it isn't complete. `concealed`: the tiles not in `melds`, the winning one included. Whether it may be declared
    is `may_win`: a complete hand under the minimum gets its score here."""
    if len(concealed) != game.HAND_SIZE + 1 - 3 * len(melds) or not all(game.is_playable(t) for t in concealed):
        return None
    if game.too_many([*concealed, *(t for m in melds for t in m["tiles"])]):
        return None
    how = []
    if self_draw:
        how.append(("self-draw", 1))
    if replacement:
        how.append(("win on a kong's replacement", 1))
    if last_tile:
        how.append(("last tile of the wall", 1))
    if all(m["concealed"] for m in melds):
        how.append(("concealed hand", 1))
    found = []
    for split in splits(concealed):
        groups = [*melds, *({"kind": meld_kind(g) or "pair", "tiles": g, "concealed": True} for g in split)]
        found.append((_shape(groups, seat, round_wind), [g["tiles"] for g in groups]))
    if not melds:
        c = game.counts(concealed)
        if rules.seven_pairs and all(v in (0, 2) for v in c):
            pairs = [[game.NAMES[k]] * 2 for k in range(34) if c[k]]
            items = [("all honours", LIMITS["all honours"])] if set(concealed) <= set(game.HONORS) else [("seven pairs", 4), *_flush(concealed)]
            found.append((items, pairs))
        if all(c[k] for k in game.TERMINALS) and sum(c[k] for k in game.TERMINALS) == game.HAND_SIZE + 1:
            found.append(([("thirteen orphans", LIMITS["thirteen orphans"])], [sorted(concealed, key=game.INDEX.get)]))
    if not found:
        return None
    items, groups = max(found, key=lambda f: sum(n for _, n in f[0]))
    if len(items) != 1 or items[0][0] not in LIMITS:        # a limit hand is worth what it's worth, however it was won
        items = items + how
    return {"faan": min(LIMIT, sum(n for _, n in items)), "items": [list(i) for i in items], "groups": groups}


def may_win(result, rules):
    """Whether a hand scored by `score` may be declared."""
    return result is not None and result["faan"] >= rules.min_faan


def secured(melds, seat="EW", round_wind="EW"):
    """The faan a hand with `melds` is sure of if it draws its own winning tile, whatever the rest turns into."""
    concealed = all(m["concealed"] for m in melds)
    return 1 + concealed + sum(n for _, n in value_pongs(melds, seat, round_wind))
