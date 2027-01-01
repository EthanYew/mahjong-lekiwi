"""A hand against a person, with no hardware: rules.py's claims and faan, and match.py's turns, claims, misreads and secrecy."""
import json
import random
from collections import Counter

import pytest

from mahjong import game, rules
from mahjong.match import DRAWN, HUMAN, ROBOT, Match, NotAllowed

HK3 = rules.Rules("hk", min_faan=3)
ONE_SUIT = rules.Rules(tiles=("C", "H"))
SLOTS = [f"S{i}" for i in range(1, 14)]


def tiles(text):
    return text.split()


def hand(text):
    return dict(zip(SLOTS, tiles(text), strict=True))


def meld(text, concealed=False):
    names = tiles(text)
    return {"kind": rules.meld_kind(names), "tiles": names, "concealed": concealed}


NOTHING = "1C 4C 7C 2D 5D 8D 3B 6B 9B EW SW WW NW"          # nothing to claim with but chows' far ends
READY = "1C 2C 3C 4C 5C 6C 7D 8D 9D 2B 3B WD WD"            # waits on 1B and 4B


# --- game.py with melds out ---

def test_shanten_counts_the_melds_that_are_out():
    assert game.shanten(game.counts(tiles("5C"))) == 0
    assert game.shanten(game.counts(tiles("5C 5C"))) == -1
    assert game.shanten(game.counts(tiles("1C 2C 3C 9B"))) == 0
    assert game.shanten(game.counts(tiles("1C 1C 5D 5D 9B 9B EW EW RD RD"))) > 0          # no seven pairs with a meld out


def test_shanten_agrees_with_putting_the_melds_back():
    """Melds nothing else can use (honour pongs) leave the same distance, held or out."""
    rng = random.Random(3)
    for _ in range(200):
        c = Counter(rng.sample([k for k in range(27) for _ in range(4)], 10))
        ten = [c[k] for k in range(34)]
        held = [3 if k == game.INDEX["RD"] else v for k, v in enumerate(ten)]
        assert game.shanten(ten) == game._regular(held)


def test_seven_pairs_can_be_off():
    names = tiles("1C 1C 4C 4C 7C 7C 2D 2D 5D 5D 8D 8D EW EW")
    assert game.shanten(game.counts(names)) == -1
    assert game.shanten(game.counts(names), seven_pairs=False) > 0


# --- rules.py ---

def test_seven_pairs_waits_for_five_pairs():
    """Turn 4 of 20270101_194027_match: with four pairs the robot threw a third 1B."""
    held, seen = tiles("9C 9C 1D 1D 7D 8D 8D 1B 1B 2B 5B 9B WD"), tiles("NW 3D 1C 4D 6B 9D")
    thrown = {on: game.choose_discard(held, "1B", seen, **rules.Rules(five_pairs=on).shapes())[0]["tile_name"] for on in (True, False)}
    assert thrown[False] == "1B" != thrown[True]
    five = game.counts(tiles("9C 9C 1D 1D 7D 7D 8D 8D 1B 1B 2B 5B WD"))
    assert game.shanten(five, pairs_from=5) == game.shanten(five) == 1
    assert game.shanten(five, pairs_from=6) == game.shanten(five, seven_pairs=False) == 3
    m = Match(dict(zip([f"S{i}" for i in range(1, 14)], tiles("9C 9C 1D 1D 7D 7D 8D 8D 1B 1B 2B 2B WD"))), rules.HK, first=HUMAN)
    m.human_discards("8D")
    assert m.robot_offer() == {"do": "pass"}            # six pairs, one tile from winning: a pong would set it back
    assert HK3.shapes()["pairs_from"] == 0            # seven pairs is one of the few hands worth that
    old = {k: v for k, v in rules.HK.to_dict().items() if k != "five_pairs"}
    assert rules.Rules(**old) == rules.HK               # a checkpoint from before the rule


def test_claims():
    names = tiles("3C 4C 6C 7C 5C 5C 5C")
    assert rules.claims(names, "5C", rules.CHICKEN) == [("kong", ["5C"] * 3), ("pong", ["5C"] * 2), ("chow", ["3C", "4C"]),
                                                       ("chow", ["4C", "6C"]), ("chow", ["6C", "7C"])]
    assert [k for k, _ in rules.claims(names, "5C", rules.Rules("hk", chow=False))] == ["kong", "pong"]
    assert rules.claims(tiles("8C 9C 2D 3D"), "1D", rules.CHICKEN) == [("chow", ["2D", "3D"])]       # never across suits
    assert rules.claims(tiles("SW WW"), "EW", rules.CHICKEN) == []


@pytest.mark.parametrize("concealed, melds, faan, has", [
    ("1C 2C 3C 4C 5C 6C 7D 8D 9D 2B 2B 2B WD WD", [], 1, "concealed hand"),
    ("4C 5C 6C 7D 8D 9D 2B 2B 2B WD WD", ["1C 2C 3C"], 0, None),                       # a chicken hand
    ("4C 5C 6C 7D 8D 9D 2B 3B 4B 5B 5B", ["1C 2C 3C"], 1, "all chows"),
    ("4C 5C 6C 7D 8D 9D 2B 3B 4B 5B 5B", ["RD RD RD"], 1, "pong of RD"),
    ("4C 5C 6C 7D 8D 9D 2B 3B 4B 5B 5B", ["EW EW EW"], 2, "seat wind EW"),             # East's own wind in the East round
    ("4C 4C 4C 7D 7D 7D 2B 2B 2B 5B 5B", ["9C 9C 9C 9C"], 3, "all pongs"),
    ("1C 1C 1C 4C 5C 6C 7C 8C 9C NW NW", ["2C 3C 4C"], 3, "half flush"),
    ("1C 1C 1C 4C 5C 6C 7C 8C 9C 5C 5C", ["2C 3C 4C"], 7, "full flush"),
    ("WD WD WD RD RD 1C 2C 3C 4D 5D 6D", ["GD GD GD"], 5, "small three dragons"),
    ("WD WD WD RD RD RD 1C 2C 3C 4D 4D", ["GD GD GD"], 8, "big three dragons"),
    ("1C 1C 4C 4C 7C 7C 2D 2D 5D 5D 8D 8D EW EW", [], 5, "seven pairs"),
    ("1C 9C 1D 9D 1B 9B EW SW WW NW WD GD RD RD", [], 13, "thirteen orphans"),
    ("SW SW SW WW WW WW NW NW NW 1C 1C", ["EW EW EW"], 13, "big four winds"),
])
def test_faan(concealed, melds, faan, has):
    got = rules.score(tiles(concealed), [meld(m) for m in melds], rules.HK)
    assert got["faan"] == faan
    assert has is None or has in [what for what, _ in got["items"]]


def test_score_takes_the_best_split():
    got = rules.score(tiles("1C 1C 1C 2C 2C 2C 3C 3C 3C 5D 5D"), [meld("9B 9B 9B")], rules.HK)
    assert got["faan"] == 3                 # three pongs, not three chows


def test_no_score_for_what_isnt_a_hand():
    assert rules.score(tiles(NOTHING) + ["1C"], [], rules.CHICKEN) is None
    assert rules.score(tiles("5C 5C"), [meld("5C 5C 5C"), *[meld("1C 2C 3C")] * 3], rules.CHICKEN) is None      # five 5Cs


def test_a_plain_hand_needs_its_own_draw_at_one_faan():
    plain = tiles("4C 5C 6C 7D 8D 9D 2B 2B 2B WD WD"), [meld("1C 2C 3C")]
    assert not rules.may_win(rules.score(*plain, rules.HK), rules.HK)
    assert rules.may_win(rules.score(*plain, rules.HK, self_draw=True), rules.HK)
    assert rules.may_win(rules.score(*plain, rules.CHICKEN), rules.CHICKEN)


def test_suits_left_out():
    assert ONE_SUIT.wall_tiles() == 19 and len(ONE_SUIT.names()) == 16 and rules.CHICKEN.wall_tiles() == 55
    assert rules.Rules(**json.loads(json.dumps(ONE_SUIT.to_dict()))) == ONE_SUIT
    with pytest.raises(ValueError, match="at least 2"):
        rules.Rules(tiles=("C",))
    m = Match(hand("1C 2C 3C 4C 5C 6C 7C 8C 9C EW EW SW SW"), rules=ONE_SUIT)
    m.robot_drew("5D")                  # a misread: no dots in this game
    assert m.drawn is None
    m.robot_discards(DRAWN)
    with pytest.raises(NotAllowed):
        m.name_discard("5D")
    m.name_discard("RD")


def test_what_a_hidden_hand_could_claim():
    got = rules.possible_claims("2C", rules.CHICKEN, ["2C", "2C", "3C", "3C", "3C", "3C"])
    assert got == [("pong", ["2C", "2C"])]


# --- match.py ---

def test_a_turn_each():
    m = Match(hand(NOTHING))
    m.robot_drew("NW")
    m.robot_discards("S5")
    assert m.hand["S5"] == "NW" and m.offered() == "5D" and m.phase == "claim"
    m.human_passes()
    assert (m.turn, m.phase) == (HUMAN, "draw")
    m.human_discards("RD")
    assert m.robot_offer() == {"do": "pass"}
    m.robot_passes()
    assert (m.turn, m.phase) == (ROBOT, "draw")
    assert m.left == {ROBOT: 55 - 1, HUMAN: 55 - 1}


def test_a_claim_skips_the_draw_and_the_tile_takes_the_thrown_ones_slot():
    m = Match(hand("1C 2C 3C 4C 5C 6C 7D 8D 5B 5B WD WD NW"), first=HUMAN)
    m.human_discards("WD")
    offer = m.robot_offer()
    assert offer == {"do": "claim", "kind": "pong", "tiles": ["WD", "WD"], "bring": ["S11", "S12"]}
    m.robot_claims(offer["kind"], offer["tiles"])
    assert m.phase == "show" and m.discards[HUMAN] == []
    m.shown_ok()
    assert (m.turn, m.phase) == (ROBOT, "discard")
    assert m.robot_move() == {"do": "discard", "slot": "S13"}
    m.robot_discards("S13")
    assert len(m.hand) == 10 and m.left[ROBOT] == 55
    assert m.laid == {"S11": "WD", "S12": "WD", "S13": "WD"} and m.taken is None       # the tile it took is where the thrown one lay


def test_a_claim_that_was_misread_is_undone():
    m = Match(hand("1C 2C 3C 4C 5C 6C 7D 8D 5B 5B WD WD NW"), first=HUMAN)
    m.human_discards("WD")
    m.robot_claims("pong", ["WD", "WD"])
    with pytest.raises(NotAllowed):
        m.shown_wrong({"S1": "2C"})             # not one of the tiles shown
    with pytest.raises(NotAllowed):
        m.shown_wrong({"S12": "WD"})            # the name it already said
    assert m.phase == "show"
    m.shown_wrong({"S12": "RD"})
    assert m.hand["S11"] == "WD" and m.hand["S12"] == "RD" and len(m.hand) == 13
    assert m.melds[ROBOT] == [] and m.discards[HUMAN] == ["WD"]
    assert (m.turn, m.phase) == (ROBOT, "draw")
    assert m.misreads() == [{"where": "S12", "read": "WD", "name": "RD"}]


def test_robot_wins_on_a_discard():
    m = Match(hand(READY), first=HUMAN)
    m.human_discards("4B")
    assert m.robot_offer() == {"do": "win"}
    m.robot_wins()
    m.shown_ok()
    assert m.phase == "over" and m.result["winner"] == ROBOT and m.result["how"] == "discard"


def test_a_false_win_plays_on_and_a_win_by_other_names_stands():
    m = Match(hand(READY))
    m.robot_drew("4B")
    assert m.robot_move() == {"do": "win"}
    m.robot_wins()
    again = Match.from_dict(json.loads(json.dumps(m.to_dict())))
    m.shown_wrong({DRAWN: "8B"})
    assert (m.turn, m.phase, m.drawn, m.result) == (ROBOT, "discard", "8B", None)
    assert m.robot_move()["do"] == "discard"
    again.shown_wrong({DRAWN: "1B"})
    assert again.phase == "over" and len(again.silent_errors) == 1


def test_an_unread_tile_is_thrown_and_named_by_the_person():
    m = Match(hand(READY))
    m.robot_drew(None)
    assert m.robot_move() == {"do": "discard", "slot": DRAWN}
    with pytest.raises(ValueError):
        m.robot_discards("S1")
    m.robot_discards(DRAWN)
    assert m.phase == "name" and m.discards[ROBOT] == []
    m.name_discard("9B")
    assert m.offered() == "9B" and m.misreads() == []
    m.name_discard("8B")                        # the person's own slip, put right: not the robot's misread
    assert m.discards[ROBOT] == ["8B"] and m.misreads() == []


def test_a_misread_discard_counts_once_by_its_last_name():
    m = Match(hand(NOTHING))
    m.robot_drew("9C")
    m.robot_discards(DRAWN)
    m.name_discard("8C")
    m.name_discard("9C")
    assert m.misreads() == []
    m.name_discard("7B")
    assert m.misreads() == [{"where": "discard", "read": "9C", "name": "7B"}]
    m.human_claims("pong", ["7B", "7B"])        # and it's kept once the tile has left the pile
    assert m.misreads() == [{"where": "discard", "read": "9C", "name": "7B"}] and m.reads == []


def test_a_robot_discard_that_would_be_a_fifth_is_named_by_the_person():
    m = Match(hand(NOTHING), first=HUMAN)
    m.human_kongs("5D")
    m.human_discards("RD")
    m.robot_passes()
    m.robot_drew("RD")
    m.robot_discards("S5")                      # it holds a "5D": all four are out
    assert m.phase == "name"
    m.name_discard("6D")
    assert m.offered() == "6D" and m.misreads() == [{"where": "discard", "read": "5D", "name": "6D"}]


def test_an_old_wrong_name_never_blocks_the_person():
    m = Match(hand(NOTHING), first=HUMAN)
    m.human_discards("RD")
    m.robot_passes()
    m.robot_drew("9C")
    m.robot_discards(DRAWN)                     # really a 9D, and nobody noticed
    m.human_passes()
    m.human_discards("9C")
    m.robot_passes()
    m.robot_drew("RD")
    m.robot_discards(DRAWN)
    m.human_passes()
    with pytest.raises(NotAllowed, match="a discard or a meld"):
        m.human_kongs("9C")
    m.rename_discard(ROBOT, 0, "9D")
    m.discards[HUMAN][1] = "1B"
    m.human_kongs("9C")
    assert m.misreads() == [{"where": "discard", "read": "9C", "name": "9D"}]


def test_a_meld_named_wrong_never_blocks_the_thrown_tiles_name():
    m = Match(hand(NOTHING))
    m.robot_drew("4D")
    m.robot_discards(DRAWN)
    m.human_claims("chow", ["5D", "6D"])        # really 2D 3D
    m.discards[HUMAN] = ["5D"] * 2
    m.human_discards("5D")
    m.robot_passes()
    m.robot_drew("RD")
    m.robot_discards("S5")
    assert m.phase == "name"
    m.name_discard("5D")
    assert m.offered() == "5D" and m.misreads() == []
    with pytest.raises(NotAllowed):
        m.rename_meld(0, ["4D", "4D", "4D"])
    m.rename_meld(0, ["2D", "3D", "4D"])
    assert game.too_many(m.table()) == []


def test_a_misread_found_in_the_persons_meld_counts():
    m = Match(hand(NOTHING))
    m.robot_drew("4D")
    m.robot_discards(DRAWN)                     # really a 7D
    m.human_claims("chow", ["5D", "6D"])
    assert m.misreads() == []
    m.rename_meld(0, ["5D", "6D", "7D"])
    assert m.misreads() == [{"where": "discard", "read": "4D", "name": "7D"}]
    m.rename_meld(0, ["4D", "5D", "6D"])        # and the person's slip put back doesn't
    assert m.misreads() == []


def test_the_persons_word_on_a_tile_is_taken_though_its_a_fifth():
    m = Match(hand("1C 2C 3C 4C 5C 6C 7D 8D 5B 5B WD WD NW"), first=HUMAN)
    m.discards[HUMAN] = ["RD"] * 4              # one of them named wrong
    m.human_discards("WD")
    m.robot_claims("pong", ["WD", "WD"])
    m.shown_wrong({"S12": "RD"})
    assert m.hand["S12"] == "RD" and m.phase == "draw"
    m.robot_drew("9C")
    m.robot_discards(DRAWN)
    m.name_discard("RD")
    assert m.offered() == "RD" and len(m.misreads()) == 2


def test_five_already_on_the_table_dont_refuse_other_tiles():
    m = Match(hand(NOTHING), first=HUMAN)
    m.discards[HUMAN] = ["5C"] * 5
    m.human_discards("RD")
    assert m.phase == "claim"


def test_whats_declared_says_which_tile_is_where():
    m = Match(dict(hand("4C 3C 9D 9D 7D 8D 5B 5B WD WD 1B 2B NW")), first=HUMAN)
    m.human_discards("5C")
    m.robot_claims("chow", ["3C", "4C"])
    assert m.public_view()["showing"] == {"what": "chow", "names": {"S1": "4C", "S2": "3C"}, "claimed": "5C", "aside": None}


def test_a_fifth_copy_isnt_believed():
    m = Match(hand("WD WD WD WD 1C 4C 7C 2D 5D 8D 3B 6B 9B"))
    m.robot_drew("WD")
    assert m.holding and m.drawn is None


def test_robot_kongs_from_its_hand():
    m = Match(hand("WD WD WD WD 1C 2C 3C 4D 5D 6D 7B 8B NW"))
    m.robot_drew("NW")
    move = m.robot_move()
    assert move == {"do": "kong", "tile": "WD", "bring": ["S1", "S2", "S3", "S4"]}
    assert m.robot_kongs("WD") == "S1" and move["bring"] == ["S1", "S2", "S3", "S4"]
    m.shown_ok()
    assert (m.phase, m.hand["S1"], len(m.hand), m.replacement) == ("draw", "NW", 10, True)
    m.robot_drew("9B")
    m.robot_wins()
    m.shown_ok()
    assert "win on a kong's replacement" in [what for what, _ in m.result["items"]]


def test_robot_adds_to_a_pong():
    m = Match(hand("1C 2C 3C 4C 5C 6C 7D 8D 5B 5B WD WD NW"), first=HUMAN)
    m.human_discards("WD")
    m.robot_claims("pong", ["WD", "WD"])
    m.shown_ok()
    m.robot_discards("S13")
    m.human_passes()
    m.human_discards("9B")
    m.robot_passes()
    m.robot_drew("WD")
    assert m.robot_move() == {"do": "kong", "tile": "WD", "bring": [DRAWN]}
    m.robot_kongs("WD")
    m.shown_wrong({DRAWN: "RD"})
    assert m.melds[ROBOT][0]["kind"] == "pong" and m.drawn == "RD" and m.phase == "discard"


def test_human_claims_and_kongs():
    m = Match(hand(NOTHING))
    m.robot_drew("5B")
    m.robot_discards(DRAWN)
    for kind, own in (("pong", ["5B", "6B"]), ("chow", ["5B", "5B"]), ("chow", ["7B", "8B"]), ("chow", ["1F", "2F"])):
        with pytest.raises(NotAllowed):
            m.human_claims(kind, own)
    m.human_claims("pong", ["5B", "5B"])
    assert (m.turn, m.phase) == (HUMAN, "discard") and m.discards[ROBOT] == [] and m.just_claimed() == "5B"
    with pytest.raises(NotAllowed):
        m.human_kongs("9C")                     # a kong needs a drawn tile
    m.human_discards("RD")
    m.robot_passes()
    m.robot_drew("RD")
    m.robot_discards(DRAWN)
    m.human_passes()
    assert m.just_claimed() is None
    m.human_kongs("5B")                         # the fourth to a pong claimed a turn ago: the robot's RD is no claim of this turn's
    assert m.just_claimed() is None
    assert m.melds[HUMAN][0]["kind"] == "kong" and m.phase == "draw" and m.left[HUMAN] == 55 - 1
    with pytest.raises(NotAllowed):
        m.human_discards("5B")                  # a fifth


def test_a_discard_taken_for_a_kong_is_this_turns_claim_after_the_replacement_too():
    m = Match(hand(NOTHING))
    m.robot_drew("5B")
    m.robot_discards(DRAWN)
    assert m.just_claimed() is None
    m.human_claims("kong", ["5B", "5B", "5B"])
    assert m.phase == "draw" and m.just_claimed() == "5B"


def test_human_win_is_checked():
    m = Match(hand(NOTHING), rules=rules.HK)
    m.robot_drew("4B")
    m.robot_discards(DRAWN)
    with pytest.raises(NotAllowed, match="isn't a complete hand"):
        m.human_wins(tiles(NOTHING))
    m.human_wins(tiles(READY))
    assert m.result["winner"] == HUMAN and m.result["faan"] == 2 and m.phase == "over"      # concealed, all chows


def test_human_win_under_the_minimum_leaves_the_hand_as_it_was():
    m = Match(hand(NOTHING), rules=HK3, first=HUMAN)
    before = m.to_dict()
    with pytest.raises(NotAllowed, match="minimum is 3"):
        m.human_wins(tiles("1C 2C 3C 4C 5C 6C 7D 8D 9D 2B 2B 2B WD WD"))
    assert m.to_dict() == before


def test_the_wall_runs_out():
    m = Match(hand(NOTHING), wall_tiles=1)
    m.robot_drew("RD")
    m.robot_discards(DRAWN)
    m.human_passes()
    m.human_discards("RD")
    m.robot_passes()
    assert m.phase == "over" and m.result == {"how": "wall_empty", "winner": None, "wall": ROBOT}


# --- whole hands ---

def deal(rng, rule_set):
    deck = rule_set.names() * 4
    rng.shuffle(deck)
    n = rule_set.wall_tiles()
    return deck[:13], deck[13:26], {ROBOT: deck[26:26 + n], HUMAN: deck[26 + n:]}


class Table:
    """A whole hand with real tiles: the robot reads some wrong or not at all, and the person plays by the robot's own rules."""

    def __init__(self, seed, rule_set, misread=0.0, unread=0.0):
        self.rng = random.Random(seed)
        self.misread, self.unread = misread, unread
        self.names = rule_set.names()
        robot, self.mine, self.walls = deal(self.rng, rule_set)
        self.real = dict(zip(SLOTS, robot))
        self.robot_drawn = self.zone = None
        self.events = []
        read = {s: self.read(n) for s, n in self.real.items()}
        if game.too_many(read.values()):
            read = dict(self.real)
        self.m = Match(read, rules=rule_set, first=self.rng.choice([ROBOT, HUMAN]), on_event=lambda *e: self.events.append(e))

    def read(self, name):
        return self.rng.choice(self.names) if self.rng.random() < self.misread else name

    def places(self):
        return {**self.real, **({DRAWN: self.robot_drawn} if self.robot_drawn else {})}

    def check_shown(self):
        """The person compares what's turned up with what the robot said. Returns whether it was right."""
        m = self.m
        wrong = {p: self.places()[p] for p, name in m.pending["names"].items() if self.places()[p] != name}
        if wrong:
            m.shown_wrong(wrong)
        else:
            m.shown_ok()
        return not wrong

    def robot_acts(self):
        m = self.m
        if m.phase == "draw":
            self.robot_drawn = self.walls[ROBOT].pop()
            m.robot_drew(None if self.rng.random() < self.unread else self.read(self.robot_drawn))
        move = m.robot_move()
        if move["do"] == "win":
            m.robot_wins()
            self.check_shown()
        elif move["do"] == "kong":
            aside = m.robot_kongs(move["tile"])
            if self.check_shown():
                if aside != DRAWN:
                    self.real[aside] = self.robot_drawn
                self.robot_drawn = None
        else:
            slot = move["slot"]
            thrown = self.places()[slot]
            m.robot_discards(slot)
            if slot != DRAWN:
                self.real[slot] = self.robot_drawn or self.zone
            self.robot_drawn = self.zone = None
            if m.phase == "name" or m.offered() != thrown:
                m.name_discard(thrown)

    def robot_answers(self):
        m, offer = self.m, self.m.robot_offer()
        if offer["do"] == "pass":
            m.robot_passes()
        elif offer["do"] == "win":
            m.robot_wins()
            self.check_shown()
        else:
            tile = m.offered()
            m.robot_claims(offer["kind"], offer["tiles"])
            if self.check_shown() and offer["kind"] != "kong":
                self.zone = tile

    def person_acts(self):
        m = self.m
        drew = self.walls[HUMAN].pop() if m.phase == "draw" else None
        if drew:
            try:
                m.human_wins([*self.mine, drew])
            except NotAllowed:
                pass
            self.mine.append(drew)
            if m.phase == "over":
                return None
            for tile in set(self.mine):
                if self.mine.count(tile) == 4 and self.walls[HUMAN]:
                    m.human_kongs(tile)
                    self.mine = [t for t in self.mine if t != tile]
                    return None
        best, _ = game.choose_discard(self.mine, None, m.table(), m.rules.seven_pairs)
        self.mine.remove(best["tile_name"])
        m.human_discards(best["tile_name"])

    def person_answers(self):
        m = self.m
        try:
            return m.human_wins(self.mine)
        except NotAllowed:
            pass
        found = [c for c in rules.claims(self.mine, m.offered(), m.rules) if c[0] != "kong"]
        if found and self.rng.random() < 0.4:
            kind, own = self.rng.choice(found)
            m.human_claims(kind, own)
            for t in own:
                self.mine.remove(t)
        else:
            m.human_passes()

    def step(self):
        m = self.m
        if m.phase == "claim":
            (self.robot_answers if m.turn == HUMAN else self.person_answers)()
        else:
            (self.robot_acts if m.turn == ROBOT else self.person_acts)()

    def play(self, watch=lambda table: None):
        for _ in range(600):
            if self.m.phase == "over":
                return self.m.result
            self.step()
            watch(self)
        raise AssertionError("the hand never ended")

    def everything(self):
        """Every real tile, wherever it is."""
        concealed = [n for p, n in self.places().items() if p not in self.m.laid]
        return Counter([*concealed, *self.mine, *self.walls[ROBOT], *self.walls[HUMAN], *self.m.table()])


@pytest.mark.parametrize("rule_set", [rules.CHICKEN, rules.HK, HK3, rules.Rules("hk", 1, chow=False, seven_pairs=False), ONE_SUIT], ids=["chicken", "hk1", "hk3", "hk_plain", "one_suit"])
@pytest.mark.parametrize("misread, unread", [(0, 0), (0.08, 0.08)], ids=["read_right", "misread"])
def test_whole_hands(rule_set, misread, unread):
    winners = Counter()

    def watch(t):
        m = t.m
        assert set(m.hand) | set(m.laid) == set(t.real) == set(SLOTS) and not set(m.hand) & set(m.laid)     # 13 slots, always full
        assert len(m.hand) == m.concealed_count(ROBOT) + (m.phase == "discard" and m.turn == ROBOT and not m.holding)
        assert t.everything() == Counter(rule_set.names() * 4)
        assert m.left == {w: len(t.walls[w]) for w in t.walls}

    for seed in range(25):
        table = Table(seed, rule_set, misread, unread)
        result = table.play(watch)
        winners[result["winner"]] += 1
        if result["winner"]:
            assert result["faan"] >= rule_set.min_faan
        if not misread:
            assert table.m.misreads() == []
    assert winners[ROBOT] and sum(winners.values()) == 25


def test_a_checkpoint_carries_on_the_same_hand():
    table, twin = Table(4, rules.CHICKEN, 0.08, 0.08), Table(4, rules.CHICKEN, 0.08, 0.08)
    twin.play(lambda t: setattr(t, "m", Match.from_dict(json.loads(json.dumps(t.m.to_dict())))))
    table.play()
    assert twin.m.to_dict() == table.m.to_dict()


def test_nothing_public_depends_on_the_robots_concealed_tiles():
    """At every step of whole hands the robot's concealed tiles are swapped for others: the public view, the person's own steps and what
    they're told must come out the same."""
    checked = 0

    def watch(t):
        nonlocal checked
        m = t.m
        if m.phase in ("over", "show"):
            return
        state = m.to_dict()
        other = json.loads(json.dumps(state))
        spare = list((Counter(game.NAMES * 4) - Counter(m.table())).elements())
        t.rng.shuffle(spare)
        for slot in other["hand"]:
            other["hand"][slot] = spare.pop()
        if other["drawn"]:
            other["drawn"] = spare.pop()
        assert Match.from_dict(other).public_view() == m.public_view()
        steps = [lambda x: x.human_discards("RD"), lambda x: x.human_discards("5C"), lambda x: x.human_kongs("5C"), lambda x: x.human_passes(),
                 lambda x: x.human_claims("pong", [m.offered() or "5C"] * 2), lambda x: x.human_wins(t.mine), lambda x: x.name_discard("RD"), lambda x: x.rename_discard(HUMAN, 0, "RD"),
                 lambda x: x.rename_meld(0, ["5C"] * 3),
                 lambda x: x.robot_drew(x.hand["S1"] if "S1" in x.hand else None), lambda x: x.robot_passes()]
        for step in steps:
            said = []
            for s in (state, other):
                out = []
                x = Match.from_dict(s, on_event=lambda kind, public, private, out=out: out.append((kind, public)) if kind != "copies_over" else None)
                try:
                    step(x)
                except NotAllowed as e:
                    out.append(str(e))
                said.append((out, x.public_view()))
            assert said[0] == said[1]
            checked += 1

    for seed in range(6):
        Table(seed, rules.HK, 0.05, 0.05).play(watch)
    assert checked > 500
