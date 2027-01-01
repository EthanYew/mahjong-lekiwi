"""The plan for sorting tiles laid roughly (mahjong/sort_hand.py), with no arm. tests/test_match_arm.py has the arm's side."""
import math
import types

import numpy as np
import pytest

from mahjong import config, layout, sort_hand

SPOTS = layout.load("even-hand13-fwd")["spots"]
AT = {s["id"]: s for s in SPOTS}
ZONE = next({**s, "id": "zone"} for s in layout.load("even-hand14-fwd")["spots"] if s["id"] == "S7")


def tile(n, xy, yaw=2.7, **known):
    return sort_hand.new_tile(n, xy, yaw_deg=yaw, **known)


def play_out(tiles, land):
    """Every move the plan makes, each tile landing where `land(xy)` says."""
    moves = []
    while len(moves) < sort_hand.MOVES and (move := sort_hand.next_move(tiles, SPOTS, ZONE)):
        t, to = move
        moves.append((t["id"], to["id"]))
        place = sort_hand.room_at(to, SPOTS, sort_hand.around(tiles, t), sort_hand.SHIFT_LAST_M)
        t.update(xy=land(place["xy"]), yaw_deg=to["yaw_deg"])
        if to is ZONE:
            t["parked"] = True
        else:
            t.update(straightened=t["slot"] is not None, slot=to["id"])
    return moves


@pytest.mark.parametrize("seed", range(4))
def test_rough_tiles_all_find_a_slot(seed):
    rng = np.random.default_rng(seed)
    tiles = [tile(n, xy, yaw) for n, (xy, yaw) in enumerate(sort_hand.scatter(rng, 13))]
    moves = play_out(tiles, lambda xy: [xy[0] + rng.normal(0, 0.003), xy[1] + rng.normal(0, 0.003)])
    placed = [t["slot"] for t in tiles if t["slot"]]
    assert len(placed) >= 12 and len(set(placed)) == len(placed) and len(moves) < 20


def test_tiles_already_near_their_slots_stay_with_them():
    tiles = [tile(n, [s["xy"][0] + 0.004, s["xy"][1] - 0.004]) for n, s in enumerate(SPOTS)]
    want = {t["id"]: s["id"] for t, s in zip(tiles, SPOTS, strict=True)}
    assert dict(play_out(tiles, list)) == want


def test_a_tile_that_landed_badly_is_set_straight_once_and_first():
    stray = tile(1, [AT["S5"]["xy"][0], AT["S5"]["xy"][1] + 0.014], slot="S5")
    tiles = [stray, tile(2, [0.20, 0.10])]
    assert sort_hand.next_move(tiles, SPOTS, ZONE) == (stray, AT["S5"])
    stray["straightened"] = True
    assert sort_hand.next_move(tiles, SPOTS, ZONE)[0] is tiles[1]


def test_a_tile_in_every_others_way_waits_on_the_drop_zone():
    """One slot left, and the tile lying across it can't go straight there: the corner of another is in its place."""
    free = AT["S1"]
    tiles = [tile(n, s["xy"], slot=s["id"]) for n, s in enumerate(SPOTS) if s["id"] not in ("S1", "S3")]
    a = tile(20, [(free["xy"][0] + AT["S3"]["xy"][0]) / 2, (free["xy"][1] + AT["S3"]["xy"][1]) / 2])       # across both
    b = tile(21, [0.215, 0.05])
    tiles += [a, b]
    play_out(tiles, list)
    assert {a["slot"], b["slot"]} == {"S1", "S3"}


def test_no_jaws_onto_a_neighbour():
    a, b = tile(1, [0.20, 0.0]), tile(2, [0.20, 0.028])
    assert not sort_hand.can_pick(a, [a, b]) and not sort_hand.can_pick(b, [a, b])
    assert sort_hand.can_pick(a, [a, tile(3, [0.20, 0.06])])
    assert not sort_hand.can_pick(tile(4, [0.1, 0.1], yaw=None), [])


def test_a_missed_tile_stays_and_a_moved_one_is_followed():
    a, b, c = tile(1, [0.1, 0.0], slot="S8"), tile(2, [0.2, 0.0]), tile(3, [0.2, 0.1])
    assert sort_hand.follow([a, b, c], [[0.1, 0.001], [0.2, 0.101]]) == ([], [])
    assert b["xy"] == [0.2, 0.0] and a["slot"] == "S8" and a["yaw_deg"] == 2.7
    assert sort_hand.follow([a, b, c], [[0.1, 0.001], [0.2, 0.101], [0.2, 0.05]]) == ([], [])
    assert b["xy"] == [0.2, 0.05] and b["yaw_deg"] is None


def test_a_slots_tile_that_may_have_moved_loses_its_name():
    a, b = tile(1, [0.1, 0.0], slot="S8", guess={"name": "5C"}), tile(2, [0.2, 0.0])
    new, lost = sort_hand.follow([a, b], [[0.15, 0.05], [0.2, 0.0]])
    assert new == [] and lost == [a] and a["slot"] is None and a["guess"] is None and math.dist(a["xy"], [0.15, 0.05]) < 1e-9
    assert sort_hand.follow([a, b], [[0.15, 0.05], [0.2, 0.0], [0.1, 0.1]]) == ([[0.1, 0.1]], [])       # one too many


def test_only_a_tile_that_was_seen_has_landed():
    a, b = tile(1, [0.1, 0.0], slot="S8"), tile(2, [0.2, 0.0])
    sort_hand.follow([a, b], [[0.2, 0.0]])
    assert b["seen"] and not a["seen"]
    sort_hand.follow([a, b], [[0.2, 0.0], [0.11, 0.0]])
    assert a["seen"] and a["slot"] == "S8"


@pytest.mark.parametrize("slot, stuck", [("S5", True), (None, False)])
def test_a_refused_tile_waits_for_room_only_while_its_loose(slot, stuck):
    """One on a slot would be gone for at every look, up to MOVES: each takes it to lie straight again."""
    def refused(step, spot, *args, **kwargs):
        spot["loose"]["yaw_deg"] = 40.0         # what aim read, and wouldn't go for
    player = types.SimpleNamespace(pick=refused, quitting=False, slots=list(AT), spot_of=AT, zone_spot=ZONE)
    sort = sort_hand.HandSort(player, None)
    sort.tiles = [tile(1, [AT["S5"]["xy"][0], AT["S5"]["xy"][1] + 0.014], slot=slot)]
    assert sort.move(sort.tiles[0], AT["S5"])
    assert sort.tiles[0]["stuck"] is stuck and sort.held is None


def test_a_tile_shown_but_not_on_a_slot_loses_its_photos_when_it_may_be_another():
    """Parked and missed by the scan, while a loose one was pushed next to it: picked up again it would be named by the other's photos."""
    parked, loose = tile(1, ZONE["xy"], photos=([], [])), tile(2, [ZONE["xy"][0], ZONE["xy"][1] + 0.07])
    sort_hand.follow([parked, loose], [[ZONE["xy"][0], ZONE["xy"][1] + 0.03]])
    assert parked["photos"] is None


def test_what_a_person_says_is_no_tile_stays_where_it_is(monkeypatch):
    """A tile the first looks missed turns up in the same scan: it's a tile to sort, not the thing that isn't one."""
    layout_tiles = [{"tile_name": "5B", "xy": [0.10, 0.0]}, {"tile_name": config.BACK, "xy": [0.18, 0.0]}]
    asked = []
    player = types.SimpleNamespace(slots=list(AT), spot_of=AT, zone_spot=ZONE, look_over=lambda: None, ask=lambda q: asked.append(q) or "g", answered=lambda *a: None)
    sort = sort_hand.HandSort(player, lambda: layout_tiles)
    monkeypatch.setattr(sort, "read_turns", lambda: None)
    assert sort.look() and sort.look() and len(asked) == 1
    assert [(t["extra"], t["xy"]) for t in sort.tiles] == [(True, [0.10, 0.0]), (False, [0.18, 0.0])]


def test_a_thing_that_isnt_a_tile_is_never_taken_for_one_that_moved():
    """The detector sees it now and then. Missed, it stayed kept clear of, and the back that turned up is a tile."""
    thing, t = tile(1, [0.10, 0.0], extra=True), tile(2, [0.18, 0.0])
    new, _ = sort_hand.follow([thing, t], [[0.18, 0.0], [0.12, 0.05]])
    assert new == [[0.12, 0.05]] and thing["xy"] == [0.10, 0.0]


def sorter(monkeypatch, scans, answers):
    """A HandSort whose camera gives `scans` in turn (then the last one for good) and whose person gives `answers`."""
    scans, answers, asked = list(scans), list(answers), []
    player = types.SimpleNamespace(slots=list(AT), spot_of=AT, zone_spot=ZONE, look_over=lambda: None, ask=lambda q: asked.append(q) or answers.pop(0),
                                   answered=lambda *a: None, broke=lambda *a: None, rig=types.SimpleNamespace(session=types.SimpleNamespace(event=lambda *a, **k: None), where={}, beside={}))
    sort = sort_hand.HandSort(player, lambda: [{"tile_name": n, "xy": xy} for n, xy in (scans.pop(0) if len(scans) > 1 else scans[0])])
    monkeypatch.setattr(sort, "read_turns", lambda: None)
    return sort, asked


def set_down_at(slot, **known):
    return tile(1, AT[slot]["xy"], slot=slot, seen=False, photos=([], []), carried_m=0.0, **known)


def test_a_back_one_scan_misses_is_looked_for_again(monkeypatch):
    """Where it landed comes from the camera, not from where it was sent."""
    x, y = AT["S3"]["xy"]
    sort, asked = sorter(monkeypatch, [[], [(config.BACK, [x, y + 0.012])]], [])
    sort.tiles = [set_down_at("S3")]
    assert sort.look() and not asked and sort.tiles[0]["xy"] == [x, y + 0.012] and sort.tiles[0]["landed"] == pytest.approx(0.012)


@pytest.mark.parametrize("answer, slot", [("", None), ("g", "S3")])
def test_a_landing_no_scan_sees_is_asked_about_once(monkeypatch, answer, slot):
    sort, asked = sorter(monkeypatch, [[]], [answer])
    sort.tiles = [set_down_at("S3")]
    assert sort.look() and sort.look() and len(asked) == 1
    assert sort.tiles[0]["slot"] == slot and (sort.tiles[0]["photos"] is None) == (slot is None)


def test_the_last_move_is_looked_at_too(monkeypatch):
    """It fell, and there were no moves left to notice it by."""
    sort, asked = sorter(monkeypatch, [[]], [""])
    sort.tiles = [set_down_at("S3")]
    monkeypatch.setattr(sort_hand, "MOVES", 0)
    seen, empty = sort.run()
    assert len(asked) == 1 and not seen and "S3" in empty


def test_what_isnt_a_tile_doesnt_stop_the_sort_from_starting(monkeypatch):
    sort, _ = sorter(monkeypatch, [[("5B", [0.10, 0.0])]], [])
    assert "face up" in sort.find()
    sort.not_tiles += sort.up
    assert "face up" not in sort.find() and not sort.up


def test_a_tile_called_no_tile_by_mistake_counts_once_its_turned(monkeypatch):
    """The button covers everything face up at once: a mark on the mat, and a tile."""
    mark, xy = ("5B", [0.10, 0.0]), [0.18, 0.0]
    sort, _ = sorter(monkeypatch, [*[[mark, ("7D", xy)]] * sort_hand.LOOKS, [mark, (config.BACK, xy)]], [])
    sort.find()
    sort.not_tiles += sort.up
    sort.find()
    assert [t["xy"] for t in sort.tiles] == [xy] and sort.not_tiles == [mark[1]] and not sort.up


def test_a_persons_word_lasts_until_the_tile_is_seen(monkeypatch):
    """Seen later and then gone, its slot is empty, whatever was said of it before."""
    seen = [(config.BACK, AT["S3"]["xy"])]
    sort, asked = sorter(monkeypatch, [*[[]] * sort_hand.LOOKS, seen, []], ["g"])
    sort.tiles = [set_down_at("S3")]
    monkeypatch.setattr(sort_hand, "MOVES", 0)
    assert sort.look() and len(asked) == 1 and sort.tiles[0]["seen"]
    sort.look()
    got, empty = sort.run()
    assert not got and "S3" in empty


def test_a_tile_a_person_says_is_there_isnt_taken_for_one_that_turned_up(monkeypatch):
    """It would have left its slot for the stray's place, and the next tile gone down on it."""
    stray = [AT["S3"]["xy"][0], AT["S3"]["xy"][1] + 0.05]
    sort, asked = sorter(monkeypatch, [[(config.BACK, stray)]], ["g"])
    sort.spots = sort.spots[:1]
    sort.tiles = [set_down_at("S3", sure=True)]
    assert sort.look() and ["a tile more" in q for q in asked] == [True]
    assert sort.tiles[0]["slot"] == "S3" and sort.tiles[0]["xy"] == list(AT["S3"]["xy"]) and sort.tiles[0]["photos"] is not None
