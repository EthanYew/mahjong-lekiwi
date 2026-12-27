"""Where a held tile goes back: its layout spot, or as near it as drifted neighbours allow (mahjong/return_place.py), and the bench doing it."""
import builtins
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from mahjong import config, layout, return_place
from mahjong.session import read_events

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

EVEN = layout.load("even-hand14-fwd")["spots"]
S7 = next(s for s in EVEN if s["id"] == "S7")
OTHERS = [(s["xy"], s["yaw_deg"]) for s in EVEN if s is not S7]


def drifted(spot_id, dx, dy, turn=0.0):
    return [((s["xy"][0] + dx, s["xy"][1] + dy), s["yaw_deg"] + turn) if s["id"] == spot_id else (s["xy"], s["yaw_deg"]) for s in EVEN if s is not S7]


@pytest.mark.parametrize("name", ["hand14", "close-hand14", "even-hand14", "even-hand14-fwd", "eval_new"])
def test_on_a_mat_laid_right_every_tile_goes_back_on_its_spot(name):
    spots = layout.load(name)["spots"]
    for s in spots:
        others = [(o["xy"], o["yaw_deg"]) for o in spots if o is not s]
        got = return_place.choose(s["xy"], s["yaw_deg"], others, others)
        assert got["off_spot_m"] == 0 and got["xy"] == pytest.approx(s["xy"]) and not got["blocked"]


@pytest.mark.parametrize("spot_id, dx, dy, turn", [("S9", 0, 0.008, 0), ("S9", 0.005, 0.004, 20), ("S8", 0.013, 0, 0)])
def test_a_neighbour_in_the_way_moves_the_return_only_as_far_as_it_must(spot_id, dx, dy, turn):
    others = drifted(spot_id, dx, dy, turn)
    assert return_place.clearance(S7["xy"], S7["yaw_deg"], others)[0] < return_place.BUFFER_M
    got = return_place.choose(S7["xy"], S7["yaw_deg"], others, OTHERS)
    assert got["clear_m"] >= return_place.BUFFER_M - 1e-6 and 0 < got["off_spot_m"] <= return_place.SHIFT_MOST_M and not got["blocked"]
    # a step nearer the spot isn't clear
    back = np.array(got["xy"]) + (np.array(S7["xy"]) - got["xy"]) * 0.0015 / got["off_spot_m"]
    assert return_place.clearance(back, S7["yaw_deg"], others)[0] < return_place.BUFFER_M


def test_too_tight_for_the_whole_buffer_it_goes_midway():
    """S5 18 mm in leaves 4 mm to share."""
    got = return_place.choose(S7["xy"], S7["yaw_deg"], drifted("S5", 0, -0.018), OTHERS)
    assert not got["blocked"] and got["clear_m"] == pytest.approx(0.002, abs=0.0006)


def test_a_neighbour_that_drifted_away_moves_nothing():
    assert return_place.choose(S7["xy"], S7["yaw_deg"], drifted("S9", 0, -0.02), OTHERS)["off_spot_m"] == 0


def test_the_opening_jaw_needs_more_room_than_the_fixed_one():
    """The moving jaw is on the side away from +y."""
    def room(dy):
        return return_place.clearance([0.0, 0.0], 0.0, [((0.0, dy), 0.0)])[0]
    assert room(0.051) == pytest.approx(0.016) and room(-0.051) == pytest.approx(0.006)


def test_with_neighbours_closed_in_from_both_sides_its_blocked():
    x, y = S7["xy"]
    got = return_place.choose(S7["xy"], S7["yaw_deg"], [((x, y + 0.025), 0.0), ((x, y - 0.030), 0.0)], OTHERS)
    assert got["blocked"] and got["clear_m"] < 0


def test_a_place_the_arm_cant_reach_is_passed_over():
    others = drifted("S9", 0, 0.008)
    free = return_place.choose(S7["xy"], S7["yaw_deg"], others, OTHERS)
    got = return_place.choose(S7["xy"], S7["yaw_deg"], others, OTHERS, reachable=lambda xy: xy[0] > S7["xy"][0] + 0.004)
    assert got["xy"][0] > S7["xy"][0] + 0.004 >= free["xy"][0] and got["clear_m"] >= return_place.BUFFER_M - 1e-6
    assert return_place.choose(S7["xy"], S7["yaw_deg"], others, OTHERS, reachable=lambda xy: False)["xy"] == free["xy"]


def test_a_roomy_place_beside_one_out_of_reach_is_still_found():
    others = drifted("S9", 0, 0.008)
    free = np.array(return_place.choose(S7["xy"], S7["yaw_deg"], others, OTHERS)["xy"])
    only = free + [0.0, return_place.STEP_M]        # within REACH_STEP_M of the first one tried
    got = return_place.choose(S7["xy"], S7["yaw_deg"], others, OTHERS, reachable=lambda xy: math.dist(xy, only) < 1e-6)
    assert got["xy"] == pytest.approx(only) and got["clear_m"] >= return_place.BUFFER_M - 1e-6


def test_out_of_reach_everywhere_is_found_out_in_a_few_tries():
    tried = []
    return_place.choose(S7["xy"], S7["yaw_deg"], drifted("S9", 0, 0.008), OTHERS, reachable=lambda xy: tried.append(xy))
    assert len(tried) < 250


def test_a_spot_the_scan_missed_counts_as_taken_and_a_vacated_one_doesnt():
    tiles = [{"tile_name": "7D", "xy": s["xy"]} for s in EVEN if s["id"] not in ("S7", "S8", "S9")]
    last = {"S8": [0.105, -0.010]}
    s9 = next(s["xy"] for s in EVEN if s["id"] == "S9")
    got = return_place.near(tiles, S7, EVEN, last, vacated=[s9])
    assert [n["xy"] for n in got if not n["seen"]] == [[0.105, -0.010]]
    assert not any(math.dist(n["xy"], s9) < 0.01 for n in got)


# --- on the bench ---

ROW = [{"id": "A", "xy": [0.20, 0.02], "yaw_deg": 0.0}, {"id": "B", "xy": [0.20, -0.031], "yaw_deg": 0.0}]


def row_bench(tmp_path, monkeypatch, a=(0, 0), b=(0, 0), argv=()):
    """Two tiles in a row, each laid off its spot by so much (m); trials at A only."""
    import bench
    monkeypatch.setattr(config, "SESSIONS", tmp_path / "sessions")
    monkeypatch.setattr(config, "LAYOUTS", tmp_path / "layouts.json")
    monkeypatch.setattr(config, "LAYOUT_IMAGES", tmp_path / "layouts", raising=False)
    layout.save("row", ROW)
    out = bench.Bench(bench.parse_args(["--sim", "--trials", "1", "--layout", "row", "--spots", "A", *argv]))
    out.realsense.tiles = [{"tile_name": n, "xy": [s["xy"][0] + d[0], s["xy"][1] + d[1]]} for n, s, d in zip(("8D", "3B"), ROW, (a, b), strict=True)]
    out.arm.rest()
    return out


def returns(b, n=1):
    try:
        b.trials(n)
    finally:
        b.close()
    events = read_events(b.session.dir)
    return [e for e in events if e["type"] == "return"], [e for e in events if e["type"] == "return_landed"]


def test_a_tile_laid_off_its_spot_goes_back_on_it(tmp_path, monkeypatch):
    b = row_bench(tmp_path, monkeypatch, a=(0.012, 0.010))
    (first, second), landed = returns(b, 2)
    assert first["home_xy"] == second["home_xy"] == ROW[0]["xy"] and first["off_spot_m"] == 0
    assert all(e["error_m"] < 0.001 for e in landed)
    tile = next(t for t in b.realsense.tiles if t["tile_name"] == "8D")
    assert math.dist(tile["xy"], ROW[0]["xy"]) < 0.001


def test_a_drifted_neighbour_keeps_the_return_clear_of_it(tmp_path, monkeypatch):
    b = row_bench(tmp_path, monkeypatch, b=(0, 0.007))
    (ret,), (landed,) = returns(b)
    assert ret["home_xy"][1] > ROW[0]["xy"][1] and ret["off_spot_m"] == pytest.approx(0.006, abs=0.0015)
    assert ret["clear_m"] >= return_place.BUFFER_M - 1e-6 and landed["error_m"] < 0.001
    assert b.homes.get("A") == ret["home_xy"]           # where the next look for it goes


def test_with_no_room_a_person_makes_some_before_the_tile_comes_down(tmp_path, monkeypatch):
    b = row_bench(tmp_path, monkeypatch, b=(0, 0.007))
    blocker, asked = {"tile_name": "5C", "xy": [0.20, 0.048]}, []
    after = b.policy.run

    def run(*args, **kwargs):           # it slid in while the tile was being picked
        out = after(*args, **kwargs)
        b.realsense.tiles.append(blocker)
        return out
    b.policy.run = run

    def person(prompt):
        asked.append(prompt)
        if "No room for 8D at A" in prompt:
            b.realsense.tiles.remove(blocker)
        return ""
    monkeypatch.setattr(builtins, "input", person)
    (ret,), _ = returns(b)
    assert sum("No room" in p for p in asked) == 1 and not ret["blocked"] and ret["clear_m"] >= return_place.BUFFER_M - 1e-6


def test_with_no_room_and_no_one_here_it_goes_where_theres_most(tmp_path, monkeypatch):
    b = row_bench(tmp_path, monkeypatch, b=(0, 0.007), argv=["--unattended"])
    held = {"tile_name": "8D", "detection_xy": ROW[0]["xy"], "home_xy": ROW[0]["xy"], "spot": "A", "attempt_dir": "x", "heading_deg": 5.0,
            "grasp_xy": ROW[0]["xy"], "approach_offset_m": 0.045}
    try:
        b.realsense.tiles = [{"tile_name": "5C", "xy": [0.20, 0.048]}, {"tile_name": "3B", "xy": [0.20, -0.015]}]
        b.scan("choose")
        monkeypatch.setattr(builtins, "input", lambda *_: pytest.fail("no one is here"))
        xy, why = b.place_for(held)
    finally:
        b.close()
    assert why["blocked"] and math.dist(xy, ROW[0]["xy"]) <= return_place.SHIFT_MOST_M + 1e-9


def carried_to_a(b, tiles):
    """place_for a tile just picked up at a zone, with no scan since: the last one shows it there, and `tiles`."""
    zone = [0.20, 0.15]
    b.realsense.tiles = [{"tile_name": "7D", "xy": zone}, *tiles]
    b.scan("choose")
    b.chosen_scan = b.scan_n
    b.realsense.tiles = tiles
    return b.place_for({"tile_name": "7D", "detection_xy": zone, "home_xy": ROW[0]["xy"], "spot": "A", "attempt_dir": "x", "heading_deg": 5.0,
                        "grasp_xy": zone, "approach_offset_m": 0.045})


def test_a_tile_carried_to_an_empty_spot_goes_on_it_and_one_left_there_is_asked_about(tmp_path, monkeypatch):
    b = row_bench(tmp_path, monkeypatch)
    monkeypatch.setattr(builtins, "input", lambda *_: pytest.fail("the spot is empty"))
    neighbour, left, asked = {"tile_name": "3B", "xy": ROW[1]["xy"]}, {"tile_name": "8D", "xy": ROW[0]["xy"]}, []

    def person(prompt):
        asked.append(prompt)
        b.realsense.tiles.remove(left)
        return ""
    try:
        xy, why = carried_to_a(b, [neighbour])
        assert xy == pytest.approx(ROW[0]["xy"]) and not why["blocked"] and len(why["neighbours"]) == 1
        monkeypatch.setattr(builtins, "input", person)
        scans = b.scan_n
        xy, why = carried_to_a(b, [neighbour, left])        # its discard failed, and no one took it away
    finally:
        b.close()
    assert len(asked) == 1 and xy == pytest.approx(ROW[0]["xy"]) and not why["blocked"]
    labels = [e["label"] for e in read_events(b.session.dir) if e["type"] == "detections"][scans:]
    assert labels == ["choose", "after_pickup", "after_reset"]      # the mat as the pickup left it, before anyone touched it


def test_a_voided_hold_isnt_in_its_own_way(tmp_path, monkeypatch):
    """The arm stopped answering in the pickup, so the tile goes back with no scan since it was chosen."""
    b = row_bench(tmp_path, monkeypatch)
    run, calls = b.policy.run, []

    def lost_once(*args, **kwargs):
        calls.append(1)
        out = run(*args, **kwargs)
        b.arm.recoveries += len(calls) == 1
        return out
    b.policy.run = lost_once
    monkeypatch.setattr(builtins, "input", lambda prompt="": pytest.fail(prompt) if "No room" in prompt else "")
    got, _ = returns(b)
    assert len(got) == 2 and all(r["off_spot_m"] == 0 for r in got)


def test_a_place_is_only_remembered_once_the_tile_is_down(tmp_path, monkeypatch):
    b = row_bench(tmp_path, monkeypatch, b=(0, 0.007))
    monkeypatch.setattr(b.arm, "place", lambda *args, **kwargs: None)
    got, _ = returns(b)
    assert not got and b.held and b.homes.get("A") is None


def test_a_back_no_scan_sees_is_picked_from_beside_its_spot_until_a_person_moves_tiles(tmp_path, monkeypatch):
    b = row_bench(tmp_path, monkeypatch, b=(0, 0.007))
    try:
        b.args.face_down, b.sees_backs = True, False
        assert b.pickup(ask=False, spot=ROW[0]) and b.held["saved_position"]
        b.return_tile()
        aimed = b.choose_saved(ROW[0])["xy"]
        assert aimed == b.homes.get("A") and aimed != ROW[0]["xy"]
        b.squared([0.20, -0.20])                # tiles somewhere else on the mat: this one is still where it was left
        assert b.choose_saved(ROW[0])["xy"] == aimed
        b.squared(ROW[1]["xy"])
        assert b.choose_saved(ROW[0])["xy"] == ROW[0]["xy"]
    finally:
        b.close()
