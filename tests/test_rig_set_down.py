"""Face-down play's set-downs (face_down_rig.Rig.set_down): the bench's rules (mahjong/return_place.py), with a look taken while the arm holds the tile up."""
import math
import types

import pytest

from mahjong import config, face_down_rig, layout, markers

EVEN = layout.load("even-hand13-fwd")["spots"]
SPOT = {s["id"]: s for s in EVEN}
ZONE = {"id": markers.ZONE_ID, "xy": [0.1994, -0.0103], "yaw_deg": 0.0}
UP = {"shoulder_pan": -8.0, "shoulder_lift": 34.2, "elbow_flex": 11.6, "wrist_flex": 96.4, "wrist_roll": -87.5}       # base_view_5


@pytest.fixture
def rig(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    args = types.SimpleNamespace(sim=True, policy=None, layout="even-hand13-fwd", hover_lower_mm=None, dagger_dataset=None)
    rig = face_down_rig.Rig(args, [ZONE, *EVEN], ["base_view_5"], sim_empty=[ZONE])
    rig.direct = True
    rig.open_session("test")
    yield rig
    rig.close()
    rig.session.close()


def pick_and_show(rig, spot_id):
    pick = rig.pick(spot_id, SPOT[spot_id])
    assert pick["holding"]
    rig.arm.go_to_pose(UP, direct=True)
    return pick


def move(rig, spot_id, dx, dy):
    tile = rig.mat.nearest(*SPOT[spot_id]["xy"])
    tile["xy"] = [SPOT[spot_id]["xy"][0] + dx, SPOT[spot_id]["xy"][1] + dy]


def rests(rig, monkeypatch):
    real, count = rig.arm.rest, []
    monkeypatch.setattr(rig.arm, "rest", lambda *a, **k: (count.append(1), real(*a, **k))[1])
    return count


def test_a_tile_goes_back_on_its_spot_turned_to_it_without_a_rest(rig, monkeypatch):
    pick, count = pick_and_show(rig, "S11"), rests(rig, monkeypatch)
    placed, _, where = rig.set_down(pick, SPOT["S11"], ask=lambda q: pytest.fail(q))
    assert where["off_spot_m"] == 0 and placed["heading_deg"] == layout.jaw_heading(SPOT["S11"]) and not count
    assert math.dist(rig.mat.nearest(*SPOT["S11"]["xy"])["xy"], SPOT["S11"]["xy"]) < 0.002


def test_a_drifted_neighbour_is_looked_at_again_from_rest_then_kept_clear_of_and_the_tile_picked_from_where_it_went(rig, monkeypatch):
    move(rig, "S13", 0.0, 0.008)         # toward S11, on the moving jaw's side
    pick, count = pick_and_show(rig, "S11"), rests(rig, monkeypatch)
    _, _, where = rig.set_down(pick, SPOT["S11"], ask=lambda q: pytest.fail(q))
    assert count and 0 < where["off_spot_m"] <= 0.015 and where["clear_m"] >= 0.0049
    went = rig.beside["S11"]
    again = rig.pick("S11", SPOT["S11"])
    assert again["picked_xy"] == went and again["hover"]["hover_xy"] == pytest.approx(went, abs=1e-3)
    assert not rig.beside               # lifted: it's nowhere beside its spot now


def test_a_neighbour_the_arm_half_hides_moves_nothing(rig, monkeypatch):
    pick, real = pick_and_show(rig, "S11"), rig.mat.detect_tiles

    def half_hidden(*a):
        tiles = real(*a)
        if not rig.arm.is_at_rest():
            for t in tiles:
                if math.dist(t["xy"], SPOT["S13"]["xy"]) < 0.005:
                    t["xy"] = (t["xy"][0], t["xy"][1] + 0.010)
        return tiles
    monkeypatch.setattr(rig.mat, "detect_tiles", half_hidden)
    _, _, where = rig.set_down(pick, SPOT["S11"])
    assert where["off_spot_m"] == 0


@pytest.mark.parametrize("someone", [True, False])
def test_with_no_room_a_person_is_asked_and_with_no_one_it_goes_where_theres_most(rig, someone):
    pick = pick_and_show(rig, "S11")
    tiles = [rig.mat.nearest(*SPOT[s]["xy"]) for s in ("S9", "S13")]
    for tile, dy in zip(tiles, (-0.012, 0.012)):
        tile["xy"] = [tile["xy"][0], tile["xy"][1] + dy]
    asked = []

    def ask(question):
        asked.append(question)
        assert rig.arm.is_at_rest() and rig.arm.holding()[0]
        for tile, dy in zip(tiles, (0.012, -0.012)):
            tile["xy"] = [tile["xy"][0], tile["xy"][1] + dy]
        return ""
    _, _, where = rig.set_down(pick, SPOT["S11"], ask=ask if someone else None)
    assert len(asked) == someone and where["blocked"] is not someone
    assert not someone or where["off_spot_m"] == 0


def test_a_neighbour_out_of_sight_counts_where_it_was_last_seen(rig, monkeypatch):
    move(rig, "S13", 0.0, 0.008)
    pick = pick_and_show(rig, "S11")         # seen from rest, before the hover
    monkeypatch.setattr(rig.mat, "detect_tiles", lambda *a: [])
    assert rig.set_down(pick, SPOT["S11"])[2]["off_spot_m"] > 0


def test_without_a_picture_the_tile_still_goes_on_its_spot(rig, monkeypatch, capsys):
    pick = pick_and_show(rig, "S11")
    monkeypatch.setattr(rig.mat, "detect_tiles", lambda *a: (_ for _ in ()).throw(RuntimeError("Frame didn't arrive")))
    placed, _, where = rig.set_down(pick, SPOT["S11"])
    assert placed and where["off_spot_m"] == 0 and "no picture" in capsys.readouterr().out
    pick, rig.desk_camera = pick_and_show(rig, "S6"), None
    assert rig.set_down(pick, SPOT["S6"])[2]["off_spot_m"] == 0
