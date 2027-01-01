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


def test_straightening_one_neighbour_keeps_where_another_was_left(rig):
    """The tile left beside S9 is still there, and is picked from there, after a person only moved S13's."""
    move(rig, "S9", 0.0, 0.006)
    rig.beside["S9"] = list(rig.mat.nearest(*SPOT["S9"]["xy"])["xy"])
    move(rig, "S13", 0.0, 0.0)
    pick = pick_and_show(rig, "S11")
    rig.mat.tiles.append({"tile_name": "5C", "xy": list(SPOT["S11"]["xy"])})          # another on its spot: no room
    rig.set_down(pick, SPOT["S11"], ask=lambda q: rig.mat.tiles.pop() and "")
    assert rig.beside["S9"] == pytest.approx([SPOT["S9"]["xy"][0], SPOT["S9"]["xy"][1] + 0.006])


def test_a_look_past_the_arm_never_replaces_one_from_rest(rig):
    pick_and_show(rig, "S11")
    before = dict(rig.where)
    move(rig, "S13", 0.0, 0.010)
    rig.look()
    assert rig.where == before and rig.tiles


def test_a_picture_that_fails_after_the_look_doesnt_stop_the_set_down(rig, monkeypatch):
    move(rig, "S13", 0.0, 0.008)
    pick = pick_and_show(rig, "S11")
    monkeypatch.setattr(rig.mat, "snapshot", lambda: (_ for _ in ()).throw(RuntimeError("Frame didn't arrive")))
    tiles = [dict(t) for t in rig.mat.tiles]
    monkeypatch.setattr(rig.mat, "detect_tiles", lambda *a: [{**t, "xy": tuple(t["xy"])} for t in tiles])
    assert rig.set_down(pick, SPOT["S11"])[2]["off_spot_m"] > 0


def test_room_is_worked_out_for_the_turn_the_jaws_really_take():
    from mahjong import return_place
    tilted = {"id": "T", "xy": [0.15, 0.0], "yaw_deg": 45.0}
    other = [{"xy": [0.15, 0.047], "yaw_deg": 0.0}]
    assert return_place.choose_beside(tilted, [tilted], other)["clear_m"] == \
        return_place.choose_beside({**tilted, "yaw_deg": None}, [tilted], other)["clear_m"]        # both come down at the arm's square


def test_a_stop_at_the_straighten_question_still_sets_the_tile_down():
    from mahjong import crude_run
    run = crude_run.Run.__new__(crude_run.Run)
    run.turn_no, run.in_jaws, run.broke, run.moved = 1, None, lambda *a, **k: None, set()
    run.ask = lambda q: (_ for _ in ()).throw(KeyboardInterrupt)
    run.rig = types.SimpleNamespace(set_down=lambda pick, frm, spot, layer, ask, **_: ask("?"))
    with pytest.raises(KeyboardInterrupt):
        run.set_down("set_on_zone", "the pick", None, ZONE, "top")
    assert run.in_jaws == ("the pick", "top")


def test_record_lets_go_at_rest_when_the_only_room_is_out_of_reach(monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import record
    logged = []
    monkeypatch.setattr(record.kinematics, "grasp_point", lambda actions: (None, None))
    monkeypatch.setattr(record.kinematics, "grasp_clearance", lambda states, actions: None)
    monkeypatch.setattr(record.return_place, "can_put_down", lambda arm, returns, held, xy: xy[1] < SPOT["S11"]["xy"][1] - 0.010)
    arm = types.SimpleNamespace(holding=lambda: (True, 5.0, 11.0), place=lambda *a, **k: pytest.fail("it moved"))
    held = {"tile_name": "5C", "detection_xy": SPOT["S11"]["xy"], "home_xy": SPOT["S11"]["xy"],
            "beside": (SPOT["S11"], EVEN, [{"xy": SPOT["S13"]["xy"], "yaw_deg": 2.7}])}
    session = types.SimpleNamespace(event=lambda kind, **f: logged.append((kind, f["reason"])))
    assert record.return_tile(arm, [], {"hover_xy": [0.15, -0.1], "offset_m": 0.05}, held, None, None, session, None, None, "teleop") is False
    assert logged == [("return_skipped", "no_room")]


def test_a_miss_says_the_tile_was_left_beside_its_spot(monkeypatch):
    from mahjong import crude_run
    run, asked = crude_run.Run.__new__(crude_run.Run), []
    run.turn_no, run.broke, run.args = 1, lambda *a, **k: None, types.SimpleNamespace(layout="x")
    run.ask = lambda q: asked.append(q) or "h"
    missed = {"policy": "p", "holding": False, "picked_xy": [0, 0], "gripper_command": 0.0, "gripper_measured": 0.5, "attempt": types.SimpleNamespace(name="a"),
              "run": {"stop_reason": "done"}, "hover": {"hover_xy": [0, 0], "clearance_m": 0.03}, "offset_m": 0.05}
    run.rig = types.SimpleNamespace(scripted=False, pick=lambda *a, **k: missed, beside={"S9": [SPOT["S9"]["xy"][0], SPOT["S9"]["xy"][1] + 0.012]},
                                    session=types.SimpleNamespace(event=lambda *a, **k: None),
                                    policy=types.SimpleNamespace(id="p"), correction=types.SimpleNamespace(name="none"))
    monkeypatch.setattr(crude_run, "drain_stdin", lambda: None)
    assert run.pick("pick_from_hand", SPOT["S9"], "x") is None and "12mm off S9" in asked[0]
