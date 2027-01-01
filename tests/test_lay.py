"""How a tile lies, read off the overhead picture (mahjong/lay.py): drawn tiles at known places, and what the scripts do with a reading."""
import json
import math

import cv2
import numpy as np
import pytest

from mahjong import config, lay, layout

K = {"fx": 617.7, "fy": 617.9, "ppx": 428.3, "ppy": 242.6}
T = np.load(config.T_CAM_TO_BASE)
GREEN, WHITE, OLIVE, BLUE, PALE = (75, 140, 125), (240, 238, 235), (40, 150, 165), (170, 130, 10), (200, 205, 210)      # BGR, off a real scan
SPOT = {"id": "S8", "xy": [0.10, 0.0], "yaw_deg": 3.0}
STATION = {"id": "L2", "xy": [0.0899, 0.2005], "yaw_deg": 2.7}


def mat():
    """The striped mat, stripes a tile's width or less."""
    image = np.zeros((480, 848, 3), np.uint8)
    for i, u in enumerate(range(0, 848, 14)):
        image[:, u:u + 14] = (OLIVE, PALE, BLUE, PALE)[i % 4]
    return image


def put(image, xy, yaw, up_m=0.0, colour=GREEN, k=8):
    """A tile's top painted at a known place, edges softened as a camera's are."""
    big = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    corners = lay._outlines([(*xy, yaw)], up_m, K, T)[0]
    cv2.fillConvexPoly(big, np.round((corners + 0.5) * k).astype(np.int32), colour)
    return cv2.GaussianBlur(cv2.resize(big, image.shape[1::-1], interpolation=cv2.INTER_AREA), (3, 3), 0.7)


def test_the_outlines_are_layouts_tile_corners():
    expected = layout.table_to_pixel(layout.tile_corners(0.1, 0.05, 20.0), K, T)
    assert np.allclose(lay._outlines([(0.1, 0.05, 20.0)], 0.0, K, T)[0], expected)


@pytest.mark.parametrize("dx, dy, turn", [(0, 0, 0), (0.006, -0.005, 12), (-0.004, 0.007, -25)])
def test_a_back_is_read_where_it_lies_and_how_its_turned(dx, dy, turn):
    xy = [SPOT["xy"][0] + dx, SPOT["xy"][1] + dy]
    read = lay.measure(put(mat(), xy, 3.0 + turn), SPOT["xy"], 3.0, K, T)
    assert math.dist(read["xy"], xy) < 0.002 and abs(read["yaw_deg"] - 3.0 - turn) < 4


def test_an_empty_spot_reads_as_nothing():
    assert "why" in lay.measure(mat(), SPOT["xy"], 3.0, K, T)


def test_a_turn_is_acted_on_only_past_what_a_reading_is_out_by():
    for turn, acted in ((2.0, False), (15.0, True), (40.0, True), (-40.0, True)):
        got = lay.flat([put(mat(), SPOT["xy"], 3.0 + turn)] * 2, SPOT["xy"], 3.0, True, K, T)
        assert (got["turned_deg"] != 0) == acted and abs(got["yaw_deg"] - (3.0 + turn if acted else 3.0)) < 4
    assert lay.flat([mat()], SPOT["xy"], 3.0, True, K, T)["yaw_deg"] == 3.0          # unread: the layout's


def test_a_turned_face_is_read_right_by_its_detection():
    got = lay.flat([put(mat(), SPOT["xy"], 23.0, colour=WHITE)], SPOT["xy"], 3.0, False, K, T)
    assert abs(got["yaw_deg"] - 23.0) < 5


def test_a_tile_the_scan_missed_is_gone_for_where_its_read():
    """S6, 20261227_202945_scripted: right reading, 9 mm off the saved place, thrown away; the pick closed on nothing."""
    xy = [SPOT["xy"][0] + 0.006, SPOT["xy"][1] + 0.0075]
    image = put(mat(), xy, 28.0)
    got = lay.flat([image], SPOT["xy"], 3.0, True, K, T, saved=True)
    assert math.dist(got["xy"], xy) < 0.002 and abs(got["yaw_deg"] - 28.0) < 4
    scanned = lay.flat([image], SPOT["xy"], 3.0, True, K, T)            # a scan's place is trusted over it
    assert scanned["xy"] is None and scanned["turned_deg"] == 0
    assert lay.flat([mat()], SPOT["xy"], 3.0, True, K, T, saved=True)["xy"] is None


@pytest.mark.parametrize("gap_mm", [25, 16, 10])
@pytest.mark.parametrize("along_mm", [0, 14])
def test_a_tile_set_down_close_to_its_neighbour_is_read_as_itself(gap_mm, along_mm):
    """The drop zone's, 20261229_231039_play_fd: set down toward S5, it was taken for something beside it. The neighbour is never taken for it."""
    beside = (SPOT["xy"][0], SPOT["xy"][1] + 0.051)
    xy = (SPOT["xy"][0] + along_mm / 1000, beside[1] - 0.026 - gap_mm / 1000)
    image, look = put(mat(), beside, 3.0), {"saved": True, "reach_m": lay.ZONE_REACH_M, "taken": [(beside, 3.0)]}
    got = lay.flat([put(image.copy(), xy, 5.0)], SPOT["xy"], 3.0, True, K, T, **look)
    assert math.dist(got["xy"], xy) < 0.002
    assert lay.flat([image], SPOT["xy"], 3.0, True, K, T, **look)["xy"] is None          # nothing on the zone
    near = (SPOT["xy"][0], SPOT["xy"][1] + 0.027)          # the neighbour itself strayed into reach
    assert lay.flat([put(mat(), near, 3.0)], SPOT["xy"], 3.0, True, K, T, **{**look, "taken": [(near, 3.0)]})["xy"] is None


def test_two_tiles_overlap_only_past_what_a_reading_is_out_by():
    taken = [((0.1, 0.0), 0.0)]
    assert list(lay.overlaps([(0.1, 0.026, 0.0), (0.1, 0.024, 0.0), (0.1, 0.020, 0.0), (0.136, 0.0, 0.0), (0.1, 0.027, 90.0)], taken)) == [False, False, True, False, True]


@pytest.mark.parametrize("off_mm, score, found", [(20, 0.62, False), (20, 0.75, True), (10, 0.62, True)])
def test_a_far_off_tile_has_to_fit_better(monkeypatch, off_mm, score, found):
    xy = [SPOT["xy"][0] + off_mm / 1000, SPOT["xy"][1]]
    monkeypatch.setattr(lay, "measure", lambda *a, reach_m, most_turn_deg=lay.TURN_DEG, **k: {"xy": xy, "yaw_deg": 5.0, "score": score, "seen": 1.0}
                        if off_mm < 1000 * reach_m and most_turn_deg == lay.TURN_DEG else {"why": "no clear outline there"})
    assert (lay.flat([], SPOT["xy"], 3.0, True, K, T, saved=True, reach_m=lay.ZONE_REACH_M)["xy"] is not None) == found


def test_a_poor_far_fit_doesnt_hide_the_tile_nearer_by(monkeypatch):
    def fit(dx, score):
        return {"xy": [SPOT["xy"][0] + dx, SPOT["xy"][1]], "yaw_deg": 3.0, "score": score, "seen": 1.0}
    monkeypatch.setattr(lay, "measure", lambda *a, reach_m, most_turn_deg=lay.TURN_DEG, **k: {"why": "no clear outline there"} if most_turn_deg != lay.TURN_DEG
                        else fit(0.022, 0.66) if reach_m > lay.REACH_M else fit(0.005, 0.63))
    assert lay.flat([], SPOT["xy"], 3.0, True, K, T, saved=True, reach_m=lay.ZONE_REACH_M)["xy"] == fit(0.005, 0)["xy"]


@pytest.mark.parametrize("straight, found_mm", [(0.75, 20), (0.65, None)])
def test_a_poor_far_crosswise_fit_doesnt_unseat_a_good_one_nor_the_edge_of_the_near_look_stand_in_for_it(monkeypatch, straight, found_mm):
    """S9's of 20261227_104750_scripted/009_choose, pasted 10 mm from its neighbour: read 5 mm off and turned 48 degrees by the near look's edge."""
    def measure(*a, reach_m, most_turn_deg=lay.TURN_DEG, **k):
        if reach_m == lay.REACH_M:
            off, score = 0.017, 0.62
        else:
            off, score = 0.020, straight if most_turn_deg == lay.TURN_DEG else 0.6
        return {"xy": [SPOT["xy"][0] + off, SPOT["xy"][1]], "yaw_deg": 3.0, "score": score, "seen": 1.0}
    monkeypatch.setattr(lay, "measure", measure)
    got = lay.flat([], SPOT["xy"], 3.0, True, K, T, saved=True, reach_m=lay.ZONE_REACH_M)
    assert got["xy"] == (None if found_mm is None else [SPOT["xy"][0] + 0.020, SPOT["xy"][1]])
    assert got["aim_xy"] == (list(SPOT["xy"]) if found_mm is None else got["xy"])


@pytest.mark.parametrize("near, crosswise, kept", [({"score": 0.7, "seen": 1.0}, {"score": 0.75, "seen": 1.0}, True), ({"score": 0.8, "seen": 0.55}, {"score": 0.6, "seen": 0.55}, False)])
def test_a_missed_tiles_place_is_kept_when_only_its_turn_is_in_doubt(monkeypatch, near, crosswise, kept):
    xy = [SPOT["xy"][0] + 0.012, SPOT["xy"][1]]
    fits = iter([{"xy": xy, "yaw_deg": 5.0, **near}, {"xy": xy, "yaw_deg": 90.0, **crosswise}])
    monkeypatch.setattr(lay, "measure", lambda *a, **k: next(fits))
    got = lay.flat([], SPOT["xy"], 3.0, True, K, T, saved=True)
    assert "why" in got["read"] and got["turned_deg"] == 0 and got["xy"] == (xy if kept else None)


@pytest.mark.parametrize("layer", ["top", "bottom"])
@pytest.mark.parametrize("stray_mm", [-40, -28, 22, 30, 42])
def test_a_stack_far_off_is_said_how_far(layer, stray_mm):
    a = math.radians(STATION["yaw_deg"])
    side = np.array([-math.sin(a), math.cos(a)])
    image = put(mat(), np.array(STATION["xy"]) + stray_mm / 1000 * side, STATION["yaw_deg"], config.TILE_THICKNESS_M if layer == "top" else 0.0)
    got = lay.wall([image], STATION, layer, K, T)
    assert got["far"] and abs(got["across_m"] * 1000 - stray_mm) < 3 and got["xy"] == STATION["xy"]


@pytest.mark.parametrize("layer", ["top", "bottom"])
@pytest.mark.parametrize("stray_mm, moved, far", [(1, False, False), (-7, True, False), (13, False, True)])
def test_a_strayed_stack_is_aimed_at_and_a_far_one_is_for_a_person(layer, stray_mm, moved, far):
    a = math.radians(STATION["yaw_deg"])
    side = np.array([-math.sin(a), math.cos(a)])
    image = put(mat(), np.array(STATION["xy"]) + stray_mm / 1000 * side, STATION["yaw_deg"], config.TILE_THICKNESS_M if layer == "top" else 0.0)
    got = lay.wall([image], STATION, layer, K, T)
    assert abs(got["across_m"] * 1000 - stray_mm) < 2 and got["far"] == far
    assert abs(float(side @ (np.array(got["xy"]) - STATION["xy"])) * 1000 - (stray_mm if moved else 0)) < 2


def stack(along_mm, layer="top", hidden=False, station=STATION):
    """A wall two high (its front stack one, for a bottom tile) with its near end along_mm further out than the station's, drawn as blocks: green
    over white, so the end's own side shows under the top, as it does to the camera."""
    a = math.radians(station["yaw_deg"])
    f = np.array([math.cos(a), math.sin(a)])
    image, up = mat(), config.TILE_THICKNESS_M
    for n in (3, 2, 1, 0):
        xy = np.array(station["xy"]) + (along_mm / 1000 + n * 0.0353) * f
        for level in (0, 1) if n or layer == "top" else (0,):
            for height, colour in ((level - 0.4, (170, 172, 170)), (level, tuple(int(c * (1 - 0.05 * (n % 2))) for c in GREEN))):
                image = put(image, xy, station["yaw_deg"], height * up, colour)
    if hidden:
        u, v = lay._outlines([(*station["xy"], station["yaw_deg"])], 0.0, K, T)[0][1:3].mean(axis=0).astype(int)
        image[v - 14:v + 50, u - 45:u + 45] = ARM
    return image


@pytest.mark.parametrize("layer", ["top", "bottom"])
@pytest.mark.parametrize("along_mm, acted, far", [(0, False, False), (-7, True, False), (7, True, False), (14, False, True), (-15, False, True)])
def test_a_wall_pushed_short_or_too_far_is_aimed_at_and_a_far_one_is_for_a_person(layer, along_mm, acted, far):
    got = lay.wall([stack(along_mm, layer)], STATION, layer, K, T)
    assert abs(got["along_m"] * 1000 - along_mm) < 2.5 and got["far"] == far
    a = math.radians(STATION["yaw_deg"])
    aimed = float(np.array([math.cos(a), math.sin(a)]) @ (np.array(got["xy"]) - STATION["xy"])) * 1000
    assert abs(aimed - (along_mm if acted else 0)) < 2.5 and (acted or got["xy"] == STATION["xy"])


@pytest.mark.parametrize("layer", ["top", "bottom"])
@pytest.mark.parametrize("along_mm", [-10, 0, 10])
def test_with_the_near_end_under_the_arm_nothing_is_said_along_the_wall(layer, along_mm):
    """The next stack's near end looks the same, 35 mm on: it isn't taken for this one's."""
    a = math.radians(STATION["yaw_deg"])
    got = lay.wall([stack(along_mm, layer, hidden=True)], STATION, layer, K, T)
    assert got["along_m"] is None and abs(float(np.array([math.cos(a), math.sin(a)]) @ (np.array(got["xy"]) - STATION["xy"]))) < 1e-6


@pytest.mark.parametrize("layer", ["top", "bottom"])
@pytest.mark.parametrize("along_mm", range(-46, -23, 2))
def test_a_wall_pushed_a_tile_too_near_isnt_read_by_the_next_stacks_end(layer, along_mm):
    """The nearest stack is then past where its end is looked for, and the next one's stands about on the station."""
    got = lay.wall([stack(along_mm, layer)], STATION, layer, K, T)
    assert got["along_m"] is None or got["far"], got


@pytest.mark.parametrize("name", ["F4", "F7", "F3", "R2"])
@pytest.mark.parametrize("layer", ["top", "flat"])
@pytest.mark.parametrize("along_mm", [-7, 0, 6])
def test_the_stations_around_the_hand_are_read_along_too_beside_a_hand_of_backs(name, layer, along_mm):
    """The hand's own back is 50 mm nearer the robot: it isn't taken for a stack pushed too far. A flat tile is aimed at 5 mm nearer than it lies."""
    station = next(s for s in json.loads(config.LAYOUTS.read_text())["wall-alone-fwd"]["spots"] if s["id"] == name)
    a = math.radians(station["yaw_deg"])
    out = np.array([math.cos(a), math.sin(a)])
    image = stack(along_mm, layer, station=station)
    if name != "R2":
        image = put(image, np.array(station["xy"]) - 0.05 * out, station["yaw_deg"])
    got = lay.wall([image], station, layer, K, T)
    assert abs(got["along_m"] * 1000 - along_mm) < 2.5 and not got["far"]
    aimed = float(out @ (np.array(got["xy"]) - station["xy"])) * 1000
    assert abs(aimed - along_mm + (5 if layer == "flat" else 0)) < 2.5


@pytest.mark.parametrize("answer", ["", "g", "q"])
def test_a_stack_not_read_along_the_wall_is_looked_at_again_then_asked_about_or_left_to_the_policy(monkeypatch, answer):
    """Draw 5 of 20261229_201014_wall went by the station, 9 mm off, and moved the next stack."""
    from types import SimpleNamespace

    from mahjong import face_down_rig
    unread = {"xy": list(STATION["xy"]), "across_m": -0.005, "along_m": None, "far": False, "read": {}, "near": {"why": "its near end is hidden or unclear"}}
    read = {**unread, "along_m": -0.009, "near": {"along_m": -0.009, "score": 0.5}}
    monkeypatch.setattr(face_down_rig, "wall_pictures", lambda *_: [])
    said, folded = [], []

    def look(readings, station=STATION, sim=False, learned=None):
        said.clear()
        folded.clear()
        left = iter(readings)
        monkeypatch.setattr(lay, "wall", lambda *_: next(left))
        rig = SimpleNamespace(args=SimpleNamespace(sim=sim), learned=learned, realsense=SimpleNamespace(intrinsics=K, T_cam_to_base=T), arm=SimpleNamespace(rest=lambda: folded.append(1)), wall_frame=None,
                              session=SimpleNamespace(event=lambda *a, **k: None))
        return face_down_rig.look_at_wall(rig, station, "top", lambda text: (said.append(text), answer)[1])
    assert look([unread, read]) == read and not said            # the second look read it
    assert look([unread, unread, unread, read]) == {"": read, "g": unread, "q": None}[answer]        # Enter: two more looks before asking again
    assert len(said) == len(folded) == 1 and "forward or back" in said[0]
    assert look([unread], sim=True) == unread and not said
    policy = SimpleNamespace(id="pickup_mat_cl_v20")            # the play scripts': no question
    assert look([unread], learned=policy) == {**unread, "learned": True} and not said and not folded          # nor a second look
    pushed = {**unread, "near": {"why": "another stack stands nearer the robot", "nearer": True}}
    assert look([pushed, pushed, read], learned=policy) == {"": read, "g": pushed, "q": None}[answer] and len(said) == 1
    lost = {**unread, "across_m": None, "read": {"why": "no tile back's green there"}}         # not there at all: still a person's
    for stands in (False, True):
        monkeypatch.setattr(lay, "alone", lambda *_, stands=stands: stands)
        assert look([lost, read], learned=policy) == read and not said               # a hand was in the way, say
    assert look([lost, lost], learned=policy) == {**lost, "learned": True} and not said          # there, if not how it lies: the policy sees it itself
    assert look([lost, lost, read]) == {"": read, "g": lost, "q": None}[answer] and len(said) == 1           # no policy to go
    monkeypatch.setattr(lay, "alone", lambda *_: False)
    assert look([lost, lost, read], learned=policy) == {"": read, "g": lost, "q": None}[answer] and len(said) == 1


@pytest.mark.parametrize("name", ["F4", "F7", "F3", "R2"])
@pytest.mark.parametrize("along_mm", [-41, -38, -35, -32, -28])
def test_a_wall_a_tile_too_near_isnt_read_by_the_next_stacks_end_around_the_hand(name, along_mm):
    station = next(s for s in json.loads(config.LAYOUTS.read_text())["wall-alone-fwd"]["spots"] if s["id"] == name)
    got = lay.wall([stack(along_mm, "flat", station=station)], station, "flat", K, T)
    assert got["along_m"] is None or got["far"], got


@pytest.mark.parametrize("strayed_mm", [0, 3, 6])
@pytest.mark.parametrize("along_mm", [0, 3, 6])
def test_a_hand_tile_set_down_too_far_out_isnt_a_stack_pushed_too_far(strayed_mm, along_mm):
    station = next(s for s in json.loads(config.LAYOUTS.read_text())["wall-alone-fwd"]["spots"] if s["id"] == "F7")
    a = math.radians(station["yaw_deg"])
    image = put(stack(along_mm, "flat", station=station), np.array(station["xy"]) - (0.05 - strayed_mm / 1000) * np.array([math.cos(a), math.sin(a)]), station["yaw_deg"])
    assert abs(lay.wall([image], station, "flat", K, T)["along_m"] * 1000 - along_mm) < 2.5


@pytest.mark.parametrize("name", ["L2", "R2"])
def test_a_tile_clear_of_the_next_stack_is_still_the_nearest_where_no_hand_lies(name):
    a = math.radians(STATION["yaw_deg"])
    image = put(stack(0, "top"), np.array(STATION["xy"]) - 0.047 * np.array([math.cos(a), math.sin(a)]), STATION["yaw_deg"])       # 12 mm of mat between
    got = lay.wall([image], {**STATION, "id": name}, "bottom", K, T)
    assert got["along_m"] is None and "nearer the robot" in got["near"]["why"]


def test_a_flat_tile_is_aimed_at_nearer_without_a_look_too():
    f7 = {"id": "F7", "xy": [0.2, 0.0], "yaw_deg": 0.0}
    assert lay.station_aim(f7, "flat") == [0.2 - lay.FLAT_NEARER_M, 0.0]
    assert lay.station_aim(f7, "bottom") == lay.station_aim({**f7, "id": "L2"}, "flat") == [0.2, 0.0]


def test_stripes_that_look_like_the_arm_dont_hide_a_stack_around_the_hand():
    """Blue and teal side by side are wide enough for it: 7 of 20 tries of 20261229_221602_wall weren't read for that. At L2 it may well be the arm."""
    for name, read in (("F3", True), ("L2", False)):
        image = stack(0, "flat")
        u, v = lay._outlines([(*STATION["xy"], STATION["yaw_deg"])], 0.0, K, T)[0][1:3].mean(axis=0).astype(int)
        image[v + 4:v + 60, u - 45:u + 45] = ARM
        got = lay.wall([image], {**STATION, "id": name}, "flat", K, T)
        assert (got["along_m"] is not None) == read, got


def test_a_stacks_window_outlines_its_top_tile_where_the_camera_sees_it():
    """Lined up by its top on a one-high outline, a stack at the front row stood 5 mm too near the robot (20261229_221602_wall)."""
    from mahjong import base_cam_collect
    image, station = np.zeros((480, 848, 3), np.uint8), {"id": "F6", "xy": [0.1995, 0.0425], "yaw_deg": 2.7}
    out = base_cam_collect.guide_frame(image, station, K, T, "x", None, stacked=True)
    yellow = np.argwhere((out[60:440] == base_cam_collect.TOP_TILE_COLOUR).all(2))[:, ::-1] + [0, 60]
    top = lay._outlines([(*station["xy"], 2.7)], config.TILE_THICKNESS_M, K, T)[0]
    assert np.abs(yellow.min(0) - top.min(0)).max() < 1.5 and np.abs(yellow.max(0) - top.max(0)).max() < 1.5
    flat = base_cam_collect.guide_frame(image, station, K, T, "x", None)
    assert not (flat[60:440] == base_cam_collect.TOP_TILE_COLOUR).all(2).any()


@pytest.mark.parametrize("layer", ["top", "bottom"])
def test_whether_a_stack_stands_on_the_station(layer):
    """Not the next one, a tile further on: the person slides that up."""
    level = "top" if layer == "top" else "flat"
    for along_mm, there in ((0, True), (6, True), (-6, True), (35, False), (30, False), (28, False)):
        assert lay.stands(stack(along_mm, level), STATION, layer, K, T) == there, along_mm
    assert not lay.stands(mat(), STATION, layer, K, T)
    assert lay.alone(stack(0, level), STATION, layer, K, T) and not lay.alone(stack(-35, level), STATION, layer, K, T)          # pushed a whole tile too far


def test_the_arms_ring_hides_what_it_covers_and_a_stripe_doesnt():
    image = mat()
    cv2.rectangle(image, (400, 300), (440, 340), (180, 180, 30), 9)
    hidden = lay.arm_mask(image)
    assert hidden[320, 420] == 1 and hidden[:280].max() == 0


def test_an_empty_place_in_the_row_isnt_read_as_the_next_ones_stack():
    a = np.radians(SPOT["yaw_deg"])
    side = np.array([-np.sin(a), np.cos(a)])

    def look(name, *off_mm):
        image = mat()
        for off in off_mm:
            image = put(image, np.array(SPOT["xy"]) + off / 1000 * side, SPOT["yaw_deg"])
        return lay.wall([image], {**SPOT, "id": name}, "flat", K, T)
    alone = look("L2", 48)
    assert alone["across_m"] == pytest.approx(0.048, abs=0.003) and alone["far"]            # no station beside it: it's this one's, far off
    empty = look("F6", 48)
    assert empty["across_m"] is None and not empty["far"] and empty["read"]["why"]
    assert look("F6", 0, 51, -51)["across_m"] == pytest.approx(0, abs=0.003)
    assert look("F6", 14)["far"] and look("F6", 14)["across_m"] == pytest.approx(0.014, abs=0.003)


def test_wall_test_asks_a_person_about_a_stack_too_far_off(monkeypatch):
    from types import SimpleNamespace

    from mahjong import face_down_rig
    far = {"xy": list(STATION["xy"]), "across_m": 0.013, "along_m": 0.014, "far": True, "read": {}}
    near = {**far, "across_m": 0.001, "along_m": 0.001, "far": False}
    unread = {**near, "across_m": None, "read": {"why": "no tile back's green there"}}
    seen, events = iter([far, near, far, far, unread, unread, near, unread, unread]), []
    monkeypatch.setattr(lay, "wall", lambda *_: next(seen))
    monkeypatch.setattr(face_down_rig, "wall_pictures", lambda *_: [])
    folded, said = [], []
    camera = SimpleNamespace(intrinsics=K, T_cam_to_base=T)
    rig = SimpleNamespace(args=SimpleNamespace(sim=False), learned=None, realsense=camera, arm=SimpleNamespace(rest=lambda: folded.append(1)), session=SimpleNamespace(event=lambda *a, **k: events.append(k)))
    assert face_down_rig.look_at_wall(rig, STATION, "top", lambda text: (said.append(text), "")[1]) == near           # straightened, looked at again
    assert folded and "Move the wall about 13 mm to the right and 14 mm toward the robot" in said[0]            # the arm out of a person's way first
    assert face_down_rig.look_at_wall(rig, STATION, "top", lambda _: "g") == far
    assert face_down_rig.look_at_wall(rig, STATION, "top", lambda _: "q") is None and len(events) == 4
    assert face_down_rig.look_at_wall(rig, STATION, "top", lambda _: "") == near and face_down_rig.look_at_wall(rig, STATION, "top", lambda _: "g") == unread


@pytest.mark.parametrize("colour", [GREEN, WHITE])
@pytest.mark.parametrize("turn", [50, 55, 70, 80, 90, -60, -75])
def test_a_tile_turned_past_the_search_is_unread_not_turned_that_far(colour, turn):
    got = lay.flat([put(mat(), SPOT["xy"], 3.0 + turn, colour=colour)], SPOT["xy"], 3.0, colour == GREEN, K, T)
    assert got["turned_deg"] == 0 and got["read"]["past"]


ARM = (200, 185, 10)


@pytest.mark.parametrize("gap_px, seen", [(3, True), (-10, False)])
def test_an_arm_beside_a_back_hides_nothing_and_one_over_it_does(gap_px, seen):
    """S6, 20261227_213628_scripted: the blue stripe joined a fully visible tile to the arm, and it read as mostly hidden."""
    image = put(mat(), SPOT["xy"], 23.0)
    bottom = int(lay._outlines([(*SPOT["xy"], 23.0)], 0.0, K, T)[0][:, 1].max())
    u = int(lay._outlines([(*SPOT["xy"], 23.0)], 0.0, K, T)[0][:, 0].mean())
    image[bottom + gap_px:bottom + gap_px + 45, u - 45:u + 45] = ARM
    got = lay.flat([image], SPOT["xy"], 3.0, True, K, T)
    assert (abs(got["turned_deg"] - 20) < 4 and got["read"]["seen"] > 0.9) if seen else (got["turned_deg"] == 0 and "hidden" in got["read"]["why"])


def test_a_mostly_hidden_tile_isnt_turned_to(monkeypatch):
    monkeypatch.setattr(lay, "measure", lambda *a, **k: {"xy": SPOT["xy"], "yaw_deg": 27.0, "score": 0.9, "seen": 0.46})
    assert lay.flat([], SPOT["xy"], 3.0, True, K, T)["turned_deg"] == 0


def fit(turn, score, seen=1.0):
    return {"xy": SPOT["xy"], "yaw_deg": 3.0 + turn, "score": score, "seen": seen}


@pytest.mark.parametrize("near, crosswise, turned, past", [
    (fit(2, 0.7), fit(85, 0.73), 0, False),             # a straight tile that fits crosswise about as well: as laid
    (fit(20, 0.7), fit(85, 0.73), 0, True),             # as close, but neither says it's as laid
    (fit(20, 0.7), fit(85, 0.8), 0, True),              # clearly crosswise
    (fit(20, 0.7), fit(85, 0.6), 20, False),
    (fit(20, 0.7), fit(85, 0.95, seen=0.5), 20, False),         # half hidden: it doesn't overrule
    (fit(20, 0.7, seen=0.5), {"why": "-"}, 0, False),
    ({"why": "-"}, fit(85, 0.7), 0, True),
    ({"why": "-", "score": 0.58}, fit(85, 0.65), 0, False),         # just too poor to read: crosswise still has to win clearly
    ({"why": "-", "score": 0.4}, fit(85, 0.65), 0, True),
    ({**fit(2, 0.7), "xy": [SPOT["xy"][0] + 0.012, SPOT["xy"][1]]}, fit(85, 0.75), 0, True),         # the near one is of a neighbour
    (fit(-6, 0.68, seen=0.66), fit(85, 0.785), 0, False),           # a straight back half under the arm (S9, 20261226_191317_bench)
    ({"why": "-"}, fit(85, 0.7, seen=0.5), 0, False),
    ({"why": "-"}, {"why": "-"}, 0, False)])
def test_which_of_the_two_fits_is_believed(monkeypatch, near, crosswise, turned, past):
    fits = iter([near, crosswise])
    monkeypatch.setattr(lay, "measure", lambda *a, **k: next(fits))
    got = lay.flat([], SPOT["xy"], 3.0, False, K, T)
    assert got["turned_deg"] == pytest.approx(turned) and bool(got["read"].get("past")) == past


@pytest.mark.parametrize("colour", [GREEN, WHITE])
@pytest.mark.parametrize("turn", [0, 20, 44, 46, 60, 88, -30, -47, -75])
def test_with_no_layout_any_turn_is_read(colour, turn):
    got = lay.any_turn([put(mat(), SPOT["xy"], turn, colour=colour)], SPOT["xy"], colour == GREEN, K, T)
    assert abs(layout.wrap_yaw(got["yaw_deg"] - turn)) < 5 and "why" not in got["read"]


def test_a_tile_that_could_lie_either_way_is_not_guessed_at(monkeypatch):
    reads = iter([{"xy": SPOT["xy"], "yaw_deg": 2.0, "score": 0.84, "seen": 1.0}, {"xy": SPOT["xy"], "yaw_deg": 90.0, "score": 0.80, "seen": 1.0}])
    monkeypatch.setattr(lay, "measure", lambda *a, **k: next(reads))
    assert lay.any_turn([], SPOT["xy"], False, K, T)["read"]["past"]


def test_a_back_is_aimed_at_where_its_outline_lies_in_every_script_and_a_face_where_the_scan_has_it():
    """run_scripted.py (a scan's place) and play_face_down.py (saved) aim at the same spot for the same tile."""
    xy = [SPOT["xy"][0] + 0.005, SPOT["xy"][1] - 0.003]
    back = put(mat(), xy, 3.0)
    scanned, saved = (lay.flat([back], SPOT["xy"], 3.0, True, K, T, saved=s) for s in (False, True))
    assert scanned["aim_xy"] == saved["aim_xy"] and math.dist(scanned["aim_xy"], xy) < 0.002 and scanned["xy"] is None
    assert lay.flat([put(mat(), xy, 3.0, colour=WHITE)], SPOT["xy"], 3.0, False, K, T)["aim_xy"] == SPOT["xy"]
    assert lay.flat([mat()], SPOT["xy"], 3.0, True, K, T)["aim_xy"] == SPOT["xy"]       # nothing read


def test_with_no_layout_a_tile_the_scan_missed_is_aimed_at_where_its_outline_lies_face_or_back():
    xy = [SPOT["xy"][0] + 0.004, SPOT["xy"][1] - 0.002]
    for colour, saved, outline in ((WHITE, True, True), (GREEN, True, True), (GREEN, False, True), (WHITE, False, False)):
        got = lay.any_turn([put(mat(), xy, 3.0, colour=colour)], SPOT["xy"], colour == GREEN, K, T, saved=saved)
        assert math.dist(got["aim_xy"], xy if outline else SPOT["xy"]) < 0.002
