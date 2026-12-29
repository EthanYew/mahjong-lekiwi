"""The overhead camera's place, checked before a run and after grips off the same way (mahjong/drift_guard.py, wrist_shadow.Drift)."""
import cv2
import numpy as np
import pytest

from mahjong import config, drift_guard, setup_check as sc, wrist_shadow as ws
from mahjong.hover_correction import setup_fingerprint

PHOTO = cv2.imread(str(sc.REFERENCE_DIR / "realsense.png"))


class Table:
    intrinsics, T_cam_to_base = {"fx": 617.7, "fy": 617.9, "ppx": 428.3, "ppy": 242.6}, np.load(config.T_CAM_TO_BASE)

    def __init__(self, up_px=0.0):
        self.up_px = up_px

    def snapshot(self):
        h, w = PHOTO.shape[:2]
        return cv2.warpAffine(PHOTO, np.float32([[1, 0, 0], [0, 1, -self.up_px]]), (w, h), borderMode=cv2.BORDER_REPLICATE)


class Arm:
    def __init__(self):
        self.did = []

    def rest(self):
        self.did.append("rest")

    def move_to(self, pose, seconds):
        self.did.append(pose)

    def sleep(self, seconds):
        pass


class Log:
    def __init__(self):
        self.events = []

    def event(self, kind, **fields):
        self.events.append((kind, fields))


def reference(**k):
    return {"realsense_image": PHOTO, "region": [332, 329, 621, 480], "calibration": setup_fingerprint(), **k}


def never(text):
    raise AssertionError(f"asked: {text}")


def test_a_camera_where_it_was_asks_nothing():
    arm, log = Arm(), Log()
    assert drift_guard.camera_ok(arm, Table(1.0), never, log, reference=reference()) == "ok"
    assert arm.did == ["rest", {j: config.REST_POSE[j] for j in config.ARM_JOINTS}] and log.events[0][1]["moved"] is False


@pytest.mark.parametrize("answer, state", [("g", "anyway"), ("q", "quit")])
def test_a_camera_that_moved_as_on_12_29_is_asked_about(answer, state):
    said = []
    assert drift_guard.camera_ok(Arm(), Table(7.0), lambda t: said.append(t) or answer, Log(), reference=reference()) == state
    assert len(said) == 1 and "mm on the mat" in said[0]
    assert "slide it" in said[0] and "opposite way" in said[0]


def test_a_camera_put_back_while_asked_goes_on():
    table = Table(7.0)

    def put_back(text):
        table.up_px = 0.5
        return ""
    assert drift_guard.camera_ok(Arm(), table, put_back, Log(), reference=reference()) == "fixed"


@pytest.mark.parametrize("result, off", [({"inliers": 3, "status": "warn"}, True), ({"shift_mm": 0.9, "rotation_deg": 0.54}, False), ({"shift_mm": 0.9, "rotation_deg": 1.8}, True)])
def test_a_robot_not_found_or_well_turned_counts_as_moved_and_the_good_day_doesnt(result, off):
    assert drift_guard.moved(result) is off


@pytest.mark.parametrize("bad", [{"calibration": {"t_cam_to_base_sha": "another"}}, {"realsense_image": None}])
def test_a_reference_that_cant_be_compared_with_is_said_not_graded(bad, capsys):
    assert drift_guard.camera_ok(Arm(), Table(7.0), never, Log(), reference=reference(**bad)) == "unchecked"
    assert "isn't checked" in capsys.readouterr().out


def looks(*along, across=0.0):
    drift, new = ws.Drift(), []
    for v in along:
        new.append(drift.add({"why": "no back"} if v is None else {"along_mm": v, "across_mm": across}))
    return drift, [n is not None for n in new]


def test_the_hand_of_12_29_is_said_at_its_third_pick_and_only_once():
    drift, new = looks(-6.6, -5.4, -4.2, -5.4, -5.1, -4.3, -7.7)
    assert new == [False, False, True, False, False, False, False]
    due = drift.take()
    assert due["off"][0]["median_mm"] == -5.4 and "too far out" in due["text"] and drift.take() is None


@pytest.mark.parametrize("along", [(-3.4, -3.7, -0.4, -4.7, -3.2, -3.5, -3.8, -4.1), (-6, 6, -6, 6), (-6, -6, -1, -6, -6), (-6, None, -6)])
def test_scatter_isnt_drift(along):
    assert not any(looks(*along)[1])


def test_an_unread_look_says_nothing_either_way_and_a_right_one_lets_it_be_said_again():
    assert looks(-6, None, -6, -6)[1][-1]
    assert looks(-6, -6, -6, 0, -6, -6, -6)[1] == [False, False, True, False, False, False, True]
    assert looks(6, 6, 6)[0].take()["text"].count("too near the robot") == 1
    assert "moving jaw" in looks(0, 0, 0, across=6.0)[0].take()["text"]


def test_off_both_ways_is_said_both_ways():
    text = looks(-6, -6, -6, across=6.0)[0].take()["text"]
    assert "too far out" in text and "moving jaw" in text


def test_one_tile_picked_again_is_one_look():
    drift = ws.Drift()
    off = {"along_mm": -6.0, "across_mm": 0.0}
    assert not any(drift.add(off, (0.10, 0.05 + 0.002 * i)) for i in range(5))
    assert drift.add(off, (0.15, 0.05)) is None and drift.add(off, (0.10, 0.10))


def test_another_tile_laid_at_the_same_station_is_another_look():
    drift, new = ws.Drift(), []
    for _ in range(3):
        new.append(drift.add({"along_mm": 6.0, "across_mm": 0.0}, (0.20, 0.09)))
        drift.next_tile()
    assert [n is not None for n in new] == [False, False, True]


def test_grips_still_off_once_the_camera_was_put_back_are_said_again():
    policy, table = Policy(-6, -6, -6), Table(7.0)

    def put_back(text):
        table.up_px = 0.0
        return ""
    assert drift_guard.grips_ok(policy, Arm(), table, put_back, Log(), reference=reference())
    assert [bool(policy.drift.add({"along_mm": -6.0, "across_mm": 0.0})) for _ in range(3)] == [False, False, True]


class Policy:
    def __init__(self, *along):
        self.drift = looks(*along)[0]


def test_grips_off_the_same_way_ask_once_about_the_camera_or_else_the_wrist():
    asked = []

    def ask(text):
        asked.append(text)
        return "g" if "has moved, so" in text else ""
    args = (Arm(), Table(7.0), ask, Log())
    assert drift_guard.grips_ok(Policy(-6, -6, -6), *args, reference=reference()) and len(asked) == 1 and "overhead camera" in asked[0]
    asked.clear()
    assert drift_guard.grips_ok(Policy(-6, -6, -6), Arm(), Table(), ask, Log(), reference=reference()) and len(asked) == 1 and "wrist camera's mount" in asked[0]
    assert not drift_guard.grips_ok(Policy(-6, -6, -6), Arm(), Table(), lambda t: "q", Log(), reference=reference())
    assert drift_guard.grips_ok(Policy(-6, -6), Arm(), Table(), never, Log()) and drift_guard.grips_ok(object(), Arm(), Table(), never, Log())
