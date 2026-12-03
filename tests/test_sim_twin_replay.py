"""sim_twin/replay.py: the repo-side half of step 4 (the Isaac side, scene.py --replay, needs Isaac Lab)."""
import numpy as np
import pytest

from mahjong import config, kinematics
from sim_twin import replay


def test_the_rigid_map_recovers_a_turn_and_shift_and_keeps_spacing():
    rng = np.random.default_rng(0)
    src = rng.uniform(-0.2, 0.2, (20, 2))
    a = np.radians(2.5)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = src @ R.T + [0.05, 0.02]
    R_fit, t_fit = replay.rigid_fit(src, dst)
    assert np.allclose(R_fit, R) and np.allclose(t_fit, [0.05, 0.02])
    assert np.isclose(np.linalg.det(R_fit), 1.0)


def test_the_arm_checks_offsets_are_added_to_the_driven_joints():
    row = [10.0, 20.0, -30.0, 70.0, 5.0, 12.0]
    q = replay._q(row)
    assert q["elbow_flex"] == pytest.approx(-30.0 + replay.ARM_OFFSETS_DEG["elbow_flex"])
    assert q["shoulder_pan"] == 10.0 and q["gripper"] == 12.0
    assert replay._q(row, {}) == dict(zip(config.JOINTS, row, strict=True))


def test_without_offsets_the_table_plane_is_configs():
    """The plane keeps the tip's height above config's table; with no offsets that is config's own plane."""
    rows = []
    for x, y in ((0.15, 0.1), (0.2, -0.05), (0.25, 0.0), (0.18, -0.15)):
        q = kinematics.hover_command(x, y, 0.04, 20.0)[0]
        state = np.array([[q[j] for j in config.JOINTS]] * 3)
        rows.append({"event": {"grasp_step": 2}, "state": state})
    saved = dict(replay.ARM_OFFSETS_DEG)
    try:
        replay.ARM_OFFSETS_DEG.clear()
        plane, worst = replay.table_plane(rows)
    finally:
        replay.ARM_OFFSETS_DEG.update(saved)
    assert plane == pytest.approx([config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y], abs=1e-6)
    assert worst < 1e-6


def test_the_target_lay_half_the_slack_back_toward_the_moving_jaw():
    """The moving jaw is toward base -y from the grip point at a square hover (real wrist frames, 2026-12-03)."""
    q = kinematics.hover_command(0.2, 0.0, 0.04, 20.0)[0]
    centre = [-0.0129, -0.0047, 0.0006]                      # assets/jaw_centre.json, 2026-12-03
    row = {"state": np.array([[q[j] if j != "gripper" else 12.1 for j in config.JOINTS]])}
    shift = replay.centring_shift(row, 0, centre, held_reading=8.1)
    assert np.linalg.norm(shift) * 1000 == pytest.approx(4.0 * replay.JAW_MM_PER_PCT / 2)
    assert shift[1] < 0 and abs(shift[0]) < abs(shift[1])
    assert np.allclose(replay.centring_shift(row, 0, centre, held_reading=15.0), 0.0)     # no slack, no shift


def test_the_gripper_follows_the_measured_opening_then_the_command_shifted():
    row = {"state": np.array([[0, 0, 0, 0, 0, v] for v in (20.0, 15.0, 11.0, 9.0)]),
           "action": np.array([[0, 0, 0, 0, 0, v] for v in (18.0, 14.0, 0.0, 0.0)])}
    assert replay.gripper_drive(row, 2, 6.0) == [26.0, 21.0, 6.0, 6.0]


def test_the_verdict_counts_contact_not_a_push():
    real_bump = {"success": True, "clean": False}
    nudged = {"target_rise_mm": 90.0, "neighbours": [{"index": 3, "moved_mm": 1.4, "turned_deg": 0.2}]}
    assert replay.judge(nudged, real_bump) == {"lifted": True, "touched": [3], "clean": False, "matches": True}
    turned = {"target_rise_mm": 90.0, "neighbours": [{"index": 1, "moved_mm": 0.2, "turned_deg": 1.5}]}
    assert replay.judge(turned, real_bump)["touched"] == [1]
    untouched = {"target_rise_mm": 90.0, "neighbours": [{"index": 1, "moved_mm": 0.3, "turned_deg": 0.1}]}
    assert replay.judge(untouched, {"success": True, "clean": True})["matches"]
    dropped = {"target_rise_mm": 3.0, "neighbours": []}
    assert not replay.judge(dropped, {"success": True, "clean": True})["matches"]
