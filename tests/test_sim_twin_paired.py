"""sim_twin/paired.py, step 4's real-vs-twin check: its moments, the carried tile and the pass rule (no policy)."""
import numpy as np

from mahjong import config
from sim_twin import paired

STATE = np.array([0.0, -20.0, 40.0, 60.0, 0.0, 20.0])


def test_the_lift_is_only_looked_at_for_a_pick():
    picked = paired.phase_steps(100, 300, picked=True)
    assert picked == {"hover": 0, "descent": 50, "preclose": 90, "close": 108, "lift": 145}
    assert "lift" not in paired.phase_steps(100, 300, picked=False)
    assert "lift" not in paired.phase_steps(100, 120, picked=True)


def test_a_carried_tile_stays_where_it_was_gripped_relative_to_the_tool():
    tile = [0.25, 0.02, 90.0]
    p0, R0 = paired.resting(tile)
    p, R = paired.carried(tile, STATE, STATE)
    assert np.allclose(p, p0, atol=1e-6) and np.allclose(R, R0, atol=1e-6)      # FK is only this orthonormal

    moved = STATE + [10.0, -15.0, 5.0, 0.0, 20.0, 0.0]
    p, R = paired.carried(tile, STATE, moved)
    (a, Ra), (b, Rb) = paired.tool_pose(STATE), paired.tool_pose(moved)
    assert np.allclose(Rb.T @ (p - b), Ra.T @ (p0 - a), atol=1e-6)
    assert np.allclose(Rb.T @ R, Ra.T @ R0, atol=1e-6)


def test_plans_that_agree_have_no_gap():
    chunk = np.zeros((paired.AHEAD + 1, len(config.JOINTS)))
    centre = np.zeros(3)
    a = paired.planned(chunk, STATE, centre)
    assert paired.gap(a, a) == {"tool_mm": 0.0, "grip_pct": 0.0}
    closing = chunk.copy()
    closing[:, paired.GRIP] = -10.0
    g = paired.gap(a, paired.planned(closing, STATE, centre))
    assert g["tool_mm"] == 0.0 and g["grip_pct"] == 10.0


def row(spot, phase, sim_mm, jitter_mm=2.0):
    return {"spot": spot, "phase": phase, "sim": {"tool_mm": sim_mm, "grip_pct": 0.0},
            "jitter": [{"tool_mm": jitter_mm, "grip_pct": 0.5}], "other_spot": None}


def moments(spot, sim_mm, bad=None, bad_mm=9.0, leave_out=None):
    return [row(spot, p, bad_mm if p == bad else sim_mm) for p in paired.ALWAYS if p != leave_out]


def test_a_spot_passes_only_inside_the_jitter_at_every_moment_of_every_session():
    day = moments("S1", 1.0) + moments("S2", 1.0, bad="close")
    evening = moments("S1", 1.5) + moments("S2", 1.5)
    assert paired.passing([paired.verdicts(day), paired.verdicts(evening)]) == ["S1"]
    evening = moments("S1", 1.5, bad="hover", bad_mm=3.0) + moments("S2", 1.5)
    assert paired.passing([paired.verdicts(day), paired.verdicts(evening)]) == []


def test_a_spot_missing_from_a_session_or_a_moment_does_not_pass():
    day = moments("S1", 1.0) + moments("S2", 1.0)
    assert paired.passing([paired.verdicts(day), paired.verdicts(moments("S2", 1.0))]) == ["S2"]
    evening = moments("S1", 1.0, leave_out="descent") + moments("S2", 1.0)
    assert paired.passing([paired.verdicts(day), paired.verdicts(evening)]) == ["S2"]


def test_the_wrong_frame_comes_from_the_next_spot_at_the_same_moment():
    jobs = [{"spot": s, "phase": p} for s in ("S1", "S2", "S10") for p in ("hover", "close")]
    assert paired.other_spot(jobs, 0) == {"spot": "S2", "phase": "hover"}
    assert paired.other_spot(jobs, 5) == {"spot": "S1", "phase": "close"}
