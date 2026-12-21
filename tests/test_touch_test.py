"""scripts/touch_test.py: touches found from the readings alone, labelled by spot, and summed up against config's table."""
import sys
from pathlib import Path

import pytest

from mahjong import config, kinematics
from mahjong.session import read_events

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _at(x, y, above_m):
    """Joint readings with the pincer tip `above_m` over config's table near (x, y) (the tool point there)."""
    q, _ = kinematics.hover_command(x, y, above_m - config.GRASP_POINT_ABOVE_TABLE_M, 0.0)
    return q


def test_a_touch_is_a_tip_held_still_near_the_table_once_a_visit():
    import touch_test
    t = touch_test.Touches([{"id": "S6", "xy": [0.142, 0.039]}])
    low, high = _at(0.142, 0.039, 0.0), _at(0.142, 0.039, 0.05)
    now = 0.0
    for _ in range(30):                     # held still 3 s well above the table: the arm resting, not a touch
        assert t.update(now, high) is None
        now += 0.1
    found = []
    for k in range(30):                     # down, wobbling for the first 0.5 s, then still
        q = {**low, "shoulder_lift": low["shoulder_lift"] + (1.0 if k < 5 and k % 2 else 0.0)}
        found.append(t.update(now, q))
        now += 0.1
    touches = [f for f in found if f]
    assert len(touches) == 1 and found.index(touches[0]) >= 5 + 14      # only once still for the whole window
    assert touches[0]["spot"] == "S6"
    tip = kinematics.pincer_tip(low)
    assert touches[0]["above_table_mm"] == pytest.approx(1000 * (tip[2] - config.table_z(tip[0], tip[1])), abs=0.01)
    for q in [low] * 20 + [_at(0.142, 0.039, 0.005)] * 20:      # lifted 5 mm only: not a new visit
        assert t.update(now, q) is None
        now += 0.1
    for q in [high] * 2 + [low] * 20:                           # lifted clear: the next touch counts
        t.update(now, q)
        now += 0.1
    assert len(t.touches) == 2


def test_the_summary_says_whether_the_touches_are_within_a_millimetre():
    import touch_test
    near = [{"xy": [0.14 + 0.05 * (i % 2), -0.15 + 0.1 * (i // 2)], "above_table_mm": v, "spot": f"S{i}",
             "tip_z": config.table_z(0.14 + 0.05 * (i % 2), -0.15 + 0.1 * (i // 2)) + v / 1000}
            for i, v in enumerate([0.4, -0.6, 0.9, 0.1])]
    ok = touch_test.summarize(near)
    assert ok["within_tolerance"] and "holds" in ok["verdict"]
    assert ok["plane"]["slope_x"] == pytest.approx(config.TABLE_SLOPE_X, abs=0.03)
    off = touch_test.summarize([{**t, "above_table_mm": t["above_table_mm"] + 2.5} for t in near])
    assert not off["within_tolerance"] and "TABLE_Z0" in off["verdict"]
    assert off["suggested_table_z0"] == pytest.approx(config.TABLE_Z0 + 0.00275, abs=1e-5)   # the median, 2.75 mm
    assert touch_test.summarize([])["verdict"] == "no touches"


def test_the_sim_touches_every_spot_and_the_report_reads_the_session_again(tmp_path, monkeypatch, capsys):
    import touch_test
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    touch_test.run.t = 0.0
    summary = touch_test.main(["--sim", "--sim-table-mm", "2"])
    (session,) = tmp_path.iterdir()
    assert session.name.endswith("_touchtest")
    touches = [e for e in read_events(session) if e["type"] == "touch"]
    spots = [s["id"] for s in touch_test.spot_points(sim=True)]
    assert [t["spot"] for t in touches] == spots                       # each spot, labelled by where the tool point was
    for t, s in zip(touches, touch_test.spot_points(sim=True), strict=True):
        tip = kinematics.pincer_tip(_at(*s["xy"], 0.002))               # the hand aims by the tool point: the tip lands ~1 mm off
        assert t["above_table_mm"] == pytest.approx(1000 * (tip[2] - config.table_z(tip[0], tip[1])), abs=0.05)
    assert summary["touches"] == len(spots) and not summary["within_tolerance"]
    assert summary["plane"]["slope_x"] == pytest.approx(config.TABLE_SLOPE_X, abs=0.005)
    capsys.readouterr()
    again = touch_test.main(["--report", str(session)])
    assert again == {k: v for k, v in summary.items()}
