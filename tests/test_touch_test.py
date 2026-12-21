"""scripts/touch_test.py: touches captured on a person's key, labelled by spot, and summed up against config's table."""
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


def test_a_touch_is_captured_only_on_the_key_and_only_when_still_on_the_mat():
    import touch_test
    t = touch_test.Touches([{"id": "S6", "xy": [0.142, 0.039]}])
    low, high = _at(0.142, 0.039, 0.0), _at(0.142, 0.039, 0.05)
    touch, why = t.capture([high] * 5)                  # still but in the air: refused
    assert touch is None and "not on the mat" in why
    wobble = [{**low, "shoulder_lift": low["shoulder_lift"] + (1.0 if k % 2 else 0.0)} for k in range(5)]
    touch, why = t.capture(wobble)                      # on the mat but moving: refused
    assert touch is None and "moved" in why
    touch, why = t.capture([low] * 5)
    assert why is None and touch["n"] == 1 and touch["spot"] == "S6"
    tip = kinematics.pincer_tip(low)
    assert touch["above_table_mm"] == pytest.approx(1000 * (tip[2] - config.table_z(tip[0], tip[1])), abs=0.01)
    assert t.capture([low] * 5)[0]["n"] == 2            # the same spot again counts: the spread
    assert t.undo()["n"] == 2 and [x["n"] for x in t.touches] == [1]
    assert t.capture([low] * 5)[0]["n"] == 3            # numbers aren't reused after an undo


class _Arm:
    def __init__(self, readings):
        self.readings = readings

    def measured(self):
        return self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]


class _Session:
    def __init__(self):
        self.events = []

    def event(self, kind, **fields):
        self.events.append({"type": kind, **fields})


def test_nothing_is_captured_until_the_key_however_long_the_arm_rests_on_the_mat():
    import touch_test
    low = _at(0.142, 0.039, 0.0)
    keys = [[]] * 40 + [[" "]] + [[]] * 8 + [["u"]] + [[" "]] + [[]] * 8 + [["q"]]
    session = _Session()
    t = {"now": 0.0}

    class Hand:
        def move(self):
            pass
    summary = touch_test.run(_Arm([low]), session, [{"id": "S6", "xy": [0.142, 0.039]}], lambda: keys.pop(0),
                             clock=lambda: t["now"], sleep=lambda s: t.update(now=t["now"] + s), hand=Hand(),
                             log=lambda *a: None)
    kinds = [e["type"] for e in session.events]
    assert kinds == ["touch", "touch_undone", "touch", "touch_summary"]   # 4 s on the mat captured nothing by itself
    assert summary["touches"] == 1 and [e.get("n") for e in session.events[:3]] == [1, 1, 2]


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
    summary = touch_test.main(["--sim", "--sim-table-mm", "2", "--layout", "even-hand14"])
    (session,) = tmp_path.iterdir()
    assert session.name.endswith("_touchtest")
    touches = [e for e in read_events(session) if e["type"] == "touch"]
    spots = [s["id"] for s in touch_test.spot_points(sim=True, name="even-hand14")]
    assert spots and all(s["id"].startswith("S") for s in touch_test.spot_points(sim=True, name="even-hand14"))
    assert [t["spot"] for t in touches] == spots                       # each spot, labelled by where the tool point was
    for t, s in zip(touches, touch_test.spot_points(sim=True, name="even-hand14"), strict=True):
        tip = kinematics.pincer_tip(_at(*s["xy"], 0.002))               # the hand aims by the tool point: the tip lands ~1 mm off
        assert t["above_table_mm"] == pytest.approx(1000 * (tip[2] - config.table_z(tip[0], tip[1])), abs=0.05)
    assert summary["touches"] == len(spots) and not summary["within_tolerance"]
    assert summary["plane"]["slope_x"] == pytest.approx(config.TABLE_SLOPE_X, abs=0.005)
    capsys.readouterr()
    again = touch_test.main(["--report", str(session)])
    assert again == {k: v for k, v in summary.items()}


def test_the_report_leaves_out_touches_taken_back(tmp_path, capsys):
    import json

    import touch_test
    low = _at(0.142, 0.039, 0.0)
    t = touch_test.Touches()
    first, second = t.capture([low])[0], t.capture([low])[0]
    folder = tmp_path / "s"
    folder.mkdir()
    (folder / "events.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"type": "touch", "t": 0, **first}, {"type": "touch", "t": 1, **second}, {"type": "touch_undone", "t": 2, "n": 2}]) + "\n")
    assert touch_test.report(folder)["touches"] == 1


def test_on_the_arm_without_a_terminal_it_refuses_before_connecting(monkeypatch):
    import touch_test

    from mahjong import hardware
    monkeypatch.setattr(hardware, "connect", lambda *a, **k: pytest.fail("connected with no keys to capture by"))
    monkeypatch.setattr(sys, "stdin", open("/dev/null"))
    monkeypatch.setattr(touch_test, "spot_points", lambda sim, name: [])
    with pytest.raises(SystemExit, match="terminal"):
        touch_test.main([])
