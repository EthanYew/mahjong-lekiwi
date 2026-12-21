"""scripts/touch_test.py: touches captured on a person's key, labelled by spot, and summed up against config's table."""
import sys
from pathlib import Path

import numpy as np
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


def test_the_sim_hand_touches_every_spot_and_the_report_reads_the_session_again(tmp_path, monkeypatch, capsys):
    import touch_test
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    touch_test.run.t = 0.0
    summary = touch_test.main(["--sim", "--by-hand", "--sim-table-mm", "2", "--layout", "even-hand14"])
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
    for argv in ([], ["--by-hand"]):
        with pytest.raises(SystemExit, match="terminal"):
            touch_test.main(argv)


def test_a_capture_with_the_jaws_leaning_is_refused():
    import touch_test
    low = _at(0.142, 0.039, 0.0)
    assert abs(touch_test.lean_deg(low)) < 0.5
    leaning = {**low, "wrist_flex": low["wrist_flex"] + 6.0}
    assert abs(touch_test.lean_deg(leaning)) > touch_test.LEAN_MAX_DEG
    touch, why = touch_test.Touches().capture([leaning] * 5)
    assert touch is None and "lean" in why


def test_the_probe_holds_its_tilt_and_stops_going_down_on_the_mat():
    import touch_test
    q, tilt = kinematics.hover_command(0.15, 0.0, 0.03, 0.0)
    probe = touch_test.Probe(0.15, 0.0, 0.03, tilt, baseline=-0.004)
    leans = []
    for _ in range(40):                                     # 40 mm down in 1 mm steps: the lean never changes
        q, why = probe.move(-0.001)
        leans.append(touch_test.lean_deg(q))
    assert why is None and max(leans) - min(leans) < 0.2
    assert probe.move(-0.001, contact=touch_test.STOP_M)[0] is None        # on the mat: no further down
    assert probe.move(+0.001, contact=touch_test.STOP_M)[0] is not None    # but up is fine
    for _ in range(100):
        probe.move(-0.001)
    tip = kinematics.pincer_tip(probe.command())
    assert tip[2] == pytest.approx(touch_test.floor_z(tip[0], tip[1]), abs=0.0015)                     # the floor


def test_the_sim_gamepad_lowers_onto_every_spot_until_it_rests_on_the_mat(tmp_path, monkeypatch, capsys):
    import touch_test
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    touch_test.run.t = 0.0
    summary = touch_test.main(["--sim", "--sim-table-mm", "3", "--layout", "even-hand14"])
    (session,) = tmp_path.iterdir()
    touches = [e for e in read_events(session) if e["type"] == "touch"]
    spots = [s["id"] for s in touch_test.spot_points(sim=True, name="even-hand14")]
    assert [t["spot"] for t in touches] == spots and summary["touches"] == len(spots)
    for t in touches:
        assert t["mode"] == "gamepad" and t["contact_mm"] >= 1000 * touch_test.CONTACT_M
        assert abs(t["lean_deg"]) < 0.5
        assert t["target_mm"] > 3 - 1000 * touch_test.CONTACT_M - 0.3    # the command never went under the mat past CONTACT_M
        # the sim's mat puts the tip on it where the tool point is: ~1 mm off, as the hand's aim
        assert t["above_table_mm"] == pytest.approx(3.0, abs=1.5)


def test_the_left_stick_moves_out_and_to_the_right_only_off_the_mat_and_settles_after(tmp_path, monkeypatch):
    import touch_test
    from mahjong import sim
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    arm = sim.connect(tiles=[])["arm"]
    touch_test.sim_mat(arm, 0.0)
    status, seen, logged = {}, [], []
    script = [{"ly": 1.0}] * 20 + [{}] * 2 + [{"lx": 1.0}] * 20 + [{}] * 2 + [{"ry": -1.0}] * 60 + [{"ly": 1.0}] * 5

    class Pad:
        def read(self, dt):
            seen.append(status["xy"])
            return script.pop(0) if script else {}

    settles = []
    monkeypatch.setattr(touch_test.Probe, "settle", lambda self, a: settles.append((self.x, self.y)))
    t = {"now": 0.0}
    spot = {"id": "S6", "xy": [0.142, 0.039]}
    touch_test.run_pad(arm, _Session(), [spot], Pad(), lambda: [] if script else ["q"], clock=lambda: t["now"],
                       sleep=lambda s: t.update(now=t["now"] + s), log=logged.append, status=status, live=False)
    start, out, right, low = seen[0], seen[21], seen[43], seen[-1]
    radial = np.subtract(out, start)
    assert radial[0] > 0.005 and np.dot(radial, start - np.array([kinematics.SHOULDER_PAN_X, 0])) > 0     # away from the shoulder
    assert np.subtract(right, out)[1] < -0.005                       # the robot's right: -y
    assert len(settles) == 3                                         # on arrival, then once after each move
    assert low == seen[-6] and any("raise the jaws" in line for line in logged)    # low over the mat: the stick does nothing


def _lower_up_and_down_again(monkeypatch, tmp_path):
    """The sim arm (its servos' deadband modelled) over S6 with the mat 2 mm up: down to 10 mm over it, up 3 mm by D-pad,
    then down by D-pad: (the tip's height over config's table when contact first shows, the touches' contact)."""
    import touch_test
    from mahjong import sim
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    arm = sim.connect(tiles=[])["arm"]
    touch_test.sim_mat(arm, 2.0)
    status, state = {}, {"phase": "down", "ups": 0, "tick": 0, "first": None}

    class Pad:
        def read(self, dt):
            state["tick"] += 1
            if status["contact_m"] >= touch_test.CONTACT_M and state["phase"] == "again":
                state["first"] = state["first"] or status["above_m"]
                state["phase"] = "done"
            if state["phase"] == "down":
                if status["above_m"] > 0.012:
                    return {"ry": -1.0}
                state["phase"] = "up"
            if state["phase"] == "up":
                if state["ups"] < 12:
                    state["ups"] += 1
                    return {"fine": 1 if state["ups"] % 2 else 0}
                state["phase"] = "again"
            if state["phase"] == "again":
                return {"fine": -1 if state["tick"] % 2 else 0}
            return {}
    t = {"now": 0.0}
    touch_test.run_pad(arm, _Session(), [{"id": "S6", "xy": [0.142, 0.039]}], Pad(),
                       lambda: ["q"] if state["phase"] == "done" or state["tick"] > 2000 else [], clock=lambda: t["now"],
                       sleep=lambda s: t.update(now=t["now"] + s), log=lambda *a: None, status=status, live=False)
    return state["first"]


def test_going_up_and_down_again_doesnt_read_as_the_mat_before_the_jaws_reach_it(monkeypatch, tmp_path):
    first = _lower_up_and_down_again(monkeypatch, tmp_path)     # the deadband holds the arm, but below the baseline
    assert first is not None and first == pytest.approx(0.002 + 0.001, abs=0.0015)     # at the mat (+1 mm: the sim's aim)


def test_descent_stops_before_the_command_passes_the_mat_where_the_sag_is_small():
    import touch_test
    probe = touch_test.Probe(0.15, 0.0, 0.0, 0, baseline=-0.002)        # 2 mm of sag: the command meets the mat at 2 mm
    assert probe.stop_m() == pytest.approx(0.002)
    assert probe.move(-0.0005, contact=0.0021)[0] is None
    assert touch_test.Probe(0.15, 0.0, 0.0, 0, baseline=-0.0002).stop_m() == touch_test.CONTACT_M
    assert touch_test.Probe(0.15, 0.0, 0.0, 0, baseline=-0.009).stop_m() == touch_test.STOP_M


def test_the_arrival_tilt_is_the_one_that_gives_the_arms_command():
    import touch_test
    for tilt in (0, -2, 3):
        q, _ = kinematics.hover_command(0.2, 0.05, 0.03, 0.0, tilt_deg=tilt)
        assert touch_test.arrival_tilt(0.2, 0.05, 0.03, q) == tilt


def test_arriving_levels_the_jaws_the_sag_tipped(monkeypatch, tmp_path):
    import touch_test
    from mahjong import sim
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    arm = sim.connect(tiles=[])["arm"]
    spot = {"id": "S13", "xy": [0.199, -0.133]}
    hover = arm.hover(*spot["xy"], touch_test.PROBE_HOVER_M, touch_test.PROBE_HOVER_M, 0.0, log=lambda *a: None)
    before = touch_test.lean_deg(arm.measured())
    assert hover is not None and abs(before) > 2 * touch_test.LEVEL_WITHIN_DEG      # the sim's sag tips them, as the arm's
    probe = touch_test.arrive(arm, spot, log=lambda *a: None)
    assert abs(touch_test.lean_deg(arm.measured())) <= touch_test.LEVEL_WITHIN_DEG
    assert probe.tilt != 0 and probe.lean == pytest.approx(touch_test.lean_deg(arm.measured()), abs=0.05)


def test_after_a_sideways_move_the_way_down_shows_no_contact_until_the_mat(monkeypatch, tmp_path):
    """20261221_202558_touchtest: a settle that went up 20 mm and came back only 10 took its baseline with the servos'
    slack not taken up, and the rest of the way down read as 4.3 mm of contact, 35 mm over the mat. The sim's slack doesn't
    reproduce that (a move up and back the same way ends where it began there, however short), so this checks the way down
    after a sideways move, not the settle's length: SETTLE_RISE_M is set from the arm's slack, ~15 mm at the tip."""
    import touch_test
    from mahjong import sim
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    arm = sim.connect(tiles=[])["arm"]
    # the arm's own slack (sim_twin/assets/servo.json: the lift 3.0 deg under its command, 2.6 deg of band; the elbow 1.5,
    # 1.8), wider than the toy sim's, which a short settle gets away with
    arm.robot._band = lambda: {"shoulder_lift": (1.7, 4.3), "elbow_flex": (0.6, 2.4)}
    touch_test.sim_mat(arm, 2.0)
    status, seen, state = {}, [], {"phase": "side", "n": 0}

    class Pad:
        def read(self, dt):
            state["n"] += 1
            if state["phase"] == "side":
                if state["n"] < 15:
                    return {"ly": 1.0}
                state["phase"] = "down"
                return {}
            seen.append((status["above_m"], status["contact_m"]))
            if status["contact_m"] >= touch_test.CONTACT_M or state["n"] > 1500:
                state["phase"] = "done"
                return {}
            return {"ry": -1.0} if status["above_m"] > 0.012 else {"fine": -1 if state["n"] % 2 else 0}
    t = {"now": 0.0}
    touch_test.run_pad(arm, _Session(), [{"id": "S6", "xy": [0.142, 0.039]}], Pad(),
                       lambda: ["q"] if state["phase"] == "done" else [], clock=lambda: t["now"],
                       sleep=lambda s: t.update(now=t["now"] + s), log=lambda *a: None, status=status, live=False)
    above, contact = seen[-1]
    assert contact >= touch_test.CONTACT_M and above == pytest.approx(0.003, abs=0.0015)     # at the mat (+1: the sim's aim)
    assert max(c for a, c in seen if a > 0.008) < touch_test.CONTACT_M                          # nothing in the air


def test_settle_and_leveling_give_up_quietly_where_the_ik_cant_follow(monkeypatch):
    import touch_test
    from mahjong import sim
    arm = sim.connect(tiles=[])["arm"]
    probe = touch_test.Probe(0.15, 0.0, 0.03, 0, baseline=-0.004)
    monkeypatch.setattr(touch_test, "lean_deg", lambda joints, tilt_deg=0: None)
    assert probe.level_tilt(2.0) is None                       # no lean to measure the rate by
    monkeypatch.setattr(touch_test.Probe, "command", lambda self, x=None, y=None, offset=None: None)
    sent = len(arm.robot.sent)
    assert probe.settle(arm) is None and len(arm.robot.sent) == sent     # nothing to settle to: nothing sent


def test_the_floor_is_the_last_touched_mat_less_5_mm_where_it_was_measured_and_config_less_10_elsewhere(tmp_path):
    import json

    import touch_test
    path = tmp_path / "touched.json"
    path.write_text(json.dumps({"readings_plane": {"z0": -0.08, "slope_x": 0.0, "slope_y": 0.0},
                                "region_base_m": {"x": [0.13, 0.20], "y": [-0.15, 0.11]}}))
    touched = touch_test.touched_plane(path)
    assert touch_test.floor_z(0.16, 0.0, touched) == pytest.approx(-0.085)                    # inside: the mat less 5 mm
    assert touch_test.floor_z(0.30, 0.0, touched) == pytest.approx(config.table_z(0.30, 0.0) - touch_test.LOWEST_M)
    assert touch_test.touched_plane(tmp_path / "none.json") is None
    real = touch_test.touched_plane()                                    # the one in the repo, as the script reads it
    assert real is not None and touch_test.floor_z(0.16, 0.0, real) >= config.table_z(0.16, 0.0) - touch_test.LOWEST_M
    assert touch_test.floor_z(0.16, 0.0) == pytest.approx(config.table_z(0.16, 0.0) - touch_test.LOWEST_M)   # none given
    probe = touch_test.Probe(0.16, 0.0, 0.03, 0, baseline=-0.004, touched=touched)
    for _ in range(200):
        probe.move(dz=-0.001)
    tip = kinematics.pincer_tip(probe.command())
    assert tip[2] == pytest.approx(-0.085, abs=0.0015)                                  # the probe stops at that floor
