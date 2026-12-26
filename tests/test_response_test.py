"""scripts/response_test.py: plans checked before they're sent, the arm read through them, and delays read back right."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from mahjong import config, kinematics
from mahjong.session import read_events

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

LIMITS = {**{j: (-170.0, 170.0) for j in config.ARM_JOINTS}, "gripper": (0.0, 100.0)}


def _hover(x=0.16, y=0.0, up=0.10):
    return kinematics.hover_command(x, y, up, 26.8)[0]


class _Session:
    def __init__(self, folder):
        self.dir, self.events = folder, []

    def event(self, type, **fields):
        self.events.append({"type": type, **fields})


class _LateArm:
    """Readings answer a command `late` s after it and stop `band` short of it; time passes on each read."""
    recoveries = 0

    def __init__(self, start, late, band):
        self.robot = types.SimpleNamespace(bus=types.SimpleNamespace(sync_read=lambda r, motors, normalize: {"gripper": 1}))
        self.now, self.late, self.band, self.sent, self.reading = 0.0, late, band, [(-9.0, start)], dict(start)

    def joint_limits(self):
        return LIMITS

    def send(self, q):
        self.sent.append((self.now, dict(q)))

    def _io(self, what, call):
        return call()

    def commanded(self):
        return dict(self.sent[-1][1])

    def measured(self):
        for t, q in self.sent:
            if t + self.late <= self.now:
                for j in config.JOINTS:
                    e = q[j] - self.reading[j]
                    if abs(e) > self.band:
                        self.reading[j] += e - np.sign(e) * self.band
        self.sent = self.sent[-30:]
        return dict(self.reading)


def _runner(rt, arm, tmp_path, stop=lambda: False):
    def sleep(s):
        arm.now += s
    return rt.Runner(arm, _Session(tmp_path), stop, clock=lambda: arm.now, sleep=sleep, read_s=0.004, log=lambda *a: None)


def test_the_whole_run_on_the_simulated_arm(tmp_path, monkeypatch, capsys):
    import response_test as rt
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    summary = rt.main(["--sim", "--layout", "even-hand14"])
    (session,) = tmp_path.iterdir()
    events = read_events(session)
    done = [e for e in events if e["type"] == "response"]
    assert not [e for e in events if e["type"] in ("response_skipped", "response_void", "response_stopped")]
    assert {e["part"] for e in done} == {*rt.PARTS, "tile_held"}
    assert all(h["reads"] > 5 for h in summary["tile"])               # on the tile each time, and lifted on the last
    assert {(e["spot"], e["joint"]) for e in done if e["part"] == "joints"} == {(s, j) for s in rt.PLACES for j in config.ARM_JOINTS}
    assert set(summary["joints"]) == set(config.JOINTS) and len(summary["tile"]) == len(rt.CLOSES)
    assert summary["camera_delay_ms"] is None                        # the sim's camera is blank: no delay made up
    assert rt.report(session) == summary


def test_a_delay_and_a_dead_zone_are_read_back(tmp_path):
    import response_test as rt
    start = _hover()
    arm = _LateArm(start, late=0.080, band=0.8)
    plan = rt.joint_plan(start, "wrist_flex")
    record = _runner(rt, arm, tmp_path).play(plan, "joints", rep=0)
    by_size = {}
    for m in plan.moves:
        by_size.setdefault((round(abs(m["to"] - m["from"]), 1), m["rate"]), []).append(rt.answer(record, m))
    assert all(a["delay_ms"] is None for a in by_size[(0.5, None)][:1])            # inside the dead zone
    assert np.median([a["delay_ms"] for a in by_size[(4.0, None)]]) == pytest.approx(80, abs=8)
    up = by_size[(rt.RAMP_DEG, rt.RAMP_DEG_S)][0]
    assert up["speed"] == pytest.approx(rt.RAMP_DEG_S, abs=1.5)
    assert up["behind"] == pytest.approx(0.8 + 0.080 * rt.RAMP_DEG_S, abs=0.6)


def test_a_plan_that_goes_low_far_or_fast_is_refused_and_nothing_is_sent(tmp_path):
    import response_test as rt
    start = _hover()
    assert rt.check_plan(rt.joint_plan(start, "shoulder_lift").commands, LIMITS) is None
    assert "in one command" in rt.check_plan([start, {**start, "elbow_flex": start["elbow_flex"] + 9}], LIMITS)
    assert "limits" in rt.check_plan([start, {**start, "gripper": -3.0}], LIMITS)
    low = _hover(up=0.032)
    way = rt.raising(low, "shoulder_lift")
    assert "grasp point" in rt.check_plan([low, {**low, "shoulder_lift": low["shoulder_lift"] - 3 * way}], LIMITS)
    arm = _LateArm(low, 0.0, 0.0)
    runner = _runner(rt, arm, tmp_path)
    assert runner.play(rt.joint_plan(low, "shoulder_lift"), "joints", rep=0) is None
    assert len(arm.sent) == 1 and runner.session.events[0]["type"] == "response_skipped"


def test_the_gripper_never_turns_back_faster_than_the_hold():
    import response_test as rt
    c = np.array([q["gripper"] for q in rt.jaws_plan(_hover()).commands])
    d = np.sign(np.diff(c))
    moves = np.flatnonzero(d)
    turns = [b - a for a, b in zip(moves[:-1], moves[1:], strict=True) if d[a] != d[b]]
    assert min(turns) >= rt.HOLD_S * rt.HZ - 1


def test_the_ramp_goes_the_way_that_raises_the_jaws():
    import response_test as rt
    start = _hover()
    for joint in ("shoulder_lift", "elbow_flex", "wrist_flex"):
        top = {**start, joint: start[joint] + rt.raising(start, joint) * rt.RAMP_DEG}
        assert kinematics.pincer_tip(top)[2] > kinematics.pincer_tip(start)[2]


def test_esc_stops_before_the_next_command(tmp_path):
    import response_test as rt
    start = _hover()
    arm, looks = _LateArm(start, 0.0, 0.0), []

    def stop():
        looks.append(1)
        return len(looks) > 20
    with pytest.raises(rt.Stopped):
        _runner(rt, arm, tmp_path, stop).play(rt.jaws_plan(start), "jaws", rep=0)
    assert not list(tmp_path.glob("moves/*.npz"))


def test_esc_with_the_tile_in_the_air_sets_it_down_and_opens_first(tmp_path, monkeypatch):
    import response_test as rt
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    play, robots = rt.Runner.play, []

    def stopped_while_held(self, plan, part, **about):
        if part == "tile_held":
            robots.append((self.arm.robot, self.arm.robot.holding, len(self.arm.robot.sent)))
            raise rt.Stopped
        return play(self, plan, part, **about)
    monkeypatch.setattr(rt.Runner, "play", stopped_while_held)
    rt.main(["--sim", "--layout", "even-hand14", "--parts", "tile"])
    (robot, held, n), = robots
    after = robot.sent[n:]
    opened = next(q for q in after if q["gripper"] > 20)
    assert held and not robot.holding and kinematics.tip_clearance(opened) < 0.015


def test_the_way_down_to_the_tile_never_stops_for_a_mat_felt_in_the_air(tmp_path, monkeypatch):
    """20261226_210428_response: after a raise and a sideways move the servos' sag read as 2.4 mm of contact, high in the air, and
    the jaws couldn't be lowered onto the tile."""
    import response_test as rt
    import touch_test
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr(touch_test.Probe, "contact", lambda self, measured, commanded: 0.0024)
    monkeypatch.setattr(touch_test.Probe, "stop_m", lambda self: 0.002)
    read, reads = rt.SimPad.read, []

    def sideways_first(self, dt):
        reads.append(dict(self.status))
        assert len(reads) < 3000, "never got down to the tile"
        return {"ly": 0.5} if len(reads) < 10 else read(self, dt)
    monkeypatch.setattr(rt.SimPad, "read", sideways_first)
    rt.main(["--sim", "--layout", "even-hand14", "--parts", "tile"])
    assert min(r["above_m"] for r in reads if r) < 0.010
    events = [json.loads(line) for line in next(tmp_path.glob("*_response/events.jsonl")).read_text().splitlines()]
    assert any(e["type"] == "response" and e["part"] == "tile" for e in events)


@pytest.mark.parametrize("how", ["lost", "ctrl-c"])
def test_a_close_cut_short_opens_the_jaws_before_the_arm_goes_anywhere(tmp_path, monkeypatch, how):
    import response_test as rt
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    robots = []

    def cut_short(self, plan, part, **about):
        self.arm.move_to({"gripper": 0.0}, 0.5)
        robots.append((self.arm.robot, self.arm.robot.holding, len(self.arm.robot.sent)))
        if how == "ctrl-c":
            raise KeyboardInterrupt
    monkeypatch.setattr(rt.Runner, "play", cut_short)
    rt.main(["--sim", "--layout", "even-hand14", "--parts", "tile"])
    robot, held, n = robots[0]
    after = robot.sent[n:]
    k = next(i for i, q in enumerate(after) if q["gripper"] > 20)
    assert held and all(kinematics.tip_clearance(q) < 0.015 for q in after[:k + 1])
    grip = np.diff([q["gripper"] for q in after[:k + 1]])
    assert grip.max() < 3                                        # let go gradually, not in one command


def test_esc_while_letting_go_after_a_lost_arm_still_opens_the_jaws_on_the_mat(tmp_path, monkeypatch):
    import response_test as rt
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    robots = []

    def lost(self, plan, part, **about):
        self.arm.move_to({"gripper": 0.0}, 0.5)
        robots.append((self.arm.robot, len(self.arm.robot.sent)))
        n = len(self.arm.robot.sent)
        self.stop = lambda: len(self.arm.robot.sent) > n + 10       # pressed on the way back down
    monkeypatch.setattr(rt.Runner, "play", lost)
    rt.main(["--sim", "--layout", "even-hand14", "--parts", "tile"])
    (robot, n), = robots
    after = robot.sent[n:]
    k = next(i for i, q in enumerate(after) if q["gripper"] > 20)
    assert not robot.holding and all(kinematics.tip_clearance(q) < 0.015 for q in after[:k + 1])
    assert "response_stopped" in {e["type"] for e in read_events(next(tmp_path.iterdir()))}


def test_esc_stops_the_arm_on_its_way_between_places(tmp_path, monkeypatch):
    import response_test as rt

    from mahjong import sim
    arm = sim.connect(tiles=[])["arm"]
    pressed = [False]
    runner = rt.Runner(arm, _Session(tmp_path), lambda: pressed[0], log=lambda *a: None)
    n = len(arm.robot.sent)
    send = arm.robot.send_action

    def press_later(action):
        pressed[0] = len(arm.robot.sent) > n + 5
        return send(action)
    monkeypatch.setattr(arm.robot, "send_action", press_later)
    with pytest.raises(rt.Stopped), runner.stoppable():
        arm.hover(0.16, 0.0, 0.1, 0.1, 26.8, log=lambda *a: None)
    assert len(arm.robot.sent) <= n + 8
    arm.rest()                                                   # and the way back isn't stopped again
    assert arm.is_at_rest()


def test_a_move_the_arm_was_lost_during_does_not_count(tmp_path):
    import response_test as rt
    arm = _LateArm(_hover(), 0.0, 0.0)
    runner = _runner(rt, arm, tmp_path)
    send = arm.send

    def lossy(q):
        arm.recoveries = 1
        send(q)
    arm.send = lossy
    assert runner.play(rt.joint_plan(_hover(), "shoulder_pan"), "joints", rep=0) is None
    assert runner.session.events[-1]["type"] == "response_void"


def test_the_camera_delay_is_the_pictures_lag_behind_the_reading():
    import response_test as rt
    start = _hover()
    plan = rt.camera_plan(start)
    t = np.arange(0, len(plan.commands) / rt.HZ, 0.01)
    at = np.minimum((t * rt.HZ).astype(int), len(plan.commands) - 1)
    pan = np.array([c["shoulder_pan"] for c in plan.commands])
    readings = np.tile([start[j] for j in config.JOINTS], (len(t), 1))
    readings[:, 0] = pan[at]
    late = pan[np.maximum(at - 3, 0)]                                   # 3 steps of 1/30 s
    frames = np.stack([np.full((12, 16), 100 + 20 * (v - pan[0]), np.uint8) for v in late])
    record = {"t_command": np.arange(len(plan.commands)) / rt.HZ, "t_reading": t, "readings": readings, "t_frame": t, "frames": frames}
    delays = rt.camera_delay_ms(record, plan.moves)
    assert len(delays) == rt.CAMERA_STEPS and np.median(delays) == pytest.approx(100, abs=12)


def test_unknown_parts_are_refused_before_anything_connects(monkeypatch):
    import response_test as rt

    from mahjong import hardware
    monkeypatch.setattr(hardware, "connect", lambda *a, **k: pytest.fail("connected"))
    with pytest.raises(SystemExit):
        rt.main(["--parts", "jaws,feet"])
