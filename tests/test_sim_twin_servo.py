"""sim_twin/servo.py: the real servos' deadband, which the twin's arm answers with from round 2."""
import json

import numpy as np
import pytest

from mahjong import config
from sim_twin import probe, servo

PARAMS = {"shoulder_pan": {"band": 1.0, "lean": 0.0, "rate": 0.5},
          "elbow_flex": {"band": 1.0, "lean": 2.0, "rate": 1.0}}


def test_a_reading_stays_inside_the_band_and_settles_at_its_edge():
    s = servo.Servo(PARAMS, {"shoulder_pan": 0.0, "elbow_flex": 0.0, "gripper": 30.0})
    assert s.step({"shoulder_pan": 0.9, "elbow_flex": -2.9, "gripper": 10.0}) == \
        {"shoulder_pan": 0.0, "elbow_flex": 0.0, "gripper": 10.0}       # pan inside its band; elbow leans +2: inside
    for _ in range(40):
        r = s.step({"shoulder_pan": 5.0, "elbow_flex": 5.0, "gripper": 10.0})
    assert r["shoulder_pan"] == pytest.approx(4.0)          # stops a band short
    assert r["elbow_flex"] == pytest.approx(6.0)            # command plus lean, a band short
    assert s.step({"shoulder_pan": 4.5, "elbow_flex": 5.0, "gripper": 10.0})["shoulder_pan"] == pytest.approx(4.0)


def test_simulate_runs_every_grid_point_and_stops_at_each_attempts_end():
    cmd = np.array([[2.0, 2.0], [2.0, np.nan], [2.0, np.nan]])
    sim = servo.simulate(cmd, np.zeros(2), np.array([0.0, 1.0]), np.zeros(2), np.array([1.0, 1.0]))
    assert sim.shape == (3, 2, 2)
    assert list(sim[1, :, 0]) == [2.0, 1.0] and list(sim[2, :, 1]) == [2.0, 1.0]      # held after its end
    one = servo.Servo({"shoulder_pan": {"band": 1.0, "lean": 0.0, "rate": 1.0}}, {"shoulder_pan": 0.0})
    assert one.step({"shoulder_pan": 2.0})["shoulder_pan"] == sim[1, 1, 0]


def test_the_fit_recovers_a_known_servo_from_its_own_traces(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    truth = {j: {"band": 0.0, "lean": 0.0, "rate": 1.0} for j in servo.JOINTS}
    truth["shoulder_pan"] = {"band": 1.2, "lean": 0.0, "rate": 0.3}
    truth["elbow_flex"] = {"band": 1.8, "lean": 1.5, "rate": 0.5}
    rows = []
    for _ in range(4):
        commands = np.cumsum(rng.normal(0, 0.4, (120, 6)), axis=0)
        s = servo.Servo(truth, dict(zip(config.JOINTS, commands[0], strict=True)))
        states = [commands[0]]
        for c in commands[:-1]:
            r = s.step(dict(zip(config.JOINTS, c, strict=True)))
            states.append([r[j] for j in config.JOINTS])
        rows.append((np.array(states), commands))
    for joint in ("shoulder_pan", "elbow_flex"):
        got, err = servo.fit_joint(rows, joint)
        assert got == truth[joint] and err == pytest.approx(0.0, abs=1e-9)
    report = servo.check(rows, {**truth}, "shoulder_pan")
    assert report["servo"] == pytest.approx(0.0, abs=1e-9) and report["follow"] > 0.1


def test_the_committed_fit_has_every_arm_joint_and_beats_the_probes_stand_ins():
    fitted = json.loads(servo.SERVO_JSON.read_text())
    assert set(fitted["params"]) == set(config.ARM_JOINTS)
    for joint, r in fitted["check"].items():
        assert r["servo"] < min(r["follow"], r["lag6"]), joint


def test_the_probe_s_servo_arm_is_the_same_model():
    state = np.zeros(6)
    command = np.array([0.9, 0.0, 3.0, 0.0, 0.0, 20.0])
    out = probe.arm_step("servo", state, [command], 0, np.zeros(6), PARAMS)
    s = servo.Servo(PARAMS, dict(zip(config.JOINTS, state, strict=True)))
    assert list(out) == [s.step(dict(zip(config.JOINTS, command, strict=True)))[j] for j in config.JOINTS]


def session(path, rows):
    """A session folder of v13 attempts: rows of (state, action), steps x 6."""
    events = []
    for k, (state, action) in enumerate(rows):
        d = path / f"{k:03}"
        d.mkdir(parents=True)
        np.savez(d / "act_trace.npz", state=state, action=action, anchor=state[0])
        events.append({"type": "attempt", "policy": servo.POLICY, "spot": f"S{k + 1}", "attempt_dir": d.name})
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))


def test_the_fit_command_writes_the_json_from_two_sessions(tmp_path, monkeypatch, capsys):
    t = np.linspace(0, 6, 40)[:, None]
    commands = np.hstack([3 * np.sin(t + k) for k in range(6)])
    states = np.vstack([commands[:1], commands[:-1]])              # a servo that follows a step later
    for name in (servo.FIT_ON, servo.CHECK_ON):
        session(tmp_path / name, [(states, commands)])
    monkeypatch.setattr(servo, "SERVO_JSON", tmp_path / "servo.json")
    monkeypatch.setattr("sys.argv", ["servo", "fit", "--sessions", str(tmp_path)])
    servo.main()
    got = servo.load(tmp_path / "servo.json")
    assert got["shoulder_pan"] == {"band": 0.0, "lean": 0.0, "rate": 1.0} and "wrote" in capsys.readouterr().out
