"""Gate 1's replay: the measured motors, and what an attempt is replayed with (the Isaac side runs only in its own venv)."""
import json

import numpy as np
import pytest

from mahjong import config
from sim_twin import servo_response as sr
from sim_twin.rl import replay_real as rr

P = (0.06, 0.5, 0.0, 25.0, sr.NO_TOP)


def test_a_motor_waits_out_its_dead_time_and_stops_at_its_band():
    t, r = sr.simulate(np.array([0.0, 0.1]), np.array([0.0, 4.0]), 0.0, 1.0, P)
    assert (r[t < 0.158] == 0).all() and r[-1] == pytest.approx(3.5, abs=0.01)
    _, still = sr.simulate(np.array([0.0, 0.1]), np.array([0.0, 0.4]), 0.0, 1.0, P)
    assert (still == 0).all()                           # inside the band: a small step moves nothing


def test_a_fit_finds_the_motor_that_made_the_readings():
    tc = np.arange(0, 1.5, 1 / 30)
    moves = []
    for a, b in ((0, 4), (4, 1), (1, 9), (9, 0)):
        c = np.where(tc < 0.3, a, b).astype(float)
        moves.append((tc, c, *sr.simulate(tc, c, a, 1.5, P)))
    assert np.abs(sr.errors(moves, sr.fit(moves, "gripper"))).mean() < 0.1


def test_the_saved_motors_met_gate_1s_limits():
    saved = json.loads(sr.ASSET.read_text())["motors"]
    assert list(saved) == list(config.JOINTS) and all(len(v) == 6 for v in sr.table().values())
    assert all(m["check"]["median"] <= (2.0 if j == "gripper" else 1.0) for j, m in saved.items())


def session(tmp_path, scans, ok=True, held=9.8):
    """A bench folder with one attempt begun at 12:00:10. scans: [(time, [xy])]"""
    events = [{"type": "session_start", "time": "2026-12-26T12:00:00"}]
    events += [{"type": "detections", "time": f"2026-12-26T{t}", "tiles": [{"xy": p, "confidence": 0.9} for p in xy]} for t, xy in scans]
    events.append({"type": "attempt", "time": "2026-12-26T12:00:40", "attempt_dir": "001_120010_back", "detection_xy": [0.15, 0.0],
                   "spot": "S7", "policy": "v18", "success": ok})
    (tmp_path / "001_120010_back").mkdir(parents=True)
    q = np.zeros((5, 6))
    q[-1, 5] = held
    np.savez(tmp_path / "001_120010_back" / "act_trace.npz", state=q, action=q)
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    return tmp_path


def test_an_attempt_takes_the_last_scan_before_it_that_saw_its_tile(tmp_path):
    s = session(tmp_path, [("12:00:02", [[0.20, 0.0], [0.151, 0.0], [0.152, 0.004]]), ("12:00:08", [[0.20, 0.0]]),
                           ("12:00:35", [[0.15, 0.0], [0.30, 0.0]])])
    tiles = rr.attempts(s)[0]["tiles"]
    assert np.allclose(tiles, [[0.151, 0.0], [0.20, 0.0]])      # the one picked first, read once; not the scan after the pickup


def test_an_attempt_no_scan_saw_is_skipped(tmp_path, capsys):
    assert rr.attempts(session(tmp_path, [("12:00:02", [[0.20, 0.0]])])) == [] and "skipped" in capsys.readouterr().out


def test_the_jaws_opening_comes_from_the_sessions_good_picks_only(tmp_path):
    scan = [("12:00:02", [[0.15, 0.0]])]
    good, bad = rr.attempts(session(tmp_path / "a", scan)), rr.attempts(session(tmp_path / "b", scan, ok=False, held=0.3))
    bad[0]["session"] = "a"
    assert rr.held_shift(good + bad) == pytest.approx([rr.HELD_SIM_PCT - 9.8] * 2)


def test_the_gate_counts_picks_and_misses_apart(capsys):
    row = {"session": "s", "name": "001", "spot": "S7", "policy": "v18", "held_arm": 9.8, "held_sim": 9.7, "up_mm": 100.0, "neighbour_mm": 0.0,
           "unstable": 0, "joint_rms": []}
    got = rr.verdicts([{**row, "ok": True, "picked": 0.9}, {**row, "ok": False, "picked": 0.9}, {**row, "ok": False, "picked": 0.5}], 32)
    assert got == {"good": 1, "good_picked": 1, "misses": 2, "misses_missed": 1}


def test_a_grip_is_its_lifted_close_the_way_up_and_the_hold(tmp_path):
    """Three closes, the last lifted: only that one is replayed, once for each height, and the reading in the air says how it ended."""
    events = [{"type": "response", "part": "tile", "file": f"{n}.npz", "spot": "S7", "close": n} for n in range(3)]
    events.append({"type": "response", "part": "tile_held", "file": "held.npz", "spot": "S7", "close": 2})
    t = np.arange(0, 1, 0.01)
    for name, lift, grip in (("0", 0, 7.0), ("1", 0, 7.0), ("2", 0, 7.6), ("held", 10, 0.3)):
        q = np.zeros((len(t), 6))
        q[:, 1], q[:, 5] = lift, grip
        np.savez(tmp_path / f"{name}.npz", t_reading=t, readings=q, t_command=t, commands=q)
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    low, high = rr.grips(tmp_path, (0.0, 4.0))
    assert not low["ok"] and low["gripped"] == pytest.approx(7.6) and (low["higher"], high["higher"]) == (0.0, 4.0)
    up = low["readings"][:, 1]
    assert up[0] == 0 and up[-1] == 10 and (np.diff(up) >= 0).all() and np.diff(up).max() < 1


def test_an_attempt_after_midnight_finds_the_scan_before_it(tmp_path):
    folder = tmp_path / "20261224_234900_bench"
    (folder / "009_000512_back").mkdir(parents=True)
    np.savez(folder / "009_000512_back" / "act_trace.npz", state=np.zeros((3, 6)), action=np.zeros((3, 6)))
    tile = {"xy": [0.2, 0.0], "confidence": 0.9}
    events = [{"type": "detections", "time": "2026-12-24T23:50:00", "tiles": [{"xy": [0.3, 0.1], "confidence": 0.9}]},
              {"type": "detections", "time": "2026-12-25T00:05:00", "tiles": [tile]},
              {"type": "attempt", "time": "2026-12-25T00:05:30", "attempt_dir": "009_000512_back", "detection_xy": [0.2, 0.0], "spot": "S7",
               "policy": "p", "success": True}]
    (folder / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    got, = rr.attempts(folder)
    assert np.allclose(got["tiles"][0], [0.2, 0.0])


def test_a_session_with_no_pick_takes_the_others_grip_reading():
    job = lambda s, ok, grip: {"session": s, "ok": ok, "readings": np.full((2, 6), grip)}  # noqa: E731
    got = rr.held_shift([job("a", True, 9.0), job("b", False, 0.4)])
    assert got == [rr.HELD_SIM_PCT - 9.0] * 2
    with pytest.raises(SystemExit):
        rr.held_shift([job("b", False, 0.4)])
