"""jaw_sweep.py (the arm holds one hover and steps the gripper through its openings over several backgrounds), with the sim."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mahjong import config
from mahjong.session import read_events


def test_sim_sweep_saves_every_opening_for_every_background_and_ends_at_rest(tmp_path, monkeypatch, capsys):
    import jaw_sweep
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    out = jaw_sweep.main(["--sim", "--backgrounds", "2", "--openings", "20,10,0", "--frames", "1"])
    events = read_events(out)
    frames = [e for e in events if e["type"] == "jaw_frame"]
    assert len(frames) == 2 * 3
    assert [e["opening_command"] for e in frames] == [20.0, 10.0, 0.0] * 2
    assert [e["background"] for e in frames] == [1, 1, 1, 2, 2, 2]
    assert all(set(e["measured"]) == set(config.JOINTS) for e in frames)
    assert all((out / e["file"]).exists() for e in frames)
    done = next(e for e in events if e["type"] == "jaw_sweep_done")
    assert done["backgrounds"] == 2 and done["frames"] == 6
    assert "6 frame(s) over 2 background(s)" in capsys.readouterr().out


def test_the_jaws_step_from_the_first_opening_to_the_last_with_the_arm_still(tmp_path, monkeypatch):
    import jaw_sweep
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    out = jaw_sweep.main(["--sim", "--backgrounds", "1", "--openings", "20,8,0", "--frames", "1"])
    frames = [e for e in read_events(out) if e["type"] == "jaw_frame"]
    readings = [e["opening_measured"] for e in frames]
    assert readings == sorted(readings, reverse=True)
    assert all(e["drift_deg"] < jaw_sweep.DRIFT_WARN_DEG for e in frames)


@pytest.mark.parametrize("value", ["", "abc", "20,120", "-1,5"])
def test_bad_openings_stop_before_the_arm_moves(value):
    import jaw_sweep
    with pytest.raises(SystemExit):
        jaw_sweep.main(["--sim", "--openings", value])


def test_a_hover_out_of_reach_ends_the_run_and_still_rests(tmp_path, monkeypatch, capsys):
    import jaw_sweep
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    out = jaw_sweep.main(["--sim", "--backgrounds", "2", "--xy", "0.9,0.9"])
    events = read_events(out)
    assert any(e["type"] == "jaw_sweep_unreachable" for e in events)
    assert not any(e["type"] == "jaw_frame" for e in events)
    assert next(e for e in events if e["type"] == "jaw_sweep_done")["frames"] == 0
    assert "0 frame(s) over 0 background(s)" in capsys.readouterr().out


def test_a_malformed_hover_stops_before_the_arm_moves():
    import jaw_sweep
    for xy in ("0.17", "0.2,abc"):
        with pytest.raises(SystemExit, match="--xy wants X,Y"):
            jaw_sweep.main(["--sim", "--xy", xy])
