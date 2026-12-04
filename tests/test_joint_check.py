"""joint_check.py: a marker on the gripper watched by the RealSense, and the fit of the joint offsets. Simulated."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mahjong import config, joint_check, sim
from mahjong.session import read_events


def test_the_drawn_marker_is_found_where_it_was_drawn():
    arm = sim.connect(tiles=[])["arm"]
    arm.hover(0.2, 0.0, 0.09, 0.08, 30.0, log=lambda *_: None)
    view = joint_check.SimMarkerView(arm)
    truth = joint_check.project(arm.measured(), view.offsets, view.T_tool_marker, view.T_true, view.intrinsics, view.side_m)
    found = joint_check.detect(view.snapshot())
    assert found is not None and np.linalg.norm(found - truth, axis=1).max() < 1.0
    assert joint_check.detect(view.snapshot(), marker_id=3) is None


def test_the_poses_cover_the_reach_the_heights_and_the_rolls():
    import joint_check as script
    poses = script.plan_poses(36)
    assert len(set(poses)) == 36
    for height in script.CLEARANCES_M:
        for x in script.XS_M:
            assert len({r for px, _, c, r in poses if c == height and px == x}) == 3
    assert min(c for _, _, c, _ in poses) >= config.HOVER_CLEARANCE_M
    assert len(script.plan_poses(20)) == 20 and len(set(script.plan_poses(20))) == 20


@pytest.mark.slow
def test_a_sim_run_recovers_the_offsets_built_into_the_sim_and_ends_at_rest(tmp_path, monkeypatch, capsys):
    _sim_run(tmp_path, monkeypatch, capsys)


def test_a_short_sim_run_recovers_the_offsets(tmp_path, monkeypatch, capsys):
    """The end-to-end run, with the folds cut so the fast tests can afford the fit."""
    monkeypatch.setattr(joint_check, "FOLDS", 2)
    _sim_run(tmp_path, monkeypatch, capsys, "--poses", "20")


def _sim_run(tmp_path, monkeypatch, capsys, *extra):
    import joint_check as script
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    out = script.main(["--sim", *extra])
    events = read_events(out)
    seen = [e for e in events if e["type"] == "joint_pose" and e.get("corners")]
    assert len(seen) >= joint_check.MIN_POSES
    fit = next(e for e in events if e["type"] == "joint_fit")
    free = fit["models"]["free"]
    for value, truth, sd in zip(free["offsets_deg"], joint_check.MODELS["calibration"], free["offsets_sd_deg"]):
        assert abs(value - truth) <= max(1.5, 2.5 * sd)
    assert fit["models"]["plain"]["held_out_px"] > 1.5 * fit["models"]["free"]["held_out_px"]
    assert "servo calibration's explain" in fit["verdict"]
    assert next(e for e in events if e["type"] == "joint_check_done")["seen"] == len(seen)
    capsys.readouterr()
    again = script.main(["--analyze", str(out)])
    assert again["models"]["free"]["offsets_deg"] == pytest.approx(fit["models"]["free"]["offsets_deg"], abs=0.05)


def test_a_run_that_never_sees_the_marker_stops_early(tmp_path, monkeypatch, capsys):
    import joint_check as script
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr(joint_check, "detect", lambda *a, **k: None)
    out = script.main(["--sim"])
    poses = [e for e in read_events(out) if e["type"] == "joint_pose" and "skipped" not in e]
    assert len(poses) == script.GIVE_UP_AFTER
    assert "stopping" in capsys.readouterr().out


def test_a_marker_lying_still_in_view_stops_the_run(tmp_path, monkeypatch, capsys):
    """2026-12-03: a spare print on the desk was read at 28 of 33 poses in place of the gripper's."""
    import joint_check as script
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    still = np.array([[390.0, 148], [400, 148], [400, 158], [390, 158]])
    monkeypatch.setattr(joint_check, "detect", lambda *a, **k: still.copy())
    out = script.main(["--sim"])
    events = read_events(out)
    assert len([e for e in events if e["type"] == "joint_pose"]) == script.GIVE_UP_AFTER
    assert next(e for e in events if e["type"] == "joint_check_stopped")["reason"] == "marker_still"
    assert not any(e["type"] == "joint_fit" for e in events)
    assert "isn't the one on the gripper" in capsys.readouterr().out


def test_two_copies_of_the_marker_in_view_stop_the_run(tmp_path, monkeypatch, capsys):
    import cv2

    import joint_check as script
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    original = joint_check.SimMarkerView.snapshot
    spare = cv2.resize(joint_check.marker_image(), (40, 40), interpolation=cv2.INTER_AREA)

    def with_a_spare(view):
        frame = original(view)
        frame[20:60, 20:60] = cv2.cvtColor(spare, cv2.COLOR_GRAY2BGR)
        return frame

    monkeypatch.setattr(joint_check.SimMarkerView, "snapshot", with_a_spare)
    out = script.main(["--sim"])
    events = read_events(out)
    assert next(e for e in events if e["type"] == "joint_check_stopped")["reason"] == "several_markers"
    assert "2 copies of marker 7" in capsys.readouterr().out


def _cut_short_after(poses_read, monkeypatch, how):
    """A sim run whose RealSense fails (`how`) once `poses_read` poses' snapshots have been taken."""
    import joint_check as script
    original = joint_check.SimMarkerView.snapshot
    calls = []

    def snapshot(view):
        calls.append(1)
        if len(calls) > poses_read * (script.FLUSH_FRAMES + script.FRAMES):       # the flushed frames count too
            how(original(view))
        return original(view)

    monkeypatch.setattr(joint_check.SimMarkerView, "snapshot", snapshot)


def test_a_second_marker_late_in_the_run_keeps_the_poses_already_read(tmp_path, monkeypatch, capsys):
    """Found in review: capture() raised before main had assigned `samples`, so 29 good poses were thrown away."""
    import joint_check as script

    def stray(frame):
        raise joint_check.SeveralMarkers("2 copies of marker 7")

    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    _cut_short_after(24, monkeypatch, stray)
    out = script.main(["--sim"])
    events = read_events(out)
    seen = [e for e in events if e["type"] == "joint_pose" and e.get("corners")]
    assert len(seen) >= joint_check.MIN_POSES
    assert next(e for e in events if e["type"] == "joint_check_stopped")["reason"] == "several_markers"
    assert next(e for e in events if e["type"] == "joint_check_done")["seen"] == len(seen)
    assert any(e["type"] == "joint_fit" for e in events)            # the fit still runs on what was read
    assert f"{len(seen)} poses read before it" in capsys.readouterr().out


def test_ctrl_c_late_in_the_run_keeps_the_poses_already_read(tmp_path, monkeypatch, capsys):
    import joint_check as script

    def interrupt(frame):
        raise KeyboardInterrupt

    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    _cut_short_after(24, monkeypatch, interrupt)
    events = read_events(script.main(["--sim"]))
    seen = [e for e in events if e["type"] == "joint_pose" and e.get("corners")]
    assert len(seen) >= joint_check.MIN_POSES
    assert next(e for e in events if e["type"] == "joint_check_done")["seen"] == len(seen)
    assert f"Interrupted, with {len(seen)} poses read" in capsys.readouterr().out


def test_the_verdict_says_when_the_plain_model_does_as_well():
    models = {"plain": {"held_out_px": 1.0, "offsets_deg": [0, 0, 0]}, "free": {"held_out_px": 0.9, "offsets_deg": [0.2, 0, 0]},
              "calibration": {"held_out_px": 4.0, "offsets_deg": list(joint_check.MODELS["calibration"])}}
    assert "NOT supported" in joint_check.judge(models)


def test_bad_arguments_stop_before_anything_connects(tmp_path):
    import joint_check as script
    with pytest.raises(SystemExit, match="--marker-mm"):
        script.main([])
    with pytest.raises(SystemExit, match="15-80"):
        script.main(["--marker-mm", "300"])
    script.main(["--make-marker", str(tmp_path / "m.png")])
    assert (tmp_path / "m.png").stat().st_size > 0


def test_a_pose_read_across_a_lost_arm_is_skipped(tmp_path, monkeypatch):
    """motion.md: nothing measured counts across a lost arm. The arm is recovered while pose 2 settles."""
    import joint_check as script
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    poses, real_roll = [], script.roll_to

    def roll_to(arm, roll):
        poses.append(1)
        if len(poses) == 2:
            arm.recoveries += 1         # as hardware.recover_arm's on_lost does once the arm answers again
        return real_roll(arm, roll)
    monkeypatch.setattr(script, "roll_to", roll_to)
    out = script.main(["--sim", "--poses", "4"])
    events = [e for e in read_events(out) if e["type"] == "joint_pose"]
    assert [e.get("skipped") for e in events] == [None, "arm_lost", None, None]


def test_a_lost_arm_still_ends_the_session(tmp_path, monkeypatch):
    """ArmLost (a person quit at the prompt, or the motors lost power) mid-capture: the session still records its end."""
    import joint_check as script
    from mahjong.arm import ArmLost
    monkeypatch.setattr(config, "SESSIONS", tmp_path)

    def lost(arm, roll):
        raise ArmLost("Stopped: the arm wasn't answering.")
    monkeypatch.setattr(script, "roll_to", lost)
    with pytest.raises(ArmLost):
        script.main(["--sim", "--poses", "2"])
    (folder,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert any(e["type"] == "session_end" for e in read_events(folder))
