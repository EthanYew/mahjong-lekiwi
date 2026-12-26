"""remount_shift.py: the new camera-to-arm transform from two joint_check runs. Made-up runs, no hardware."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import joint_check as capture_script
import remount_shift as script
from mahjong import config, joint_check, kinematics

INTRINSICS = {"fx": 615.0, "fy": 615.0, "ppx": 424.0, "ppy": 240.0}
FORWARD_M = -0.050         # back: the arm is as far forward as it goes


def _run(folder, camera, stored, marker, seed, time="2026-12-03T20:00:00", sim=False):
    """A saved run as joint_check.py writes it, seen by `camera`, with a marker mounted at `marker`."""
    folder.mkdir()
    rng = np.random.default_rng(seed)
    events = [{"type": "session_start", "sim": sim},
              {"type": "joint_check_start", "time": time, "marker_m": 0.03, "intrinsics": INTRINSICS, "T_cam_to_base": stored.tolist()}]
    for n, (x, y, clearance, roll) in enumerate(capture_script.plan_poses(24), 1):
        q, _ = kinematics.hover_command(x, y, clearance, config.HOVER_GRIPPER)
        if q is None:
            continue
        q["wrist_roll"] += roll
        corners = joint_check.project(q, (0, 0, 0), marker, camera, INTRINSICS, 0.03) + rng.normal(0, 0.3, (4, 2))
        events.append({"type": "joint_pose", "n": n, "hover_xy": [x, y], "target_clearance_m": clearance, "measured": q, "corners": corners.tolist()})
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return folder


def test_it_finds_a_moved_arm_and_tripod_and_applies_them_once(tmp_path, monkeypatch, capsys):
    stored = np.load(config.T_CAM_TO_BASE)
    # the arm forward (the base frame moves under everything) and the RealSense nudged
    arm_moved = joint_check._T([0, 0, 0.01, -FORWARD_M, 0, 0])
    nudge = joint_check._T([0.01, -0.008, 0.005, 0.006, 0.004, -0.003])
    truth = arm_moved @ stored @ nudge
    old = _run(tmp_path / "old", stored, stored, joint_check._T([0.1, 0.0, 1.5, 0.09, 0.0, 0.02]), 1)
    new = _run(tmp_path / "new", truth, stored, joint_check._T([0.0, 0.1, 1.4, 0.11, 0.01, 0.02]), 2,
               time="2026-12-10T10:00:00")

    transform, layouts = tmp_path / "T.npy", tmp_path / "layouts.json"
    np.save(transform, stored)
    saved = json.loads(config.LAYOUTS.read_text())
    taken = {"even-hand14-mid": saved["even-hand13"]}            # an earlier move's: any other spots
    layouts.write_text(json.dumps(saved))
    monkeypatch.setattr(config, "T_CAM_TO_BASE", transform)
    monkeypatch.setattr(config, "LAYOUTS", layouts)
    args = [str(old), str(new), "--forward-mm", "-50", "--suffix=-mid"]

    before = json.loads(layouts.read_text())
    script.main(args)
    assert np.allclose(np.load(transform), stored) and json.loads(layouts.read_text()) == before    # a report writes nothing

    layouts.write_text(json.dumps({**before, **taken}))
    with pytest.raises(SystemExit, match="even-hand14-mid"):         # a second move must not write over the first one's spots
        script.main([*args, "--apply"])
    assert np.allclose(np.load(transform), stored) and json.loads(layouts.read_text()) == {**before, **taken}
    layouts.write_text(json.dumps(before))

    result = script.main([*args, "--apply"])
    assert np.linalg.norm(result["T"][:3, 3] - truth[:3, 3]) < 0.004
    assert np.allclose(np.load(transform), result["T"])
    after = json.loads(layouts.read_text())
    assert all(after[name] == layout_ for name, layout_ in before.items())   # originals stay
    for a, b in zip(after["even-hand14-mid"]["spots"], before["even-hand14-fwd"]["spots"]):
        assert a["xy"] == pytest.approx([b["xy"][0] - FORWARD_M, b["xy"][1]], abs=1e-4)
    (wall,), (was,) = after["wall-stations-mid"]["spots"], before["wall-stations-fwd"]["spots"]       # the wall goes with the hand
    assert wall["xy"] == pytest.approx([was["xy"][0] - FORWARD_M, was["xy"][1]], abs=1e-4)
    with pytest.raises(SystemExit, match="already applied"):
        script.main([*args, "--apply"])
    with pytest.raises(SystemExit, match="two positions"):
        script.main([*args, "--layouts", "even-hand14,even-hand14-fwd"])
    with pytest.raises(SystemExit, match="wrong way round"):
        script.main([str(new), str(old), "--forward-mm", "-50", "--suffix=-mid"])
    simulated = _run(tmp_path / "sim", stored, stored, np.eye(4), 3, sim=True)
    with pytest.raises(SystemExit, match="--sim run"):
        script.main([str(simulated), str(new), "--forward-mm", "-50", "--suffix=-mid"])
    with pytest.raises(SystemExit, match="same run"):
        script.main([str(old), str(old), "--forward-mm", "-50", "--suffix=-mid", "--apply"])
