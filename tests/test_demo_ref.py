"""sim_twin/rl/demo_ref.py: the demos' motion measured one way on demos, twin rollouts and real traces, and the pace
switch it is the reference for (sim_twin/spec.py SIMTWIN_PACE)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mahjong import config, kinematics
from sim_twin.rl import demo_ref

REPO = Path(__file__).resolve().parents[1]
J = list(config.JOINTS)


def _episode(n_descend=60, n_lift=60, pan_wobble=0.0, lift_back=0.0):
    """Readings and commands: a slow descent from a hover, a close, a lift. pan_wobble: a pan that turns back each
    step by that much; lift_back: degrees a step of elbow folding during the lift (the tip toward the base)."""
    hover, _ = kinematics.hover_command(0.20, -0.05, 0.045, gripper=27.2)
    q = np.array([hover[j] for j in J], float)
    rows = []
    for k in range(n_descend):
        q = q.copy()
        q[1] += 0.25
        q[0] += pan_wobble * (1 if k % 2 else -1)
        rows.append(q)
    for k in range(n_lift):
        q = q.copy()
        q[5] = 0.0                                              # shut: the close at the first lift row
        q[1] -= 0.3
        q[2] += lift_back                                       # the elbow raised: the tip drawn in
        rows.append(q)
    command = np.array(rows)
    return command.copy(), command


def test_a_steady_demo_like_episode_closes_where_shut_and_never_turns_back():
    readings, commands = _episode()
    m = demo_ref.measure(readings, commands)
    assert m["close_s"] == pytest.approx(60 / config.FPS)
    assert m["reversals"] == 0 and m["pan_deg"] == 0 and m["pan_step_deg"] == 0
    assert m["lift_up_mm"] > 0


def test_a_wobbling_pan_counts_its_reversals_and_its_steps():
    m = demo_ref.measure(*_episode(pan_wobble=1.0))
    assert m["reversals"] > 4 and m["pan_step_deg"] == pytest.approx(1.0)      # the wobble, diluted by the steady lift


def test_folding_the_elbow_in_the_lift_reads_as_the_tip_moving_toward_the_base():
    straight = demo_ref.measure(*_episode())
    folded = demo_ref.measure(*_episode(lift_back=1.5))
    assert folded["lift_out_mm"] < straight["lift_out_mm"] - 5


def test_an_episode_that_never_closes_isnt_measured():
    readings, commands = _episode()
    commands[:, 5] = 27.2
    assert demo_ref.measure(readings, commands) is None


def test_a_twin_log_splits_into_each_copys_whole_episodes(tmp_path):
    r, c = _episode(n_descend=10, n_lift=10)
    steps, copies = 45, 2
    reading = np.zeros((steps, copies, 6), np.float32)
    command = np.zeros((steps, copies, 6), np.float32)
    start = np.zeros((steps, copies), bool)
    for k in range(copies):
        reading[:20, k], command[:20, k] = r, c
        reading[20:40, k], command[20:40, k] = r, c
        reading[40:, k], command[40:, k] = r[:5], c[:5]        # cut off by the run's end
        start[[0, 20, 40], k] = True
    np.savez(tmp_path / "joints.npz", reading=reading, command=command, episode_start=start,
             action=np.zeros_like(command))
    eps = demo_ref.joints_episodes(tmp_path / "joints.npz")
    assert len(eps) == 4 and all(len(e[1]) == 20 for e in eps)


def test_the_reference_leaves_out_the_held_out_episodes_and_compare_flags_whats_outside(tmp_path, monkeypatch, capsys):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"heldout": {"me/demos": [1]}}))
    monkeypatch.setattr(demo_ref, "EVAL_SPLIT", split)
    seen = {}

    def episodes(repo_id, root=None, skip=()):
        seen["skip"] = set(skip)
        return [(i, *_episode()) for i in range(4) if i not in skip]

    monkeypatch.setattr(demo_ref, "dataset_episodes", episodes)
    ref = demo_ref.build("me/demos", out=tmp_path / "ref.json")
    assert seen["skip"] == {1} and ref["episodes"] == 3 and ref["heldout_left_out"] == [1]
    session = tmp_path / "session" / "001_attempt"
    session.mkdir(parents=True)
    r, c = _episode(pan_wobble=1.0)
    np.savez(session / "act_trace.npz", state=r, action=c)
    student, taken = (tmp_path / "session" / n for n in ("002_attempt", "003_attempt"))
    for d in (student, taken):
        d.mkdir()
    r, c = _episode()
    np.savez(student / "act_trace.npz", state=r, action=c)
    (student / "student.json").write_text("{}")
    np.savez(taken / "act_trace.npz", state=r, action=c, takeover_step=np.array(12))
    # each driver's attempts on their own, and a person's driving is nobody's
    verdicts = demo_ref.compare([str(tmp_path / "session")], ref_path=tmp_path / "ref.json")
    assert "reversals" in verdicts[f"{tmp_path / 'session'} (policy)"]
    assert "reversals" not in verdicts[f"{tmp_path / 'session'} (student)"]
    assert [len(v) for v in demo_ref.session_episodes(tmp_path / "session").values()] == [1, 1]


def test_the_held_out_fwd_demos_are_each_spots_third_attempt():
    held = json.loads((REPO / "data" / "eval_split.json").read_text())["heldout"]["Yewy/mahjong_facedown_fwd"]
    assert held == list(range(2, 70, 5))


def _spec(env):
    return subprocess.run([sys.executable, "-c", "from sim_twin import spec; from sim_twin.rl import kin; "
                           "print(spec.PACE, kin.STEP[0], kin.HOVER_GRIPPER)"],
                          cwd=REPO, env={**os.environ, **env}, capture_output=True, text=True)


def test_the_pace_switch_is_off_by_default_and_refuses_what_it_doesnt_know():
    assert _spec({"SIMTWIN_PACE": ""}).stdout.split() == ["None", "4.5", "20.6"]
    assert _spec({"SIMTWIN_PACE": "demo"}).stdout.split() == ["demo", "0.3", "27.2"]
    assert "SIMTWIN_PACE='fast'" in _spec({"SIMTWIN_PACE": "fast"}).stderr


def test_a_student_is_held_only_to_a_teacher_at_its_pace():
    sys.path.insert(0, str(REPO / "sim_twin" / "rl"))
    from sim_twin.rl.evaluate import teacher_mismatch
    run = {"seed": 1, "lone": False, "ranges": {}, "offsets_deg": {}, "mat": None, "policy_table": None, "pace": "demo"}
    assert teacher_mismatch({**run, "pace": None}, run) == ["pace"]
    assert teacher_mismatch(dict(run), run) == []
    # the demo pace's step has changed: a teacher scored at another, or at one not recorded, isn't the same pace
    demo = {**run, "pace": "demo", "step": [0.3, 0.5]}
    assert teacher_mismatch(dict(demo), demo) == []
    assert teacher_mismatch({**demo, "step": [0.3, 1.5]}, demo) == ["step"]
    assert teacher_mismatch({**run, "pace": "demo"}, demo) == ["step"]


def test_a_policy_isnt_scored_on_demos_it_trained_on_before_they_were_held_out(monkeypatch):
    from types import SimpleNamespace

    from mahjong import offline_eval
    split = json.loads((REPO / "data" / "eval_split.json").read_text())
    built = []

    def dataset(src, episodes, narrowed, log=print):
        built.append(src)
        return SimpleNamespace(hf_dataset=None), {"source_episodes": []}

    monkeypatch.setattr(offline_eval, "eval_dataset", dataset)
    monkeypatch.setattr(offline_eval, "episode_log", lambda src: {})
    for policy, seen in (("pickup_mat_cl_v19", False), ("pickup_mat_cl_v18@153000", False), ("pickup_mat_cl_v13", True),
                         ("outputs/facedown_fwd_v19/checkpoints/100000/pretrained_model", False), ("outputs/x_v180/pretrained_model", True),
                         ("Yewy/mahjong_facedown_fwd_v19_policy", False), ("pickup_mat_cl_v18b", True),
                         ("outputs/train/mahjong_facedown_dagger_v18_v20/checkpoints/100000/pretrained_model", True)):
        built.clear()
        offline_eval.evaluate(SimpleNamespace(id=policy, hover={"gripper": 27.2}), {**split, "eval_sets": []}, log=lambda *_: None)
        assert ("Yewy/mahjong_facedown_fwd" in built) == seen and "Yewy/mahjong_surfaces_mat_v1" in built


def test_screen_catches_a_flapping_gripper_that_compare_cannot():
    readings, commands = _episode()
    assert demo_ref.erratic(commands) == {}
    flapping = np.array(commands, float)
    flapping[:20, 5] = np.where(np.arange(20) % 2, 8.0, 14.0)           # over the shut mark: measure still finds the real close
    assert set(demo_ref.erratic(flapping)) == {"grip_travel_pts", "grip_reversals_s"}
    assert demo_ref.measure(readings, flapping)["reversals"] == demo_ref.measure(readings, commands)["reversals"]


def test_screen_catches_a_swinging_arm():
    _, commands = _episode()
    swung = np.array(commands, float)
    swung[:, 0] += np.where(np.arange(len(swung)) % 2, 2.0, -2.0)
    assert "arm_reversals_s" in demo_ref.erratic(swung)


def test_screen_allows_one_close():
    c = np.zeros((90, 6))
    c[:, 5] = np.r_[np.full(45, 27.0), np.linspace(27, 0, 10), np.zeros(35)]
    assert demo_ref.erratic(c) == {}
