"""The sim-trained student on the arm (mahjong/student.py, scripts/run_student.py), with a stand-in network in its export's
format: loading and its checks, the inputs as the sim builds them, the command from the last one sent, policy.run's
stops, and the bench end to end on the sim."""
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch

from mahjong import config, kinematics
from mahjong.session import read_events
from sim_twin.rl import export_student, kin, real_frames

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class Constant(torch.nn.Module):
    """A network in the export's shape (proprio, [pictures]) -> actions that always answers `action`, plus a nudge
    from the inputs so a probe can tell one network from another."""

    def __init__(self, action, weight=0.0):
        super().__init__()
        self.register_buffer("action", torch.tensor(action, dtype=torch.float32))
        self.weight = weight

    def forward(self, obs_1d: torch.Tensor, obs_2d: List[torch.Tensor]) -> torch.Tensor:
        nudge = self.weight * (obs_1d[:, :1] + obs_2d[0].mean(dim=(1, 2, 3))[:, None])
        return self.action.expand(obs_1d.shape[0], 6) + nudge


def export(tmp_path, action=(0.0,) * 6, weight=0.0, answers=None, name="fake", table=None):
    """A stand-in student written as export_student writes one: the file."""
    checkpoint = tmp_path / f"{name}.pt"
    checkpoint.write_bytes(b"a checkpoint")
    scripted = torch.jit.script(Constant(action, weight))
    pictures, proprio = export_student.probe_inputs()
    with torch.no_grad():
        own = scripted(torch.as_tensor(proprio), [torch.as_tensor(pictures)]).numpy()
    out = tmp_path / f"{name}.student.pt"
    export_student.save(scripted, out, name, checkpoint, (pictures, proprio, own if answers is None else answers), table)
    return out


def test_an_export_loads_with_its_checks_and_names_the_student(tmp_path):
    from mahjong.student import Student, TRAINED_HOVER_POLICY
    from mahjong.policy import spec
    student = Student(export(tmp_path))
    assert student.id == "student_fake" and student.kind == "student"
    assert student.hover == spec(TRAINED_HOVER_POLICY)[1]["hover"]
    assert student.meta["picture_wh"] == list(real_frames.SIZE) and student.meta["proprio"] == real_frames.PROPRIO


def test_the_sims_hover_is_the_one_the_student_takes():
    from mahjong.policy import spec
    from mahjong.student import TRAINED_HOVER_POLICY
    mdp = (Path(__file__).resolve().parents[1] / "sim_twin" / "rl" / "mdp.py").read_text()   # mdp needs Isaac to import
    (line,) = [x for x in mdp.splitlines() if x.startswith("HOVER_GRIPPER = ")]
    assert line.split("=")[1].split("#")[0].strip() == "kin.HOVER_GRIPPER"
    assert kin.HOVER_GRIPPER == spec(TRAINED_HOVER_POLICY)[1]["hover"]["gripper"]      # the pace unset: v13's


def test_the_demo_pace_hovers_as_the_fwd_demos_and_steps_pan_and_roll_least():
    fwd = json.loads((Path(__file__).resolve().parents[1] / "data" / "policies.json").read_text())
    openings = {p["hover"]["gripper"] for p in fwd["policies"].values() if "hover" in p}
    assert 27.2 in openings                                     # a registered hover the fwd demos recorded from
    assert kin.STEP == kin.STEP_FAST and kin.PACES["demo"] == kin.STEP_DEMO
    pan, roll = config.JOINTS.index("shoulder_pan"), config.JOINTS.index("wrist_roll")
    arm = [s for i, s in enumerate(kin.STEP_DEMO[:5]) if i not in (pan, roll)]
    assert kin.STEP_DEMO[pan] < min(arm) and kin.STEP_DEMO[roll] < min(arm)
    assert sum(kin.STEP_DEMO[:5]) < sum(kin.STEP_FAST[:5]) / 3


def test_a_demo_paced_export_takes_its_own_step_and_hover_opening(tmp_path, monkeypatch):
    from mahjong.student import Student
    from sim_twin import spec as twin_spec
    monkeypatch.setattr(kin, "STEP", kin.STEP_DEMO)
    monkeypatch.setattr(kin, "HOVER_GRIPPER", 27.2)
    monkeypatch.setattr(twin_spec, "PACE", "demo")
    path = export(tmp_path, action=(1.0,) * 6, name="demo")
    monkeypatch.undo()                                          # the arm's code runs at no pace of its own
    student = Student(path)
    assert student.meta["pace"] == "demo" and student.hover["gripper"] == 27.2
    assert list(student.step_size) == pytest.approx(kin.STEP_DEMO)
    state, _ = _trajectory()
    frame = np.full((480, 640, 3), 100, np.uint8)
    sent = {j: float(v) for j, v in zip(config.JOINTS, state[0], strict=True)}
    first, _ = student.next_command(frame, state[0], state[0], _limits(), sent)
    assert first["shoulder_pan"] - state[0][0] == pytest.approx(kin.STEP_DEMO[0], abs=1e-4)


def test_a_file_that_isnt_an_export_or_moved_since_is_refused(tmp_path):
    from mahjong.student import load
    with pytest.raises(SystemExit, match="no such file"):
        load(tmp_path / "missing.pt")
    (tmp_path / "checkpoint.pt").write_bytes(b"not torchscript")
    with pytest.raises(SystemExit, match="export_student"):
        load(tmp_path / "checkpoint.pt")
    pictures, proprio = export_student.probe_inputs()
    moved = np.full((len(proprio), 6), 0.5, np.float32)        # answers the network no longer gives
    with pytest.raises(SystemExit, match="answers"):
        load(export(tmp_path, answers=moved, name="moved"))


def test_an_export_for_another_step_is_refused(tmp_path, monkeypatch):
    from mahjong.student import load
    path = export(tmp_path)
    monkeypatch.setattr(kin, "PACES", {None: (3.0,) * 5 + (10.0,), "demo": kin.STEP_DEMO})
    with pytest.raises(SystemExit, match="step"):
        load(path)
    monkeypatch.undo()
    monkeypatch.setattr(kin, "STEP", kin.STEP_DEMO)             # the demo's step without its pace: not one the twin trains
    with pytest.raises(SystemExit, match="step"):
        load(export(tmp_path, name="mislabelled"))


def _trajectory(n=12, seed=3):
    """Readings and commands of a descent from a hover, config.JOINTS order."""
    hover, _ = kinematics.hover_command(0.20, -0.10, 0.045, gripper=20.6)
    start = np.array([hover[j] for j in config.JOINTS], np.float32)
    rng = np.random.default_rng(seed)
    command = start + np.cumsum(rng.normal(0, 1.0, (n, 6)), 0).astype(np.float32)
    state = command - rng.normal(0, 0.5, (n, 6)).astype(np.float32)
    state[0] = start
    return state, command


def test_a_replayed_attempt_keeps_the_opening_it_ran_at():
    """v18's registered opening changed after its first bench: replaying that bench must not pick up the new one."""
    assert real_frames.hover_opening({"policy": "pickup_mat_cl_v18", "hover_gripper": 20.6}) == 20.6
    assert real_frames.hover_opening({"policy": "pickup_mat_cl_v13"}) == 20.6      # not logged: the registry's
    assert real_frames.hover_opening({"policy": "not_registered"}) is None


def test_the_inputs_are_the_ones_real_frames_builds_as_the_sim_does(tmp_path):
    from mahjong.student import Student
    student = Student(export(tmp_path))
    state, command = _trajectory()
    anchor = np.append(state[0, :5], 20.6).astype(np.float32)
    want = real_frames.proprioception(state, command, anchor)
    before = real_frames.commands_before(state, command)
    frames = np.random.default_rng(0).integers(0, 255, (len(state), 480, 640, 3), dtype=np.uint8)
    pictures = real_frames.stacked(np.stack([real_frames.picture(f) for f in frames]))
    student.reset()
    student.anchor = anchor
    for k in range(len(state)):
        student.last_action = want[k, -6:]
        proprio, picture = student.inputs(frames[k], state[k], before[k])
        assert proprio.numpy()[0] == pytest.approx(want[k], abs=1e-6)
        assert picture.numpy()[0] == pytest.approx(pictures[k], abs=1e-6)       # the frame before, oldest first


def test_a_student_trained_on_the_touched_mat_measures_its_height_from_that_mat(tmp_path):
    """An export made under SIMTWIN_POLICY_TABLE=touched carries the plane; its inputs are real_frames' over it."""
    from mahjong.student import Student
    plane = export_student.spec.touched_readings_plane()
    student = Student(export(tmp_path, table="touched"))
    student.meta["table_region_m"] = {"x": [-1.0, 1.0], "y": [-1.0, 1.0]}     # the trajectory's spots, wherever they are
    assert student.meta["table_plane"] == plane
    state, command = _trajectory()
    anchor = np.append(state[0, :5], 20.6).astype(np.float32)
    want = real_frames.proprioception(state, command, anchor, plane)
    before = real_frames.commands_before(state, command)
    frame = np.zeros((480, 640, 3), np.uint8)
    student.reset()
    student.anchor = anchor
    for k in range(len(state)):
        student.last_action = want[k, -6:]
        assert student.inputs(frame, state[k], before[k])[0].numpy()[0] == pytest.approx(want[k], abs=1e-6)
    q = dict(zip(config.JOINTS, state[0].tolist(), strict=True))
    assert kinematics.tip_clearance(q) - student.tip_clearance(q) > 0.001     # that mat is over config's there: less clearance
    assert Student(export(tmp_path, name="old")).meta["table_plane"] is None    # config's, as before


def test_a_touched_students_floor_is_its_own_mat_not_configs(tmp_path):
    """The touched mat is over config's table, so config's floor would let the jaws press it."""
    from mahjong import policy
    from mahjong.student import Student
    student = Student(export(tmp_path, table="touched"))
    x, y = 0.19, 0.10                                                            # the far column, inside the region
    rise = student.table_z(x, y) - config.table_z(x, y)
    assert rise > 0.008
    q, _ = kinematics.hover_command(x, y, rise / 2 - config.GRASP_POINT_ABOVE_TABLE_M - config.TIP_FLOOR_BELOW_TABLE_M,
                                    0.0)                                         # under the mat's floor, over config's
    q = {**q, "gripper": 20.0}
    assert policy.tip_floor(q, q)[1] is False                                    # config's floor lets it through
    above, _ = kinematics.hover_command(x, y, 0.03, 0.0)
    held, floored = policy.tip_floor(q, {**above, "gripper": 20.0}, student.table_z)
    assert floored and kinematics.pincer_tip(held)[2] >= student.table_z(*kinematics.pincer_tip(held)[:2]) \
        - config.TIP_FLOOR_BELOW_TABLE_M - 0.001


def test_past_the_touched_region_the_plane_is_held_at_its_edge(tmp_path, capsys):
    from mahjong.student import Student
    student = Student(export(tmp_path, table="touched"))
    region = student.meta["table_region_m"]
    state, _ = _trajectory()
    q = dict(zip(config.JOINTS, state[0].tolist(), strict=True))
    x, y, z = kinematics.pincer_tip(q)
    student.meta["table_region_m"] = {"x": [x + 0.05, x + 0.06], "y": [y - 0.001, y + 0.001]}    # the tip 50 mm short
    p = student.meta["table_plane"]
    edge = z - (p[0] + p[1] * (x + 0.05) + p[2] * y) - config.GRASP_POINT_ABOVE_TABLE_M
    assert student.tip_clearance(q) == pytest.approx(edge, abs=1e-6)
    assert "past the touched mat's region" in capsys.readouterr().out
    assert region["x"][0] < 0.13 and region["x"][1] > 0.2                       # the 12-21 touches, 20 mm wider


def test_an_export_names_its_table_and_one_against_its_run_is_refused(tmp_path):
    import json as _json
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    (run / "run.json").write_text(_json.dumps({"stage": "student_looks", "policy_table": "touched"}))
    (run / "logs" / "run.json").write_text(_json.dumps({"seed": 42}))           # the trainer's own, nearer: skipped
    assert export_student.trained_table(run / "logs" / "model_1.pt") == "touched"
    assert export_student.trained_table(tmp_path / "model_avg.pt") == "unknown"
    with pytest.raises(SystemExit, match="trained with its table touched"):
        export_student.export(run / "logs" / "model_1.pt", table=None)
    with pytest.raises(SystemExit):
        export_student.main([str(tmp_path / "x.pt")])                            # --table is required


def test_an_export_at_another_pace_than_its_run_is_refused(tmp_path, monkeypatch):
    import json as _json
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    model, record = run / "logs" / "model_1.pt", {"stage": "student", "policy_table": None, "pace": "demo"}
    (run / "run.json").write_text(_json.dumps(record))
    with pytest.raises(SystemExit, match="SIMTWIN_PACE=demo"):
        export_student.export(model, table=None)
    # an averaged checkpoint, outside its run, has to say
    with pytest.raises(SystemExit, match="--pace none"):
        export_student.export(tmp_path / "model_avg.pt", table=None)
    with pytest.raises(SystemExit, match="SIMTWIN_PACE=demo"):
        export_student.check_pace(tmp_path / "model_avg.pt", "demo")
    export_student.check_pace(tmp_path / "model_avg.pt", "none")
    # the demo pace at another step (0.5/1.5 deg until 2026-12-24), or at one its run didn't record
    monkeypatch.setattr(export_student.spec, "PACE", "demo")
    monkeypatch.setattr(kin, "STEP", kin.STEP_DEMO)
    for step in (None, [0.5, 1.5, 1.5, 1.5, 0.5, 10.0]):
        (run / "run.json").write_text(_json.dumps({**record, "step": step}))
        with pytest.raises(SystemExit, match="trained at step"):
            export_student.check_pace(model)
    (run / "run.json").write_text(_json.dumps({**record, "step": list(kin.STEP_DEMO)}))
    export_student.check_pace(model)


def _limits():
    return {j: (-1000.0, 1000.0) for j in config.JOINTS}


def test_a_step_moves_the_last_command_sent_by_the_action_from_the_reading_at_first(tmp_path):
    from mahjong.student import Student
    action = (0.5, -1.0, 1.0, 0.0, 0.2, -0.5)
    student = Student(export(tmp_path, action=(0.5, -1.0, 1.4, 0.0, 0.2, -0.5)))       # 1.4: clipped to a full step
    student.reset()
    state, _ = _trajectory()
    frame = np.full((480, 640, 3), 100, np.uint8)
    hover_command = {j: float(v) + 3.0 for j, v in zip(config.JOINTS, state[0], strict=True)}   # above the sagged reading
    hover_command["gripper"] = 20.6
    first, floored = student.next_command(frame, state[0], state[0], _limits(), hover_command)
    start = np.append(state[0, :5], 20.6)                   # the sim's reset: the readings, the commanded opening
    assert not floored
    assert [first[j] for j in config.JOINTS] == pytest.approx(start + np.array(action) * np.array(kin.STEP), abs=1e-4)
    assert student.last_action == pytest.approx(action)
    sent = {**first, "shoulder_lift": first["shoulder_lift"] + 2.0}          # what the arm was sent (say the floor held it)
    second, _ = student.next_command(frame, state[1], state[0], _limits(), sent)
    assert second["shoulder_lift"] == pytest.approx(sent["shoulder_lift"] - kin.STEP[1], abs=1e-4)
    assert student.anchor == pytest.approx(start)


def test_a_command_stays_in_the_sims_limits_and_above_the_table(tmp_path):
    from mahjong.student import Student
    student = Student(export(tmp_path, action=(0.0, 1.0, 1.0, 1.0, 0.0, -1.0)))       # down, all the way
    hover, _ = kinematics.hover_command(0.20, -0.10, 0.007, gripper=2.0)
    state = np.array([hover[j] for j in config.JOINTS], np.float32)
    student.reset()
    command, floored = student.next_command(np.zeros((480, 640, 3), np.uint8), state, state, _limits(), hover)
    tip = kinematics.pincer_tip(command)
    assert floored and tip[2] >= config.table_z(tip[0], tip[1]) - config.TIP_FLOOR_BELOW_TABLE_M - 1e-4
    assert command["gripper"] == 0.0                                          # kin.COMMAND_LIMITS' floor, not -8


def test_policy_run_stops_the_student_on_a_blank_picture_and_sends_it_nothing(tmp_path, monkeypatch):
    from mahjong.camera import BLANK_STOP_FRAMES
    from mahjong.student import Student
    from test_policy_run import BlankingCamera, hovering_arm
    arm, sent = hovering_arm(), []
    send = arm.send
    monkeypatch.setattr(arm, "send", lambda command: (sent.append(dict(command)), send(command)))
    student = Student(export(tmp_path, action=(0.0, 0.02, 0.02, 0.0, 0.0, -0.05)))
    summary = student.run(arm, BlankingCamera(lambda n: n > 20), tmp_path / "attempt", log=lambda *a: None)
    assert summary["stop_reason"] == "camera" and summary["camera_problem"] == "blank"
    assert summary["blank_frames"] == BLANK_STOP_FRAMES and len(sent) == summary["steps"] == 20
    assert np.load(tmp_path / "attempt" / "student_trace.npz")["action"].shape == (20, 6)
    assert json.loads((tmp_path / "attempt" / "student.json").read_text())["id"] == "student_fake"


def test_run_student_needs_the_student_and_names_it_among_the_policies(tmp_path):
    import run_student
    with pytest.raises(SystemExit):
        run_student.parse_args(["--sim"])
    with pytest.raises(SystemExit):
        run_student.parse_args(["--student", "x.pt", "--policy", "pickup_mat_cl_v13"])
    args, path = run_student.parse_args(["--student", "x.pt", "--sim", "--trials", "1"])
    assert args.policy == "student" and path == Path("x.pt") and args.sim
    args, _ = run_student.parse_args(["--student", "x.pt", "--policy", "student,pickup_mat_cl_v13"])
    assert args.policy == "student,pickup_mat_cl_v13"


def test_run_student_on_the_sim_writes_a_student_session_that_keeps_its_samples(tmp_path, monkeypatch):
    import run_student
    from mahjong.hover_correction import read_all
    monkeypatch.setattr(config, "SESSIONS", tmp_path / "sessions")
    # down and shut: a scripted student the sim's jaws can take a tile with
    path = export(tmp_path, action=(0.0, 0.25, 0.25, 0.1, 0.0, -1.0))
    before = config.HOVER_CORRECTIONS.read_text() if config.HOVER_CORRECTIONS.exists() else None
    run_student.main(["--student", str(path), "--sim", "--trials", "1", "--tile", "8D"])
    (session,) = (tmp_path / "sessions").iterdir()
    assert session.name.endswith("_student")
    events = read_events(session)
    (setup,) = [e for e in events if e["type"] == "bench_setup"]
    assert setup["policy"] == "student_fake"
    (attempt,) = [e for e in events if e["type"] == "attempt"]
    assert attempt["policy"] == "student_fake" and attempt["torn_frames"] == 0
    folder = session / attempt["attempt_dir"]
    assert (folder / "wrist.mp4").exists() and (folder / "student_trace.npz").exists()
    assert (config.HOVER_CORRECTIONS.read_text() if config.HOVER_CORRECTIONS.exists() else None) == before
    if attempt["success"]:
        assert read_all(session / "hover_corrections.jsonl")
