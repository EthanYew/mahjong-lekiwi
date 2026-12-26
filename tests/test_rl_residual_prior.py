"""The residual learner's starting data (mahjong/rl_residual_prior.py, scripts/rl_residual_prior.py), from made-up bench
sessions: a scripted ACT trace, a wrist video whose frames say their own index, and the session's events. The slow test loads
the result with LeRobot's own learner code and takes one learning step."""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_residual_prior as script                                                         # noqa: E402
from mahjong import config, held_tile, kinematics, layout, rl_actions, rl_env, rl_obs, rl_prior  # noqa: E402
from mahjong import rl_residual_prior as prior                                             # noqa: E402
from test_rl_prior import tile_at                                                          # noqa: E402

SPOTS = {s["id"]: s["xy"] for s in layout.load(rl_prior.SPOT_LAYOUT)["spots"]}
SAG = [-0.004, 0.001, -0.006]
BAND = held_tile.settings()["face_down"]


def trace(xy, descend=60, close=15, hold=30):
    """ACT's commands for a pickup at arm (x, y): down from a hover, the jaws shut, held; measured = commanded."""
    hover, _ = kinematics.hover_command(*xy, 0.045, 20.6)
    down, _ = kinematics.hover_command(*xy, 0.008, 20.6)
    closed = {**down, "gripper": 0.0}
    ramp = lambda a, b, n: [[a[j] + k / n * (b[j] - a[j]) for j in config.JOINTS] for k in range(1, n + 1)]
    commands = np.array(ramp(hover, down, descend) + ramp(down, closed, close) + [list(closed.values())] * hold)
    return commands, commands.copy(), commands[0].copy()


LEVELS = 18            # frames told apart this many at a time: an mp4v round trip reads a flat grey 2.7 levels dark


def write_video(path, n):
    """n frames, each a flat grey saying its index (mod LEVELS) in steps of 10 from 60"""
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), config.FPS, (640, 480))
    for k in range(n):
        video.write(np.full((480, 640, 3), 60 + 10 * (k % LEVELS), np.uint8))
    video.release()


def index_of(frame):
    return int(round((float(frame.mean()) - 60) / 10))


def session(folder, attempts):
    """A bench session folder: for each attempt (dict of overrides), a scan before, its trace and video, a scan after."""
    folder.mkdir(parents=True)
    events = []
    for n, extra in enumerate(attempts):
        spot = extra.pop("spot", "S6")
        xy = SPOTS[spot]
        name = f"{n + 1:03d}_000000_back"
        here = folder / name
        here.mkdir()
        commands, states, anchor = trace(xy)
        np.savez(here / "act_trace.npz", state=states, action=commands, anchor=anchor, joints=np.array(config.JOINTS),
                 takeover_step=np.array(extra.pop("trace_takeover", -1)))
        write_video(here / "wrist.mp4", len(commands) + 1)
        neighbour = {"tile_name": "back", "xy": [xy[0] + 0.05, xy[1]], "confidence": 0.9, "box_px": [24.0, 30.0]}
        target = {"tile_name": "back", "xy": list(xy), "confidence": 0.9, "box_px": [24.0, 30.0]}
        events += [{"type": "detections", "label": "choose", "tiles": [target, neighbour]},
                   {"type": "detections", "label": "after_pickup", "attempt_dir": name, "target_xy": list(xy),
                    "tiles": [neighbour]},
                   {"type": "attempt", "attempt_dir": name, "policy": "pickup_mat_cl_v13", "tile": "back",
                    "success": True, "detection_xy": list(xy), "hover_xy": list(xy), "hover_sag_xyz_m": SAG,
                    "hover_gripper": 20.6, **extra}]
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return folder


def test_a_trace_runs_as_the_environment_would_have_seen_it(tmp_path):
    folder = session(tmp_path / "s_bench", [{}])
    t = np.load(folder / "001_000000_back" / "act_trace.npz")
    attempt = json.loads((folder / "events.jsonl").read_text().splitlines()[-1])
    start = prior.start_aim(t["anchor"], attempt)
    assert start.target == pytest.approx(kinematics.tool_point(dict(zip(config.JOINTS, t["anchor"]))) - SAG)
    assert start.jaws == 20.6
    steps, ended = prior.attempt_steps(t["state"], t["action"], t["anchor"], start)
    first = dict(zip(rl_obs.RESIDUAL_STATE, steps[0]["state"]))
    assert first["aim_x"] == first["aim_z"] == 0 and first["jaws_aim"] == 20.6
    proposal = kinematics.tool_point(dict(zip(config.JOINTS, t["action"][0]))) - start.target
    assert [first["act_dx"], first["act_dy"], first["act_dz"]] == pytest.approx(proposal, abs=1e-6)
    assert [s["frame"] for s in steps] == list(range(0, len(steps) * rl_actions.STRIDE, rl_actions.STRIDE))
    assert all(not s["action"].any() for s in steps)
    # it ends once ACT's jaws have been commanded shut for half a second, not at the trace's end
    shut = next(k for k, row in enumerate(t["action"]) if row[-1] < config.GRIP_CLOSED_BELOW)
    assert ended == "closed" and [s["done"] for s in steps].count(True) == 1 and steps[-1]["done"]
    assert shut + (rl_env.CLOSED_STEPS - 1) * rl_actions.STRIDE <= steps[-1]["frame"] + rl_actions.STRIDE
    assert steps[-1]["frame"] < len(t["action"]) - rl_actions.STRIDE


def test_each_step_gets_its_own_frame_and_the_graded_reward_comes_at_the_end(tmp_path):
    folder = session(tmp_path / "s_bench", [{}])
    attempt, spot, *rest = next(prior.attempts(folder, "pickup_mat_cl_v13"))
    made = prior.episode(folder, attempt, *rest, tile_at(BAND["high_px"] + 10), spot)
    assert [index_of(made["images"][s["frame"]]) for s in made["steps"]] == [s["frame"] % LEVELS for s in made["steps"]]
    edge = held_tile.far_edge(np.zeros((480, 640, 3), np.uint8), tile_at(BAND["high_px"] + 10))
    assert made["edge"] == edge and made["reward"].value == pytest.approx(1 - (edge - BAND["high_px"]) / 20, abs=1e-3)
    assert 0 < made["reward"].value < 1 and made["reward"].reasons == ("gripped high",)
    assert made["cuts"] == 0 and made["spot"] == "S6"


def test_only_the_base_policys_face_down_attempts_at_the_spots_with_a_sag_and_no_takeover_go_in(tmp_path):
    folder = session(tmp_path / "s_bench", [
        {}, {"tile": "5D"}, {"spot": "S4"}, {"policy": "pickup_mat_cl_v11"}, {"takeover_step": 40},
        {"hover_sag_xyz_m": None}, {"trace_takeover": 30}, {"success": False}])
    why = Counter()
    found = list(prior.attempts(folder, "pickup_mat_cl_v13", why=why))
    assert why == {"face up": 1, "another spot": 1, "a person took over": 1, "no hover sag logged (before it was)": 1}
    assert len(found) == 3                         # the first, the trace's own takeover (caught later) and the miss
    summary = prior.build([folder], "pickup_mat_cl_v13", tile_at(252), log=lambda *a: None)
    assert summary["episodes"] + summary["heldout"] == 2 and summary["left_out"]["a person took over"] == 2
    assert sorted(summary["by_spot"]["S6"]) == [0.0, 1.0]           # the miss scores 0, the fine grip 1


def test_the_guards_count_every_frame_held_under_the_floor_as_the_environment_would_cut_it():
    commands, _, _ = trace(SPOTS["S6"])
    deep, _ = kinematics.hover_command(*SPOTS["S6"], -0.01, 0.0)
    commands = np.vstack([commands] + [[list(deep.values())]] * 5)          # down under the floor, and held there
    assert prior.guard_cuts(commands, len(commands) - 1, []) == 5           # each from the guarded one before it
    assert prior.guard_cuts(commands, len(commands) - 6, []) == 0
    # and the steps' aim follows what would have been sent: never under the floor
    start = rl_actions.aim_of(dict(zip(config.JOINTS, commands[0])))
    steps, _ = prior.attempt_steps(commands, commands, commands[0], start)
    lowest = min(dict(zip(rl_obs.RESIDUAL_STATE, s["state"]))["aim_z"] for s in steps) + start.target[2]
    assert lowest > kinematics.tool_point(deep)[2] + 0.01     # the guarded command, not ACT's 1cm under the table


def test_an_old_trace_without_its_takeover_field_still_goes_in(tmp_path):
    folder = session(tmp_path / "s_bench", [{}])
    path = folder / "001_000000_back" / "act_trace.npz"
    t = dict(np.load(path))
    del t["takeover_step"]
    np.savez(path, **t)
    summary = prior.build([folder], "pickup_mat_cl_v13", tile_at(252), log=lambda *a: None)
    assert summary["episodes"] + summary["heldout"] == 1


def test_an_attempt_hovered_off_on_purpose_is_left_out(tmp_path):
    folder = session(tmp_path / "s_bench", [{"hover_perturb_xy": [0.006, 0.0]}, {"hover_perturb_xy": [0.0, 0.0]}])
    why = Counter()
    assert len(list(prior.attempts(folder, "pickup_mat_cl_v13", why=why))) == 1
    assert why == {"hover moved off on purpose": 1}
    with (folder / "events.jsonl").open("a") as f:
        f.write(json.dumps({"type": "bench_setup", "turn_hover": True}) + "\n")
    assert not list(prior.attempts(folder, "pickup_mat_cl_v13"))


def test_the_script_reports_and_a_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    import lerobot.utils.constants
    monkeypatch.setattr(lerobot.utils.constants, "HF_LEROBOT_HOME", tmp_path / "hf")
    folder = session(tmp_path / "s_bench", [{}, {"spot": "S1"}])
    summary = script.main(["--name", "me/residual", "--dry-run", "--sessions", str(folder), "--policy",
                           "pickup_mat_cl_v13"], segment=tile_at(252))
    out = capsys.readouterr().out
    assert summary["episodes"] + summary["heldout"] == 2 and "0 of ACT's" in out and "(dry run" in out
    assert not (tmp_path / "hf").exists()


@pytest.mark.slow
def test_lerobots_learner_loads_the_residual_data_and_takes_a_learning_step(monkeypatch, tmp_path):
    """The residual's starting data and config through the learner's own pieces, on CPU: 18 numbers of state, 4 actions."""
    import draccus
    import lerobot.utils.constants
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.rl.algorithms.factory import make_algorithm
    from lerobot.rl.buffer import ReplayBuffer
    from lerobot.rl.data_sources import OnlineOfflineMixer
    from lerobot.rl.train_rl import TrainRLServerPipelineConfig
    from lerobot.rl.trainer import RLTrainer

    monkeypatch.setattr(lerobot.utils.constants, "HF_LEROBOT_HOME", tmp_path / "hf")
    monkeypatch.setattr(config, "REPO", tmp_path)                    # outputs/rl/ goes under tmp_path
    monkeypatch.setattr(rl_prior, "vision_encoder", lambda: None)
    folders = [session(tmp_path / f"s{k}_bench", [{}, {"spot": "S1"}, {"spot": "S8"}]) for k in range(2)]
    summary = script.main(["--name", "me/residual", "--sessions", *map(str, folders), "--policy", "pickup_mat_cl_v13",
                           "--device", "cpu"], segment=tile_at(252))
    path = tmp_path / "outputs" / "rl" / "residual.json"
    settings = json.loads(path.read_text())
    settings["policy"]["vision_encoder_name"], settings["policy"]["freeze_vision_encoder"] = None, False   # no download
    path.write_text(json.dumps(settings))
    assert json.loads((tmp_path / "outputs" / "rl" / "residual.base.json").read_text())["base_policy"] == "pickup_mat_cl_v13"
    cfg = draccus.parse(TrainRLServerPipelineConfig, config_path=path, args=[])
    policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env)
    cfg.algorithm.policy_config = cfg.policy
    algorithm = make_algorithm(cfg.algorithm, policy)
    preprocessor, _ = make_pre_post_processors(policy_cfg=cfg.policy, dataset_stats=cfg.policy.dataset_stats)
    root = tmp_path / "hf" / "me" / "residual"
    offline = ReplayBuffer.from_lerobot_dataset(LeRobotDataset("me/residual", root=root), device="cpu",
                                                state_keys=cfg.policy.input_features.keys(), capacity=2000,
                                                optimize_memory=True)
    assert len(offline) == summary["steps"]
    batch = offline.sample(8)
    assert batch["state"][rl_obs.STATE_KEY].shape == (8, len(rl_obs.RESIDUAL_STATE)) and batch["action"].shape == (8, 4)
    trainer = RLTrainer(algorithm=algorithm, data_mixer=OnlineOfflineMixer(offline, offline, 0.5), batch_size=8,
                        preprocessor=preprocessor)
    losses = [float(v) for v in trainer.training_step().losses.values()]
    assert losses and all(np.isfinite(v) for v in losses)



def test_the_held_out_attempts_say_their_spots_for_the_learners_check(monkeypatch, tmp_path):
    """The held-out set keeps each attempt's spot, in the order written, so the check can tell S1-S3 from S6-S10."""
    import lerobot.utils.constants
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from mahjong import rl_residual_check
    monkeypatch.setattr(lerobot.utils.constants, "HF_LEROBOT_HOME", tmp_path / "hf")
    monkeypatch.setattr(config, "REPO", tmp_path)
    monkeypatch.setattr(rl_prior, "vision_encoder", lambda: None)
    spots = ["S1", "S2", "S3", "S6", "S8", "S10"]
    folder = session(tmp_path / "s_bench", [{"spot": s} for s in spots * 4])
    # which are held out is a hash of the session and attempt names: which spots that picks is fixed but arbitrary
    expected = [s for n, s in enumerate(spots * 4) if rl_prior.held_out(folder.name, f"{n + 1:03d}_000000_back", prior.HELDOUT_EVERY)]
    assert expected, "no attempt held out: give the made-up session more"
    summary = script.main(["--name", "me/residual", "--sessions", str(folder), "--policy", "pickup_mat_cl_v13",
                           "--device", "cpu"], segment=tile_at(252))
    apart = rl_prior.heldout_root(tmp_path / "hf" / "me" / "residual")
    assert summary["heldout_spots"] == expected and rl_residual_check.read_spots(apart) == expected
    assert LeRobotDataset("me/residual_heldout", root=apart).num_episodes == len(expected)


def test_one_attempt_in_three_is_held_out_and_the_demos_keep_one_in_ten():
    picks = [rl_prior.held_out("20261130_101646_bench", f"{n:03d}_000000_back", prior.HELDOUT_EVERY) for n in range(3000)]
    assert prior.HELDOUT_EVERY == 3 and abs(sum(picks) / len(picks) - 1 / 3) < 0.03
    assert rl_prior.HELDOUT_EVERY == 10                       # the driving policy's demos: as they were


def test_the_neighbours_are_the_sessions_own_layouts():
    """Attempts at the moved spots go in too, and that layout is turned 2.7 degrees from even-hand14."""
    walked = [{"id": "S6", "xy": [0.0996, 0.0378]}, {"id": "S1", "xy": [0.1448, 0.142]}]
    (near,) = prior.neighbours({"hover_xy": [0.12, 0.04]}, "S6", [{"type": "bench_setup", "spots": walked}])
    assert near == pytest.approx([0.12 + 0.0452, 0.04 + 0.1042])
    assert len(prior.neighbours({"hover_xy": [0.12, 0.04]}, "S6", [])) == len(SPOTS) - 1       # none logged: even-hand14's
