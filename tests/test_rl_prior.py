"""The RL learner's starting data (mahjong/rl_prior.py, scripts/rl_prior.py), on made-up demos: no recordings, no arm. The
slow test loads the result with LeRobot's own learner code and takes one learning step."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_prior as script                                                    # noqa: E402
from mahjong import config, rl_actions, rl_env, rl_obs, rl_prior, rl_warmup  # noqa: E402
from test_rl_actions import demo                                             # noqa: E402

FRAME = np.zeros((480, 640, 3), np.uint8)


def tile_at(row):
    """A segmenter stub: a held tile whose far edge is at `row`."""
    def segment(frame):
        mask = np.zeros((480, 640), np.uint8)
        mask[row:430, 270:430] = 1
        return mask
    return segment


def test_a_demo_runs_as_an_episode_of_the_environment_would():
    commands = demo()
    steps = rl_prior.demo_steps(commands, commands)
    assert [s["frame"] for s in steps] == list(range(0, len(steps) * rl_actions.STRIDE, rl_actions.STRIDE))
    assert [s["done"] for s in steps] == [False] * (len(steps) - 1) + [True]
    state = dict(zip(rl_obs.STATE, steps[0]["state"]))
    assert state["aim_x"] == state["aim_z"] == state["aim_roll"] == 0
    # it ends after the jaws have been shut for as long as the environment waits
    jaws = commands[0][config.GRIPPER] + np.cumsum([s["action"][4] for s in steps]) * rl_actions.GRIP_STEP
    assert np.sum(jaws < config.GRIP_CLOSED_BELOW) == rl_env.CLOSED_STEPS
    assert all(np.abs(s["action"]).max() <= 1.0 and len(s["action"]) == len(rl_actions.ACTION) for s in steps)


def test_a_takeover_starts_where_the_person_did_and_is_still_measured_from_the_hover():
    commands = demo()
    takeover = 30
    steps = rl_prior.demo_steps(commands, commands, takeover)
    assert steps[0]["frame"] == takeover
    assert dict(zip(rl_obs.STATE, steps[0]["state"]))["aim_z"] < -0.005       # already part of the way down


def test_a_pause_at_the_hover_is_left_out_and_the_rest_runs_on():
    """Idle steps teach waiting (the ACT datasets' rule): a demo that sits 2s at the hover starts where it moves."""
    commands = demo()
    waiting = np.concatenate([np.repeat(commands[:1], 2 * config.FPS, axis=0), commands])
    steps = rl_prior.demo_steps(waiting, waiting)
    moving = rl_prior.demo_steps(commands, commands)
    assert steps[-1]["done"] and len(steps) <= len(moving) + 2
    from mahjong.dataset import IDLE_WINDOW
    assert steps[0]["frame"] >= 2 * config.FPS - IDLE_WINDOW
    still = [sum(not np.abs(s["action"]).any() for s in run) for run in (steps, moving)]
    assert still[0] <= still[1] + 1             # the shut jaws at the end as before, and one at the edge of the pause


def test_one_demo_in_ten_is_held_out_and_always_the_same_one():
    picks = [rl_prior.held_out("me/demos", e) for e in range(2000)]
    assert 0.07 < sum(picks) / len(picks) < 0.13
    assert picks == [rl_prior.held_out("me/demos", e) for e in range(2000)]
    assert rl_prior.heldout_root("/x/me/prior").name == "prior_heldout"


def test_held_out_demos_are_written_apart_and_not_counted_in_training(monkeypatch):
    monkeypatch.setattr(rl_prior, "held_out", lambda repo, episode: episode == 0)
    written = []

    class Data:
        def __init__(self, name):
            self.name = name

    monkeypatch.setattr(rl_prior, "write_episode", lambda dataset, *a: written.append(dataset.name))
    summary = script.build(episodes(), Data("train"), tile_at(252), log=lambda *a: None, heldout=Data("heldout"))
    assert written == ["heldout"] and summary["episodes"] == 0 and summary["heldout"] == 1


def test_a_demo_whose_jaws_never_stay_shut_gives_nothing():
    commands = demo()
    assert rl_prior.demo_steps(commands[:60], commands[:60]) is None


def test_only_a_face_down_demo_with_a_fine_grip_qualifies():
    fine = {"tile_name": "face_down"}
    assert rl_prior.qualifies(fine, FRAME, tile_at(252)) == (True, None)
    assert rl_prior.qualifies(fine, FRAME, tile_at(300))[1] == "gripped high"
    assert rl_prior.qualifies(fine, FRAME, tile_at(220))[1] == "gripped low"
    assert rl_prior.qualifies(fine, FRAME, lambda f: None)[1] == "grip not measured"
    assert "face up" in rl_prior.qualifies({"tile_name": "7B"}, FRAME, tile_at(252))[1]
    assert rl_prior.qualifies({**fine, "policy": "v", "takeover_frame": None}, FRAME, tile_at(252))[1] == "nobody took over"


def test_a_close_the_held_pitch_cannot_reach_is_left_out():
    commands = demo()
    assert rl_prior.reproducible(commands)
    tilted = commands.copy()
    flex = config.JOINTS.index("wrist_flex")
    tilted[10:, flex] -= 12.0                      # the person tipped the wrist forward on the way down
    assert not rl_prior.reproducible(tilted)
    assert not rl_prior.reproducible(commands[:30])                          # never shuts
    assert rl_prior.reproducible(demo(roll_turn=30.0))
    assert not rl_prior.reproducible(demo(roll_turn=60.0))                   # a tile lying sideways: past the box


def test_a_demo_without_a_spot_takes_the_one_its_tile_was_seen_at():
    assert rl_prior.spot_of({"spot": "S3", "detection_xy": [0.14, 0.04]}) == "S3"
    assert rl_prior.spot_of({"detection_xy": [0.145, 0.037]}) == "S6"
    assert rl_prior.spot_of({"spot": "L", "detection_xy": [0.20, 0.25]}) is None
    assert rl_prior.spot_of({}) is None


def episodes():
    commands = demo()
    return {"made/up": [(0, {"tile_name": "face_down", "spot": "S6"}, commands, commands, lambda f: FRAME),
                        (1, {"tile_name": "7B", "spot": "S8"}, commands, commands, lambda f: pytest.fail("face up isn't read")),
                        (2, {"tile_name": "back", "spot": "S1"}, commands[:60], commands[:60], lambda f: FRAME)]}


def test_the_count_says_what_was_kept_and_why_not():
    summary = script.build(episodes(), None, tile_at(252), log=lambda *a: None)
    assert summary["episodes"] == 1 and summary["priority"]["S6"] == 1 and summary["priority"]["S8"] == 0
    assert summary["left_out"] == {"face up (no grip band)": 1, "the jaws never stay shut at its end": 1}


def test_a_name_that_exists_is_refused_and_an_unknown_policy_too(monkeypatch, tmp_path):
    import lerobot.utils.constants
    monkeypatch.setattr(lerobot.utils.constants, "HF_LEROBOT_HOME", tmp_path)
    (tmp_path / "me" / "prior").mkdir(parents=True)
    with pytest.raises(SystemExit, match="exists"):
        script.main(["--name", "me/prior", "--dataset", "made/up"])
    with pytest.raises(SystemExit, match="registered"):
        script.main(["--name", "me/prior", "--recipe", "nope"])


@pytest.mark.slow
def test_lerobots_learner_loads_the_data_and_takes_a_learning_step(monkeypatch, tmp_path):
    """The pieces the learner is made of, on CPU: its config parser, replay buffer, policy, SAC and one training step. Not
    covered: the actor / learner transport (needs grpcio)."""
    import draccus
    import lerobot.utils.constants
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.rl.algorithms.factory import make_algorithm
    from lerobot.rl.buffer import ReplayBuffer
    from lerobot.rl.data_sources import OnlineOfflineMixer
    from lerobot.rl.train_rl import TrainRLServerPipelineConfig
    from lerobot.rl.trainer import RLTrainer

    monkeypatch.setattr(lerobot.utils.constants, "HF_LEROBOT_HOME", tmp_path)
    root = tmp_path / "me" / "prior"
    dataset = LeRobotDataset.create(repo_id="me/prior", root=root, fps=rl_actions.RL_FPS, features=rl_prior.FEATURES,
                                    use_videos=False)
    summary = script.build(episodes(), dataset, tile_at(252), log=lambda *a: None)
    dataset.finalize()
    path = tmp_path / "learner.json"
    rl_prior.write_config(path, rl_prior.learner_config("me/prior", root, tmp_path / "run", summary["frames"], device="cpu"))
    cfg = draccus.parse(TrainRLServerPipelineConfig, config_path=path, args=[])
    policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env)
    cfg.algorithm.policy_config = cfg.policy
    algorithm = make_algorithm(cfg.algorithm, policy)
    preprocessor, _ = make_pre_post_processors(policy_cfg=cfg.policy, dataset_stats=cfg.policy.dataset_stats)
    offline = ReplayBuffer.from_lerobot_dataset(LeRobotDataset("me/prior", root=root), device="cpu",
                                                state_keys=cfg.policy.input_features.keys(), capacity=200,
                                                optimize_memory=True)
    assert len(offline) == summary["frames"]
    batch = offline.sample(8)
    assert batch["state"][rl_obs.IMAGE_KEY].shape == (8, 3, 128, 128) and batch["action"].shape == (8, 5)
    trainer = RLTrainer(algorithm=algorithm, data_mixer=OnlineOfflineMixer(offline, offline, 0.5), batch_size=8,
                        preprocessor=preprocessor)
    stats = trainer.training_step()
    losses = [v for v in stats.losses.values()]
    assert losses and all(np.isfinite(float(v)) for v in losses)
    # and the actor's side: an action from an observation shaped like the environment's
    observation = {k: v[:1] for k, v in batch["state"].items()}
    action = policy.eval().select_action(preprocessor.process_observation(observation))
    assert action.shape[-1] == len(rl_actions.ACTION) and float(action.abs().max()) <= 1.0 + 1e-6


def test_the_check_scores_coming_down_and_heading_the_demos_way():
    demo_xyz = np.array([[0, 0, -0.8], [0, 0, -0.5], [0.6, 0, 0], [0, 0, 0.01], [0, -0.4, -0.3]])
    same = rl_warmup.agreement(demo_xyz * 0.5, demo_xyz)
    assert same == {"comes_down": 1.0, "direction": 1.0, "moving_steps": 4, "descending_steps": 3}
    hovering = rl_warmup.agreement(np.tile([0.0, 0.0, 0.05], (5, 1)), demo_xyz)     # what the policy did on the arm
    assert hovering["comes_down"] == 0.0
    # the gate: both the replayed descent and the direction (the hovering policy fails the first, untrained ones the second)
    assert rl_warmup.passed({"reached": 0.9, "direction": 0.8})
    assert not rl_warmup.passed({"reached": 0.28, "direction": 0.91})               # hovered on the arm
    assert not rl_warmup.passed({"reached": 0.88, "direction": 0.49})               # untrained, one draw
    assert not rl_warmup.passed({"reached": 0.12, "direction": 0.32})               # and another


def test_only_the_pinned_image_model_is_built_and_it_is_checked_each_time(monkeypatch):
    checked = []
    monkeypatch.setattr(rl_prior, "vision_encoder", lambda: checked.append(1) or "/here/snapshot")
    assert rl_prior.resolve_vision(None) is None
    assert rl_prior.resolve_vision(rl_prior.VISION_REPO) == "/here/snapshot"
    assert rl_prior.resolve_vision("/elsewhere/hub/models--lerobot--resnet10/snapshots/abc") == "/here/snapshot"
    assert len(checked) == 2
    with pytest.raises(SystemExit, match="pinned"):
        rl_prior.resolve_vision("someone/resnet10")


def test_a_changed_image_model_file_is_refused(monkeypatch, tmp_path):
    import huggingface_hub
    for name in rl_prior.VISION_CODE_SHA256:
        (tmp_path / name).write_text("changed")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, revision: str(tmp_path))
    with pytest.raises(SystemExit, match="isn't the code that was read"):
        rl_prior.vision_encoder()
