"""mahjong/rl_residual_check.py: the correction policy's leash, a person's steps past the limit left out, and the check before a
check-in, calibrated on policies it must fail (fast), and on LeRobot's real actor (slow)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mahjong import rl_actions, rl_learner, rl_obs, rl_prior, rl_residual, rl_residual_check as check  # noqa: E402

SPOTS = ["S1", "S2", "S3", "S6", "S8", "S10"] * 4         # 24 held-out attempts, 4 a spot
STEPS = 30                                                  # each: 3s, the jaws narrowing from step 22


def jaws(steps=STEPS, narrow_at=22):
    return np.array([30.0] * narrow_at + [5.0] * (steps - narrow_at))


def episodes(spots=SPOTS):
    index = np.repeat(np.arange(len(spots)), STEPS)
    return index, np.tile(jaws(), len(spots))


def x_mm(mm):
    return mm / 1000 / check.LIMIT[0]


def actions_for(spots, x_of_spot):
    """Every step's action: a correction of x_of_spot(spot) mm along x, nothing else."""
    rows = [np.tile([x_mm(x_of_spot(s)), 0, 0, 0], (STEPS, 1)) for s in spots]
    return np.concatenate(rows)


# --- the check, calibrated ---

def test_the_zero_start_is_safe_to_train_but_passes_no_check_in():
    index, aim = episodes()
    result = check.figures(np.zeros((len(index), 4)), index, aim, SPOTS)
    assert result["safe"] and not result["passed"] and result["size"] and result["direction"] == "no evidence"
    assert "no check-in yet" in check.describe(result)
    assert result["median_mm"] == 0 and result["at_limit"] == 0 and result["episodes"] == len(SPOTS)


def test_a_constant_3mm_everywhere_passes_on_size_and_fails_on_direction_in_one_half():
    index, aim = episodes()
    result = check.figures(actions_for(SPOTS, lambda s: 3.0), index, aim, SPOTS)
    assert result["size"] and result["median_mm"] == pytest.approx(3.0)
    assert result["halves"]["S1-S3"] == {"toward": 12, "away": 0, "none": 0}
    assert result["halves"]["S6-S10"] == {"toward": 0, "away": 12, "none": 0}
    assert result["direction"] is False and not result["passed"]
    assert "FAILED" in check.describe(result) and "WRONG" in check.describe(result)


def test_random_corrections_fail_on_size():
    index, aim = episodes()
    for seed in range(5):
        noisy = np.random.default_rng(seed).uniform(-1, 1, (len(index), 4))
        result = check.figures(noisy, index, aim, SPOTS)
        assert not result["size"] and not result["passed"], result


def test_corrections_toward_the_middle_in_both_halves_pass():
    index, aim = episodes()
    result = check.figures(actions_for(SPOTS, lambda s: 2.0 * check.TOWARD[s]), index, aim, SPOTS)
    assert result["direction"] is True and result["passed"] and "PASSED" in check.describe(result)


def test_the_close_is_the_half_second_before_the_jaws_narrow_not_after():
    assert list(check.close_window(jaws())) == [17, 18, 19, 20, 21]
    assert list(check.close_window(np.full(8, 30.0))) == [3, 4, 5, 6, 7]       # never narrows: its last steps
    assert list(check.close_window(np.full(3, 5.0))) == [0]                     # narrow from the start
    # a correction only after the jaws narrow (frozen there on the arm) isn't the one at the close
    index, aim = episodes()
    late = actions_for(SPOTS, lambda s: -3.0 * check.TOWARD[s])
    late[np.tile(np.arange(STEPS) < 22, len(SPOTS))] = 0
    assert check.figures(late, index, aim, SPOTS)["direction"] == "no evidence"


def test_one_spot_wrong_in_a_half_where_the_rest_are_right_still_passes_by_majority():
    index, aim = episodes()
    result = check.figures(actions_for(SPOTS, lambda s: 2.0 * check.TOWARD[s] * (-1 if s == "S3" else 1)), index, aim,
                           SPOTS)
    assert result["halves"]["S1-S3"] == {"toward": 8, "away": 4, "none": 0} and result["passed"]


def test_without_spots_the_direction_is_unchecked_and_says_so():
    index, aim = episodes()
    result = check.figures(actions_for(SPOTS, lambda s: 3.0), index, aim, None)
    assert result["direction"] == "no evidence" and not result["spots_known"] and not result["passed"]
    assert "spots don't match its attempts" in check.describe(result)


def test_a_spots_list_that_misses_episodes_fails_rather_than_skipping_them():
    # the spots file is read by episode order: one short of the episodes, the last episode is never judged, and a
    # check that skips it must not pass on the rest (the zero start passes on size and would pass with no direction)
    index, aim = episodes()
    result = check.figures(np.zeros((len(index), 4)), index, aim, SPOTS[:-1])
    assert result["episodes"] == len(SPOTS) and not result["spots_known"] and not result["passed"]


def test_a_spots_list_longer_than_the_episodes_is_not_their_spots():
    # write_spots writes one entry per held-out attempt, so a longer list is another dataset's (a stale file)
    index, aim = episodes()
    result = check.figures(np.zeros((len(index), 4)), index, aim, SPOTS + ["S1"])
    assert not result["spots_known"] and not result["passed"]


def test_an_empty_held_out_set_does_not_pass_with_a_spots_file():
    result = check.figures(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), [])
    assert result["steps"] == 0 and not result["passed"]


def test_too_many_steps_at_the_limit_fail_even_with_a_small_median():
    index, aim = episodes()
    actions = np.zeros((len(index), 4))
    actions[: len(index) // 5, 3] = 1.0                        # a fifth of the steps turn the wrist to its limit
    result = check.figures(actions, index, aim, SPOTS)
    assert result["median_mm"] == 0 and result["at_limit"] == pytest.approx(0.2) and not result["passed"]


def test_spots_and_the_newest_check_round_trip(tmp_path):
    check.write_spots(tmp_path / "heldout", SPOTS)
    assert check.read_spots(tmp_path / "heldout") == SPOTS and check.read_spots(tmp_path) is None
    assert check.latest(tmp_path / "run") is None
    check.record(tmp_path / "run", {"passed": True, "step": 5})
    check.record(tmp_path / "run", {"passed": False, "step": 9})
    assert check.latest(tmp_path / "run") == {"passed": False, "step": 9}
    assert not list((tmp_path / "run").glob("*.tmp"))


def test_a_correction_config_is_told_from_the_policy_that_drives():
    def config(actions):
        return {"policy": {"output_features": {"action": {"type": "ACTION", "shape": [actions]}}}}
    assert check.is_residual(config(len(rl_obs.CORRECTION)))
    assert not check.is_residual(config(len(rl_actions.ACTION)))
    assert not check.is_residual(None) and not check.is_residual({})


# --- the leash ---

class Actor:
    """The parts of LeRobot's actor rl_warmup._distribution reads."""

    def __init__(self, torch, features=6):
        self.encoder = lambda state, cache=None, detach=False: state
        self.encoder_is_shared = False
        self.network = torch.nn.Identity()
        self.mean_layer, self.std_layer = torch.nn.Linear(features, 4), torch.nn.Linear(features, 4)
        torch.nn.init.uniform_(self.mean_layer.bias, 0.5, 1.0)

    def parameters(self):
        return [*self.mean_layer.parameters(), *self.std_layer.parameters()]


def test_the_leash_pulls_the_correction_toward_zero_and_adds_to_the_actor_loss():
    import torch
    torch.manual_seed(0)
    actor = Actor(torch)
    algorithm = type("SAC", (), {})()
    algorithm.policy = type("Policy", (), {"actor": actor})()
    algorithm._compute_loss_actor = lambda batch: torch.tensor(0.0)        # the critics say nothing
    check.leashed(algorithm, weight=1.0)
    batch = {"state": torch.randn(32, 6)}
    optimiser = torch.optim.SGD(actor.parameters(), lr=0.1)
    first = None
    for _ in range(200):
        loss = algorithm._compute_loss_actor(batch)
        first = first if first is not None else float(loss.detach())
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    assert first > 0.5 and algorithm.leash < 0.01 * first
    assert float(check.leash_cost(actor, batch)) == pytest.approx(algorithm.leash, rel=0.2, abs=1e-4)


def test_a_zero_start_is_recognised_and_anything_else_is_not():
    import torch
    actor = Actor(torch)
    assert not check.starts_at_zero(actor)
    rl_residual.zero_start(actor)
    assert check.starts_at_zero(actor)


# --- a person's steps past the limit ---

class Buffer:
    def __init__(self):
        self.added = []

    def add(self, **transition):
        self.added.append(transition)

    def __len__(self):
        return len(self.added)


def test_a_persons_steps_past_the_limit_are_left_out_and_the_rest_lose_the_mark():
    import torch
    buffer = check.WithoutBeyond(Buffer())
    for beyond in (False, True, torch.tensor([True]), torch.tensor([False])):
        buffer.add(state=1, complementary_info={"is_intervention": True, check.BEYOND: beyond})
    buffer.add(state=2, complementary_info={"is_intervention": False})           # an arm script that doesn't mark them
    buffer.add(state=3, complementary_info=None)
    assert buffer.dropped == 2 and len(buffer) == 4
    assert all(check.BEYOND not in (t["complementary_info"] or {}) for t in buffer.buffer.added)
    # the attempt's last step keeps its reward and its end, past the limit or not
    buffer.add(state=4, reward=1.0, done=True, complementary_info={check.BEYOND: True})
    assert buffer.dropped == 2 and buffer.buffer.added[-1]["reward"] == 1.0


# --- in the learner ---

class Stop:
    def __init__(self, stopped=False):
        self.shutdown_event = type("E", (), {"is_set": lambda self: stopped})()


def residual_run(tmp_path, **kwargs):
    settings = {"policy": {"output_features": {"action": {"shape": [len(rl_obs.CORRECTION)]}}}}
    state = rl_learner.Run(None, config=settings, **kwargs)
    state.cfg = type("Cfg", (), {"output_dir": str(tmp_path / "run")})
    state.made = {"stop": Stop()}
    return state


def test_a_correction_policy_that_fails_its_check_is_kept_from_the_arm_unless_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(rl_learner.rl_warmup, "check", lambda *a, **k: pytest.fail("the driving policy's check"))
    state = residual_run(tmp_path)
    monkeypatch.setattr(state, "residual_check", lambda: {"safe": False, "passed": False})
    assert not state._checked() and state.check_failed and state.exit_code(True) == 2
    state = residual_run(tmp_path, skip_check=True)
    monkeypatch.setattr(state, "residual_check", lambda: {"safe": False, "passed": False})
    assert state._checked()
    state = residual_run(tmp_path)

    def broken():
        raise KeyError("observation.state")
    monkeypatch.setattr(state, "residual_check", broken)                    # a check that breaks is a fail, not a crash
    assert not state._checked() and state.check_failed
    assert check.latest(tmp_path / "run")["passed"] is False


def test_a_safe_correction_policy_goes_to_the_arm_to_train_though_it_passes_no_check_in(monkeypatch, tmp_path):
    state = residual_run(tmp_path)                                          # the zero start, or training couldn't begin
    monkeypatch.setattr(state, "residual_check", lambda: {"safe": True, "passed": False})
    assert state._checked() and not state.check_failed


def test_without_held_out_attempts_a_correction_policy_fails_its_check(tmp_path):
    state = residual_run(tmp_path)
    state.cfg.dataset = type("D", (), {"root": str(tmp_path / "me" / "residual"), "repo_id": "me/residual"})
    assert not state._checked() and state.check_failed
    assert check.latest(tmp_path / "run") == {**check.latest(tmp_path / "run"), "passed": False,
                                              "error": "no held-out attempts"}


def test_the_learner_checks_again_while_it_trains_and_a_check_that_breaks_records_a_fail(monkeypatch, tmp_path):
    state = residual_run(tmp_path, save_minutes=1000)
    state.last_save = 1e18
    calls = []
    monkeypatch.setattr(state, "residual_check", lambda: calls.append(1))
    state.save_if_due()
    assert calls == [1]
    state.last_check = 1e18                                  # just checked: not again yet
    state.save_if_due()
    assert calls == [1]

    def broken():
        raise RuntimeError("out of memory")
    state.last_check = 0
    monkeypatch.setattr(state, "residual_check", broken)
    state.save_if_due()
    assert check.latest(tmp_path / "run")["passed"] is False


def test_only_a_correction_policys_buffers_leave_out_steps_past_the_limit(tmp_path):
    online, offline = Buffer(), Buffer()
    driving = rl_learner.Run(None, config={"policy": {"output_features": {"action": {"shape": [5]}}}})
    kwargs = {"replay_buffer": online, "offline_replay_buffer": offline, "transition_queue": None}
    assert driving._buffers(kwargs) == kwargs
    state = residual_run(tmp_path)
    wrapped = state._buffers(kwargs)
    assert isinstance(wrapped["replay_buffer"], check.WithoutBeyond) and wrapped["replay_buffer"].buffer is online
    assert state._buffers(kwargs)["replay_buffer"] is wrapped["replay_buffer"]     # one count across calls
    wrapped["offline_replay_buffer"].add(state=1, complementary_info={check.BEYOND: True})
    assert offline.added == []


# --- on LeRobot's real actor (slow) ---

def residual_dataset(tmp_path, spots, monkeypatch):
    """A made-up held-out set shaped as rl_residual_prior.py writes it, and a learner config for it."""
    import lerobot.utils.constants
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    monkeypatch.setattr(lerobot.utils.constants, "HF_LEROBOT_HOME", tmp_path)
    features = {**rl_prior.FEATURES,
                rl_obs.STATE_KEY: {"dtype": "float32", "shape": (len(rl_obs.RESIDUAL_STATE),),
                                   "names": list(rl_obs.RESIDUAL_STATE)},
                "action": {"dtype": "float32", "shape": (len(rl_obs.CORRECTION),), "names": list(rl_obs.CORRECTION)}}
    root = tmp_path / "me" / "residual_heldout"
    dataset = LeRobotDataset.create(repo_id="me/residual_heldout", root=root, fps=rl_actions.RL_FPS, features=features,
                                    use_videos=False)
    rng = np.random.default_rng(0)
    for _ in spots:
        for step, opening in enumerate(jaws()):
            state = np.zeros(len(rl_obs.RESIDUAL_STATE), np.float32)
            state[2] = -0.0015 * step                          # coming down
            state[4] = state[5] = opening
            dataset.add_frame({rl_obs.IMAGE_KEY: rng.integers(0, 255, (128, 128, 3), dtype=np.uint8),
                               rl_obs.STATE_KEY: state, "action": np.zeros(4, np.float32),
                               rl_prior.REWARD_KEY: np.array([0.0], np.float32),
                               rl_prior.DONE_KEY: np.array([step == STEPS - 1]), "task": "pick"})
        dataset.save_episode()
    dataset.finalize()
    check.write_spots(root, spots)
    settings = rl_prior.learner_config("me/residual_heldout", root, tmp_path / "run", len(spots) * STEPS, device="cpu")
    shapes = settings["policy"]
    state_feature = {"type": "STATE", "shape": [len(rl_obs.RESIDUAL_STATE)]}
    action_feature = {"type": "ACTION", "shape": [len(rl_obs.CORRECTION)]}
    shapes["input_features"][rl_obs.STATE_KEY] = state_feature
    shapes["output_features"]["action"] = action_feature
    settings["env"]["features"].update({rl_obs.STATE_KEY: state_feature, "action": action_feature})
    shapes["dataset_stats"][rl_obs.STATE_KEY] = {"min": [float(v) for v in rl_obs.RESIDUAL_LOW],
                                                 "max": [float(v) for v in rl_obs.RESIDUAL_HIGH]}
    shapes["dataset_stats"]["action"] = {"min": [-1.0] * 4, "max": [1.0] * 4}
    return LeRobotDataset("me/residual_heldout", root=root), settings


@pytest.mark.slow
def test_on_lerobots_actor_the_check_passes_the_zero_start_and_fails_random_weights(monkeypatch, tmp_path):
    """The calibration on the real actor: LeRobot's own untrained actor, and one with random weights in its mean layer as an
    untrained network would have without LeRobot's small start, against the zero start."""
    import draccus
    import torch
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.rl.train_rl import TrainRLServerPipelineConfig

    dataset, settings = residual_dataset(tmp_path, SPOTS, monkeypatch)
    assert check.is_residual(settings)
    path = tmp_path / "learner.json"
    rl_prior.write_config(path, settings)
    cfg = draccus.parse(TrainRLServerPipelineConfig, config_path=path, args=[])
    preprocessor, _ = make_pre_post_processors(policy_cfg=cfg.policy, dataset_stats=cfg.policy.dataset_stats)
    scores = {}
    for seed in range(3):
        torch.manual_seed(seed)
        policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env)
        actor = policy.actor
        scores[f"lerobot untrained {seed}"] = check.check(actor, preprocessor, dataset, "cpu", SPOTS)
        torch.nn.init.orthogonal_(actor.mean_layer.weight)
        torch.nn.init.uniform_(actor.mean_layer.bias, -1, 1)
        scores[f"random weights {seed}"] = check.check(actor, preprocessor, dataset, "cpu", SPOTS)
        rl_residual.zero_start(actor)
        scores[f"zero start {seed}"] = check.check(actor, preprocessor, dataset, "cpu", SPOTS)
    print(json.dumps({k: {f: v[f] for f in ("median_mm", "at_limit", "direction", "passed")} for k, v in scores.items()},
                     indent=1))
    for seed in range(3):
        assert scores[f"zero start {seed}"]["safe"] and not scores[f"zero start {seed}"]["passed"] and scores[f"zero start {seed}"]["direction"] == "no evidence"
        assert not scores[f"random weights {seed}"]["passed"]


def test_a_correction_policys_warm_up_trains_the_critics_alone(monkeypatch, tmp_path):
    asked = []

    def warm_up(algorithm, demos, batch_size, preprocessor, updates, stop, log, copy):
        asked.append(copy)
        return updates, {"updates": updates, "target": updates, "critics_only": True, "critic_loss_before": 0.5,
                         "critic_loss_after": 0.1}

    monkeypatch.setattr(rl_learner.rl_warmup, "warm_up", warm_up)
    state = residual_run(tmp_path, warmup=100)
    state.cfg.resume, state.cfg.batch_size = False, 8
    state.made.update(algorithm=None, offline=None, processors=(None, None))
    assert state._warm_up() == 100 and asked == [False] and state.warmed["critic_loss_before"] == 0.5


@pytest.mark.slow
def test_the_real_learner_starts_a_correction_policy_at_zero_warms_the_critics_and_writes_its_check(monkeypatch, tmp_path):
    """A correction policy's run through scripts/rl_learner.py: zero start, the leash, critics-only warm-up, the check
    on the held-out attempts written for the arm, then ready."""
    import os
    import socket
    import lerobot.utils.constants
    import rl_residual_prior as prior_script
    from test_rl_learner import Learner
    from test_rl_prior import tile_at
    from test_rl_residual_prior import session
    from mahjong import config

    home = tmp_path / "hf"
    monkeypatch.setattr(lerobot.utils.constants, "HF_LEROBOT_HOME", home)
    monkeypatch.setattr(config, "REPO", tmp_path)
    monkeypatch.setattr(rl_prior, "vision_encoder", lambda: None)
    folder = session(tmp_path / "s_bench", [{"spot": s} for s in ["S1", "S2", "S3", "S6", "S8", "S10"] * 4])
    prior_script.main(["--name", "me/residual", "--sessions", str(folder), "--policy", "pickup_mat_cl_v13",
                       "--device", "cpu"], segment=tile_at(252))
    path = tmp_path / "outputs" / "rl" / "residual.json"
    settings = json.loads(path.read_text())
    settings["policy"]["vision_encoder_name"], settings["policy"]["freeze_vision_encoder"] = None, False   # no download
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        settings["policy"]["actor_learner_config"]["learner_port"] = s.getsockname()[1]
    settings.update(batch_size=8, log_freq=1)
    path.write_text(json.dumps(settings))
    env = {**os.environ, "HF_LEROBOT_HOME": str(home), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2"}
    learner = Learner(tmp_path, "residual", env, "--config", str(path), "--warmup", "30")
    try:
        learner.wait_for("ready", seconds=300)
        text = learner.text()
        assert "starts at no correction" in text and "the leash" in text
        assert "warm-up of the critics alone" in text and "warm-up done: 30 updates" in text
        assert "SAFE to train" in text and "no corrections yet" in text, text[-3000:]
        newest = check.latest(settings["output_dir"])
        assert newest["safe"] and not newest["passed"] and newest["median_mm"] == 0 and newest["spots_known"]
        learner.stop()
    finally:
        learner.process.kill()


def test_held_out_data_that_cannot_be_read_is_not_read_again_at_every_update(monkeypatch, tmp_path):
    root = tmp_path / "me" / "residual_heldout"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text("{}")                       # there, but unreadable
    state = residual_run(tmp_path)
    state.cfg.dataset = type("D", (), {"root": str(tmp_path / "me" / "residual"), "repo_id": "me/residual"})
    state.last_save = 1e18
    reads = []

    def unreadable(*a, **k):
        reads.append(1)
        raise OSError("a corrupt frame")
    monkeypatch.setattr(check, "loaded", unreadable)
    import lerobot.datasets.lerobot_dataset as lerobot_dataset
    monkeypatch.setattr(lerobot_dataset, "LeRobotDataset", lambda *a, **k: None)
    state.save_if_due()
    state.save_if_due()
    assert reads == [1] and check.latest(tmp_path / "run")["passed"] is False
