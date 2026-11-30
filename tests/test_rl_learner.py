"""scripts/rl_learner.py: the run folder's saves (fast, with a stand-in for LeRobot's writer), and the real learner in its own
process taking made-up attempts, stopping, saving and resuming (slow)."""
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_learner as learner_script                                                     # noqa: E402
from mahjong import rl_actions, rl_actor, rl_learner, rl_obs, rl_prior, rl_reward       # noqa: E402
from test_rl_train import tile_at                                                        # noqa: E402

NOW = datetime(2026, 11, 30, 12, 0, 0)


def writer(run, checkpoint, text, stop_after=None):
    """As LeRobot saves: the checkpoint and `last`, then each buffer folder removed and written again. stop_after: cut off
    after that many of those steps."""
    def write():
        steps = [lambda: _file(run / "checkpoints" / checkpoint / "policy", text),
                 lambda: (_unlink(run / "checkpoints" / "last"),
                          (run / "checkpoints" / "last").symlink_to(checkpoint)),
                 lambda: _file(run / "dataset" / "steps", text),
                 lambda: _file(run / "dataset_offline" / "steps", text)]
        for i, step in enumerate(steps):
            if i == stop_after:
                _file(run / "dataset" / "half", "half written")
                raise KeyboardInterrupt
            step()
    return write


def _file(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _unlink(path):
    if path.is_symlink():
        path.unlink()


def held(run):
    return {"policy": (run / "checkpoints" / "last" / "policy").read_text(),
            "dataset": (run / "dataset" / "steps").read_text(), "offline": (run / "dataset_offline" / "steps").read_text()}


def save(run, checkpoint, text, **cut):
    rl_learner.protected_save(run, checkpoint, writer(run, checkpoint, text, **cut), {"step": int(checkpoint)})


def test_a_finished_save_is_what_the_folder_holds_and_leaves_no_copies(tmp_path):
    run = tmp_path / "run"
    save(run, "0000000", "first")
    save(run, "0000200", "second")
    assert rl_learner.read_saved(run) == {"save": 2, "checkpoint": "0000200", "step": 200}
    assert held(run) == {"policy": "second", "dataset": "second", "offline": "second"}
    assert (run / "checkpoints" / "0000000" / "policy").read_text() == "first"
    assert not list(run.rglob("*.save*"))


@pytest.mark.parametrize("checkpoint", ["0000200", "0000000"])           # a later step, and the same step saved again
@pytest.mark.parametrize("stop_after", [0, 1, 2, 3])
def test_a_save_cut_off_anywhere_leaves_the_one_before(tmp_path, checkpoint, stop_after):
    run = tmp_path / "run"
    save(run, "0000000", "first")
    with pytest.raises(KeyboardInterrupt):
        save(run, checkpoint, "second", stop_after=stop_after)
    assert rl_learner.prepare(run, fresh=False, now=NOW)["checkpoint"] == "0000000"
    assert held(run) == {"policy": "first", "dataset": "first", "offline": "first"}
    assert not (run / "dataset" / "half").exists() and not list(run.rglob("*.save*"))
    save(run, checkpoint, "third")
    assert held(run) == {"policy": "third", "dataset": "third", "offline": "third"}


def test_a_second_failed_save_does_not_write_over_the_good_copy(tmp_path):
    run = tmp_path / "run"
    save(run, "0000000", "first")
    for cut in (3, 1):
        with pytest.raises(KeyboardInterrupt):
            save(run, "0000200", "bad", stop_after=cut)
    rl_learner.repair(run)
    assert held(run) == {"policy": "first", "dataset": "first", "offline": "first"}


def test_a_run_that_never_saved_or_is_replaced_is_moved_aside_never_deleted(tmp_path):
    run = tmp_path / "run"
    assert rl_learner.prepare(run, fresh=False) is None and not run.exists()
    with pytest.raises(KeyboardInterrupt):
        save(run, "0000000", "first", stop_after=3)
    assert rl_learner.prepare(run, fresh=False, now=NOW) is None
    assert not run.exists() and (tmp_path / "run.unsaved-20261130_120000" / "dataset" / "steps").exists()
    save(run, "0000000", "kept")
    assert rl_learner.prepare(run, fresh=True, now=NOW) is None
    assert (tmp_path / "run.replaced-20261130_120000" / "dataset" / "steps").read_text() == "kept"


def test_a_second_learner_is_refused_before_it_touches_the_run(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        settings = {"output_dir": str(tmp_path / "run"),
                    "policy": {"actor_learner_config": {"learner_port": s.getsockname()[1]}}}
        with pytest.raises(SystemExit, match="already listening"):
            rl_learner.only_one("config.json", settings)
    lock = rl_learner.only_one("config.json", settings)
    with pytest.raises(SystemExit, match="already running"):
        rl_learner.only_one("config.json", settings)
    lock.close()


def test_a_missing_config_is_refused():
    with pytest.raises(SystemExit):
        learner_script.parse_args(["--config", "no/such.json"])


class Learner:
    """scripts/rl_learner.py in its own process, its output in a file."""

    def __init__(self, folder, name, env, *args):
        self.log = folder / f"{name}.out"
        script = Path(__file__).resolve().parents[1] / "scripts" / "rl_learner.py"
        self.process = subprocess.Popen([sys.executable, str(script), *args], stdout=open(self.log, "w"),
                                        stderr=subprocess.STDOUT, env=env)

    def text(self):
        return self.log.read_text(errors="replace")

    def wait_for(self, words, seconds=120):
        end = time.time() + seconds
        while words not in self.text():
            assert self.process.poll() is None and time.time() < end, f"no {words!r}:\n{self.text()[-4000:]}"
            time.sleep(0.5)

    def stop(self):
        self.process.send_signal(signal.SIGINT)
        code = self.process.wait(timeout=120)
        assert code == 0, self.text()[-4000:]


def attempt(link, agent, steps, taken=0):
    """One made-up attempt sent as rl_train.py sends it; the first `taken` steps were a person's."""
    def observation():
        return {rl_obs.IMAGE_KEY: np.random.rand(3, rl_obs.IMAGE_SIZE, rl_obs.IMAGE_SIZE).astype(np.float32),
                rl_obs.STATE_KEY: np.zeros(len(rl_obs.STATE), np.float32)}
    episode = rl_actor.Episode("001")
    episode.steps = [(observation(), np.zeros(len(rl_actions.ACTION), np.float32), observation(), i < taken)
                     for i in range(steps)]
    assert rl_actor.Pickup(agent, link, {}).finish(episode, rl_reward.Reward(1.0, ()))


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_real_learner_saves_when_stopped_and_resumes_its_policy_and_buffers(monkeypatch, tmp_path, device):
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    import lerobot.utils.constants
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from safetensors.torch import load_file
    import rl_prior as prior_script
    from test_rl_prior import episodes as made_up_demos

    home = tmp_path / "home"
    monkeypatch.setattr(lerobot.utils.constants, "HF_LEROBOT_HOME", home)
    root = home / "me" / "prior"
    dataset = LeRobotDataset.create(repo_id="me/prior", root=root, fps=rl_actions.RL_FPS, features=rl_prior.FEATURES,
                                    use_videos=False)
    demos = prior_script.build(made_up_demos(), dataset, tile_at(252), log=lambda *a: None)["frames"]
    dataset.finalize()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    run = tmp_path / "run"
    settings = rl_prior.learner_config("me/prior", root, run, demos, device=device)
    settings.update(batch_size=8, log_freq=1)
    settings["policy"].update(online_step_before_learning=20,
                              actor_learner_config={"learner_port": port, "policy_parameters_push_frequency": 1})
    path = tmp_path / "learner.json"
    path.write_text(json.dumps(settings))
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    env = {**os.environ, "HF_LEROBOT_HOME": str(home), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2"}
    cfg = rl_actor.load_settings(path, "cpu")
    learners, links = [], []

    def start(name, *args):
        learners.append(Learner(tmp_path, name, env, "--config", str(path), *args))
        return learners[-1]

    def connect():
        links.append(rl_actor.Link(cfg))
        agent = rl_actor.Agent(cfg)
        links[-1].wait_for_weights(30)
        assert agent.load(links[-1])
        return links[-1], agent

    def policy_saved():
        return load_file(run / "checkpoints" / "last" / "pretrained_model" / "model.safetensors")

    try:
        # a check-in sends nothing; the training run after it still gets weights, with nothing trained yet
        learner = start("first")
        link, _ = connect()
        link.close()
        link, agent = connect()
        attempt(link, agent, 10)                    # under the 20 steps it learns from
        time.sleep(3)
        link.close()
        learner.stop()
        assert rl_learner.read_saved(run) == {"save": 1, "checkpoint": "0000000", "step": 0, "arm_steps": 10,
                                              "demo_steps": demos}

        # resumed before it ever learned, then it learns
        learner = start("second")
        link, agent = connect()
        attempt(link, agent, 30, taken=5)
        learner.wait_for("Number of optimization step: 5")
        link.close()
        learner.stop()
        text = learner.text()
        assert "the saved policy came back" in text and "carrying on from 0 training updates and 10 arm steps" in text
        second = rl_learner.read_saved(run)
        assert second["save"] == 2 and second["step"] >= 5 and second["arm_steps"] == 40
        assert second["demo_steps"] == demos + 5            # the person's steps join the demos
        saved = policy_saved()

        # resumed after learning: the policy it saved comes back, and it goes on from there, saving as it trains too
        learner = start("third", "--save-minutes", "0")
        link, agent = connect()
        learner.wait_for("ready")
        attempt(link, agent, 10)
        learner.wait_for("saved in")                # a save from the training loop, before it's stopped
        learner.wait_for(f"Number of optimization step: {second['step'] + 5}")
        link.close()
        learner.stop()
        text = learner.text()
        assert f"the saved policy came back ({len(saved)} of {len(saved)} tensors)" in text, text[-3000:]
        assert "the saved critics came back" in text
        third = rl_learner.read_saved(run)
        assert third["save"] >= 3 and third["step"] >= second["step"] + 5
        assert third["arm_steps"] == 50 and third["demo_steps"] == demos + 5
        assert "SAVING FAILED" not in text and "Traceback" not in text, text[-3000:]
        assert not list(run.rglob("*.save*")) and not list(tmp_path.glob("run.*-*"))
    finally:
        torch.set_num_threads(threads)
        for link in links:
            if not link.stop.is_set():
                link.close()
        for learner in learners:
            learner.process.kill()
