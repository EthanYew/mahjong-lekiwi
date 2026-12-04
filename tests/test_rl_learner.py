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
from mahjong import rl_actions, rl_actor, rl_learner, rl_memory, rl_obs, rl_prior, rl_reward  # noqa: E402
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


def test_a_save_is_on_disk_before_the_one_before_it_goes(tmp_path, monkeypatch):
    run, seen = tmp_path / "run", []
    save(run, "0000000", "first")
    monkeypatch.setattr(os, "sync", lambda: seen.append(((run / "dataset.save1").exists(),
                                                         rl_learner.read_saved(run)["save"])))
    save(run, "0000200", "second")
    assert seen == [(True, 1), (True, 2)] and not list(run.rglob("*.save*"))


def test_a_damaged_record_says_so_and_fresh_still_starts_over(tmp_path):
    run = tmp_path / "run"
    save(run, "0000000", "first")
    (run / "saved.json").write_bytes(b"\0" * 40)
    with pytest.raises(SystemExit, match="--fresh"):
        rl_learner.prepare(run)
    assert rl_learner.prepare(run, fresh=True, now=NOW) is None
    assert (tmp_path / "run.replaced-20261130_120000" / "dataset" / "steps").exists()


def test_a_config_changed_since_the_run_began_is_named(tmp_path, monkeypatch):
    monkeypatch.setenv(rl_learner.rl_memory.SCOPE_ENV, "20")          # already under a limit: no restart
    monkeypatch.setattr(rl_learner, "listening", lambda host, port: False)     # a learner training meanwhile isn't this
    before = {"batch_size": 256, "policy": {"device": "cuda", "actor_learner_config": {"learner_port": 1}}}
    after = {"batch_size": 256, "policy": {"device": "cuda", "actor_learner_config": {"learner_port": 2}}}
    assert rl_learner.differences(before, before) == []
    assert rl_learner.differences(before, after) == ["policy.actor_learner_config.learner_port"]
    run = tmp_path / "run"
    rl_learner.protected_save(run, "0000000", writer(run, "0000000", "first"), {"step": 0, "config": {**before,
                              "output_dir": str(run), "policy": {}}})
    config = tmp_path / "learner.json"
    config.write_text(json.dumps({"batch_size": 8, "output_dir": str(run), "policy": {}}))
    with pytest.raises(SystemExit, match="batch_size.*--fresh"):
        rl_learner.main(config)


def test_what_the_arm_sent_during_a_save_is_taken_in_before_the_queues_close(monkeypatch):
    monkeypatch.setattr(rl_learner, "DRAIN_SETTLE_S", 0.0)
    state = rl_learner.Run(None)
    taken = []

    def transitions(**kwargs):
        assert not kwargs["shutdown_event"].is_set()
        taken.append((kwargs["transition_queue"], kwargs["replay_buffer"]))

    state.take_the_rest(transitions, lambda **kwargs: None, "queue", "messages")
    assert taken == []                                              # not ready: there are no buffers to put them in
    state.ready, state.cfg = True, type("Cfg", (), {"dataset": type("Data", (), {"repo_id": "me/prior"})})
    state.made["replay_buffer"] = "replay"
    state.take_the_rest(transitions, lambda **kwargs: {"Interaction step": 9}, "queue", "messages")
    assert taken == [("queue", "replay")] and state.last_message == {"Interaction step": 9}


def test_weights_nobody_has_taken_are_dropped_for_the_new_ones():
    waiting = ["old", "older"]
    push = rl_learner.newest_only(lambda parameters_queue, algorithm: parameters_queue.append(algorithm),
                                  lambda queue, block: queue.clear())
    push(parameters_queue=waiting, algorithm="new")
    assert waiting == ["new"]


def test_a_closed_terminal_stops_it_and_what_it_prints_then_goes_to_the_log(tmp_path):
    """In a process of its own: the signal moves its output."""
    log = tmp_path / "closed.log"
    code = (f"import sys, time; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n"
            "from mahjong import rl_learner\n"
            f"rl_learner.Stop.log = {str(log)!r}\n"
            "stop = rl_learner.Stop()\n"
            "print('up', flush=True)\n"
            "assert stop.shutdown_event.wait(30)\n"
            "print('still printing', flush=True); rl_learner.say('saved')\n")
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert child.stdout.readline() == b"up\n"
    child.stdout.close()                # the terminal goes
    child.stderr.close()
    child.send_signal(signal.SIGHUP)
    assert child.wait(timeout=60) == 0
    text = log.read_text()
    assert "stopping" in text and "still printing" in text and "saved" in text


@pytest.mark.slow
def test_a_new_run_learns_the_demos_before_it_sends_weights_and_saves_it_with_nothing_from_the_arm(monkeypatch, tmp_path):
    """The warm-up on the real learner: the arm gets no weights until it's done, and stopping saves it with an empty buffer,
    which a resume then starts from."""
    import torch
    import lerobot.utils.constants
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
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
    settings = rl_prior.learner_config("me/prior", root, run, demos, device="cpu")
    settings.update(batch_size=8, log_freq=1)
    settings["policy"]["actor_learner_config"].update(learner_port=port)
    path = tmp_path / "learner.json"
    path.write_text(json.dumps(settings))
    env = {**os.environ, "HF_LEROBOT_HOME": str(home), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2"}
    torch.set_num_threads(2)
    cfg = rl_actor.load_settings(path, "cpu")
    learner = Learner(tmp_path, "warm", env, "--config", str(path), "--warmup", "60")
    link = None
    try:
        link = rl_actor.Link(cfg)
        learner.wait_for("warm-up on the")
        assert link.parameters.empty()                     # none of the untrained policy's
        learner.wait_for("ready")
        link.wait_for_weights(30)
        text = learner.text()
        assert "warm-up done: 60 updates" in text and text.index("warm-up done") < text.index("ready")
        link.close()
        link = None
        learner.stop()
        saved = rl_learner.read_saved(run)
        assert saved["step"] == 60 and saved["arm_steps"] == 0 and saved["warmup"]["updates"] == 60
        assert saved["warmup"]["error_after"] < saved["warmup"]["error_before"]
        learner = Learner(tmp_path, "again", env, "--config", str(path))
        learner.wait_for("ready")
        text = learner.text()
        assert "the saved policy came back" in text and "warm-up on the" not in text
        learner.stop()
    finally:
        if link is not None:
            link.close()
        learner.process.kill()


def test_the_limit_holds_what_starts_and_leaves_the_desktop_room():
    need = rl_memory.need_gb(16682)
    assert 7 < need < 8                                  # 3.4GB of steps over the learner's own
    assert rl_memory.limit_for(16682, 20, free_gb=26)[0] == 20
    assert rl_memory.limit_for(16682, 20, free_gb=15)[0] == 12
    limit, why = rl_memory.limit_for(16682, 20, free_gb=9)
    assert limit is None and "needs about 7GB" in why and "only 9GB" in why
    limit, why = rl_memory.limit_for(16682, 4, free_gb=25)
    assert limit is None and "over --memory-gb 4" in why


def test_it_refuses_to_start_without_room_and_names_the_biggest_programs(monkeypatch):
    monkeypatch.delenv(rl_memory.SCOPE_ENV, raising=False)
    monkeypatch.setattr(rl_memory, "available_gb", lambda: 6.0)
    monkeypatch.setattr(rl_memory, "biggest", lambda n=5: [(14.1, 143899, "python something.py")])
    monkeypatch.setattr(rl_memory.os, "execvp", lambda *a: pytest.fail("restarted without room"))
    with pytest.raises(SystemExit, match="(?s)needs about.*14.1GB  143899  python something.py"):
        rl_memory.run_capped(16682)


def test_with_room_it_restarts_itself_under_a_limit_and_no_swap(monkeypatch):
    # set, then removed: monkeypatch then restores it afterwards. A delenv of an unset variable records nothing, so the
    # "20.0" run_capped writes stayed for every later test, and the real learner's test then started "already under a
    # limit" and never said so (2026-12-01, test_the_real_learner_saves_when_stopped_...)
    monkeypatch.setenv(rl_memory.SCOPE_ENV, "")
    monkeypatch.delenv(rl_memory.SCOPE_ENV)
    monkeypatch.setattr(rl_memory, "available_gb", lambda: 26.0)
    monkeypatch.setattr(rl_memory, "can_limit", lambda: True)
    ran = []
    monkeypatch.setattr(rl_memory.os, "execvp", lambda program, argv: ran.append(argv))
    rl_memory.run_capped(16682, 20, log=lambda *a: None)
    assert ran and ran[0][:3] == ["systemd-run", "--user", "--scope"]
    assert "MemoryMax=20480M" in ran[0] and "MemorySwapMax=0" in ran[0]
    assert os.environ[rl_memory.SCOPE_ENV] == "20.0"
    ran.clear()
    rl_memory.run_capped(16682, 20, log=lambda *a: None)       # already under one
    assert ran == []


def test_without_a_user_systemd_it_runs_unlimited_and_says_so(monkeypatch):
    monkeypatch.delenv(rl_memory.SCOPE_ENV, raising=False)
    monkeypatch.setattr(rl_memory, "can_limit", lambda: False)
    monkeypatch.setattr(rl_memory.os, "execvp", lambda *a: pytest.fail("restarted"))
    said = []
    rl_memory.run_capped(16682, log=said.append)
    assert "without one" in said[0]


def test_a_save_cut_off_after_a_warm_up_only_save_leaves_no_half_buffer(tmp_path):
    run = tmp_path / "run"
    rl_learner.protected_save(run, "0005000", writer(run, "0005000", "warm"), {"step": 5000, "arm_steps": 0})
    _remove = rl_learner._remove
    _remove(run / "dataset")                         # a warm-up-only save writes no online buffer
    with pytest.raises(KeyboardInterrupt):
        save(run, "0005100", "with arm steps", stop_after=3)        # the online buffer written, the save cut off
    assert (run / "dataset").exists()
    rl_learner.repair(run)
    assert not (run / "dataset").exists() and rl_learner.read_saved(run)["checkpoint"] == "0005000"


def test_the_guard_trips_near_the_limit_on_memory_that_cannot_be_dropped(tmp_path):
    (tmp_path / "memory.max").write_text("1000\n")
    (tmp_path / "memory.stat").write_text("anon 850\nfile 900\n")
    guard = rl_memory.Guard(tmp_path)
    assert guard.used() == 850 and not guard.full()
    (tmp_path / "memory.stat").write_text("anon 910\nfile 0\n")
    assert guard.full()
    (tmp_path / "memory.max").write_text("max\n")
    assert not rl_memory.Guard(tmp_path).full()


@pytest.mark.slow
def test_the_buffer_loads_a_step_at_a_time_into_what_lerobots_loader_gives(monkeypatch, tmp_path):
    import torch
    import lerobot.utils.constants
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.rl.buffer import ReplayBuffer
    import rl_prior as prior_script
    from test_rl_prior import episodes as made_up_demos

    monkeypatch.setattr(lerobot.utils.constants, "HF_LEROBOT_HOME", tmp_path)
    dataset = LeRobotDataset.create(repo_id="me/prior", root=tmp_path / "prior", fps=rl_actions.RL_FPS,
                                    features=rl_prior.FEATURES, use_videos=False)
    prior_script.build(made_up_demos(), dataset, tile_at(252), log=lambda *a: None)
    dataset.finalize()
    keys = [rl_obs.IMAGE_KEY, rl_obs.STATE_KEY]
    for optimize in (True, False):
        theirs = ReplayBuffer.from_lerobot_dataset(dataset, device="cpu", state_keys=keys, capacity=500,
                                                   optimize_memory=optimize)
        ours = rl_memory._replay_buffer().from_lerobot_dataset(dataset, device="cpu", state_keys=keys, capacity=500,
                                                              optimize_memory=optimize)
        assert len(ours) == len(theirs) == len(dataset) and ours.position == theirs.position
        n = len(dataset)
        for key in keys:
            assert torch.equal(ours.states[key][:n], theirs.states[key][:n])
            if not optimize:
                assert torch.equal(ours.next_states[key][:n], theirs.next_states[key][:n])
        for name in ("actions", "rewards", "dones"):
            assert torch.equal(getattr(ours, name)[:n], getattr(theirs, name)[:n])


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
    episode.infos = [{} for _ in range(steps)]      # one per step, as the loop keeps them: without them nothing was sent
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
        learner = start("first", "--warmup", "0")
        link, _ = connect()
        link.close()
        link, agent = connect()
        attempt(link, agent, 10)                    # under the 20 steps it learns from
        time.sleep(3)
        link.close()
        learner.stop()
        assert rl_learner.read_saved(run) == {"save": 1, "checkpoint": "0000000", "step": 0, "arm_steps": 10,
                                              "demo_steps": demos, "warmup": {}, "config": settings}
        assert "under a" in learner.text() and "memory limit" in learner.text()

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
        interactions = json.loads((run / "checkpoints" / "last" / "training_state" / "training_step.json").read_text())
        assert interactions["interaction_step"] > 0
    finally:
        torch.set_num_threads(threads)
        for link in links:
            if not link.stop.is_set():
                link.close()
        for learner in learners:
            learner.process.kill()


def test_a_warm_up_stopped_partway_is_finished_on_the_next_start(monkeypatch):
    asked = []

    def warm_up(algorithm, demos, batch_size, preprocessor, updates, stop, log, copy):
        assert copy                                  # the policy that drives copies its demos
        asked.append(updates)
        return updates, {"updates": updates, "target": updates, "error_before": 0.1, "error_after": 0.05,
                         "spread_before": 0.2, "spread_after": 0.15}

    monkeypatch.setattr(rl_learner.rl_warmup, "warm_up", warm_up)
    state = rl_learner.Run({"warmup": {"updates": 300, "target": 5000, "error_before": 0.2, "spread_before": 1.09}},
                           warmup=5000)
    state.cfg = type("Cfg", (), {"resume": True, "batch_size": 8})
    state.made = {"algorithm": None, "offline": None, "processors": (None, None)}
    assert state._warm_up() == 4700 and asked == [4700]
    assert state.warmed["updates"] == 5000 and state.warmed["error_before"] == 0.2
    assert state._warm_up() == 0                      # finished: a later resume does none


def test_a_first_run_into_a_folder_that_does_not_exist_yet_gets_past_the_lock(tmp_path, monkeypatch):
    monkeypatch.delenv(rl_memory.SCOPE_ENV, raising=False)

    class Limited(Exception):
        pass

    def stop_there(*args, **kwargs):
        raise Limited

    monkeypatch.setattr(rl_memory, "run_capped", stop_there)
    monkeypatch.setattr(rl_learner, "listening", lambda host, port: False)     # a learner training meanwhile isn't this
    config = tmp_path / "learner.json"
    config.write_text(json.dumps({"output_dir": str(tmp_path / "new" / "deeper" / "run"), "policy": {},
                                  "dataset": {"root": str(tmp_path / "none")}}))
    with pytest.raises(Limited):                     # reached the memory limit's step, the lock taken and let go
        rl_learner.main(config)


def test_no_check_after_a_stop_or_on_an_unfinished_warm_up(monkeypatch):
    monkeypatch.setattr(rl_learner.rl_warmup, "check", lambda *a, **k: pytest.fail("checked"))
    state = rl_learner.Run(None)

    class Stop:
        def __init__(self, stopped):
            self.shutdown_event = type("E", (), {"is_set": lambda self: stopped})()

    state.made = {"stop": Stop(True)}
    state.warmed = {"updates": 5000, "target": 5000}
    assert state._checked()                          # stopped: saved now, judged on the next start
    state.made = {"stop": Stop(False)}
    state.warmed = {"updates": 300, "target": 5000}
    assert state._checked() and "check" not in state.warmed


def test_an_attempt_sends_one_transition_per_step_and_a_step_without_its_info_is_an_error():
    """Pickup.finish pairs steps with infos: a plain zip sent nothing for a made-up episode with none, and said it had sent
    it (the slow learner test failed on main from 12-01 to 12-04)."""
    import torch

    class Agent:
        def batch(self, observation):
            return {"x": torch.zeros(1)}

    class Link:
        def __init__(self):
            self.sent = []

        def alive(self):
            return True

        def send(self, transitions, message):
            self.sent.append(transitions)

    def episode(infos):
        made = rl_actor.Episode("001")
        made.steps = [({}, np.zeros(len(rl_actions.ACTION), np.float32), {}, False) for _ in range(2)]
        made.infos = [{} for _ in range(infos)]
        return made
    link = Link()
    pickup = rl_actor.Pickup(Agent(), link, {})
    assert pickup.finish(episode(2), rl_reward.Reward(1.0, ())) and len(link.sent[0]) == 2
    with pytest.raises(ValueError):
        pickup.finish(episode(1), rl_reward.Reward(1.0, ()))
