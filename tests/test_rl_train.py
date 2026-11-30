"""scripts/rl_train.py end to end on the simulated arm and the real bench, every command checked by the motion watchdog.
The fast tests stand in for the learner with a scripted agent and a link that keeps what it's sent; the slow one runs
LeRobot's real learner in its own process and talks to it over gRPC."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_train                                                                              # noqa: E402
from mahjong import config, layout, rl_actions, rl_actor, rl_obs, rl_prior, sim          # noqa: E402
from mahjong import session as sessions                                                    # noqa: E402
from mahjong.session import read_events                                                      # noqa: E402

STATE = {name: i for i, name in enumerate(rl_obs.STATE)}


def tile_at(row):
    def segment(frame):
        mask = np.zeros((480, 640), np.uint8)
        mask[row:430, 270:430] = 1
        return mask
    return segment


class Agent:
    """Straight down 36mm from the hover, then shuts the jaws."""
    loads = 0

    def __init__(self, cfg=None):
        pass

    def load(self, link):
        self.loads += 1
        return False

    def batch(self, observation):
        import torch
        return {k: torch.from_numpy(np.asarray(v)).unsqueeze(0) for k, v in observation.items()}

    def act(self, observation):
        action = np.zeros(len(rl_actions.ACTION), np.float32)
        if observation[rl_obs.STATE_KEY][STATE["aim_z"]] > -0.036:
            action[2] = -1.0
        else:
            action[4] = -1.0
        return action


class Link:
    made = []

    def __init__(self, cfg=None):
        self.sent, self.figures, self.closed = [], [], False
        Link.made.append(self)

    def wait_for_weights(self):
        pass

    def send(self, transitions, figures):
        self.sent.append(transitions)
        self.figures.append(figures)

    def close(self):
        self.closed = True


class Settings:
    job_name = "test"


@pytest.fixture
def fake_learner(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SESSIONS", tmp_path / "sessions")
    monkeypatch.setattr(rl_actor, "load_settings", lambda path, device=None: Settings())
    monkeypatch.setattr(rl_actor, "Agent", Agent)
    monkeypatch.setattr(rl_actor, "Link", Link)
    monkeypatch.setattr("builtins.input", lambda *a: "")
    Link.made.clear()
    path = tmp_path / "learner.json"
    path.write_text("{}")
    return ["--config", str(path), "--sim"]


def run(argv, tmp_path, row=260, **kwargs):
    bench = rl_train.main(argv, segment=tile_at(row), **kwargs)
    folder = next(p for p in (tmp_path / "sessions").iterdir() if p.name.endswith("_rl"))
    return bench, folder, read_events(folder)


def test_a_round_picks_judges_sends_and_returns_each_tile(fake_learner, tmp_path):
    bench, folder, events = run(fake_learner + ["--spots", "S1,S6"], tmp_path)
    attempts = [e for e in events if e["type"] == "attempt"]
    episodes = [e for e in events if e["type"] == "rl_episode"]
    assert [a["spot"] for a in attempts] == ["S1", "S6"] and all(a["success"] for a in attempts)
    assert [e["reward"] for e in episodes] == [1.0, 1.0] and all(e["sent"] and e["grip"] == "fine" for e in episodes)
    assert len([e for e in events if e["type"] == "return"]) == 2
    link = Link.made[0]
    assert link.closed and len(link.sent) == 2
    for transitions, episode in zip(link.sent, episodes):
        assert len(transitions) == episode["steps"]
        assert [t["reward"] for t in transitions] == [0.0] * (len(transitions) - 1) + [1.0]
        assert [t["done"] for t in transitions] == [False] * (len(transitions) - 1) + [True]
        assert transitions[0]["state"][rl_obs.IMAGE_KEY].shape == (1, 3, 128, 128)
        assert transitions[0]["action"].shape == (1, 5)
        assert transitions[0]["complementary_info"]["is_intervention"] is False
    assert [f["Interaction step"] for f in link.figures] == [episodes[0]["steps"], sum(e["steps"] for e in episodes)]
    for a in attempts:
        assert (folder / a["attempt_dir"] / "wrist.mp4").exists() and (folder / a["attempt_dir"] / "act_trace.npz").exists()
        assert a["grasp_xy"] and a["policy"] == "rl:test" and a["stop_reason"] == "done"
    assert events[-1]["type"] == "session_end"
    assert not sessions.counted_real(folder)


def test_a_high_grip_scores_zero_and_is_still_learned_from(fake_learner, tmp_path):
    bench, folder, events = run(fake_learner + ["--spots", "S6"], tmp_path, row=320)
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["reward"] == 0.0 and episode["reasons"] == ["gripped high"] and episode["sent"]


def test_a_bump_keyed_during_the_pickup_scores_zero(fake_learner, tmp_path, monkeypatch):
    original = Agent.act

    def act_and_press(self, observation):
        import bench as bench_script
        keys = bench_script.KeyMarks.live
        if observation[rl_obs.STATE_KEY][STATE["aim_z"]] == 0:
            keys.press("b")
        return original(self, observation)

    import bench as bench_script
    start = bench_script.KeyMarks.start

    def remember(self, phase):
        bench_script.KeyMarks.live = self
        start(self, phase)

    monkeypatch.setattr(bench_script.KeyMarks, "start", remember)
    monkeypatch.setattr(Agent, "act", act_and_press)
    bench, folder, events = run(fake_learner + ["--spots", "S6"], tmp_path)
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["reward"] == 0.0 and "bumped" in episode["reasons"][0]


def test_a_check_in_sends_nothing(fake_learner, tmp_path):
    bench, folder, events = run(fake_learner + ["--spots", "S6", "--check"], tmp_path)
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["reward"] == 1.0 and episode["check"] and not episode["sent"] and Link.made[0].sent == []


def test_a_takeover_is_logged_as_a_rescue_and_marked_in_what_is_sent(fake_learner, tmp_path):
    class Pad:
        asked, command = 0, None

        def arm_takeover(self):
            self.asked = 0

        def takeover_pressed(self):
            self.asked += 1
            return self.asked - 1 in (4, 12)            # four asks a step: during the second and fourth steps

        def start(self, arm):
            self.command = arm.commanded()

        def off_centre(self):
            return {}

        def step(self, arm, dt):
            arm.send(self.command)
            return self.command

    bench, folder, events = run(fake_learner + ["--spots", "S6"], tmp_path, teleop=Pad())
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["takeover_steps"] == 2
    assert any(e["type"] == "intervention" and e["kind"] == "takeover" for e in events)
    flags = [t["complementary_info"]["is_intervention"] for t in Link.made[0].sent[0]]
    assert sum(flags) == 2


def test_a_policy_that_never_closes_misses_and_the_next_spot_still_runs(fake_learner, tmp_path, monkeypatch):
    monkeypatch.setattr(Agent, "act", lambda self, observation: np.zeros(len(rl_actions.ACTION), np.float32))
    bench, folder, events = run(fake_learner + ["--spots", "S1,S6"], tmp_path)
    episodes = [e for e in events if e["type"] == "rl_episode"]
    assert [e["reward"] for e in episodes] == [0.0, 0.0] and all(e["sent"] for e in episodes)
    assert not [e for e in events if e["type"] == "return"]


def test_a_missing_config_is_refused():
    with pytest.raises(SystemExit):
        rl_train.parse_args(["--config", "no/such.json"])


@pytest.mark.slow
@pytest.mark.motion_unwatched      # an untrained policy presses on the tile it should pick: checked below, tile by tile
def test_with_lerobots_learner_running(monkeypatch, tmp_path):
    """The real learner in its own process, on the CPU, over gRPC: it sends its weights, takes the arm's transitions and
    trains on them with the starting data. The policy is untrained: its motion may only break one rule, against the tile it
    is there to pick."""
    import torch
    import lerobot.utils.constants
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import rl_prior as prior_script
    from test_rl_prior import episodes as made_up_demos

    monkeypatch.setattr(lerobot.utils.constants, "HF_LEROBOT_HOME", tmp_path / "home")
    root = tmp_path / "home" / "me" / "prior"
    dataset = LeRobotDataset.create(repo_id="me/prior", root=root, fps=rl_actions.RL_FPS, features=rl_prior.FEATURES,
                                    use_videos=False)
    summary = prior_script.build(made_up_demos(), dataset, tile_at(252), log=lambda *a: None)
    dataset.finalize()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    settings = rl_prior.learner_config("me/prior", root, tmp_path / "run", summary["frames"], device="cpu")
    settings.update(batch_size=8, save_checkpoint=False, log_freq=1)
    settings["policy"].update(online_step_before_learning=20,
                              actor_learner_config={"learner_port": port, "policy_parameters_push_frequency": 1})
    path = tmp_path / "learner.json"
    path.write_text(json.dumps(settings))
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    log = tmp_path / "learner.out"
    with open(log, "w") as out:
        learner = subprocess.Popen([sys.executable, "-m", "lerobot.rl.learner", f"--config_path={path}"], stdout=out,
                                   stderr=subprocess.STDOUT,
                                   # few threads: the learner and the actor share this CPU, and torch would take it all twice
                                   env={**os.environ, "HF_LEROBOT_HOME": str(tmp_path / "home"), "HF_HUB_OFFLINE": "1",
                                        "OMP_NUM_THREADS": "2"})
    try:
        monkeypatch.setattr(config, "SESSIONS", tmp_path / "sessions")
        # a tile the untrained policy lost is never re-laid on the sim: the person skips that spot rather than rescan forever
        monkeypatch.setattr("builtins.input", lambda prompt="", *a: "s" if "or s to skip" in prompt else "")
        bench = rl_train.main(["--config", str(path), "--sim", "--rounds", "2", "--spots", "S1,S6"], segment=tile_at(260))
        # 4 episodes, less any spot skipped. What the policy does is random, so an attempt can end up unjudged (the camera
        # check, a moved neighbour read as moved by hand): those stay unsent, every judged one is sent
        said = [(e["attempt_dir"], e["reward"], e["sent"], e["reasons"], e["steps"]) for e in bench.episodes]
        assert any(e["sent"] for e in bench.episodes), said
        assert all(e["sent"] == (e["reward"] is not None) for e in bench.episodes), said
        # every tile still on its spot but the two being picked from: those stay put, so any touch of one is a neighbour's
        neighbours = [s["xy"] for s in layout.load("even-hand14")["spots"] if s["id"] not in ("S1", "S6")]
        broken = [(kind, detail) for robot in sim.SimRobot.live for kind, detail, _ in robot.violations]
        elsewhere = [(kind, detail) for kind, detail in broken if kind != "onto_tile"
                     or any(f"({x:.3f}, {y:+.3f})" in detail for x, y in neighbours)]
        assert elsewhere == []
        end = time.time() + 60
        text = ""
        while time.time() < end:
            text = log.read_text(errors="replace") + "".join(p.read_text(errors="replace")
                                                            for p in (tmp_path / "run").rglob("*.log"))
            if "optimization step" in text.lower():
                break
            time.sleep(1)
        assert "optimization step" in text.lower(), text[-3000:]
        assert "Traceback" not in text, text[-3000:]
    finally:
        torch.set_num_threads(threads)
        learner.terminate()
        try:
            learner.wait(timeout=20)
        except subprocess.TimeoutExpired:
            learner.kill()
