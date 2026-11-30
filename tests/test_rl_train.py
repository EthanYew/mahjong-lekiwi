"""scripts/rl_train.py end to end on the simulated arm and the real bench, every command checked by the motion watchdog.
The fast tests stand in for the learner with a scripted agent and a link that keeps what it's sent; the slow one runs
LeRobot's real learner in its own process and talks to it over gRPC."""
import json
import os
import signal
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
from mahjong import config, layout, rl_actions, rl_actor, rl_memory, rl_obs, rl_prior, sim  # noqa: E402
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
    made, dies_after = [], None

    def __init__(self, cfg=None):
        self.sent, self.figures, self.closed = [], [], False
        Link.made.append(self)

    def wait_for_weights(self):
        pass

    def alive(self):
        return self.dies_after is None or len(self.sent) < self.dies_after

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


def test_a_takes_over_in_a_check_in_too(fake_learner, tmp_path):
    """2026-11-30: in a check-in A did nothing, and Esc was the only way to stop an erratic arm."""
    bench, folder, events = run(fake_learner + ["--spots", "S6", "--check"], tmp_path, teleop=Pad())
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["takeover_steps"] == 2 and episode["check"] and not episode["sent"] and Link.made[0].sent == []
    assert any(e["type"] == "intervention" and e["kind"] == "takeover" for e in events)


class Pad:
    """Presses A during the second and fourth steps (four asks a step), and holds the arm where it is while it drives."""
    asked, command = 0, None

    def arm_takeover(self):
        self.asked = 0

    def takeover_pressed(self):
        self.asked += 1
        return self.asked - 1 in (4, 12)

    def start(self, arm):
        self.command = arm.commanded()

    def off_centre(self):
        return {}

    def step(self, arm, dt):
        arm.send(self.command)
        return self.command


def test_a_takeover_is_logged_as_a_rescue_and_marked_in_what_is_sent(fake_learner, tmp_path):
    bench, folder, events = run(fake_learner + ["--spots", "S6"], tmp_path, teleop=Pad())
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["takeover_steps"] == 2
    assert any(e["type"] == "intervention" and e["kind"] == "takeover" for e in events)
    flags = [t["complementary_info"]["is_intervention"] for t in Link.made[0].sent[0]]
    assert sum(flags) == 2
    attempt = next(e for e in events if e["type"] == "attempt")
    assert attempt["takeover_step"] == flags.index(True) and "person_grasp_xy" in attempt     # not the policy's grasp
    assert not (folder / "hover_corrections.jsonl").exists()


def test_the_correction_models_get_no_samples_from_training_on_the_arm(fake_learner, tmp_path, monkeypatch):
    real = tmp_path / "hover_real.jsonl", tmp_path / "returns_real.jsonl"
    original = rl_train.bench.Bench.__init__

    def as_on_the_arm(self, args):
        original(self, args)
        self.samples_path, self.returns_path = real

    monkeypatch.setattr(rl_train.bench.Bench, "__init__", as_on_the_arm)
    bench, folder, events = run(fake_learner + ["--spots", "S6"], tmp_path)
    assert [e["type"] for e in events].count("return") == 1
    assert (folder / "hover_corrections.jsonl").exists() and not any(path.exists() for path in real)


def test_a_learner_that_goes_stops_the_run_before_the_next_pickup(fake_learner, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Link, "dies_after", 1)
    with pytest.raises(SystemExit, match="learner has gone"):
        run(fake_learner + ["--spots", "S1,S6", "--rounds", "2"], tmp_path)
    folder = next(p for p in (tmp_path / "sessions").iterdir() if p.name.endswith("_rl"))
    events = read_events(folder)
    assert [e["type"] for e in events].count("attempt") == 1 and events[-1]["type"] == "session_end"
    assert Link.made[0].closed and "may not have reached it" in capsys.readouterr().out


def test_ctrl_c_low_over_a_near_spot_lifts_straight_up_before_the_way_to_rest(fake_learner, tmp_path, monkeypatch):
    original, lifted = Agent.act, []

    def act_then_interrupt(self, observation):
        if observation[rl_obs.STATE_KEY][STATE["aim_z"]] < -0.02:
            from mahjong import arm as arms
            lift = arms.Arm.lift

            def seen(arm, near_shoulder=False):
                before = arm.tip_clearance()[0]
                lift(arm, near_shoulder=near_shoulder)
                lifted.append((near_shoulder, before, arm.tip_clearance()[0]))

            monkeypatch.setattr(arms.Arm, "lift", seen)
            raise KeyboardInterrupt
        return original(self, observation)

    monkeypatch.setattr(Agent, "act", act_then_interrupt)
    bench, folder, events = run(fake_learner + ["--spots", "S6"], tmp_path)
    assert any(e["type"] == "intervention" and e["kind"] == "interrupted" for e in events)
    near_shoulder, before, after = lifted[0]
    assert near_shoulder and before < 0.03 and after > 0.04
    assert Link.made[0].sent == []


def test_weights_that_cannot_see_backs_are_refused(fake_learner, tmp_path, monkeypatch):
    monkeypatch.setattr(sim, "SEES_BACKS", False)
    with pytest.raises(SystemExit, match="class"):
        run(fake_learner + ["--spots", "S6"], tmp_path)
    assert Link.made[0].closed


def test_a_policy_that_never_closes_misses_and_the_next_spot_still_runs(fake_learner, tmp_path, monkeypatch):
    monkeypatch.setattr(Agent, "act", lambda self, observation: np.zeros(len(rl_actions.ACTION), np.float32))
    bench, folder, events = run(fake_learner + ["--spots", "S1,S6"], tmp_path)
    episodes = [e for e in events if e["type"] == "rl_episode"]
    assert [e["reward"] for e in episodes] == [0.0, 0.0] and all(e["sent"] for e in episodes)
    assert not [e for e in events if e["type"] == "return"]


def test_a_scripted_squeeze_is_logged_apart_from_the_policys_close(fake_learner, tmp_path, monkeypatch):
    def stops_short(self, observation):
        action = np.zeros(len(rl_actions.ACTION), np.float32)
        if observation[rl_obs.STATE_KEY][STATE["aim_z"]] > -0.036:
            action[2] = -1.0
        elif observation[rl_obs.STATE_KEY][STATE["jaws_aim"]] > 8.5:
            action[4] = -0.5
        return action

    monkeypatch.setattr(Agent, "act", stops_short)
    bench, folder, events = run(fake_learner + ["--spots", "S6"], tmp_path)
    attempt = next(e for e in events if e["type"] == "attempt")
    assert 5.0 <= attempt["rl_squeezed_from"] < 12.0 and attempt["success"]
    assert attempt["grasp_step"] is None and attempt["grasp_clearance_m"] is None


def test_a_camera_lost_on_the_closing_step_still_logs_the_close(fake_learner, tmp_path, monkeypatch):
    """The jaws are sent shut, then the frame doesn't come: the held tile's attempt must say where they closed."""
    read = sim.SimWristCamera.read

    def lost_once_shut(self):
        return (False, None) if self.arm.commanded()["gripper"] < config.GRIP_CLOSED_BELOW else read(self)

    monkeypatch.setattr(sim.SimWristCamera, "read", lost_once_shut)
    bench, folder, events = run(fake_learner + ["--spots", "S6"], tmp_path)
    attempt = next(e for e in events if e["type"] == "attempt")
    assert attempt["stop_reason"] == "camera" and attempt["success"] and attempt["grasp_step"] is not None
    assert Link.made[0].sent == []


def test_the_wrist_window_shows_who_drives_and_its_keys_reach_the_bench(fake_learner, tmp_path, monkeypatch):
    """Keys pressed in the window: b noted as a bump, Esc stopping the attempt, as from the terminal."""
    shown = []

    def view(frame, text):
        shown.append(text)
        return {3: "b", 6: "esc"}.get(len(shown))

    real = rl_actor.Pickup.__init__

    def with_view(self, *args, **kwargs):
        real(self, *args, **{**kwargs, "view": view})

    monkeypatch.setattr(rl_actor.Pickup, "__init__", with_view)
    bench, folder, events = run(fake_learner + ["--spots", "S6"], tmp_path, teleop=Pad())
    assert shown[0] == "POLICY drives: A takes over" and "YOU drive: A hands back" in shown
    attempt = next(e for e in events if e["type"] == "attempt")
    assert attempt["stop_reason"] == "aborted"
    keys = next(e for e in events if e["type"] == "keys")
    assert [p["kind"] for p in keys["presses"]] == ["collided"]


def test_window_keys_are_named_as_the_terminal_names_them():
    assert [rl_train.key_name(c) for c in (-1, 27, ord("b"), 0x10062, 13, ord(" "))] == [None, "esc", "b", "b", None, None]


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
    settings.update(batch_size=8, log_freq=1)
    settings["policy"].update(online_step_before_learning=20,
                              actor_learner_config={"learner_port": port, "policy_parameters_push_frequency": 1})
    path = tmp_path / "learner.json"
    path.write_text(json.dumps(settings))
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    log = tmp_path / "learner.out"
    with open(log, "w") as out:
        script = Path(__file__).resolve().parents[1] / "scripts" / "rl_learner.py"
        learner = subprocess.Popen([sys.executable, str(script), "--config", str(path), "--warmup", "20"], stdout=out,
                                   stderr=subprocess.STDOUT,
                                   # few threads: the learner and the actor share this CPU, and torch would take it all twice
                                   env={**os.environ, "HF_LEROBOT_HOME": str(tmp_path / "home"), "HF_HUB_OFFLINE": "1",
                                        "OMP_NUM_THREADS": "2", rl_memory.SCOPE_ENV: "20"})   # test_rl_learner tries the limit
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
        learner.send_signal(signal.SIGINT)
        assert learner.wait(timeout=120) == 0, log.read_text(errors="replace")[-3000:]
        saved = json.loads((tmp_path / "run" / "saved.json").read_text())
        assert saved["arm_steps"] == sum(e["steps"] for e in bench.episodes if e["sent"])
    finally:
        torch.set_num_threads(threads)
        learner.terminate()
        try:
            learner.wait(timeout=20)
        except subprocess.TimeoutExpired:
            learner.kill()
