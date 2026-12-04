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

    def act(self, observation, deterministic=False):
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

    def act_and_press(self, observation, deterministic=False):
        import bench as bench_script
        keys = bench_script.KeyMarks.live
        if observation[rl_obs.STATE_KEY][STATE["aim_z"]] == 0:
            keys.press("b")
        return original(self, observation, deterministic)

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

    def act_then_interrupt(self, observation, deterministic=False):
        if observation[rl_obs.STATE_KEY][STATE["aim_z"]] < -0.02:
            from mahjong import arm as arms
            lift = arms.Arm.lift

            def seen(arm, near_shoulder=False):
                before = arm.tip_clearance()[0]
                lift(arm, near_shoulder=near_shoulder)
                lifted.append((near_shoulder, before, arm.tip_clearance()[0]))

            monkeypatch.setattr(arms.Arm, "lift", seen)
            raise KeyboardInterrupt
        return original(self, observation, deterministic)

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
    monkeypatch.setattr(Agent, "act", lambda self, observation, deterministic=False: np.zeros(len(rl_actions.ACTION), np.float32))
    bench, folder, events = run(fake_learner + ["--spots", "S1,S6"], tmp_path)
    episodes = [e for e in events if e["type"] == "rl_episode"]
    assert [e["reward"] for e in episodes] == [0.0, 0.0] and all(e["sent"] for e in episodes)
    assert not [e for e in events if e["type"] == "return"]


def test_a_scripted_squeeze_is_logged_apart_from_the_policys_close(fake_learner, tmp_path, monkeypatch):
    def stops_short(self, observation, deterministic=False):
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


# --- the residual policy (--residual): ACT drives, the RL policy corrects it ---

class ResidualAgent(Agent):
    """Asks for a correction 2mm further out, always; remembers whether it was asked for its most likely action, and the
    exploring noise it was given."""
    deterministic = []
    noises = []

    def act(self, observation, deterministic=False, noise=None):
        ResidualAgent.deterministic.append(deterministic)
        ResidualAgent.noises.append(noise)
        return np.array([0.25, 0.0, 0.0, 0.0], np.float32)


@pytest.fixture
def residual(fake_learner, tmp_path, monkeypatch):
    """--residual on the sim: the scripted stand-in for ACT (test_rl_residual), the base record beside the config, and the
    learner's offline check passed unless a test says otherwise."""
    from mahjong import rl_residual
    from test_rl_residual import ScriptedACT
    config_path = Path(fake_learner[1])
    (config_path.with_name(f"{config_path.stem}.base.json")).write_text(
        json.dumps(rl_residual.base_record(rl_train.HOVER_OF)))
    act = ScriptedACT(None)
    connect = sim.connect

    def connect_and_keep_the_arm(*a, **k):
        devices = connect(*a, **k)
        act.arm = devices["arm"]
        return devices

    monkeypatch.setattr(sim, "connect", connect_and_keep_the_arm)
    monkeypatch.setattr(rl_train, "load_base", lambda policy_id, device: act)
    monkeypatch.setattr(rl_actor, "Agent", ResidualAgent)
    ResidualAgent.deterministic = []
    ResidualAgent.noises = []
    checks = {"figures": {"passed": True}}
    monkeypatch.setattr(rl_train, "check_weights", lambda cfg, agent: checks["figures"])
    Settings.output_dir = str(tmp_path / "run")
    return fake_learner + ["--residual"], checks


def test_residual_training_corrects_act_and_sends_four_number_actions(residual, tmp_path):
    from mahjong import rl_residual
    argv, _ = residual
    bench, folder, events = run(argv + ["--spots", "S1,S6"], tmp_path)
    episodes = [e for e in events if e["type"] == "rl_episode"]
    attempts = [e for e in events if e["type"] == "attempt"]
    assert all(a["success"] for a in attempts) and [e["reward"] for e in episodes] == [1.0, 1.0]
    assert {e["policy"] for e in episodes} == {"rl-residual:test:on"} and all(e["sent"] for e in episodes)
    for e in episodes:
        assert e["rl_correction"] == "on" and not e["rl_nudged"] and not e["rl_took_over"]
        assert 0.0 < e["rl_final_correction"][0] <= 0.002 + 1e-9        # toward 2mm out, frozen once the jaws narrowed
    transitions = Link.made[0].sent[0]
    assert transitions[0]["action"].shape == (1, 4)
    assert all(t["complementary_info"][rl_residual.BEYOND] is False for t in transitions)
    assert not any(ResidualAgent.deterministic)                          # training samples...
    assert ResidualAgent.noises and all(isinstance(n, rl_residual.SmoothNoise) for n in ResidualAgent.noises)
    assert not any(e["type"] == "intervention" and e["kind"] == "takeover" for e in events)


def test_with_the_correction_off_it_is_act_alone(residual, tmp_path):
    argv, _ = residual
    bench, folder, events = run(argv + ["--spots", "S6", "--correction", "off"], tmp_path)
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["rl_correction"] == "off" and episode["rl_final_correction"] == [0.0, 0.0, 0.0, 0.0]
    assert episode["reward"] == 1.0
    assert episode["check"] and not episode["sent"] and Link.made[0].sent == []      # the wrapper check teaches nothing


def test_the_wrapper_check_with_check_is_not_refused_for_weights_it_never_applies(residual, tmp_path):
    argv, checks = residual
    checks["figures"] = {"safe": True, "passed": False}                      # a new run's zero start
    bench, folder, events = run(argv + ["--spots", "S6", "--check", "--correction", "off"], tmp_path)
    assert next(e for e in events if e["type"] == "rl_episode")["rl_correction"] == "off"


def test_compare_alternates_off_and_on_at_each_spot_and_sends_nothing(residual, tmp_path):
    argv, _ = residual
    bench, folder, events = run(argv + ["--spots", "S1,S6", "--compare", "--rounds", "2"], tmp_path)
    episodes = [e for e in events if e["type"] == "rl_episode"]
    assert [(e["spot"], e["rl_correction"]) for e in episodes] == [
        ("S1", "off"), ("S1", "on"), ("S6", "off"), ("S6", "on"),
        ("S1", "on"), ("S1", "off"), ("S6", "on"), ("S6", "off")]
    assert all(e["check"] and not e["sent"] for e in episodes) and Link.made[0].sent == []
    assert ResidualAgent.deterministic and all(ResidualAgent.deterministic)    # the most likely correction, no noise
    assert not any(ResidualAgent.noises)


def test_a_residual_check_in_waits_for_the_learners_offline_check(residual, tmp_path):
    argv, checks = residual
    checks["figures"] = {"passed": False, "median_mm": 6.0}
    with pytest.raises(SystemExit, match="failed"):
        rl_train.main(argv + ["--spots", "S6", "--check"], segment=tile_at(260))
    checks["figures"] = {"safe": True, "passed": False}
    with pytest.raises(SystemExit, match="make no correction along x at the close"):
        rl_train.main(argv + ["--spots", "S6", "--check"], segment=tile_at(260))
    checks["figures"] = {"passed": False, "error": "no held-out attempts"}
    with pytest.raises(SystemExit, match="couldn't run: no held-out attempts"):
        rl_train.main(argv + ["--spots", "S6", "--check"], segment=tile_at(260))
    bench, folder, events = run(argv + ["--spots", "S6", "--check", "--force-check"], tmp_path)
    assert next(e for e in events if e["type"] == "rl_episode")["check"]


def test_a_check_in_drives_the_weights_it_checked_and_takes_no_newer_ones(residual, tmp_path, monkeypatch):
    """The learner sends new weights as it trains; a check-in loads once, checks those, and keeps them (review, round 1)."""
    argv, _ = residual
    seen = []
    monkeypatch.setattr(rl_train, "check_weights", lambda cfg, agent: seen.append(agent.loads) or {"passed": True})
    bench, folder, events = run(argv + ["--spots", "S1,S6", "--check"], tmp_path)
    assert seen == [1] and bench.pickups[0].agent.loads == 1 and bench.pickups[0].frozen


def test_x_drops_an_attempt_from_what_the_learner_gets(residual, tmp_path, monkeypatch):
    shown = []

    def view(frame, text):
        shown.append(text)
        return "x" if len(shown) == 5 else None

    real = rl_actor.ResidualPickup.__init__

    def with_view(self, *args, **kwargs):
        real(self, *args, **{**kwargs, "view": view})

    monkeypatch.setattr(rl_actor.ResidualPickup, "__init__", with_view)
    argv, _ = residual
    bench, folder, events = run(argv + ["--spots", "S6"], tmp_path)
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["reward"] is None and "not to learn" in episode["reasons"][0] and not episode["sent"]
    assert Link.made[0].sent == []
    assert shown[0].startswith("ACT + the policy's correction") and "out +" in shown[-1] and "% of the limit" in shown[-1]
    assert any(e["type"] == "rl_dont_learn" for e in events)
    # x isn't one of the bench's keys: the attempt isn't keyed (a → in it is still asked about), and nothing is derived
    assert not [e for e in events if e["type"] == "keys"]


class QueuedWindow:
    """A wrist window whose keys wait in a queue until read, as OpenCV's do between waitKey calls."""
    def __init__(self):
        self.queued = []

    def __call__(self, frame, text):
        return None

    def pending(self):
        keys, self.queued = self.queued, []
        return keys

    def flush(self):
        self.queued = []


def run_with_window(residual, tmp_path, monkeypatch, typed, when):
    """One residual attempt at S6, `typed` queued in the wrist window `when`: "lift" (the policy has stopped reading the
    window, the arm still to lift and rest) or "after" (the attempt done, the arm at rest)."""
    window = QueuedWindow()
    real = rl_actor.ResidualPickup.__init__

    def with_view(self, *args, **kwargs):
        real(self, *args, **{**kwargs, "view": window})

    monkeypatch.setattr(rl_actor.ResidualPickup, "__init__", with_view)
    if when == "lift":
        policy_run = rl_actor.ResidualPickup.run

        def typed_on_the_way_up(self, *args, **kwargs):
            summary = policy_run(self, *args, **kwargs)
            window.queued += typed
            return summary

        monkeypatch.setattr(rl_actor.ResidualPickup, "run", typed_on_the_way_up)
    else:
        bench_pickup = rl_train.bench.Bench.pickup

        def typed_after(self, *args, **kwargs):
            success = bench_pickup(self, *args, **kwargs)
            window.queued += typed
            return success

        monkeypatch.setattr(rl_train.bench.Bench, "pickup", typed_after)
    argv, _ = residual
    return run(argv + ["--spots", "S6"], tmp_path)


def test_x_in_the_wrist_window_on_the_way_to_rest_still_drops_the_attempt(residual, tmp_path, monkeypatch):
    """usage.md: x works until the arm is back at rest. The window is only read while the policy runs, so an x pressed in
    it during the lift and the rest waits in its queue: it must count for this attempt, not be flushed at the next."""
    bench, folder, events = run_with_window(residual, tmp_path, monkeypatch, ["x"], "lift")
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["reward"] is None and not episode["sent"] and Link.made[0].sent == []
    assert any(e["type"] == "rl_dont_learn" for e in events)


def test_a_bump_keyed_in_the_wrist_window_on_the_way_to_rest_is_logged_as_from_the_terminal(residual, tmp_path, monkeypatch):
    bench, folder, events = run_with_window(residual, tmp_path, monkeypatch, ["b"], "lift")
    keys = next(e for e in events if e["type"] == "keys")
    assert keys["during"] == "pickup" and [p["kind"] for p in keys["presses"]] == ["collided"]


def test_x_in_the_wrist_window_once_the_arm_is_at_rest_is_too_late(residual, tmp_path, monkeypatch):
    bench, folder, events = run_with_window(residual, tmp_path, monkeypatch, ["x"], "after")
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["sent"] and not any(e["type"] == "rl_dont_learn" for e in events)


def test_the_wrist_windows_queued_keys_are_read_and_named(monkeypatch):
    import cv2
    codes = iter([ord("x"), 27, 13, ord("b"), -1, ord("p")])
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(codes))
    assert rl_train.WristWindow().pending() == ["x", "esc", "b"]


def test_a_residual_run_refuses_another_act(residual, tmp_path):
    argv, _ = residual
    path = Path(argv[1])
    base = path.with_name(f"{path.stem}.base.json")
    base.write_text(json.dumps({"base_policy": rl_train.HOVER_OF, "base_repo": "Yewy/some_other_weights"}))
    with pytest.raises(SystemExit, match="new base policy needs a new run"):
        rl_train.main(argv + ["--spots", "S6"], segment=tile_at(260))


def test_residual_options_and_configs_go_together(tmp_path):
    path = tmp_path / "run.json"
    path.write_text("{}")
    for extra in (["--compare"], ["--correction", "off"], ["--force-check"], ["--takeover-button", "307"]):
        with pytest.raises(SystemExit):
            rl_train.parse_args(["--config", str(path), *extra])
    with pytest.raises(SystemExit):
        rl_train.parse_args(["--config", str(path), "--residual"])           # no base record beside it
    (tmp_path / "run.base.json").write_text("{}")
    with pytest.raises(SystemExit):
        rl_train.parse_args(["--config", str(path)])                         # a residual run's config, without --residual
    with pytest.raises(SystemExit):
        rl_train.parse_args(["--config", str(path), "--residual", "--compare", "--correction", "off"])
    with pytest.raises(SystemExit):
        rl_train.parse_args(["--config", str(path), "--residual", "--takeover-button", "305"])   # A is the nudge
    args = rl_train.parse_args(["--config", str(path), "--residual", "--compare"])
    assert args.check


def test_a_step_the_guards_cut_costs_the_residual_policy_a_little_and_a_persons_nothing():
    pickup = rl_actor.ResidualPickup(Agent(), Link(), {}, base=None)
    assert pickup.step_reward({"cut": True}, False) == -rl_actor.CUT_COST
    assert pickup.step_reward({"cut": True}, True) == 0.0 and pickup.step_reward({"cut": False}, False) == 0.0
    assert rl_actor.Pickup(Agent(), Link(), {}).step_reward({"cut": True}, False) == 0.0     # the RL-from-scratch run: as before


def test_a_residual_attempt_is_scored_on_the_graded_reward(residual, tmp_path):
    """A grip just past the band scores between 0 and 1, as the residual's starting data does: a near miss tells the
    correction which way to go."""
    argv, _ = residual
    bench, folder, events = run(argv + ["--spots", "S6"], tmp_path, row=295)
    episode = next(e for e in events if e["type"] == "rl_episode")
    assert episode["grip"] == "high" and 0.0 < episode["reward"] < 1.0 and episode["sent"]
    assert Link.made[0].sent[0][-1]["reward"] == pytest.approx(episode["reward"], abs=1e-6)


# Flaky, cause unknown: failed once in a full-file run (post-merge review of PRs #31-#34, 2026-12-04), then passed alone and
# in every later run, full file and whole suite. Left as it is; if it fails again, keep the whole output.
@pytest.mark.slow
def test_the_check_in_checks_the_weights_the_agent_holds(monkeypatch, tmp_path):
    """check_weights on LeRobot's real actor and a made-up held-out set: it finds the zero start safe but not passed, fails random weights,
    and says so when there's nothing to check on."""
    import torch
    from mahjong import rl_residual
    from test_rl_residual_check import SPOTS, residual_dataset
    _, settings = residual_dataset(tmp_path, SPOTS, monkeypatch)
    path = tmp_path / "learner.json"
    rl_prior.write_config(path, settings)
    cfg = rl_actor.load_settings(path, "cpu")
    cfg.dataset.root, cfg.dataset.repo_id = str(tmp_path / "me" / "residual"), "me/residual"    # its _heldout is the set
    agent = rl_actor.Agent(cfg)
    rl_residual.zero_start(agent.policy.actor)
    zero = rl_train.check_weights(cfg, agent)
    assert zero["safe"] and not zero["passed"]
    torch.manual_seed(0)
    torch.nn.init.orthogonal_(agent.policy.actor.mean_layer.weight)
    torch.nn.init.uniform_(agent.policy.actor.mean_layer.bias, -1, 1)
    assert not rl_train.check_weights(cfg, agent)["passed"]
    cfg.dataset.root = str(tmp_path / "me" / "nothing")
    assert "no held-out attempts" in rl_train.check_weights(cfg, agent)["error"]
