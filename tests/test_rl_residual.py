"""The residual episode (mahjong/rl_residual.py): ACT drives, RL corrects, on the simulated arm with a scripted stand-in for
ACT. Every command is checked by the motion watchdog (tests/conftest.py)."""
import math

import numpy as np
import pytest

from mahjong import config, kinematics, layout, policy, rl_actions, rl_env, rl_obs, rl_residual, rl_reward, sim

SPOTS = {s["id"]: s["xy"] for s in layout.load_layouts()["even-hand14"]["spots"]}
HOVER_GRIPPER = 20.6


class ScriptedACT:
    """Stands in for ACT: from the hover, down onto the tile under it (3s), the jaws shut (1s), then holds. Returns its
    commands as deltas from the pose measured at reset(), as ACT's are."""
    id = "scripted"

    def __init__(self, arm, depth_m=0.008):
        self.arm, self.depth_m, self.sent = arm, depth_m, []

    def reset(self):
        measured, hover = self.arm.measured(), self.arm.commanded()
        self.anchor = np.array([measured[j] for j in config.JOINTS])
        x, y, _ = kinematics.tool_point(hover)
        down, _ = kinematics.hover_command(x, y, self.depth_m, hover["gripper"])
        down = {**down, "wrist_roll": hover["wrist_roll"]}
        closed = {**down, "gripper": 0.0}
        self.path = _ramp(hover, down, 90) + _ramp(down, closed, 30)
        self.k = 0

    def step(self, frame, state_delta):
        target = self.path[min(self.k, len(self.path) - 1)]
        self.k += 1
        return np.array([target[j] for j in config.JOINTS]) - self.anchor


def _ramp(a, b, n):
    return [{j: a[j] + (k / n) * (b[j] - a[j]) for j in config.JOINTS} for k in range(1, n + 1)]


class Task:
    def __init__(self, arm, spot, held=True):
        self.arm, self.xy, self.held, self.judged = arm, SPOTS[spot], held, []

    def reset(self):
        self.arm.robot.holding = False
        if self.arm.commanded()["gripper"] < HOVER_GRIPPER:
            self.arm.lift(near_shoulder=True)
        self.arm.hover(*self.xy, config.HOVER_OFFSET_M, config.HOVER_CLEARANCE_M, HOVER_GRIPPER, log=lambda *a: None)

    def neighbours(self):
        mat = self.arm.robot.mat
        return [mat.in_arm_frame(t["xy"]) for t in mat.tiles if np.hypot(*np.subtract(t["xy"], self.xy)) > 0.01]

    def judge(self, frame, held):
        self.judged.append(held)
        return rl_reward.score(held, "fine", [])


def make(spot="S6", correction="on", teleop=None, nudger=None, monkeypatch=None):
    hardware = sim.connect(tiles=[(config.BACK, *xy) for xy in SPOTS.values()])
    arm = hardware["arm"]
    arm.robot.connect()
    base = ScriptedACT(arm)
    task = Task(arm, spot)
    env = rl_residual.ResidualEnv(arm, hardware["wrist_camera"], task, base, teleop=teleop, nudger=nudger,
                                  correction=correction, log=lambda *a: None)
    return env, arm, task


def recording(arm):
    """Every command the arm is sent, kept in a list."""
    sent, send = [], arm.send

    def keep(command):
        sent.append(dict(command))
        return send(command)
    arm.send = keep
    return sent


def acts(monkeypatch):
    """Every command ACT proposes (policy.next_command's), kept in a list."""
    proposed, real = [], policy.next_command

    def keep(*args, **kwargs):
        command, floored = real(*args, **kwargs)
        proposed.append(dict(command))
        return command, floored
    monkeypatch.setattr(policy, "next_command", keep)
    return proposed


def episode(env, action=np.zeros(4), hold_tile=True, arm=None):
    """Steps with `action` until it ends; a tile put in the jaws as ACT shuts them."""
    steps = []
    while True:
        if hold_tile and arm is not None and env.gripping and not arm.robot.holding:
            mat = arm.robot.mat
            mat.grasp(mat.nearest(*kinematics.tool_point(arm.commanded())[:2]))
            arm.robot.holding = True
        steps.append(env.step(action(env) if callable(action) else action))
        if steps[-1][2]:
            return steps


def test_with_the_correction_off_the_arm_is_sent_exactly_what_act_proposed(monkeypatch):
    env, arm, task = make(correction="off")
    proposed = acts(monkeypatch)
    env.reset()
    sent = recording(arm)
    *_, (_, reward, done, _, info) = episode(env, np.ones(4), arm=arm)       # whatever it asks: off is off
    assert done and info["stop_reason"] == "closed" and reward == 1.0 and task.judged == [True]
    ours = sent[:len(proposed) - 1]                     # the last proposal is the observation after the end, not sent
    assert len(ours) == len(proposed) - 1 and env.cut_steps == 0
    assert all(a == pytest.approx(b) for a, b in zip(ours, proposed))


def test_a_zero_correction_is_act_too(monkeypatch):
    env, arm, task = make()
    proposed = acts(monkeypatch)
    env.reset()
    sent = recording(arm)
    steps = episode(env, np.zeros(4), arm=arm)
    assert len(proposed) > 30 and all(a == pytest.approx(b) for a, b in zip(sent, proposed[:-1]))
    assert all(s[4]["executed_action"] == pytest.approx(np.zeros(4)) for s in steps)


def test_the_correction_ramps_at_its_rate_to_what_is_asked_and_moves_the_tip_by_it(monkeypatch):
    env, arm, task = make()
    proposed = acts(monkeypatch)
    env.reset()
    asked = np.array([1.0, 0.0, 0.0, 0.0])
    seen = [env.step(asked)[4]["executed_action"][0] for _ in range(3)]
    rate = rl_residual.CORRECTION_RATE[0] / rl_residual.LIMIT[0]
    assert seen == pytest.approx([rate, 2 * rate, 3 * rate])
    while env.offset[0] < rl_residual.LIMIT[0] - 1e-9:
        env.step(asked)
    shift = kinematics.tool_point(arm.commanded()) - kinematics.tool_point(proposed[-2])
    assert shift == pytest.approx([rl_residual.LIMIT[0], 0, 0], abs=2e-4)
    assert arm.commanded()["gripper"] == pytest.approx(proposed[-2]["gripper"])          # the jaws are ACT's


def test_the_observation_shows_act_s_next_move_and_the_correction():
    env, arm, task = make()
    observation, _ = env.reset()
    assert env.observation_space.contains(observation)
    state = dict(zip(rl_obs.RESIDUAL_STATE, observation[rl_obs.STATE_KEY]))
    assert state["act_dz"] < 0 and state["act_jaws"] == pytest.approx(HOVER_GRIPPER, abs=0.5)   # ACT heads down
    assert state["corr_x"] == state["corr_z"] == 0
    observation = env.step(np.array([0.0, 0.0, -1.0, 0.0]))[0]
    state = dict(zip(rl_obs.RESIDUAL_STATE, observation[rl_obs.STATE_KEY]))
    assert state["corr_z"] == pytest.approx(-rl_residual.CORRECTION_RATE[2])


def test_once_act_narrows_the_jaws_the_correction_holds_still():
    env, arm, task = make()
    env.reset()
    while not env.gripping:
        env.step(np.array([0.5, 0.0, 0.0, 0.0]))
    held = env.offset.copy()
    steps = episode(env, np.array([-1.0, 1.0, -1.0, 1.0]), arm=arm)
    assert env.offset == pytest.approx(held)
    assert steps[-1][4]["stop_reason"] == "closed"


@pytest.mark.parametrize("spot", ["S1", "S3", "S6", "S8", "S10", "S13"])
def test_a_full_correction_keeps_the_arm_s_rules_at_the_problem_spots(spot):
    """The correction at its limit every way at once: the watchdog checks every command, the guards cut what they must."""
    env, arm, task = make(spot)
    env.reset()
    rng = np.random.default_rng(0)
    *_, (_, _, done, _, info) = episode(env, lambda e: rng.choice([-1.0, 1.0], 4), arm=arm)
    assert done and info["stop_reason"] in ("closed", "cap")
    assert rl_env._height(arm.commanded()) > 0.04


class Nudger:
    """A stick held toward +x from the steps in `on` to the step it's toggled off."""

    def __init__(self, env_of, presses=()):
        self.env_of, self.presses, self.done = env_of, set(presses), set()

    def arm_takeover(self):
        self.done.clear()

    def toggle_pressed(self):
        step = self.env_of().steps
        if step in self.presses and step not in self.done:
            self.done.add(step)
            return True
        return False

    def change(self, dt):
        return np.array([rl_residual.NUDGE_RATE[0] * dt, 0.0, 0.0, 0.0])


def test_a_nudge_moves_the_correction_ignores_the_policy_and_is_handed_back_where_it_was_left():
    holder = {}
    nudger = Nudger(lambda: holder["env"], presses={2, 6})
    env, arm, task = make(nudger=nudger)
    holder["env"] = env
    env.reset()
    steps = [env.step(np.array([-1.0, 0.0, 0.0, 0.0]))[4] for _ in range(10)]
    assert [s["is_intervention"] for s in steps] == [False, False, True, True, True, True, False, False, False, False]
    nudged = steps[5]["executed_action"][0] * rl_residual.LIMIT[0]
    # two steps of policy pulling to -x, then four of the stick pushing +x at NUDGE_RATE, whatever the policy asked
    assert nudged == pytest.approx(-2 * rl_residual.CORRECTION_RATE[0] + 4 * rl_residual.NUDGE_RATE[0] / rl_actions.RL_FPS,
                                   abs=1e-6)
    after = steps[6]["executed_action"][0] * rl_residual.LIMIT[0]
    assert after == pytest.approx(nudged - rl_residual.CORRECTION_RATE[0])          # back to the policy, no jump


class Pad:
    """A full takeover: presses at the given steps; while it has the arm, walks the aim along +y."""

    def __init__(self, env_of, presses=()):
        self.env_of, self.presses, self.done, self.starts = env_of, set(presses), set(), 0

    def arm_takeover(self):
        self.done.clear()

    def takeover_pressed(self):
        step = self.env_of().steps
        if step in self.presses and step not in self.done:
            self.done.add(step)
            return True
        return False

    def start(self, arm):
        self.command, self.starts = arm.commanded(), self.starts + 1

    def step(self, arm, dt):
        aim = rl_actions.aim_of(self.command)
        goal = rl_actions.Aim(aim.target + [0, 0.004, 0], aim.roll, aim.jaws)
        self.command = rl_actions.command_for(goal, self.env_of().pitch, self.command)
        arm.send(self.command)
        return self.command


def test_a_full_takeover_records_the_correction_it_would_take_and_a_second_press_ends_the_attempt():
    holder = {}
    pad = Pad(lambda: holder["env"], presses={3, 7})
    env, arm, task = make(teleop=pad)
    holder["env"] = env
    env.reset()
    steps = []
    while not steps or not steps[-1][2]:
        steps.append(env.step(np.zeros(4)))
    infos = [s[4] for s in steps]
    assert len(steps) == 8 and infos[-1]["stop_reason"] == "pressed" and pad.starts == 1
    assert [i["is_intervention"] for i in infos] == [False] * 3 + [True] * 5
    ys = [i["executed_action"][1] for i in infos[3:]]
    assert ys[0] > 0 and ys[-1] == 1.0 and infos[-1]["cut"]         # the person walks past the limit: marked cut
    # the person's 12mm a step is past the limit at once: each of their steps is marked for the learner to leave out
    assert [i[rl_residual.BEYOND] for i in infos] == [False] * 3 + [True] * 5
    assert task.judged == [False]                                    # lifted and judged where it ended


def test_a_run_refuses_an_act_policy_other_than_its_own():
    v13 = rl_residual.base_record("pickup_mat_cl_v13")
    assert v13["base_repo"] == policy.spec("pickup_mat_cl_v13")[1]["repo"]
    rl_residual.check_base(v13, "pickup_mat_cl_v13")
    rl_residual.check_base(None, "pickup_mat_cl_v13")                # a new run: nothing to check yet
    with pytest.raises(SystemExit, match="new run"):
        rl_residual.check_base(v13, "pickup_mat_cl_v11")


def test_a_new_policy_starts_at_no_correction_with_the_entropy_target_spread():
    import torch
    from mahjong.rl_warmup import STD_FLOOR

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mean_layer, self.std_layer = torch.nn.Linear(8, 4), torch.nn.Linear(8, 4)

    actor = Actor()
    rl_residual.zero_start(actor)
    features = torch.randn(5, 8)
    assert torch.equal(torch.tanh(actor.mean_layer(features)), torch.zeros(5, 4))
    assert torch.exp(actor.std_layer(features)).sqrt().detach().numpy() == pytest.approx(np.full((5, 4), STD_FLOOR), abs=1e-6)
    assert STD_FLOOR == pytest.approx(math.exp(-0.5) / math.sqrt(2 * math.pi * math.e))


def test_an_unreachable_correction_is_halved_not_dropped():
    hover, _ = kinematics.hover_command(*SPOTS["S13"], 0.02, 20.0)
    sent, used = rl_residual.corrected(hover, np.array([0.5, 0.0, 0.0, 0.0]), hover)    # half a metre: out of reach
    assert not used.any() and sent == hover
    sent, used = rl_residual.corrected(hover, np.array([0.004, 0.0, 0.0, 0.0]), hover)
    assert used[0] == pytest.approx(0.004) and kinematics.tool_point(sent)[0] - kinematics.tool_point(hover)[0] == \
        pytest.approx(0.004, abs=2e-4)


def test_a_correction_the_arm_could_not_carry_out_is_reported_as_cut_with_what_was_done(monkeypatch):
    env, arm, task = make()
    env.reset()
    monkeypatch.setattr(rl_actions, "solve", lambda *a, **k: None)          # nothing beyond ACT's own aim can be reached
    info = env.step(np.array([1.0, 0.0, 0.0, 0.0]))[4]
    assert info["cut"] and info["executed_action"] == pytest.approx(np.zeros(4), abs=1e-6)
    assert env.unreachable == rl_actions.STRIDE and env.cut_steps == 1
    assert env.offset == pytest.approx(np.zeros(4), abs=1e-6)                  # what the arm got, not what was asked


def test_a_step_cut_on_its_first_frame_reports_where_the_arm_ended_it(monkeypatch):
    env, arm, task = make()
    env.reset()
    real, calls = rl_actions.solve, []

    def first_frame_fails(*a, **k):                     # the first frame's IK fails (all its halvings), the rest solve
        calls.append(1)
        return None if len(calls) <= 4 else real(*a, **k)
    monkeypatch.setattr(rl_actions, "solve", first_frame_fails)
    info = env.step(np.array([1.0, 0.0, 0.0, 0.0]))[4]
    assert info["cut"] and info["executed_action"][0] * rl_residual.LIMIT[0] == pytest.approx(env.offset[0])
    assert env.offset[0] == pytest.approx(rl_residual.CORRECTION_RATE[0], abs=3e-4)    # frame 3's, not frame 1's zero


def test_a_nudge_never_moves_faster_than_its_rate_whatever_the_stick_says():
    class Wild(Nudger):
        def change(self, dt):
            return np.array([1.0, -1.0, 1.0, 90.0])              # a metre a frame

    holder = {}
    env, arm, task = make(nudger=Wild(lambda: holder["env"], presses={0}))
    holder["env"] = env
    env.reset()
    env.step(np.zeros(4))
    assert np.abs(env.offset) == pytest.approx(rl_residual.NUDGE_RATE / rl_actions.RL_FPS)


def test_with_the_correction_off_a_nudge_does_nothing():
    holder = {}
    env, arm, task = make(correction="off", nudger=Nudger(lambda: holder["env"], presses={0}))
    holder["env"] = env
    env.reset()
    infos = [env.step(np.zeros(4))[4] for _ in range(3)]
    assert not env.nudging and not any(i["is_intervention"] for i in infos) and not env.offset.any()


def test_what_the_correction_adds_to_a_joint_changes_by_a_third_of_the_step_cap_a_frame():
    act, _ = kinematics.hover_command(*SPOTS["S6"], 0.04, 20.0)
    swung = {**act, "elbow_flex": act["elbow_flex"] + 6.0}               # an IK answer that swings the elbow
    sent, share, cut = rl_residual.capped(swung, act, {})
    assert cut and sent["elbow_flex"] - act["elbow_flex"] == pytest.approx(rl_env.MAX_JOINT_STEP_DEG / rl_actions.STRIDE)
    assert share["elbow_flex"] == pytest.approx(rl_env.MAX_JOINT_STEP_DEG / rl_actions.STRIDE)
    sent, _, cut = rl_residual.capped(swung, act, share)                 # the next frame: another third
    assert cut and sent["elbow_flex"] - act["elbow_flex"] == pytest.approx(2 * rl_env.MAX_JOINT_STEP_DEG / rl_actions.STRIDE)


def test_act_s_own_jump_from_the_sagging_hover_passes_untouched():
    """On the arm ACT anchors at the measured pose, which sits below the commanded hover, so its first command can jump
    further than the frame cap: that's ACT's, as on the bench, and with no correction nothing is held back or called cut."""
    hover, _ = kinematics.hover_command(*SPOTS["S6"], 0.04, 20.0)
    act = {**hover, "shoulder_lift": hover["shoulder_lift"] + 3.0, "elbow_flex": hover["elbow_flex"] - 3.0}
    assert rl_residual.capped(act, act, {}) == (act, {j: 0.0 for j in config.ARM_JOINTS}, False)


def test_the_residual_state_and_its_ranges_line_up():
    assert len(rl_obs.RESIDUAL_LOW) == len(rl_obs.RESIDUAL_HIGH) == len(rl_obs.RESIDUAL_STATE) == 18
    assert np.all(rl_obs.RESIDUAL_LOW < rl_obs.RESIDUAL_HIGH)


def test_the_press_that_ends_a_takeover_leaves_the_arm_where_it_is():
    holder = {}
    pad = Pad(lambda: holder["env"], presses={1, 3})
    env, arm, task = make(teleop=pad)
    holder["env"] = env
    env.reset()
    for _ in range(3):
        env.step(np.zeros(4))
    before = dict(pad.command)
    info = env.step(np.zeros(4))[4]
    assert info["stop_reason"] == "pressed" and pad.command == before


def test_while_a_person_drives_the_observation_shows_the_correction_their_move_amounts_to():
    holder = {}
    pad = Pad(lambda: holder["env"], presses={1})
    env, arm, task = make(teleop=pad)
    holder["env"] = env
    env.reset()
    env.step(np.zeros(4))
    observation, _, _, _, info = env.step(np.zeros(4))
    state = dict(zip(rl_obs.RESIDUAL_STATE, observation[rl_obs.STATE_KEY]))
    assert info["is_intervention"] and state["corr_y"] > 0
    assert state["corr_y"] == pytest.approx(info["executed_action"][1] * rl_residual.LIMIT[1], abs=1e-6)


@pytest.mark.slow
def test_the_exploring_noise_drifts_instead_of_jumping_each_step():
    """2026-12-01: LeRobot's fresh sample each step jerked the arm and rolled the wrist back and forth. The noise must keep
    its spread but change little from one step to the next, start each attempt at zero, and stay small."""
    noise = rl_residual.SmoothNoise(rng=np.random.default_rng(0))
    assert not noise.state.any()
    draws = np.array([noise.step() for _ in range(20000)])
    assert np.allclose(draws.std(0), 1.0, atol=0.1)                       # the same spread as a fresh sample
    lag1 = [np.corrcoef(draws[:-1, i], draws[1:, i])[0, 1] for i in range(4)]
    assert min(lag1) > 0.85                                                  # a fresh sample's is 0
    assert np.abs(np.diff(draws, axis=0)).mean() < 0.4 * np.abs(np.diff(np.random.default_rng(1).standard_normal(
        draws.shape), axis=0)).mean()                                       # step to step, well under half a fresh one's
    noise.reset()
    assert not noise.state.any()


def test_the_exploring_noise_is_capped_and_rolls_the_wrist_half_as_far():
    from mahjong.rl_warmup import STD_FLOOR
    noise = rl_residual.SmoothNoise(rng=np.random.default_rng(0))
    wide = np.array([noise.around(np.zeros(4), np.full(4, 0.9)) for _ in range(20000)])   # the spread seen on 12-01
    spread = np.arctanh(wide).std(0)
    assert np.allclose(spread[:3], STD_FLOOR, rtol=0.15)                    # capped at the starting spread
    assert np.isclose(spread[3], STD_FLOOR / 2, rtol=0.15)                  # the roll half that
    assert np.allclose(noise.around(np.full(4, 0.3), np.zeros(4)), np.tanh(0.3))       # no spread: the mean
    mm = rl_residual.correction_of(wide)
    assert np.percentile(np.abs(mm[:, 0]), 95) < 0.003                      # x: within 3mm, 95% of the time


@pytest.mark.parametrize("spot", ["S1", "S6"])
def test_real_act_with_a_correction_on_the_sim_keeps_the_arm_s_rules(spot):
    """v13 itself, on the GPU, driving the simulated arm through the wrapper with a correction pulling every way: the
    watchdog checks every command. Its frame time (5.1ms of 33 at the 95th percentile, measured alone on 2026-12-01:
    docs/invariant_notes.md) isn't asserted: with the suite's other slow tests sharing the machine it was 76-95ms."""
    hardware = sim.connect(tiles=[(config.BACK, *xy) for xy in SPOTS.values()], wrist_view=True)
    arm = hardware["arm"]
    arm.robot.connect()
    act = policy.Policy("pickup_mat_cl_v13")
    env = rl_residual.ResidualEnv(arm, hardware["wrist_camera"], Task(arm, spot), act, log=lambda *a: None)
    env.reset()
    for k in range(40):
        if env.step(np.array([1.0, -1.0, 0.5, 1.0]) * (-1) ** (k // 10))[2]:
            break
    assert env.steps >= 1
