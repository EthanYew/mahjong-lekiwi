"""The RL pickup episode (mahjong/rl_env.py) on the simulated arm, every command checked by the motion watchdog
(tests/conftest.py)."""
import threading
import time

import numpy as np
import pytest

from mahjong import config, kinematics, layout, motion_watch, rl_actions, rl_env, rl_obs, rl_reward, sim

SPOTS = {s["id"]: s["xy"] for s in layout.load_layouts()["even-hand14"]["spots"]}
ACTION = {name: i for i, name in enumerate(rl_actions.ACTION)}
HOVER_GRIPPER = 20.6


def act(**parts):
    action = np.zeros(len(rl_actions.ACTION), np.float32)
    for name, value in parts.items():
        action[ACTION[name]] = value
    return action


class Task:
    """Hovers over one spot; judges by `judge_with`, remembering what it was shown."""

    def __init__(self, arm, spot="S6", judge_with=None, tiles=()):
        self.arm, self.xy, self.judged, self.resets = arm, SPOTS[spot], [], 0
        self.judge_with = judge_with or (lambda held: rl_reward.score(held, "fine", []))

    def reset(self):
        self.arm.robot.holding = False
        if self.arm.commanded()["gripper"] < HOVER_GRIPPER:
            self.arm.lift()
        self.arm.hover(*self.xy, config.HOVER_OFFSET_M, config.HOVER_CLEARANCE_M, HOVER_GRIPPER, log=lambda *a: None)
        self.resets += 1

    def neighbours(self):
        mat = self.arm.robot.mat
        return [mat.in_arm_frame(t["xy"]) for t in mat.tiles if np.hypot(*np.subtract(t["xy"], self.xy)) > 0.01]

    def judge(self, frame, held):
        self.judged.append((frame.shape, held))
        return self.judge_with(held)


def make(spot="S6", teleop=None, abort=None, camera=None, **task):
    """A tile lies on every spot of even-hand14, as in training, so the motion watchdog checks the neighbours."""
    hardware = sim.connect(tiles=[(config.BACK, *xy) for xy in SPOTS.values()])
    arm = hardware["arm"]
    arm.robot.connect()
    task = Task(arm, spot, **task)
    return rl_env.PickupEnv(arm, camera or hardware["wrist_camera"], task, teleop=teleop, abort=abort,
                            log=lambda *a: None), arm, task


def run(env, actions):
    steps = []
    for action in actions:
        steps.append(env.step(action))
        if steps[-1][2]:
            break
    return steps


def grasp(env, arm, holding=True):
    """Straight down, then shut; a tile in the jaws if `holding`."""
    steps = run(env, [act(z=-1)] * 6)
    while env.aim.jaws > sim.GRIP_ON_TILE:          # the sim drops a tile from jaws opened wider than it
        steps.append(env.step(act(jaws=-1)))
    if holding:
        mat = arm.robot.mat
        mat.grasp(mat.nearest(*kinematics.tool_point(arm.commanded())[:2]))
    arm.robot.holding = holding
    return steps + run(env, [act(jaws=-1)] * 20)


def test_an_episode_starts_at_the_hover_with_what_the_policy_sees():
    env, arm, task = make()
    observation, info = env.reset()
    assert task.resets == 1 and info == {}
    assert env.observation_space.contains(observation)
    state = dict(zip(rl_obs.STATE, observation[rl_obs.STATE_KEY]))
    assert state["aim_x"] == state["aim_roll"] == 0 and state["jaws_aim"] == pytest.approx(HOVER_GRIPPER)
    assert env.bounds.low == pytest.approx(env.start.target + rl_actions.REACH_LOW_M)


def test_a_shut_on_a_tile_lifts_straight_up_and_is_judged_once():
    env, arm, task = make()
    env.reset()
    steps = grasp(env, arm)
    observation, reward, terminated, truncated, info = steps[-1]
    assert terminated and not truncated and info["stop_reason"] == "closed" and info["held"] and reward == 1.0
    assert info["discard"] is None and task.judged == [((480, 640, 3), True)]
    assert all(s[1] == 0.0 and not s[2] for s in steps[:-1])
    # shut for CLOSED_STEPS before it ended, and the lift is the scripted one, not an action
    assert sum(1 for s in steps if s[4]["executed_action"][ACTION["jaws"]] != 0) >= int(HOVER_GRIPPER // rl_actions.GRIP_STEP)
    assert arm.tip_clearance()[0] > 0.04 and arm.commanded()["gripper"] < config.GRIP_CLOSED_BELOW
    with pytest.raises(RuntimeError):
        env.step(act())


@pytest.mark.parametrize("spot", sorted(SPOTS))
def test_a_held_tile_comes_up_at_every_spot(spot):
    """Arm.lift leaves the arm where it is near the shoulder (S4, S6, S8) unless asked: the environment asks."""
    env, arm, task = make(spot)
    env.reset()
    *_, (_, reward, terminated, _, info) = grasp(env, arm)
    assert terminated and info["held"] and reward == 1.0


def test_shutting_on_nothing_scores_zero():
    env, arm, task = make()
    env.reset()
    *_, (_, reward, terminated, _, info) = grasp(env, arm, holding=False)
    assert terminated and reward == 0.0 and not info["held"] and info["discard"] is None


def test_once_shut_the_policy_can_only_go_straight_up_so_a_held_tile_is_not_dragged():
    env, arm, task = make("S1")                          # S2 is next to it toward the robot
    env.reset()
    run(env, [act(z=-1)] * 6)
    while env.aim.jaws >= config.GRIP_CLOSED_BELOW:
        env.step(act(jaws=-1))
    mat = arm.robot.mat
    mat.grasp(mat.nearest(*kinematics.tool_point(arm.commanded())[:2]))
    arm.robot.holding = True
    held_at = env.aim
    info = env.step(act(x=-1, y=1, z=-1, roll=1))[4]
    assert env.aim.target == pytest.approx(held_at.target, abs=1e-4) and env.aim.roll == pytest.approx(held_at.roll)
    assert info["executed_action"][:4] == pytest.approx([0, 0, 0, 0], abs=0.02)
    info = env.step(act(x=-1, z=1))[4]
    assert info["executed_action"][:3] == pytest.approx([0, 0, 1], abs=0.05)
    run(env, [act(x=-1, y=1)] * 10)                      # to the end: the motion watchdog sees every command


def test_narrow_jaws_count_as_maybe_holding_until_clearly_open():
    env, arm, task = make("S6")
    env.reset()
    run(env, [act(z=-1)] * 6)
    while env.aim.jaws - rl_actions.GRIP_STEP >= rl_env.MAY_HOLD_BELOW:
        env.step(act(jaws=-1))
    before = env.aim.target.copy()
    env.step(act(x=0.5))                                    # still wide: it moves
    assert env.aim.target[0] > before[0] + 0.001
    before = env.aim.target.copy()
    env.step(act(x=0.5, jaws=-1))                           # the step that narrows them past it already holds still
    assert env.aim.jaws < rl_env.MAY_HOLD_BELOW and env.aim.target == pytest.approx(before, abs=1e-4)
    env.step(act(x=1, jaws=1))                              # opening, still near a tile's width
    assert env.aim.target == pytest.approx(before, abs=1e-4)
    while env.aim.jaws < config.GRIP_SQUEEZE_BELOW:
        env.step(act(jaws=1))
    env.step(act(x=0.5))
    assert env.aim.target[0] > before[0] + 0.001


def test_what_cannot_be_judged_is_marked_not_to_be_learned_from():
    env, arm, task = make(judge_with=lambda held: rl_reward.score(held, None, []))
    env.reset()
    info = grasp(env, arm)[-1][4]
    assert "couldn't be measured" in info["discard"]


def test_the_floor_shortens_a_step_and_lets_a_low_arm_only_come_up():
    high, _ = kinematics.hover_command(*SPOTS["S6"], 0.02, 20.0)
    under, _ = kinematics.hover_command(*SPOTS["S6"], -0.02, 5.0)
    short, cut = rl_env.guarded(under, high)
    assert cut and rl_env._height(short) >= rl_env.TIP_FLOOR_M - 2e-4 and short["gripper"] == 5.0
    assert rl_env.guarded(high, short) == (high, False)
    deeper, _ = kinematics.hover_command(*SPOTS["S6"], -0.025, 5.0)
    held, cut = rl_env.guarded(deeper, under)                  # already under: no further down
    assert cut and rl_env._height(held) >= rl_env._height(under) - 2e-4
    assert rl_env.guarded(high, under) == (high, False)


def test_the_jaws_stop_short_of_a_neighbour_when_low_and_pass_over_it_when_high():
    beside = [SPOTS["S8"]]                                      # 51mm along the row from S6
    low, _ = kinematics.hover_command(*SPOTS["S8"], 0.002, 20.0)
    above, _ = kinematics.hover_command(*SPOTS["S8"], 0.045, 20.0)
    start, _ = kinematics.hover_command(*SPOTS["S6"], 0.002, 20.0)
    assert rl_env.low_over(low, beside) and not rl_env.low_over(above, beside) and not rl_env.low_over(start, beside)
    short, cut = rl_env.guarded(low, start, beside)
    assert cut and not rl_env.low_over(short, beside)
    assert rl_env.guarded(above, low, beside) == (above, False)  # a person left it there: up is free


def test_time_runs_out():
    env, arm, task = make()
    env.reset()
    steps = run(env, [act()] * (rl_env.MAX_STEPS + 5))
    assert len(steps) == rl_env.MAX_STEPS and steps[-1][4]["stop_reason"] == "cap" and steps[-1][1] == 0.0


def test_the_executed_action_is_what_the_arm_was_told():
    env, arm, task = make()
    env.reset()
    start = kinematics.tool_point(arm.commanded())
    info = env.step(act(x=0.25, z=-0.5, roll=0.5))[4]
    moved = kinematics.tool_point(arm.commanded()) - start
    assert info["executed_action"] == pytest.approx([0.25, 0, -0.5, 0.5, 0], abs=0.05)
    assert moved == pytest.approx([0.25 * rl_actions.STEP_M, 0, -0.5 * rl_actions.STEP_M], abs=3e-4)
    assert not info["is_intervention"]


def test_a_step_that_would_swing_a_joint_fast_is_shortened_and_says_so():
    env, arm, task = make("S13")                             # near full reach: the elbow swings far for a small step
    env.reset()
    slowed = 0
    for action in [act(x=1, z=-1)] * 8:
        before = arm.commanded()
        executed = env.step(action)[4]["executed_action"]
        assert max(abs(arm.commanded()[j] - before[j]) for j in config.ARM_JOINTS) <= rl_env.MAX_JOINT_STEP_DEG + 1e-6
        slowed += executed[ACTION["x"]] < 0.9
    assert slowed


def test_pushing_down_for_long_stops_at_the_box_and_never_presses_the_table():
    env, arm, task = make("S13")
    env.reset()
    run(env, [act(z=-1)] * 30)
    assert env.aim.target[2] >= env.bounds.low[2] - 1e-4
    assert rl_env._height(arm.commanded()) >= rl_env.TIP_FLOOR_M - 2e-4
    assert env.step(act(z=-1))[4]["executed_action"][ACTION["z"]] == pytest.approx(0.0, abs=0.05)


def neighbour_contacts(env, arm, task, actions):
    """What the motion watchdog would call jaws on a tile, for every tile but the one being picked, over an episode."""
    env.reset()
    found = []
    for action in actions:
        done = env.step(action)[2]
        found += [d for k, d in motion_watch.check(None, arm.commanded(), False, task.neighbours()) if k == "onto_tile"]
        if done:
            break
    return found


@pytest.mark.motion_unwatched           # the watchdog also flags the tile being picked, which the guard leaves to learning
@pytest.mark.parametrize("spot", sorted(SPOTS))
def test_no_actions_take_the_jaws_onto_a_neighbour(spot):
    rng = np.random.default_rng(int(spot[1:]))
    for seed in range(3):
        env, arm, task = make(spot)
        actions = rng.uniform(-1, 1, (rl_env.MAX_STEPS, len(rl_actions.ACTION)))
        actions[:, ACTION["jaws"]] = np.maximum(actions[:, ACTION["jaws"]], 0.0)    # keep the episode going
        assert neighbour_contacts(env, arm, task, actions) == []
    for x in (-1, 1):                                            # to each corner of the box, then down
        for y in (-1, 1):
            env, arm, task = make(spot)
            actions = [act(x=x, y=y)] * 12 + [act(z=-1)] * 14
            assert neighbour_contacts(env, arm, task, actions) == []


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("spot", sorted(SPOTS))
def test_random_actions_keep_the_arms_own_rules_and_stay_in_the_box(spot, seed):
    """Joint limits, no jumps, nothing under the table (the watchdog, with no tiles to touch), every step at its pace.
    Full-size actions, which reach the corners of the box."""
    env, arm, task = make(spot)
    arm.robot.mat.tiles.clear()
    env.reset()
    rng = np.random.default_rng(100 * seed + int(spot[1:]))
    for step in range(rl_env.MAX_STEPS):
        if step % 15 == 0:                                      # held for a while, so it travels
            push = rng.choice([-1.0, 1.0], len(rl_actions.ACTION))
        action = np.array(push)
        action[ACTION["jaws"]] = max(action[ACTION["jaws"]], 0.0)
        before = arm.commanded()
        if env.step(action)[2]:
            break
        assert max(abs(arm.commanded()[j] - before[j]) for j in config.ARM_JOINTS) <= rl_env.MAX_JOINT_STEP_DEG + 1e-6
        assert np.all(env.aim.target >= env.bounds.low - 1e-3) and np.all(env.aim.target <= env.bounds.high + 1e-3)
        assert env.bounds.roll[0] - 1e-3 <= env.aim.roll <= env.bounds.roll[1] + 1e-3


class Pad:
    """A gamepad that presses A at the given steps and, while it has the arm, walks the aim along +y with jaws held."""

    def __init__(self, env_of, presses=(), step_m=0.0015):
        self.env_of, self.presses, self.step_m, self.starts, self.done = env_of, set(presses), step_m, [], set()

    def arm_takeover(self):
        self.done.clear()

    def takeover_pressed(self):
        """A fresh press during each of the steps in `presses`, once."""
        step = self.env_of().steps
        if step in self.presses and step not in self.done:
            self.done.add(step)
            return True
        return False

    def start(self, arm):
        self.command = arm.commanded()
        self.starts.append(dict(self.command))

    def off_centre(self):
        return {}

    def step(self, arm, dt):
        env = self.env_of()
        aim = rl_actions.aim_of(self.command)
        goal = rl_actions.Aim(aim.target + [0, self.step_m, 0], aim.roll, aim.jaws)
        self.command = rl_actions.command_for(goal, env.pitch, self.command)
        arm.send(self.command)
        return self.command


def test_a_takeover_reports_what_the_person_did_and_hands_back_without_a_jump():
    holder = {}
    pad = Pad(lambda: holder["env"], presses={2, 14})
    env, arm, task = make(teleop=pad)
    holder["env"] = env
    env.reset()
    before = [env.step(act()) for _ in range(2)]
    assert not any(s[4]["is_intervention"] for s in before)
    person = [env.step(act(z=1))[4] for _ in range(12)]          # the policy's action is ignored
    assert all(i["is_intervention"] for i in person)
    assert pad.starts and pad.starts[0]["gripper"] == pytest.approx(HOVER_GRIPPER)
    assert person[0]["executed_action"][ACTION["y"]] == pytest.approx(3 * 0.0015 / rl_actions.STEP_M, abs=0.05)
    assert person[0]["executed_action"][ACTION["z"]] == pytest.approx(0, abs=0.05)
    # 12 steps along +y goes past the box (32mm): the policy gets it back where it is, not pulled in
    assert env.aim.target[1] > env.bounds.high[1]
    held = env.aim.target.copy()
    after = env.step(act())[4]
    assert not after["is_intervention"] and env.aim.target == pytest.approx(held, abs=3e-4)
    env.step(act(y=-1))
    assert env.aim.target[1] == pytest.approx(held[1] - rl_actions.STEP_M, abs=3e-4)


def test_a_tap_between_two_steps_is_not_missed():
    class Tap(Pad):
        asked = 0

        def takeover_pressed(self):
            self.asked += 1
            return self.asked == 2                          # during the first step's frames, not at its start

    holder = {}
    env, arm, task = make(teleop=Tap(lambda: holder["env"], step_m=0.0))
    holder["env"] = env
    env.reset()
    assert not env.step(act())[4]["is_intervention"]
    assert env.step(act())[4]["is_intervention"]


def test_a_takeover_gets_the_longer_cap():
    holder = {}
    env, arm, task = make(teleop=Pad(lambda: holder["env"], presses={0, 1}, step_m=0.0))
    holder["env"] = env
    env.reset()
    steps = run(env, [act()] * (rl_env.TAKEOVER_MAX_STEPS + 5))
    assert len(steps) == rl_env.TAKEOVER_MAX_STEPS


@pytest.mark.parametrize("spot", ["S1", "S6", "S8"])
def test_esc_ends_it_unjudged_with_the_arm_lifted_straight_up(spot):
    abort = threading.Event()
    env, arm, task = make(spot, abort=abort)
    env.reset()
    run(env, [act(z=-1)] * 6)
    low = kinematics.tool_point(arm.commanded())
    abort.set()
    _, reward, terminated, _, info = env.step(act())
    assert terminated and reward == 0.0 and info["stop_reason"] == "aborted" and info["discard"] and not task.judged
    assert arm.tip_clearance()[0] > 0.04
    assert kinematics.tool_point(arm.commanded())[:2] == pytest.approx(low[:2], abs=0.004)


def test_an_arm_lost_and_got_back_mid_episode_ends_it_unlearned_and_lifted():
    """A person was at the cable (hardware.recover_arm): the policy mustn't act on from before the pause."""
    env, arm, task = make()
    env.reset()
    run(env, [act(z=-1)] * 6)
    low = kinematics.tool_point(arm.commanded())
    arm.recoveries += 1
    _, reward, terminated, _, info = env.step(act())
    assert terminated and reward == 0.0 and info["stop_reason"] == "arm" and info["discard"] and not task.judged
    assert arm.tip_clearance()[0] > 0.04
    assert kinematics.tool_point(arm.commanded())[:2] == pytest.approx(low[:2], abs=0.004)


def test_jaws_stopped_short_of_shut_on_a_tile_are_closed_before_the_hold_is_asked():
    env, arm, task = make()
    env.reset()
    run(env, [act(z=-1)] * 6)
    while env.aim.jaws > 8.0:
        env.step(act(jaws=-0.5))
    mat = arm.robot.mat
    mat.grasp(mat.nearest(*kinematics.tool_point(arm.commanded())[:2]))
    arm.robot.holding = True
    assert not arm.holding()[0]
    *_, (_, reward, terminated, _, info) = run(env, [act()] * rl_env.MAX_STEPS)
    assert terminated and info["stop_reason"] == "cap" and info["held"] and reward == 1.0
    assert info["squeezed_from"] == pytest.approx(env.aim.jaws) and env.aim.jaws >= config.GRIP_CLOSED_BELOW


def test_a_camera_lost_after_the_squeeze_still_says_the_jaws_were_squeezed():
    class Dying(sim.SimCamera):
        arm = None

        def read(self):
            shut = self.arm is not None and self.arm.commanded()["gripper"] < config.GRIP_CLOSED_BELOW
            return (False, None) if shut else super().read()

    camera = Dying()
    env, arm, task = make(camera=camera)
    env.reset()
    camera.arm = arm
    run(env, [act(z=-1)] * 6)
    while env.aim.jaws > 8.0:
        env.step(act(jaws=-0.5))
    *_, (_, _, terminated, _, info) = run(env, [act()] * rl_env.MAX_STEPS)
    assert terminated and info["stop_reason"] == "camera" and info["squeezed_from"] == pytest.approx(env.aim.jaws)


def test_a_step_out_of_reach_still_moves_the_jaws_and_takes_its_time(monkeypatch):
    env, arm, task = make()
    env.reset()
    sent = []
    monkeypatch.setattr(rl_env.rl_actions, "command_for", lambda *a: None)
    send = arm.send
    monkeypatch.setattr(arm, "send", lambda q: (sent.append(dict(q)), send(q)))
    before = arm.commanded()
    info = env.step(act(x=1, jaws=-1))[4]
    assert len(sent) == rl_actions.STRIDE
    assert all(arm.commanded()[j] == pytest.approx(before[j]) for j in config.ARM_JOINTS)
    assert env.aim.jaws == pytest.approx(HOVER_GRIPPER - rl_actions.GRIP_STEP)
    assert info["executed_action"] == pytest.approx([0, 0, 0, 0, -1], abs=0.02)


def test_the_policy_can_move_after_a_person_hands_back_with_the_jaws_tilted():
    class Tilt(Pad):
        def step(self, arm, dt):
            self.command = {**self.command, "wrist_flex": self.command["wrist_flex"] - 0.9}
            arm.send(self.command)
            return self.command

    holder = {}
    env, arm, task = make(teleop=Tilt(lambda: holder["env"], presses={0, 4}))
    holder["env"] = env
    env.reset()
    pitch = env.pitch
    run(env, [act()] * 4)
    assert rl_actions.pitch_of(arm.commanded()) < pitch - 8
    before = kinematics.tool_point(arm.commanded())
    assert not env.step(act(z=1))[4]["is_intervention"]
    assert kinematics.tool_point(arm.commanded())[2] > before[2] + 0.002


def test_frames_that_queued_up_are_read_past_and_the_newest_is_seen():
    class Buffered:
        """Frames wait in a buffer, as a camera's do: a waiting one comes at once, the next new one after a while."""

        def __init__(self):
            self.queued, self.n = 0, 0

        def flush(self, frames=10):
            self.queued = 0

        def read(self):
            if self.queued:
                self.queued -= 1
            else:
                time.sleep(2 * rl_env.QUEUED_S)
            self.n += 1
            frame = np.full((480, 640, 3), self.n % 30, np.uint8)
            frame[:, 40:][:, (np.arange(600) // 40) % 2 == 0] = 180       # a mat's pattern: a flat picture is a blank one
            return True, frame

    camera = Buffered()
    env, arm, task = make(camera=camera)
    env.reset()
    camera.queued = 3
    env.step(act())
    assert camera.queued == 0 and env.frame[0, 0, 0] == camera.n % 30
    assert camera.n >= 1 + 3 + rl_actions.STRIDE


def test_a_blank_wrist_picture_ends_it_unjudged_with_the_arm_where_it_was():
    mat = np.full((480, 640, 3), 60, np.uint8)
    mat[:, (np.arange(640) // 40) % 2 == 0] = 180

    class Covered(sim.SimCamera):
        simulated, covered = False, False

        def read(self):
            return True, np.zeros_like(mat) if self.covered else mat

    camera = Covered()
    env, arm, task = make(camera=camera)
    env.reset()
    camera.covered = True
    _, _, terminated, _, info = env.step(act())
    assert terminated and info["stop_reason"] == "camera" and "blank" in info["discard"] and not task.judged
    with pytest.raises(rl_env.CameraLost, match="blank"):
        env.reset()


def test_a_lost_wrist_camera_ends_it_unjudged():
    class Dying(sim.SimCamera):
        alive = True

        def read(self):
            return (True, np.zeros((480, 640, 3), np.uint8)) if self.alive else (False, None)

    camera = Dying()
    env, arm, task = make(camera=camera)
    env.reset()
    camera.alive = False
    _, reward, terminated, _, info = env.step(act())
    assert terminated and info["stop_reason"] == "camera" and "no wrist camera frames" in info["discard"] and not task.judged
