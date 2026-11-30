"""One RL pickup on the arm, as a gymnasium environment: from the hover, 10 Hz actions (rl_actions.py) until the jaws have
been shut for half a second or time runs out, then a scripted straight-up lift and one reward.

- reset(): the task puts the arm at the hover over the next tile (and puts the last one back first).
- step(action): the aim moves by one action inside the box around the hover, sent as three commands a frame apart. A
  step is shortened where it would take the commanded tip under TIP_FLOOR_M, or the jaws low over a neighbouring tile: the
  box alone lets them (on the sim, random actions reached a neighbour in 39 of 280 episodes). The tile being picked up is
  not guarded: pushing it is the policy's to learn from (`p`, reward 0). A press of A on the gamepad hands a person the arm (seeded from the
  commanded pose, jaws held; tilt buttons locked so the pitch stays) and another press hands it back; while they drive, the
  action reported back (info["executed_action"]) is what they did.
- The end: jaws shut for CLOSED_STEPS, or the time cap. The arm lifts straight up, jaws as they are (Arm.lift, near the
  shoulder too), and the task judges the result (rl_reward.Reward). An attempt that can't be judged, was aborted, or lost the wrist camera says so in
  info["discard"] and must not be learned from.

The lift is scripted, so the policy never learns it: the held-tile measure reads the same lifted frame either way.

`task` is what differs between the arm and a simulation: reset(), neighbours() -> where the other tiles are, as arm
(x, y), and judge(frame, held) -> rl_reward.Reward. `teleop` is a
gamepad.GamepadTeleop or None. All motion goes through arm.py.
"""
import gymnasium as gym
import numpy as np
import time

from . import config, kinematics, rl_actions, rl_obs
from .arm import holds_tile
from .camera import LOST_S, TORN_STOP_FRAMES, torn

CLOSED_STEPS = rl_actions.RL_FPS // 2                            # 0.5s shut: the grasp is made
MAX_STEPS = int(config.ACT_DURATION_S * rl_actions.RL_FPS)       # as an ACT pickup
TAKEOVER_MAX_STEPS = 30 * rl_actions.RL_FPS                      # a person who takes over gets takeover.MAX_S in all
LIFT_SETTLE_S = 1.0
HELD_RISE_M = 0.030                # the tip this much higher than at the close, tile in the jaws: it came up
# The policy's commanded fixed-jaw tip stays this far above the table. The demos' lowest was 6.6mm above it (350 of them);
# ACT's floor, 5mm under the table, is room a trained policy doesn't use and a learning one would
TIP_FLOOR_M = 0.003
# How far outside a neighbour's top face the jaws' centre and fixed tip are kept while low: scans and the hover correction
# place a tile to a few mm
NEIGHBOUR_MARGIN_M = 0.004
TAKEOVER_LOCKED_BUTTONS = ("l", "r")                             # the gamepad's tilt buttons: the actions hold the pitch


class CameraLost(Exception):
    pass


def _height(command):
    """The fixed jaw's commanded tip above the table, m."""
    tip = kinematics.pincer_tip(command)
    return float(tip[2] - config.table_z(tip[0], tip[1]))


def low_over(command, neighbours):
    """Whether the jaws' centre or fixed tip is over a neighbour (its face plus NEIGHBOUR_MARGIN_M) with the tip under
    that tile's top."""
    tip, tool = kinematics.pincer_tip(command), kinematics.tool_point(command)
    half = np.array(config.TILE_FACE_M) / 2 + NEIGHBOUR_MARGIN_M            # tiles lie with their long side along x
    return any(tip[2] < config.table_z(*xy) + config.TILE_THICKNESS_M and
               any(np.all(np.abs(point[:2] - xy) < half) for point in (tool, tip)) for xy in neighbours)


def guarded(command, last, neighbours=()):
    """(command, shortened?): a step that takes the tip under TIP_FLOOR_M, or the jaws low over a neighbour, is cut short
    on its way from `last`. Where `last` is already in either (a person drove there), the tip may only come up or hold its
    height. The jaws are left as commanded."""
    floor, stuck = min(TIP_FLOOR_M, _height(last)), low_over(last, neighbours)

    def fine(q):
        if _height(q) < floor - 1e-6:
            return False
        return not low_over(q, neighbours) or (stuck and _height(q) >= _height(last) - 1e-6)

    if fine(command):
        return command, False
    lo, hi = 0.0, 1.0
    for _ in range(10):
        mid = (lo + hi) / 2
        trial = {j: last[j] + mid * (command[j] - last[j]) for j in command}
        lo, hi = (mid, hi) if fine(trial) else (lo, mid)
    short = {j: last[j] + lo * (command[j] - last[j]) for j in command}
    return {**short, "gripper": command["gripper"]}, True


class PickupEnv(gym.Env):
    def __init__(self, arm, camera, task, teleop=None, abort=None, log=print):
        """abort: an Event (Esc) that ends the attempt, unjudged."""
        self.arm, self.camera, self.task, self.teleop, self.abort, self.log = arm, camera, task, teleop, abort, log
        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(rl_actions.ACTION),), np.float32)
        self.observation_space = gym.spaces.Dict({
            rl_obs.IMAGE_KEY: gym.spaces.Box(0.0, 1.0, (3, rl_obs.IMAGE_SIZE, rl_obs.IMAGE_SIZE), np.float32),
            rl_obs.STATE_KEY: gym.spaces.Box(-np.inf, np.inf, (len(rl_obs.STATE),), np.float32)})
        self.done = True

    # --- the episode ---

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.task.reset()
        self.neighbours = [np.asarray(xy, float) for xy in self.task.neighbours()]
        command = self.arm.commanded()
        self.pitch = rl_actions.pitch_of(command)
        self.start = self.aim = rl_actions.aim_of(command)
        self.bounds = rl_actions.Bounds.around(self.start)
        self.start_measured = self.arm.measured()
        self.steps, self.shut, self.driving, self.intervened, self.torn_frames = 0, 0, False, False, 0
        self.previous_frame = None
        if self.teleop is not None:
            self.teleop.arm_takeover()                       # an A already held isn't a press
        self.camera.flush()
        observation = self._observe()
        self.done = False
        return observation, {}

    def step(self, action):
        if self.done:
            raise RuntimeError("the episode is over: reset() first")
        before = self.aim
        if self.teleop is not None and self.teleop.takeover_pressed():
            self._toggle_takeover()
        if self.driving:
            self._person_moves()
        else:
            self._policy_moves(action)
        executed, cut = rl_actions.action_to(before, self.aim)
        self.steps += 1
        self.shut = self.shut + 1 if self.aim.jaws < config.GRIP_CLOSED_BELOW else 0
        info = {"executed_action": executed, "is_intervention": self.driving, "cut": cut, "stop_reason": None, "discard": None}
        try:
            observation = self._observe()
        except CameraLost as lost:
            return self._discard(self.last_observation, info, "camera", str(lost))
        if self.abort is not None and self.abort.is_set():
            return self._discard(observation, info, "aborted", "stopped with Esc")
        cap = TAKEOVER_MAX_STEPS if self.intervened else MAX_STEPS
        if self.shut >= CLOSED_STEPS:
            info["stop_reason"] = "closed"
        elif self.steps >= cap:
            info["stop_reason"] = "cap"
        else:
            return observation, 0.0, False, False, info
        self.done = True
        try:
            frame, held = self._lift()
        except CameraLost as lost:
            return self._discard(observation, info, "camera", str(lost))
        reward = self.task.judge(frame, held)
        info.update(held=held, reward=reward)
        if reward.value is None:
            info["discard"] = "; ".join(reward.reasons)
        return observation, float(reward.value or 0.0), True, False, info

    def _discard(self, observation, info, stop_reason, why):
        self.done = True
        info.update(stop_reason=stop_reason, discard=why)
        self.log(f"  attempt not learned from: {why}")
        return observation, 0.0, True, False, info

    # --- moving ---

    def _toggle_takeover(self):
        self.driving = not self.driving
        if self.driving:
            self.intervened = True
            self.teleop.start(self.arm)                      # from the commanded pose: no drop, the jaws held
            off = self.teleop.off_centre() if hasattr(self.teleop, "off_centre") else {}
            for side, (x, y) in off.items():
                self.log(f"  {side} stick reads ({x:+.2f}, {y:+.2f}) untouched? — let go of it")
            self.log("  YOU have it: A again hands it back. Shut the jaws fully to end the attempt")
        else:
            self.log("  the policy has it again")

    def _pace(self, since):
        self.arm.sleep(max(0.0, 1.0 / config.FPS - (time.time() - since)))

    def _person_moves(self):
        command = None
        for _ in range(rl_actions.STRIDE):
            t = time.time()
            command = self.teleop.step(self.arm, 1.0 / config.FPS)      # sends it
            self._pace(t)
        self.aim = rl_actions.aim_of(command)

    def _policy_moves(self, action):
        last = self.arm.commanded()
        aim = rl_actions.apply(self.aim, action, self.bounds)
        command = rl_actions.command_for(aim, self.pitch, last)
        if command is None:                                  # out of reach: this step moves nothing
            return
        limits = self.arm.joint_limits()
        command = {j: float(np.clip(v, *limits[j])) for j, v in command.items()}
        command, shortened = guarded(command, last, self.neighbours)
        for k in range(1, rl_actions.STRIDE + 1):
            t = time.time()
            a = k / rl_actions.STRIDE
            self.arm.send({j: last[j] + a * (command[j] - last[j]) for j in config.JOINTS})
            self._pace(t)
        limited = any(min(abs(command[j] - limits[j][0]), abs(command[j] - limits[j][1])) < 1e-6 for j in config.ARM_JOINTS)
        self.aim = rl_actions.aim_of(command) if shortened or limited else aim

    # --- seeing ---

    def _frame(self):
        """The next wrist frame; CameraLost when none comes for LOST_S."""
        for _ in range(int(LOST_S * config.FPS)):
            ok, frame = self.camera.read()
            if ok:
                return frame
            self.arm.sleep(1.0 / config.FPS)
        raise CameraLost(f"no wrist camera frames for {LOST_S:.0f}s")

    def _observe(self):
        frame = self._frame()
        if not holds_tile(self.arm.commanded()["gripper"], self.arm.measured()["gripper"]):
            self.torn_frames += torn(self.previous_frame, frame)
            if self.torn_frames >= TORN_STOP_FRAMES:
                raise CameraLost(f"{self.torn_frames} torn wrist camera frames")
        self.previous_frame = self.frame = frame
        measured = self.arm.measured()
        self.last_observation = {rl_obs.IMAGE_KEY: rl_obs.image(frame),
                                 rl_obs.STATE_KEY: rl_obs.state(self.aim, self.start, measured, self.start_measured)}
        return self.last_observation

    def _lift(self):
        """Straight up with whatever is in the jaws, then (the lifted frame, held and lifted?)."""
        closed_at = self.arm.tip_clearance()[0]
        self.arm.lift(near_shoulder=True)
        self.arm.sleep(LIFT_SETTLE_S)
        self.camera.flush()
        self.frame = self._frame()
        held = self.arm.holding()[0] and self.arm.tip_clearance()[0] - closed_at >= HELD_RISE_M
        return self.frame, bool(held)
