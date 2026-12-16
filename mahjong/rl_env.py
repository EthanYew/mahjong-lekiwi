"""One RL pickup on the arm, as a gymnasium environment: from the hover, 10 Hz actions (rl_actions.py) until the jaws have
been shut for half a second or time runs out, then a scripted straight-up lift and one reward.

- reset(): the task puts the arm at the hover over the next tile (and puts the last one back first).
- step(action): the aim moves by one action inside the box around the hover, sent as three commands a frame apart, no
  joint further than MAX_JOINT_STEP_DEG. A wrist frame is read after each command, as the demos were recorded, and the
  observation has the newest. A step is shortened where it would take the commanded tip under TIP_FLOOR_M, or the jaws low over a neighbouring tile: the
  box alone lets them (on the sim, random actions reached a neighbour in 39 of 280 episodes). The tile being picked up is
  not guarded: pushing it is the policy's to learn from (`p`, reward 0). Once the jaws are narrower than MAY_HOLD_BELOW
  the policy may only go straight up until they're clearly open again: a held tile is wider than the jaws, and the guard
  watches the jaws, so a step sideways could drag it into the next tile (the sim's untrained policy did). A press of A on the gamepad hands a person the arm (seeded from the
  commanded pose, jaws held; tilt buttons locked so the pitch stays) and another press hands it back; while they drive, the
  action reported back (info["executed_action"]) is what they did.
- The end: jaws shut for CLOSED_STEPS, or the time cap. Jaws that stopped nearly shut on a tile are closed the rest of the
  way (Arm.squeeze), the arm lifts straight up (Arm.lift, near the shoulder too), and the task judges the result
  (rl_reward.Reward). An attempt that can't be judged, was aborted, or lost the wrist camera says so in info["discard"]
  and must not be learned from; an aborted or blind one is lifted straight up too.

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
from .camera import BLANK_STOP_FRAMES, LOST_S, TORN_STOP_FRAMES, blank, torn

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
# No joint moves further than this in one step: the demos' fastest (350 episodes). A step of the tool point near full reach
# is a large swing of the elbow, 31 degrees at S13 on the sim: a step needing more is shortened
MAX_JOINT_STEP_DEG = 4.5
# Jaws commanded narrower than this may be holding a tile (they stall on one at ~11). Of 511 demos, 1% still moved
# sideways or down past it before shutting
MAY_HOLD_BELOW = 12.0
TAKEOVER_LOCKED_BUTTONS = ("l", "r")                             # the gamepad's tilt buttons: the actions hold the pitch
# A wrist read that returns sooner than this was already waiting in the camera's buffer, so a newer frame is behind it
QUEUED_S = 0.008
MAX_QUEUED = 5                     # more than the buffer holds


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


def paced(aim, action, bounds, pitch, last):
    """(aim, command) one step on from `aim`, the step shortened until it can be reached and no arm joint moves further
    than MAX_JOINT_STEP_DEG from the command `last`; (aim, None) if no length of it will do. Shortening the step (not the
    joints) keeps the aim in its box."""
    factor = 1.0
    for _ in range(8):
        after = rl_actions.apply(aim, np.asarray(action, float) * factor, bounds)
        command = rl_actions.command_for(after, pitch, last)
        if command is None:
            factor *= 0.5
            continue
        furthest = max(abs(command[j] - last[j]) for j in config.ARM_JOINTS)
        if furthest <= MAX_JOINT_STEP_DEG:
            return after, command
        factor *= 0.95 * MAX_JOINT_STEP_DEG / furthest
    return aim, None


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
        self.recoveries = getattr(self.arm, "recoveries", 0)    # changes if the arm is lost and got back (hardware.recover_arm)
        self.steps, self.shut, self.driving, self.intervened, self.torn_frames = 0, 0, False, False, 0
        self.blank_frames = 0
        self.gripping = False
        self.squeezed_from = None                            # the command a scripted squeeze closed the jaws from
        self.previous_frame = None
        self.pressed = False
        self.ended = None                                    # a reason the attempt ends now, set by a subclass
        if self.teleop is not None:
            self.teleop.arm_takeover()                       # an A already held isn't a press
        self.camera.flush()
        self._read()
        observation = self._observe()
        self.done = False
        return observation, {}

    def step(self, action):
        if self.done:
            raise RuntimeError("the episode is over: reset() first")
        before = self.aim
        self._poll()
        if self.pressed:
            self.pressed = False
            self._toggle_takeover()
        lost = None
        try:
            if self.driving:
                self._person_moves()
            else:
                self._policy_moves(action)
        except CameraLost as error:
            lost = error
        executed, cut = self._executed(before)
        self.steps += 1
        self.shut = self.shut + 1 if self.aim.jaws < config.GRIP_CLOSED_BELOW else 0
        info = {"executed_action": executed, "is_intervention": self._intervening(), "cut": cut, "stop_reason": None,
                "discard": None}
        if lost is not None:
            return self._discard(self.last_observation, info, "camera", str(lost))
        observation = self._observe()
        if self.abort is not None and self.abort.is_set():
            return self._discard(observation, info, "aborted", "stopped with Esc")
        if getattr(self.arm, "recoveries", 0) != self.recoveries:     # a person was at the cable: don't act on from before it
            return self._discard(observation, info, "arm", "the arm stopped answering during it")
        cap = TAKEOVER_MAX_STEPS if self.intervened else MAX_STEPS
        if self.shut >= CLOSED_STEPS:
            info["stop_reason"] = "closed"
        elif self.ended:
            info["stop_reason"] = self.ended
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
        info.update(held=held, reward=reward, squeezed_from=self.squeezed_from)
        if reward.value is None:
            info["discard"] = "; ".join(reward.reasons)
        return observation, float(reward.value or 0.0), True, False, info

    def _discard(self, observation, info, stop_reason, why):
        """End an episode that mustn't be learned from, the arm lifted straight up: the bench's way back to rest doesn't
        lift near the shoulder (S4, S6, S8), and would swing from down among the tiles."""
        self.arm.lift(near_shoulder=True)
        self.done = True
        info.update(stop_reason=stop_reason, discard=why, squeezed_from=self.squeezed_from)    # lost after the squeeze
        self.log(f"  attempt not learned from: {why}")
        return observation, 0.0, True, False, info

    # --- moving ---

    def _executed(self, before):
        """(the action the step carried out, as the learner stores it; whether part of it was cut)."""
        return rl_actions.action_to(before, self.aim)

    def _intervening(self):
        return self.driving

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
            # a person can leave the jaws tilted otherwise (a joint at its limit): hold the tilt they left, or no action
            # of the policy's could be reached
            command = self.arm.commanded()
            self.pitch, self.aim = rl_actions.pitch_of(command), rl_actions.aim_of(command)
            self.log("  the policy has it again")

    def _poll(self):
        """A press of A, kept until the next step. Asked every frame, as policy.run does: a step is three frames long, and
        a tap between two steps would otherwise be missed."""
        if self.teleop is not None and self.teleop.takeover_pressed():
            self.pressed = True

    def _pace(self, since):
        """The rest of one frame's time after a command: the takeover button, and the wrist frame that came in it. The
        frames are read as they come, so none wait in the camera's buffer and the policy isn't shown an old one."""
        self._poll()
        self._read()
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
        jaws = rl_actions.apply(self.aim, action).jaws      # where this step takes them
        if min(jaws, self.aim.jaws) < MAY_HOLD_BELOW:
            self.gripping = True
        elif jaws >= config.GRIP_SQUEEZE_BELOW:              # clearly open: wider than any tile reads
            self.gripping = False
        if self.gripping:                                    # a tile may be in the jaws: straight up or stay
            x, y, z, roll, jaws = np.asarray(action, float)
            action = (0.0, 0.0, max(z, 0.0), 0.0, jaws)
        aim, command = paced(self.aim, action, self.bounds, self.pitch, last)
        if command is None:                      # no step that way can be reached: the arm stays, the jaws still move
            aim = rl_actions.apply(self.aim, (0.0, 0.0, 0.0, 0.0, action[4]), self.bounds)
            command = {**last, "gripper": aim.jaws}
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

    def _read(self):
        """The newest wrist frame, into self.frame: any that had queued up are read past. Each is checked for a tear
        against the one before it, until the jaws hold (a fast lift blurs like one). A blank one is read past too, the arm
        waiting where it is; a person driving waits too, since what they show goes to the learner."""
        for _ in range(MAX_QUEUED + 1):
            started = time.monotonic()
            frame = self._frame()
            if not holds_tile(self.arm.commanded()["gripper"], self.arm.measured()["gripper"]):
                while blank(self.camera, frame):
                    self.blank_frames += 1
                    if self.blank_frames >= BLANK_STOP_FRAMES:
                        raise CameraLost(f"{self.blank_frames} blank wrist camera pictures")
                    frame = self._frame()
                self.torn_frames += torn(self.previous_frame, frame)
                if self.torn_frames >= TORN_STOP_FRAMES:
                    raise CameraLost(f"{self.torn_frames} torn wrist camera frames")
            self.previous_frame = self.frame = frame
            if getattr(self.camera, "simulated", False) or time.monotonic() - started >= QUEUED_S:
                return

    def _observe(self):
        frame = self.frame
        measured = self.arm.measured()
        self.last_observation = {rl_obs.IMAGE_KEY: rl_obs.image(frame),
                                 rl_obs.STATE_KEY: rl_obs.state(self.aim, self.start, measured, self.start_measured)}
        return self.last_observation

    def _lift(self):
        """Straight up with whatever is in the jaws, then (the lifted frame, held and lifted?)."""
        closed_at = self.arm.tip_clearance()[0]
        self.squeezed_from = self.arm.squeeze()     # jaws stopped short of shut on a tile: a hold can't be told until they're closed
        self.arm.lift(near_shoulder=True)
        self.arm.sleep(LIFT_SETTLE_S)
        self.camera.flush()
        self.frame = self._frame()
        held = self.arm.holding()[0] and self.arm.tip_clearance()[0] - closed_at >= HELD_RISE_M
        return self.frame, bool(held)
