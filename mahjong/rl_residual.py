"""RL that corrects ACT instead of replacing it: a residual policy (2026-12-01, the owner's choice after the RL policy trained
from scratch never picked a tile, docs/retrospectives/2026-11-30_hil_serl.md).

ACT drives every frame exactly as policy.run does (policy.next_command, anchored at the hover). The RL policy, every
1 / RL_FPS s, sets a correction: a shift of the tool point (x, y, z) and the wrist roll, added to where ACT is aiming. Its
action is the correction itself, four numbers in [-1, 1] times rl_obs.CORRECTION_LIMIT (8mm, 8mm, 5mm, 10 degrees): an action
of zero is plain ACT. The faults it is for are a few mm (S1-S3 close ~2mm short of the tile's middle, S6/S8/S10 ~3.7mm past
it), which a correction this size covers; ACT steering ~10mm out (v13 at S14, no neighbours) it can't.

- The correction moves at most CORRECTION_RATE a step toward what was asked, spread over the step's frames: a change of
  mind never jerks the arm.
- Training explores with SmoothNoise, not LeRobot's sample: a fresh draw every step re-rolled the correction about as far as
  CORRECTION_RATE allows, every 0.1s, and the arm jerked and rolled its wrist back and forth on the way down (2026-12-01,
  `20261201_153513_rl`: wrist roll's speed changing 1.7 degrees a step against 0.04 with the correction off, bumps on 4 of
  18 attempts against 1 of 12; the policy's spread 0.18-0.88, not the 0.15 it starts at). The noise drifts over about a
  second instead, its size capped at the starting spread, half that on the wrist roll. SAC learns off-policy from the
  correction actually carried out, so how it was picked doesn't matter to the learner.
- It is added in tool-point space, ACT's own wrist pitch kept (rl_actions.solve); the jaws are ACT's alone, so the rule
  "hold the gripper's command" is ACT's to keep, as on the bench.
- What the correction adds to a joint changes by at most FRAME_STEP_DEG a frame (rl_env's 4.5 degrees a step, over its three
  frames): an IK answer near full reach can't swing a joint. ACT's own move isn't held back: its first command, from the
  measured pose that sags below the commanded hover, can jump further, and does so on the bench too (v13 otherwise never
  moved a joint more than 1.0 degree a frame, 217,819 frames of 723 bench attempts).
- Every command then passes the RL guards (rl_env): the tip 3mm above the table, the jaws off the neighbours. With the
  correction at zero no IK runs: the command is ACT's, guarded. A step where a guard or the reach cut the correction short
  reports what was carried out, and says it was cut; the observation shows what the arm got.
- Once ACT narrows the jaws below rl_env.MAY_HOLD_BELOW the correction is frozen: a tile may be in them.
- `correction="off"`: ACT in this same wrapper, the control in a paired comparison. It is ACT under the RL guards (a tip
  floor 3mm above the table where policy.run's is 5mm under it), not ACT exactly as the bench runs it; a nudge does nothing.

A person has two ways in (the owner chose both):
- nudge (`nudger`): ACT keeps driving and the person's stick moves the correction, slowly, held where they leave it. The
  RL policy's output is ignored meanwhile; what they set is recorded as the action, so nothing of it is lost. A again hands
  the correction back, from where they left it.
- full takeover (`teleop`, its takeover button): the person drives the arm, as on the bench, until the jaws shut or they
  press it again, which ends the attempt there (no hand back: the arm would jump back to ACT's path). ACT keeps seeing
  frames meanwhile, so each step records the correction that would have produced the person's move; one beyond the limit
  is clipped and marked `cut`, and info[BEYOND] says so: the learner leaves those out (rl_residual_check.py).

All motion goes through arm.py.
"""
import time

import gymnasium as gym
import numpy as np

from . import config, policy, rl_actions, rl_env, rl_obs
from .rl_residual_check import BEYOND

CORRECTION_RATE = np.array([0.002, 0.002, 0.002, 2.5])     # the most the correction changes in one step: m, m, m, deg
NUDGE_RATE = np.array([0.010, 0.010, 0.010, 10.0])         # a nudge's fastest, per second (10mm/s at the jaws)
# Exploring while training (SmoothNoise): the noise wanders with this time constant, so it reverses over ~a second, not
# every step. Its spread is the policy's own, capped at rl_warmup.STD_FLOOR (the 0.15 a new run starts at: ~1.2mm at the
# jaws, one sigma, along x and y), times NOISE_SCALE: the wrist roll explores half as far, since rolling the wrist turns the
# whole wrist view, and the faults it is for are along the tile, not its angle.
NOISE_TIME_S = 1.0
NOISE_SCALE = np.array([1.0, 1.0, 1.0, 0.5])
FRAME_STEP_DEG = rl_env.MAX_JOINT_STEP_DEG / rl_actions.STRIDE      # no arm joint moves further in one frame
LIMIT = rl_obs.CORRECTION_LIMIT.astype(float)


class SmoothNoise:
    """Exploring noise that drifts (an Ornstein-Uhlenbeck process sampled every step): each axis keeps a spread of 1 but
    changes direction over NOISE_TIME_S, not every step. reset() at each attempt's start puts it at zero, so an attempt
    starts near the policy's own correction (its first step already a little noise away). around(mean, spread) is the action: the policy's mean (before its tanh) plus the noise, at the policy's
    spread capped at `cap`, times NOISE_SCALE."""

    def __init__(self, step_s=None, time_s=NOISE_TIME_S, scale=NOISE_SCALE, cap=None, rng=None):
        from .rl_warmup import STD_FLOOR
        step_s = 1.0 / rl_actions.RL_FPS if step_s is None else step_s
        self.keep = float(np.exp(-step_s / time_s))
        self.fresh = float(np.sqrt(1.0 - self.keep ** 2))
        self.scale = np.asarray(scale, float)
        self.cap = STD_FLOOR if cap is None else cap
        self.rng = rng or np.random.default_rng()
        self.reset()

    def reset(self):
        self.state = np.zeros(len(self.scale))

    def step(self):
        self.state = self.keep * self.state + self.fresh * self.rng.standard_normal(len(self.scale))
        return self.state

    def around(self, mean, spread):
        """The action for the policy's mean and spread (pre-tanh, one row or a flat vector), the noise stepped once."""
        mean, spread = np.asarray(mean, float), np.asarray(spread, float)
        return np.tanh(mean + np.minimum(spread, self.cap) * self.scale * self.step())


def correction_of(action):
    """The correction an action asks for, m / deg."""
    return np.clip(np.asarray(action, float), -1.0, 1.0) * LIMIT


def action_of(correction):
    """(the action for a correction, whether it was beyond the limit and cut)."""
    raw = np.asarray(correction, float) / LIMIT
    return np.clip(raw, -1.0, 1.0).astype(np.float32), bool((np.abs(raw) > 1.0 + 1e-6).any())


def corrected(command, correction, seed):
    """ACT's command with the correction added: the tool point shifted, the roll turned, ACT's pitch and jaws kept. A
    correction that can't be reached is halved until it can, down to none. Returns (command, the correction used)."""
    correction = np.asarray(correction, float)
    for _ in range(4):
        if not correction.any():
            return dict(command), correction
        aim = rl_actions.aim_of(command)
        q = rl_actions.solve(aim.target + correction[:3], rl_actions.pitch_of(command), aim.roll + correction[3], seed)
        if q is not None:
            return {**q, "gripper": command["gripper"]}, correction
        correction = correction / 2
    return dict(command), np.zeros(4)


def capped(sent, command, before, limit=FRAME_STEP_DEG):
    """`sent` (ACT's `command` with the correction added), the correction's share of each arm joint (sent - command) brought
    back toward `before` (that share on the last frame, joint -> degrees) so none changes by more than `limit`. ACT's own
    move passes as it is. Returns (the command, its share now, whether it was held back)."""
    share = {j: sent[j] - command[j] for j in config.ARM_JOINTS}
    furthest = max(abs(share[j] - before.get(j, 0.0)) for j in config.ARM_JOINTS)
    if furthest > limit:
        k = limit / furthest
        share = {j: before.get(j, 0.0) + k * (share[j] - before.get(j, 0.0)) for j in config.ARM_JOINTS}
    out = {**{j: command[j] + share[j] for j in config.ARM_JOINTS}, "gripper": sent["gripper"]}
    return out, share, furthest > limit


def zero_start(actor):
    """A new correction policy that starts as plain ACT: LeRobot's Gaussian actor with its mean layer at zero (tanh(0) = no
    correction) and its spread at rl_warmup.STD_FLOOR, the spread SAC's entropy target asks for. LeRobot feeds exp(std_layer)
    to the distribution as a variance (rl_warmup), so the bias is log of the floor squared."""
    import math

    import torch
    from .rl_warmup import STD_FLOOR
    with torch.no_grad():
        actor.mean_layer.weight.zero_()
        actor.mean_layer.bias.zero_()
        actor.std_layer.weight.zero_()
        actor.std_layer.bias.fill_(2 * math.log(STD_FLOOR))


def base_record(policy_id):
    """What a correction is learned on top of: the ACT policy and its weights. A correction is only valid for the ACT it
    was learned with, so a run keeps this and refuses another (check_base)."""
    entry = policy.spec(policy_id)[1]
    return {"base_policy": policy_id, "base_repo": entry["repo"]}


def check_base(saved, policy_id):
    """Refuse to drive with an ACT policy other than the one a run's corrections were learned on."""
    if not saved:
        return
    now = base_record(policy_id)
    if {k: saved.get(k) for k in now} != now:
        raise SystemExit(f"this run's corrections were learned on {saved.get('base_policy')} ({saved.get('base_repo')}), "
                         f"not {policy_id} ({now['base_repo']}): a new base policy needs a new run")


class ResidualEnv(rl_env.PickupEnv):
    def __init__(self, arm, camera, task, base, teleop=None, nudger=None, abort=None, correction="on", log=print):
        """base: an ACT policy.Policy (or anything with reset() and step(frame, state_delta)). teleop: the full takeover
        (its takeover_pressed() is the button). nudger: the nudge (toggle_pressed(), change(dt) -> m, m, m, deg), or None.
        correction: "on", or "off" for ACT alone in this wrapper."""
        super().__init__(arm, camera, task, teleop=teleop, abort=abort, log=log)
        if correction not in ("on", "off"):
            raise ValueError(f"correction is 'on' or 'off', not {correction!r}")
        if getattr(base, "actions", "joint") == "tool":
            raise SystemExit(f"{base.id} predicts gripper motion: the residual can't run over it yet. next_command eases such a policy from "
                             f"the last command sent, which here has the correction in it already, so it would add up every frame")
        self.base, self.nudger, self.correction_on = base, nudger, correction == "on"
        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(rl_obs.CORRECTION),), np.float32)
        self.observation_space = gym.spaces.Dict({
            rl_obs.IMAGE_KEY: self.observation_space[rl_obs.IMAGE_KEY],
            rl_obs.STATE_KEY: gym.spaces.Box(-np.inf, np.inf, (len(rl_obs.RESIDUAL_STATE),), np.float32)})
        self.anchor_vec = None

    # --- the episode ---

    def reset(self, seed=None, options=None):
        self.anchor_vec, self.pending = None, None
        self.offset, self.asked = np.zeros(4), np.zeros(4)
        self.nudging, self.nudge_pressed, self.nudged = False, False, False
        self.cut_steps = self.unreachable = 0
        self.share = {}                                    # what the correction added to each joint on the last frame
        self.step_cut, self.applied = False, np.zeros(4)   # this step: a correction cut short, and what was carried out
        super().reset(seed=seed, options=options)          # the hover; its observation is redone below
        if self.nudger is not None:
            self.nudger.arm_takeover()                     # an A already held isn't a press
        measured = self.arm.measured()                     # ACT anchors at the measured pose, as policy.run does
        self.anchor_vec = np.array([measured[j] for j in config.JOINTS], dtype=np.float32)
        self.limits = self.arm.joint_limits()
        self.base.reset()
        return self._observe(), {}

    def _intervening(self):
        return self.driving or self.nudging

    def _executed(self, before):
        if self.driving:                                   # the correction that would have made the person's move
            would = np.array([*(self.aim.target - self.proposal.target), self.aim.roll - self.proposal.roll])
            self.offset = np.clip(would, -LIMIT, LIMIT)    # what the next observation shows
            action, self.beyond = action_of(would)
            return action, self.beyond
        if self.step_cut:                                  # what the arm was given, not what was asked
            return action_of(self.applied)[0], True
        return action_of(self.offset)[0], False

    # --- ACT ---

    def _act(self):
        """ACT's command for the newest frame: one step of the policy, as policy.run takes it."""
        measured = self.arm.measured()
        state = np.array([measured[j] for j in config.JOINTS], dtype=np.float32)
        command, _ = policy.next_command(self.base, self.frame, state, self.anchor_vec, self.limits, self.arm.commanded())
        return command

    def _proposal(self):
        """ACT's command for the frame now showing, stepped once per frame: the observation shows it, the first frame of
        the next step sends it."""
        if self.pending is None:
            self.pending = self._act()
        return self.pending

    # --- moving ---

    def _poll(self):
        super()._poll()
        if self.nudger is not None and self.nudger.toggle_pressed():
            self.nudge_pressed = True

    def _toggle_takeover(self):
        """The takeover button: the person has the arm; pressed again, the attempt ends where it is."""
        if self.driving:
            self.ended = "pressed"
            self.log("  takeover button again: the attempt ends here")
            return
        self.driving = self.intervened = True
        self.nudging = False
        self.teleop.start(self.arm)                        # from the commanded pose: no drop, the jaws held
        off = self.teleop.off_centre() if hasattr(self.teleop, "off_centre") else {}
        for side, (x, y) in off.items():
            self.log(f"  {side} stick reads ({x:+.2f}, {y:+.2f}) untouched? — let go of it")
        self.log("  YOU have the arm: shut the jaws fully to end, or press the takeover button again to end here")

    def step(self, action):
        self.beyond = False
        if not self.done:
            self._poll()                                   # a press this step counts from this step, as A does
        if not self.correction_on:
            self.nudge_pressed = False                     # nothing to nudge
        if not self.done and self.nudge_pressed and not self.driving:
            self.nudge_pressed = False
            self.nudging = not self.nudging
            self.nudged = self.nudged or self.nudging
            self.log("  nudging: the stick moves the correction, A again hands it back" if self.nudging
                     else "  the policy has the correction again")
        observation, reward, done, truncated, info = super().step(action)
        info[BEYOND] = self.beyond                         # a person's step the correction can't represent
        return observation, reward, done, truncated, info

    def _policy_moves(self, action):
        """Three frames of ACT, each with the correction added. The correction moves toward what the policy asks (at most
        CORRECTION_RATE over the step), or by the person's nudge; it holds once the jaws may be on a tile."""
        start = self.offset.copy()
        self.asked = correction_of(action) if self.correction_on else np.zeros(4)
        end = start + np.clip(self.asked - start, -CORRECTION_RATE, CORRECTION_RATE)
        last = self.arm.commanded()
        self.step_cut = False
        for k in range(1, rl_actions.STRIDE + 1):
            t = time.time()
            command = self._proposal()
            self.pending = None
            if min(command["gripper"], last["gripper"]) < rl_env.MAY_HOLD_BELOW:
                self.gripping = True
            elif command["gripper"] >= config.GRIP_SQUEEZE_BELOW:
                self.gripping = False
            if not self.correction_on:
                self.offset = np.zeros(4)
            elif self.gripping:
                pass                                       # held where it is
            elif self.nudging:
                most = NUDGE_RATE / config.FPS
                change = np.clip(np.asarray(self.nudger.change(1.0 / config.FPS), float), -most, most)
                self.offset = np.clip(self.offset + change, -LIMIT, LIMIT)
            else:
                self.offset = start + (k / rl_actions.STRIDE) * (end - start)
            sent, used = corrected(command, self.offset, last)
            unreachable = bool(np.any(used != self.offset))
            self.unreachable += unreachable
            sent, self.share, cut = capped(sent, command, self.share)
            sent = {j: float(np.clip(v, *self.limits[j])) for j, v in sent.items()}
            sent, shortened = rl_env.guarded(sent, last, self.neighbours)
            self.share = {j: sent[j] - command[j] for j in config.ARM_JOINTS}
            self.step_cut = self.step_cut or unreachable or cut or shortened
            self.arm.send(sent)
            last = sent
            self._pace(t)
        if self.step_cut:                                  # what the arm got by the step's end: reported, and shown
            here, act = rl_actions.aim_of(last), rl_actions.aim_of(command)
            self.applied = np.array([*(here.target - act.target), here.roll - act.roll])
            if self.correction_on:
                self.offset = np.clip(self.applied, -LIMIT, LIMIT)
        self.cut_steps += self.step_cut
        self.aim = rl_actions.aim_of(last)

    def _person_moves(self):
        """The person drives; ACT still sees every frame, so its proposal is known (and its ensembler stays current). Once
        they've pressed to end it, the arm stays where it is for the lift."""
        if self.ended:
            return
        command = None
        for _ in range(rl_actions.STRIDE):
            t = time.time()
            self.proposal = rl_actions.aim_of(self._proposal())
            self.pending = None
            command = self.teleop.step(self.arm, 1.0 / config.FPS)      # sends it
            self._pace(t)
        self.aim = rl_actions.aim_of(command)

    # --- seeing ---

    def _observe(self):
        frame, measured = self.frame, self.arm.measured()
        if self.anchor_vec is None:                        # reset's first look, before ACT is anchored: redone after
            proposal = self.aim
        else:
            proposal = rl_actions.aim_of(self._proposal())
        self.proposal = proposal
        self.last_observation = {
            rl_obs.IMAGE_KEY: rl_obs.image(frame),
            rl_obs.STATE_KEY: rl_obs.residual_state(self.aim, self.start, measured, self.start_measured, proposal,
                                                    self.offset)}
        return self.last_observation
