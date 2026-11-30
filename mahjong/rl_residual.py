"""RL that corrects ACT instead of replacing it: a residual policy (2026-12-01, the owner's choice after the RL policy trained
from scratch never picked a tile, docs/retrospectives/2026-11-30_hil_serl.md).

ACT drives every frame exactly as policy.run does (policy.next_command, anchored at the hover). The RL policy, every
1 / RL_FPS s, sets a correction: a shift of the tool point (x, y, z) and the wrist roll, added to where ACT is aiming. Its
action is the correction itself, four numbers in [-1, 1] times rl_obs.CORRECTION_LIMIT (8mm, 8mm, 5mm, 10 degrees): an action
of zero is plain ACT. The faults it is for are a few mm (S1-S3 close ~2mm short of the tile's middle, S6/S8/S10 ~3.7mm past
it), which a correction this size covers; ACT steering ~10mm out (v13 at S14, no neighbours) it can't.

- The correction moves at most CORRECTION_RATE a step toward what was asked, spread over the step's frames: sampled
  noise or a change of mind never jerks the arm.
- It is added in tool-point space, ACT's own wrist pitch kept (rl_actions.solve); the jaws are ACT's alone, so the rule
  "hold the gripper's command" is ACT's to keep, as on the bench.
- Every command then passes the RL guards (rl_env): the tip 3mm above the table, the jaws off the neighbours, no joint more
  than MAX_JOINT_STEP_DEG from the last command. With the correction at zero no IK runs: the command is ACT's, guarded.
- Once ACT narrows the jaws below rl_env.MAY_HOLD_BELOW the correction is frozen: a tile may be in them.
- `correction="off"`: ACT in this same wrapper, the control in a paired comparison.

A person has two ways in (the owner chose both):
- nudge (`nudger`): ACT keeps driving and the person's stick moves the correction, slowly, held where they leave it. The
  RL policy's output is ignored meanwhile; what they set is recorded as the action, so nothing of it is lost. A again hands
  the correction back, from where they left it.
- full takeover (`teleop`, its takeover button): the person drives the arm, as on the bench, until the jaws shut or they
  press it again, which ends the attempt there (no hand back: the arm would jump back to ACT's path). ACT keeps seeing
  frames meanwhile, so each step records the correction that would have produced the person's move; one beyond the limit
  is marked `cut` (the learner leaves those out).

All motion goes through arm.py.
"""
import time

import gymnasium as gym
import numpy as np

from . import config, policy, rl_actions, rl_env, rl_obs

CORRECTION_RATE = np.array([0.002, 0.002, 0.002, 2.5])     # the most the correction changes in one step: m, m, m, deg
NUDGE_RATE = np.array([0.010, 0.010, 0.010, 10.0])         # a nudge's fastest, per second (10mm/s at the jaws)
LIMIT = rl_obs.CORRECTION_LIMIT.astype(float)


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


def capped(command, last, limit=rl_env.MAX_JOINT_STEP_DEG):
    """The command, its arm joints brought back toward `last` so none moves further than `limit`. The jaws as commanded."""
    furthest = max(abs(command[j] - last[j]) for j in config.ARM_JOINTS)
    if furthest <= limit:
        return command, False
    k = limit / furthest
    return {**{j: last[j] + k * (command[j] - last[j]) for j in config.ARM_JOINTS}, "gripper": command["gripper"]}, True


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
            return action_of(np.array([*(self.aim.target - self.proposal.target), self.aim.roll - self.proposal.roll]))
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
        if not self.done:
            self._poll()                                   # a press this step counts from this step, as A does
        if not self.done and self.nudge_pressed and not self.driving:
            self.nudge_pressed = False
            self.nudging = not self.nudging
            self.nudged = self.nudged or self.nudging
            self.log("  nudging: the stick moves the correction, A again hands it back" if self.nudging
                     else "  the policy has the correction again")
        return super().step(action)

    def _policy_moves(self, action):
        """Three frames of ACT, each with the correction added. The correction moves toward what the policy asks (at most
        CORRECTION_RATE over the step), or by the person's nudge; it holds once the jaws may be on a tile."""
        start = self.offset.copy()
        self.asked = correction_of(action) if self.correction_on else np.zeros(4)
        end = start + np.clip(self.asked - start, -CORRECTION_RATE, CORRECTION_RATE)
        last = self.arm.commanded()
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
                self.offset = np.clip(self.offset + self.nudger.change(1.0 / config.FPS), -LIMIT, LIMIT)
            else:
                self.offset = start + (k / rl_actions.STRIDE) * (end - start)
            sent, used = corrected(command, self.offset, last)
            self.unreachable += bool(np.any(used != self.offset))
            sent = {j: float(np.clip(v, *self.limits[j])) for j, v in sent.items()}
            sent, cut = capped(sent, last)
            sent, shortened = rl_env.guarded(sent, last, self.neighbours)
            self.cut_steps += bool(cut or shortened)
            self.arm.send(sent)
            last = sent
            self._pace(t)
        self.aim = rl_actions.aim_of(last)

    def _person_moves(self):
        """The person drives; ACT still sees every frame, so its proposal is known (and its ensembler stays current)."""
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
