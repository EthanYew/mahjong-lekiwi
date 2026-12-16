"""The arm's side of HIL-SERL training: the policy that acts, the link to LeRobot's learner, and a pickup that runs one
episode of rl_env where the bench would run an ACT policy.

LeRobot's learner (scripts/rl_learner.py, its own process) holds the replay buffers and trains. This side sends it
every attempt's transitions and takes the new weights between attempts, over LeRobot's own gRPC code (lerobot.rl.actor).
Its actor isn't used as it stands: its loop builds the environment from LeRobot's robot classes and judges success from a
gamepad button, where here the bench places the arm, the scans and a person's keys judge, and motion goes through arm.py.

`Pickup` is what the bench calls a policy (policy.Policy's interface: id, hover, run). run() acts out one episode and keeps
its transitions; finish() is called once the attempt's reward is known, after the bench's scan, and sends them.
"""
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import config, kinematics, rl_actions, rl_env, rl_prior, rl_reward

CONNECT_TRIES = 30            # 2s apart, as LeRobot's actor waits for its learner
FIRST_WEIGHTS_S = 60.0
FLUSH_S = 10.0


def load_settings(path, device=None):
    """The learner's config (rl_prior.learner_config's JSON) as LeRobot parses it."""
    import draccus
    from lerobot.rl.train_rl import TrainRLServerPipelineConfig
    cfg = draccus.parse(TrainRLServerPipelineConfig, config_path=Path(path), args=[])
    if device:
        cfg.policy.device = device
    if cfg.algorithm is None:
        from lerobot.rl.algorithms.factory import make_algorithm_config
        cfg.algorithm = make_algorithm_config("sac")
    cfg.policy.vision_encoder_name = rl_prior.resolve_vision(cfg.policy.vision_encoder_name)
    cfg.algorithm.policy_config = cfg.policy
    return cfg


class Agent:
    """The learner's policy on this side: acts on an observation, and takes the weights the learner sends."""

    def __init__(self, cfg):
        from lerobot.policies import make_policy, make_pre_post_processors
        from lerobot.rl.algorithms.factory import make_algorithm
        self.device = cfg.policy.device
        policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env).to(self.device).eval()
        self.algorithm = make_algorithm(cfg=cfg.algorithm, policy=policy)
        self.policy = policy
        self.preprocess, self.postprocess = make_pre_post_processors(policy_cfg=cfg.policy,
                                                                     dataset_stats=cfg.policy.dataset_stats)

    def batch(self, observation):
        """An environment observation as the learner stores it: tensors with a batch of one."""
        import torch
        return {k: torch.from_numpy(np.asarray(v)).unsqueeze(0).to(self.device) for k, v in observation.items()}

    def act(self, observation, deterministic=False, noise=None):
        """A sample from the policy (LeRobot's select_action), or with `deterministic` its most likely action: the
        check-ins and a paired eval, so an attempt shows what was learned and not the exploring noise. noise: a
        rl_residual.SmoothNoise to explore with instead of LeRobot's fresh sample each step (the residual policy)."""
        import torch
        with torch.no_grad():
            batch = self.preprocess.process_observation(self.batch(observation))
            if deterministic or noise is not None:
                from .rl_warmup import _distribution
                means, variance, _ = _distribution(self.policy.actor, {"state": batch})
                if deterministic:
                    action = torch.tanh(means)
                else:                          # LeRobot's "std" layer gives a variance (rl_warmup)
                    action = torch.as_tensor(noise.around(means.cpu().numpy(), variance.sqrt().cpu().numpy()),
                                             dtype=means.dtype, device=means.device)
            else:
                action = self.policy.select_action(batch=batch)
            action = self.postprocess.process_action(action)
        return np.clip(action.reshape(-1).cpu().numpy().astype(np.float32), -1.0, 1.0)

    def load(self, link):
        """The newest weights waiting from the learner, if any: whether some were loaded."""
        if link.parameters.empty():
            return False
        from lerobot.rl.actor import update_policy_parameters
        update_policy_parameters(algorithm=self.algorithm, parameters_queue=link.parameters, device=self.device)
        return True


class Link:
    """The connection to a running learner: weights come in, transitions and episode figures go out."""

    def __init__(self, cfg, tries=CONNECT_TRIES, log=print):
        from lerobot.rl import actor
        from torch.multiprocessing import Queue
        self.stop = threading.Event()
        settings = cfg.policy.actor_learner_config
        self.where = f"{settings.learner_host}:{settings.learner_port}"
        stub, self.channel = actor.learner_service_client(host=settings.learner_host, port=settings.learner_port)
        log(f"Connecting to the learner at {self.where} (start it first: docs/usage.md)")
        if not actor.establish_learner_connection(stub, self.stop, attempts=tries):
            raise SystemExit(f"no learner at {self.where}: start it with python scripts/rl_learner.py --config ...")
        self.parameters, self.transitions, self.interactions = Queue(), Queue(), Queue()
        self.threads = [threading.Thread(target=target, args=(cfg, queue, self.stop), daemon=True) for target, queue in
                        ((actor.receive_policy, self.parameters), (actor.send_transitions, self.transitions),
                         (actor.send_interactions, self.interactions))]
        for thread in self.threads:
            thread.start()

    def alive(self):
        """Whether the learner is still there: each of LeRobot's three threads ends for good when its stream fails."""
        return all(thread.is_alive() for thread in self.threads)

    def wait_for_weights(self, timeout=FIRST_WEIGHTS_S):
        end = time.time() + timeout
        while self.parameters.empty():
            if time.time() > end:
                raise SystemExit(f"the learner at {self.where} sent no weights within {timeout:.0f}s: start this once it "
                                 "says it's ready (a new run learns the demos first)")
            time.sleep(0.2)

    def send(self, transitions, figures):
        from lerobot.rl.actor import push_transitions_to_transport_queue
        from lerobot.transport.utils import python_object_to_bytes
        if transitions:
            push_transitions_to_transport_queue(transitions=transitions, transitions_queue=self.transitions)
        self.interactions.put(python_object_to_bytes(figures))

    def close(self):
        end = time.time() + FLUSH_S
        while self.alive() and not (self.transitions.empty() and self.interactions.empty()) and time.time() < end:
            time.sleep(0.2)
        time.sleep(1.0)                 # what's off the queue may still be on its way
        self.stop.set()
        for thread in self.threads[1:]:      # the senders leave within a queue timeout of the stop
            thread.join(FLUSH_S)
        # the receiver sits on the learner's stream until the channel closes; left running as Python exits it can crash it
        self.channel.close()
        self.threads[0].join(FLUSH_S)
        from lerobot.rl import actor
        actor.learner_service_client.cache_clear()          # the closed channel mustn't be handed out again
        # the learner goes on sending weights nobody will read: without this, Python waits at exit for each queue to be
        # emptied and never returns (as LeRobot's actor does on its way out)
        for queue in (self.parameters, self.transitions, self.interactions):
            queue.cancel_join_thread()
            queue.close()


class _Hovered:
    """The environment's task when the bench has already placed the arm: nothing to reset, the neighbours as given, and no
    judging here (the bench scans after the lift; Pickup.finish gets the reward)."""

    def __init__(self, neighbours):
        self._neighbours = neighbours

    def reset(self):
        pass

    def neighbours(self):
        return self._neighbours

    def judge(self, frame, held):
        return rl_reward.Reward(0.0, ("judged after the scan",))


class Episode:
    """One attempt's steps, waiting for its reward."""

    def __init__(self, attempt_dir):
        self.attempt_dir = attempt_dir
        self.steps = []               # (observation, executed action, next observation, a person intervened)
        self.infos = []               # each step's info from the environment
        self.drove = []               # each step: a person had the arm (a takeover; a residual nudge leaves ACT driving)
        self.held = False
        self.lifted_frame = None
        self.discard = None           # why it mustn't be learned from
        self.squeezed_from = None     # the command the jaws were at when the scripted squeeze closed them
        self.takeover_steps = 0
        self.figures = {}             # what the environment says of the attempt as a whole (ResidualPickup: the correction)


def _camera_problem(why):
    """policy.run's camera_problem, from what rl_env.CameraLost said."""
    return next((p for p in ("torn", "blank") if p in str(why)), "lost")


def _taken(episode):
    """The first step a person drove the arm, or None."""
    return next((i for i, drove in enumerate(episode.drove) if drove), None)


class Pickup:
    """The RL policy where the bench runs a policy. hover: the ACT hover the demos started from (data/policies.json).
    check: a check-in, not training: nothing sent (a person can still take over, and it's logged). neighbours(): the other tiles, as arm (x, y), asked as each
    episode starts."""

    def __init__(self, agent, link, hover, policy_id="rl", teleop=None, check=False, neighbours=lambda: (), view=None,
                 on_key=lambda key: None, deterministic=False, frozen=False):
        """view(frame, who drives) shows the wrist camera and returns a key pressed in its window or None; on_key gets it.
        deterministic: act on the policy's most likely action, not a sample (check-ins of the residual policy). frozen: keep
        the weights the agent has, taking no new ones from the learner (a residual check-in drives the weights it checked)."""
        self.agent, self.link, self.hover, self.id = agent, link, dict(hover), policy_id
        self.deterministic, self.frozen = deterministic, frozen
        self.view, self.on_key = view, on_key
        self.teleop = teleop
        self.check, self.neighbours = check, neighbours
        self.pending = None
        self.interaction_step = 0
        self.low = False              # an episode may have left the jaws down among the tiles (Ctrl-C ends it where it is)
        self.noise = None             # how it explores, if not by LeRobot's own sample (ResidualPickup's SmoothNoise)

    def run(self, arm, camera, trace_dir, abort=None, mark=None, log=print, takeover=None):
        """One episode from the hover the arm is at. Saves act_trace.npz and wrist.mp4 (at RL_FPS; the last frame is the
        lifted one) as policy.run does, and returns its kind of summary. takeover is the bench's DAgger recorder: unused."""
        trace_dir = Path(trace_dir)
        trace_dir.mkdir(parents=True, exist_ok=True)
        if not self.frozen and self.agent.load(self.link):
            log("  new weights from the learner")
        env = self.make_env(arm, camera, _Hovered(self.neighbours()), abort, log)
        self.low = True
        episode = self.pending = Episode(trace_dir.name)
        states, commands, marks, video = [], [], [], None
        camera_problem, stop_reason, info = None, "cap", {}
        start = time.time()
        log(f"RL ({self.id}) for up to {rl_env.MAX_STEPS / rl_actions.RL_FPS:.0f}s — Esc stops it"
            + self.controls() + ("; nothing is sent to the learner" if self.check else ""))

        def keep(frame):
            nonlocal video
            if video is None:
                video = cv2.VideoWriter(str(trace_dir / "wrist.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                        rl_actions.RL_FPS, (frame.shape[1], frame.shape[0]))
            video.write(frame)
            if self.view is not None:
                key = self.view(frame, self.label(env))
                if key:
                    self.on_key(key)

        if hasattr(self.view, "flush"):
            self.view.flush()                 # keys pressed in the window since the last attempt aren't this one's
        try:
            try:
                observation, _ = env.reset()
            except rl_env.CameraLost as lost:
                episode.discard, camera_problem = str(lost), _camera_problem(lost)
                episode.figures = self.figures(env)       # which arm of a comparison it was, all the same
                self.low = False              # nothing moved: still at the hover
                return self._summary(states, commands, marks, "camera", camera_problem, time.time() - start, episode)
            keep(env.frame)
            done = False
            explore = {}
            if self.noise is not None and not self.deterministic:
                self.noise.reset()            # each attempt starts at the policy's own correction
                explore = {"noise": self.noise}
            while not done:
                if mark is not None and mark.is_set():
                    mark.clear()
                    marks.append(round(len(episode.steps) / rl_actions.RL_FPS, 2))
                    log("  marked (the policy carries on)")
                action = self.agent.act(observation, deterministic=self.deterministic, **explore)
                measured = arm.measured()
                after, _, done, _, info = env.step(action)
                episode.steps.append((observation, info["executed_action"], after, info["is_intervention"]))
                episode.infos.append(info)
                episode.drove.append(bool(env.driving))
                episode.takeover_steps += bool(info["is_intervention"])
                # after the final step the arm has lifted straight up, so its command still says where the jaws closed. Where
                # a scripted squeeze shut them, the row keeps them as they were left: only a commanded close counts as one
                command = arm.commanded()
                if info.get("squeezed_from") is not None:
                    command = {**command, "gripper": info["squeezed_from"]}
                states.append([measured[j] for j in config.JOINTS])
                commands.append([command[j] for j in config.JOINTS])
                observation = after
                keep(env.frame)
        finally:
            if video is not None:
                video.release()
        self.low = False                      # every way an episode ends lifts the arm
        stop = info.get("stop_reason")
        episode.held, episode.discard = bool(info.get("held")), info.get("discard")
        episode.lifted_frame, episode.squeezed_from = env.frame, info.get("squeezed_from")
        episode.figures = self.figures(env)
        if stop == "camera":
            camera_problem = _camera_problem(episode.discard)
        stop_reason = {"closed": "done", "cap": "cap", "aborted": "aborted", "camera": "camera",
                       "pressed": "pressed", "arm": "arm"}.get(stop, "cap")      # arm: lost and got back mid-episode        # pressed: a residual takeover ended by its button
        taken = _taken(episode)
        np.savez(trace_dir / "act_trace.npz", state=np.array(states), action=np.array(commands),
                 anchor=np.array(commands[0] if commands else []),
                 joints=np.array(config.JOINTS), takeover_step=np.array(-1 if taken is None else taken))
        return self._summary(states, commands, marks, stop_reason, camera_problem, time.time() - start, episode)

    # --- what differs for the residual policy (ResidualPickup) ---

    def make_env(self, arm, camera, task, abort, log):
        return rl_env.PickupEnv(arm, camera, task, teleop=self.teleop, abort=abort, log=log)

    def controls(self):
        """The gamepad's part of the line said as an episode starts."""
        return "; A on the gamepad takes over, A again hands back" if self.teleop else ""

    def label(self, env):
        """Who drives, for the wrist window."""
        return "YOU drive: A hands back" if env.driving else "POLICY drives" + (": A takes over" if self.teleop else "")

    def figures(self, env):
        """The attempt's own figures, into its summary and the session's rl_episode event."""
        return {}

    def extra_info(self, info):
        """What a transition carries in complementary_info besides the learner's own, from its step's info."""
        return {}

    def step_reward(self, info, person):
        """A step's own reward, on top of the attempt's one at its end: none."""
        return 0.0

    def _summary(self, states, commands, marks, stop_reason, camera_problem, seconds, episode):
        """policy.run's summary, steps counted at RL_FPS. After a takeover the bench must not take the grasp for the
        policy's: takeover_step is the first step a person drove, policy_grasp_* the policy's own close before it."""
        commands, states = np.array(commands), np.array(states)

        def close(rows):
            grasp, xy = kinematics.grasp_point(commands[rows]) if len(commands[rows]) else (None, None)
            return grasp, xy, None if grasp is None else kinematics.grasp_clearance(states[rows], commands[rows])

        grasp, grasp_xy, clearance = close(slice(None))
        taken, person = _taken(episode), {}
        if taken is not None:
            _, own_xy, own_clearance = close(slice(None, taken))
            theirs = close(slice(taken, None))
            if theirs[0] is not None:
                grasp, grasp_xy, clearance = taken + theirs[0], theirs[1], theirs[2]
            person = {"takeover_step": taken, "takeover_s": round(taken / rl_actions.RL_FPS, 2),
                      "policy_grasp_xy": own_xy, "policy_grasp_clearance_m": own_clearance}
        return {**person, "steps": len(commands), "duration_s": round(seconds, 2), "stop_reason": stop_reason,
                "aborted": stop_reason == "aborted", "held_at_s": None, "slipped": False, "stall_warning": False,
                "descended": bool(len(commands)), "floored_steps": 0, "grasp_step": grasp, "grasp_xy": grasp_xy,
                "grasp_clearance_m": clearance, "marks_s": marks, "torn_frames": int(camera_problem == "torn"),
                "rl_takeover_steps": episode.takeover_steps, **episode.figures,
                **({} if episode.squeezed_from is None else {"rl_squeezed_from": episode.squeezed_from}),
                **({"camera_problem": camera_problem} if camera_problem else {})}

    def finish(self, episode, reward):
        """Give the episode its one reward and send it to the learner. Returns whether it was sent: not when it's a
        check-in, mustn't be learned from, can't be judged, or the learner has gone."""
        if self.check or episode.discard or reward.value is None or not episode.steps or not self.link.alive():
            return False
        import torch
        from lerobot.teleoperators.utils import TeleopEvents
        from lerobot.utils.transition import Transition
        last = len(episode.steps) - 1
        transitions = [Transition(
            state=self.agent.batch(observation), action=torch.from_numpy(np.asarray(action, np.float32)).unsqueeze(0),
            reward=(float(reward.value) if i == last else 0.0) + self.step_reward(info, person),
            next_state=self.agent.batch(after), done=i == last,
            truncated=False, complementary_info={"discrete_penalty": torch.tensor([0.0]),
                                                 TeleopEvents.IS_INTERVENTION.value: bool(person), **self.extra_info(info)})
            for i, ((observation, action, after, person), info) in enumerate(zip(episode.steps, episode.infos, strict=True))]
        self.interaction_step += len(transitions)
        self.link.send(transitions, {
            "Episodic reward": float(reward.value), "Interaction step": self.interaction_step,
            "Episode intervention": int(episode.takeover_steps > 0),
            "Intervention rate": episode.takeover_steps / len(episode.steps)})
        return True


def summary_line(rows):
    """One line about a run's episodes: [{"reward", "sent", "takeover_steps", "steps"}]."""
    if not rows:
        return "no episodes"
    judged = [r for r in rows if r["reward"] is not None]
    steps = sum(r["steps"] for r in rows)
    mean = f" (mean {sum(r['reward'] for r in judged) / len(judged):.2f})" if judged else ""
    return (f"{len(rows)} episodes, {sum(r['sent'] for r in rows)} sent to the learner; reward 1 on "
            f"{sum(r['reward'] == 1.0 for r in judged)} of {len(judged)} judged{mean}; a person stepped in on "
            f"{sum(r['takeover_steps'] > 0 for r in rows)} ({100 * sum(r['takeover_steps'] for r in rows) / max(steps, 1):.0f}% of steps)")


# What a step the guards cut costs the residual policy (the plan's only per-step term, proposed): a genuine "don't do that",
# small beside the attempt's reward of up to 1 over ~50 steps. A person's step costs nothing: it was theirs
CUT_COST = 0.01


def correction_text(offset, limit):
    """The correction as a person reads it in the wrist window: from behind the arm, mm and degrees, and how near the limit."""
    x, y, z, roll = offset
    near = max(abs(v) / m for v, m in zip(offset, limit))
    return (f"out {x * 1000:+.1f}mm  right {-y * 1000:+.1f}mm  up {z * 1000:+.1f}mm  roll {roll:+.0f}deg"
            f"  ({100 * near:.0f}% of the limit)")


class ResidualPickup(Pickup):
    """The residual policy where the bench runs a policy: ACT (`base`, a policy.Policy) drives every frame and the RL policy
    corrects it (mahjong/rl_residual.py). nudger: A's nudge (gamepad.Nudger), teleop: the full takeover on its own button,
    correction: "off" for ACT alone in the same wrapper (the eval's control arm). `button`: what the full takeover's button
    is called, for the lines a person reads."""

    def __init__(self, agent, link, hover, base, nudger=None, correction="on", button="B", **kwargs):
        super().__init__(agent, link, hover, **kwargs)
        self.base, self.nudger, self.correction, self.button = base, nudger, correction, button
        from .rl_residual import SmoothNoise
        self.noise = SmoothNoise()    # explores smoothly: LeRobot's fresh sample each step jerked the arm (rl_residual)

    def make_env(self, arm, camera, task, abort, log):
        from .rl_residual import ResidualEnv
        return ResidualEnv(arm, camera, task, self.base, teleop=self.teleop, nudger=self.nudger, abort=abort,
                           correction=self.correction, log=log)

    def controls(self):
        if self.correction == "off":
            return "; ACT alone, no correction" + (f"; {self.button} takes over" if self.teleop else "")
        return (("; A nudges the correction, A again hands it back" if self.nudger else "")
                + (f"; {self.button} takes over the arm, {self.button} again ends the attempt" if self.teleop else ""))

    def label(self, env):
        from .rl_residual import LIMIT
        if env.driving:
            who = f"YOU drive: shut the jaws or {self.button} to end"
        elif self.correction == "off":
            who = "ACT alone (no correction)"
        elif env.nudging:
            who = "ACT + YOUR nudge: A hands it back"
        else:
            who = "ACT + the policy's correction" + (": A nudges" if self.nudger else "")
        return who + "\n" + correction_text(env.offset, LIMIT)

    def figures(self, env):
        from .rl_residual import LIMIT
        steps = max(env.steps, 1)
        return {"rl_correction": self.correction, "rl_nudged": bool(env.nudged), "rl_took_over": bool(env.intervened), "rl_cut_steps": int(env.cut_steps),
                "rl_unreachable_frames": int(env.unreachable), "rl_cut_share": round(env.cut_steps / steps, 3),
                "rl_final_correction": [round(float(v), 4) for v in env.offset],
                "rl_final_near_limit": round(float(max(abs(env.offset) / LIMIT)), 3)}

    def extra_info(self, info):
        from .rl_residual import BEYOND      # a person's step past the limit: the learner leaves it out (bar the last)
        return {BEYOND: bool(info.get(BEYOND, False))}

    def step_reward(self, info, person):
        return -CUT_COST if info.get("cut") and not person else 0.0
