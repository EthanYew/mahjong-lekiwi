"""The arm's side of HIL-SERL training: the policy that acts, the link to LeRobot's learner, and a pickup that runs one
episode of rl_env where the bench would run an ACT policy.

LeRobot's learner (python -m lerobot.rl.learner, its own process) holds the replay buffers and trains. This side sends it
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

from . import config, kinematics, rl_actions, rl_env, rl_reward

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

    def act(self, observation):
        import torch
        with torch.no_grad():
            action = self.policy.select_action(batch=self.preprocess.process_observation(self.batch(observation)))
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
            raise SystemExit(f"no learner at {self.where}: start it with python -m lerobot.rl.learner --config_path=...")
        self.parameters, self.transitions, self.interactions = Queue(), Queue(), Queue()
        self.threads = [threading.Thread(target=target, args=(cfg, queue, self.stop), daemon=True) for target, queue in
                        ((actor.receive_policy, self.parameters), (actor.send_transitions, self.transitions),
                         (actor.send_interactions, self.interactions))]
        for thread in self.threads:
            thread.start()

    def wait_for_weights(self, timeout=FIRST_WEIGHTS_S):
        end = time.time() + timeout
        while self.parameters.empty():
            if time.time() > end:
                raise SystemExit(f"the learner at {self.where} sent no weights within {timeout:.0f}s")
            time.sleep(0.2)

    def send(self, transitions, figures):
        from lerobot.rl.actor import push_transitions_to_transport_queue
        from lerobot.transport.utils import python_object_to_bytes
        if transitions:
            push_transitions_to_transport_queue(transitions=transitions, transitions_queue=self.transitions)
        self.interactions.put(python_object_to_bytes(figures))

    def close(self):
        end = time.time() + FLUSH_S
        while not (self.transitions.empty() and self.interactions.empty()) and time.time() < end:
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
        self.steps = []               # (observation, executed action, next observation, a person drove it)
        self.held = False
        self.lifted_frame = None
        self.discard = None           # why it mustn't be learned from
        self.takeover_steps = 0


class Pickup:
    """The RL policy where the bench runs a policy. hover: the ACT hover the demos started from (data/policies.json).
    check: a check-in, not training: no takeover, nothing sent. neighbours(): the other tiles, as arm (x, y), asked as each
    episode starts."""

    def __init__(self, agent, link, hover, policy_id="rl", teleop=None, check=False, neighbours=lambda: ()):
        self.agent, self.link, self.hover, self.id = agent, link, dict(hover), policy_id
        self.teleop = None if check else teleop
        self.check, self.neighbours = check, neighbours
        self.pending = None
        self.interaction_step = 0

    def run(self, arm, camera, trace_dir, abort=None, mark=None, log=print, takeover=None):
        """One episode from the hover the arm is at. Saves act_trace.npz and wrist.mp4 (at RL_FPS; the last frame is the
        lifted one) as policy.run does, and returns its kind of summary. takeover is the bench's DAgger recorder: unused."""
        trace_dir = Path(trace_dir)
        trace_dir.mkdir(parents=True, exist_ok=True)
        if self.agent.load(self.link):
            log("  new weights from the learner")
        env = rl_env.PickupEnv(arm, camera, _Hovered(self.neighbours()), teleop=self.teleop, abort=abort, log=log)
        episode = self.pending = Episode(trace_dir.name)
        states, commands, marks, video = [], [], [], None
        camera_problem, stop_reason, info = None, "cap", {}
        start = time.time()
        log(f"RL ({self.id}) for up to {rl_env.MAX_STEPS / rl_actions.RL_FPS:.0f}s — Esc stops it"
            + ("; A on the gamepad takes over, A again hands back" if self.teleop else "")
            + ("; a check-in: nothing is learned from it" if self.check else ""))

        def keep(frame):
            nonlocal video
            if video is None:
                video = cv2.VideoWriter(str(trace_dir / "wrist.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                        rl_actions.RL_FPS, (frame.shape[1], frame.shape[0]))
            video.write(frame)

        try:
            try:
                observation, _ = env.reset()
            except rl_env.CameraLost as lost:
                episode.discard, camera_problem = str(lost), "torn" if "torn" in str(lost) else "lost"
                return self._summary(states, commands, marks, "camera", camera_problem, time.time() - start, 0)
            keep(env.frame)
            done = False
            while not done:
                if mark is not None and mark.is_set():
                    mark.clear()
                    marks.append(round(len(episode.steps) / rl_actions.RL_FPS, 2))
                    log("  marked (the policy carries on)")
                action = self.agent.act(observation)
                measured = arm.measured()
                after, _, done, _, info = env.step(action)
                episode.steps.append((observation, info["executed_action"], after, info["is_intervention"]))
                episode.takeover_steps += bool(info["is_intervention"])
                command = arm.commanded()
                states.append([measured[j] for j in config.JOINTS])
                # after the final step the arm has lifted: the step's own command had the jaws as the aim has them
                commands.append([{**command, "gripper": env.aim.jaws}[j] for j in config.JOINTS] if done else
                                [command[j] for j in config.JOINTS])
                observation = after
                keep(env.frame)
        finally:
            if video is not None:
                video.release()
        stop = info.get("stop_reason")
        episode.held, episode.discard = bool(info.get("held")), info.get("discard")
        episode.lifted_frame = env.frame
        if stop == "camera":
            camera_problem = "torn" if "torn" in str(episode.discard) else "lost"
        stop_reason = {"closed": "done", "cap": "cap", "aborted": "aborted", "camera": "camera"}.get(stop, "cap")
        np.savez(trace_dir / "act_trace.npz", state=np.array(states), action=np.array(commands),
                 anchor=np.array(commands[0] if commands else []),
                 joints=np.array(config.JOINTS), takeover_step=np.array(-1))
        return self._summary(states, commands, marks, stop_reason, camera_problem, time.time() - start, episode.takeover_steps)

    def _summary(self, states, commands, marks, stop_reason, camera_problem, seconds, takeover_steps):
        commands, states = np.array(commands), np.array(states)
        grasp, grasp_xy = kinematics.grasp_point(commands) if len(commands) else (None, None)
        return {"steps": len(commands), "duration_s": round(seconds, 2), "stop_reason": stop_reason,
                "aborted": stop_reason == "aborted", "held_at_s": None, "slipped": False, "stall_warning": False,
                "descended": bool(len(commands)), "floored_steps": 0, "grasp_step": grasp, "grasp_xy": grasp_xy,
                "grasp_clearance_m": None if grasp is None else kinematics.grasp_clearance(states, commands),
                "marks_s": marks, "torn_frames": int(camera_problem == "torn"), "rl_takeover_steps": takeover_steps,
                **({"camera_problem": camera_problem} if camera_problem else {})}

    def finish(self, episode, reward):
        """Give the episode its one reward and send it to the learner. Returns whether it was sent: not when it's a
        check-in, mustn't be learned from, or can't be judged."""
        if self.check or episode.discard or reward.value is None or not episode.steps:
            return False
        import torch
        from lerobot.teleoperators.utils import TeleopEvents
        from lerobot.utils.transition import Transition
        last = len(episode.steps) - 1
        transitions = [Transition(
            state=self.agent.batch(observation), action=torch.from_numpy(np.asarray(action, np.float32)).unsqueeze(0),
            reward=float(reward.value) if i == last else 0.0, next_state=self.agent.batch(after), done=i == last,
            truncated=False, complementary_info={"discrete_penalty": torch.tensor([0.0]),
                                                 TeleopEvents.IS_INTERVENTION.value: bool(person)})
            for i, (observation, action, after, person) in enumerate(episode.steps)]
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
    return (f"{len(rows)} episodes, {sum(r['sent'] for r in rows)} sent to the learner; reward 1 on "
            f"{sum(r['reward'] == 1.0 for r in judged)} of {len(judged)} judged; a takeover in "
            f"{sum(r['takeover_steps'] > 0 for r in rows)} ({100 * sum(r['takeover_steps'] for r in rows) / max(steps, 1):.0f}% of steps)")
