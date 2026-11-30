"""Recorded demos as RL actions (mahjong/rl_actions.py), and what the conversion loses.

A demo is converted from its first frame (a DAgger episode: from the takeover, the frames the person drove) at RL_FPS: each
action chases the recorded tool point from where the replayed one has got to, so a move too big for one step is caught up
on the next instead of being lost.
"""
import numpy as np

from . import config, kinematics, rl_actions
from .dataset import takeover_frame
from .offline_eval import excluded_episodes
from .quality import dropped_episodes, load_episodes

NARROWED_BY = 2.0          # jaws this much under their start, before closing: the person is narrowing them


def joints(row):
    return {j: float(v) for j, v in zip(config.JOINTS, row)}


def training_commands(repo):
    """[(episode, commanded joints from the first frame the person drove)] a new training would use: no held-out or
    dropped episodes, no DAgger episode nobody took over, and only those that close the jaws."""
    episodes, _ = load_episodes(repo)
    left_out = set(excluded_episodes(repo)) | set(dropped_episodes(repo))
    out = []
    for episode, (commands, record) in sorted(episodes.items()):
        dagger, takeover = takeover_frame(record)
        if episode in left_out or record.get("slice", "train") != "train" or (dagger and takeover is None):
            continue
        commands = commands[takeover or 0:]
        if kinematics.grasp_frame(commands) is not None:
            out.append((episode, commands))
    return out


def convert(commands):
    """(actions, replayed tool-point targets, replayed jaw openings, steps cut to one unit) for a demo's commands. targets
    and openings have one more row than actions: the start, then after each action."""
    samples = commands[::rl_actions.STRIDE]
    target, gripper = kinematics.tool_point(joints(samples[0])), float(samples[0][config.GRIPPER])
    actions, targets, grippers, clipped = [], [target], [gripper], 0
    for row in samples[1:]:
        q = joints(row)
        raw = np.array([*(kinematics.tool_point(q) - target) / rl_actions.STEP_M,
                        (q["gripper"] - gripper) / rl_actions.GRIP_STEP])
        action = np.clip(raw, -1.0, 1.0).astype(np.float32)
        clipped += bool((np.abs(raw) > 1.0 + 1e-6).any())
        target, gripper = rl_actions.apply(target, gripper, action)
        actions.append(action)
        targets.append(target)
        grippers.append(gripper)
    return np.array(actions).reshape(-1, 4), np.array(targets), np.array(grippers), clipped


def close_loss(commands, free_pitch=False, free_roll=False):
    """How far a replay's jaws are from the demo's as they close, holding the wrist's pitch and roll at the start's unless
    freed: (pincer tip mm, jaw angle deg), or None if the pose can't be solved."""
    close = kinematics.grasp_frame(commands)
    start, closed = joints(commands[0]), joints(commands[close])
    q = rl_actions.solve(kinematics.tool_point(closed), rl_actions.pitch_of(closed if free_pitch else start),
                         (closed if free_roll else start)["wrist_roll"], start)
    if q is None:
        return None
    tip = float(np.linalg.norm(kinematics.pincer_tip(q) - kinematics.pincer_tip(closed))) * 1000
    turn = kinematics.forward(q)[1].T @ kinematics.forward(closed)[1]
    return tip, float(np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1.0, 1.0))))


def episode_stats(commands):
    """What one demo asks of the action space, up to a second past its close."""
    close = kinematics.grasp_frame(commands)
    commands = commands[:close + config.FPS + 1]
    actions, targets, _, clipped = convert(commands)
    to_close = commands[:close + 1]
    pitch = np.array([rl_actions.pitch_of(joints(r)) for r in to_close])
    roll = to_close[:, config.JOINTS.index("wrist_roll")]
    jaws = to_close[:, config.GRIPPER]
    narrowed = (jaws < jaws[0] - NARROWED_BY) & (jaws >= config.GRIP_CLOSED_BELOW)
    end = len(actions) * rl_actions.STRIDE
    drift = float(np.linalg.norm(targets[-1] - kinematics.tool_point(joints(commands[end])))) * 1000
    return {"steps": len(actions), "clipped": clipped, "end_drift_mm": drift,
            "pitch_change_deg": float(np.abs(pitch - pitch[0]).max()), "roll_change_deg": float(np.abs(roll - roll[0]).max()),
            "narrowing_s": float(narrowed.sum()) / config.FPS}
