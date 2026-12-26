"""The residual learner's starting data: ACT's own past bench attempts, as the residual environment (rl_residual.py) would
have seen and done them with the correction at zero, each scored with the graded reward (rl_reward.graded).

What it can teach: the critics (SAC's guess of how well a situation ends) see which of ACT's situations at the problem spots
end in a fine grip and which in a low or high one. What it can't: every action in it is "no correction", so it says nothing
about which corrections help. That comes from the arm, and from a person's nudges.

An attempt goes in when it is the base policy's, face down, at one of the spots, has its trace and wrist video, logged the
hover's sag, and nobody took over. The spots are where a tile lies in the hand, so attempts from before and after the arm was
moved forward (even-hand14, even-hand14-fwd) both go in (owner, 2026-12-26). One in HELDOUT_EVERY is kept apart for the learner's check (rl_residual_check.py).

How a trace becomes the environment's steps (policy.run saves act_trace.npz: per frame, the measured joints `state`, ACT's
command `action`, and `anchor`, the measured pose ACT started from; wrist.mp4's frame k is the image behind row k):
- step i is frame 3i. The environment shows, at that frame: its aim (the command last sent: frame 3i - 1's, or at the start
  the commanded hover), the jaws, the measured tip relative to the start, ACT's command for this frame (the proposal), and
  the correction (0).
- the commanded hover isn't in the trace: its tool point is the anchor's less the hover's sag, which the bench logs
  (hover_sag_xyz_m, measured minus commanded). Sessions before it was logged are left out. The roll's sag isn't logged, so the
  start's roll is the measured one: off by however far the roll servo sat from its command (likely a degree or two).
- each command goes through the residual's guards (rl_env.guarded), from the last one sent, as the environment does: the aim
  and the end follow what would have been sent; the proposal is ACT's own command.
- attempts started off the hover on purpose (bench.py --hover-perturb-mm) are left out: that's another situation.
- it ends where the environment would: ACT's jaws commanded shut for rl_env.CLOSED_STEPS, or the trace's end. Idle steps are
  kept: nothing here is copied, so "idle frames teach waiting" doesn't apply, and the critic should see ACT's pauses as they are.
"""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from . import config, held_tile, kinematics, layout, rl_actions, rl_env, rl_obs, rl_prior, rl_reward
from .rl_data import joints
from .session import read_jsonl, turned_hover

SPOTS = ("S1", "S2", "S3", "S6", "S8", "S10")        # the problem spots (owner, 2026-11-30)
# One attempt in this many is held out for the learner's check (owner, 2026-12-01). rl_prior's 1 in 10 left 5 of 83, one at
# S6-S10, too few for the check's direction by half. 1 in 3: 54 to learn from, 29 held out, 13 at S6-S10 (2026-12-01)
HELDOUT_EVERY = 3
FACE_DOWN_TILES = rl_prior.FACE_DOWN_TILES          # an attempt's `tile` for a tile lying green side up
TASK = "Pick up the mahjong tile from the mat"
REWARD_KEY, DONE_KEY = rl_prior.REWARD_KEY, rl_prior.DONE_KEY
FEATURES = {
    rl_obs.IMAGE_KEY: rl_prior.FEATURES[rl_obs.IMAGE_KEY],
    rl_obs.STATE_KEY: {"dtype": "float32", "shape": (len(rl_obs.RESIDUAL_STATE),), "names": list(rl_obs.RESIDUAL_STATE)},
    "action": {"dtype": "float32", "shape": (len(rl_obs.CORRECTION),), "names": list(rl_obs.CORRECTION)},
    REWARD_KEY: rl_prior.FEATURES[REWARD_KEY],
    DONE_KEY: rl_prior.FEATURES[DONE_KEY],
}


def start_aim(anchor, attempt):
    """The aim the environment starts from: the commanded hover (the anchor's tool point less the logged sag), the anchor's
    roll and the hover's jaw opening. None if the attempt didn't log its sag."""
    sag = attempt.get("hover_sag_xyz_m")
    if sag is None:
        return None
    hover = joints(anchor)
    jaws = attempt.get("hover_gripper", hover["gripper"])
    return rl_actions.Aim(np.asarray(kinematics.tool_point(hover), float) - np.asarray(sag, float), hover["wrist_roll"],
                          float(jaws))


def sent(commands, nearby=()):
    """(the commands the residual environment would have sent for ACT's, with the correction at zero: each through its
    guards from the last one sent; a per-frame list of whether a guard cut it). Frame 0 has no sent command before it in
    the trace (the commanded hover isn't logged), so it passes as it is and isn't counted."""
    out, cut = [joints(commands[0])], [False]
    for k in range(1, len(commands)):
        command, shortened = rl_env.guarded(joints(commands[k]), out[-1], nearby)
        out.append(command)
        cut.append(shortened)
    return out, cut


def attempt_steps(states, commands, anchor, start, nearby=()):
    """[{"frame", "state", "action", "done"}] for one trace, ending as the environment would, and how it ended ("closed" or
    "end"). states, commands: the trace's measured joints and ACT's commands, a row a frame. nearby: the neighbours."""
    start_measured, zero = joints(anchor), np.zeros(len(rl_obs.CORRECTION), np.float32)
    given, _ = sent(commands, nearby)
    aim, steps, shut = start, [], 0
    for frame in range(0, len(commands), rl_actions.STRIDE):
        proposal = rl_actions.aim_of(joints(commands[frame]))
        state = rl_obs.residual_state(aim, start, joints(states[frame]), start_measured, proposal, zero)
        steps.append({"frame": frame, "state": state, "action": zero, "done": False})
        aim = rl_actions.aim_of(given[min(frame + rl_actions.STRIDE, len(commands)) - 1])
        shut = shut + 1 if aim.jaws < config.GRIP_CLOSED_BELOW else 0
        if shut >= rl_env.CLOSED_STEPS:
            steps[-1]["done"] = True
            return steps, "closed"
    if steps:
        steps[-1]["done"] = True
    return steps, "end"


def neighbours(attempt, spot, events=()):
    """Where the other tiles were, as the arm reaches them: the hover point plus each other spot's offset from this one, in
    the layout the session logged (even-hand14-fwd is turned 2.7 degrees), else even-hand14's. An estimate (the layout's
    spacing, not that session's scan), good for counting guard cuts."""
    walked = next((e["spots"] for e in events if e["type"] == "bench_setup" and e.get("spots")), [])
    if spot not in {s["id"] for s in walked}:
        walked = layout.load(rl_prior.SPOT_LAYOUT)["spots"]
    spots = {s["id"]: np.asarray(s["xy"], float) for s in walked}
    here = np.asarray(attempt["hover_xy"], float)
    return [here + xy - spots[spot] for other, xy in spots.items() if other != spot]


def guard_cuts(commands, until, nearby):
    """How many of ACT's commands, frames 1 to `until`, the residual's guards (rl_env.guarded: the tip floor, the jaws off
    the neighbours) would have cut, each from the last one sent. With the correction at zero these are the only changes to
    ACT's commands."""
    return int(sum(sent(commands[:until + 1], nearby)[1]))


def frames(video_path, wanted):
    """{index: BGR frame} for the wanted indices of a video, read in one pass."""
    wanted, got = set(wanted), {}
    video = cv2.VideoCapture(str(video_path))
    try:
        k = 0
        while len(got) < len(wanted):
            ok, frame = video.read()
            if not ok:
                break
            if k in wanted:
                got[k] = frame
            k += 1
    finally:
        video.release()
    return got


def attempts(folder, policy_id, spots=SPOTS, why=None):
    """(attempt event, spot, its reward's inputs from the log: before, after, keys; the session's events) for each of a
    session's attempts that can go in. why: a Counter, given the reason for each one left out."""
    why = why if why is not None else Counter()
    folder = Path(folder)
    events = read_jsonl(folder / "events.jsonl")
    for attempt, before, after, keys in rl_reward.logged_attempts(events):
        if attempt.get("policy") != policy_id:
            continue
        if attempt.get("tile") not in FACE_DOWN_TILES:
            why["face up"] += 1
            continue
        spot = rl_prior.spot_of(attempt)
        if spot not in spots:
            why["another spot"] += 1
            continue
        here = folder / attempt["attempt_dir"]
        if not (here / "act_trace.npz").exists() or not (here / "wrist.mp4").exists():
            why["no trace or video"] += 1
            continue
        if attempt.get("takeover_step") is not None:
            why["a person took over"] += 1
            continue
        if any(attempt.get("hover_perturb_xy") or ()) or turned_hover(events, own=False):
            why["hover moved off on purpose"] += 1
            continue
        if attempt.get("hover_sag_xyz_m") is None:
            why["no hover sag logged (before it was)"] += 1
            continue
        yield attempt, spot, before, after, keys, events


def episode(folder, attempt, before, after, keys, events, segment, spot):
    """One attempt as the environment's steps: {"steps", "ended", "reward" (rl_reward.Reward), "edge", "images", "cuts",
    "spot"}, or a str saying why it can't be used."""
    here = Path(folder) / attempt["attempt_dir"]
    trace = np.load(here / "act_trace.npz")
    states, commands, anchor = trace["state"], trace["action"], trace["anchor"]
    # traces before 2026-11-12 don't say; the attempt's own log does (attempts() checked it)
    if "takeover_step" in trace.files and int(trace["takeover_step"]) >= 0:
        return "a person took over"
    if len(commands) < rl_actions.STRIDE:
        return "too short"
    start, nearby = start_aim(anchor, attempt), neighbours(attempt, spot, events)
    steps, ended = attempt_steps(states, commands, anchor, start, nearby)
    lifted = held_tile.last_frame(here)
    edge = held_tile.far_edge(lifted, segment) if lifted is not None and attempt.get("success") else None
    reward = rl_reward.logged_graded(attempt, before, after, keys, edge, events)
    if reward.value is None:
        return "not judged: " + "; ".join(reward.reasons)
    images = frames(here / "wrist.mp4", [s["frame"] for s in steps])
    if len(images) < len(steps):
        return "the video is shorter than the trace"
    return {"steps": steps, "ended": ended, "reward": reward, "edge": edge, "images": images, "spot": spot,
            "cuts": guard_cuts(commands, steps[-1]["frame"] + rl_actions.STRIDE - 1, nearby),
            "frames": min(steps[-1]["frame"] + rl_actions.STRIDE, len(commands)) - 1}       # frame 0 isn't checked


def write_episode(dataset, made):
    """Add one episode (episode()'s) to a LeRobot dataset, its reward on the last step."""
    for step in made["steps"]:
        picture = (rl_obs.image(made["images"][step["frame"]]).transpose(1, 2, 0) * 255).round().astype("uint8")
        reward = float(made["reward"].value) if step["done"] else 0.0
        dataset.add_frame({rl_obs.IMAGE_KEY: picture, rl_obs.STATE_KEY: step["state"], "action": step["action"],
                           REWARD_KEY: np.array([reward], np.float32), DONE_KEY: np.array([step["done"]]), "task": TASK})
    dataset.save_episode()


def build(folders, policy_id, segment, dataset=None, heldout=None, spots=SPOTS, log=print):
    """Every usable attempt of the sessions in `folders` into `dataset`, one in HELDOUT_EVERY into `heldout`
    (None: only count). Returns a summary: {"episodes", "heldout", "steps", "by_spot": {spot: [rewards]}, "left_out":
    Counter, "cut_frames", "frames", "ended": Counter, "heldout_spots": the held-out attempts' spots, in the order written
    (the learner's check needs them: rl_residual_check.write_spots)}."""
    left_out, by_spot, ended, heldout_spots = Counter(), {s: [] for s in spots}, Counter(), []
    kept = apart = steps = cut_frames = frame_count = 0
    for folder in folders:
        folder = Path(folder)
        for attempt, spot, before, after, keys, events in attempts(folder, policy_id, spots, left_out):
            made = episode(folder, attempt, before, after, keys, events, segment, spot)
            if isinstance(made, str):
                left_out[made.split(":")[0]] += 1
                continue
            by_spot[spot].append(made["reward"].value)
            ended[made["ended"]] += 1
            cut_frames, frame_count = cut_frames + made["cuts"], frame_count + made["frames"]
            if rl_prior.held_out(folder.name, attempt["attempt_dir"], HELDOUT_EVERY):
                apart += 1
                heldout_spots.append(spot)
                if heldout is not None:
                    write_episode(heldout, made)
                continue
            kept, steps = kept + 1, steps + len(made["steps"])
            if dataset is not None:
                write_episode(dataset, made)
        log(f"  {folder.name}: {kept + apart} so far")
    return {"episodes": kept, "heldout": apart, "steps": steps, "by_spot": by_spot, "left_out": left_out,
            "cut_frames": cut_frames, "frames": frame_count, "ended": ended, "heldout_spots": heldout_spots}
