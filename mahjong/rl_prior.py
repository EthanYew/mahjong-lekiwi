"""The RL learner's starting data: demos whose grip passes the reward, as the environment would have seen and done them, in
the dataset format LeRobot's learner loads as its offline buffer, and the learner's config beside it.

A demo qualifies when the held-tile measure calls the grip in its last frame fine (face down only: face up has no band) and
the actions can reproduce its close: inside the actions' box around its hover and holding the hover's wrist pitch, within
CLOSE_TIP_MM and CLOSE_ANGLE_DEG (the box leaves out tiles lying sideways, a quarter turn of the wrist). It
carries reward 1 at its end; no scans say whether it bumped a neighbour, so it is taken that the person driving didn't. Each
episode runs as one in rl_env would: from the hover (the first frame; a DAgger episode from the takeover, still measured from
the hover) until the jaws have been shut for rl_env.CLOSED_STEPS, with the same bounds, observations and actions.

Idle steps are left out, by the rule the ACT datasets use (dataset.idle_mask: nothing commanded moves within a quarter of a
second either side). A policy has no clock: still steps all look alike, and they teach waiting. In the first starting data
(mahjong_rl_prior_v3) 69% of steps moved under 0.3mm, the demos took a median 4s to come down 10mm, and the policy warmed
on them hovered and drifted above the tile on the arm (20261130_205331_rl).

One demo in HELDOUT_EVERY is kept out of training, in a dataset of its own: what the learner's check (rl_warmup) is scored
on, demos the policy never saw.

The image: LeRobot's pretrained ResNet-10 (VISION_REPO), not an encoder trained from scratch on these demos. It loads with
trust_remote_code, which runs the model page's own Python: pinned to the revision whose code was read (2026-11-30: a plain
network definition, no file, network or system access) and checked by hash before it's used.
"""
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

from . import config, held_tile, kinematics, layout, rl_actions, rl_env, rl_obs
from .dataset import idle_mask, takeover_frame
from .rl_data import joints

CLOSE_TIP_MM, CLOSE_ANGLE_DEG = 3.0, 5.0
SPOT_LAYOUT, SPOT_RADIUS_M = "even-hand14", 0.027           # half the 50mm between spots, and a little

HELDOUT_EVERY = 10
VISION_REPO = "lerobot/resnet10"
VISION_REVISION = "60e4365989619db6365ba92b1169d5dcc143d165"
VISION_CODE_SHA256 = {"configuration_resnet.py": "6590949ca95821281a965fdb3a8ed9db1cf202660c13b6f55d05bd382dbd1c9f",
                      "modeling_resnet.py": "825500c748e73fbdfc7136a35397c556e7db47213fcde874725ea2ed915095d2"}

REWARD_KEY, DONE_KEY = "next.reward", "next.done"
FACE_DOWN_TILES = ("back", "face_down", "wall")           # a recording's tile_name for a tile lying green side up
FEATURES = {
    rl_obs.IMAGE_KEY: {"dtype": "image", "shape": (rl_obs.IMAGE_SIZE, rl_obs.IMAGE_SIZE, 3), "names": ["height", "width", "channels"]},
    rl_obs.STATE_KEY: {"dtype": "float32", "shape": (len(rl_obs.STATE),), "names": list(rl_obs.STATE)},
    "action": {"dtype": "float32", "shape": (len(rl_actions.ACTION),), "names": list(rl_actions.ACTION)},
    REWARD_KEY: {"dtype": "float32", "shape": (1,), "names": None},
    DONE_KEY: {"dtype": "bool", "shape": (1,), "names": None},
}


def vision_encoder():
    """The pinned image model's local folder (downloaded the first time), its code checked against what was read."""
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download(VISION_REPO, revision=VISION_REVISION))
    for name, digest in VISION_CODE_SHA256.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{folder / name} isn't the code that was read (mahjong/rl_prior.py): not running it")
    return str(folder)


def resolve_vision(name):
    """A config's vision_encoder_name as the policy is built from it: the pinned image model's folder on this machine,
    hash-checked (vision_encoder()), for its repo id or for the folder a config built on any machine names. None stays None
    (an encoder trained from scratch). Anything else is refused: LeRobot would run its code unread."""
    if not name:
        return name
    if name == VISION_REPO or "models--lerobot--resnet10" in str(name):
        return vision_encoder()
    raise SystemExit(f"image model {name!r} isn't the pinned one (mahjong/rl_prior.py): not running its code")


def held_out(repo, episode, every=HELDOUT_EVERY):
    """Whether a demo is kept out of training for the check, one in `every`: the same answer every time it's built."""
    return zlib.crc32(f"{repo}:{episode}".encode()) % every == 0


def heldout_root(root):
    return Path(root).with_name(Path(root).name + "_heldout")


def face_down(record):
    return record.get("tile_name") in FACE_DOWN_TILES or bool(record.get("face_down"))


def spot_of(record, spots=None):
    """The even-hand14 spot a demo picked from: the one it was recorded at, or the nearest to its detection, or None."""
    spots = spots or {s["id"]: s["xy"] for s in layout.load(SPOT_LAYOUT)["spots"]}
    if record.get("spot") in spots:
        return record["spot"]
    if not record.get("detection_xy"):
        return None
    near = min(spots, key=lambda k: np.hypot(*np.subtract(spots[k], record["detection_xy"])))
    return near if np.hypot(*np.subtract(spots[near], record["detection_xy"])) < SPOT_RADIUS_M else None


def reproducible(commands, takeover=None):
    """Whether the actions can bring the jaws to where the demo shut them: inside the box around its hover, with the wrist
    pitched as it was there."""
    start = takeover or 0
    shut = kinematics.grasp_frame(commands[start:])
    if shut is None:
        return False
    hover, closed = joints(commands[0]), joints(commands[start + shut])
    bounds, aim = rl_actions.Bounds.around(rl_actions.aim_of(hover)), rl_actions.aim_of(closed)
    if np.max(np.maximum(bounds.low - aim.target, aim.target - bounds.high)) * 1000 > CLOSE_TIP_MM \
            or max(bounds.roll[0] - aim.roll, aim.roll - bounds.roll[1]) > CLOSE_ANGLE_DEG:
        return False
    q = rl_actions.solve(kinematics.tool_point(closed), rl_actions.pitch_of(hover), closed["wrist_roll"], closed)
    if q is None:
        return False
    tip = np.linalg.norm(kinematics.pincer_tip(q) - kinematics.pincer_tip(closed)) * 1000
    turn = kinematics.forward(q)[1].T @ kinematics.forward(closed)[1]
    angle = np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1.0, 1.0)))
    return bool(tip <= CLOSE_TIP_MM and angle <= CLOSE_ANGLE_DEG)


def demo_steps(states, commands, takeover=None):
    """[{"frame": index into the episode, "state", "action", "done"}] for one demo, or None if its jaws never stay shut long
    enough to end an episode. states, commands: the episode's measured and commanded joints, all frames from the hover."""
    start = rl_actions.aim_of(joints(commands[0]))
    start_measured = joints(states[0])
    bounds = rl_actions.Bounds.around(start)
    frame = takeover or 0
    idle = np.zeros(len(commands), bool)
    idle[frame:] = idle_mask(np.asarray(commands[frame:]))
    aim = rl_actions.aim_of(joints(commands[frame]))
    steps, shut = [], 0
    while frame + rl_actions.STRIDE < len(commands):
        goal = rl_actions.aim_of(joints(commands[frame + rl_actions.STRIDE]))
        action, _ = rl_actions.action_to(aim, goal)
        after = rl_actions.apply(aim, action, bounds)
        executed, _ = rl_actions.action_to(aim, after)       # what the bounds let through
        step = {"frame": frame, "state": rl_obs.state(aim, start, joints(states[frame]), start_measured),
                "action": executed, "done": False}
        if not idle[frame]:
            steps.append(step)
        aim, frame = after, frame + rl_actions.STRIDE
        shut = shut + 1 if aim.jaws < config.GRIP_CLOSED_BELOW else 0
        if shut >= rl_env.CLOSED_STEPS:
            if not steps or steps[-1] is not step:               # the closing step was idle: it still ends the episode
                steps.append(step)
            steps[-1]["done"] = True
            return steps
    return None


def qualifies(record, last_frame, segment):
    """(whether a demo goes into the starting data, why not)."""
    dagger, takeover = takeover_frame(record)
    if dagger and takeover is None:
        return False, "nobody took over"
    if not face_down(record):
        return False, "face up (no grip band)"
    grip = held_tile.judge(held_tile.far_edge(last_frame, segment))
    if grip != held_tile.FINE:
        return False, "grip not measured" if grip is None else f"gripped {grip}"
    return True, None


def write_episode(dataset, steps, image_of, task):
    """Add one demo to the dataset. image_of(frame index) -> the wrist frame, BGR."""
    for step in steps:
        picture = (rl_obs.image(image_of(step["frame"])).transpose(1, 2, 0) * 255).round().astype("uint8")
        dataset.add_frame({rl_obs.IMAGE_KEY: picture, rl_obs.STATE_KEY: step["state"], "action": step["action"],
                           REWARD_KEY: np.array([1.0 if step["done"] else 0.0], np.float32),
                           DONE_KEY: np.array([step["done"]]), "task": task})
    dataset.save_episode()


def learner_config(repo_id, root, output_dir, frames, device="cuda", vision=None, state_range=None, actions=None,
                   job_name="mahjong_hil_serl"):
    """LeRobot's learner config (scripts/rl_learner.py runs it, from this as JSON) for the starting data at `root`. vision:
    the image model's folder (vision_encoder()), or None for an encoder trained from scratch. state_range: (low, high) the
    observation's state is normalised over, and actions: how many actions (default: the policy that drives, rl_obs.STATE and
    rl_actions.ACTION; the residual's are rl_obs.RESIDUAL_LOW / _HIGH and its 4 corrections)."""
    low, high = state_range or (rl_obs.STATE_LOW, rl_obs.STATE_HIGH)
    actions = actions or len(rl_actions.ACTION)
    image = {"type": "VISUAL", "shape": [3, rl_obs.IMAGE_SIZE, rl_obs.IMAGE_SIZE]}
    state = {"type": "STATE", "shape": [len(low)]}
    action = {"type": "ACTION", "shape": [actions]}
    keys = (rl_obs.IMAGE_KEY, rl_obs.STATE_KEY, "action")
    return {
        "job_name": job_name, "output_dir": str(output_dir), "batch_size": 256,
        "env": {"type": "gym_manipulator", "task": "mahjong_pickup", "fps": rl_actions.RL_FPS,
                "features": dict(zip(keys, (image, state, action))), "features_map": {k: k for k in keys}},
        "policy": {
            "type": "gaussian_actor", "device": device, "storage_device": "cpu", "push_to_hub": False,
            # the pinned pretrained ResNet-10, frozen as LeRobot's HIL-SERL runs it; None: a small one trained here
            "vision_encoder_name": vision, "freeze_vision_encoder": vision is not None, "num_discrete_actions": None,
            "input_features": {rl_obs.IMAGE_KEY: image, rl_obs.STATE_KEY: state},
            "output_features": {"action": action},
            "dataset_stats": {
                rl_obs.IMAGE_KEY: {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                rl_obs.STATE_KEY: {"min": [float(v) for v in low], "max": [float(v) for v in high]},
                "action": {"min": [-1.0] * actions, "max": [1.0] * actions}},
            "offline_buffer_capacity": max(100000, frames), "online_buffer_capacity": 100000,
            # and fresher weights than its default 4s
            "actor_learner_config": {"policy_parameters_push_frequency": 2}},
        # LeRobot's guide: temperature 0.01 to start (its default 1.0 "can make human interventions ineffective")
        "algorithm": {"type": "sac", "temperature_init": 0.01},
        "dataset": {"repo_id": repo_id, "root": str(root)},
    }


def write_config(path, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2) + "\n")
