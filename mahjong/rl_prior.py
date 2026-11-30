"""The RL learner's starting data: demos whose grip passes the reward, as the environment would have seen and done them, in
the dataset format LeRobot's learner loads as its offline buffer, and the learner's config beside it.

A demo qualifies when the held-tile measure calls the grip in its last frame fine (face down only: face up has no band) and
the actions can reproduce its close: inside the actions' box around its hover and holding the hover's wrist pitch, within
CLOSE_TIP_MM and CLOSE_ANGLE_DEG (the box leaves out tiles lying sideways, a quarter turn of the wrist). It
carries reward 1 at its end; no scans say whether it bumped a neighbour, so it is taken that the person driving didn't. Each
episode runs as one in rl_env would: from the hover (the first frame; a DAgger episode from the takeover, still measured from
the hover) until the jaws have been shut for rl_env.CLOSED_STEPS, with the same bounds, observations and actions.
"""
import json

import numpy as np

from . import config, held_tile, kinematics, layout, rl_actions, rl_env, rl_obs
from .dataset import takeover_frame
from .rl_data import joints

CLOSE_TIP_MM, CLOSE_ANGLE_DEG = 3.0, 5.0
SPOT_LAYOUT, SPOT_RADIUS_M = "even-hand14", 0.027           # half the 50mm between spots, and a little

REWARD_KEY, DONE_KEY = "next.reward", "next.done"
FACE_DOWN_TILES = ("back", "face_down", "wall")           # a recording's tile_name for a tile lying green side up
FEATURES = {
    rl_obs.IMAGE_KEY: {"dtype": "image", "shape": (rl_obs.IMAGE_SIZE, rl_obs.IMAGE_SIZE, 3), "names": ["height", "width", "channels"]},
    rl_obs.STATE_KEY: {"dtype": "float32", "shape": (len(rl_obs.STATE),), "names": list(rl_obs.STATE)},
    "action": {"dtype": "float32", "shape": (len(rl_actions.ACTION),), "names": list(rl_actions.ACTION)},
    REWARD_KEY: {"dtype": "float32", "shape": (1,), "names": None},
    DONE_KEY: {"dtype": "bool", "shape": (1,), "names": None},
}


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
    aim = rl_actions.aim_of(joints(commands[frame]))
    steps, shut = [], 0
    while frame + rl_actions.STRIDE < len(commands):
        goal = rl_actions.aim_of(joints(commands[frame + rl_actions.STRIDE]))
        action, _ = rl_actions.action_to(aim, goal)
        after = rl_actions.apply(aim, action, bounds)
        executed, _ = rl_actions.action_to(aim, after)       # what the bounds let through
        steps.append({"frame": frame, "state": rl_obs.state(aim, start, joints(states[frame]), start_measured),
                      "action": executed, "done": False})
        aim, frame = after, frame + rl_actions.STRIDE
        shut = shut + 1 if aim.jaws < config.GRIP_CLOSED_BELOW else 0
        if shut >= rl_env.CLOSED_STEPS:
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


def learner_config(repo_id, root, output_dir, frames, device="cuda"):
    """LeRobot's learner config (scripts/rl_learner.py runs it, from this as JSON) for the starting data at `root`."""
    image = {"type": "VISUAL", "shape": [3, rl_obs.IMAGE_SIZE, rl_obs.IMAGE_SIZE]}
    state = {"type": "STATE", "shape": [len(rl_obs.STATE)]}
    action = {"type": "ACTION", "shape": [len(rl_actions.ACTION)]}
    keys = (rl_obs.IMAGE_KEY, rl_obs.STATE_KEY, "action")
    return {
        "job_name": "mahjong_hil_serl", "output_dir": str(output_dir), "batch_size": 256,
        "env": {"type": "gym_manipulator", "task": "mahjong_pickup", "fps": rl_actions.RL_FPS,
                "features": dict(zip(keys, (image, state, action))), "features_map": {k: k for k in keys}},
        "policy": {
            "type": "gaussian_actor", "device": device, "storage_device": "cpu", "push_to_hub": False,
            # a small encoder trained here; LeRobot's pretrained "lerobot/resnet10" needs the transformers package
            "vision_encoder_name": None, "freeze_vision_encoder": False, "num_discrete_actions": None,
            "input_features": {rl_obs.IMAGE_KEY: image, rl_obs.STATE_KEY: state},
            "output_features": {"action": action},
            "dataset_stats": {
                rl_obs.IMAGE_KEY: {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                rl_obs.STATE_KEY: {"min": [float(v) for v in rl_obs.STATE_LOW], "max": [float(v) for v in rl_obs.STATE_HIGH]},
                "action": {"min": [-1.0] * len(rl_actions.ACTION), "max": [1.0] * len(rl_actions.ACTION)}},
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
