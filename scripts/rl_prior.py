#!/usr/bin/env python
"""Build the RL learner's starting data from recorded demos, and the learner's config. No arm, no cameras, nothing uploaded.

    python scripts/rl_prior.py --name Yewy/mahjong_rl_prior_v4                      # every dataset v17 trained on
    python scripts/rl_prior.py --name Yewy/mahjong_rl_prior_v4 --recipe pickup_mat_cl_v13 --dry-run

Keeps the face-down demos whose grip the held-tile measure calls fine (mahjong/rl_prior.py), converted into the actions and
observations of mahjong/rl_env.py, with reward 1 at each one's end. Writes a local LeRobot dataset and outputs/rl/<name>.json,
the learner's config. The first run of the measure downloads its weights (assets/mobile_sam.pt).
"""
import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config, held_tile, recipe, rl_actions, rl_prior        # noqa: E402
from mahjong.offline_eval import excluded_episodes                          # noqa: E402
from mahjong.quality import dropped_episodes                                # noqa: E402

PRIORITY_SPOTS = ("S1", "S2", "S3", "S6", "S8", "S10")
# v17's datasets hold v13's and every later face-down recording (corrections of v13, v14 and v16, and the daytime demos):
# the starting data takes demos by their grip, not by which policy was trained on them
RECIPE = "pickup_mat_cl_v17"


def bgr(item):
    """A LeRobot frame (RGB, 0 to 1, channels first) as OpenCV has it."""
    rgb = (np.asarray(item["observation.images.wrist"]).transpose(1, 2, 0) * 255).round().astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def sources(repo):
    """(each usable episode of a recording: (episode, record, states, commands, image_of)). Held-out and dropped episodes and
    other slices are left out, as a training run leaves them out."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from mahjong.dataset import episode_log
    data, log = LeRobotDataset(repo), episode_log(repo)
    left_out = set(excluded_episodes(repo)) | set(dropped_episodes(repo))
    table = data.hf_dataset.with_format("numpy")
    states, commands = np.stack(table["observation.state_raw"]), np.stack(table["action_raw"])
    for episode in range(data.num_episodes):
        record = log.get(episode, {})
        if episode in left_out or record.get("slice", "train") != "train":
            continue
        meta = data.meta.episodes[episode]
        a, b = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
        yield episode, record, states[a:b], commands[a:b], lambda frame, a=a: bgr(data[a + frame])


def build(episodes_by_repo, dataset, segment, log=print, heldout=None):
    """Write the qualifying demos into `dataset` (None: only count them), one in rl_prior.HELDOUT_EVERY into `heldout`
    instead. episodes_by_repo: {repo: iterable of sources()}. Returns {"episodes", "frames", "heldout", "priority": {spot: n},
    "left_out": Counter}."""
    kept, frames, spots, left_out, apart = 0, 0, Counter(), Counter(), 0
    for repo, episodes in episodes_by_repo.items():
        before = kept
        for episode, record, states, commands, image_of in episodes:
            ok, why = rl_prior.face_down(record), "face up (no grip band)"
            if ok:                                       # the frame is only read for tiles that could qualify
                ok, why = rl_prior.qualifies(record, image_of(len(commands) - 1), segment)
            takeover = record.get("takeover_frame")
            steps = rl_prior.demo_steps(states, commands, takeover) if ok else None
            if ok and steps is None:
                ok, why = False, "the jaws never stay shut at its end"
            if ok and not rl_prior.reproducible(commands, takeover):
                ok, why = False, "the actions can't reproduce its close (sideways, or wrist pitch)"
            if not ok:
                left_out[why] += 1
                continue
            if rl_prior.held_out(repo, episode):
                apart += 1
                if heldout is not None:
                    rl_prior.write_episode(heldout, steps, image_of, "Pick up the mahjong tile from the mat")
                continue
            if dataset is not None:
                rl_prior.write_episode(dataset, steps, image_of, "Pick up the mahjong tile from the mat")
            kept, frames = kept + 1, frames + len(steps)
            spot = rl_prior.spot_of(record)
            if spot in PRIORITY_SPOTS:
                spots[spot] += 1
        log(f"  {repo}: {kept - before} demos")
    return {"episodes": kept, "frames": frames, "heldout": apart, "priority": {s: spots[s] for s in PRIORITY_SPOTS},
            "left_out": left_out}


def main(argv=None, segment=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="the local dataset to write, e.g. Yewy/mahjong_rl_prior_v4")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--recipe", default=RECIPE, help="the demos this registered policy trained on")
    source.add_argument("--dataset", help="one recorded dataset instead")
    parser.add_argument("--dry-run", action="store_true", help="count what would be kept; write nothing")
    parser.add_argument("--device", default="cuda", help="the learner's device, in its config")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="an image encoder trained from scratch, not the pinned pretrained ResNet-10 (as v3 had)")
    args = parser.parse_args(argv)
    if args.dataset:
        repos = [args.dataset]
    else:
        policies = recipe.registry()["policies"]
        if args.recipe not in policies:
            raise SystemExit(f"{args.recipe} isn't registered")
        repos = recipe.registered_datasets(policies[args.recipe])
        if not repos:
            raise SystemExit(f"can't tell which datasets {args.recipe} trained on: use --dataset")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import HF_LEROBOT_HOME
    root = HF_LEROBOT_HOME / args.name
    apart = rl_prior.heldout_root(root)
    segment = segment or held_tile.band_segmenter()           # before anything is written: other weights filter differently
    vision = None if args.no_pretrained else rl_prior.VISION_REPO        # resolved where the config is loaded
    dataset = heldout = None
    if not args.dry_run:
        for folder in (root, apart):
            if folder.exists():
                raise SystemExit(f"{folder} exists: choose a new name (starting data isn't appended to)")
        if vision:
            rl_prior.vision_encoder()           # downloaded and checked now, not first on the arm
        dataset, heldout = (LeRobotDataset.create(repo_id=f"{args.name}{suffix}", root=folder, fps=rl_actions.RL_FPS,
                                                  features=rl_prior.FEATURES, robot_type="so101_follower", use_videos=False)
                            for suffix, folder in (("", root), ("_heldout", apart)))
    try:
        summary = build({repo: sources(repo) for repo in repos}, dataset, segment, heldout=heldout)
        if dataset is not None and summary["episodes"]:
            dataset.finalize()
        if heldout is not None and summary["heldout"]:
            heldout.finalize()
        elif heldout is not None:               # none fell to the held-out split: no folder, so the learner says so
            shutil.rmtree(apart, ignore_errors=True)
    except BaseException:
        for folder in (root, apart):
            if dataset is not None:
                shutil.rmtree(folder, ignore_errors=True)       # half a starting set would load without complaint
        raise
    print(f"\n{summary['episodes']} demos, {summary['frames']} steps at {rl_actions.RL_FPS} Hz, idle steps left out; "
          f"{summary['heldout']} demos held out for the learner's check"
          + (" (dry run: nothing written)" if args.dry_run else ""))
    print("at the priority spots: " + ", ".join(f"{s} {n}" for s, n in summary["priority"].items()))
    print("left out: " + (", ".join(f"{why} {n}" for why, n in summary["left_out"].most_common()) or "none"))
    if dataset is None:
        return summary
    if not summary["episodes"]:
        for folder in (root, apart):
            shutil.rmtree(folder, ignore_errors=True)
        raise SystemExit("no demo qualified: nothing written")
    name = args.name.split("/")[-1]
    path = config.REPO / "outputs" / "rl" / f"{name}.json"
    rl_prior.write_config(path, rl_prior.learner_config(args.name, root, config.REPO / "outputs" / "rl" / name,
                                                        summary["frames"], args.device, vision))
    print(f"\ndataset: {root}\nheld out: {apart}\nlearner config: {path}")
    return summary


if __name__ == "__main__":
    main()
