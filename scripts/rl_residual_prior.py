#!/usr/bin/env python
"""Build the residual learner's starting data from the base policy's own bench attempts, and its config. No arm, no cameras,
nothing uploaded.

    python scripts/rl_residual_prior.py --name Yewy/mahjong_rl_residual_prior_v1 --dry-run     # the report only
    python scripts/rl_residual_prior.py --name Yewy/mahjong_rl_residual_prior_v1

Each face-down attempt of the base policy (default: the registry's default) at the problem spots, from every bench session
under sessions/ (or those named), becomes the steps the residual environment would have recorded with the correction at zero,
with the graded reward at its end (mahjong/rl_residual_prior.py). Writes a local LeRobot dataset, a held-out one beside it,
outputs/rl/<name>.json (the learner's config) and outputs/rl/<name>.base.json (the ACT policy the corrections will be learned
on). The report says, per spot, how ACT's attempts scored, and how often the residual's guards would have cut ACT's own
commands. Run it from the main checkout: sessions/ is per-checkout.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import (config, held_tile, policy, rl_actions, rl_obs, rl_prior, rl_residual, rl_residual_check,  # noqa: E402
                     rl_residual_prior)


def report(summary, log=print):
    log(f"\n{summary['episodes']} attempts, {summary['steps']} steps at {rl_actions.RL_FPS} Hz; "
        f"{summary['heldout']} held out for the learner's check")
    log(f"\n  {'spot':<6}{'attempts':>9}{'reward 1':>10}{'mean':>7}{'0':>5}")
    for spot, rewards in summary["by_spot"].items():
        r = np.array(rewards, float)
        if not len(r):
            log(f"  {spot:<6}{0:>9}")
            continue
        log(f"  {spot:<6}{len(r):>9}{int((r == 1).sum()):>10}{r.mean():>7.2f}{int((r == 0).sum()):>5}")
    share = summary["cut_frames"] / max(summary["frames"], 1)
    log(f"\nthe residual's guards would have cut {summary['cut_frames']} of ACT's {summary['frames']} commands "
        f"({share:.1%}) with the correction at zero")
    log("ended: " + ", ".join(f"{k} {n}" for k, n in summary["ended"].most_common()))
    log("left out: " + (", ".join(f"{why} {n}" for why, n in summary["left_out"].most_common()) or "none"))


def main(argv=None, segment=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="the local dataset to write, e.g. Yewy/mahjong_rl_residual_prior_v1")
    parser.add_argument("--policy", help="the ACT policy the corrections are learned on (default: the registry's default)")
    parser.add_argument("--sessions", nargs="+", help="bench session folders (default: every sessions/*_bench)")
    parser.add_argument("--spots", default=",".join(rl_residual_prior.SPOTS), help="comma-separated spots")
    parser.add_argument("--dry-run", action="store_true", help="the report only; write nothing")
    parser.add_argument("--device", default="cuda", help="the learner's device, in its config")
    args = parser.parse_args(argv)
    policy_id = policy.spec(args.policy)[0]
    spots = tuple(s.strip() for s in args.spots.split(",") if s.strip())
    folders = [Path(f) for f in args.sessions] if args.sessions else sorted(config.SESSIONS.glob("*_bench"))
    if not folders:
        raise SystemExit(f"no bench sessions under {config.SESSIONS}: run it from the main checkout, or name them")
    for folder in folders:
        if not (folder / "events.jsonl").exists():
            raise SystemExit(f"no events.jsonl under {folder}")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import HF_LEROBOT_HOME
    root = HF_LEROBOT_HOME / args.name
    apart = rl_prior.heldout_root(root)
    segment = segment or held_tile.band_segmenter()
    dataset = heldout = None
    if not args.dry_run:
        for folder in (root, apart):
            if folder.exists():
                raise SystemExit(f"{folder} exists: choose a new name (starting data isn't appended to)")
        rl_prior.vision_encoder()
        dataset, heldout = (LeRobotDataset.create(repo_id=f"{args.name}{suffix}", root=folder, fps=rl_actions.RL_FPS,
                                                  features=rl_residual_prior.FEATURES, robot_type="so101_follower",
                                                  use_videos=False)
                            for suffix, folder in (("", root), ("_heldout", apart)))
    print(f"{policy_id}'s face-down attempts at {', '.join(spots)}, from {len(folders)} bench sessions")
    try:
        summary = rl_residual_prior.build(folders, policy_id, segment, dataset, heldout, spots)
        if dataset is not None and summary["episodes"]:
            dataset.finalize()
        if heldout is not None and summary["heldout"]:
            heldout.finalize()
            rl_residual_check.write_spots(apart, summary["heldout_spots"])     # for the learner's check by half
        elif heldout is not None:
            shutil.rmtree(apart, ignore_errors=True)
    except BaseException:
        if dataset is not None:
            for folder in (root, apart):
                shutil.rmtree(folder, ignore_errors=True)       # half a starting set would load without complaint
        raise
    report(summary)
    if dataset is None:
        print("(dry run: nothing written)")
        return summary
    if not summary["episodes"]:
        for folder in (root, apart):
            shutil.rmtree(folder, ignore_errors=True)
        raise SystemExit("no attempt could be used: nothing written")
    name = args.name.split("/")[-1]
    out = config.REPO / "outputs" / "rl"
    rl_prior.write_config(out / f"{name}.json", rl_prior.learner_config(
        args.name, root, out / name, summary["steps"], args.device, rl_prior.VISION_REPO,
        state_range=(rl_obs.RESIDUAL_LOW, rl_obs.RESIDUAL_HIGH), actions=len(rl_obs.CORRECTION),
        job_name="mahjong_residual"))
    (out / f"{name}.base.json").write_text(json.dumps(rl_residual.base_record(policy_id), indent=2) + "\n")
    print(f"\ndataset: {root}\nheld out: {apart}\nlearner config: {out / f'{name}.json'}\nbase policy: {out / f'{name}.base.json'}")
    return summary


if __name__ == "__main__":
    main()
