#!/usr/bin/env python
"""How well recorded demos convert into the RL policy's actions (mahjong/rl_actions.py), and what holding the wrist's pitch
(and, for comparison, its roll) costs as the jaws close. Reads the local datasets; no arm, no cameras, nothing written.

    python scripts/rl_data_report.py --recipe pickup_mat_cl_v13
    python scripts/rl_data_report.py --dataset Yewy/mahjong_facedown_dagger_v11
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import recipe, rl_actions, rl_data          # noqa: E402

# (name, pitch free, roll free). The policy's actions (rl_actions.ACTION) are "+ roll": the others show what each part buys
OPTIONS = (("x, y, z", False, False), ("+ pitch", True, False), ("+ roll (used)", False, True), ("+ pitch and roll", True, True))


def repos_of(args):
    if args.dataset:
        return [args.dataset]
    policies = recipe.registry()["policies"]
    if args.recipe not in policies:
        raise SystemExit(f"{args.recipe} isn't registered")
    repos = recipe.registered_datasets(policies[args.recipe])
    if not repos:
        raise SystemExit(f"can't tell which datasets {args.recipe} trained on: use --dataset")
    return repos


def report(episodes, log=print):
    """episodes: [commands]. Prints the conversion and wrist tables."""
    if not episodes:
        raise SystemExit("no episodes that close the jaws")
    stats = [rl_data.episode_stats(c) for c in episodes]
    column = lambda key: np.array([s[key] for s in stats])
    steps, clipped = int(column("steps").sum()), int(column("clipped").sum())
    log(f"{len(episodes)} episodes, {steps} steps at {rl_actions.RL_FPS} Hz; one step is up to "
        f"{rl_actions.STEP_M * 1000:.0f}mm along each axis, {rl_actions.ROLL_STEP_DEG:.0f} deg of wrist roll and "
        f"{rl_actions.GRIP_STEP:.0f} of jaw opening")
    log(f"steps cut to the limit: {clipped} ({100 * clipped / max(steps, 1):.1f}%); where a replay ends, off the demo: "
        f"median {np.median(column('end_drift_mm')):.1f}mm, 95th percentile {np.percentile(column('end_drift_mm'), 95):.1f}mm")
    log(f"jaws narrowed for over 0.5s before closing: {100 * np.mean(column('narrowing_s') > 0.5):.0f}% of episodes "
        "(an open / shut gripper action would lose it)")
    for key, name in (("pitch_change_deg", "pitch"), ("roll_change_deg", "roll")):
        v = column(key)
        log(f"wrist {name} change before the close, deg: median {np.median(v):.1f}, 90th percentile {np.percentile(v, 90):.1f}, "
            f"largest {v.max():.0f}")
    log(f"\nat the close, the replayed jaws against the demo's, by what the action holds\n{'action':<18}{'tip mm':>16}"
        f"{'angle deg':>16}{'within 3mm and 5deg':>22}{'unsolved':>10}")
    for name, free_pitch, free_roll in OPTIONS:
        losses = [rl_data.close_loss(c, free_pitch, free_roll) for c in episodes]
        solved = np.array([x for x in losses if x is not None])
        if not len(solved):
            log(f"{name:<18}{'-':>16}{'-':>16}{'-':>22}{len(losses):>10}")
            continue
        within = 100 * np.mean((solved[:, 0] <= 3) & (solved[:, 1] <= 5))
        pair = lambda v: f"{np.median(v):.1f} / {np.percentile(v, 90):.1f}"
        log(f"{name:<18}{pair(solved[:, 0]):>16}{pair(solved[:, 1]):>16}{f'{within:.0f}%':>22}{len(losses) - len(solved):>10}")
    log("tip and angle: median / 90th percentile")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--recipe", default="pickup_mat_cl_v13", help="every dataset this registered policy trained on")
    source.add_argument("--dataset", help="one recorded dataset instead")
    args = parser.parse_args(argv)
    episodes = []
    for repo in repos_of(args):
        found = rl_data.training_commands(repo)
        print(f"  {repo}: {len(found)} episodes")
        episodes += [commands for _, commands in found]
    report(episodes)


if __name__ == "__main__":
    main()
