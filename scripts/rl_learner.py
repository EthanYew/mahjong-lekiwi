#!/usr/bin/env python
"""Run the HIL-SERL learner: LeRobot's, which trains on what scripts/rl_train.py sends it. No arm, no cameras.

    python scripts/rl_learner.py --config outputs/rl/mahjong_rl_prior_v3.json            # new, or carries on where it stopped
    python scripts/rl_learner.py --config outputs/rl/mahjong_rl_prior_v3.json --fresh    # start over

Start it first, in a terminal of its own, and leave it running while rl_train.py comes and goes. Stop it with Ctrl-C after
rl_train.py: it saves before it quits, which can take a minute or more (a third Ctrl-C quits without saving). Run it again
and it resumes from that save, policy and buffers. While it trains it also saves every --save-minutes.

Nothing is ever deleted: a run that stopped before it saved, or one replaced with --fresh, is moved aside beside its folder
(<name>.unsaved-<time>, <name>.replaced-<time>).

LeRobot's own `python -m lerobot.rl.learner` isn't used as it stands: resumed, it starts the policy from random, and it
doesn't save when stopped (mahjong/rl_learner.py has the list).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import rl_learner                                                            # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="the learner's config (scripts/rl_prior.py writes it), the file rl_train.py takes too")
    p.add_argument("--fresh", action="store_true", help="start over, moving the saved run aside")
    p.add_argument("--save-minutes", type=float, default=rl_learner.SAVE_MINUTES, metavar="M",
                   help=f"minutes between saves while it trains, besides the one on stopping (default {rl_learner.SAVE_MINUTES:.0f})")
    args = p.parse_args(argv)
    if args.save_minutes < 0:
        p.error("--save-minutes can't be negative")
    if not Path(args.config).exists():
        p.error(f"no config at {args.config}: scripts/rl_prior.py writes one")
    return args


def main(argv=None):
    args = parse_args(argv)
    return rl_learner.main(args.config, fresh=args.fresh, save_minutes=args.save_minutes)


if __name__ == "__main__":
    sys.exit(main())
