"""The scripted pick on the arm: the bench (scripts/bench.py), with a script and no policy picking up (mahjong/scripted_pick.py, Gate 2).

    python scripts/run_scripted.py --layout even-hand14-fwd --face-down --spots S6,S7,S8,S10 --trials 2      # a hand on Esc
    python scripts/run_scripted.py --sim --trials 2 --tile 8D                                                 # no hardware

It goes over the tile where the scan saw it, straight down, closes once at 1-2 mm and lifts. It never opens again: if the jaws close on nothing, or it
can't get low enough to close, it says so, lifts and waits there for the 16 s cap (Esc ends it sooner). Every other option, the keys, the
scans and the returns are bench.py's.

The session is `sessions/<time>_scripted/`: it counts as no bench result, and its grasps stay out of the hover and return models. The layout has to be
even-hand14-fwd: where the arm must go for a scanned tile was measured there. If the arm or the mat has moved since 2026-12-21, run touch_test.py first.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

from mahjong import markers  # noqa: E402
from mahjong.scripted_pick import ScriptedPick  # noqa: E402

LAYOUT = markers.ZONE_TEST_LAYOUT + markers.MOVED_SUFFIX        # where the arm is now


class ScriptedBench(bench.Bench):
    SESSION_KIND = "scripted"           # counted by nothing that reads *_bench sessions

    def __init__(self, args):
        super().__init__(args)
        self.samples_path = self.session.dir / "hover_corrections.jsonl"
        self.returns_path = self.session.dir / "return_corrections.jsonl"
        if args.sim:                    # it moves the sim arm itself: the jaws have to take hold of a tile
            self.arm.robot.grasps = True

    def load_policies(self, ids):
        return [ScriptedPick(sim=self.args.sim) for _ in ids]

    sim_policies = load_policies

    def hover_over(self, tile, perturb=(0.0, 0.0), spot=None):
        hover = super().hover_over(tile, perturb, spot)
        if hover is not None:
            self.policy.aim(tile["xy"], (self.spot_under(tile, spot) or {}).get("yaw_deg") or 0.0)
        return hover


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bench.add_arguments(p)
    p.set_defaults(policy=ScriptedPick.id)
    args = bench.check_args(p, p.parse_args(argv))
    if args.policy != ScriptedPick.id:
        p.error("--policy: this runs the script only; a policy runs with bench.py")
    if args.twin:
        p.error("--twin: its tiles lie by a map of their own, which the script doesn't aim by; sim_twin/rl/scripted.py is this pick's simulator")
    if not args.sim and args.layout != LAYOUT:
        p.error(f"--layout {LAYOUT}: where the arm goes for a scanned tile was measured there")
    return args


def main(argv=None):
    bench.main(args=parse_args(argv), make=ScriptedBench)


if __name__ == "__main__":
    main()
