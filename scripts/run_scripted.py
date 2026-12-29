"""The scripted pick on the arm: the bench (scripts/bench.py), with a script and no policy picking up (mahjong/scripted_pick.py, Gate 2).

    python scripts/run_scripted.py --layout even-hand14-fwd --face-down --spots S6,S7,S8,S10 --trials 2      # a hand on Esc
    python scripts/run_scripted.py --sim --trials 2 --tile 8D                                                 # no hardware

It goes over the tile where the scan saw it, straight down, closes once at 1-2 mm and lifts. It never opens again: if the jaws close on nothing, or it
can't get low enough to close, it says so, lifts and the attempt ends. Every other option, the keys, the
scans and the returns are bench.py's.

The session is `sessions/<time>_scripted/`: it counts as no bench result, and its grasps stay out of the hover and return models. The layout has to be
even-hand14-fwd: where the arm must go for a scanned tile was measured there. If the arm or the mat has moved since 2026-12-21, run touch_test.py first.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

from mahjong import drift_guard, layout, lay, markers  # noqa: E402
from mahjong.config import BACK  # noqa: E402
from mahjong.perception import is_back  # noqa: E402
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

    def parked_pictures(self):
        return lay.pictures(self.realsense) if self.args.look else super().parked_pictures()

    def hover_over(self, tile, perturb=(0.0, 0.0), spot=None):
        yaw = (self.spot_under(tile, spot) or {}).get("yaw_deg") or 0.0
        if self.args.look:          # before the arm goes over it
            back = bool(getattr(self.args, "face_down", False)) or is_back(tile)
            seen = lay.flat(tile.get("parked_pictures") or lay.pictures(self.realsense), tile["xy"], yaw, back, self.realsense.intrinsics, self.realsense.T_cam_to_base,
                            saved=bool(tile.get("saved_position") or tile.get("wrist_seen")))        # wrist_seen: the scan missed it, the wrist camera didn't
            self.session.event("lay_check", spot=(spot or {}).get("id"), tile=tile["tile_name"], layout_yaw_deg=yaw, **seen)
            if seen["read"].get("past"):
                print(f"  Left alone: {seen['read']['why']} from the layout, too far to judge. Straighten it.")
                self.session.event("attempt_skipped", reason="turned_too_far", tile=tile["tile_name"], hover_xy=list(tile["xy"]))
                return None
            if seen["turned_deg"]:
                print(f"  The tile lies turned {seen['turned_deg']:+.0f} degrees from the layout: the jaws turn with it.")
            elif "why" in seen["read"]:
                print(f"  The camera can't read how the tile lies ({seen['read']['why']}): going by the layout.")
            yaw = seen["yaw_deg"]
            if seen["xy"]:          # the scan missed it: the spot's saved place was all there was
                off = math.dist(seen["xy"], tile["xy"]) * 1000
                print(f"  The scan missed this tile; the camera check has it {off:.0f} mm from its saved place: going there.")
            tile["xy"] = tuple(seen["aim_xy"])          # in place: the return and the log go by where it was picked, too
        hover = super().hover_over(tile, perturb, spot)
        if hover is not None:
            self.policy.aim(tile["xy"], yaw)
        return hover


    def check_landing(self, held, placed, tiles, scan_n):
        """A back the scan doesn't show near its home is looked for there with the camera check first."""
        home = held["home_xy"]
        if self.args.look and held["tile_name"] == BACK and layout.nearest_tile([t for t in tiles if is_back(t)], home) is None:
            spot = self.spot_under({"xy": home}, next((s for s in self.spots if s["id"] == held["spot"]), None)) or {}
            seen = lay.flat(lay.pictures(self.realsense), home, spot.get("yaw_deg") or 0.0, True, self.realsense.intrinsics, self.realsense.T_cam_to_base, saved=True)
            self.session.event("landing_look", spot=held["spot"], tile=held["tile_name"], home_xy=list(home), **seen)
            if seen["xy"]:
                tiles = [*tiles, {"tile_name": BACK, "xy": tuple(seen["xy"]), "confidence": 0.0}]
        super().check_landing(held, placed, tiles, scan_n)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bench.add_arguments(p)
    p.add_argument("--no-look", dest="look", action="store_false",
                   help="don't read from the overhead camera how each tile is turned: go by the layout's angle")
    p.set_defaults(policy=ScriptedPick.id)
    args = bench.check_args(p, p.parse_args(argv))
    if args.policy != ScriptedPick.id:
        p.error("--policy: this runs the script only; a policy runs with bench.py")
    if args.twin:
        p.error("--twin: its tiles lie by a map of their own, which the script doesn't aim by; sim_twin/rl/scripted.py is this pick's simulator")
    if not args.sim and args.layout != LAYOUT:
        p.error(f"--layout {LAYOUT}: where the arm goes for a scanned tile was measured there")
    return args


def make_bench(args):
    """The bench, once the overhead camera is where it was. Unattended nobody can answer: it's logged and said, and the run goes on."""
    b = ScriptedBench(args)

    def ask(text):
        if args.unattended:
            print(text)
            return "g"
        return input(text)
    try:
        if drift_guard.camera_ok(b.arm, b.realsense, ask, b.session, args.sim) == "quit":
            raise SystemExit("Quit: the overhead camera has moved.")
    except BaseException:           # bench.main closes it only once it has it
        b.close()
        raise
    return b


def main(argv=None):
    bench.main(args=parse_args(argv), make=make_bench)


if __name__ == "__main__":
    main()
