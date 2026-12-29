"""The scripted pick on the arm: the bench (scripts/bench.py), with a script and no policy picking up (mahjong/scripted_pick.py, Gate 2).

    python scripts/run_scripted.py --layout even-hand14-fwd --face-down --spots S6,S7,S8,S10 --trials 2      # a hand on Esc
    python scripts/run_scripted.py --face-down --trials 2                                                     # tiles laid anywhere, turned any way
    python scripts/run_scripted.py --sim --trials 2 --tile 8D                                                 # no hardware

`bench.py --policy scripted_pick` is the same run; `bench.py --policy scripted_pick,<id>` pairs it with a policy.

It goes over the tile where the scan saw it, straight down, closes once at 1-2 mm and lifts. It never opens again: if the jaws close on nothing, or it
can't get low enough to close, it says so, lifts and the attempt ends. Every other option, the keys, the
scans and the returns are bench.py's.

The session is `sessions/<time>_scripted/`: it counts as no bench result, and its grasps stay out of the hover and return models. A layout has to be
even-hand14-fwd: where the arm must go for a scanned tile was measured there. With no --layout the scan finds the tiles, wherever they lie, and each is a
spot of its own (T1, T2 ...) until it's moved: found again at every `trials`, `pickup` and `hover` of the menu. If the arm or the mat has moved since 2026-12-21, run touch_test.py first.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from mahjong import config, drift_guard, layout, lay, return_place  # noqa: E402
from mahjong.config import BACK  # noqa: E402
from mahjong.perception import drain_stdin, is_back  # noqa: E402
from mahjong.scripted_pick import ScriptedPick  # noqa: E402
from mahjong.sim import SimPolicy  # noqa: E402

LAYOUT = bench.SCRIPT_LAYOUT        # where the arm is now


NAME_LOOKS = 3                  # scans for --tile's name before a person is asked
TURN_BACK_DEG = 82.0            # a tile looks the same turned round: past this the jaws take it the other way about, where the wrist has more roll left


def outside_m(xy):
    """How far outside the area of LAYOUT's spots a place lies (0 inside): the arm's map was measured there, and is only carried on past it."""
    hull = cv2.convexHull(np.array([s["xy"] for s in layout.load(LAYOUT)["spots"]], np.float32) * 1000)
    return max(0.0, -cv2.pointPolygonTest(hull, (float(xy[0] * 1000), float(xy[1] * 1000)), True)) / 1000


class Scripted:
    """What a bench needs for the scripted pick to be one of its policies, over any of them (bench.Bench, play.py's, run_student.py's): the script is told
    where each tile lies and how, and a session's grasps stay in its folder. Another policy in the same session is driven as ever."""
    finds_spots = True          # with no --layout, the tiles the scan sees are the spots (play.py has its slots)
    found = 0                   # how many it has named so far
    only = None                 # trials of this name's tiles alone (--tile)

    def __init__(self, *args):
        super().__init__(*args)
        args = self.args
        self.samples_path = self.session.dir / "hover_corrections.jsonl"
        self.returns_path = self.session.dir / "return_corrections.jsonl"
        if args.sim:                    # it moves the sim arm itself: the jaws have to take hold of a tile
            self.arm.robot.grasps = True

    def load_policies(self, ids):
        return [ScriptedPick(sim=self.args.sim) if i == ScriptedPick.id else super(Scripted, self).load_policies([i])[0] for i in ids]

    def sim_policies(self, ids):
        return [ScriptedPick(sim=True) if i == ScriptedPick.id else super(Scripted, self).sim_policies([i])[0] for i in ids]

    # --- no --layout: tiles anywhere ---

    @property
    def anywhere(self):
        return self.finds_spots and not self.args.layout

    def find_spots(self):
        """Every tile a scan sees is a spot, named T1, T2 ... from the left; one that hasn't moved since the last look keeps its name. False if there are none."""
        while True:
            if not self.arm.is_at_rest():
                self.arm.rest()
            tiles = self.scan("find_spots", look=False)
            if tiles or self.args.unattended:
                break
            drain_stdin()
            if input("  No tiles seen. Put them anywhere the arm reaches, then Enter to look again (s = stop): ").strip().lower() == "s":
                break
        pictures, spots = lay.pictures(self.realsense) if self.args.look else None, []
        for tile in sorted(tiles, key=lambda t: -t["xy"][1]):
            old = next((s for s in self.spots or [] if math.dist(s["xy"], tile["xy"]) <= config.TILE_MERGE_RADIUS_M / 2), None)
            if old is None:
                self.found += 1
            spot = old or {"id": f"T{self.found}", "xy": [float(v) for v in tile["xy"]], "yaw_deg": 0.0}
            spot.update(tile=tile["tile_name"], outside_m=outside_m(spot["xy"]))
            seen = self.how_it_lies(tile, pictures) if pictures else None
            if seen and not seen["read"].get("past"):
                spot["yaw_deg"] = seen["yaw_deg"]
            spots.append(spot)
            print(f"  {spot['id']}: {tile['tile_name']} at ({spot['xy'][0]:.3f}, {spot['xy'][1]:+.3f}), "
                  + ("taken as square" if seen is None else f"how it lies isn't read ({seen['read']['why']})" if seen["read"].get("past") else f"turned {spot['yaw_deg']:+.0f} degrees")
                  + (f"; {spot['outside_m'] * 1000:.0f} mm outside the area the arm's map was measured in" if spot["outside_m"] >= 0.005 else ""))
        self.spots = spots
        self.session.event("spots_found", spots=spots)
        return bool(spots)

    def how_it_lies(self, tile, pictures):
        return lay.any_turn(pictures, tile["xy"], bool(self.args.face_down) or is_back(tile), self.realsense.intrinsics, self.realsense.T_cam_to_base,
                            saved=bool(tile.get("saved_position") or tile.get("wrist_seen")))

    @property
    def trial_spots(self):
        spots = self.pick_spots()
        return [s for s in spots if s["tile"].upper() == self.only.upper()] if self.anywhere and self.only else spots

    def trials(self, n=None, tile_name=None):
        if self.anywhere and not self.held:
            self.only, looks = tile_name, 0
            while True:
                if not self.find_spots():
                    return print("No tiles on the mat: nothing to try.")
                if not tile_name or self.trial_spots:
                    break
                looks += 1
                if looks % NAME_LOOKS:          # one scan can misread a name
                    continue
                if self.args.unattended:
                    return print(f"No {tile_name} on the mat: nothing to try.")
                drain_stdin()
                if input(f"  {tile_name} not seen. Put it anywhere the arm reaches, then Enter to look again (s = stop): ").strip().lower() == "s":
                    return None
        return super().trials(n, tile_name)

    def hover(self):
        if not (self.anywhere and not self.held) or self.find_spots():
            super().hover()

    def pickup(self, tile_name=None, ask=True, perturb=(0.0, 0.0), spot=None, *more):
        if self.anywhere and not self.batch and not self.held and spot is None and not self.find_spots():
            return None
        return super().pickup(tile_name, ask, perturb, spot, *more)

    def lay_face_down(self, spots):
        if not self.anywhere:           # else they lie there already
            super().lay_face_down(spots)

    def no_room(self, tile, yaw):
        """Which tile lies too close beside this one for the jaws to go down round it, or None."""
        others = [t for t in (self.mat.previous or {"tiles": []})["tiles"] if math.dist(t["xy"], tile["xy"]) > config.TILE_MERGE_RADIUS_M / 2]     # as the last scan has them
        near = [self.spot_under(t) or {"id": t["tile_name"], "yaw_deg": 0.0} for t in others]
        own = self.spot_under(tile)
        missed = [s for s in self.spots if s is not own and all(math.dist(t["xy"], s["xy"]) > config.TILE_MERGE_RADIUS_M for t in others)]     # one scan can miss a tile: still there
        others, near = others + missed, near + missed
        room, which = return_place.jaw_room(tile["xy"], yaw, [(t["xy"], s["yaw_deg"]) for t, s in zip(others, near)])
        return near[which] if room < -lay.JAWS_INTO_M else None

    def return_tile(self):
        """A return turns the jaws only so far (layout.jaw_heading), so a tile picked turned further goes down straighter: its spot says so from here on."""
        spot = next((s for s in self.spots or [] if s["id"] == self.held["spot"]), None) if self.anywhere and self.held else None
        if spot:
            spot["yaw_deg"] = self.held["heading_deg"] - config.JAW_OFFSET_DEG
        super().return_tile()

    def leave_alone(self, tile, why, reason):
        print(f"  Left alone: {why}.")
        self.session.event("attempt_skipped", reason=reason, tile=tile["tile_name"], hover_xy=list(tile["xy"]))

    # --- both ways ---

    def parked_pictures(self):
        return lay.pictures(self.realsense) if self.args.look else super().parked_pictures()

    def hover_over(self, tile, perturb=(0.0, 0.0), spot=None):
        scripted = hasattr(self.policy, "aim")
        if getattr(self.args, "sim", False):        # the simulator's own policy takes hold of its tile itself
            self.arm.robot.grasps = not isinstance(self.policy, SimPolicy)
        if not scripted:
            return super().hover_over(tile, perturb, spot)
        if self.found:
            return self.hover_anywhere(tile, perturb, spot)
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

    def hover_anywhere(self, tile, perturb, spot):
        """hover_over with no layout: how the tile lies is all the camera's to say, read again before each pick (a return can lay it straighter than it was)."""
        yaw, spot = 0.0, self.spot_under(tile, spot)
        if self.args.look:
            seen = self.how_it_lies(tile, tile.get("parked_pictures") or lay.pictures(self.realsense))
            self.session.event("lay_check", spot=(spot or {}).get("id"), tile=tile["tile_name"], layout_yaw_deg=None, outside_m=outside_m(tile["xy"]), **seen)
            if seen["read"].get("past"):
                return self.leave_alone(tile, f"the camera can't tell how it lies ({seen['read']['why']})", "turn_unread")
            yaw = seen["yaw_deg"]
            tile["xy"] = tuple(seen["aim_xy"])
        if spot:
            spot["yaw_deg"] = yaw
        if beside := self.no_room(tile, yaw):
            return self.leave_alone(tile, f"{beside['id']}'s tile is too close for the jaws. Move them apart", "no_room_for_jaws")
        hover = super().hover_over(tile, perturb, spot)
        if hover is not None:
            self.policy.aim(tile["xy"], yaw - 180.0 if yaw > TURN_BACK_DEG else yaw)
        return hover

    def check_landing(self, held, placed, tiles, scan_n):
        """A back the scan doesn't show near its home is looked for there with the camera check first."""
        home = held["home_xy"]
        if self.args.look and held["tile_name"] == BACK and layout.nearest_tile([t for t in tiles if is_back(t)], home) is None:
            spot = self.spot_under({"xy": home}, next((s for s in self.spots or [] if s["id"] == held["spot"]), None)) or {}
            seen = lay.flat(lay.pictures(self.realsense), home, spot.get("yaw_deg") or 0.0, True, self.realsense.intrinsics, self.realsense.T_cam_to_base, saved=True)
            self.session.event("landing_look", spot=held["spot"], tile=held["tile_name"], home_xy=list(home), **seen)
            if seen["xy"]:
                tiles = [*tiles, {"tile_name": BACK, "xy": tuple(seen["xy"]), "confidence": 0.0}]
        super().check_landing(held, placed, tiles, scan_n)


class ScriptedBench(Scripted, bench.Bench):
    SESSION_KIND = "scripted"           # counted by nothing that reads *_bench sessions


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bench.add_arguments(p)
    p.set_defaults(policy=ScriptedPick.id)
    args = bench.check_args(p, p.parse_args(argv))
    if args.policy != ScriptedPick.id:
        p.error("--policy: this runs the script only; a policy runs with bench.py, and bench.py --policy scripted_pick,<id> pairs the two")
    return args


def make_bench(args):
    """The bench, once the overhead camera is where it was."""
    return camera_checked(ScriptedBench(args))


def camera_checked(b, ask=None):
    """The bench `b` with the script among its policies, once a person has been asked about an overhead camera that moved: the script goes just where it says.
    Unattended nobody can answer: it's logged and said, and the run goes on."""
    def answer(text):
        if b.args.unattended:
            print(text)
            return "g"
        return (ask or input)(text)
    try:
        if drift_guard.camera_ok(b.arm, b.realsense, answer, b.session, b.args.sim) == "quit":
            raise SystemExit("Quit: the overhead camera has moved.")
    except BaseException:           # bench.main closes it only once it has it
        b.close()
        raise
    return b


def main(argv=None):
    bench.main(args=parse_args(argv), make=make_bench)


if __name__ == "__main__":
    main()
