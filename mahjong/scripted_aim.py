"""Where the scripted pick (scripted_pick.py) is told to go in the scripts built on face_down_rig.Rig: it can't see, so the overhead camera looks at
each tile before its pick. Aims is the part of a hand's run that does it (crude_run.Run, and play_face_down's Player on it). base_cam_collect.py
looks at each tile itself (find_tile). The bench's side is scripts/run_scripted.py's Scripted. A policy is told nothing: it sees the tile itself.
"""
import math
import time

import cv2

from . import config, drift_guard, lay, markers, return_place, wall_test
from .face_down_rig import laying, look_at_wall, table_of
from .perception import drain_stdin
from .scripted_pick import ScriptedPick

NO_LOOK_HELP = "scripted_pick: don't look with the overhead camera where each tile lies before its pick: go by its saved place"


def hand_problem(args):
    """Why a face-down hand (play_face_down.py, crude_run.py) can't be picked by the script with these options, or None."""
    fwd = markers.PLAY_LAYOUT + markers.MOVED_SUFFIX, wall_test.MOVED_LAYOUT
    if (args.layout, args.wall_layout) != fwd:
        return f"--policy {ScriptedPick.id} needs --layout {fwd[0]} --wall-layout {fwd[1]}: where the arm goes for a place on the mat was measured there"
    if args.dagger_dataset or args.top_back_mm:
        return f"--policy {ScriptedPick.id} goes to the tile itself: no --dagger-dataset or --top-back-mm"
    return None


class Aims:
    """The part of a run that aims the scripted pick. It reads the run's rig, args, ask, station, zone_spot, spot_of, empty, emptied and turn_no."""
    view = None             # the overhead pictures it goes by
    view_emptied = None     # the slot already empty (`emptied`) when they were taken
    at_wall = False         # the last aim was at the wall's station
    wall_read = False       # whether the camera placed the stack the last wall pick went for

    face_up = None          # where a tile a person laid face up lies

    def face_up_at(self, spot, again):
        """Where a tile lies face up at `spot`, by the scan that saw it. None: it lies green side up, as all do in face-down play."""
        return None

    def look_over(self):
        """Pictures of the whole table, with the arm parked out of the way: good for every tile not touched since."""
        self.rig.arm.rest()
        table = table_of(self.rig)
        for _ in range(2):          # one may have been waiting since before the arm was out of it
            table.snapshot()
        self.view, self.moved, self.view_emptied = lay.pictures(table), set(), self.emptied

    def sim_table(self, layer):
        """The sim's mat has one tile to a spot, face up: turned over for the look to find, with another on the wall for each draw."""
        mat, at = self.rig.mat, tuple(self.station["xy"])
        if mat.nearest(*at, within_m=0.03) is None:
            mat.tiles.append({"tile_name": "5C", "xy": list(at), "yaw_deg": self.station.get("yaw_deg") or 0.0})
        wall = mat.nearest(*at, within_m=0.03)
        for tile in mat.tiles:
            if self.face_up and math.dist(tile["xy"], self.face_up) < 0.01:
                tile["back_up_m"] = None
                continue
            tile["back_up_m"] = wall_test.LEVEL_M[layer] if tile is wall else 0.0

    def aim(self, step, spot, layer, again):
        """What Rig.pick has to be told besides the spot, worked out before each try (again: not the first). None: a person does this one. For the
        scripted pick, which can't see: what the tile lies on, and where and how it lies. A policy is told nothing."""
        if not self.rig.scripted:
            return {}
        self.at_wall = spot["id"] == self.station["id"]
        if self.at_wall and self.args.look:
            self.rig.session.event("fd_wall_look", turn=self.turn_no, step=step, layer=layer)     # a stop from here on: the wall's been fed
        if not drift_guard.grips_ok(self.rig.policy, self.rig.arm, table_of(self.rig), self.asked_about_the_camera, self.rig.session, self.args.sim):
            self.quitting = True
            return None
        if self.at_wall and not again:
            self.rig.policy.drift.next_tile()       # each draw is another tile, though it lies where the last one did
        if self.args.sim:
            self.sim_table(layer)
        if self.at_wall:
            self.wall_read = False
            stack = {"level_m": wall_test.LEVEL_M[layer], "beside_m": config.TILE_THICKNESS_M if layer == "bottom" else 0.0}
            if not self.args.look:
                return {"stack": stack, "aim_xy": lay.station_aim(spot, layer)}
            if self.view is None or again:
                self.look_over()
            asked = []
            seen = look_at_wall(self.rig, spot, layer, lambda text: (asked.append(text), self.ask(text))[1])
            if asked:
                self.view = None        # a person moved the wall, beside S1 and S2
                if seen is not None or len(asked) > 1:      # not only a quit
                    self.answered(step, asked[0])
            if seen is None:
                self.quitting = True
                return None
            if seen.get("learned"):         # not read forward and back: the default policy sees the tile itself, from over where the camera has it across the wall
                return {"learned": True, "aim_xy": seen["xy"]}
            placed = seen["across_m"] is not None and not seen["far"]
            self.wall_read = placed and (self.args.sim or seen.get("along_m") is not None or spot["id"] not in lay.WALL_ALONG_AT)       # not a "g"
            return {"stack": stack, "aim_xy": seen["xy"]}
        flat = {"stack": {"level_m": 0.0, "beside_m": 0.0}}
        if not self.args.look:
            return flat
        table, looked_again = table_of(self.rig), False
        while True:
            if again or self.view is None or spot["id"] in self.moved:
                self.look_over()
            left = self.rig.beside.get(spot["id"], spot["xy"])          # looked for where it was set down
            zone = spot["id"] == markers.ZONE_ID
            taken = self.beside_zone(table) if zone else []
            face = self.face_up_at(spot, again)
            if face:            # its outline gives the turn; the place is the scan's (lay.flat)
                seen = lay.flat(self.view, face, spot.get("yaw_deg") or 0.0, False, table.intrinsics, table.T_cam_to_base, taken=[at for _, at in taken])
                seen = {**seen, "xy": seen["aim_xy"]}
            else:
                seen = lay.flat(self.view, left, spot.get("yaw_deg") or 0.0, True, table.intrinsics, table.T_cam_to_base, saved=True,
                                **({"reach_m": lay.ZONE_REACH_M, "taken": [at for _, at in taken]} if zone else {}))
            tight = self.no_room_for_jaws(seen, taken) if zone and seen["xy"] and not seen["read"].get("past") else None
            self.rig.session.event("lay_check", turn=self.turn_no, step=step, spot=spot["id"], layout_yaw_deg=spot.get("yaw_deg") or 0.0, **seen)
            why = seen["read"].get("why")
            if seen["xy"] and not seen["read"].get("past") and not tight:
                self.hover_over(spot, seen, left)
                off = math.dist(seen["xy"], spot["xy"]) * 1000
                print(f"  {spot['id']}'s tile lies {off:.0f} mm off its place" + (f", turned {seen['turned_deg']:+.0f} degrees" if seen["turned_deg"] else ""))
                return {**flat, "aim_xy": seen["aim_xy"], "yaw_deg": seen["yaw_deg"]}
            if zone and not tight and not looked_again:         # one more picture before a person is called
                looked_again = again = True
                continue
            if zone:
                self.keep_view(spot["id"])
            # 1 of 2,600 saved readings of a back in a slot (2026-12-27): something is likely wrong there, so not gone for blind
            drain_stdin()
            why = tight or why
            with laying(self.rig, [spot]):
                answer = self.ask((f"The arm can't get its jaws round the tile on the {spot['id']}: {tight}. " if tight else f"The camera can't tell where {spot['id']}'s tile lies ({why}). ")
                                  + "Lay it straight on its place, then Enter to look again "
                                  f"(g = go to {'it' if tight else 'its saved place'} anyway, h = do this one by hand, q = quit): ").strip().lower()
            if answer == "g":
                self.answered(step, why)
            if answer == "g" and tight:         # it's known where it lies
                self.broke(step, f"{spot['id']} gone to with little room ({tight})")
                self.hover_over(spot, seen, left)
                return {**flat, "aim_xy": seen["aim_xy"], "yaw_deg": seen["yaw_deg"]}
            if answer == "g":
                self.broke(step, f"{spot['id']} not read from above ({why}): gone to by its saved place")
                return flat
            if answer in ("h", "q"):
                self.quitting = answer == "q"
                return None
            self.broke(step, f"{spot['id']}'s tile straightened ({why})", by_hand=True)
            self.rig.laid(spot["id"])
            again = True

    def asked_about_the_camera(self, text):
        """ask, for drift_guard: whatever they moved, the pictures from before it are no good."""
        answer = self.ask(text)
        self.reached_in()
        if answer.strip().lower() != "q":
            self.answered("camera", text)
        return answer

    def hover_over(self, spot, seen, left):
        """The hover starts over the zone's tile, not over where it was meant to land (`left`), when that's far off it."""
        if spot["id"] == markers.ZONE_ID and math.dist(seen["xy"], left) > lay.HOVER_OVER_M:
            self.rig.beside[spot["id"]] = list(seen["xy"])

    def beside_zone(self, table):
        """How the hand's tiles near the drop zone lie in this look: [(slot, (xy, yaw_deg))]. One the look can't place is taken to lie where it was last
        put, and one turned too far to say how counts lying both ways (as return_place.read_turns). The slot emptied for the zone's tile counts only in a
        picture from before that, and only if it's read: in a later one, a tile near it is the zone's own."""
        out = []
        for spot in self.spot_of.values():
            emptied = spot["id"] == self.emptied
            if math.dist(spot["xy"], self.zone_spot["xy"]) > return_place.NEAR_M or emptied and self.view_emptied == self.emptied:
                continue
            yaw = spot.get("yaw_deg") or 0.0
            at = self.rig.beside.get(spot["id"]) or self.rig.where.get(spot["id"]) or spot["xy"]
            seen = lay.flat(self.view, at, yaw, True, table.intrinsics, table.T_cam_to_base, saved=True)
            if seen["xy"] or not (emptied or spot["id"] in self.empty):        # empty: slots the run started without a tile on (--leave-empty)
                at = list(seen["xy"] or at)
                out += [(spot["id"], (at, seen["yaw_deg"]))] + ([(spot["id"], (at, seen["yaw_deg"] + 90.0))] if seen["read"].get("past") else [])
        return out

    def no_room_for_jaws(self, seen, taken):
        """Why the jaws don't go down round the zone's tile without landing on one beside it, or None. A near thing is gone for: the script feels
        what it comes down on, and lifts without closing."""
        there = [(slot, at) for slot, at in taken if slot != self.emptied]
        room, which = return_place.jaw_room(seen["xy"], seen["yaw_deg"], [at for _, at in there])
        slot = None if which is None else there[which][0]
        self.rig.session.event("zone_room", turn=self.turn_no, room_m=None if which is None else room, beside=slot)
        return f"{slot}'s tile is about {-room * 1000:.0f} mm too close" if room < -lay.JAWS_INTO_M else None

    def keep_view(self, name):
        """The picture a person was asked about, for finding out why."""
        if self.view:
            cv2.imwrite(str(self.rig.session.dir / f"unread_t{self.turn_no}_{name}_{time.strftime('%H%M%S')}.jpg"), self.view[-1])

    def goes_again(self, pick, layer):
        """The scripted pick's miss on the mat: looked for again and tried once more. A person is asked after an Esc or a lost camera, for a tile it wouldn't
        go down on, and at the wall, but for a stack that shows itself one tile high (shows_one_high)."""
        return self.rig.scripted and self.args.look and layer == "flat" and not self.at_wall and pick["run"]["stop_reason"] not in ("aborted", "camera") and not self.rig.policy.refused

    def reached_in(self):
        """A person moved tiles: what was seen of the mat before is no longer so."""
        self.view = None
