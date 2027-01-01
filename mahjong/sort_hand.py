"""The robot's 13 tiles laid roughly in front of it, sorted onto the hand's slots by the arm, each read on the way (play_match.py's "the arm sorts them").

    sort = HandSort(player, scan)       # player: play_face_down's Player, told `loose` spots are this module's (match_arm.MatchPlayer)
    problem = sort.find()               # the tiles lying in AREA, numbered; what's wrong with them, or ""
    seen, empty = sort.run()            # {slot: (frames, poses, guess)}, and the slots it couldn't fill: a person does those

Before every move the arm folds away and the overhead camera looks again, so a tile that landed badly, was knocked or was moved by a person is
where it's seen to be and not where it was meant to go. `next_move` is the plan, from what lies where alone: no arm, no camera.
"""
import math

import numpy as np

from . import config, drift_guard, lay, layout, return_place
from .face_down_rig import table_of
from .perception import is_back

AREA = {"x": (0.075, 0.215), "y": (-0.190, 0.165)}      # where they're laid: the hand's two rows and the row beyond. To the left is the wall, further out the discards
LAY = {"x": (0.082, 0.222), "y": AREA["y"]}            # the outline they're asked to lie in: nearer the robot than this the middle is out of reach. AREA goes by a tile's middle
SAME_M = 0.020          # a tile seen this near where one was is that one. A set-down has landed 17 mm off; tiles can't lie nearer than 26 mm
MOVED_M = 0.003         # moved by more than this, how it lies is read again
STRAY_M = 0.010         # a tile that landed further than this off its slot is picked again and set down from there, once: a short carry lands nearer (4 mm)
SHIFT_M, SHIFT_LAST_M = 0.006, 0.012    # a slot is clear if there's room this near it (the second: when no tile has any nearer)...
CLEAR_M = 0.002         # ...with so much left round the tile and the jaws
LOOKS = 3               # scans before the first count: one can miss a back
TURN_MOST_DEG = 30.0    # one turned further is left for the person. It would go down off its slot: part of where the jaws hold it turns with them, and the set-down
                        # takes them square (computed: 2 mm off at 25 degrees, 5 at 60)
TRIES = 2               # picks (of two goes each) before a tile is left for a person. One that has moved since gets its second
MOVES = 40              # no sort goes on for longer


# --- the plan ---

def ways(tile):
    """How a tile may lie: [(xy, yaw_deg)]. One the camera can't read counts lying both ways."""
    return [(tile["xy"], yaw) for yaw in ((0.0, 90.0) if tile["yaw_deg"] is None else (tile["yaw_deg"],))]


def around(tiles, but):
    return [way for t in tiles if t is not but for way in ways(t)]


def can_pick(tile, tiles):
    """Whether it lies straight enough, and the jaws go down round it without landing on another."""
    if tile["stuck"] or tile["yaw_deg"] is None or abs(tile["yaw_deg"]) > TURN_MOST_DEG:
        return False
    return return_place.jaw_room(tile["xy"], tile["yaw_deg"], around(tiles, tile))[0] >= -lay.JAWS_INTO_M


def room_at(spot, spots, others, shift_m=SHIFT_M):
    """return_place.choose's place for a tile on `spot`, or None if what lies there has to go first."""
    place = return_place.choose(spot["xy"], spot.get("yaw_deg") or 0.0, others, [(s["xy"], s.get("yaw_deg") or 0.0) for s in spots if s["id"] != spot["id"]])
    return place if not place["blocked"] and place["off_spot_m"] <= shift_m and place["clear_m"] >= CLEAR_M else None


def off_slot(tile, spots):
    return math.dist(tile["xy"], next(s["xy"] for s in spots if s["id"] == tile["slot"]))


def next_move(tiles, spots, zone):
    """(tile, the spot it goes on), or None when nothing more can be done. tiles: [{"xy", "yaw_deg" (None: not read), "slot" (None: loose), "stuck",
    "parked", "straightened"}]; spots: the hand's slots; zone: the drop zone, where a tile in the others' way can wait once."""
    pickable = [t for t in tiles if can_pick(t, tiles)]

    def fits(tile, spot, among=tiles, shift_m=SHIFT_M):
        return room_at(spot, spots, around(among, tile), shift_m) is not None

    def traps(tile, spot):
        """Whether, set there, it leaves the jaws no room round a loose tile they have room round now."""
        then = [{**o, "xy": spot["xy"], "yaw_deg": spot["yaw_deg"]} if o is tile else o for o in tiles]
        return any(not o["slot"] and o is not tile and not can_pick(o, then) for o in pickable)
    for t in pickable:          # first: a stray takes its neighbours' room
        if t["slot"] and not t["straightened"] and off_slot(t, spots) > STRAY_M:
            own = next(s for s in spots if s["id"] == t["slot"])
            if fits(t, own):
                return t, own
    taken = {t["slot"] for t in tiles}
    free, loose = [s for s in spots if s["id"] not in taken], [t for t in tiles if not t["slot"] and not t["stuck"]]
    if not free or not loose:
        return None
    pairs = sorted(assign(loose, free), key=lambda p: math.dist(p[0]["xy"], p[1]["xy"]))      # the least carrying in all, then the nearest first
    near = sorted(((t, s) for t in loose for s in free), key=lambda p: math.dist(p[0]["xy"], p[1]["xy"]))
    ways_on = [(t, s) for t, s in [*pairs, *near] if t in pickable]
    for t, s in ways_on:
        if not traps(t, s) and fits(t, s):
            return t, s
    for t in pickable:          # each in another's way: one waits on the drop zone
        if t["slot"] or t["parked"] or not fits(t, zone):
            continue
        then = [{**o, "xy": zone["xy"], "yaw_deg": zone["yaw_deg"]} if o is t else o for o in tiles]
        if any(can_pick(o, then) and not o["slot"] and fits(o, s, then) for o in then for s in free):
            return t, zone
    return next(((t, s) for shift_m in (SHIFT_M, SHIFT_LAST_M) for t, s in ways_on if fits(t, s, shift_m=shift_m)), None)


def assign(loose, free):
    """[(tile, slot)] with the least carrying in all."""
    from scipy.optimize import linear_sum_assignment
    cost = np.array([[math.dist(t["xy"], s["xy"]) for s in free] for t in loose])
    return [(loose[i], free[j]) for i, j in zip(*linear_sum_assignment(cost), strict=True)]


def follow(tiles, seen):
    """Puts `tiles` where a scan has them (`seen`: [xy]). One it missed stays where it was. What's seen where nothing was is a missed tile that moved; if
    that could be one on a slot or one already shown, which tile is which isn't known any more, so it's loose again and its read is dropped. Returns (the
    [xy] that are nobody's, the tiles that lost their read)."""
    seen, missed = [list(map(float, xy)) for xy in seen], list(tiles)
    for t in tiles:
        t["seen"] = False
    for d, i, t in sorted(((math.dist(t["xy"], xy), i, t) for t in tiles for i, xy in enumerate(seen)), key=lambda p: p[0]):
        if d <= SAME_M and t in missed and seen[i] is not None:
            missed.remove(t)
            put(t, seen[i])
            seen[i] = None
    new, lost = [xy for xy in seen if xy is not None], []
    missed = [t for t in missed if not t["extra"] and not t["sure"]]        # those a person spoke for are where they said: with one tile too many, look asks
    if new:
        for t in missed:
            if t["slot"] or t["photos"]:
                t.update(slot=None, photos=None, guess=None, straightened=False)
                lost.append(t)
    while new and missed:
        t, xy = min(((t, xy) for t in missed for xy in new), key=lambda p: math.dist(p[0]["xy"], p[1]))
        missed.remove(t)
        new.remove(xy)
        put(t, xy)
    return new, lost


def put(tile, xy):
    if math.dist(tile["xy"], xy) > MOVED_M:
        tile.update(yaw_deg=None, stuck=tile["stuck"] and tile["tries"] >= TRIES)
    tile.update(xy=xy, seen=True, sure=False)


def new_tile(n, xy, **known):
    """photos: (frames, poses) once it's been shown; guess: the reader's, once it's on its slot; extra: not one of the 13, only kept clear of; seen: by the last look; sure: a person said it's on its slot, until it's seen."""
    return {"id": f"T{n}", "xy": [float(v) for v in xy], "yaw_deg": None, "slot": None, "stuck": False, "tries": 0, "parked": False,
            "straightened": False, "photos": None, "guess": None, "landed": None, "extra": False, "seen": True, "sure": False, **known}


def in_area(xy):
    return all(AREA[k][0] <= v <= AREA[k][1] for k, v in zip("xy", xy, strict=True))


# --- the arm ---

class HandSort:
    def __init__(self, player, scan):
        """scan: () -> the overhead camera's tiles, the arm at rest."""
        self.p, self.scan = player, scan
        self.spots, self.zone, self.tiles = [player.spot_of[s] for s in player.slots], player.zone_spot, []
        self.up, self.not_tiles = [], []       # [xy] of what the first look had face up, and of what a person then said isn't a tile
        self.held = None        # the tile being moved, until it's read

    def event(self, kind, **fields):
        self.p.rig.session.event(kind, **fields)

    def find(self):
        """The tiles in AREA, numbered from the left. Returns what's wrong with them, for a person, or ""."""
        self.p.look_over()
        found, up = [], []
        for _ in range(LOOKS):
            for t in self.scan():
                known = found if is_back(t) else up
                if in_area(t["xy"]) and all(math.dist(t["xy"], xy) > config.TILE_MERGE_RADIUS_M / 2 for xy in known):
                    known.append(t["xy"])
        self.not_tiles = [n for n in self.not_tiles if all(math.dist(n, b) > SAME_M for b in found)]       # one was a tile after all: it's been turned over
        self.up = up = [xy for xy in up if all(math.dist(xy, n) > SAME_M for n in self.not_tiles) and all(math.dist(xy, b) > config.TILE_MERGE_RADIUS_M / 2 for b in found)]
        self.tiles = [new_tile(n, xy) for n, xy in enumerate(sorted(found, key=lambda xy: -xy[1]), 1)]
        self.read_turns()
        self.event("sort_found", tiles=[{k: t[k] for k in ("id", "xy", "yaw_deg")} for t in self.tiles], face_up=[list(xy) for xy in up])
        want = len(self.spots)
        if up:
            return f"{len(up)} of them {'lies' if len(up) == 1 else 'lie'} face up: turn {'it' if len(up) == 1 else 'them'} GREEN side up."
        if len(found) != want:
            return f"The camera sees {len(found)} tiles there, numbered in the picture. The robot needs {want}."
        bad = []
        for t in self.tiles:
            if t["yaw_deg"] is None:
                why = "lying so the camera can't read its outline"
            elif abs(t["yaw_deg"]) > TURN_MOST_DEG:
                why = "turned too far"
            else:
                why = self.p.rig.policy.cant_reach(t["xy"], t["yaw_deg"])
            if why:
                t.update(stuck=True, tries=TRIES - 1)
                bad.append(f"{t['id'][1:]} is {why}")
        self.event("sort_cant", tiles=bad)
        return f"In the picture, {'; '.join(bad)}. Lay {'it' if len(bad) == 1 else 'each'} straighter, near a free outline." if bad else ""

    def read_turns(self):
        """How each tile whose turn isn't known lies. One on its slot was set down straight."""
        table = table_of(self.p.rig)
        for t in self.tiles:
            if t["slot"]:
                t["yaw_deg"] = next(s["yaw_deg"] for s in self.spots if s["id"] == t["slot"])
            elif t["yaw_deg"] is None:
                seen = lay.any_turn(self.p.view, t["xy"], True, table.intrinsics, table.T_cam_to_base)
                t["yaw_deg"] = None if seen["read"].get("past") else seen["yaw_deg"]

    def sides(self):
        """One scan of AREA: ([xy] of the backs and whatever a person said isn't a tile, [xy] of what lies face up)."""
        tiles = [t for t in self.scan() if in_area(t["xy"])]
        extra = [t["xy"] for t in self.tiles if t["extra"]]
        known = [t["xy"] for t in tiles if is_back(t) or any(math.dist(t["xy"], xy) <= SAME_M for xy in extra)]
        return known, [t["xy"] for t in tiles if all(math.dist(t["xy"], xy) > config.TILE_MERGE_RADIUS_M / 2 for xy in known)]

    def keep_clear(self, places):
        """What a person says isn't a tile, at `places` [xy]: never gone for, and never set down on."""
        self.tiles += [new_tile(f"X{i}", xy, stuck=True, tries=TRIES, extra=True) for i, xy in enumerate(places, len(self.tiles))]

    def look(self):
        """The mat as it is now, the arm folded. False if a person quit."""
        while True:
            self.p.look_over()
            backs, up = self.sides()
            if up and (up := [xy for xy in self.sides()[1] if any(math.dist(xy, u) <= SAME_M for u in up)]):       # in two scans running. One that fell out of the jaws, say
                answer = self.p.ask("A tile lies face up in the robot's area. Turn it GREEN side up where it lies, then Enter to look again (g = it isn't a tile, q = quit): ").strip().lower()
                self.p.answered("sort", "a tile face up")
                if answer == "q":
                    return False
                if answer != "g":
                    continue
                self.keep_clear(up)
                backs += up         # found where they are, so none is taken for a tile that moved
            for _ in range(LOOKS - 1):          # one scan can miss a back
                if all(any(math.dist(t["xy"], xy) <= SAME_M for xy in backs) for t in self.tiles if not t["extra"]):
                    break
                backs += [xy for xy in self.sides()[0] if all(math.dist(xy, b) > config.TILE_MERGE_RADIUS_M / 2 for b in backs)]
            new, lost = follow(self.tiles, backs)
            for t in lost:
                self.p.broke("sort", f"{t['id']} isn't where the arm left it: it will be read again")
            for t in self.tiles:
                if t["slot"] and t["landed"] is None and t["seen"]:       # not where it was sent, for one the scan missed
                    t["landed"] = off_slot(t, self.spots)
                    self.event("sort_landed", tile=t["id"], slot=t["slot"], off_m=t["landed"], carried_m=t["carried_m"], straightened=t["straightened"])
            while new and sum(not t["extra"] for t in self.tiles) < len(self.spots):       # one of the 13 that the first looks missed
                self.tiles.append(new_tile(len(self.tiles) + 1, new.pop(0)))
            if new:
                answer = self.p.ask("There's a tile more in the robot's area than it counted. Take yours out, then Enter to look again (g = it isn't a tile, q = quit): ").strip().lower()
                self.p.answered("sort", "a tile more than it counted")
                if answer == "q":
                    return False
                if answer != "g":
                    continue
                self.keep_clear(new)
            if t := next((t for t in self.tiles if t["slot"] and t["landed"] is None and not t["seen"] and not t["sure"]), None):       # the next may go beside it
                self.p.broke("sort", f"the camera doesn't see {t['id']} on {t['slot']}, where the arm set it down")
                answer = self.p.ask(f"The camera can't see the tile the arm set down on {t['slot']}. If it fell, lay it on {t['slot']}, GREEN side up, then Enter to look again "
                                    "(g = it's there, q = quit): ").strip().lower()
                self.p.answered("sort", "a tile not seen on its slot")
                if answer == "q":
                    return False
                if answer == "g":
                    t["sure"] = True
                else:           # which tile that is isn't known: it's read again
                    t.update(slot=None, photos=None, guess=None, straightened=False)
                continue
            self.read_turns()
            return True

    def run(self):
        """({slot: (frames, poses, guess)}, [the slots left empty]), or None if a person quit."""
        self.keep_clear(self.not_tiles)
        for _ in range(MOVES):
            if not self.look():
                return None
            move = next_move(self.tiles, self.spots, self.zone)
            if move is None:
                break
            if not self.move(*move):
                return None
        self.held = None
        if any(t["slot"] and not t["seen"] and not t["sure"] for t in self.tiles) and not self.look():        # set down by the last move there was, say
            return None
        for t in [t for t in self.tiles if t["slot"] and not t["seen"] and not t["sure"]]:       # it was there, and isn't now: a person lays one there, and it's read
            self.p.broke("sort", f"the camera doesn't see {t['id']} on {t['slot']}, any more")
            t.update(slot=None, photos=None, guess=None)
        for s in self.spots:            # a loose tile may have been seen near a slot since emptied
            self.p.rig.where.pop(s["id"], None)
        for t in self.tiles:            # play looks for each where it really lies
            if t["slot"]:
                self.p.rig.where[t["slot"]] = list(t["xy"])
            if t["slot"] and off_slot(t, self.spots) > lay.HOVER_OVER_M:
                self.p.rig.beside[t["slot"]] = list(t["xy"])
        seen = {t["slot"]: (*t["photos"], t["guess"]) for t in self.tiles if t["slot"]}
        empty = [s["id"] for s in self.spots if s["id"] not in seen]
        if off := [1000 * t["landed"] for t in self.tiles if t["slot"] and t["landed"] is not None]:
            print(f"\nSorted {len(seen)} of {len(self.spots)}. They lie {np.median(off):.0f} mm off their slots (median), {max(off):.0f} at most; "
                  f"{sum(t['straightened'] for t in self.tiles)} set down twice. Each landing is a sort_landed in events.jsonl.")
        self.event("sort_done", empty=empty, left=[t["id"] for t in self.tiles if not t["slot"]])
        return seen, empty

    def move(self, tile, to):
        """Picks `tile`, shows it if it hasn't been, and sets it on `to`. False if a person quit; a miss only leaves it for the next look."""
        p, spot = self.p, {"id": tile["id"], "xy": list(tile["xy"]), "yaw_deg": tile["yaw_deg"], "loose": tile}
        print(f"\n--- Sorting the hand: {tile['id']} to {'the drop zone' if to is self.zone else to['id']} ({sum(bool(t['slot']) for t in self.tiles)} of {len(self.spots)} done)")
        self.held = tile
        pick = p.pick("sort", spot, f"sort_{tile['id']}_{to['id']}", ask=False)
        if pick is None:
            self.held = None
            # refused for what lies beside it, a loose tile isn't stuck: it's gone for once that has moved. One on a slot is: each look takes it for straight again
            tile.update(stuck=tile["slot"] is not None or can_pick(tile, self.tiles), tries=tile["tries"] + 1)
            return not p.quitting
        if tile["photos"] is None:
            photos = p.show_held(pick, "sort_show")
            if not p.rig.direct:
                p.rig.arm.rest()
            if p.jaws_have_tile():
                tile["photos"] = photos
        if not p.jaws_have_tile():      # wherever it fell, the next look finds it
            p.carried = None
            p.broke("sort", f"{tile['id']} came out of the jaws")
            tile.update(slot=None, photos=None, guess=None, stuck=tile["tries"] + 1 >= TRIES, tries=tile["tries"] + 1)
            return True
        again, was = tile["slot"] is not None, tile["xy"]
        if to is not self.zone and room_at(to, self.spots, around(self.tiles, tile), SHIFT_LAST_M) is None:       # a second try's look found something there
            p.broke("sort", f"{to['id']} isn't clear any more")
            to = {**spot, "yaw_deg": self.spots[0]["yaw_deg"]}          # back where it was, for the next look
        if not p.set_down("sort_set_down", pick, spot, to, ask=False) and not p.by_hand("sort_set_down", "not set down", spot=to, where=to["id"]):
            return False
        at = p.rig.where.get(to["id"]) or to["xy"]
        tile.update(xy=list(at), yaw_deg=to["yaw_deg"], landed=None, seen=False, sure=False, carried_m=math.dist(was, at))
        if to is self.zone or "loose" in to:
            tile.update(slot=None, parked=tile["parked"] or to is self.zone)
            return True
        tile.update(slot=to["id"], straightened=again)
        if not again:
            return self.read(tile, to)
        return True

    def neighbours(self):
        """What lies round the tile being moved, for its set-downs (Rig.set_down), the reader's second look's and a Stop's too. Rig.place_for takes every
        slot it sees no tile on for taken, and here most are empty."""
        return [{"xy": list(xy), "yaw_deg": yaw, "seen": True, "back": True} for xy, yaw in around(self.tiles, self.held)]

    def read(self, tile, spot):
        p, (frames, poses) = self.p, tile["photos"]
        got = p.read_or_regrip(frames, poses, spot, slot=spot["id"]) if frames else (frames, poses, None)
        if got is None:
            return False
        frames, poses, tile["guess"] = got
        tile["photos"] = frames, poses
        self.event("fd_register_read", slot=spot["id"], guess=tile["guess"], photos=len(frames))
        p.registered += 1
        return True

    def aim(self, spot, again):
        """What Rig.pick has to be told of a loose tile (scripted_aim.Aims.aim), read off this look's pictures. None: it isn't gone for, or a person quit."""
        p, tile = self.p, spot["loose"]
        p.at_wall = False
        if not drift_guard.grips_ok(p.rig.policy, p.rig.arm, table_of(p.rig), p.asked_about_the_camera, p.rig.session, p.args.sim):
            p.quitting = True
            return None
        if again:
            if not self.look():
                p.quitting = True
                return None
        else:
            p.rig.policy.drift.next_tile()
        if p.view is None:          # a person was asked about the camera
            p.look_over()
        table = table_of(p.rig)
        seen = lay.any_turn(p.view, tile["xy"], True, table.intrinsics, table.T_cam_to_base)
        self.event("lay_check", turn=p.turn_no, step="sort", spot=tile["id"], layout_yaw_deg=None, **seen)
        if seen["read"].get("past"):
            p.broke("sort", f"the camera can't tell how {tile['id']} lies ({seen['read']['why']})")
            return None
        tile["yaw_deg"] = seen["yaw_deg"]
        spot.update(xy=list(tile["xy"]), yaw_deg=tile["yaw_deg"])        # the hover starts over it, wherever a miss pushed it
        if not can_pick(tile, self.tiles):
            p.broke("sort", f"there's no room for the jaws round {tile['id']}")
            return None
        return {"stack": {"level_m": 0.0, "beside_m": 0.0}, "aim_xy": seen["aim_xy"], "yaw_deg": seen["yaw_deg"]}


# --- the sim's mat, and what the plan is tried on ---

def scatter(rng, n, jitter_m=0.005, turn_deg=25.0):
    """n tiles as a person lays them roughly when told how (match_arm.deal_rough): three uneven rows in LAY with a gap all round, those at the robot's left
    not clockwise. [(xy, yaw_deg)]"""
    (x0, x1), (y0, y1) = LAY["x"], LAY["y"]
    grid = [(x, y) for x in np.linspace(x0 + 0.022, x1 - 0.022, 3) for y in np.linspace(y0 + 0.025, y1 - 0.025, 5)]
    out = []
    for x, y in (grid[i] for i in rng.permutation(len(grid))[:n]):
        out.append(([float(x + rng.uniform(-jitter_m, jitter_m)), float(y + rng.uniform(-2 * jitter_m, 2 * jitter_m))],
                    float(rng.uniform(0.0 if y > 0.05 else -turn_deg, turn_deg))))
    return out


def sim_lay(mat, tiles):
    """The sim's mat with `tiles` [(xy, yaw_deg)] lying on it green side up, and nothing else in AREA."""
    mat.tiles = [t for t in mat.tiles if not in_area(t["xy"])] + [{"tile_name": config.BACK, "xy": list(xy), "yaw_deg": yaw, "back_up_m": 0.0} for xy, yaw in tiles]
    mat.names = [*(n for n in mat.names if n != config.BACK), config.BACK]


def outline(image, tiles, intrinsics, T_cam_to_base):
    """LAY and each loose tile's number on the overhead picture, in place."""
    import cv2
    (x0, x1), (y0, y1) = LAY["x"], LAY["y"]
    corners = [(x, y, config.table_z(x, y)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    cv2.polylines(image, [layout.table_to_pixel(corners, intrinsics, T_cam_to_base).round().astype(np.int32)], True, (255, 255, 0), 2)
    for t in tiles:
        if not t["slot"]:
            u, v = layout.table_to_pixel([(*t["xy"], config.table_z(*t["xy"]))], intrinsics, T_cam_to_base)[0]
            cv2.putText(image, t["id"][1:], (int(u) - 8, int(v) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
