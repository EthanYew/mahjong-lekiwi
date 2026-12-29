"""Where a held tile is set back down: on its layout spot, or as near it as its neighbours leave room for.

Returns used to aim at where a tile was first seen, so one laid (or knocked) off its spot went back off its spot all session: 15 mm at
S6, 21 mm at S7 (sessions/20261227_213628_scripted). Now the layout says where it belongs. Its neighbours may have drifted too, so the
place has to leave BUFFER_M between them and everything that comes down: the tile, and the jaws, which open as they let go.

Everything here is in the scan's frame (the layouts'): xy in metres, yaw in degrees, a tile's long side along its yaw. A tile, or the
jaws, is a box: (along, across) of its middle from the tile's, and its half sizes.
"""
import math

import numpy as np

from . import config
from .arm import place_point, release_height

LENGTH, WIDTH = config.TILE_FACE_M
TILE = ((0.0, 0.0), (LENGTH / 2, WIDTH / 2))
# The jaws round a tile at the height of the ones beside it, off the SO-101's meshes at five places on the mat: the fixed jaw (+across) is
# 9 mm thick; the moving one (-across), opened config.GRIPPER_RELEASE_PAST_HELD past the tile, reaches 32 mm. Not measured on the arm.
JAWS_ACROSS_M = (-0.032, 0.022)
JAWS = ((0.0, sum(JAWS_ACROSS_M) / 2), (0.010, (JAWS_ACROSS_M[1] - JAWS_ACROSS_M[0]) / 2))
BUFFER_M = 0.005                # a return lands 4 mm off its aim (median); the even-hand layouts leave the moving jaw 6 mm
SHIFT_MOST_M = 0.015            # from the spot: further, and with a landing's own error the next scan wouldn't take it for this spot's tile (25 mm)
STEP_M = 0.001
REACH_STEP_M = 0.003            # how finely the edge of the arm's reach is looked for
REACH_AGAIN = 40                # places beside one out of reach tried after all, nearest first: each is an IK, up to ~50 ms, with a tile in the jaws
NEAR_M = 0.09                   # tiles further than this from the spot can't be in the way


def _axes(yaw_deg):
    a = math.radians(yaw_deg)
    return np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])         # along, across


def _gap(places, yaw_deg, box, other_xy, other_yaw_deg):
    """How far `box`, of a tile at each of places (n x 2), stays from the tile at other_xy (n; negative: into it by that much). By the
    axis that parts them best, so corner to corner it says a little less than there is."""
    own, its = _axes(yaw_deg), _axes(other_yaw_deg)
    middle, half = np.array(box[0]) @ own, np.array(box[1])
    axes = np.vstack([own, its])
    reach = np.abs(axes @ own.T) @ half + np.abs(axes @ its.T) @ np.array(TILE[1])
    return (np.abs((np.atleast_2d(places) + middle - np.asarray(other_xy)) @ axes.T) - reach).max(axis=1)


def clearance(places, yaw_deg, neighbours):
    """The least room round a tile set down at each of places (n x 2) turned yaw_deg, with the jaws opening. neighbours: [(xy, yaw_deg)]."""
    places = np.atleast_2d(np.asarray(places, float))
    if not neighbours:
        return np.full(len(places), np.inf)
    return np.min([_gap(places, yaw_deg, box, xy, yaw) for box in (TILE, JAWS) for xy, yaw in neighbours], axis=0)


def jaw_room(xy, yaw_deg, neighbours):
    """How far the jaws, open round a tile at xy, stay from the tiles beside it as they go down (negative: onto one by that much), and which: (m, its
    index in neighbours [(xy, yaw_deg)]). The script goes down about as open as a set-down lets go (scripted_pick.NARROW), so it's the same box."""
    gaps = [float(_gap([xy], yaw_deg, JAWS, other, turn)[0]) for other, turn in neighbours]
    return (min(gaps), int(np.argmin(gaps))) if gaps else (math.inf, None)


def choose(spot_xy, yaw_deg, neighbours, spots=(), reachable=None):
    """Where to set down a tile that belongs at spot_xy: {"xy", "clear_m", "off_spot_m", "blocked", "crowded"}. The nearest place to the
    spot with BUFFER_M round it, or what the layout itself leaves there if that's less (spots: its other spots' [(xy, yaw_deg)]), so tiles
    that all lie where they should never move one. With no such place in SHIFT_MOST_M, the roomiest; blocked if even there it would
    touch a neighbour. crowded: it's the neighbours that keep it off the spot. reachable(xy): whether the arm can set it down there;
    if it can nowhere, the choice is as if it could, and the arm says so."""
    spot = np.asarray(spot_xy, float)
    want = min(BUFFER_M, float(clearance(spot, yaw_deg, list(spots))[0]))
    steps = np.arange(-round(SHIFT_MOST_M / STEP_M), round(SHIFT_MOST_M / STEP_M) + 1) * STEP_M
    grid = np.array([(dx, dy) for dx in steps for dy in steps if math.hypot(dx, dy) <= SHIFT_MOST_M + 1e-9])
    grid = spot + grid[np.argsort(np.hypot(*grid.T), kind="stable")]           # nearest first, the spot itself first of all
    room = clearance(grid, yaw_deg, neighbours)
    good = room >= want - 1e-6
    roomy, tight = np.flatnonzero(good), np.array([i for i in np.argsort(-room, kind="stable") if not good[i]], int)

    def first(places):
        """The first of them the arm can reach. Beside one it can't, the others wait until the rest have been tried: each costs an IK."""
        waiting, out = [], []
        for i in places:
            if any(math.dist(grid[i], o) < REACH_STEP_M for o in out):
                waiting.append(i)
            elif reachable([float(v) for v in grid[i]]):
                return i
            else:
                out.append(grid[i])
        return next((i for i in waiting[:REACH_AGAIN] if reachable([float(v) for v in grid[i]])), None)
    best = next((i for i in map(first, (roomy, tight)) if i is not None), None) if reachable else None
    best = int((roomy if len(roomy) else tight)[0]) if best is None else int(best)
    return {"xy": [float(v) for v in grid[best]], "clear_m": float(room[best]), "off_spot_m": float(math.dist(grid[best], spot)),
            "blocked": bool(room[best] < min(0.0, want) - 1e-6), "crowded": not bool(good[0])}


def near(tiles, spot, spots, last_places=None, vacated=()):
    """The tiles that could be in the way at `spot`: [{"xy", "yaw_deg", "seen", "back"}]. tiles: a scan's; yaw_deg: the layout's there. A
    spot the scan saw no tile at counts as taken (`seen` False; it misses backs near the parked arm), where its tile was last set down
    (last_places: {spot id: xy}), unless it's within the merge radius of a `vacated` place."""
    others = [s for s in spots if s["id"] != spot["id"]]

    def yaw_at(xy):
        return min([spot, *others], key=lambda s: math.dist(s["xy"], xy)).get("yaw_deg") or 0.0
    out = [{"xy": [float(v) for v in t["xy"]], "yaw_deg": yaw_at(t["xy"]), "seen": True, "back": t["tile_name"] == config.BACK} for t in tiles]
    for s in others:
        xy = [float(v) for v in (last_places or {}).get(s["id"]) or s["xy"]]
        if all(math.dist(xy, t["xy"]) > config.TILE_MERGE_RADIUS_M and math.dist(s["xy"], t["xy"]) > config.TILE_MERGE_RADIUS_M for t in tiles):
            out.append({"xy": xy, "yaw_deg": s.get("yaw_deg") or 0.0, "seen": False, "back": True})
    return [n for n in out if math.dist(n["xy"], spot["xy"]) <= NEAR_M
            and all(math.dist(n["xy"], v) > config.TILE_MERGE_RADIUS_M for v in vacated)]


def read_turns(neighbours, frames, intrinsics, T_cam_to_base, back_unseen=True):
    """neighbours with how each really lies, off overhead pictures taken with the arm at rest (lay.flat): its turn, and its place too where
    the scan missed it. One the picture can't read keeps the layout's turn; one turned too far to say how counts lying both ways."""
    from . import lay
    out = []
    for n in neighbours:
        r = lay.flat(frames, n["xy"], n["yaw_deg"], n["back"] if n["seen"] else back_unseen, intrinsics, T_cam_to_base, saved=not n["seen"])
        n = {**n, "xy": r["xy"] or n["xy"], "yaw_deg": r["yaw_deg"], "read": "xy" in r["read"]}
        out.append(n)
        if r["read"].get("past"):
            out.append({**n, "yaw_deg": n["yaw_deg"] + 90.0})
    return out


# --- the set-down itself: scripts/bench.py (and play.py on it), face_down_rig.Rig (face-down play, crude_run, base_cam_collect), record.py ---
# held: what a set-down needs of the tile in the jaws: {"detection_xy" (where the camera, or its saved position, had it), "grasp_xy",
# "approach_offset_m", "grasp_clearance_m", "heading_deg"}

def settle(spot, spots, tiles, camera=None, yaw_deg=None, last_places=None, vacated=(), back_unseen=True, reachable=None):
    """choose() for a tile going on `spot`, off a scan's `tiles`, with the "neighbours" it was chosen by. camera: read how they lie off its
    picture too (read_turns), so only with the arm at rest, out of it. The rest: near(), choose_beside()."""
    neighbours = near(tiles, spot, spots, last_places, vacated)
    if neighbours and camera is not None:
        from . import lay
        try:
            pictures = lay.pictures(camera)
        except RuntimeError as exc:         # frames that didn't come: not worth stopping with a tile in the jaws
            print(f"  The RealSense gave no picture ({exc}): taking the tiles to lie as the layout has them.")
        else:
            neighbours = read_turns(neighbours, pictures, camera.intrinsics, camera.T_cam_to_base, back_unseen=back_unseen)
    return choose_beside(spot, spots, neighbours, yaw_deg, reachable)


def choose_beside(spot, spots, neighbours, yaw_deg=None, reachable=None):
    """choose() for a tile going on `spot` among `neighbours` (near's). yaw_deg: the tile's turn as it's let go, if not what
    layout.jaw_heading gives the spot (the arm's own square for one turned too far to follow)."""
    if yaw_deg is None:
        from . import layout
        yaw_deg = layout.jaw_heading(spot) - config.JAW_OFFSET_DEG
    place = choose(spot["xy"], yaw_deg, [(n["xy"], n["yaw_deg"]) for n in neighbours],
                   [(s["xy"], s.get("yaw_deg") or 0.0) for s in spots if s["id"] != spot["id"]], reachable=reachable)
    return {**place, "neighbours": neighbours}


def can_put_down(arm, returns, held, xy):
    """Whether the arm can set the held tile down so it lands at xy, without Arm.place moving it nearer the shoulder (into a neighbour)."""
    x, y = returns.target(xy, held["detection_xy"], held["grasp_xy"], log=lambda *a: None)
    return place_point(x, y, held["approach_offset_m"], arm.commanded()["gripper"], release_height(held.get("grasp_clearance_m")),
                       held.get("heading_deg", 0.0), max_shift_m=0.0) is not None


def put_down(arm, returns, held, xy, **how):
    """Set the held tile down so it lands at xy. how: Arm.place's direct and rest_after. Returns (Arm.place's result, None if out of reach;
    the (x, y) the arm was sent to)."""
    x, y = returns.target(xy, held["detection_xy"], held["grasp_xy"])
    return arm.place(x, y, held["approach_offset_m"], grasp_clearance_m=held.get("grasp_clearance_m"),
                     heading_deg=held.get("heading_deg", 0.0), **how), (x, y)


def no_room(what, spot_id):
    return f"No room for {what} at {spot_id}: its neighbours have drifted into its place"


STRAIGHTEN = "Straighten them, then Enter (g: go ahead anyway): "


def say(place, spot_id):
    """Tells a person when a tile isn't going on its spot, and why."""
    if place["off_spot_m"]:
        why = "Its neighbours have drifted" if place["crowded"] else "The arm cannot reach its spot to set it down"
        print(f"  {why}: setting it down {place['off_spot_m'] * 1000:.0f}mm off {spot_id}"
              + (f", {max(place['clear_m'], 0) * 1000:.0f}mm clear of them" if place["crowded"] else ""))


def fields(place, spot):
    """What a set-down's event says of the place chosen."""
    return {"spot": spot["id"], "spot_xy": list(spot["xy"]), "off_spot_m": place["off_spot_m"], "blocked": place["blocked"],
            "clear_m": place["clear_m"] if place["neighbours"] else None, "neighbours": place["neighbours"]}
