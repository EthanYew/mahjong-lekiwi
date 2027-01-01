"""How a tile lies, from the overhead picture: its place and its turn, before the arm goes for it (scripted_pick.py is told both).

A tile is about 20 x 27 px there, too small to trace. So its outline is laid on the picture instead: the known size (config.TILE_FACE_M) at a
place, a turn and a height, projected through the camera, moved about until it fits best. A fit is good where
- the picture changes sharply all along the outline's sides, and
- what's inside is one colour, the back's green (or a face's white), and just outside isn't.
Sides the parked arm covers don't count either way. It answers only if enough of the outline shows and the fit is clear: a tile it can't
read is None, never a guess.

The height matters: a tile on another looks 4-8 mm further from the middle of the picture than one on the mat under it.
"""
import math

import cv2
import numpy as np

from . import config, layout

REACH_M, TURN_DEG = 0.016, 46.0         # how far from where it should be it's looked for
STEP_PX = 1.0                           # the outline is sampled this often
BAND_PX = 1.5                           # the change across a side is taken this far to each side of it
ARM_HSV = ((82, 100, 80), (104, 255, 255))      # the arm's teal, which is the mat's blue stripe's too: only a patch at least
ARM_THICK_PX = 21                               # this thick is the arm (a stripe is about 15 px), and hides what's under it
ARM_HOLE_PX = 900
EDGE_FULL, WALL_EDGE_FULL = 30.0, 22.0         # a change of this much (grey levels, the largest channel) counts in full; the wall stands in shade
MIN_SEEN = 0.45                         # of the outline, off the arm
MIN_SCORE = 0.6
INTO_M = 0.003                          # two tiles never share more than this of the mat: a reading is out by up to 2 mm


def _outlines(poses, up_m, intrinsics, T):
    """The corners in the picture (n x 4 x 2, layout.tile_corners' order) of a tile's top at each pose (n x 3: x, y, yaw_deg)."""
    poses = np.atleast_2d(np.asarray(poses, float))
    a, (length, width) = np.radians(poses[:, 2:3]), config.TILE_FACE_M
    dx, dy = np.array([1, -1, -1, 1]) * length / 2, np.array([1, 1, -1, -1]) * width / 2
    x, y = poses[:, :1] + np.cos(a) * dx - np.sin(a) * dy, poses[:, 1:2] + np.sin(a) * dx + np.cos(a) * dy
    points = np.stack([x, y, layout.face_z(x, y) + up_m], -1)
    return layout.table_to_pixel(points.reshape(-1, 3), intrinsics, T).reshape(len(poses), 4, 2)


def arm_mask(image_bgr):
    """1 where the parked arm covers the picture, else 0."""
    teal = cv2.inRange(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV), *(np.array(v, np.uint8) for v in ARM_HSV))
    teal = cv2.morphologyEx(teal, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    outlines, inside = cv2.findContours(teal, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for k, outline in enumerate(outlines):          # the wrist's bracket is a thin ring: its hole is the arm too
        if inside[0][k][3] >= 0 and cv2.contourArea(outline) <= ARM_HOLE_PX:
            cv2.drawContours(teal, outlines, k, 255, -1)
    return cv2.dilate(cv2.morphologyEx(teal, cv2.MORPH_OPEN, np.ones((ARM_THICK_PX, ARM_THICK_PX), np.uint8)), np.ones((9, 9), np.uint8)).astype(np.float32) / 255


class _Picture:
    """What the fits read off one crop: colour, and where the arm is."""

    def __init__(self, image_bgr, centre_px, half=60):
        h, w = image_bgr.shape[:2]
        self.u0, self.v0 = max(int(centre_px[0]) - half, 0), max(int(centre_px[1]) - half, 0)
        crop = image_bgr[self.v0:min(self.v0 + 2 * half, h), self.u0:min(self.u0 + 2 * half, w)]
        self.crop = cv2.GaussianBlur(crop, (3, 3), 0.7).astype(np.float32)
        self.arm = arm_mask(image_bgr)[self.v0:self.v0 + crop.shape[0], self.u0:self.u0 + crop.shape[1]]
        self.lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)

    def at(self, what, points):
        """`what` at points (n x m x 2, n of any size)."""
        p = (points - [self.u0, self.v0]).astype(np.float32)
        return np.concatenate([cv2.remap(what, p[i:i + 30000, :, 0], p[i:i + 30000, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                               for i in range(0, len(p), 30000)])


def _own(lab, ref):
    """How much each colour is the tile's own (0-1)."""
    shade = np.clip(ref[0] / np.maximum(lab[..., :1], 20), 0.6, 2.2)        # a colour in shadow is that much nearer grey
    return np.exp(-((((lab[..., 1:] - 128) * shade - (ref[1:] - 128)) ** 2).sum(-1) + (0.25 * (lab[..., 0] - ref[0])) ** 2) / (2 * 9.0 ** 2))


def _score(pic, poses, up_m, intrinsics, T, ref, sides, edge_full):
    """(score, share seen) of each pose (n x 3: x, y, yaw_deg)."""
    corners = _outlines(poses, up_m, intrinsics, T)         # going round
    ends = np.roll(corners, -1, axis=1)
    centre = corners.mean(axis=1)
    total, weight, seen, n_side = np.zeros(len(poses)), np.zeros(len(poses)), np.zeros(len(poses)), 0
    # sides in tile_corners' order: +y long, near end (-x), -y long, far end (+x)
    for k in range(4):
        a, b = corners[:, k], ends[:, k]
        t = np.linspace(0.12, 0.88, max(int(np.linalg.norm(b[0] - a[0]) / STEP_PX), 6))
        line = a[:, None] + t[None, :, None] * (b - a)[:, None]
        normal = np.stack([(b - a)[:, 1], -(b - a)[:, 0]], -1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        normal *= np.sign(((a + b) / 2 - centre)[:, 0] * normal[:, 0] + ((a + b) / 2 - centre)[:, 1] * normal[:, 1])[:, None]     # outward
        inn, out = (pic.at(pic.crop, line + s * BAND_PX * normal[:, None]) for s in (-1, 1))
        lab_in = pic.at(pic.lab, line - 2.5 * normal[:, None])
        clear = pic.at(pic.arm, line + BAND_PX * normal[:, None]) < 0.3
        clear &= pic.at(pic.arm, line) < 0.3
        step = np.clip(np.abs(inn - out).max(-1) / edge_full, 0, 1)
        own = _own(lab_in, ref)
        # the blue stripe runs into the arm there, so the mask reaches past it: where a back's own green shows just inside, nothing is over it
        clear |= (own > 0.5) & (lab_in[..., 1] <= BACK_LAB[1][1])
        w = sides[k] * np.linalg.norm(b - a, axis=1)[:, None] / len(t)
        total += (step * own * clear * w).sum(1)
        weight += (clear * w).sum(1)
        seen += clear.mean(1) * (sides[k] > 0)
        n_side += sides[k] > 0
    return total / np.maximum(weight, 1e-6), seen / n_side


def overlaps(poses, taken):
    """Whether a tile at each of poses (n x 3: x, y, yaw_deg) would lie INTO_M or more into one of `taken` [(xy, yaw_deg)]: two can't. By the axis that parts them best."""
    poses, into = np.atleast_2d(np.asarray(poses, float)), np.zeros(len(np.atleast_2d(poses)), bool)
    half = np.array(config.TILE_FACE_M) / 2

    def sides_of(deg):
        a = np.radians(deg)
        return np.stack([np.stack([np.cos(a), np.sin(a)], -1), np.stack([-np.sin(a), np.cos(a)], -1)], -2)         # along, across
    own = sides_of(poses[:, 2])
    for xy, yaw_deg in taken:
        its = np.broadcast_to(sides_of(yaw_deg), own.shape)
        axes = np.concatenate([own, its], axis=1)
        reach = sum(np.abs(axes @ np.swapaxes(box, 1, 2)) @ half for box in (own, its))
        gap = np.abs(np.einsum("nij,nj->ni", axes, poses[:, :2] - np.asarray(xy, float))) - reach
        into |= gap.max(axis=1) < -INTO_M
    return into


def measure(image_bgr, xy, yaw_deg, intrinsics, T_cam_to_base, up_m=0.0, back=True, sides=(1, 1, 1, 1), reach_m=REACH_M, most_turn_deg=TURN_DEG,
            edge_full=EDGE_FULL, taken=()):
    """The tile that should lie at xy turned yaw_deg, its top up_m higher than a tile's on the mat: {"xy", "yaw_deg", "score", "seen"} as it does lie,
    or {"why"} (with the "score" of the best fit, if any) if the picture doesn't say. sides: how much each counts (its +y long side, near end, -y long side, far end).
    taken: where other tiles are known to lie, [(xy, yaw_deg)]: it isn't looked for on top of them, and its colour can be read off them."""
    frames = image_bgr if isinstance(image_bgr, list) else [image_bgr]
    image = np.mean(np.array(frames, np.float32), axis=0).astype(np.uint8) if len(frames) > 1 else frames[0]
    corners = _outlines([(*xy, yaw_deg)], up_m, intrinsics, T_cam_to_base)[0]
    pic = _Picture(image, corners.mean(axis=0))
    span = BACK_LAB if back else FACE_LAB
    ref = _colour(pic, corners, span)
    for other in taken:         # strayed off its place, there's little of it there: the backs beside it are the same green
        ref = ref if ref is not None else _colour(pic, _outlines([(*other[0], other[1])], up_m, intrinsics, T_cam_to_base)[0], span)
    if ref is None:
        return {"why": "no tile back's green there" if back else "no white face there"}
    xs, ys = (np.arange(-reach_m, reach_m + 1e-9, 0.002) for _ in range(2))
    turns = np.linspace(-most_turn_deg, most_turn_deg, 2 * math.ceil(most_turn_deg / 4) + 1)
    grid = np.array([(xy[0] + dx, xy[1] + dy, yaw_deg + d) for dx in xs for dy in ys for d in turns if math.hypot(dx, dy) <= reach_m])
    if len(taken):
        grid = grid[~overlaps(grid, taken)]
        if not len(grid):
            return {"why": "the tiles beside it leave no room for one there"}
    score, seen = _score(pic, grid, up_m, intrinsics, T_cam_to_base, ref, sides, edge_full)
    score = np.where(seen >= MIN_SEEN, score, 0)
    top = []
    for i in np.argsort(-score)[:60]:                      # a few separate starts, each refined
        if all(math.hypot(*(grid[i, :2] - g[:2])) > 0.004 or abs(grid[i, 2] - g[2]) > 6 for g in top):
            top.append(grid[i])
        if len(top) == 4:
            break
    best = None
    for start in top:
        at, size = start, np.array([0.001, 0.001, 2.0])
        for _ in range(6):
            near = at + np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]) * size
            near[:, 2] = np.clip(near[:, 2], yaw_deg - most_turn_deg, yaw_deg + most_turn_deg)
            s, seen = _score(pic, near, up_m, intrinsics, T_cam_to_base, ref, sides, edge_full)
            if len(taken):
                s = np.where(overlaps(near, taken), 0, s)
            i = int(np.argmax(np.where(seen >= MIN_SEEN, s, 0)))
            if i == 13:
                size = size / 2
            at = near[i]
            got = (float(s[i]), at, float(seen[i]))
        if best is None or got[0] > best[0]:
            best = got
    if best is None or best[0] < MIN_SCORE:
        return {"why": "no clear outline there", **({"score": round(best[0], 3)} if best else {})}
    return {"xy": [float(best[1][0]), float(best[1][1])], "yaw_deg": float(layout.wrap_yaw(best[1][2])), "score": round(best[0], 3), "seen": round(best[2], 2)}


BACK_LAB = ((40, 98, 131), (195, 121, 168))       # OpenCV Lab, any light: the backs read a 111-115; the olive stripe, about as yellow, 128


FACE_LAB = ((140, 116, 108), (255, 136, 140))


def _colour(pic, corners, span):
    """The tile's colour in this light: the median of the pixels within `span` where it should be; None if there are too few."""
    mask = np.zeros(pic.lab.shape[:2], np.uint8)
    middle = corners.mean(axis=0)
    cv2.fillConvexPoly(mask, np.round(middle + 1.2 * (corners - middle) - [pic.u0, pic.v0]).astype(np.int32), 1)
    inside = pic.lab[(mask > 0) & (pic.arm < 0.3)]
    own = inside[((inside >= span[0]) & (inside <= span[1])).all(1)]
    return np.median(own, axis=0) if len(own) >= 0.25 * mask.sum() else None


# --- what the pick does with it ---

FRAMES = 5                              # pictures averaged for one reading
TURN_ACTS_DEG = {True: 7.0, False: 8.0}         # face down, face up: a turn under this is within what a reading is out by, and costs the pick nothing
CLEARLY = 0.12                          # a crosswise fit has to beat the one near the layout's turn by this: straight tiles have fitted crosswise by up to 0.11 more
TURN_SEEN = 0.7                         # of the outline has to show for its turn to be believed
ZONE_REACH_M = 0.028                    # the drop zone's tile, set down from the wall's stations, landed an estimated 14-18 mm off: past REACH_M, and all 5 the camera couldn't
                                        # place in face-down play were there (to 2026-12-29). Safe this far only with the tiles beside it ruled out (measure's taken)
FAR_SCORE = 0.7                         # and past REACH_M the outline has to fit this well: seven strayed tiles fitted 0.74 up, an erased one's empty place once 0.60
HOVER_OVER_M = 0.008                    # further off than this, the hover starts over the tile itself
JAWS_INTO_M = 0.003                     # the jaws' box may lie this far into a tile beside it before a person is asked: it's off the meshes, not measured
EITHER_WAY = 0.05                       # any_turn: the two ways a tile could lie have to fit this much apart. On 154 backs and 64 faces of 2026-12-10 to 12-27 it never
                                        # took a back for crosswise, and a face twice, by 0.02 and 0.04
FLAT_AGREES_M = 0.008                   # a reading further than this from where the scan saw the tile is of something else
FACE_REACH_M = 0.005                    # a white face on white stripes: looked for only right where the detector's box is
WALL_LOOKS_M = (0.0, 0.015, -0.015, 0.03, -0.03)         # across the wall, where it's looked for: past the first only to tell a person how far to move it
WALL_ACTS_M, WALL_MOST_M = 0.004, 0.008         # across the wall: a stray under the first is left alone; over the second (10 mm to the left is out of reach) a person straightens it


WALL_ALONG_ACTS_M, WALL_ALONG_MOST_M = 0.003, 0.010        # along it: the jaws leave 7.5 mm of the tile clear at each end before the next column's; a reading is out by
                                                          # up to 2 mm. Both ways are in the scripted pick's reach at every stray across that's gone for


WALL_LEFT_MOST_M = {"L3": 0.004}        # stations with less room than that to the left, away from the hand: the scripted pick can't lift further out
WALL_ROW, WALL_ROW_LOOK_M = ("F4", "F5", "F6", "F7", "F8", "F9", "F3"), 0.025     # stations 51 mm apart: a tile read further off than this is the next one's
WALL_ASIDE_AT = ("L2", "L3")            # the folded arm hides their near end, so it swings aside for the picture (Arm.step_aside). It's clear of the others', which it would cover aside
WALL_ALONG_AT = (*WALL_ASIDE_AT, *WALL_ROW, "R2")        # the stations read along the wall (near_end)
FLAT_NEARER_M, FLAT_NEARER_AT = 0.005, (*WALL_ROW, "R2")     # a flat tile there is aimed at this much nearer the robot than it lies: the jaws closed 6 mm (standard error 1) too
                                        # far out on the 10 flat tiles of 20261229_221602_wall by how they hung in the jaws, and about right on tiles from stacks


def flat(frames, tile_xy, yaw_deg, back, intrinsics, T_cam_to_base, saved=False, reach_m=None, taken=()):
    """How a tile lies flat on the mat where the scan saw it (tile_xy), the layout having it at yaw_deg: {"yaw_deg": what to aim by, "turned_deg": how far that
    is off the layout's, "aim_xy": the place to aim at, "read": measure's, with "past" for one turned further than is looked for: not to be picked by the layout}.
    aim_xy is the outline's own place for a back that's clearly read, in every script (until 2026-12-29 the bench went by the scan's, 0.5-1.3 mm further from the robot, 83 tiles), else tile_xy. A face's
    is tile_xy: white on white stripes, its outline isn't trusted for a place.
    saved: the scan didn't see it, and tile_xy is only its spot's saved place: then where it's read is "xy" too, up to REACH_M off (None: not read).
    reach_m: look this far instead; taken: where the tiles beside it lie (measure)."""
    reach_m = reach_m or (REACH_M if back else FACE_REACH_M)
    agrees_m = max(reach_m, REACH_M) + 0.002 if saved else FLAT_AGREES_M
    read = measure(frames, tile_xy, yaw_deg, intrinsics, T_cam_to_base, back=back, reach_m=reach_m, taken=taken)
    # the other ways it could lie, crosswise say, always asked too: one can pass for a tile near the layout's turn, only not as well
    other = measure(frames, tile_xy, yaw_deg + 90.0, intrinsics, T_cam_to_base, back=back, reach_m=reach_m, taken=taken, most_turn_deg=90.0 - TURN_DEG)

    def off(r):
        return abs(layout.wrap_yaw(r["yaw_deg"] - yaw_deg))
    why, near = read.get("why", "the outline found is of something beside it"), read.get("score", 0.0)       # near: one too poor to read, or half hidden, still counts against crosswise
    beside = "xy" in read and math.dist(read["xy"], tile_xy) > agrees_m
    read, other = (r if "xy" in r and math.dist(r["xy"], tile_xy) <= agrees_m else None for r in (read, other))
    if reach_m > REACH_M:
        weak = [r is not None and math.dist(r["xy"], tile_xy) > REACH_M and r["score"] < FAR_SCORE for r in (read, other)]
        if beside or weak[0]:           # not to be believed that far off: one nearer may fit nearly as well. At the edge of that look it's only the far one, cut short
            got = flat(frames, tile_xy, yaw_deg, back, intrinsics, T_cam_to_base, saved, REACH_M, taken)
            edge = got["xy"] is not None and math.dist(got["xy"], tile_xy) > REACH_M - 0.002
            return {"yaw_deg": yaw_deg, "turned_deg": 0.0, "xy": None, "aim_xy": [float(v) for v in tile_xy], "read": {"why": "no clear outline there"}} if edge else got
        other = None if weak[1] else other
    if beside:              # but not another tile's
        near = 0.0
    hidden = [r is not None and r["seen"] < TURN_SEEN for r in (read, other)]
    if hidden[1]:           # an outline half under the arm is scored on what shows, so it never overrules
        other = None
    place = read["xy"] if saved and read is not None and not hidden[0] else None         # good even where the turn isn't; half hidden, it can slide along the side that is
    aim_xy = [float(v) for v in (read["xy"] if back and read is not None and not hidden[0] else tile_xy)]
    crosswise = other is not None and other["score"] - near > CLEARLY
    close = other is not None and read is not None and not crosswise and other["score"] > read["score"]
    if crosswise:
        read = {"why": f"it's turned about {off(other):.0f} degrees", "past": True}
    elif read is None:
        read = {"why": "too much of it is hidden" if hidden[1] else why}
    elif hidden[0]:
        read = {"why": "too much of it is hidden"}
    elif off(read) > TURN_DEG - 1:              # at the edge of the first search: it may be turned any amount more
        read = {"why": f"it's turned about {off(read):.0f} degrees or more", "past": True}
    elif close:                                 # nothing to turn by; and not to be picked as laid if both say it isn't
        read = {"why": "it could lie either of two ways", **({"past": True} if off(read) >= TURN_ACTS_DEG[back] else {})}
    turned = layout.wrap_yaw(read["yaw_deg"] - yaw_deg) if "xy" in read else 0.0
    turned = turned if abs(turned) >= TURN_ACTS_DEG[back] else 0.0
    return {"yaw_deg": yaw_deg + turned, "turned_deg": turned, "xy": place, "aim_xy": aim_xy, "read": read}


def any_turn(frames, tile_xy, back, intrinsics, T_cam_to_base, saved=False):
    """flat, for a tile laid with no layout to say how: every turn is looked for, and its "yaw_deg" is the tile's own, within 90 degrees either way ("turned_deg" the same,
    off square to the robot), "aim_xy" the place to aim at: the outline's for a back, or for any tile the scan missed (saved). One that can't be read, or could lie either of two ways, has "past": there's nothing to go by instead."""
    reach_m, agrees_m = REACH_M if back else FACE_REACH_M, REACH_M + 0.002 if saved else FLAT_AGREES_M
    reads = [measure(frames, tile_xy, yaw, intrinsics, T_cam_to_base, back=back, reach_m=reach_m, most_turn_deg=turn) for yaw, turn in ((0.0, TURN_DEG), (90.0, 90.0 - TURN_DEG))]
    best, other = sorted(reads, key=lambda r: -r.get("score", 0.0))
    why = best.get("why")
    if why is None and math.dist(best["xy"], tile_xy) > agrees_m:
        why = "the outline found is of something beside it"
    elif why is None and best["seen"] < TURN_SEEN:
        why = "too much of it is hidden"
    elif why is None and best["score"] - other.get("score", 0.0) < EITHER_WAY and not ("xy" in other and abs(layout.wrap_yaw(best["yaw_deg"] - other["yaw_deg"])) < 10):
        why = "it could lie either of two ways"         # not where both searches end, on the same turn
    if why:
        return {"yaw_deg": 0.0, "turned_deg": 0.0, "xy": None, "read": {"why": why, "past": True}}
    return {"yaw_deg": best["yaw_deg"], "turned_deg": best["yaw_deg"], "xy": best["xy"] if saved else None, "aim_xy": [float(v) for v in (best["xy"] if back or saved else tile_xy)], "read": best}


NEAR_LOOK_M, NEAR_STEP_M = 0.022, 0.0005         # the near end is looked for this far each way along the wall: the next stack's looks the same, 35 mm on
NEAR_SEEN, NEAR_SCORE = 0.8, 0.45       # so much of it has to be off the arm, and this clear
NEARER_GREEN = 0.5                      # a back one tile nearer covers over half of the middle of its place
HAND_END_M = 0.029                      # the hand's own tiles end 32 mm nearer the robot than a station of WALL_ROW: a back past this may be one of them


def near_end(frames, xy, yaw_deg, up_m, intrinsics, T_cam_to_base, by_arm=True, by_hand=False):
    """How far along the wall (m, + away from the robot) its nearest stack stands from xy: {"along_m", "score"} or {"why"} ("nearer": a stack pushed too far). By its near end alone,
    where the back's green stops and the mat, or the stack's own white, starts. The other ends touch the next tile, green to green, and say little.
    by_arm: the folded arm may hide it. Elsewhere it hides nothing: two of the mat's stripes side by side are taken for it (7 of 20 tries of 20261229_221602_wall).
    by_hand: the hand's tiles lie just nearer the robot, and aren't a stack pushed too far."""
    image = np.mean(np.array(frames, np.float32), axis=0).astype(np.uint8)
    corners = _outlines([(*xy, yaw_deg)], up_m, intrinsics, T_cam_to_base)[0]
    pic = _Picture(image, corners.mean(axis=0), half=70)
    ref = _colour(pic, corners, BACK_LAB)
    if ref is None:
        return {"why": "no tile back's green there"}
    a, off = math.radians(yaw_deg), np.arange(-NEAR_LOOK_M, NEAR_LOOK_M + 1e-9, NEAR_STEP_M)
    ends = _outlines(np.stack([xy[0] + off * math.cos(a), xy[1] + off * math.sin(a), np.full(len(off), yaw_deg)], -1), up_m, intrinsics, T_cam_to_base)
    left, right = ends[:, 1], ends[:, 2]           # tile_corners' order: the near end's two
    line = left[:, None] + np.linspace(0.15, 0.85, 16)[None, :, None] * (right - left)[:, None]
    out = left - ends[:, 0]
    out = (out / np.linalg.norm(out, axis=1, keepdims=True))[:, None]
    clear = (pic.at(pic.arm, line) < 0.3) & (pic.at(pic.arm, line + 3 * out) < 0.3) | (not by_arm)
    step = np.clip(np.abs(pic.at(pic.crop, line - BAND_PX * out) - pic.at(pic.crop, line + BAND_PX * out)).max(-1) / WALL_EDGE_FULL, 0, 1)
    inside = np.minimum(_own(pic.at(pic.lab, line - 2.5 * out), ref), _own(pic.at(pic.lab, line - 8 * out), ref))       # a tile's, not a thin green line's
    outside = _own(pic.at(pic.lab, line + 2.5 * out), ref)
    score = (step * inside * (1 - outside) * clear).sum(1) / np.maximum(clear.sum(1), 1)
    score = np.where(clear.mean(1) >= NEAR_SEEN, score, 0)
    good = np.flatnonzero(score >= max(NEAR_SCORE, 0.75 * score.max()))           # the one nearest the robot, and with nothing hidden before it: past the arm it'd be another stack's
    if len(good) and clear[:good[0]].mean(1).min(initial=1.0) < NEAR_SEEN:
        good = []
    i = int(good[0] + np.argmax(score[good[0]:good[0] + 6])) if len(good) else int(np.argmax(score))
    if not len(good):
        return {"why": "its near end is hidden or unclear", "score": round(float(score[i]), 3)}
    length = config.TILE_FACE_M[0]           # a back one tile nearer the robot than the one whose end that is: that's the nearest stack, pushed too far
    last = off[i] - 0.75 * length           # the middle half of its place, from the found end less a quarter tile (a stack's own side shows there)
    first = max(last - 0.5 * length, -HAND_END_M if by_hand else -1.0)
    if last - first > 0.002:
        place = _outlines([((xy[0] + at * math.cos(a)), (xy[1] + at * math.sin(a)), yaw_deg) for at in np.linspace(first, last, 7)], up_m, intrinsics, T_cam_to_base)
        middle, wide = place.mean(axis=1), place[:, 0] - place[:, 3]
        inner = middle[:, None] + np.linspace(-0.3, 0.3, 7)[None, :, None] * wide[:, None]
        green = (_own(pic.at(pic.lab, inner), ref) > 0.5).mean(axis=1)
        if green.mean() > NEARER_GREEN and (not by_hand or green[-1] > NEARER_GREEN):           # up to the found end: one of the hand's that strayed out leaves a gap there
            return {"why": "another stack stands nearer the robot", "nearer": True, "score": round(float(score[i]), 3)}
    top = np.flatnonzero(score >= 0.9 * score[i])           # the middle of the peak
    top = top[np.abs(off[top] - off[i]) <= 0.003]
    return {"along_m": float(np.average(off[top], weights=score[top])), "score": round(float(score[i]), 3)}


def station_aim(station, layer):
    """Where the scripted pick goes for a tile standing right on its station: a flat one FLAT_NEARER_M nearer the robot."""
    a, nearer = math.radians(station.get("yaw_deg") or 0.0), FLAT_NEARER_M if layer == "flat" and station["id"] in FLAT_NEARER_AT else 0.0
    return [float(station["xy"][0] - nearer * math.cos(a)), float(station["xy"][1] - nearer * math.sin(a))]


STANDS = 0.6            # this much of a station's middle green: something stands there. On 51 pictures with the arm folded after a draw at L2 (20261226 to 20261229): 21 of the 22
                        # emptied stations had 0.31 or less at a stack's height (the other still had its tile) and 0.5 at one tile's, the next stack a tile further on; 28 of 29 stacks had 0.72 or more


def stands(frame, station, layer, intrinsics, T_cam_to_base):
    """Whether a tile back shows on the station at `layer`'s height, with the arm folded too: only whether, not how it lies (wall)."""
    corners = _outlines([(*station["xy"], station.get("yaw_deg") or 0.0)], config.TILE_THICKNESS_M if layer == "top" else 0.0, intrinsics, T_cam_to_base)[0]
    along, across = np.meshgrid(np.linspace(0.13, 0.79, 15), np.linspace(0.13, 0.87, 11), indexing="ij")     # from its near end: short of the far one, where the next stack's may reach
    left, right = corners[1] + along[..., None] * (corners[0] - corners[1]), corners[2] + along[..., None] * (corners[3] - corners[2])
    points = left + across[..., None] * (right - left)
    pic = _Picture(frame, corners.mean(axis=0))
    lab = pic.at(pic.lab, points)
    green = ((lab >= BACK_LAB[0]) & (lab <= BACK_LAB[1])).all(-1)
    clear = green | (pic.at(pic.arm, points) < 0.3)
    return bool(clear.mean() >= 0.5 and green.sum() >= STANDS * clear.sum())


def alone(frame, station, layer, intrinsics, T_cam_to_base):
    """Whether a tile stands on the station and none a tile nearer the robot, a wall pushed too far (none of those 51 pictures had one there, and none was taken for it)."""
    a, length = math.radians(station.get("yaw_deg") or 0.0), config.TILE_FACE_M[0]
    nearer = {**station, "xy": [station["xy"][0] - length * math.cos(a), station["xy"][1] - length * math.sin(a)]}
    return stands(frame, station, layer, intrinsics, T_cam_to_base) and not any(stands(frame, nearer, level, intrinsics, T_cam_to_base) for level in ("top", "bottom"))


def wall(frames, station, layer, intrinsics, T_cam_to_base):
    """Where the wall's nearest stack stands against its station: {"xy": what to aim at (FLAT_NEARER_M in it), "across_m", "along_m": how far it strays across the wall and along it
    (+ away from the robot; None: not read, as at every station outside WALL_ALONG_AT), "far": too far to go for, "read": measure's, "near": near_end's}. Along is read off the near end, which the parked
    arm hides: take the pictures with Arm.step_aside at WALL_ASIDE_AT. measure's own place along the wall is a guess, up to 25 mm out with that end hidden. It can't tell a top tile from the one under it: which there is, the draw says."""
    top, x_y, yaw = layer == "top", station["xy"], station.get("yaw_deg") or 0.0
    a = math.radians(yaw)
    side, out = np.array([-math.sin(a), math.cos(a)]), np.array([math.cos(a), math.sin(a)])
    base = np.array(station_aim(station, layer))
    first = None
    for look in WALL_LOOKS_M:
        read = measure(frames, [float(v) for v in np.array(x_y) + look * side], yaw, intrinsics, T_cam_to_base, up_m=config.TILE_THICKNESS_M if top else 0.0,
                       sides=(1, 0.6, 1, 0.6 if top else 0), most_turn_deg=5.0, edge_full=WALL_EDGE_FULL)
        if "xy" in read and station["id"] in WALL_ROW and abs(float(side @ (np.array(read["xy"]) - x_y))) > WALL_ROW_LOOK_M:
            read = {"why": "the nearest tile it finds is at the next station"}
        first = first or read
        if "xy" in read:
            break
    if "xy" not in read:
        return {"xy": [float(v) for v in base], "across_m": None, "along_m": None, "far": False, "read": first}
    across = float(side @ (np.array(read["xy"]) - x_y))
    far = across > WALL_LEFT_MOST_M.get(station["id"], WALL_MOST_M) or across < -WALL_MOST_M
    moved = across if WALL_ACTS_M <= abs(across) and not far else 0.0
    near = {"why": "not read at this station"} if station["id"] not in WALL_ALONG_AT else near_end(frames, [float(v) for v in np.array(x_y) + across * side], yaw, config.TILE_THICKNESS_M if top else 0.0, intrinsics, T_cam_to_base,
                                                                                                       by_arm=station["id"] in WALL_ASIDE_AT, by_hand=station["id"] in WALL_ROW)
    along = near.get("along_m")
    far = far or along is not None and abs(along) > WALL_ALONG_MOST_M
    on = along if along is not None and abs(along) >= WALL_ALONG_ACTS_M else 0.0
    aim = base + (0.0 if far else moved) * side + (0.0 if far else on) * out
    return {"xy": [float(v) for v in aim], "across_m": across, "along_m": along, "far": far, "read": read, "near": near}


def pictures(camera):
    return [camera.snapshot() for _ in range(FRAMES)]
