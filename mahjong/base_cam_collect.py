"""The arm collects the base camera's training photos (docs/face_down_plan.md, tests 1b and 2): it picks up a face-down
tile a person laid at a layout spot, holds it up to the base camera at a taught pose, saves frames, and sets it back down.

The logic that needs no hardware lives here, so it can be tested: which tiles still need photos (`wanted`, from the holds
already in the hold-up sessions), the poses a hold visits (`read_poses`) and how each is nudged (`jitter`), and the
`holdup_shot` events the other hold-up scripts already read. scripts/base_cam_collect.py moves the arm.

A hold is one pickup: the arm visits every chosen pose with the same tile in the jaws, so the photos of a hold differ in
pose but share the grip, and `base_cam_train.py` keeps a hold whole on one side of its train / test split. Holds count, not
frames: the frames of one pose are near-copies.

Which way up the base camera sees a tile is decided by how a person laid it (the arm can't turn it) and by the pose, so
nobody can say beforehand. A person lays a tile one of two ways, `as_layout` (where the layout's face-up tile would be, the
top of its picture at the same end, flipped sideways about its long edge) or `rotated` (that, turned 180 degrees on the mat),
and says once per session what the first photo shows. `upright` and `turned` then mean what the camera sees (the picture reads
right way up, or upside down in the frame), which is what base_cam_train.py and the reader mean by them.
"""
import random
from collections import defaultdict

from . import base_cam, camera_poses, config, detector
from .session import read_events

# The saved poses a held tile is shown at, in order, by every script that reads or photographs one. base_view_1 to 4 were taught
# before the arm was moved ~110mm forward on its base (2026-12-10) and no longer face the camera from there; they stay saved
# because the reader's older photos are cropped by their tile boxes. 5 is from 2026-12-27; 6 and 7 (2026-12-29) show the same tile
# from two more angles, and base_cam.read_held adds up the reader's confidence over them. The first one is wall_test.py's.
# After the arm moves again: teach poses, name them here.
READ_POSES = ("base_view_5", "base_view_6", "base_view_7")
DEFAULT_TARGET_HOLDS = 6        # holds per tile and way up the shortfall is measured against
DEFAULT_TILES = tuple(detector.TILE_NAMES)      # every tile, flowers too (the owner's choice, 2026-11-11): the short ones first
JITTER_JOINTS = ("shoulder_pan", "wrist_flex", "wrist_roll")     # nudged between holds; lift and elbow set the distance
DEFAULT_JITTER_DEG = 2.0


def interleaved(session_dir):
    """Whether a hold-up session was collected the interleaved way (several tiles, one per spot, moved between arrangements):
    the only way whose holds a reader can be trained on. Earlier ones (by hand, or the arm a tile at a time, 2026-11-05/06) let
    the scene name the tile, so they aren't counted, and the reader was never trained on them."""
    return any(e["type"] == "holdup_conditions" and e.get("order") == "interleaved" for e in read_events(session_dir))


PLAY_KIND = "play_fd"       # play_face_down.py's sessions: each hold a different tile, from the wall or a slot
PLAY_KINDS = (PLAY_KIND, "match")       # and play_match.py's


def counted_sessions(sessions_dir=None):
    """(the real hold-up sessions that count, the real ones left out): interleaved hold-up sessions (`interleaved`), and
    face-down play's, whose holds count only once a person has reviewed them (base_cam.not_yet_reviewed)."""
    folder = sessions_dir or config.SESSIONS
    real = [s for s in sorted(folder.glob("*_holdup")) if not base_cam.is_sim(s)]
    counted = [s for s in real if interleaved(s)]
    played = [s for s in sorted(f for kind in PLAY_KINDS for f in folder.glob(f"*_{kind}")) if not base_cam.is_sim(s)]
    return sorted(counted + played, key=lambda s: s.name), [s for s in real if s not in counted]


def hold_counts(sessions_dir=None, review=None):
    """{(tile, kind): distinct holds} over every real, interleaved hold-up session (`interleaved`); simulated ones don't count.
    By a person's review (base_cam.rows): a hold renamed counts under its right name, one whose photos are all wrong not at all."""
    return {key: len(v["holds"]) for key, v in _tallies(sessions_dir, review).items()}


WAITING = "waiting"         # _tallies: holds from play no one has reviewed, by the name they were filed under


def _tallies(sessions_dir, review):
    review = base_cam.load_review() if review is None else review
    seen = defaultdict(lambda: {"holds": set(), "photos": 0, "reviewed": 0, "sessions": set(), "daylight": defaultdict(set)})
    for session in counted_sessions(sessions_dir)[0]:
        for row in base_cam.rows(session, review):
            if row["hold"] is None:         # a fixed-distance session from before holds: nothing to count
                continue
            t = seen[(row["truth"], row["kind"])]
            hold = (row["session"], row["shot"])        # by shot: a renamed hold's number can be one the right name has too
            t["holds"].add(hold)
            t["photos"] += 1
            t["reviewed"] += row["reviewed"]
            t["sessions"].add(row["session"])
            t["daylight"][row["daylight"] or "unknown"].add(hold)
        for shot, name in base_cam.waiting_for_review(session, review).items():
            seen[(name, WAITING)]["holds"].add((session.name, shot))
    return seen


def tile_counts(sessions_dir=None, review=None, tiles=DEFAULT_TILES, kinds=base_cam.KINDS):
    """{tile: {"holds": {kind: n}, "play_holds" (reviewed holds from play, way up unknown), "waiting" (play holds filed under it,
    not reviewed yet), "photos", "reviewed" (photos a person has looked at), "sessions", "daylight": {bright / dim / none: holds}}} for
    every tile in `tiles`, 0s for one never collected: how well each is represented in what the reader trains on."""
    tallies = _tallies(sessions_dir, review)
    out = {}
    for tile in tiles:
        parts = [tallies[(tile, k)] for k in (*kinds, base_cam.UNKNOWN_KIND) if (tile, k) in tallies]
        out[tile] = {"holds": {k: len(tallies[(tile, k)]["holds"]) if (tile, k) in tallies else 0 for k in kinds},
                     "play_holds": len(tallies[(tile, base_cam.UNKNOWN_KIND)]["holds"]) if (tile, base_cam.UNKNOWN_KIND) in tallies else 0,
                     "waiting": len(tallies[(tile, WAITING)]["holds"]) if (tile, WAITING) in tallies else 0,
                     "photos": sum(p["photos"] for p in parts), "reviewed": sum(p["reviewed"] for p in parts),
                     "sessions": len(set().union(*(p["sessions"] for p in parts))),
                     "daylight": {light: sum(len(p["daylight"].get(light, ())) for p in parts)
                                  for light in sorted({light for p in parts for light in p["daylight"]})}}
    return out


def wanted(tiles, counts, target=DEFAULT_TARGET_HOLDS, kinds=base_cam.KINDS):
    """What to collect next: [{"tile", "kind", "missing"}], the tile furthest short first (both ways up of a tile together,
    so a person lays one tile and turns it round). Tiles at `target` holds in every way up are left out."""
    short = {t: {k: max(0, target - counts.get((t, k), 0)) for k in kinds} for t in tiles}
    order = sorted((t for t in tiles if sum(short[t].values())), key=lambda t: -sum(short[t].values()))
    return [{"tile": t, "kind": k, "missing": short[t][k]} for t in order for k in kinds if short[t][k]]


LAYINGS = ("as_layout", "rotated")      # the two ways a person lays a tile face down; which way up each shows is learned


# The order tiles are laid in on the layout: the far row from its middle out, so up to 7 have nothing in front of or behind them, then the near row.
# Every one of them held on 2026-12-27 to 30 (the default policy, 3 or more pickups each).
SPOT_ORDER = ("S5", "S7", "S9", "S3", "S11", "S1", "S13", "S8", "S6", "S10", "S4", "S12", "S2", "S14")


def default_spots(layout_spots):
    """The spots of a layout tiles are laid on, in order: SPOT_ORDER's, then any others it has."""
    return [s for s in SPOT_ORDER if s in layout_spots] + [s for s in layout_spots if s not in SPOT_ORDER]


def tile_groups(wanted_rows, tiles, size):
    """The tiles laid together, up to `size` (one per spot), furthest short first. No tile is collected alone: a last group of one takes a
    tile from the group before, or failing that is laid with another from `tiles` (one already at target first)."""
    short = list(dict.fromkeys(w["tile"] for w in wanted_rows))
    groups = [short[i:i + size] for i in range(0, len(short), size)]
    if groups and size > 1 and len(groups[-1]) == 1:
        last = groups[-1]
        if len(groups) > 1 and size > 2:
            last.insert(0, groups[-2].pop())
        else:
            last += ([t for t in tiles if t not in short] + [t for t in short if t not in last])[:1]
    return groups


def arrangements(wanted_rows, tiles, n_spots):
    """What to lay, in order: [{"tiles": one per spot, "missing": {tile: {way up: holds it still needs}}}]. Collected one
    tile at a time, a tile's holds came in a row, and the light and whoever was in view named it better than its face did (2026-11-06: 99%
    with the tile blacked out). So a group is laid one per spot and holds of different tiles alternate (next_round).
    A group stays where it's laid, and is turned round once. Until 2026-12-30 every tile was also moved to every spot, but the crop the
    reader sees at the poses in READ_POSES ends above the mat, and with the tile greyed out it named the spot no better than a guess
    (22 of 54 holds, 18 by chance). Poses that see the mat would need the moving back."""
    missing, out = {(w["tile"], w["kind"]): w["missing"] for w in wanted_rows}, []
    for group in tile_groups(wanted_rows, tiles, min(n_spots, len(tiles))):
        out.append({"tiles": group, "missing": {t: {k: missing.get((t, k), 0) for k in base_cam.KINDS} for t in group}})
        missing = {at: n for at, n in missing.items() if at[0] not in group}        # laid again beside a later one, a tile isn't short any more
    return out


def rounds_for(missing, laying, view_map=None, most=None):
    """How many times a tile is picked up laid this way, at most `most`. Until the session's first photo says which way up
    a laying shows (view_map), it's what the way up furthest short needs."""
    need = missing[view_map[laying]] if view_map else max(missing.values())
    return need if most is None else min(need, most)


def next_round(laid, short, last=None, n=0):
    """The tiles to pick next, in order: the laid ones still `short`. When that's one tile, another of `laid` is picked with it, a different one
    each round `n`, so its holds never come in a row (`last`: the tile picked last)."""
    due = [t for t in laid if t in short]
    others = [t for t in laid if t not in due]
    if len(due) == 1 and others:
        other = others[n % len(others)]
        return [other, *due] if last == due[0] else [*due, other]
    return due


def read_poses():
    """READ_POSES, checked: one that isn't saved stops the script here, before any hardware."""
    for name in READ_POSES:
        camera_poses.get(name)
    return list(READ_POSES)


def no_box_problem(poses, boxes):
    """Why the reader can't read a tile held at `poses`, or "" if it can: with no tile box at any of them it has nothing to crop."""
    return "" if any(name in boxes for name in poses) else _no_box(poses)


def unused_poses(poses, boxes):
    """Which of `poses` don't count toward a name though others do, or "": base_cam.read_held leaves out a photo with no tile box,
    so without this a pose would be visited for every tile and never read."""
    missing = [name for name in poses if name not in boxes]
    return _no_box(missing) if missing and len(missing) < len(poses) else ""


def _no_box(poses):
    return (f"{', '.join(poses)} has no tile box, so the reader can't read a tile held there. Photograph a few tiles there "
            "(base_cam_collect.py --tiles 1B,EW,7C --rounds 3 --target-holds 99), then draw the box: "
            "base_cam_train.py --mark-boxes --sessions sessions/<that session>")


def jitter(pose, rng, deg=DEFAULT_JITTER_DEG):
    """A copy of the five-joint `pose` with pan, wrist flex and wrist roll each moved by up to ±`deg` degrees."""
    out = {j: float(pose[j]) for j in config.ARM_JOINTS}
    if deg:
        for joint in JITTER_JOINTS:
            out[joint] += rng.uniform(-deg, deg)
    return out


def learn_view(laying, seen):
    """{laying: way up} from one answer: this laying showed `seen` ("upright" or "turned"); the other laying shows the other."""
    other = base_cam.KINDS[1 - base_cam.KINDS.index(seen)]
    return {laying: seen, LAYINGS[1 - LAYINGS.index(laying)]: other}


def top_end_sign(laying, layout_top="far"):
    """+1 if the top of the tile's picture goes at the spot's far (+x, away from the robot) end, -1 at the near end:
    `as_layout` puts it where the layout's face-up tile has it (`layout_top`), `rotated` at the other end."""
    far = layout_top == "far"
    return 1 if far == (laying == "as_layout") else -1


TOP_TILE_COLOUR = (0, 220, 255)


def mark_top(out, spot, intrinsics, T_cam_to_base, sign, word=True):
    """Draws the end of `spot` where the top of the tile's picture goes, thick and labelled TOP (sign 1 the far end, -1 the near one).
    word=False: no label (two rows of tiles leave no room for one)."""
    import cv2
    import numpy as np
    from . import layout
    corners = layout.table_to_pixel(layout.tile_corners(*spot["xy"], spot.get("yaw_deg", 0.0)), intrinsics, T_cam_to_base)
    a, b = (corners[0], corners[3]) if sign > 0 else (corners[1], corners[2])       # tile_corners: +x end is 0 -> 3
    cv2.line(out, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), (0, 220, 255), 4)
    if not word:
        return
    mid = (a + b) / 2
    label = mid + (mid - corners.mean(axis=0)) * 0.9
    cv2.putText(out, "TOP", (int(label[0]) - 14, int(label[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2)


def guide_frame(image, spot, intrinsics, T_cam_to_base, text, sign, stacked=False):
    """The RealSense frame with the target spot's outline (green), the short end where the top of the picture goes drawn
    thick and labelled TOP (sign 1 or -1; None when which way up doesn't matter: no mark), and `text` along the top, one
    line per newline: what a person lines the tile up with. The detector can't see a face-down
    tile, so nothing here says whether it is placed: it is by eye, as the layout script says when it has no yaw.
    stacked: the top tile of two is outlined too, in yellow. To the camera it stands several mm from the one under it, and a stack lined up by its top
    on the bottom tile's outline stood 5 mm too near the robot (20261229_221602_wall)."""
    import cv2
    from . import layout
    out = layout.draw(image, [spot], intrinsics, T_cam_to_base, states={spot["id"]: "ok"})
    if stacked:
        layout.outline(out, spot, intrinsics, T_cam_to_base, TOP_TILE_COLOUR, up_m=config.TILE_THICKNESS_M)
        text += "\nGreen outline: the bottom tile. Yellow: the top tile"          # up here: the side view covers the bottom left
    if sign is not None:
        mark_top(out, spot, intrinsics, T_cam_to_base, sign)
    lines = text.split("\n")
    cv2.rectangle(out, (0, 0), (out.shape[1], 10 + 26 * len(lines)), (0, 0, 0), -1)         # the mat is pale and striped: white text needs a ground
    for i, line in enumerate(lines):
        cv2.putText(out, line, (10, 25 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(out, "Space/Enter: laid, go    s: skip    q: quit    (here or in the terminal)", (10, out.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1)
    return out


def lay_text(laying):
    """How a person lays every tile: face down on its spot, one of the two ways."""
    turn = "" if laying == "as_layout" else ", then turned 180 degrees on the mat (its picture's top at the other end)"
    return ("FACE DOWN, each where the layout's face-up tile would be, the top of its picture at the same end, flipped sideways about its long "
            f"edge so its long side stays along the robot's x axis{turn}")


def mark_tiles(out, laid, intrinsics, T_cam_to_base, sign):
    """Draws every (spot, tile) of `laid` on the frame: its outline, its name in it, and the end the top of its picture goes."""
    import cv2
    from . import layout
    for spot, tile in laid:
        u, v = layout.outline(out, spot, intrinsics, T_cam_to_base, (0, 200, 0)).mean(axis=0)
        mark_top(out, spot, intrinsics, T_cam_to_base, sign, word=len(laid) == 1)
        for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):        # a dark edge: the mat is pale
            cv2.putText(out, tile, (int(u) - 9, int(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, thick, cv2.LINE_AA)


def shot_event(tile, kind, hold, files, frame_poses, **extra):
    """The fields of a `holdup_shot` event (what base_cam.rows reads) plus where it came from: by the arm, and each frame's pose."""
    return {"tile": tile, "kind": kind, "hold": hold, "files": files, "frame_poses": frame_poses, "source": "arm", **extra}


def rng_for(seed):
    return random.Random(seed)
