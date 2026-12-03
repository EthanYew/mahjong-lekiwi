"""One reward for a pickup attempt, for HIL-SERL: 1 only if the tile came up held and fine in the jaws and nothing else was
disturbed; 0 if it didn't; None when the attempt can't be judged, so that it isn't learned from either way.

Given once, at the end of the attempt (HIL-SERL's sparse reward), from:
- the gripper and the lift: the tile held (arm.holds_tile) and lifted when the attempt stopped;
- the held-tile measure (mahjong/held_tile.py): low or high is 0. Shallow isn't scored (owner, 2026-11-30);
- the scans before and after: a neighbour that moved or turned (interventions.scene_diff, KNOCK_M; within NEIGHBOUR_M) is 0. A tile only gone
  from or new to a scan is not counted: the detector misses tiles for a scan or two;
- a person's keys during the attempt (interventions.KEYS), which count even where the scans saw nothing: `b` bumped
  another tile, `p` pushed or turned the tile it was picking up, `e` closed too early are 0; `r` (moved a tile by hand)
  makes the scans useless, so the attempt isn't judged, and neither is one keyed `x` (training only: a person said not to
  learn from it, interventions.TRAINING_KEYS). The grip keys `d` / `u` / `s` are not used: the measure decides.

The keys are not a backup: they are how bumps are seen at all. Replayed over 183 face-down v13 bench pickups (2026-11-17
to 11-29), the scans saw a neighbour move or turn in none of the 11 a person keyed `b` (touches under KNOCK_M), and in 2
nobody keyed. Training with no one keying would reward bumping.
"""
from dataclasses import dataclass

from . import held_tile, interventions

FAILING_KEYS = ("collided", "pushed_target", "closed_early")
UNJUDGEABLE_KEYS = (interventions.BY_HAND, interventions.DONT_LEARN)    # x: a person said not to learn from it


@dataclass(frozen=True)
class Reward:
    value: float | None           # 1.0, 0.0, or None: not to be learned from
    reasons: tuple                # why it isn't 1


def disturbed(before, after, target_xy):
    """Neighbours of the tile at target_xy that moved or turned between two scans' tile lists, as text. A neighbour is
    within interventions.NEIGHBOUR_M, as the bench asks about: further off, a change is mostly the detector's (a box that
    flickers by a few px), and nobody is asked."""
    diff = interventions.scene_diff(before, after, ignore=[target_xy])
    diff, _ = interventions.split(diff, lambda k, c: interventions.near_any(c, [target_xy], interventions.NEIGHBOUR_M))
    return ([f"{m['tile_name']} at {m['from'][0]:.3f}, {m['from'][1]:+.3f} moved {m['moved_m'] * 1000:.0f}mm" for m in diff["moved"]]
            + [f"{t['tile_name']} at {t['xy'][0]:.3f}, {t['xy'][1]:+.3f} turned" for t in diff["turned"]])


def score(held, grip, neighbours=(), keys=()):
    """held: the tile was held and lifted at the end. grip: held_tile.judge's verdict, None if it couldn't be measured.
    neighbours: disturbed()'s list, or None when there are no scans to tell. keys: interventions kinds pressed."""
    keys = set(keys)
    if interventions.DONT_LEARN in keys:
        return Reward(None, ("a person said not to learn from it (x)",))
    if keys & set(UNJUDGEABLE_KEYS):
        return Reward(None, ("a person moved a tile by hand",))
    failed = [interventions.KINDS[k][0] for k in FAILING_KEYS if k in keys]
    if not held:
        failed.insert(0, "not held")
    elif grip in (held_tile.LOW, held_tile.HIGH):
        failed.insert(0, f"gripped {grip}")
    failed += list(neighbours or ())
    if failed:
        return Reward(0.0, tuple(failed))
    unknown = ([] if grip == held_tile.FINE else ["the grip couldn't be measured"]) + \
              ([] if neighbours is not None else ["no scans to tell whether a neighbour moved"])
    return Reward(None, tuple(unknown)) if unknown else Reward(1.0, ())


# The graded score (owner, 2026-12-01, for the residual policy): a grip outside the band scores less the further out its far
# edge is, reaching 0 this many pixels past the band. A residual's whole job is to move that edge, so a near miss says which
# way to go where 0 / 1 doesn't. ~20px: the band's own width is 43, and the high marks pile up 0-20px past its top
GRADE_PX = 20.0


def graded(held, edge, neighbours=(), keys=(), band=None):
    """score()'s reward with the grip graded: 1 with the far edge inside the band, falling to 0 over GRADE_PX outside it.
    Not held, a bump, a push or an early close is 0, and what score() can't judge (no edge, no scans, a tile moved by hand)
    is None, as there. edge: held_tile.far_edge's row, or None."""
    band = band or held_tile.settings()["face_down"]
    grip = held_tile.judge(edge, band=band)
    plain = score(held, grip, neighbours, keys)
    if plain.value is None or plain.value == 1.0:
        return plain
    if any(not reason.startswith("gripped ") for reason in plain.reasons):
        return plain                                 # 0 for something besides the grip
    if neighbours is None:                           # graded up from 0, it could be a bump nobody saw: as a fine grip, unjudged
        return Reward(None, ("no scans to tell whether a neighbour moved",))
    outside = band["low_px"] - edge if edge < band["low_px"] else edge - band["high_px"]
    return Reward(round(max(0.0, 1.0 - outside / GRADE_PX), 3), plain.reasons)


def logged_attempts(events):
    """A bench session's pickups with what score() needs from its log: [(attempt event, tiles before or None, the scan after
    or None, keys pressed during the pickup)]. The reward is for the pickup, so keys pressed during the return don't count."""
    keys, after, before, last = {}, {}, {}, None
    for e in events:
        if e.get("type") == "keys" and e.get("attempt_dir") and e.get("during") == "pickup":
            keys.setdefault(e["attempt_dir"], set()).update(p["kind"] for p in e.get("presses", []))
        elif e.get("type") == "detections":
            if e.get("label") == "after_pickup" and e.get("attempt_dir"):
                after[e["attempt_dir"]] = e
                before[e["attempt_dir"]] = None if last is None else last["tiles"]
            last = e
    return [(e, before.get(e["attempt_dir"]), after.get(e["attempt_dir"]), keys.get(e["attempt_dir"], set()))
            for e in events if e.get("type") == "attempt" and e.get("attempt_dir")]


def reviewed(events, scan_n):
    """What a person said the changes in scan `scan_n` were (the bench's question about a neighbour that moved with no key
    pressed, interventions.SCAN_ANSWERS): the kinds they gave, empty if nobody was asked about it."""
    answers = [e for e in events if e.get("type") == "scan_review" and e.get("scan") == scan_n and e.get("by") == "person"]
    return set().union(*(set(e.get("kinds") or ()) for e in answers))


def logged_reward(attempt, before, after, keys, grip, events=()):
    """The reward a logged bench pickup would have had, with `grip` measured from its wrist video. events: the session's, so
    that a person's answer about what the scan saw move counts over the scan: "a detection glitch" clears the neighbours, and
    "moved by hand" (logged as straightened or tile_reset) leaves the attempt unjudged."""
    neighbours, keys = _logged(before, after, keys, events)
    return score(bool(attempt.get("success")), grip, neighbours, keys)


def logged_graded(attempt, before, after, keys, edge, events=()):
    """logged_reward() with the grip graded (graded()): `edge` is the far edge's row measured from its wrist video."""
    neighbours, keys = _logged(before, after, keys, events)
    return graded(bool(attempt.get("success")), edge, neighbours, keys)


def _logged(before, after, keys, events):
    """(the neighbours a logged pickup disturbed, or None with no scans to tell; its keys, with a person's answer about the
    scan applied)."""
    neighbours = None
    if before is not None and after is not None and after.get("target_xy"):
        neighbours = disturbed(before, after["tiles"], after["target_xy"])
        said = reviewed(events, after.get("scan"))
        if neighbours and "knocked" not in said:
            if said & {"straightened", "tile_reset", interventions.BY_HAND}:
                keys = set(keys) | {interventions.BY_HAND}
            elif "scan_glitch" in said:
                neighbours = []
    return neighbours, keys
