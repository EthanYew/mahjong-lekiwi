"""One reward for a pickup attempt, for HIL-SERL: 1 only if the tile came up held and fine in the jaws and nothing else was
disturbed; 0 if it didn't; None when the attempt can't be judged, so that it isn't learned from either way.

Given once, at the end of the attempt (HIL-SERL's sparse reward), from:
- the gripper and the lift: the tile held (arm.holds_tile) and lifted when the attempt stopped;
- the held-tile measure (mahjong/held_tile.py): low or high is 0. Shallow isn't scored (owner, 2026-11-30);
- the scans before and after: a neighbour that moved or turned (interventions.scene_diff, KNOCK_M) is 0. A tile only gone
  from or new to a scan is not counted: the detector misses tiles for a scan or two;
- a person's keys during the attempt (interventions.KEYS), which count even where the scans saw nothing: `b` bumped
  another tile, `p` pushed or turned the tile it was picking up, `e` closed too early are 0; `r` (moved a tile by hand)
  makes the scans useless, so the attempt isn't judged. The grip keys `d` / `u` / `s` are not used: the measure decides.

The keys are not a backup: they are how bumps are seen at all. Replayed over 183 face-down v13 bench pickups (2026-11-17
to 11-29), the scans saw a neighbour move or turn in none of the 11 a person keyed `b` (touches under KNOCK_M), and in 2
nobody keyed. Training with no one keying would reward bumping.
"""
from dataclasses import dataclass

from . import held_tile, interventions

FAILING_KEYS = ("collided", "pushed_target", "closed_early")
UNJUDGEABLE_KEYS = (interventions.BY_HAND,)


@dataclass(frozen=True)
class Reward:
    value: float | None           # 1.0, 0.0, or None: not to be learned from
    reasons: tuple                # why it isn't 1


def disturbed(before, after, target_xy):
    """Neighbours of the tile at target_xy that moved or turned between two scans' tile lists, as text."""
    diff = interventions.scene_diff(before, after, ignore=[target_xy])
    return ([f"{m['tile_name']} at {m['from'][0]:.3f}, {m['from'][1]:+.3f} moved {m['moved_m'] * 1000:.0f}mm" for m in diff["moved"]]
            + [f"{t['tile_name']} at {t['xy'][0]:.3f}, {t['xy'][1]:+.3f} turned" for t in diff["turned"]])


def score(held, grip, neighbours=(), keys=()):
    """held: the tile was held and lifted at the end. grip: held_tile.judge's verdict, None if it couldn't be measured.
    neighbours: disturbed()'s list, or None when there are no scans to tell. keys: interventions kinds pressed."""
    keys = set(keys)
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


def logged_reward(attempt, before, after, keys, grip):
    """The reward a logged bench pickup would have had, with `grip` measured from its wrist video."""
    neighbours = None
    if before is not None and after is not None and after.get("target_xy"):
        neighbours = disturbed(before, after["tiles"], after["target_xy"])
    return score(bool(attempt.get("success")), grip, neighbours, keys)
