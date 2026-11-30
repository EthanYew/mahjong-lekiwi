#!/usr/bin/env python
"""Low, fine or high: where the held tile sat between the jaws (mahjong/held_tile.py, face down only), and the reward
reinforcement learning would have given those pickups (mahjong/rl_reward.py). No arm, no cameras.

    python scripts/grip_report.py                                   # the band against the owner's blind marks
    python scripts/grip_report.py sessions/20261129_100338_bench    # every pickup of a bench session, by spot and policy
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import held_tile, rl_reward          # noqa: E402
from mahjong.session import read_jsonl            # noqa: E402


# far-edge rows the marks are tabled by; fixed, so the table reads the same whatever the band is set to
RANGES = (("<242", 0, 241), ("242-264", 242, 264), ("265-276", 265, 276), ("277-285", 277, 285), (">285", 286, 479))


def marks_report(log=print):
    reward = held_tile.settings()
    band = reward["face_down"]
    rows = held_tile.marked_attempts(read_jsonl(held_tile.LABELS))
    rows = [r for r in rows if r["side"] == held_tile.FACE_DOWN and r["edge"] is not None]
    overridden = sum(held_tile.grip_marks(r) != {m for m in r["marks"] if m in (held_tile.LOW, held_tile.HIGH)} for r in rows)
    log(f"Fine: far edge {band['low_px']}-{band['high_px']} (data/grip_reward.json, {reward['decided']}). "
        f"Marks: {len(rows)} face-down attempts, first mark each (data/grip_labels.jsonl); the bench's keys overrode "
        f"{overridden} blind marks.")
    log(f"\n{'':>10}{'':>7}{'as marked blind':>17}{'bench overriding':>19}")
    log(f"{'far edge':>10}{'cards':>7}{'low':>8}{'high':>9}{'low':>9}{'high':>10}")
    for name, lo, hi in RANGES:
        group = [r for r in rows if lo <= r["edge"] <= hi]
        blind = [sum(g in r["marks"] for r in group) for g in (held_tile.LOW, held_tile.HIGH)]
        bench = [sum(g in held_tile.grip_marks(r) for r in group) for g in (held_tile.LOW, held_tile.HIGH)]
        log(f"{name:>10}{len(group):>7}{blind[0]:>8}{blind[1]:>9}{bench[0]:>9}{bench[1]:>10}")
    a = held_tile.agreement(read_jsonl(held_tile.LABELS), band)
    log(f"\nlow or high grips inside the band (would score as success): {a['bad_passed']} of {a['bad']}")
    log(f"other grips outside the band (rejected): {a['good_rejected']} of {a['good']}")
    log("shallow isn't scored")


def measure_session(folder, segment, log=print):
    """[{attempt_dir, spot, policy, side, success, edge, grip}] for a session's pickups. Face-up pickups aren't judged."""
    folder = Path(folder)
    rows = []
    for e in read_jsonl(folder / "events.jsonl"):
        if e.get("type") != "attempt" or not e.get("attempt_dir"):
            continue
        side = held_tile.FACE_DOWN if e.get("tile") in ("back", "face_down") else "up"
        edge = grip = None
        frame = held_tile.last_frame(folder / e["attempt_dir"]) if e.get("success") else None
        if frame is not None and side == held_tile.FACE_DOWN:
            edge = held_tile.far_edge(frame, segment)
            grip = held_tile.judge(edge)
        rows.append({"attempt_dir": e["attempt_dir"], "spot": e.get("spot") or e.get("tile"), "policy": e.get("policy"),
                     "side": side, "success": bool(e.get("success")), "edge": edge, "grip": grip})
    return rows


def session_report(folder, segment, log=print):
    rows = measure_session(folder, segment, log)
    log(f"\n{Path(folder).name}: {len(rows)} pickups")
    up = sum(r["side"] != held_tile.FACE_DOWN for r in rows)
    if up:
        log(f"  {up} face-up pickups not judged: no band for face up")
    table = defaultdict(Counter)
    for r in rows:
        if r["side"] != held_tile.FACE_DOWN:
            continue
        verdict = r["grip"] or ("not picked" if not r["success"] else "not measured")
        table[(r["policy"], r["spot"])][verdict] += 1
    columns = ("low", "fine", "high", "not picked", "not measured")
    log(f"  {'policy':<22}{'spot':<6}" + "".join(f"{c:>14}" for c in columns))

    def spot_order(key):
        policy, spot = key
        digits = "".join(c for c in str(spot) if c.isdigit())
        return str(policy), int(digits or 0), str(spot)

    for key in sorted(table, key=spot_order):
        log(f"  {str(key[0]):<22}{str(key[1]):<6}" + "".join(f"{table[key][c] or '-':>14}" for c in columns))
    for policy in sorted({str(p) for p, _ in table}):
        total = sum((counts for (p, _), counts in table.items() if str(p) == policy), Counter())
        log(f"  {policy:<22}{'all':<6}" + "".join(f"{total[c] or '-':>14}" for c in columns))
    reward_report(folder, rows, log)
    return rows


def reward_report(folder, rows, log=print):
    """What the RL reward would have given the session's face-down pickups, and why not 1."""
    grips = {r["attempt_dir"]: r["grip"] for r in rows if r["side"] == held_tile.FACE_DOWN}
    values, why = defaultdict(Counter), Counter()
    events = read_jsonl(Path(folder) / "events.jsonl")
    for attempt, before, after, keys in rl_reward.logged_attempts(events):
        if attempt["attempt_dir"] not in grips:
            continue
        reward = rl_reward.logged_reward(attempt, before, after, keys, grips[attempt["attempt_dir"]], events)
        values[str(attempt.get("policy"))][reward.value] += 1
        # once per attempt, however many neighbours it disturbed
        why.update({"a neighbour moved or turned" if " at " in reason else reason for reason in reward.reasons})
    if not values:
        return
    log("\n  reward (face down; grip from the measure, bumps from the scans and your keys)")
    for policy, counts in sorted(values.items()):
        log(f"  {policy:<22} 1: {counts[1.0]:<4} 0: {counts[0.0]:<4} not judged: {counts[None]}")
    log("  why not 1: " + (", ".join(f"{reason} {n}" for reason, n in why.most_common()) or "-"))


def main(argv=None, segment=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="*", help="bench session folders to measure; none: the band against the marks")
    args = parser.parse_args(argv)
    if not args.sessions:
        marks_report()
        return
    for folder in args.sessions:
        if not (Path(folder) / "events.jsonl").exists():
            raise SystemExit(f"no events.jsonl under {folder}")
    segment = segment or held_tile.Segmenter()
    for folder in args.sessions:
        session_report(folder, segment)
    # after measuring: a first run downloads the weights on its first frame
    if isinstance(segment, held_tile.Segmenter) and segment.weights.exists() \
            and held_tile.weights_sha(segment.weights) != held_tile.settings()["segmenter_sha256"]:
        print("\nWARNING: assets/mobile_sam.pt isn't the segmenter the band was set with: these numbers may not compare")


if __name__ == "__main__":
    main()
