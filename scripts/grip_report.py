#!/usr/bin/env python
"""Low, fine or high: where the held tile sat between the jaws (mahjong/held_tile.py, face down only). No arm, no cameras.

    python scripts/grip_report.py                                   # the band against the owner's blind marks
    python scripts/grip_report.py sessions/20261129_100338_bench    # every pickup of a bench session, by spot and policy
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import held_tile                     # noqa: E402
from mahjong.session import read_jsonl            # noqa: E402


def marks_report(log=print):
    reward = held_tile.settings()
    band = reward["face_down"]
    rows = held_tile.marked_attempts(read_jsonl(held_tile.LABELS))
    rows = [r for r in rows if r["side"] == held_tile.FACE_DOWN and r["edge"] is not None]
    log(f"Fine: far edge {band['low_px']}-{band['high_px']} (data/grip_reward.json, {reward['decided']}). "
        f"Marks: {len(rows)} face-down attempts, first mark each (data/grip_labels.jsonl).")
    top = band["high_px"]
    ranges = ((0, band["low_px"] - 1), (band["low_px"], top), (top + 1, top + 12), (top + 13, top + 21), (top + 22, 479))
    log(f"\n{'far edge':>10}{'cards':>7}{'low':>5}{'high':>6}{'neither':>9}")
    for lo, hi in ranges:
        group = [r for r in rows if lo <= r["edge"] <= hi]
        name = f"<{hi + 1}" if lo == 0 else f">{lo - 1}" if hi == 479 else f"{lo}-{hi}"
        log(f"{name:>10}{len(group):>7}{sum(held_tile.LOW in r['marks'] for r in group):>5}"
            f"{sum(held_tile.HIGH in r['marks'] for r in group):>6}{sum(not held_tile.faulty(r['marks']) for r in group):>9}")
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
    return rows


def main(argv=None, segment=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="*", help="bench session folders to measure; none: the band against the marks")
    args = parser.parse_args(argv)
    if not args.sessions:
        marks_report()
        return
    segment = segment or held_tile.Segmenter()
    if isinstance(segment, held_tile.Segmenter) and segment.weights.exists() \
            and held_tile.weights_sha(segment.weights) != held_tile.settings()["segmenter_sha256"]:
        print("WARNING: assets/mobile_sam.pt isn't the segmenter the band was set with: the numbers may not compare")
    for folder in args.sessions:
        if not (Path(folder) / "events.jsonl").exists():
            raise SystemExit(f"no events.jsonl under {folder}")
        session_report(folder, segment)


if __name__ == "__main__":
    main()
