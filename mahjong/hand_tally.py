"""The face-down hand tally: which played hands count toward the target of 8 clean in 10 consecutive hands, 0 silent errors
(docs/autonomy_plan.md, "Face-down hands"). Unattended hands count, once their holds are reviewed.

A hand (a `*_play_fd` session, real and not voided) is one of:
  clean / attended / rescued   graded by `hand_end` (a person only pressed Enter on reads: clean; corrected a name: attended;
                               did a step by hand: rescued), with its win verified and every read reviewed right
  silent error                 the end check found a tile the robot had wrong, or a reviewed read the hand used was wrong
  waiting for review           a hold has no verdict (`base_cam_review.py --play`): the hand can't be judged yet, and no later
                               hand counts as consecutive until it is
  unfinished                   it started turns but never reached its end check, or a person quit it: a failed hand, not skipped
  not verified                 a win no person vouched for (play_log.verdict), or a hold whose photos show no tile
  voided                       stopped by something other than the robot (data/void_sessions.json, status.py --void): listed,
                               not counted. What a person did to help in it stays with a later session that resumed it, and can
                               lower that hand's grade. A wrong name it used is still a silent error. It waits for review like any other while
                               a photo is marked wrong with no name, or if a later session resumed it and one has no verdict.
A hold whose photos a person marked as showing no tile can never be named, so its hand (voided or not) is not verified.
Only hands before the first one waiting are counted, voided ones left out. The window is the last WINDOW of them."""
from pathlib import Path

from mahjong import base_cam, config, face_down_play, interventions, play_log, wall_test
from mahjong.session import is_sim, read_events, void_reason

TARGET, WINDOW = 8, 10
COMPLETE = ("win", "end")       # a win, or the wall ran out ("end"); a "quit" is a hand a person stopped
CLEAN, SILENT, WAITING, UNFINISHED, NOT_VERIFIED = "clean", "silent error", "waiting for review", "unfinished", "not verified"
VOIDED = "voided"
GRADES = (CLEAN, "attended", "rescued")             # interventions.hand_grade's, best first
STOPS = ("killed", "interrupted", "crashed")        # how a session stopped: what voiding it says wasn't the robot's
CARRIED = "a person's help in the voided session(s) it carried on"


def wrong_reads(reads):
    """The reviewed holds whose name the hand used was wrong."""
    return [r for r in reads if r["reviewed"] and r["truth"] is not None and r["filed"] != r["truth"]]


def unnamed(reads):
    """Reviewed holds with no right name that a rename can still give (base_cam_review.py --play --wrong): these wait."""
    return [r for r in reads if r["reviewed"] and r["truth"] is None and not r.get("no_tile")]


def blind(reads):
    """Holds a person marked as showing no tile (X in the review): no name can ever come from their photos, so whether the
    hand had them right is unknown for good. They don't wait (they would forever); the hand can't count as clean."""
    return [r for r in reads if r["reviewed"] and r["truth"] is None and r.get("no_tile")]


def blind_text(reads):
    return f"{len(blind(reads))} hold(s) marked as showing no tile: their names can't be checked from the photos"


def judge(hand_log, reads, events):
    """{"status", "why"} for one hand (play_log.hand's dict, face_down_play.scored_reads' rows, the session's events), or None
    for a session that never started a turn and ended nothing (a quit at the laying window: not a hand)."""
    end = hand_log["end"]
    wrong = wrong_reads(reads)
    started = any(e["type"] == "fd_turn_start" for e in events)
    if end is None and not started:         # a quit at the laying window: not a hand, whatever its registration holds said
        return None
    if wrong or (end or {}).get("silent_errors"):      # a known wrong name the hand used is a silent error, finished or not
        found = [f"end check: {end['silent_errors']} tile(s)"] if (end or {}).get("silent_errors") else []
        found += [f"{r['where']} read {r['filed']}, really {r['truth']}" for r in wrong]
        return {"status": SILENT, "why": "; ".join(found)}
    if end is None or not end.get("end_check") or end.get("result") not in COMPLETE:
        if not started:
            return None
        why = ("it never reached its end check" if end is None else "the end check was skipped" if not end.get("end_check")
               else f"a person ended it early ({end.get('result')})")
        return {"status": UNFINISHED, "why": why}
    waiting = [r for r in reads if not r["reviewed"]]
    if waiting or unnamed(reads):
        return {"status": WAITING, "why": f"{len(waiting)} of {len(reads)} hold(s) have no verdict, {len(unnamed(reads))} marked wrong "
                                          "with no name (rename it in base_cam_review.py --play --wrong)"}
    if blind(reads):
        return {"status": NOT_VERIFIED, "why": blind_text(reads)}
    check = play_log.verdict(hand_log, reads)
    if end.get("result") == "win" and (check or {}).get("status") != "verified":
        return {"status": NOT_VERIFIED, "why": "; ".join((check or {}).get("lines", [])) or "no person vouched for the win"}
    word = end.get("end_check_on_word")
    return {"status": end.get("grade") or "-", "why": f"end check on the owner's word: {word}" if word else ""}


def _start(folder):
    return next((e for e in read_events(folder) if e["type"] == "session_start"), {})


def setup_of(start):
    """What has to be the same for hands to be counted together, from a session's start: the policy, the hand's layout and
    where the wall was (a station's id is in both wall layouts; one that doesn't say is from when there was one). A hand revealed at
    the start (--reveal) is its own setup, and so is one whose unread stacks another policy picked (wall_policy): its 13 starting tiles weren't picked, read and set back by the robot."""
    return (f"{start.get('policy')}, {start.get('layout')}, station {start.get('station')} of "
            f"{start.get('wall_layout') or wall_test.LAYOUT}" + (", hand revealed" if start.get("reveal") else "")
            + (f", unread stacks by {start['wall_policy']}" if start.get("wall_policy") else ""))


def carried_over(folder):
    """What a person did in the voided sessions this one carried on (--resume): voiding drops a stopped run, not the help the
    hand it began had already needed. [interventions]."""
    folder, found = Path(folder), []
    while name := _start(folder).get("resumed_from"):
        folder = folder.parent / name
        if not (folder / "events.jsonl").exists() or not void_reason(folder):
            break
        found += [i for i in interventions.derive(read_events(folder)) if i["kind"] not in STOPS]
    return found


def lowered(folder, grade):
    """The worse grade that help in voided sessions gives a hand graded `grade`, or None. Its own hand_end can't know of it, so
    the tally and every report ask here (CARRIED says why)."""
    if grade not in GRADES:
        return None
    carried = interventions.hand_grade(carried_over(folder))
    return carried if carried in GRADES and GRADES.index(carried) > GRADES.index(grade) else None


def series(rows):
    """Split chronological rows ({status, ...}) into (counted, behind): the hands before the first one waiting for review (voided
    ones left out), and the ones from it on, which can't be called consecutive until it is reviewed."""
    first = next((i for i, row in enumerate(rows) if row["status"] == WAITING), len(rows))
    return [row for row in rows[:first] if row["status"] != VOIDED], rows[first:]


def window(counted):
    """The last WINDOW counted hands and whether they meet the target: {hands, clean, silent, met}."""
    last = counted[-WINDOW:]
    clean = sum(r["status"] == CLEAN for r in last)
    silent = sum(r["status"] == SILENT for r in last)
    setups = sorted({r["setup"] for r in last})
    return {"hands": len(last), "clean": clean, "silent": silent, "setups": setups,
            "met": len(last) == WINDOW and clean >= TARGET and silent == 0 and len(setups) == 1}


def tally(sessions_dir=None, review=None):
    """Every face-down hand in order: [{name, mode, turns, result, status, why, setup}]. `review`: the review store
    (base_cam.load_review), loaded here when not given."""
    folder_root = Path(sessions_dir or config.SESSIONS)
    review = base_cam.load_review() if review is None else review
    rows = []
    folders = [f for f in sorted(folder_root.glob("*_play_fd")) if (f / "events.jsonl").exists() and not is_sim(f)]
    starts = {f.name: _start(f) for f in folders}
    resumed = {s.get("resumed_from") for s in starts.values()}
    for folder in folders:
        events = read_events(folder)
        hand_log = play_log.hand(events)
        reads = face_down_play.scored_reads(folder, review)
        verdict = judge(hand_log, reads, events)
        if verdict is None:
            continue
        if (why := void_reason(folder)) and verdict["status"] != SILENT:
            carried = sum(not r["reviewed"] for r in reads) if folder.name in resumed else 0
            held = ([f"{len(unnamed(reads))} hold(s) are marked wrong with no name"] if unnamed(reads) else []) \
                + ([f"a later session carried its hand on and {carried} hold(s) have no verdict"] if carried else [])
            verdict = {"status": WAITING, "why": "voided, but " + "; ".join(held)} if held else \
                {"status": NOT_VERIFIED, "why": "voided, but " + blind_text(reads)} if blind(reads) else {"status": VOIDED, "why": why}
        elif lower := lowered(folder, verdict["status"]):
            verdict = {"status": lower, "why": "; ".join(filter(None, [verdict["why"], CARRIED]))}
        start = starts[folder.name]
        end = hand_log["end"] or {}
        rows.append({"name": folder.name, "mode": "unattended" if hand_log["unattended"] else "attended",
                     "revealed": hand_log["revealed"], "turns": end.get("turns"), "result": end.get("result") or "-", **verdict,
                     "setup": setup_of(start)})
    return rows


def lines(rows):
    """The tally as text for status.py. Hands revealed at the start are counted in a series of their own: a quick test hand neither
    fills nor breaks the other hands' ten, and a silent error in either is the gate's."""
    out = [f"Face-down hands (target {TARGET} of {WINDOW} consecutive clean, 0 silent errors; unattended count once reviewed; mahjong/hand_tally.py)"]
    if not rows:
        return out + ["  no face-down hand played yet"]
    whole, revealed = ([r for r in rows if bool(r.get("revealed")) == kind] for kind in (False, True))
    blocked = [id(r) for group in (whole, revealed) for r in series(group)[1]]
    for r in rows:
        mark = "  (not consecutive yet: behind a hand waiting for review)" \
            if id(r) in blocked and r["status"] not in (WAITING, VOIDED) else ""
        out.append(f"  {r['name']:<26} {r['mode']:<10} {r['result']:<5} {r['turns'] or '-':>3} turns  {r['status']}"
                   + (" (hand revealed at the start)" if r.get("revealed") else "")
                   + (f": {r['why']}" if r["why"] else "") + mark)
    out += _count_lines("  ", whole)
    if revealed:
        out += _count_lines("  hands revealed at the start, apart from the rest: ", revealed)
    if any(r["status"] == SILENT for group in (whole, revealed) for r in series(group)[0]):
        out.append("  GATE: a silent error is in the record: it stops play until its cause is dealt with (.claude/rules/play.md)")
    return out


def _count_lines(start, rows):
    counted, _ = series(rows)
    w = window(counted)
    out = [f"{start}counted {len(counted)} hand(s); last {w['hands']} of the {WINDOW} needed: {w['clean']} clean, {w['silent']} silent error(s)"
           + (" -> TARGET MET" if w["met"] else f" -> not met (needs {WINDOW} hands with {TARGET}+ clean)")]
    if len(w["setups"]) > 1:
        out.append("  WARNING: the window mixes setups, so the target can't be met on it (the plan never pools them): " + " | ".join(w["setups"]))
    return out
