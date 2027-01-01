"""mahjong/hand_tally.py: which face-down hands count toward 8 clean in 10 consecutive, 0 silent errors."""
import json
import sys
from pathlib import Path

import pytest

from mahjong import face_down_play, hand_tally, play_log

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

END_OK = {"result": "win", "turns": 15, "grade": "clean", "end_check": True, "silent_errors": 0}


def hand(end=END_OK, unattended=False):
    return {"end": end, "unattended": unattended, "win": None, "audit": {"checked": True, "wrong": {}, "covers": ["ZONE"]},
            "slots": ["S1"], "turns": []}


def read(filed="5C", truth="5C", reviewed=True, where="draw"):
    return {"filed": filed, "truth": truth, "reviewed": reviewed, "where": where, "guess": filed, "turn": 1}


TURN = [{"type": "fd_turn_start", "turn": 1}]


def judge(h, reads, events=TURN, monkeypatch=None):
    return hand_tally.judge(h, reads, events)


def verified(monkeypatch, status="verified"):
    monkeypatch.setattr(play_log, "verdict", lambda h, reads=None: {"status": status, "lines": ["no one vouched"]})


def test_a_reviewed_hand_with_every_read_right_is_graded_as_hand_end_graded_it(monkeypatch):
    verified(monkeypatch)
    assert judge(hand(), [read(), read()])["status"] == "clean"
    assert judge(hand({**END_OK, "grade": "attended"}), [read()])["status"] == "attended"


def test_an_unattended_hand_counts_once_its_holds_are_reviewed(monkeypatch):
    verified(monkeypatch)
    assert judge(hand(unattended=True), [read(), read()])["status"] == "clean"
    assert judge(hand(unattended=True), [read(), read(reviewed=False)])["status"] == "waiting for review"


def test_a_hold_marked_wrong_with_no_name_is_still_waiting_and_says_to_name_it(monkeypatch):
    verified(monkeypatch)
    out = judge(hand(), [read(truth=None)])
    assert out["status"] == "waiting for review" and "rename" in out["why"]


def test_a_wrong_read_the_hand_used_is_a_silent_error_even_with_holds_still_waiting(monkeypatch):
    verified(monkeypatch)
    out = judge(hand(unattended=True), [read(filed="9C", truth="5C"), read(reviewed=False)])
    assert out["status"] == "silent error" and "9C" in out["why"] and "5C" in out["why"]


def test_a_wrong_read_is_a_silent_error_even_in_a_hand_that_never_finished(monkeypatch):
    verified(monkeypatch)
    assert judge(hand(None), [read(filed="9C", truth="5C")])["status"] == "silent error"


def test_a_session_quit_before_any_turn_is_not_a_hand_even_with_a_wrong_registration_read(monkeypatch):
    verified(monkeypatch)
    assert judge(hand(None), [read(filed="9C", truth="5C")], events=[]) is None


def test_a_hand_a_person_quit_is_a_failed_hand_even_with_an_end_check(monkeypatch):
    verified(monkeypatch)
    assert judge(hand({**END_OK, "result": "quit"}), [read()])["status"] == "unfinished"
    assert judge(hand({**END_OK, "result": "end"}), [read()])["status"] == "clean"


def test_the_end_checks_wrong_tile_is_a_silent_error(monkeypatch):
    verified(monkeypatch)
    assert judge(hand({**END_OK, "silent_errors": 1}), [read()])["status"] == "silent error"


def test_a_win_no_person_vouched_for_is_not_verified(monkeypatch):
    verified(monkeypatch, "not verified")
    assert judge(hand(), [read()])["status"] == "not verified"


def test_a_hand_that_started_turns_and_never_ended_is_a_failed_hand_but_a_quit_at_the_window_is_not_a_hand():
    assert judge(hand(None), [])["status"] == "unfinished"
    assert judge(hand({**END_OK, "end_check": False}), [])["status"] == "unfinished"
    assert judge(hand(None), [], events=[]) is None


def test_hands_after_one_waiting_for_review_are_not_counted_as_consecutive():
    rows = [{"status": s} for s in ("clean", "waiting for review", "clean")]
    counted, behind = hand_tally.series(rows)
    assert [r["status"] for r in counted] == ["clean"] and len(behind) == 2


def test_the_target_needs_ten_hands_with_eight_clean_and_no_silent_error():
    def win(statuses):
        return hand_tally.window([{"status": s, "setup": "x"} for s in statuses])
    assert win(["clean"] * 8 + ["attended"] * 2)["met"]
    assert not win(["clean"] * 7 + ["rescued"] * 3)["met"]
    assert not win(["clean"] * 9)["met"], "nine hands is not ten"
    assert not win(["clean"] * 9 + ["silent error"])["met"]
    assert win(["rescued", "rescued"] + ["clean"] * 10)["met"], "only the last ten count"
    mixed = hand_tally.window([{"status": "clean", "setup": "a" if i < 6 else "b"} for i in range(10)])
    assert not mixed["met"] and len(mixed["setups"]) == 2, "ten clean hands on two setups don't meet it"


def test_a_hand_revealed_at_the_start_is_its_own_setup():
    start = {"policy": "p", "layout": "l", "station": "L2"}
    assert hand_tally.setup_of({**start, "reveal": False}) == hand_tally.setup_of(start) != hand_tally.setup_of({**start, "reveal": True})
    assert len({hand_tally.setup_of({**start, **w}) for w in ({}, {"wall_policy": "v20"}, {"wall_policy": "v21"})}) == 3


def test_a_revealed_hand_neither_fills_nor_blocks_the_other_hands_ten():
    row = lambda i, status="clean", revealed=False: {"name": f"h{i}", "mode": "unattended", "result": "end", "turns": 9, "status": status,
                                                     "why": "", "setup": "a, hand revealed" if revealed else "a", "revealed": revealed}
    quick = row(5, "waiting for review", revealed=True)
    text = "\n".join(hand_tally.lines([*map(row, range(5)), quick, *map(row, range(6, 11))]))
    assert "\n  counted 10 hand(s)" in text and "TARGET MET" in text and "behind a hand" not in text and "WARNING" not in text
    assert "apart from the rest: counted 0 hand(s)" in text
    assert "GATE" in "\n".join(hand_tally.lines([row(1), row(2, "silent error", revealed=True)]))


def test_the_tally_reads_session_folders_and_leaves_out_sim_and_voided_ones(tmp_path, monkeypatch):
    def session(name, sim=False, grade="clean"):
        folder = tmp_path / f"{name}_play_fd"
        folder.mkdir()
        events = [{"type": "session_start", "kind": "play_fd", "sim": sim, "unattended": True, "policy": "p", "layout": "l",
                   "station": "L2"}, {"type": "fd_turn_start", "turn": 1, "slots": ["S1"], "hand": ["5C"], "discards": []},
                  {"type": "fd_audit", "checked": True, "wrong": {}, "hand": {"S1": "5C"}},
                  {"type": "hand_end", **END_OK, "grade": grade, "slots": ["S1"], "hand": ["5C"]}]
        (folder / "events.jsonl").write_text("".join(json.dumps({"time": "2026-11-19T10:00:00", **e}) + "\n" for e in events))
    session("20261119_100000")
    session("20261119_110000", sim=True)
    session("20261119_120000", grade="rescued")
    monkeypatch.setattr(face_down_play, "scored_reads", lambda folder, review=None: [read()])
    monkeypatch.setattr(play_log, "verdict", lambda h, reads=None: {"status": "verified", "lines": []})
    rows = hand_tally.tally(tmp_path, review={})
    assert [(r["name"], r["status"]) for r in rows] == [("20261119_100000_play_fd", "clean"),
                                                          ("20261119_120000_play_fd", "rescued")]
    text = "\n".join(hand_tally.lines(rows))
    assert "counted 2 hand(s)" in text and "not met" in text


def test_a_voided_hand_is_listed_but_a_silent_error_or_a_resumed_one_unreviewed_still_counts(monkeypatch, tmp_path):
    names = ["20261120_100000_play_fd", "20261120_110000_play_fd"]
    for name in names:
        folder = tmp_path / name
        folder.mkdir()
        start = {"type": "session_start", **({"resumed_from": names[0]} if name == names[1] else {})}
        turn = {**TURN[0], "slots": ["S1"], "hand": {"S1": "5C"}, "discards": []}
        (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [start, turn]))
    monkeypatch.setattr(hand_tally, "void_reason", lambda f: "power cut" if f.name == names[0] else None)
    holds = {names[0]: [read()], names[1]: []}
    monkeypatch.setattr(face_down_play, "scored_reads", lambda folder, review=None: holds[folder.name])
    rows = hand_tally.tally(tmp_path, review={})
    assert [r["status"] for r in rows] == ["voided", "unfinished"]
    counted, behind = hand_tally.series(rows)
    assert [r["name"] for r in counted] == [names[1]] and not behind
    holds[names[0]] = [read(reviewed=False)]
    assert hand_tally.tally(tmp_path, review={})[0]["status"] == "waiting for review"
    holds[names[0]] = [read(truth=None)]            # marked wrong with no right name
    assert hand_tally.tally(tmp_path, review={})[0]["status"] == "waiting for review"
    holds[names[0]] = [read(filed="9C", truth="5C")]
    assert hand_tally.tally(tmp_path, review={})[0]["status"] == "silent error"


@pytest.mark.parametrize("kinds, status", [([], "clean"), (["interrupted"], "clean"), (["fd_by_hand"], "rescued"),
                                           (["name_corrected"], "attended")])
def test_help_in_a_voided_run_stays_with_the_hand_that_carried_it_on(monkeypatch, tmp_path, kinds, status):
    verified(monkeypatch)
    names = ["20261120_100000_play_fd", "20261120_110000_play_fd"]
    turn = {**TURN[0], "slots": ["S1"], "hand": {"S1": "5C"}, "discards": []}
    helped = [{"type": "intervention", "kind": k, "attempt_dir": None} for k in kinds]
    logs = [[{"type": "session_start"}, turn, *helped],
            [{"type": "session_start", "resumed_from": names[0]}, turn,
             {"type": "hand_end", **END_OK, "slots": ["S1"], "hand": ["5C"], "discards": []}]]
    for name, events in zip(names, logs):
        (tmp_path / name).mkdir()
        (tmp_path / name / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    monkeypatch.setattr(hand_tally, "void_reason", lambda f: "power cut" if f.name == names[0] else None)
    monkeypatch.setattr(face_down_play, "scored_reads", lambda folder, review=None: [])
    rows = hand_tally.tally(tmp_path, review={})
    assert [r["status"] for r in rows] == ["voided", status]
    second = tmp_path / names[1]
    assert hand_tally.lowered(second, "clean") == (None if status == "clean" else status)
    import session_report
    session_report.play_report([{"time": "2026-11-20T11:00:00", **e} for e in logs[1]], [], second)


def test_carried_help_keeps_the_owners_word_in_the_tally(monkeypatch, tmp_path):
    verified(monkeypatch)
    names = ["20261120_100000_play_fd", "20261120_110000_play_fd"]
    turn = {**TURN[0], "slots": ["S1"], "hand": {"S1": "5C"}, "discards": []}
    end = {"type": "hand_end", **END_OK, "end_check_on_word": "crashed", "slots": ["S1"], "hand": ["5C"]}
    logs = [[{"type": "session_start"}, turn, {"type": "intervention", "kind": "fd_by_hand", "attempt_dir": None}],
            [{"type": "session_start", "resumed_from": names[0]}, turn, end]]
    for name, events in zip(names, logs):
        (tmp_path / name).mkdir()
        (tmp_path / name / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    monkeypatch.setattr(hand_tally, "void_reason", lambda f: "power cut" if f.name == names[0] else None)
    monkeypatch.setattr(face_down_play, "scored_reads", lambda folder, review=None: [])
    why = hand_tally.tally(tmp_path, review={})[1]["why"]
    assert "owner's word: crashed" in why and hand_tally.CARRIED in why



def test_a_hold_whose_photos_show_no_tile_ends_the_hand_not_verified_instead_of_waiting_forever(monkeypatch):
    # no rename can ever name it (--wrong skips it), so WAITING would hold every later hand for good
    verified(monkeypatch)
    blind = {**read(truth=None), "no_tile": True}
    got = judge(hand(), [read(), blind])
    assert got["status"] == hand_tally.NOT_VERIFIED and "1 hold(s) marked as showing no tile" in got["why"]
    assert judge(hand(), [read(truth=None), blind])["status"] == hand_tally.WAITING      # a nameable one still waits
    assert judge(hand(), [read(filed="5C", truth="6C"), blind])["status"] == hand_tally.SILENT    # a known wrong one still counts


def test_a_voided_hand_with_a_hold_showing_no_tile_is_not_verified(tmp_path, monkeypatch):
    (tmp_path / "20261126_100000_play_fd").mkdir()
    (tmp_path / "20261126_100000_play_fd" / "events.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in [{"type": "session_start"}, {**TURN[0], "slots": ["S1"], "hand": {"S1": "5C"}, "discards": []}, {"type": "hand_end", **END_OK, "slots": ["S1"], "hand": ["5C"]}]))
    monkeypatch.setattr(hand_tally, "void_reason", lambda f: "power cut")
    monkeypatch.setattr(face_down_play, "scored_reads", lambda folder, review=None: [{**read(truth=None), "no_tile": True}])
    verified(monkeypatch)
    got = hand_tally.tally(tmp_path, review={})[0]
    assert got["status"] == hand_tally.NOT_VERIFIED and got["why"].startswith("voided, but 1 hold(s) marked as showing no tile")


def test_hands_with_the_wall_in_two_places_are_two_setups():
    """L2 is a station of both wall layouts, 50mm apart (2026-12-25): the same policy, layout and station aren't the same setup."""
    start = {"policy": "v14", "layout": "even-hand13", "station": "L2"}         # no wall_layout: from before there were two
    before, after = hand_tally.setup_of(start), hand_tally.setup_of({**start, "wall_layout": "wall-stations-fwd"})
    assert before != after and before == hand_tally.setup_of({**start, "wall_layout": "wall-stations"})
