"""Face-down play (scripts/play_face_down.py, mahjong/face_down_play.py) on the simulated arm: the hand read by the arm and
checked once, turns from a wall two high until the wall's empty, the end check; --unattended asking nothing but the wall;
every hold saved for the reader and kept out of training until reviewed; --report and --resume."""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mahjong import base_cam, base_cam_collect, camera_poses, config, face_down_play, face_down_rig, hand_tally, interventions, layout, photo_review, play_log
from mahjong.session import read_events

POSE = {j: 0.0 for j in config.ARM_JOINTS}
HAND = ["1C", "2C", "3C", "5C", "5C", "7C", "7C", "9C", "9C", "1B", "1B", "2C", "3C"]
SLOTS = [f"S{i}" for i in (*range(1, 7), *range(8, 15))]   # even-hand13: even-hand14's ids without S7, the drop zone's spot
LIGHT = ["", "", ""]


class Reader:
    classes = ["5C", "9C"]


def script_in(monkeypatch, tmp_path, reads, unattended_reader=True):
    """The script with a sim's sessions in tmp_path and the reader's names in order, one per hold. reads: names, or (name, confidence)."""
    import play_face_down as script
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr(config, "CAMERA_POSES", tmp_path / "poses.json")
    monkeypatch.setattr(base_cam_collect, "READ_POSES", ("base_view_1", "base_view_2"))
    for name in base_cam_collect.READ_POSES:
        camera_poses.save(name, POSE, "test")
        camera_poses.set_tile_box(name, [0, 0, 100, 100], "test")
    if reads is None:
        monkeypatch.setattr(base_cam, "READER", tmp_path / "none.pt")
        return script
    monkeypatch.setattr(base_cam, "load_reader", lambda: Reader())
    queue = [r if isinstance(r, tuple) or r is None else (r, 0.9) for r in reads]       # None: a hold the reader has no name for

    def read_held(reader, frames, from_pose, boxes):
        if not frames:
            return None
        read = queue.pop(0) if queue else ("9B", 0.9)
        if read is None:
            return None
        name, confidence = read
        return {"name": name, "confidence": confidence, "votes": {name: confidence}}
    monkeypatch.setattr(base_cam, "read_held", read_held)
    return script


def run(script, argv, answers):
    prompts, answers = [], iter(answers)

    def ask(text):
        prompts.append(text)
        return next(answers, "q")
    return script.main(["--sim", "--layout", "even-hand13", "--wall-layout", "wall-stations", "--station", "F", *argv], ask=ask), prompts


def events_of(folder, kind):
    return [e for e in read_events(folder) if e["type"] == kind]


def test_the_turns_come_from_a_wall_two_high_with_no_end():
    first = [face_down_play.next_draw(turn, face_down_play.wall_left_after(turn - 1)) for turn in range(1, 6)]
    assert [(p["turn"], p["layer"], p["feed_before"]) for p in first] == [
        (1, "top", False), (2, "bottom", False), (3, "top", True), (4, "bottom", False), (5, "top", True)]


def test_the_hand_sheet_and_the_laying_window_draw():
    from mahjong import layout
    slots = SLOTS
    hand = dict(zip(slots, HAND))
    guesses = {s: {"name": n, "confidence": 0.9} for s, n in hand.items()}
    guesses["S2"] = None
    sheet = face_down_play.hand_sheet(slots, {}, hand, guesses)
    assert sheet.shape[2] == 3 and sheet.shape[1] > 7 * 150
    spots = layout.load("even-hand13")["spots"]
    intrinsics = {"fx": 600.0, "fy": 600.0, "ppx": 424.0, "ppy": 240.0}
    T = np.eye(4)
    T[:3, 3] = [0.0, 0.0, 0.6]
    out = face_down_play.lay_hand_frame(np.zeros((480, 848, 3), np.uint8), spots, {"id": "L2", "xy": [0.2, 0.15]},
                                        {"id": "zone", "xy": [0.192, -0.012]}, intrinsics, T, face_down_play.lay_lines("L2", 4, slots))
    assert out.shape == (480, 848, 3)


def test_a_hand_quit_before_its_end_check_still_counts_what_a_person_did(monkeypatch, tmp_path):
    """No end check runs on a quit, but the hand's asks and rescues are still the session's (review of play_log: they were
    taken from the end check's list, empty on a quit, and logged as 0)."""
    reads = HAND[:2] + ["4C"] + HAND[3:] + ["4D"]
    script = script_in(monkeypatch, tmp_path, reads)
    folder, _ = run(script, [], [*LIGHT, "", "S3=3C", "", "", "q"])     # one correction, then quit after turn 1
    (end,) = events_of(folder, "hand_end")
    assert end["result"] == "quit" and end["grade"] is None and end["asks"] == 1


def test_an_attended_hand_is_read_checked_once_played_and_checked_at_the_end(monkeypatch, tmp_path):
    reads = HAND[:2] + ["4C"] + HAND[3:] + ["4D", "8B"]       # S3 misread as 4C: the hand check says 3C
    script = script_in(monkeypatch, tmp_path, reads)
    answers = [*LIGHT, "",                  # lighting, the hand and the wall laid
               "S3=3C", "",                 # the hand check: one fix, then all right
               "", "",                      # turn 1: the draw's read accepted, nothing went wrong
               "", "end",                   # turn 2: accepted, then the wall's empty
               ""]                          # the end check: every tile matches
    folder, prompts = run(script, [], answers)
    assert any("GREEN side up" in p for p in prompts)
    assert len(events_of(folder, "fd_register_read")) == 13
    (confirmed,) = events_of(folder, "fd_hand_confirmed")
    assert confirmed["fixed"] == {"S3": "3C"} and confirmed["hand"]["S3"] == "3C"
    asked = [i for i in events_of(folder, "intervention") if i["kind"] == "name_corrected"]
    assert [(i["slot"], i["read"], i["name"]) for i in asked] == [("S3", "4C", "3C")]
    assert [c["drawn"] for c in events_of(folder, "discard_chosen")] == ["4D", "8B"]
    shots = events_of(folder, "holdup_shot")
    assert len(shots) == 15 and all(s["review_first"] and s["filed_by"] == "person" for s in shots)
    assert next(s for s in shots if s["spot"] == "S3")["tile"] == "3C"     # filed under the checked name, the reader's beside it
    assert base_cam.rows(folder) == []                                      # nothing for training until reviewed
    (end,) = events_of(folder, "hand_end")
    assert end["result"] == "end" and end["grade"] == "attended" and end["corrected"] == 1 and end["end_check"]
    assert json.loads((folder / "checkpoint.json").read_text())["phase"] == "end"
    summary = json.loads((folder / "play_fd_summary.json").read_text())
    assert summary["holds_waiting_for_review"] == 15 and summary["reads"] == 15


def test_the_hand_check_refuses_five_of_a_tile_and_a_name_that_isnt_one(monkeypatch, tmp_path, capsys):
    script = script_in(monkeypatch, tmp_path, HAND + ["4D"])
    answers = [*LIGHT, "", "S1=5C S2=5C S3=5C", "S1=ZZ", "S1=1C S2=2C S3=3C", "", "", "end", ""]
    folder, _ = run(script, [], answers)
    out = capsys.readouterr().out
    assert "more than 4 of 5C" in out and "ZZ isn't one" in out
    assert events_of(folder, "fd_hand_confirmed")[0]["hand"] == dict(zip(SLOTS, HAND))


def test_unattended_asks_only_for_the_hand_the_wall_and_the_end_check(monkeypatch, tmp_path):
    reads = HAND[:4] + [("2B", 0.12)] + HAND[4:] + ["4D", "8B"]        # S5's face hidden: picked up again, and read
    script = script_in(monkeypatch, tmp_path, reads)
    answers = [*LIGHT, "",                  # lighting, the hand and the wall laid
               "e",                         # turn 3's feed: the wall's empty
               "S1=9B"]                     # the end check: S1 was a 9B, read as 1C (a silent error)
    folder, prompts = run(script, ["--unattended"], answers)
    assert len(prompts) == len(answers)
    assert "GREEN side up" in prompts[3] and "Feed the wall" in prompts[4] and "Turn the 13 over" in prompts[5]     # no name asked
    (regrip,) = events_of(folder, "crude_regrip")
    assert regrip["spot"] == "S5" and events_of(folder, "fd_hand_confirmed")[0]["hand"] == dict(zip(SLOTS, HAND))
    shots = events_of(folder, "holdup_shot")
    assert len(shots) == 15 and all(s["filed_by"] == "reader" and s["review_first"] for s in shots)
    s5 = next(s for s in shots if s["spot"] == "S5")
    assert len(s5["files"]) == 2 and s5["tile"] == HAND[4]                  # the second grip's photos only
    (end,) = events_of(folder, "hand_end")
    assert end["mode"] == "unattended" and end["grade"] == "silent error" and end["silent_errors"] == 1

    # the owner reviews the photos: S1's are a 9B, the rest as filed. Then they train, and --report scores the reads.
    review = photo_review.load_review(base_cam.REVIEW)
    photos = base_cam.review_photos([folder])
    assert not review and len(photos) == 2 * 15
    s1 = [p["key"] for p in photos if p["spot"] == "S1"]
    photo_review.record(s1, "wrong", "9B", base_cam.REVIEW)
    photo_review.record([p["key"] for p in photos if p["spot"] != "S1"], "ok", None, base_cam.REVIEW)
    assert {r["truth"] for r in base_cam.rows(folder) if r["spot"] == "S1"} == {"9B"} and len(base_cam.rows(folder)) == 30
    result = script.main(["--report"])
    wrong = [r for r in result["reads"] if r["guess"] != r["truth"]]
    assert [(r["where"], r["guess"], r["truth"]) for r in wrong] == [("S1", "1C", "9B")]


def test_a_wrong_drawn_read_is_listed_with_the_discard_it_changed(monkeypatch, tmp_path):
    reads = HAND + ["9C"]
    script = script_in(monkeypatch, tmp_path, reads)
    folder, _ = run(script, ["--unattended"], [*LIGHT, "", "q"])      # turns 1 and 2 ask nothing; quit at turn 3's feed
    shot = next(s for s in events_of(folder, "holdup_shot") if s["spot"] == "draw t1")
    keys = [p["key"] for p in base_cam.review_photos([folder]) if p["shot"] == shot["shot"]]
    photo_review.record(keys, "wrong", "4D", base_cam.REVIEW)            # really a 4D
    reads_scored = face_down_play.scored_reads(folder)
    # read as a third 9C the hand threw the 9C; as the 4D it was, the lone 4D would have gone
    assert face_down_play.changed_choices(folder, reads_scored) == [
        {"turn": 1, "read": "9C", "truth": "4D", "discarded": "9C", "would_discard": "4D"}]
    lines = face_down_play.report_lines(folder, reads_scored, face_down_play.changed_choices(folder, reads_scored))
    assert any("draw t1: read 9C (90%), really 4D, the hand used the reader's name" in line for line in lines)
    assert any("turn 1: read 9C (really 4D), threw 9C; would have thrown 4D" in line for line in lines)


def test_a_hand_carries_on_from_its_last_turn_with_resume(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, HAND + ["4D", "8B"])
    first, _ = run(script, [], [*LIGHT, "", "", "", "q"])          # turn 1, then quit after it
    state = json.loads((first / "checkpoint.json").read_text())
    assert state["phase"] == "play" and state["turn"] == 1
    (first / "checkpoint.json").write_text(json.dumps({**state, "beside": {"S9": [0.154, -0.056]}}))        # left beside its spot
    second, prompts = run(script, ["--resume"], [*LIGHT, "", "end", ""])
    assert not any("GREEN side up" in p for p in prompts)            # the tiles are where they were: nothing laid, nothing read
    (resumed,) = events_of(second, "fd_resumed")
    assert resumed["from_session"] == first.name and resumed["hand"] == state["hand"]
    assert "S9" in json.loads((second / "checkpoint.json").read_text())["beside"]
    assert [c["turn"] for c in events_of(second, "discard_chosen")] == [2]
    assert not events_of(second, "fd_register_read")
    with pytest.raises(SystemExit, match="is over"):
        script.main(["--sim", "--resume", second.name], ask=lambda prompt: "")


@pytest.mark.parametrize("argv", [["--station", "X"], ["--wall-stacks", "0"], ["--layout", "even-hand14"]])
def test_a_bad_request_fails_before_any_hardware(monkeypatch, tmp_path, argv):
    script = script_in(monkeypatch, tmp_path, HAND)
    with pytest.raises(SystemExit):
        script.main(["--sim", *argv], ask=lambda prompt: pytest.fail("asked a question"))


def test_unattended_needs_a_reader(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, None)
    with pytest.raises(SystemExit, match="no reader"):
        script.main(["--sim", "--unattended"], ask=lambda prompt: pytest.fail("asked a question"))


def test_a_step_done_by_hand_is_a_rescue(monkeypatch, tmp_path):
    from mahjong import face_down_rig
    script = script_in(monkeypatch, tmp_path, HAND + ["4D"])
    real_pick = face_down_rig.Rig.pick

    def pick(self, name, spot, raise_m=0.0, back_m=0.0):
        result = real_pick(self, name, spot, raise_m, back_m)
        return {**result, "holding": False} if name == "reg_S4" else result
    monkeypatch.setattr(face_down_rig.Rig, "pick", pick)
    monkeypatch.setattr(face_down_rig.Rig, "set_down", lambda self, *a, **k: ({"ok": True}, (0.0, 0.0), {"spot": "zone"}))
    answers = [*LIGHT, "", "", "",           # lay; S4 missed: try again; missed again, the by-hand prompt (leave it on S4)
               "5C",                         # S4 has no read: its name, from the tile
               "", "", "end", ""]            # hand check; turn 1's read; the wall's empty; end check
    folder, _ = run(script, [], answers)
    assert any(i["kind"] == "fd_by_hand" for i in events_of(folder, "intervention"))
    assert interventions.class_of("fd_by_hand") == interventions.RESCUE
    assert events_of(folder, "hand_end")[0]["grade"] == "rescued"


def test_a_name_a_person_typed_unattended_is_filed_as_theirs_not_the_readers(monkeypatch, tmp_path):
    reads = HAND[:3] + [None] + HAND[4:] + ["4D"]                           # no read for S4
    script = script_in(monkeypatch, tmp_path, reads)
    folder, _ = run(script, ["--unattended"], [*LIGHT, "", "5C", "e", ""])     # lay; S4's name; the wall's empty at turn 3; end check
    shots = {s["spot"]: s for s in events_of(folder, "holdup_shot")}
    assert shots["S4"]["filed_by"] == "person" and shots["S4"]["tile"] == "5C" and shots["S4"]["guess"] is None
    assert shots["S3"]["filed_by"] == "reader"


def test_a_correction_after_a_turn_cant_make_a_fifth_copy(monkeypatch, tmp_path, capsys):
    script = script_in(monkeypatch, tmp_path, HAND + ["4D"])
    # the hand holds 1C 2C 3C 5C 5C 7C 7C 9C 9C 1B 1B 2C 3C and the turn discards the drawn 4D: S1=5C S2=5C S3=5C would be five 5Cs
    answers = [*LIGHT, "", "", "", "S1=5C S2=5C S3=5C", "S1=5C", "end", ""]       # lay; hand check; turn 1's read; the fixes; then end; end check
    folder, _ = run(script, [], answers)
    assert "That would be more than 4 of 5C" in capsys.readouterr().out
    assert json.loads((folder / "checkpoint.json").read_text())["hand"]["S1"] == "5C"      # the one fix that fit was taken
    assert [e["fixes"] for e in events_of(folder, "fd_hand_fixed")] == [{"S1": "5C"}]


def test_a_resume_after_a_quit_mid_turn_has_the_drawn_tile_put_back_first(monkeypatch, tmp_path):
    """A quit at a draw's read leaves the drawn tile off the wall (held through the read, then set on the drop zone as the run stops) and the checkpoint at the turn before: the resume drew
    that turn again from a wall missing it, onto a zone with a tile on it, and said nothing (post-merge review of #125)."""
    script = script_in(monkeypatch, tmp_path, HAND + ["4D", "4D", "8B"])
    first, _ = run(script, [], [*LIGHT, "", "", "q"])                # quit at turn 1's read
    assert json.loads((first / "checkpoint.json").read_text())["turn"] == 0
    assert "set_on_zone_at_stop" in [e["step"] for e in events_of(first, "crude_set_down")]     # not left gripped as the torque goes off
    second, prompts = run(script, ["--resume"], [*LIGHT, "", "", "", "", "end", ""])
    asked = [p for p in prompts if "Turn 1 stopped before its discard" in p]
    assert asked and "back on the wall, on top of the stack on station F" in asked[0]
    (left,) = events_of(second, "fd_resume_unfinished")
    assert left["turn"] == 1 and left["choice"] is None
    assert [c["turn"] for c in events_of(second, "discard_chosen")] == [1, 2]


def test_a_resumed_hand_s_checkpoint_keeps_its_turn_until_the_next_one_finishes(monkeypatch, tmp_path):
    """The resume writes a checkpoint before its first turn: it said turn 0, so a stop in that turn sent the next --resume
    back to turn 1 (code review of the post-merge fixes)."""
    script = script_in(monkeypatch, tmp_path, HAND + ["4D", "8B", "9B"])
    first, _ = run(script, [], [*LIGHT, "", "", "", "q"])             # turn 1, then quit after it
    second, _ = run(script, ["--resume"], [*LIGHT, "q"])              # quit at turn 2's read
    assert json.loads((second / "checkpoint.json").read_text())["turn"] == 1
    while (tmp_path / f"{datetime.now():%Y%m%d_%H%M%S}_{face_down_play.PLAY_KIND}").exists():
        time.sleep(0.05)            # a session folder is named to the second: three runs can share one
    third, prompts = run(script, ["--resume", second.name], [*LIGHT, "", "", "end", ""])
    assert any("Turn 2 stopped before its discard" in p for p in prompts)
    assert [c["turn"] for c in events_of(third, "discard_chosen")] == [2]


def test_an_unfinished_turn_is_found_from_the_log_and_a_chosen_discard_is_kept():
    start = {"type": "fd_turn_start", "turn": 3}
    pick = {"type": "crude_pick", "turn": 3, "step": "draw", "held": True}
    choice = {"type": "crude_choice", "turn": 3, "drawn": "4D", "discard": "9C", "slot": "S8"}
    assert face_down_play.unfinished_turn([start], 2) is None                   # quit at the feed: nothing moved
    assert face_down_play.unfinished_turn([start, pick], 3) is None             # that turn finished
    missed = {"type": "crude_pick", "turn": 3, "step": "draw", "held": False}
    assert face_down_play.unfinished_turn([start, missed], 2) == {"turn": 3, "layer": "top", "choice": None, "drawn": False}
    assert face_down_play.unfinished_lines({"turn": 3, "layer": "top", "choice": None, "drawn": False}, "L2") == []
    assert face_down_play.unfinished_turn([start, missed, pick], 2) == {"turn": 3, "layer": "top", "choice": None, "drawn": True}
    by_hand = {"type": "crude_read", "turn": 3, "name": "4D"}           # the draw done by hand: the tile reached the zone
    assert face_down_play.unfinished_turn([start, missed, by_hand], 2)["drawn"]
    one = {"type": "fd_one_high", "turn": 3}                            # its tile goes back on the mat, not on a stack
    assert face_down_play.unfinished_turn([start, missed, one, pick], 2, 0)["layer"] == "bottom"
    assert face_down_play.unfinished_turn([start, pick], 2, 1)["layer"] == "bottom" and face_down_play.unfinished_turn([start, pick], 2, 0)["layer"] == "top"
    left = face_down_play.unfinished_turn([start, pick, choice], 2)              # an older log's crude_choice
    assert left["choice"] == {"turn": 3, "drawn": "4D", "discard": "9C", "slot": "S8"}
    chosen = {"type": "discard_chosen", "turn": 3, "drawn": "4D", "tile_name": "9C", "slot": "S8"}
    assert face_down_play.unfinished_turn([start, pick, chosen], 2)["choice"] == left["choice"]
    (line,) = face_down_play.unfinished_lines(left, "L2")
    assert "9C (from S8) in the discard container, the drawn 4D on S8" in line


WINS_ON_5D = ["1C", "2C", "3C", "4C", "5C", "6C", "7C", "8C", "9C", "1B", "2B", "3B", "5D"]


def test_a_pickup_stopped_with_esc_counts_against_the_hand_as_on_the_bench(monkeypatch, tmp_path):
    """Face-down picks are logged as `attempt`s (play_log.pickup_fields), so interventions.derive sees an Esc as it does on
    the bench and in face-up play. Before, they were only `crude_pick`s, and the hand graded clean."""
    from mahjong import face_down_rig
    real, calls = face_down_rig.Rig.pick, []

    def pick(self, name, spot, raise_m=0.0, back_m=0.0):
        out = real(self, name, spot, raise_m=raise_m, back_m=back_m)
        calls.append(name)
        if len(calls) == 2:             # the second tile of the hand: a person stopped the policy, and it held anyway
            out["run"]["stop_reason"] = "aborted"
        return out
    monkeypatch.setattr(face_down_rig.Rig, "pick", pick)
    script = script_in(monkeypatch, tmp_path, WINS_ON_5D + ["5D"])
    folder, _ = run(script, ["--unattended"], [*LIGHT, "", ""])
    (end,) = events_of(folder, "hand_end")
    assert end["result"] == "win" and end["grade"] == "rescued" and end["rescues"] == 1
    (aborted,) = [i for i in interventions.derive(read_events(folder)) if i["kind"] == "aborted"]
    assert aborted["attempt_dir"] == events_of(folder, "attempt")[1]["attempt_dir"]


def test_a_win_s_drawn_tile_is_in_the_end_check(monkeypatch, tmp_path):
    """The winning tile lies on the drop zone, not a slot: unattended, a misread there is a false win, and the end check has
    to be able to say so (post-merge review of #125: it only took slots, and graded such a hand clean)."""
    script = script_in(monkeypatch, tmp_path, WINS_ON_5D + ["5D"])
    folder, prompts = run(script, ["--unattended"], [*LIGHT, "", "ZONE=6D"])
    assert any("drop zone" in p for p in prompts if "Turn the" in p)
    (end,) = events_of(folder, "hand_end")
    assert end["result"] == "win" and end["winning"] == "5D"
    assert end["silent_errors"] == 1 and end["grade"] == "silent error"
    (error,) = [i for i in events_of(folder, "intervention") if i["kind"] == "silent_error"]
    assert (error["slot"], error["robot"], error["table"]) == ("zone", "5D", "6D")


def test_the_end_check_s_retry_hint_names_the_zone_after_a_win(monkeypatch, tmp_path, capsys):
    script = script_in(monkeypatch, tmp_path, WINS_ON_5D + ["5D"])
    run(script, ["--unattended"], [*LIGHT, "", "ZONE 6D", ""])
    assert "or ZONE=NAME" in capsys.readouterr().out


def stopped_at_the_end_check(script, argv, answers):
    """A hand whose script stops at its end check, as 20261125_214715_play_fd's did. Returns its folder."""
    answers = iter(answers)

    def ask(text):
        if text.startswith("Turn the"):
            raise RuntimeError("stopped at the end check")
        return next(answers, "q")
    with pytest.raises(RuntimeError):
        script.main(["--sim", "--layout", "even-hand13", "--wall-layout", "wall-stations", "--station", "F", *argv], ask=ask)
    (folder,) = config.SESSIONS.glob("*_play_fd")
    return folder


def test_a_hand_that_stopped_at_its_end_check_is_finished_without_the_arm(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, WINS_ON_5D + ["5D"])
    folder = stopped_at_the_end_check(script, ["--unattended"], [*LIGHT, ""])
    assert not events_of(folder, "hand_end")
    with pytest.raises(SystemExit, match="--end-check"):
        script.main(["--sim", "--layout", "even-hand13", "--wall-layout", "wall-stations", "--station", "F", "--resume", str(folder)], ask=lambda text: "q")
    monkeypatch.setattr(face_down_rig, "Rig", None)        # no hardware: not even the sim's
    assert script.main(["--sim", "--end-check"], ask=lambda text: "ZONE=6D") == folder
    (end,) = events_of(folder, "hand_end")
    assert end["result"] == "win" and end["winning"] == "5D" and end["turns"] == 1
    assert end["silent_errors"] == 1 and end["grade"] == "silent error" and end["end_check"]
    assert end["reads"] == len(SLOTS) + 1 and end["rescues"] == 0      # the stop itself isn't counted against the hand
    assert json.loads((folder / "play_fd_summary.json").read_text())["winning"] == "5D"
    assert not [i for i in interventions.derive(read_events(folder)) if i["kind"] in ("killed", "crashed", "interrupted")]
    with pytest.raises(SystemExit, match="already has its end"):
        script.main(["--end-check", str(folder)], ask=lambda text: "")


def test_a_late_end_check_logs_what_the_script_would_have(monkeypatch, tmp_path):
    """The counts read back from the log are the ones the running hand keeps: the same hand, stopped or not, ends the same."""
    ends = []
    for name, stop in (("whole", False), ("stopped", True)):
        with monkeypatch.context() as m:
            (tmp_path / name).mkdir()
            script = script_in(m, tmp_path / name, HAND[:2] + ["4C"] + HAND[3:] + ["4D", "8B"])
            answers = [*LIGHT, "", "S3=3C", "", "", "S1=2C", "end"]       # a hand check fix, then one after turn 1
            if stop:
                folder = stopped_at_the_end_check(script, [], answers)
                script.main(["--end-check", str(folder)], ask=lambda text: "")
            else:
                folder, _ = run(script, [], [*answers, ""])
            (end,) = events_of(folder, "hand_end")
            ends.append({k: v for k, v in end.items() if k != "time"})
    assert ends[0] == ends[1]
    assert ends[0]["result"] == "end" and ends[0]["corrected"] == 2


def test_a_hand_still_in_play_has_no_end_check_to_do(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, HAND + ["4D"])
    folder, _ = run(script, [], [*LIGHT, "", "", "", "q"])
    with pytest.raises(SystemExit, match="--resume"):
        script.main(["--end-check", str(folder)], ask=lambda text: "")


def test_an_end_check_on_the_owners_word_asks_nothing_and_says_so_everywhere(monkeypatch, tmp_path, capsys):
    script = script_in(monkeypatch, tmp_path, WINS_ON_5D + ["5D"])
    folder = stopped_at_the_end_check(script, ["--unattended"], [*LIGHT, ""])
    with pytest.raises(SystemExit):
        script.parse_args(["--on-my-word", "no check"])
    with pytest.raises(SystemExit):
        script.parse_args(["--end-check", "--on-my-word", " "])
    capsys.readouterr()

    def ask(text):
        raise AssertionError(f"asked: {text}")
    script.main(["--end-check", str(folder), "--on-my-word", "the script crashed"], ask=ask)
    assert "not done tile by tile: the script crashed" in capsys.readouterr().out
    (end,) = events_of(folder, "hand_end")
    assert end["end_check"] and end["audit"]["on_word"] == "the script crashed" and end["grade"] == "clean"
    hand_log = play_log.hand(read_events(folder))
    check = play_log.verdict(hand_log, face_down_play.scored_reads(folder, {}))
    assert check["status"] == "verified" and "owner's word" in check["lines"][-1]
    assert not any("a person checked" in line for line in check["lines"])
    judged = hand_tally.judge(hand_log, [], read_events(folder))
    assert judged["status"] == "clean" and "the script crashed" in judged["why"]


def test_a_late_end_check_takes_only_a_real_face_down_hand_unless_asked_for_a_sim_one(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, WINS_ON_5D + ["5D"])
    stopped_at_the_end_check(script, ["--unattended"], [*LIGHT, ""])
    with pytest.raises(SystemExit, match="no face-down play session"):
        script.main(["--end-check"], ask=lambda text: "")                   # the only hand is simulated
    face_up = tmp_path / "20991231_000000_play"
    face_up.mkdir()
    (face_up / "checkpoint.json").write_text(json.dumps({"phase": "won"}))
    with pytest.raises(SystemExit, match="isn't a face-down hand"):
        script.main(["--end-check", str(face_up)], ask=lambda text: "")
    assert not (face_up / "events.jsonl").exists()                          # nothing written to it


@pytest.mark.parametrize("truth", ["6D", None])
def test_the_photo_review_outranks_the_owners_word(monkeypatch, tmp_path, truth):
    script = script_in(monkeypatch, tmp_path, WINS_ON_5D + ["5D"])
    folder = stopped_at_the_end_check(script, ["--unattended"], [*LIGHT, ""])
    script.main(["--end-check", str(folder), "--on-my-word", "why"], ask=lambda text: "")
    hand_log = play_log.hand(read_events(folder))
    reads = [{"turn": 0, "where": "S3", "filed": "3C", "truth": truth, "reviewed": True}]
    check = play_log.verdict(hand_log, reads)
    assert check["status"] == "not verified" and "contradicts the owner's word" in check["lines"][-1]
    pending = play_log.verdict(hand_log, [{**reads[0], "reviewed": False, "truth": None}])
    assert pending["status"] == "verified" and "1 hold not reviewed yet" in pending["lines"][-1]


def test_a_hand_that_ran_out_of_wall_says_it_rests_on_the_owners_word(monkeypatch, tmp_path, capsys):
    import game_video
    import session_report
    script = script_in(monkeypatch, tmp_path, HAND + ["4D"])
    folder = stopped_at_the_end_check(script, [], [*LIGHT, "", "", "", "end"])
    before = game_video.Story(folder, read_events(folder)).stop
    time.sleep(1.1)                     # the end check comes later: the game's length mustn't grow with it
    script.main(["--end-check", str(folder), "--on-my-word", "tiles cleared"], ask=lambda text: "")
    events = read_events(folder)
    capsys.readouterr()
    session_report.play_report(events, interventions.derive(events), folder)
    assert "on the owner's word: tiles cleared" in capsys.readouterr().out
    story = game_video.Story(folder, events)
    assert story.stop == before and any("tiles cleared" in line for line in story.ending())


def test_a_bare_end_check_wont_pass_over_a_newer_hand(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, WINS_ON_5D + ["5D"])
    folder = stopped_at_the_end_check(script, ["--unattended"], [*LIGHT, ""])
    newer = tmp_path / "20991231_000000_play_fd"            # stopped while the hand was laid: no checkpoint
    newer.mkdir()
    (newer / "events.jsonl").write_text(json.dumps({"type": "session_start", "sim": True}) + "\n")
    with pytest.raises(SystemExit, match=folder.name):
        script.main(["--sim", "--end-check"], ask=lambda text: "")
    assert not events_of(folder, "hand_end")
    with pytest.raises(SystemExit, match="no face-down play session"):
        script.load_checkpoint("latest")                    # a real run never resumes a simulated hand
    with pytest.raises(SystemExit, match="newer than"):
        script.load_checkpoint("latest", sim=True)
    (newer / "events.jsonl").write_text(json.dumps({"type": "session_start", "sim": True, "resumed_from": folder.name}) + "\n")
    with pytest.raises(SystemExit, match=f"--end-check {folder.name}"):     # a resume that stopped early is the same hand
        script.load_checkpoint("latest", sim=True)


def test_a_wall_out_hand_s_line_gives_way_to_the_photo_review():
    hand_log = {"audit": {"on_word": "why"}}
    read = {"where": "S3", "filed": "3C", "truth": "6C", "reviewed": True}
    assert "contradicts it: S3 read 3C, really 6C" in play_log.word_line(hand_log, [read])
    assert "contradicts" not in play_log.word_line(hand_log, [{**read, "reviewed": False, "truth": None}])
    assert play_log.word_line({"audit": None}, [read]) is None


def test_a_stop_while_the_winning_tile_is_set_down_keeps_the_win(monkeypatch, tmp_path):
    """The win is logged, then the arm sets the tile on the zone: a Ctrl-C there still ends in the end check, as a win."""
    from mahjong import crude_run

    def stopped(self):
        raise KeyboardInterrupt
    script = script_in(monkeypatch, tmp_path, ["1D", "2D", "3D", "4D", "5D", "6D", "7B", "8B", "SW", "SW", "SW", "9B", "NW", "NW"])
    monkeypatch.setattr(crude_run.Run, "onto_zone", stopped)
    folder, prompts = run(script, ["--unattended"], [*LIGHT, "", ""])
    assert json.loads((folder / "checkpoint.json").read_text())["phase"] == "won"
    assert any("ZONE=NAME" in p for p in prompts)
    (end,) = events_of(folder, "hand_end")
    assert end["result"] == "win" and end["turns"] == 1 and end["winning"] == "NW"


def test_x_at_a_draw_has_the_arm_pick_it_off_the_zone_again_and_files_the_second_look(monkeypatch, tmp_path):
    """A tile held badly shows no face: its hold teaches the reader nothing, so the hold saved is the second look's."""
    script = script_in(monkeypatch, tmp_path, HAND + ["4D", "8B"])        # the first look reads 4D, the second 8B
    answers = [*LIGHT, "", "",              # lighting, laying, the hand check
               "x", "",                     # turn 1: face not visible; then Enter on the second look's 8B
               "end", ""]                   # the wall's empty; the end check
    folder, _ = run(script, [], answers)
    assert len(events_of(folder, "crude_regrip")) == 1
    (read,) = events_of(folder, "crude_read")
    assert read["name"] == "8B" and read["guess"] == "8B" and read["face_hidden"] is False
    draw = [s for s in events_of(folder, "holdup_shot") if s["spot"] == "draw t1"]
    assert len(draw) == 1 and draw[0]["tile"] == "8B" and draw[0]["guess"] == "8B"
    assert [c["drawn"] for c in events_of(folder, "discard_chosen")] == ["8B"]


@pytest.mark.parametrize("argv, answers", [(["--unattended"], ["", "e", ""]), ([], ["", "", "", "end", ""])])
def test_an_unsure_draw_is_set_down_and_picked_up_again_not_named(monkeypatch, tmp_path, argv, answers):
    """The reader says 2B at 12% of a tile whose back faces the camera (`20261120_071428_play_fd`, S10): that's no name."""
    script = script_in(monkeypatch, tmp_path, HAND + [("2B", 0.12), "8B"])
    folder, _ = run(script, argv, [*LIGHT, *answers])
    (regrip,) = events_of(folder, "crude_regrip")
    assert regrip["spot"] == "zone" and regrip["turn"] == 1
    assert events_of(folder, "crude_read")[0]["name"] == "8B" and events_of(folder, "discard_chosen")[0]["drawn"] == "8B"
    assert [s["tile"] for s in events_of(folder, "holdup_shot") if s["spot"] == "draw t1"] == ["8B"]
    assert events_of(folder, "hand_end")[0]["grade"] == "clean"


@pytest.mark.parametrize("where", ["draw t1", "S5"])
def test_a_tile_unsure_after_every_regrip_is_named_from_its_photos_which_are_kept(monkeypatch, tmp_path, where):
    """`20261229_224836_play_fd`, S10: a 6C plain in every photo, dropped as if it had no face, and the person had to lift the tile."""
    unsure = [("2B", 0.12)] * 2
    reads = HAND + unsure if where == "draw t1" else HAND[:4] + unsure + HAND[5:] + ["4D"]
    script = script_in(monkeypatch, tmp_path, reads)
    folder, prompts = run(script, ["--unattended"], [*LIGHT, "", "5C", "e", ""])
    assert "has no name" in prompts[4] and len(events_of(folder, "crude_regrip")) == 1
    named = [i for i in events_of(folder, "intervention") if i["kind"] == "name_corrected"]
    assert [(i["slot"], i["read"], i["name"]) for i in named] == [(where, None, "5C")]
    assert "from the photos" in prompts[4]
    (shot,) = [s for s in events_of(folder, "holdup_shot") if s["spot"] == where]
    assert (shot["tile"], shot["filed_by"], shot["guess"]) == ("5C", "person", None)
    assert shot["review_first"] and shot["files"] and all((folder / f).exists() for f in shot["files"])
    assert base_cam.rows(folder) == []          # not for training until reviewed


@pytest.mark.parametrize("argv, looked", [([], ["x", "5C"]), (["--no-view"], ["5C"])])
@pytest.mark.parametrize("where", ["draw t1", "S5"])
def test_an_unsure_tile_whose_photos_show_no_face_is_named_by_looking_and_they_arent_kept(monkeypatch, tmp_path, where, argv, looked):
    unsure = [("2B", 0.12)] * 2
    reads = HAND + unsure if where == "draw t1" else HAND[:4] + unsure + HAND[5:] + ["4D"]
    folder, prompts = run(script_in(monkeypatch, tmp_path, reads), ["--unattended", *argv], [*LIGHT, "", *looked, "e", ""])
    assert "lift" in prompts[3 + len(looked)]
    assert [i["name"] for i in events_of(folder, "intervention") if i["kind"] == "name_corrected"] == ["5C"]
    assert not [s for s in events_of(folder, "holdup_shot") if s["spot"] == where]
    if where == "draw t1":
        assert events_of(folder, "crude_read")[0]["face_hidden"] is (not argv)


def test_an_attended_unsure_draw_is_named_from_its_photos_which_are_kept(monkeypatch, tmp_path):
    folder, _ = run(script_in(monkeypatch, tmp_path, HAND + [("2B", 0.12)] * 2), [], [*LIGHT, "", "", "8B", "end", ""])
    (shot,) = [s for s in events_of(folder, "holdup_shot") if s["spot"] == "draw t1"]
    assert (shot["tile"], shot["filed_by"], shot["guess"]) == ("8B", "person", None)


def test_an_unattended_draw_isnt_held_while_a_person_names_it_from_its_photos(monkeypatch, tmp_path):
    """Photos, but none at a pose with a tile box: no read and no regrip, so the tile was still in the jaws."""
    p, asked = player(monkeypatch, tmp_path), []
    p.unattended, p.in_jaws = True, ({}, "top")
    monkeypatch.setattr(p, "guess", lambda *a, **k: None)
    monkeypatch.setattr(p, "onto_zone", lambda: (setattr(p, "in_jaws", None), True)[1])
    monkeypatch.setattr(p, "name_from_photos", lambda *a: (asked.append(p.in_jaws), "5C")[1])
    monkeypatch.setattr(p, "save_hold", lambda *a: None)
    assert p.read(["photo"], ["base_view_9"]) == "5C" and asked == [None]


def test_a_tile_not_picked_up_again_is_named_from_the_look_before(monkeypatch, tmp_path):
    p = player(monkeypatch, tmp_path)
    monkeypatch.setattr(p, "guess", lambda *a, **k: setattr(p, "unsure", {"name": "2B", "confidence": 0.12}))
    monkeypatch.setattr(p, "regrip", lambda *a: ([], []))
    assert p.read_or_regrip(["photo"], ["base_view_1"], p.zone_spot) == (["photo"], ["base_view_1"], None)


def test_a_slot_named_from_its_photos_in_the_window_leaves_the_table_alone(monkeypatch, tmp_path):
    from mahjong import crude_run
    p = player(monkeypatch, tmp_path)
    p.unattended, p.view, p.rig.beside["S5"] = True, object(), [0.2, 0.0]
    p.rig.realsense = object()          # a real run: the photo window, not the terminal
    typed, about = iter(["ZZ", "5C"]), []
    monkeypatch.setattr(crude_run, "type_in_window", lambda frames, guess, about_=about, **k: (about_.append(k["about"]), next(typed))[1])
    monkeypatch.setattr(face_down_rig, "close_windows", lambda: None)
    photo = np.zeros((480, 640, 3), np.uint8)
    seen = {s: ([photo], ["base_view_1"], None if s == "S5" else {"name": n, "confidence": 0.9}) for s, n in zip(SLOTS, HAND)}
    assert p.name_the_hand(seen) and p.hand["S5"] == "5C" and about == ["S5", "S5"]
    assert p.rig.beside["S5"] == [0.2, 0.0] and p.view is not None          # nobody touched the tile


def test_x_after_the_unsure_regrips_gets_no_more_of_them(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, HAND + [("2B", 0.12), "7C"])     # sure at last, and still a hidden face
    folder, _ = run(script, [], [*LIGHT, "", "", "x", "8B", "end", ""])
    (read,) = events_of(folder, "crude_read")
    assert len(events_of(folder, "crude_regrip")) == 1 and read["name"] == "8B" and read["regrips"] == 1


def test_a_slot_a_person_named_by_looking_is_back_on_its_outline(monkeypatch, tmp_path):
    p = player(monkeypatch, tmp_path, ask=lambda text: "5C" if "S5" in text else "")
    p.unattended, p.view = True, object()
    p.rig.beside["S5"] = [0.2, 0.0]         # the last regrip left it beside its spot
    seen = {s: ([], [], None if s == "S5" else {"name": n, "confidence": 0.9}) for s, n in zip(SLOTS, HAND)}
    assert p.name_the_hand(seen) and p.hand["S5"] == "5C"
    assert "S5" not in p.rig.beside and p.view is None


def test_a_face_still_hidden_after_every_regrip_is_named_by_looking_and_its_photos_are_not_kept(monkeypatch, tmp_path):
    """Faceless photos filed under a name would teach the reader nothing, and a review marking them X would leave the hand
    not verified: they're dropped, and the person names the tile by looking."""
    script = script_in(monkeypatch, tmp_path, HAND + ["4D", "8B"])
    answers = [*LIGHT, "", "", "x", "x", "8B", "end", ""]
    folder, _ = run(script, [], answers)
    (read,) = events_of(folder, "crude_read")
    assert read["name"] == "8B" and read["face_hidden"] is True and read["regrips"] == 1
    assert [s for s in events_of(folder, "holdup_shot") if s["spot"] == "draw t1"] == []


def test_resume_refuses_a_wall_that_isnt_where_the_hand_laid_it(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, WINS_ON_5D + ["5D"])
    folder = stopped_at_the_end_check(script, ["--unattended"], [*LIGHT, ""])
    args = script.parse_args(["--sim"])
    with pytest.raises(SystemExit, match="--wall-layout wall-stations --station F"):
        script.check_same_table(folder, args)
    script.check_same_table(folder, script.parse_args(["--sim", "--layout", "even-hand13", "--wall-layout", "wall-stations", "--station", "F"]))


def test_resume_refuses_another_layout_than_the_hand_was_laid_on(monkeypatch, tmp_path):
    """even-hand13 and even-hand13-fwd have the same slot names, one's S2 3mm from the other's S1: a hand laid on
    one and resumed on the default picked S1's tile for S2."""
    script = script_in(monkeypatch, tmp_path, WINS_ON_5D + ["5D"])
    monkeypatch.setattr(script, "read_events", lambda folder: [
        {"type": "session_start", "layout": "even-hand13", "wall_layout": "wall-stations-fwd", "station": "L2"}])
    with pytest.raises(SystemExit, match="--layout even-hand13 "):
        script.check_same_table(tmp_path, script.parse_args(["--sim"]))
    script.check_same_table(tmp_path, script.parse_args(["--sim", "--layout", "even-hand13"]))


def test_the_hand_and_the_wall_default_to_where_the_arm_is_now():
    import crude_run
    import play_face_down
    for args in (play_face_down.parse_args(["--sim"]), crude_run.parse_args(["--sim", "--hand", "x"])):
        assert (args.layout, args.wall_layout) == ("even-hand13-fwd", "wall-stations-fwd")


def test_every_default_layout_follows_the_one_constant():
    """After the next move only markers.MOVED_SUFFIX changes: a default left behind would aim at the old position."""
    import touch_test
    from mahjong import markers, wall_test
    suffix = markers.MOVED_SUFFIX
    assert wall_test.MOVED_LAYOUT == wall_test.LAYOUT + suffix and touch_test.LAYOUT == markers.ZONE_TEST_LAYOUT + suffix
    found = [f"{p.name}: {line.strip()}" for folder in ("mahjong", "scripts") for p in (config.REPO / folder).glob("*.py")
             for line in p.read_text().splitlines() if f'{suffix}"' in line and not line.startswith("MOVED_SUFFIX")]
    assert found == []


def test_a_reading_pose_with_no_tile_box_refuses_unattended_and_warns_attended(monkeypatch, tmp_path, capsys):
    script = script_in(monkeypatch, tmp_path, [])
    camera_poses.save("base_view_1", POSE, "test")          # saved again: a fresh pose has no box
    camera_poses.save("base_view_2", POSE, "test")
    with pytest.raises(SystemExit, match="no tile box"):
        script.main(["--sim", "--unattended"], ask=lambda _: "q")

    def stop(*args, **kwargs):
        raise SystemExit("reached the arm")
    monkeypatch.setattr(face_down_rig, "Rig", stop)
    with pytest.raises(SystemExit, match="reached the arm"):
        run(script, [], [])
    assert "You'll name every tile: base_view_1, base_view_2 has no tile box" in capsys.readouterr().out


@pytest.mark.parametrize("path", [[], ["--via-rest"]], ids=["direct", "via rest"])
def test_every_slot_is_shown_at_the_real_reading_pose_from_the_forward_layout(monkeypatch, tmp_path, path):
    """The other tests use a stand-in pose; this one runs READ_POSES as saved, under the motion watchdog."""
    real_file, real_names = config.CAMERA_POSES, base_cam_collect.READ_POSES
    script = script_in(monkeypatch, tmp_path, HAND)
    monkeypatch.setattr(config, "CAMERA_POSES", real_file)
    monkeypatch.setattr(base_cam_collect, "READ_POSES", real_names)
    monkeypatch.setattr(base_cam_collect, "no_box_problem", lambda *_: "")
    folder, _ = run(script, ["--layout", "even-hand13-fwd", "--wall-layout", "wall-stations-fwd", "--station", "L2", *path],
                    [*LIGHT, "", "", "q"])
    shots = events_of(folder, "holdup_shot")
    assert len(shots) == 13 and all(set(e["frame_poses"]) == set(real_names) for e in shots)


# --- the pick with no learning ---

FWD = ["--layout", "even-hand13-fwd", "--wall-layout", "wall-stations-fwd", "--station", "L2", "--policy", "scripted_pick"]


def scripted_hand(monkeypatch, tmp_path, lay=lambda mat: None, reads=None):
    """The script, with `lay(mat)` moving the hand's tiles as a person might have laid them; the place and turn of every aim;
    and the rig, once there is one."""
    from mahjong.scripted_pick import ScriptedPick
    script = script_in(monkeypatch, tmp_path, HAND + ["4D", "8B"] if reads is None else reads)
    aimed, rigs, aim, lay_hand = [], [], ScriptedPick.aim, script.Player.lay_hand
    monkeypatch.setattr(ScriptedPick, "aim", lambda self, xy, yaw, **k: (aimed.append((list(xy), yaw, k)), aim(self, xy, yaw, **k))[1])

    def laid(self):
        rigs.append(self.rig)
        lay(self.rig.mat)
        return lay_hand(self)
    monkeypatch.setattr(script.Player, "lay_hand", laid)
    return script, aimed, rigs


def tile_at(mat, slot):
    x, y = next(s["xy"] for s in layout.load("even-hand13-fwd")["spots"] if s["id"] == slot)
    return min(mat.tiles, key=lambda t: (t["xy"][0] - x) ** 2 + (t["xy"][1] - y) ** 2)


def test_the_scripted_pick_plays_an_unattended_hand_of_crooked_tiles_asking_nothing_more(monkeypatch, tmp_path):
    def crooked(mat):
        tile_at(mat, "S3")["yaw_deg"] = 22.7
        tile_at(mat, "S9")["xy"][0] += 0.010
    script, aimed, _ = scripted_hand(monkeypatch, tmp_path, crooked)
    folder, prompts = run(script, [*FWD, "--unattended"], [*LIGHT, "", "e", ""])
    assert len(prompts) == 6                # light, the hand laid, the feed, the end check
    picks = events_of(folder, "crude_pick")
    assert all(p["held"] for p in picks) and events_of(folder, "session_start")[0]["policy"] == "scripted_pick"
    assert [a["policy"] for a in events_of(folder, "attempt")] == ["scripted_pick"] * len(picks)
    s3, s9 = (aimed[SLOTS.index(s)] for s in ("S3", "S9"))
    home = {s["id"]: s["xy"] for s in layout.load("even-hand13-fwd")["spots"]}
    assert s3[1] == pytest.approx(22.7, abs=4) and s9[0][0] - home["S9"][0] == pytest.approx(0.010, abs=0.003)
    top, bottom = (a[2] for a in aimed if a[2]["level_m"] or a[2]["beside_m"])
    assert top == {"level_m": config.TILE_THICKNESS_M, "beside_m": 0.0} and bottom == {"level_m": 0.0, "beside_m": config.TILE_THICKNESS_M}
    assert events_of(folder, "hand_end")[0]["result"] == "end" and not events_of(folder, "crude_break")


def test_a_stack_not_read_forward_and_back_is_picked_by_the_default_policy_without_asking(monkeypatch, tmp_path):
    from mahjong import scripted_aim
    script, aimed, rigs = scripted_hand(monkeypatch, tmp_path)
    real, looks = scripted_aim.look_at_wall, []

    def look(rig, station, layer, ask):
        seen = real(rig, station, layer, ask)
        looks.append(layer)
        return {**seen, "xy": [seen["xy"][0], seen["xy"][1] + 0.005], "along_m": None, "learned": True} if layer == "top" else seen
    monkeypatch.setattr(scripted_aim, "look_at_wall", look)
    folder, prompts = run(script, [*FWD, "--unattended"], [*LIGHT, "", "e", ""])
    assert len(prompts) == 6 and looks == ["top", "bottom"]         # no more than a hand with every stack read
    assert all(p["held"] for p in events_of(folder, "crude_pick")) and not events_of(folder, "crude_break")
    by = {(a["turn"], a["step"]): a["policy"] for a in events_of(folder, "attempt")}
    assert by.pop((1, "draw")) == rigs[0].learned.id != "scripted_pick" and set(by.values()) == {"scripted_pick"}
    draw = next(a for a in events_of(folder, "attempt") if a["step"] == "draw")
    at = next(s["xy"] for s in layout.load("wall-stations-fwd")["spots"] if s["id"] == "L2")
    assert draw["picked_xy"] == pytest.approx([at[0], at[1] + 0.005], abs=0.002)         # its hover starts where the camera had it
    assert not any(a[2]["level_m"] for a in aimed)              # the script was never sent to the top tile


def test_the_script_plays_on_when_the_default_policy_doesnt_load(capsys):
    from types import SimpleNamespace

    from mahjong.face_down_rig import Rig

    def no_gpu(_):
        raise RuntimeError("no CUDA GPUs are available")
    assert Rig.load_learned(no_gpu, []) is None and "will be asked about" in capsys.readouterr().out
    policy = SimpleNamespace(hover={})
    assert Rig.load_learned(lambda _: policy, []) is policy


def test_the_scripted_pick_looks_with_the_arm_parked_or_aside_for_the_wall_and_after_a_tile_was_set_down(monkeypatch, tmp_path):
    from mahjong import lay
    script, _, rigs = scripted_hand(monkeypatch, tmp_path, reads=HAND[:12] + ["EW", "3C", "8B"])      # the 3C takes EW's place
    from mahjong.arm import ASIDE_PAN_DEG
    at_rest, aside, pictures = [], [], lay.pictures

    def looked(table):
        arm = rigs[0].arm
        at_rest.append(arm.is_at_rest())
        aside.append(arm.commanded()["shoulder_pan"] == pytest.approx(ASIDE_PAN_DEG))
        return pictures(table)
    monkeypatch.setattr(lay, "pictures", looked)
    folder, _ = run(script, [*FWD, "--unattended"], [*LIGHT, "", "e", ""])
    zone = sum(p["step"] == "pick_from_zone" for p in events_of(folder, "crude_pick"))
    assert zone and sum(at_rest) == 1 + 2 + zone and sum(aside) == 2 and len(at_rest) == 1 + 2 * 2 + zone        # aside: the wall, once a turn. The hand once; each turn the table and the wall; the drop zone


@pytest.mark.parametrize("policy", ["scripted_pick", "sim"])
def test_every_pick_turns_the_jaws_to_the_slot_as_it_sets_down(monkeypatch, tmp_path, policy):
    from mahjong.arm import Arm
    script, got, place = script_in(monkeypatch, tmp_path, HAND), set(), Arm.place
    monkeypatch.setattr(Arm, "place", lambda self, *a, **k: (got.add(round(k["heading_deg"], 1)), place(self, *a, **k))[1])
    run(script, [*FWD[:-1], policy], [*LIGHT, "", "q"])
    assert got == {7.7}


def test_the_scripted_pick_looks_again_after_a_miss_and_asks_after_an_esc(monkeypatch, tmp_path):
    from mahjong import face_down_rig
    real, calls = face_down_rig.Rig.pick, []

    def pick(self, name, spot, **k):
        calls.append(name)
        if calls.count(name) == 1 and name in ("reg_S4", "reg_S8"):         # the first go comes down beside the tile
            out = real(self, name, spot, **{**k, "aim_xy": [k["aim_xy"][0] + 0.022, k["aim_xy"][1]]})
            if name == "reg_S8":
                out["run"]["stop_reason"] = "aborted"
            return out
        return real(self, name, spot, **k)
    monkeypatch.setattr(face_down_rig.Rig, "pick", pick)
    script, _, _ = scripted_hand(monkeypatch, tmp_path)
    folder, prompts = run(script, [*FWD, "--unattended"], [*LIGHT, "", "", "e", ""])
    assert calls.count("reg_S4") == calls.count("reg_S8") == 2
    assert sum("Check the tile is where it should be" in p for p in prompts) == 1      # S8's, stopped by a person
    assert [e["spot"] for e in events_of(folder, "lay_check")].count("S4") >= 2
    assert not any(b["by_hand"] for b in events_of(folder, "crude_break"))


def test_a_tile_the_look_cant_place_is_asked_about_before_the_arm_goes(monkeypatch, tmp_path):
    script, _, rigs = scripted_hand(monkeypatch, tmp_path, lambda mat: tile_at(mat, "S6").update(yaw_deg=70.0))
    answers, prompts = iter([*LIGHT, ""]), []

    def ask(text):
        prompts.append(text)
        if "can't tell where S6" in text:
            assert rigs[0].arm.is_at_rest() and not events_of(rigs[0].session.dir, "crude_pick")[5:]
            tile_at(rigs[0].mat, "S6")["yaw_deg"] = 0.0
            return ""
        return next(answers, "q")
    folder = script.main(["--sim", *FWD], ask=ask)
    assert sum("can't tell where" in p for p in prompts) == 1
    assert len(events_of(folder, "fd_register_read")) == 13 and all(p["held"] for p in events_of(folder, "crude_pick"))
    assert [i["step"] for i in events_of(folder, "intervention") if i["kind"] == "fd_by_hand"] == ["register"]


@pytest.mark.parametrize("answer, prompts_after, held", [("q", 0, 5), ("g", None, None)])
def test_q_at_the_look_stops_the_hand_and_g_goes_by_the_saved_place(monkeypatch, tmp_path, answer, prompts_after, held):
    script, aimed, _ = scripted_hand(monkeypatch, tmp_path, lambda mat: mat.tiles.remove(tile_at(mat, "S6")))
    folder, prompts = run(script, FWD, [*LIGHT, "", answer])
    at = next(i for i, p in enumerate(prompts) if "can't tell where S6" in p)
    if answer == "q":
        assert len(prompts) - at - 1 == prompts_after and len(events_of(folder, "crude_pick")) == held
        assert not events_of(folder, "intervention") and events_of(folder, "hand_end")[0]["result"] == "quit"      # stopping isn't a rescue
    else:
        home = next(s for s in layout.load("even-hand13-fwd")["spots"] if s["id"] == "S6")
        assert aimed[5][:2] == (home["xy"], home["yaw_deg"])


def test_no_look_goes_by_the_saved_places(monkeypatch, tmp_path):
    from mahjong import lay
    script, aimed, _ = scripted_hand(monkeypatch, tmp_path)
    monkeypatch.setattr(lay, "pictures", lambda _: pytest.fail("looked"))
    run(script, [*FWD, "--unattended", "--no-look"], [*LIGHT, "", "e", ""])
    assert [a[0] for a in aimed[:13]] == [s["xy"] for s in layout.load("even-hand13-fwd")["spots"]]


@pytest.mark.parametrize("argv", [["--layout", "even-hand13"], ["--wall-layout", "wall-stations"], ["--top-back-mm", "10"], ["--dagger-dataset", "x/y"]])
def test_the_scripted_pick_plays_only_where_it_was_measured(argv):
    import play_face_down as script
    with pytest.raises(SystemExit):
        script.parse_args([*FWD, *argv])
    assert script.parse_args([]).policy is None         # the registry's default, as ever


def test_a_quit_while_the_hand_is_read_is_reported_with_gaps(monkeypatch, tmp_path, capsys):
    import session_report
    script, _, _ = scripted_hand(monkeypatch, tmp_path, lambda mat: mat.tiles.remove(tile_at(mat, "S6")))
    folder, _ = run(script, FWD, [*LIGHT, "", "q"])
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["session_report.py", str(folder)])
    session_report.main()
    assert "hand ? ? ?" in capsys.readouterr().out


def test_a_quit_at_the_wall_look_doesnt_have_the_wall_fed_again(monkeypatch, tmp_path):
    from mahjong import lay
    script, _, _ = scripted_hand(monkeypatch, tmp_path)
    wall, calls = lay.wall, []

    def strayed(*a):
        calls.append(1)
        return {"xy": [0.09, 0.2], "across_m": 0.02, "far": True, "read": {}} if len(calls) == 3 else wall(*a)
    monkeypatch.setattr(lay, "wall", strayed)
    folder, prompts = run(script, [*FWD, "--unattended"], [*LIGHT, "", "", "q"])          # fed before turn 3, then q at its look
    assert "too far to go for" in prompts[-1] and events_of(folder, "hand_end")[0]["result"] == "quit"
    left = face_down_play.unfinished_turn(read_events(folder), 2)
    assert left == {"turn": 3, "layer": "top", "choice": None, "drawn": False}          # so --resume draws again and asks for no feed


def one_high_wall(monkeypatch, *stacks):
    """The sim's wall with these stacks (0: the first) only one tile high: nothing for the jaws at the top tile's height there."""
    import play_face_down as script
    from mahjong.sim import SimRobot
    grasp, feed, fed = SimRobot._grasp, script.Player.feed_wall, [0]
    monkeypatch.setattr(script.Player, "feed_wall", lambda self: (fed.append(1), feed(self))[1])
    monkeypatch.setattr(SimRobot, "_grasp", lambda self: None if self.level_m and sum(fed) in stacks else grasp(self))


def test_a_stack_one_tile_high_is_found_out_by_the_draw_and_the_next_one_is_taken_as_two_again(monkeypatch, tmp_path):
    """20261229_231039_play_fd: the wall was laid one high, and turn 1 closed on nothing and asked."""
    script, aimed, _ = scripted_hand(monkeypatch, tmp_path, reads=HAND + ["4D", "8B", "9B"])
    one_high_wall(monkeypatch, 0)
    folder, prompts = run(script, [*FWD, "--unattended"], [*LIGHT, "", "", "e", ""])
    assert len(prompts) == 7            # light, the hand laid, two feeds, the end check: nothing about the miss
    draws = [(p["turn"], p["held"], bool(p["hover_raise_m"])) for p in events_of(folder, "crude_pick") if p["step"] == "draw"]
    assert draws == [(1, False, True), (1, True, False), (2, True, True), (3, True, False)]
    wall = [a[2]["level_m"] > 0 for a in aimed if a[2]["level_m"] or a[2]["beside_m"]]
    assert wall == [True, False, True, False] and [e["turn"] for e in events_of(folder, "fd_one_high")] == [1]
    assert not events_of(folder, "crude_break") and events_of(folder, "hand_end")[0]["result"] == "end"


def test_a_resume_knows_what_is_left_on_a_wall_that_was_one_high(monkeypatch, tmp_path):
    script, _, _ = scripted_hand(monkeypatch, tmp_path, reads=HAND + ["4D", "8B", "9B"])
    one_high_wall(monkeypatch, 0)
    first, _ = run(script, FWD, [*LIGHT, "", "", "", "q"])              # turn 1's only tile, then quit after it
    assert json.loads((first / "checkpoint.json").read_text())["wall_left"] == 0
    second, prompts = run(script, [*FWD, "--resume"], [*LIGHT, "", "", "end", ""])
    assert any("Feed the wall" in p for p in prompts)       # turn 2 is another stack's top tile, not the bottom one of turn 1's
    assert [bool(p["hover_raise_m"]) for p in events_of(second, "crude_pick") if p["step"] == "draw"] == [True]


def test_a_policys_miss_at_the_top_asks_and_a_person_can_say_the_stack_is_one_high(monkeypatch, tmp_path):
    from mahjong import face_down_rig
    script, real = script_in(monkeypatch, tmp_path, HAND + ["4D"]), face_down_rig.Rig.pick

    def pick(self, name, spot, **k):
        out = real(self, name, spot, **k)
        if name.endswith("_top"):
            self.arm.robot.holding = False
            out["holding"] = False
        return out
    monkeypatch.setattr(face_down_rig.Rig, "pick", pick)
    folder, prompts = run(script, [], [*LIGHT, "", "", "1", "", "end", ""])
    assert sum("1 = the stack is only one tile high" in p for p in prompts) == 1
    assert events_of(folder, "fd_one_high")[0]["by"] == "a person said so"
    assert json.loads((folder / "checkpoint.json").read_text())["wall_left"] == 0


@pytest.mark.parametrize("answer, left", [("0", 0), ("", 1)])
def test_a_top_tile_drawn_by_hand_asks_what_is_left_on_the_station(monkeypatch, tmp_path, answer, left):
    """Counted as one of two, a one-high stack's tile left the robot going low for a tile that wasn't there (code review)."""
    from mahjong import crude_run
    script = script_in(monkeypatch, tmp_path, HAND)
    real = crude_run.Run.pick
    monkeypatch.setattr(crude_run.Run, "pick", lambda self, step, *a, **k: None if step == "draw" else real(self, step, *a, **k))
    folder, prompts = run(script, [], [*LIGHT, "", "", "", answer, "4D", "", "q"])
    assert sum("Is there a tile left on F?" in p for p in prompts) == 1
    assert json.loads((folder / "checkpoint.json").read_text())["wall_left"] == left
    assert [e["left"] for e in events_of(folder, "fd_wall_left")] == [left]
    assert face_down_play.unfinished_turn(read_events(folder), 0, 2)["layer"] == ("top" if left else "bottom")       # had it stopped in that turn


def test_a_stack_wrongly_found_one_high_is_put_right_by_the_person_who_draws_by_hand(monkeypatch, tmp_path):
    """The jaws shut beside a real top tile: with one tile taken to be all there was, the next stack was fed onto the one left (code review)."""
    from mahjong import crude_run
    script = script_in(monkeypatch, tmp_path, HAND)
    real = crude_run.Run.pick
    monkeypatch.setattr(crude_run.Run, "pick", lambda self, step, *a, **k: self.found_one_high("the jaws closed on nothing") if step == "draw" else real(self, step, *a, **k))
    folder, _ = run(script, [], [*LIGHT, "", "", "", "", "4D", "", "q"])           # by hand, and yes, one is left
    assert json.loads((folder / "checkpoint.json").read_text())["wall_left"] == 1
    assert face_down_play.unfinished_turn(read_events(folder), 0, 2)["layer"] == "top"


def test_a_quit_after_a_draw_by_hand_has_its_tile_put_back_first(monkeypatch, tmp_path):
    """Neither a held pick nor a read was logged, so the resume left the tile on the drop zone and drew another onto it (code review)."""
    from mahjong import crude_run
    script = script_in(monkeypatch, tmp_path, HAND)
    real = crude_run.Run.pick
    monkeypatch.setattr(crude_run.Run, "pick", lambda self, step, *a, **k: None if step == "draw" else real(self, step, *a, **k))
    folder, prompts = run(script, [], [*LIGHT, "", "", "", "q"])
    assert "Is there a tile left on F?" in prompts[-1]
    left = face_down_play.unfinished_turn(read_events(folder), 0, 2)
    assert left["drawn"] and "on top of the stack on station F" in face_down_play.unfinished_lines(left, "F")[0]


@pytest.mark.parametrize("why, change", [("a policy", {}), ("not read", {}), ("esc", {"run": {"stop_reason": "aborted"}}),
                                         ("never closed", {"gripper_command": 18.5}), ("something in the jaws", {"gripper_measured": 6.0}), ("squeezed out", {})])
def test_only_an_empty_close_where_the_camera_had_the_stack_shows_one_high(monkeypatch, tmp_path, why, change):
    p = player(monkeypatch, tmp_path)
    empty = [18.7, 18.7, 17.9, 16.1, 14.3, 12.7, 10.6, 8.8, 6.8, 4.6, 2.8, 1.4, 1.0, 0.3]            # 20261229_231039_play_fd's turn 1
    slipped = [18.7, 18.7, 18.0, 16.3, 14.6, 12.7, 11.1, 9.8, 8.8, 7.9, 7.2, 7.2, 5.0, 3.0, 1.0, 0.3]

    def trace(readings):
        np.savez(tmp_path / "act_trace.npz", state=np.array([[0.0] * 5 + [r] for r in readings]))
    trace(empty)
    missed = {"run": {"stop_reason": "gave up"}, "gripper_command": 0.0, "gripper_measured": 0.3, "attempt": tmp_path}
    p.wall_read = True
    assert p.shows_one_high(missed)
    p.wall_read = why != "not read"
    p.rig.scripted = why != "a policy"
    trace(slipped if why == "squeezed out" else empty)
    assert not p.shows_one_high({**missed, **change})


def player(monkeypatch, tmp_path, ask=lambda _: ""):
    """A Player over the sim, nothing played yet."""
    from mahjong import face_down_rig
    script = script_in(monkeypatch, tmp_path, HAND)
    args = script.parse_args(["--sim", *FWD])
    spots, station = layout.load(args.layout)["spots"], layout.load(args.wall_layout)["spots"][0]
    zone = {"id": "zone", "xy": [0.152, -0.011], "yaw_deg": 0.0}
    rig = face_down_rig.Rig(args, [station, zone, *spots], ["base_view_1"], sim_empty=[zone])
    rig.open_session("play_fd")
    return script.Player(rig, args, ask, SLOTS, station, zone, None, {})


def test_a_picture_is_dropped_once_a_person_has_reached_in(monkeypatch, tmp_path):
    from mahjong import lay
    p = player(monkeypatch, tmp_path)
    looks = iter([{"xy": [0.09, 0.2], "across_m": 0.02, "far": True, "read": {}}, {"xy": [0.09, 0.2], "across_m": 0.0, "far": False, "read": {}}])
    monkeypatch.setattr(lay, "wall", lambda *_: next(looks))
    assert p.aim("draw", p.station, "top", False)["aim_xy"] == [0.09, 0.2] and p.view is None          # the wall was moved
    p.look_over()
    monkeypatch.setattr(p, "confirm", lambda *a, **k: (p.reads.append({"guess": "4D"}), ("4D", [], [], None))[1])
    monkeypatch.setattr(p, "guess", lambda *a, **k: None)
    p.in_jaws = ({}, "top")
    p.read([], [])
    assert p.view is not None           # read in the jaws: nobody touched the table
    p.in_jaws = None
    p.read([], [])
    assert p.view is None               # on the drop zone, lifted to be named


def zone_look(monkeypatch, p, *reads):
    """p's looks at the zone give `reads` ((dx, dy) in mm off it, or None) one after another, the slots' their tiles; returns the pictures taken."""
    from mahjong import lay
    pictures, left = [], list(reads)
    monkeypatch.setattr(lay, "pictures", lambda _: pictures.append(1) or [np.zeros((4, 4, 3), np.uint8)])

    def flat(view, xy, yaw, *a, reach_m=None, **k):
        off = (0, 0) if reach_m is None else left.pop(0)
        at = None if off is None else [xy[0] + off[0] / 1000, xy[1] + off[1] / 1000]
        return {"xy": at, "aim_xy": at or list(xy), "yaw_deg": yaw, "turned_deg": 0.0, "read": {"why": "no clear outline there"} if at is None else {}}
    monkeypatch.setattr(lay, "flat", flat)
    return pictures


def test_a_zone_tile_toward_s5_is_gone_for_without_asking_and_hovered_over(monkeypatch, tmp_path):
    p = player(monkeypatch, tmp_path, ask=lambda text: pytest.fail(text))
    zone_look(monkeypatch, p, (8, 15))
    aim = p.aim("pick_from_zone", p.zone_spot, "flat", False)
    assert aim["aim_xy"] == p.rig.beside["zone"] == pytest.approx([0.160, 0.004])
    assert events_of(p.rig.session.dir, "zone_room")[0]["beside"] == "S5"


def test_an_unread_zone_tile_gets_a_second_picture_before_a_person(monkeypatch, tmp_path):
    p = player(monkeypatch, tmp_path, ask=lambda text: pytest.fail(text))
    pictures = zone_look(monkeypatch, p, None, (2, 2))
    assert p.aim("pick_from_zone", p.zone_spot, "flat", False)["aim_xy"] and len(pictures) == 2


def test_a_zone_tile_still_unread_asks_once_and_keeps_the_picture(monkeypatch, tmp_path):
    asked = []
    p = player(monkeypatch, tmp_path, ask=lambda text: asked.append(text) or "h")
    pictures = zone_look(monkeypatch, p, None, None)
    assert p.aim("pick_from_zone", p.zone_spot, "flat", False) is None and len(asked) == 1 and len(pictures) == 2
    assert "can't tell where" in asked[0] and list(p.rig.session.dir.glob("unread_*zone*.jpg"))


def test_jaws_with_no_room_ask_by_the_neighbours_name_unless_its_slot_was_just_emptied(monkeypatch, tmp_path):
    asked = []
    p = player(monkeypatch, tmp_path, ask=lambda text: asked.append(text) or "h")
    zone_look(monkeypatch, p, (0, 23), (0, 23))
    assert p.aim("pick_from_zone", p.zone_spot, "flat", False) is None and "S5's tile is about" in asked[0]
    monkeypatch.setattr(p, "ask", lambda text: "g")
    zone_look(monkeypatch, p, (0, 23), (0, 23))
    assert p.aim("pick_from_zone", p.zone_spot, "flat", False)["aim_xy"] == pytest.approx([0.152, 0.012])
    p.emptied = "S5"
    assert p.aim("pick_from_zone", p.zone_spot, "flat", False)["aim_xy"] and len(asked) == 1


def test_a_tight_zone_tile_gone_for_anyway_is_hovered_over(monkeypatch, tmp_path):
    p = player(monkeypatch, tmp_path, ask=lambda text: "g")
    zone_look(monkeypatch, p, (0, 23))
    assert p.aim("pick_from_zone", p.zone_spot, "flat", False)["aim_xy"] == p.rig.beside["zone"]


def test_a_zone_tile_turned_too_far_isnt_offered_as_one_with_little_room(monkeypatch, tmp_path):
    """Its yaw is only the layout's then, so g mustn't close on it as if it were known."""
    from mahjong import lay
    asked = []
    p = player(monkeypatch, tmp_path, ask=lambda text: asked.append(text) or "g")
    zone_look(monkeypatch, p)
    near = lay.flat
    monkeypatch.setattr(lay, "flat", lambda view, xy, yaw, *a, reach_m=None, **k: near(view, xy, yaw) if reach_m is None else
                        {"xy": [xy[0], xy[1] + 0.023], "yaw_deg": yaw, "turned_deg": 0.0, "read": {"why": "it's turned about 80 degrees", "past": True}})
    assert "aim_xy" not in p.aim("pick_from_zone", p.zone_spot, "flat", False) and "turned about 80" in asked[0]


def test_a_neighbour_turned_too_far_to_say_counts_lying_both_ways(monkeypatch, tmp_path):
    from mahjong import lay
    p = player(monkeypatch, tmp_path)
    monkeypatch.setattr(lay, "flat", lambda view, xy, yaw, *a, **k: {"xy": list(xy), "yaw_deg": yaw, "turned_deg": 0.0, "read": {"past": True}})
    p.view, turns = [], {}
    for slot, (_, yaw) in p.beside_zone(p.rig.realsense or p.rig.desk_camera):
        turns.setdefault(slot, []).append(yaw)
    assert turns["S5"] == [2.7, 92.7]


def test_in_a_picture_from_after_its_slot_was_emptied_the_tile_there_is_the_zones(monkeypatch, tmp_path):
    p = player(monkeypatch, tmp_path)
    zone_look(monkeypatch, p)
    p.look_over()
    p.emptied, table = "S5", p.rig.realsense or p.rig.desk_camera
    assert "S5" in dict(p.beside_zone(table))           # the picture still shows its old tile
    p.look_over()
    assert "S5" not in dict(p.beside_zone(table)) and "S9" in dict(p.beside_zone(table))


def test_a_slot_filled_again_isnt_emptied_any_more(monkeypatch, tmp_path):
    script, _, _ = scripted_hand(monkeypatch, tmp_path, reads=HAND[:12] + ["EW", "3C", "8B"])      # the 3C takes EW's place, then a turn after it
    during = []
    pick = script.Player.pick

    def spy(self, step, *a, **k):
        during.append((step, self.emptied))
        return pick(self, step, *a, **k)
    monkeypatch.setattr(script.Player, "pick", spy)
    run(script, [*FWD, "--unattended"], [*LIGHT, "", "e", ""])
    assert any(step == "pick_from_zone" and slot for step, slot in during)
    assert not any(slot for step, slot in during if step != "pick_from_zone")


def test_a_tile_set_right_on_a_spot_forgets_where_the_last_one_lay(monkeypatch, tmp_path):
    from mahjong import return_place
    p = player(monkeypatch, tmp_path)
    p.rig.beside["zone"] = [0.16, 0.01]
    monkeypatch.setattr(p.rig, "place_for", lambda held, to, ask: {"xy": list(to["xy"]), "off_spot_m": 0.0, "blocked": False, "clear_m": 0.01, "neighbours": []})
    monkeypatch.setattr(return_place, "put_down", lambda *a, **k: ({"ok": True}, (0.0, 0.0)))
    pick = {"run": {}, "hover": {"hover_xy": [0.1, 0.1], "offset_m": 0.04}}
    monkeypatch.setattr("mahjong.face_down_rig.grip_for_return", lambda *a: [0.1, 0.1])
    p.rig.set_down(pick, p.zone_spot, p.zone_spot)
    assert "zone" not in p.rig.beside


def test_q_at_a_regrips_look_stops_the_hand(monkeypatch, tmp_path):
    p = player(monkeypatch, tmp_path, ask=lambda _: "q")          # nothing on the zone: it can't be placed
    assert p.regrip(p.zone_spot, 1) is None and p.quitting


@pytest.mark.parametrize("stop, again", [("gave up", True), ("cap", True), ("aborted", False), ("camera", False)])
def test_what_is_tried_again_without_asking(monkeypatch, tmp_path, stop, again):
    p = player(monkeypatch, tmp_path)
    assert p.goes_again({"run": {"stop_reason": stop}}, "flat") == again and not p.goes_again({"run": {"stop_reason": stop}}, "top")


# --- the hand revealed at the start (--reveal) ---

def revealed_hand(monkeypatch, tmp_path, laid=lambda mat: None, flipped=lambda mat: None, reads=("4D", "8B")):
    """The script, with what a person might get wrong laying the hand face up (`laid`) or turning it over (`flipped`)."""
    script = script_in(monkeypatch, tmp_path, list(reads))
    lay, flip = face_down_play.sim_reveal, face_down_play.sim_flip
    monkeypatch.setattr(face_down_play, "sim_reveal", lambda mat, spots: (lay(mat, spots), laid(mat)))
    monkeypatch.setattr(face_down_play, "sim_flip", lambda mat, spots: (flip(mat, spots), flipped(mat)))
    return script


def on(mat, slot):
    return mat.nearest(*next(s["xy"] for s in layout.load("even-hand13")["spots"] if s["id"] == slot))


@pytest.mark.parametrize("argv, answers", [
    (["--unattended"], ["", "", "", "e", ""]),                  # laid, names right, turned over; turn 3's feed: empty; end check
    ([], ["", "", "", "", "", "", "", "e", ""])])               # attended: each draw's name and each turn's end too
def test_a_revealed_hand_is_named_from_above_turned_over_and_played(monkeypatch, tmp_path, argv, answers):
    script = revealed_hand(monkeypatch, tmp_path)
    folder, prompts = run(script, ["--reveal", *argv], [*LIGHT, *answers])
    assert len(prompts) == 3 + len(answers)
    assert "FACE UP" in prompts[3] and "against the table" in prompts[4] and "GREEN side up" in prompts[5]
    (confirmed,) = events_of(folder, "fd_hand_confirmed")
    assert confirmed["hand"] == dict(zip(SLOTS, face_down_play.SIM_HAND)) and confirmed["by"] == "person" and not confirmed["fixed"]
    picks = events_of(folder, "crude_pick")
    assert picks and not any(p["step"].startswith("register") for p in picks) and not events_of(folder, "fd_register_read")
    assert all(s["spot"].startswith("draw") for s in events_of(folder, "holdup_shot"))         # the 13 leave no photos to review
    (end,) = events_of(folder, "hand_end")
    assert end["result"] == "end" and end["turns"] == 2 and end["grade"] == "clean" and end["reads"] == 2
    assert (folder / "reveal.jpg").exists() and (folder / "flipped.jpg").exists()


def test_a_revealed_hand_s_name_a_person_corrects_is_a_question_in_the_grade(monkeypatch, tmp_path):
    script = revealed_hand(monkeypatch, tmp_path)
    folder, _ = run(script, ["--reveal", "--unattended"], [*LIGHT, "", "S1=9B", "", "", "e", ""])
    (confirmed,) = events_of(folder, "fd_hand_confirmed")
    assert confirmed["hand"]["S1"] == "9B" and confirmed["fixed"] == {"S1": "9B"}
    assert events_of(folder, "fd_turn_start")[0]["hand"]["S1"] == "9B" and events_of(folder, "hand_end")[0]["grade"] == "attended"


def test_a_slot_that_cant_be_read_face_up_is_put_right_or_named(monkeypatch, tmp_path):
    def laid(mat):
        on(mat, "S2")["tile_name"] = config.BACK
        mat.names = [*mat.names, config.BACK]
        mat.tiles.remove(on(mat, "S4"))
        faint = on(mat, "S9")               # seen, but too unsure to name
        mat.tiles.remove(faint)
        mat.faint = [{"tile_name": "8C", "confidence": 0.2, "xy": tuple(faint["xy"])}]
        mats.append((mat, faint))
    mats, spots, prompts = [], {s["id"]: s["xy"] for s in layout.load("even-hand13")["spots"]}, []
    script = revealed_hand(monkeypatch, tmp_path, laid)
    answers = iter([*LIGHT, "", "", "9C", "", "", "e", ""])

    def ask(text):
        prompts.append(text)
        mat, faint = mats[0] if mats else (None, None)
        if "Not ready to read" in text:
            on(mat, "S2")["tile_name"] = "2C"
            mat.tiles.append({"tile_name": "5C", "xy": list(spots["S4"])})
        if "GREEN side up" in text:
            mat.tiles.append(faint)
        return next(answers)
    folder = script.main(["--sim", "--layout", "even-hand13", "--wall-layout", "wall-stations", "--station", "F", "--reveal", "--unattended"], ask=ask)
    assert "S2 green side up, S4 no tile seen" in prompts[4] and "S9" not in prompts[4]
    assert "can't name the tile on S9" in prompts[5]
    assert events_of(folder, "fd_hand_confirmed")[0]["hand"] == dict(zip(SLOTS, face_down_play.SIM_HAND))


@pytest.mark.parametrize("answer, turns", [("g", 2), ("q", None)])
def test_the_arm_waits_until_every_tile_is_turned_over(monkeypatch, tmp_path, answer, turns):
    def one_left(mat):
        on(mat, "S5")["tile_name"] = "5C"
    script = revealed_hand(monkeypatch, tmp_path, flipped=one_left)
    folder, prompts = run(script, ["--reveal", "--unattended"], [*LIGHT, "", "", "", "", answer, "e", ""])      # asked twice
    assert all("S5 still face up (5C)" in p for p in prompts[6:8])
    assert len(events_of(folder, "fd_turn_start")) == (turns + 1 if turns else 0)
    if answer == "q":
        assert not events_of(folder, "crude_pick") and not (folder / "checkpoint.json").exists()


def test_a_back_one_scan_misses_isnt_asked_about(monkeypatch, tmp_path):
    script = revealed_hand(monkeypatch, tmp_path, flipped=lambda mat: mat.flicker_at(on(mat, "S5")["xy"]))
    folder, prompts = run(script, ["--reveal", "--unattended"], [*LIGHT, "", "", "", "e", ""])
    assert len(prompts) == 8 and not any("Not all turned over" in p for p in prompts)


def test_what_keeps_the_arm_from_a_hand_just_turned_over():
    spots = [{"id": f"S{i}", "xy": [0.1, 0.1 * i]} for i in range(1, 7)]
    back = lambda i, off=0.0: {"tile_name": config.BACK, "xy": (0.1 + off, 0.1 * i)}
    face = lambda i: {"tile_name": "5C", "xy": (0.1, 0.1 * i)}
    first = {"S1": None, "S2": face(2), "S3": back(3), "S4": {**face(4), "faint": True}, "S5": back(5, off=0.02), "S6": back(6, off=0.008)}
    later = {**first, "S2": back(2), "S3": None}        # S2's face read once is enough; S3's back missed once isn't held against it
    wrong = face_down_play.not_flipped([first, later], spots, sees_backs=True)
    assert wrong == {"S1": "no back seen", "S2": "still face up (5C)", "S4": "no back seen", "S5": "20 mm off its outline"}
    assert list(face_down_play.not_flipped([first, {**first, "S2": None}], spots, sees_backs=False)) == ["S2", "S5"]


def test_the_revealed_hand_s_window_picks_out_the_doubtful_names():
    from mahjong import sim
    from mahjong.identity import Votes
    spots, votes = layout.load("even-hand13")["spots"], Votes()
    mat = sim.SimPerception([(n, *s["xy"]) for n, s in zip(HAND, spots)])
    seen = face_down_play.at_slots(spots, mat.detect_tiles(), mat.faint)
    for slot, tile in seen.items():
        votes.add(slot, tile)
    hand = {slot: face_down_play.reveal_guess(votes, slot)["name"] for slot in SLOTS}
    assert hand == dict(zip(SLOTS, HAND))
    out = face_down_play.reveal_frame(mat.snapshot(), spots, seen, {**hand, "S1": None}, votes, mat.intrinsics, mat.T_cam_to_base)
    assert out.ndim == 3 and out.shape[0] > 480


def test_a_revealed_hand_carries_on_as_one_and_plays_with_the_scripted_pick(monkeypatch, tmp_path):
    script = revealed_hand(monkeypatch, tmp_path)
    first, _ = run(script, [*FWD, "--reveal", "--unattended"], [*LIGHT, "", "", "", "q"])           # quit at turn 3's feed
    assert all(p["held"] for p in events_of(first, "crude_pick")) and not events_of(first, "crude_break")
    second, prompts = run(script, [*FWD, "--resume", "--unattended"], [*LIGHT, "e", ""])
    assert not any("FACE UP" in p for p in prompts)
    starts = [events_of(f, "session_start")[0] for f in (first, second)]
    assert starts[0]["reveal"] and starts[1]["reveal"] and hand_tally.setup_of(starts[0]) == hand_tally.setup_of(starts[1])


@pytest.mark.parametrize("other", ["--resume", "--end-check", "--report"])
def test_reveal_is_for_a_new_hand(other):
    import play_face_down as script
    with pytest.raises(SystemExit):
        script.parse_args(["--reveal", other])


def test_a_tile_left_beside_its_slot_is_looked_for_there_and_straightening_drops_the_picture(monkeypatch, tmp_path):
    from mahjong import lay
    p = player(monkeypatch, tmp_path)
    slot = p.spot_of["S9"]
    left = [slot["xy"][0] - 0.004, slot["xy"][1] + 0.013]          # 14mm off, out of the look's sight once the landing's own error is on it
    p.rig.beside["S9"], looked = left, []
    monkeypatch.setattr(lay, "flat", lambda view, xy, yaw, *a, **k: (looked.append(xy), {"xy": list(xy), "aim_xy": list(xy), "yaw_deg": yaw, "turned_deg": 0.0, "read": {}})[1])
    assert p.aim("pick_from_hand", slot, "flat", False)["aim_xy"] == left and looked == [left]
    assert p.view is not None
    monkeypatch.setattr(p.rig, "set_down", lambda pick, frm, spot, layer, ask, **_: (ask("Straighten them"), ({"ok": True}, (0.0, 0.0), {"spot": "S9"}))[1])
    assert p.set_down("place_in_hand", {}, p.zone_spot, slot) and p.view is None


def test_a_run_of_grips_off_the_same_way_stops_an_unattended_hand_to_ask(monkeypatch, tmp_path):
    from mahjong import wrist_shadow
    monkeypatch.setattr(wrist_shadow, "log", lambda *a, **k: {"would": "shift", "along_mm": -6.0, "across_mm": 0.0, "crooked_deg": 0.0})
    script, _, _ = scripted_hand(monkeypatch, tmp_path)
    folder, prompts = run(script, [*FWD, "--unattended"], [*LIGHT, "", "q"])
    assert "too far out" in prompts[-1] and len(events_of(folder, "crude_pick")) == 3 and events_of(folder, "grip_drift")[0]["off"][0]["median_mm"] == -6.0
    folder, prompts = run(script, [*FWD, "--unattended"], [*LIGHT, "", "", "", "e", ""])        # gone on: not asked again
    assert sum("too far out" in p for p in prompts) == 1 and len(events_of(folder, "crude_pick")) > 13


def test_a_quit_over_the_grips_at_a_draw_doesnt_have_the_wall_fed_twice(monkeypatch, tmp_path):
    from mahjong import drift_guard
    script, _, _ = scripted_hand(monkeypatch, tmp_path)
    at_wall = []
    monkeypatch.setattr(script.Player, "feed_wall", lambda self: at_wall.append(self.turn_no) or "")
    monkeypatch.setattr(drift_guard, "grips_ok", lambda *a, **k: not at_wall)
    folder, _ = run(script, [*FWD, "--unattended"], [*LIGHT, ""])
    left = face_down_play.unfinished_turn(read_events(folder), 2)            # the first stack is laid with the hand: the first feed is turn 3's
    assert at_wall == [3] and left["turn"] == 3 and not left["drawn"]


def test_a_camera_that_moved_can_stop_the_hand_before_it_is_laid(monkeypatch, tmp_path):
    from mahjong import drift_guard
    script, aimed, rigs = scripted_hand(monkeypatch, tmp_path)
    monkeypatch.setattr(drift_guard, "camera_ok", lambda *a, **k: "quit")
    folder, prompts = run(script, FWD, LIGHT)
    assert not aimed and not rigs and len(prompts) == len(LIGHT) and events_of(folder, "session_end")


@pytest.mark.parametrize("answer", ["", "g"])
def test_a_hand_that_stopped_to_ask_where_the_wall_stands_isnt_clean(monkeypatch, tmp_path, answer):
    from mahjong import lay
    wall, calls = lay.wall, []

    def far_once(*a):
        calls.append(1)
        return {"xy": [0.09, 0.2], "across_m": 0.02, "far": True, "read": {}} if len(calls) == 1 else wall(*a)
    monkeypatch.setattr(lay, "wall", far_once)
    script, _, _ = scripted_hand(monkeypatch, tmp_path)
    folder, prompts = run(script, [*FWD, "--unattended"], [*LIGHT, "", answer, "", "e", ""])
    assert sum("too far to go for" in p for p in prompts) == 1
    asked = [i for i in events_of(folder, "intervention") if i["kind"] == "fd_asked"]
    end = events_of(folder, "hand_end")[0]
    assert [i["step"] for i in asked] == ["draw"] and (end["grade"], end["asks"], end["rescues"]) == ("attended", 1, 0)


def test_a_hand_that_stopped_over_the_grips_isnt_clean(monkeypatch, tmp_path):
    from mahjong import wrist_shadow
    monkeypatch.setattr(wrist_shadow, "log", lambda *a, **k: {"would": "shift", "along_mm": -6.0, "across_mm": 0.0, "crooked_deg": 0.0})
    script, _, _ = scripted_hand(monkeypatch, tmp_path)
    folder, _ = run(script, [*FWD, "--unattended"], [*LIGHT, "", "", "", "e", ""])
    assert events_of(folder, "hand_end")[0]["grade"] == "attended"


def test_a_miss_a_person_was_asked_about_isnt_clean(monkeypatch, tmp_path):
    from mahjong import face_down_rig
    real, calls = face_down_rig.Rig.pick, []

    def pick(self, name, spot, **k):
        calls.append(name)
        if len(calls) == 1:             # comes down beside the tile
            k = {**k, "aim_xy": [k["aim_xy"][0] + 0.022, k["aim_xy"][1]]}
        return real(self, name, spot, **k)
    monkeypatch.setattr(face_down_rig.Rig, "pick", pick)
    script, _, _ = scripted_hand(monkeypatch, tmp_path)
    monkeypatch.setattr(script.Player, "goes_again", lambda *a: False)      # as after a policy's miss, or one at the wall
    folder, prompts = run(script, [*FWD, "--unattended"], [*LIGHT, "", "", "", "e", ""])
    assert sum("Check the tile is where it should be" in p for p in prompts) == 1
    assert events_of(folder, "hand_end")[0]["grade"] == "attended"


def test_a_draw_the_script_doesnt_go_down_for_is_asked_about_but_is_no_attempt(monkeypatch, tmp_path):
    from mahjong import play_log
    from mahjong.scripted_pick import Picker
    start, calls = Picker.start, []

    def once(self, *a):
        calls.append(1)
        ok = start(self, *a)
        if len(calls) == 1:
            del self.points
            self.phase, self.why, ok = "gave up", "out of reach", False
        return ok
    monkeypatch.setattr(Picker, "start", once)
    script, _, _ = scripted_hand(monkeypatch, tmp_path)
    folder, prompts = run(script, [*FWD, "--unattended"], [*LIGHT, "", "", "", "e", ""])
    events = read_events(folder)
    picks, attempts = events_of(folder, "crude_pick"), events_of(folder, "attempt")
    assert picks[0]["refused"] == "out of reach" and len(attempts) == len(picks) - 1 == len(play_log.pickups(events))
    assert "didn't go down" in events_of(folder, "crude_break")[0]["what"]
    assert sum("Check the tile is where it should be" in q for q in prompts) == 1 and events_of(folder, "hand_end")[0]["grade"] == "attended"
