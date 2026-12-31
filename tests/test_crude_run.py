"""The crude full run: its plan and record of breaks, and the whole script on the simulated arm."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mahjong import camera_poses, config, crude_run, game, base_cam, base_cam_collect, name_check
from mahjong.session import read_events

POSE = {j: 0.0 for j in config.ARM_JOINTS}
SLOTS = [f"S{i}" for i in range(1, 14)]
HAND = "1C,2C,3C,5C,5C,7C,7C,9C,9C,1B,1B,2C,3C"
LIGHT = ["", "", ""]


def test_a_hand_is_13_real_tiles_with_no_more_than_four_of_one():
    hand = crude_run.parse_hand(HAND, SLOTS)
    assert hand["S1"] == "1C" and hand["S13"] == "3C"
    for bad in ("1C,2C", ",".join(["1C"] * 12 + ["ZZ"]), ",".join(["1C"] * 13)):
        with pytest.raises(SystemExit):
            crude_run.parse_hand(bad, SLOTS)


def test_a_flat_wall_is_fed_every_draw_and_a_stacked_one_every_second():
    assert [(d["layer"], d["feed_before"]) for d in crude_run.draw_plan(3, False)] == [("flat", False), ("flat", True), ("flat", True)]
    assert [(d["layer"], d["feed_before"]) for d in crude_run.draw_plan(3, True)] == [("top", False), ("bottom", False), ("top", True)]


def test_the_summary_counts_breaks_per_step_and_scores_the_reader_only_where_it_guessed():
    breaks = [{"turn": 1, "step": "draw", "what": "missed", "by_hand": False}, {"turn": 2, "step": "draw", "what": "missed", "by_hand": True}]
    reads = [{"guess": "5C", "name": "5C", "face_hidden": False}, {"guess": "3C", "name": "2C", "face_hidden": False}, {"guess": None, "name": "9C", "face_hidden": True}]
    result = crude_run.summary(2, breaks, reads)
    assert result["breaks_per_step"] == {"draw": 2} and result["by_hand"] == 1
    assert (result["reader_right"], result["reader_guesses"], result["reads"], result["faces_not_visible"]) == (1, 2, 3, 1)
    assert any("turn 2 draw: missed (done by hand)" in line for line in crude_run.summary_lines(result, breaks))


def test_a_shallow_reading_is_between_empty_jaws_and_a_held_tile():
    assert crude_run.maybe_shallow(0.0, 3.3) and crude_run.maybe_shallow(0.0, 5.0)
    assert not crude_run.maybe_shallow(0.0, 0.9) and not crude_run.maybe_shallow(0.0, 7.5)      # empty; a proper hold
    assert not crude_run.maybe_shallow(20.0, 23.0)                                              # the jaws weren't shut


def test_a_slot_left_empty_is_never_the_discard_and_the_drawn_tile_always_can_be():
    candidates = [{"index": 6, "tile_name": "7C"}, {"index": 2, "tile_name": "3C"}, {"index": game.HAND_SIZE, "tile_name": "5C"}]
    assert crude_run.choose_allowed(candidates, SLOTS, ["S7"])["index"] == 2
    assert crude_run.choose_allowed(candidates, SLOTS, ["S7", "S3"])["index"] == game.HAND_SIZE
    with pytest.raises(SystemExit):
        crude_run.parse_slots("S99", SLOTS)
    assert crude_run.parse_slots(" s7 ,S3", SLOTS) == ["S7", "S3"]


def test_every_instruction_fits_the_camera_window():
    for step in (crude_run.flat_wall_step("F", 7), crude_run.flat_feed_step("F"), crude_run.place_step("the drop zone"), crude_run.place_step("S14")):
        assert all(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0] <= 828 for line in step["lines"])


class FakeReader:
    classes = ["5C", "9C"]

    def read_many(self, crops):
        return [{"name": "5C", "confidence": 0.8}, {"name": "9C", "confidence": 0.9}, {"name": "5C", "confidence": 0.7}][:len(crops)]


def test_the_held_tiles_name_comes_from_every_pose_with_a_box():
    frames = [np.zeros((480, 640, 3), np.uint8)] * 3
    read = base_cam.read_held(FakeReader(), frames, ["a", "b", "c"], {"a": [0, 0, 100, 100], "b": [0, 0, 100, 100], "c": [0, 0, 100, 100]})
    assert read["name"] == "5C" and read["confidence"] == pytest.approx(0.5) and read["votes"]["9C"] == 0.9
    assert base_cam.read_held(None, frames, ["a"] * 3, {"a": [0, 0, 100, 100]}) is None
    assert base_cam.read_held(FakeReader(), frames, ["z"] * 3, {"a": [0, 0, 100, 100]}) is None


# --- the whole script on the simulated arm ---

def script_in(monkeypatch, tmp_path):
    import crude_run as script
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr(config, "CAMERA_POSES", tmp_path / "poses.json")
    monkeypatch.setattr(base_cam, "READER", tmp_path / "none.pt")
    monkeypatch.setattr(base_cam_collect, "READ_POSES", ("base_view_1", "base_view_2"))
    camera_poses.save("base_view_1", POSE, "test")
    camera_poses.save("base_view_2", POSE, "test")
    return script


def run(script, argv, answers):
    prompts, answers = [], iter(answers)

    def ask(text):
        prompts.append(text)
        return next(answers, "q")
    return script.main(["--sim", "--hand", HAND, *argv], ask=ask), prompts


def events_of(folder, kind):
    return [e for e in read_events(folder) if e["type"] == kind]


def test_a_simulated_turn_draws_shows_reads_and_plays_the_discard(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder, prompts = run(script, ["--turns", "1"], [*LIGHT, "", "", "5C", ""])       # lighting, lay the hand, lay the wall, the name, nothing else went wrong
    assert any("ONE tile high" in p for p in prompts) and any("Lay the hand GREEN side up" in p for p in prompts)
    (read,) = events_of(folder, "crude_read")
    assert read["name"] == "5C" and read["guess"] is None
    (choice,) = events_of(folder, "discard_chosen")
    assert choice["drawn"] == "5C" and choice["tile_name"] == "5C"     # a third 5C: thrown
    assert choice["read"] == {"name": "5C", "confidence": None, "by": "person"}       # the sim has no reader: a person named it
    (done,) = events_of(folder, "turn_done")
    assert done["discarded"] == choice["tile_name"] and len(done["hand"]) == len(done["slots"]) == 13
    attempts = events_of(folder, "attempt")                       # each pick logged as the bench's and face-up play's are
    assert [a["attempt_dir"] for a in attempts] == [e["attempt_dir"] for e in events_of(folder, "crude_pick")]
    assert attempts[0]["step"] == "draw" and attempts[0]["face_down"] and attempts[0]["success"] and attempts[0]["policy"]
    # read and thrown with the tile still in the jaws: never set on the drop zone and picked up again
    assert [e["step"] for e in events_of(folder, "crude_pick")] == ["draw"] and not events_of(folder, "crude_set_down")
    assert not events_of(folder, "crude_break")
    summary = json.loads((folder / "crude_summary.json").read_text())
    assert summary["turns_done"] == 1 and summary["breaks"] == 0
    draw_dir = folder / events_of(folder, "crude_pick")[0]["attempt_dir"]
    assert len(list(draw_dir.glob("base_*.jpg"))) == 2           # one photo per saved pose


def watch_rests(monkeypatch):
    """Patches the arm and the rig: {"trips": [the step each trip back to rest came before], "asked_out": [questions asked with
    the arm out of rest], "rig": [the rig]}."""
    from mahjong import face_down_rig
    from mahjong.arm import Arm
    seen = {"trips": [], "asked_out": [], "rig": []}
    real_rest, real_init, real_resting = Arm.rest, face_down_rig.Rig.__init__, crude_run.Run.resting

    def rest(self):
        if not self.is_at_rest():
            seen["trips"].append(len(self.robot.sent))
        return real_rest(self)

    def init(self, *a, **kw):
        real_init(self, *a, **kw)
        seen["rig"].append(self)

    def resting(self, ask):
        asked = real_resting(self, ask)

        def checked(question):
            answer = asked(question)
            if not self.rig.arm.is_at_rest():
                seen["asked_out"].append(question)
            return answer
        return checked
    monkeypatch.setattr(Arm, "rest", rest)
    monkeypatch.setattr(face_down_rig.Rig, "__init__", init)
    monkeypatch.setattr(crude_run.Run, "resting", resting)
    return seen


def test_a_turn_goes_from_move_to_move_and_rests_only_to_ask(monkeypatch, tmp_path):
    """Draw, the base camera's poses, the zone, the container: straight from one to the next. A question still finds the arm
    at rest, and --via-rest goes back to rest between every move, as before."""
    answers = [*LIGHT, "", "", "5C", ""]
    seen = watch_rests(monkeypatch)
    run(script_in(monkeypatch, tmp_path / "direct"), ["--turns", "1"], answers)
    direct_trips, direct_commands = len(seen["trips"]), len(seen["rig"][-1].arm.robot.sent)
    assert seen["asked_out"] == []
    seen["trips"].clear()
    run(script_in(monkeypatch, tmp_path / "via"), ["--turns", "1", "--via-rest"], answers)
    via_trips, via_commands = len(seen["trips"]), len(seen["rig"][-1].arm.robot.sent)
    assert seen["asked_out"] == []
    # direct: before the name is asked and the end-of-turn question (2026-11-26: 2 trips, against 3 via rest; 5 via rest
    # when the drawn tile still went on the zone before it was thrown)
    assert direct_trips == 2 and via_trips > direct_trips, (direct_trips, via_trips)
    # commands go at 50 a second, so this is the time moving
    assert direct_commands < 0.8 * via_commands, (direct_commands, via_commands)


def track_places(monkeypatch):
    """Where the arm is after each move, run-length encoded: "camera" (a base_view pose), "raised" (RAISED_REST), "rest" or "mat"."""
    from mahjong.arm import Arm
    real, where = Arm.move_to, []

    def near(command, pose):
        return max(abs(command[j] - pose[j]) for j in config.ARM_JOINTS) < 1.0

    def move_to(self, target, duration):
        end = real(self, target, duration)
        label = ("camera" if near(end, POSE) else "raised" if near(end, config.RAISED_REST) else
                 "container" if near(end, config.discard_pose()) else "rest" if self.is_at_rest() else "mat")
        if not where or where[-1] != label:
            where.append(label)
        return end
    monkeypatch.setattr(Arm, "move_to", move_to)
    return where


def test_the_swing_from_the_wall_to_the_base_camera_goes_straight(monkeypatch, tmp_path):
    """The poses are in front of the LeKiwi base, as the wall is: the swing in no longer turns back past RAISED_REST
    (until 2026-11-26 it did, both ways: the pan to -91 degrees and back, half the way to rest)."""
    where = track_places(monkeypatch)
    run(script_in(monkeypatch, tmp_path), ["--turns", "1"], [*LIGHT, "", "", "5C", ""])
    steps = list(zip(where, where[1:]))
    assert ("mat", "camera") in steps and ("raised", "camera") not in steps, where


def keeping(monkeypatch):
    """game.py keeps every drawn tile, in S3's place."""
    monkeypatch.setattr(game, "choose_discard", lambda hand, drawn, seen: (None, [{"index": 2, "tile_name": hand[2], "shanten_after": 1}]))


def test_a_kept_tile_waits_on_the_zone_while_its_slot_is_emptied(monkeypatch, tmp_path):
    """The jaws hold the drawn tile, so the hand tile can't be taken until it's set down: kept, it still goes by the zone."""
    keeping(monkeypatch)
    folder, _ = run(script_in(monkeypatch, tmp_path), ["--turns", "1"], [*LIGHT, "", "", "5C", ""])
    assert [e["step"] for e in events_of(folder, "crude_pick")] == ["draw", "pick_from_hand", "pick_from_zone"]
    assert [e["step"] for e in events_of(folder, "crude_set_down")] == ["set_on_zone", "place_in_hand"]


def test_the_name_is_asked_with_the_drawn_tile_still_in_the_jaws(monkeypatch, tmp_path):
    held_when_asked = []
    seen = watch_rests(monkeypatch)
    real_ask = crude_run.Run.confirm

    def confirm(self, frames, guess, *a):
        held_when_asked.append(self.rig.arm.holding()[0])
        return real_ask(self, frames, guess, *a)
    monkeypatch.setattr(crude_run.Run, "confirm", confirm)
    run(script_in(monkeypatch, tmp_path), ["--turns", "1"], [*LIGHT, "", "", "5C", ""])
    assert held_when_asked == [True] and seen["asked_out"] == []        # at rest, holding it


def zone_before_the_question(monkeypatch):
    """[(what was asked, whether the drawn tile was already set down)] for every question during a turn's read."""
    asked, down = [], []
    real_down, real_resting = crude_run.Run.set_down, crude_run.Run.resting

    def set_down(self, step, *a, **kw):
        down.append(step)
        return real_down(self, step, *a, **kw)

    def resting(self, ask):
        wrapped = real_resting(self, ask)

        def noting(question):
            asked.append((question, "set_on_zone" in down))
            return wrapped(question)
        return noting
    monkeypatch.setattr(crude_run.Run, "set_down", set_down)
    monkeypatch.setattr(crude_run.Run, "resting", resting)
    return asked


def test_x_sets_the_held_tile_on_the_zone_for_the_regrip_to_pick_it_up_again(monkeypatch, tmp_path):
    asked = zone_before_the_question(monkeypatch)
    folder, _ = run(script_in(monkeypatch, tmp_path), ["--turns", "1"], [*LIGHT, "", "", "x", "5C", ""])
    names = [down for question, down in asked if "type the" in question]
    assert names == [False, True], asked                    # the photos first, the tile in the jaws; the regrip's, set back
    assert [e["step"] for e in events_of(folder, "crude_set_down")][:2] == ["set_on_zone", "regrip_return"]
    assert [e["step"] for e in events_of(folder, "crude_pick")] == ["draw", "regrip", "pick_from_zone"]


def test_x_past_the_last_regrip_sets_the_tile_down_to_be_looked_at(monkeypatch, tmp_path):
    asked = zone_before_the_question(monkeypatch)
    folder, _ = run(script_in(monkeypatch, tmp_path), ["--turns", "1"], [*LIGHT, "", "", "x", "x", "5C", ""])
    assert [down for question, down in asked if "never saw this tile" in question] == [True], asked
    assert [e["step"] for e in events_of(folder, "crude_pick")].count("regrip") == crude_run.REGRIPS


def test_a_tile_with_no_photos_is_set_down_before_its_name_is_asked(monkeypatch, tmp_path):
    from mahjong import face_down_rig
    monkeypatch.setattr(face_down_rig, "grab_frames", lambda camera, n: [])
    asked = zone_before_the_question(monkeypatch)
    folder, _ = run(script_in(monkeypatch, tmp_path), ["--turns", "1"], [*LIGHT, "", "", "5C", ""])
    assert any("base camera gave no frames" in e["what"] for e in events_of(folder, "crude_break"))
    assert [down for question, down in asked if "never saw this tile" in question] == [True], asked


def test_without_the_photo_window_the_tile_is_set_down_to_be_looked_at(monkeypatch, tmp_path, capsys):
    """--no-view on the arm: no photos on screen, so a name can only be checked against the tile itself."""
    asked = zone_before_the_question(monkeypatch)
    real_init = crude_run.Run.__init__

    def no_view(self, rig, args, *a, **kw):
        args.no_view = True
        real_init(self, rig, args, *a, **kw)
    monkeypatch.setattr(crude_run.Run, "__init__", no_view)
    run(script_in(monkeypatch, tmp_path), ["--turns", "1"], [*LIGHT, "", "", "5C", ""])
    assert [down for question, down in asked if "type the" in question] == [True], asked
    assert "wait until it stops" in capsys.readouterr().out


def test_a_drawn_tile_lost_before_the_container_is_put_there_by_hand(monkeypatch, tmp_path):
    from mahjong.arm import Arm
    real, drop = Arm.holding, [False]

    def holding(self):
        return (False, 90.0, 90.0) if drop[0] else real(self)
    monkeypatch.setattr(Arm, "holding", holding)
    real_read = crude_run.Run.read

    def read(self, frames, from_pose):
        name = real_read(self, frames, from_pose)
        drop[0] = True              # it slips out once named, on the way to the container
        return name
    monkeypatch.setattr(crude_run.Run, "read", read)
    folder, prompts = run(script_in(monkeypatch, tmp_path), ["--turns", "1"], [*LIGHT, "", "", "5C", "", ""])
    (lost,) = events_of(folder, "crude_break")
    assert lost["step"] == "discard" and lost["by_hand"] and "came out of the jaws" in lost["what"]
    assert any("discard container yourself" in p for p in prompts)
    assert events_of(folder, "turn_done")[0]["discarded"] == "5C"


def test_the_hand_remembers_a_kept_tile_in_the_slot_it_left(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(game, "choose_discard", lambda hand, drawn, seen: (None, [{"index": 2, "tile_name": hand[2], "shanten_after": 1}]))
    folder, _ = run(script, ["--turns", "2"], [*LIGHT, "", "", "5C", "", "", "9C", ""])
    choices = events_of(folder, "discard_chosen")
    assert choices[0]["slot"] == "S3" and choices[0]["tile_name"] == "3C"
    assert choices[1]["tile_name"] == "5C"                         # S3 holds the tile drawn on turn 1
    steps = [e["step"] for e in events_of(folder, "crude_set_down")]
    assert steps.count("place_in_hand") == 2


def test_a_stacked_run_can_start_top_tiles_nearer_the_robot_and_tells_you_to_feed(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder, _ = run(script, ["--turns", "2", "--stacked", "--top-back-mm", "10"], [*LIGHT, "", "", "5C", "", "9C", ""])
    draws = [e for e in events_of(folder, "crude_pick") if e["step"] == "draw"]
    assert [(e["hover_raise_m"], e["hover_back_m"]) for e in draws] == [(config.TILE_THICKNESS_M, 0.010), (0.0, 0.0)]


def test_a_top_tile_is_set_down_from_the_mats_height_not_its_own(monkeypatch, tmp_path):
    from mahjong.arm import Arm
    script = script_in(monkeypatch, tmp_path)
    real, placed = Arm.place, []

    def place(self, x, y, offset, grasp_clearance_m=None, **kw):
        placed.append((offset, grasp_clearance_m))
        return real(self, x, y, offset, grasp_clearance_m=grasp_clearance_m, **kw)
    monkeypatch.setattr(Arm, "place", place)
    keeping(monkeypatch)            # kept, so it's set down on the zone
    folder, _ = run(script, ["--turns", "1", "--stacked"], [*LIGHT, "", "", "5C", ""])
    draw = next(e for e in events_of(folder, "crude_pick") if e["step"] == "draw")
    assert placed[0][0] < 0.07 and placed[0][1] == pytest.approx(draw["grasp_clearance_m"] - config.TILE_THICKNESS_M)


def test_a_miss_is_written_down_tried_again_and_can_be_done_by_hand(monkeypatch, tmp_path):
    from mahjong import face_down_rig
    script = script_in(monkeypatch, tmp_path)
    real, calls = face_down_rig.Rig.pick, []

    def missing(self, name, spot, raise_m=0.0, back_m=0.0):
        pick = real(self, name, spot, raise_m=raise_m, back_m=back_m)
        calls.append(name)
        if len(calls) == 1:          # the first draw comes up empty; let go of what the simulated policy always holds
            self.arm.set_gripper(90.0)
            pick["holding"] = False
        return pick
    monkeypatch.setattr(face_down_rig.Rig, "pick", missing)
    folder, _ = run(script, ["--turns", "1"], [*LIGHT, "", "", "", "5C", ""])          # ... Enter = try again
    (miss,) = events_of(folder, "crude_break")
    assert miss["step"] == "draw" and "missed" in miss["what"] and not miss["by_hand"]
    assert json.loads((folder / "crude_summary.json").read_text())["breaks_per_step"] == {"draw": 1}


def shallow_first_pick(monkeypatch, stop_reason="cap"):
    """The first pick reads as a shallow grip: Rig.pick says not held, and the arm goes on reading 3.3."""
    from mahjong import face_down_rig
    from mahjong.arm import Arm
    real, calls, shallow_now = face_down_rig.Rig.pick, [], [False]

    def pick(self, name, spot, raise_m=0.0, back_m=0.0):
        shallow_now[0] = False          # only the first pick is shallow
        out = real(self, name, spot, raise_m=raise_m, back_m=back_m)
        calls.append(name)
        if len(calls) == 1:
            out.update(holding=False, gripper_command=0.0, gripper_measured=3.3)
            out["run"]["stop_reason"] = stop_reason
            shallow_now[0] = True
        return out
    monkeypatch.setattr(face_down_rig.Rig, "pick", pick)
    holding = Arm.holding

    def holding_shallow(self):
        return (False, 0.0, 3.3) if shallow_now[0] else holding(self)
    monkeypatch.setattr(Arm, "holding", holding_shallow)
    return calls


def test_a_shallow_grip_a_person_confirms_carries_on_and_isnt_a_miss(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    calls = shallow_first_pick(monkeypatch)
    folder, prompts = run(script, ["--turns", "1"], [*LIGHT, "", "", "y", "5C", ""])
    assert any("Is there a tile in the jaws" in p for p in prompts)
    assert calls[0].endswith("draw_flat") and sum("draw_flat" in c for c in calls) == 1         # no second try, which would open the jaws
    assert not events_of(folder, "crude_break")
    first = events_of(folder, "crude_pick")[0]
    assert first["held"] is True and first["shallow"] is True and first["jaw_reading"] == 3.3
    assert events_of(folder, "turn_done")
    assert json.loads((folder / "crude_summary.json").read_text())["shallow_grips"] == 1


def test_a_shallow_reading_with_no_tile_is_still_a_miss(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    shallow_first_pick(monkeypatch)
    folder, _ = run(script, ["--turns", "1"], [*LIGHT, "", "", "n", "", "5C", ""])
    assert [b["step"] for b in events_of(folder, "crude_break")] == ["draw"]


def test_a_tile_in_the_jaws_when_the_camera_drops_isnt_retried(monkeypatch, tmp_path):
    from mahjong import hardware
    script = script_in(monkeypatch, tmp_path)
    reopened = []
    monkeypatch.setattr(hardware, "reopen_wrist_camera", lambda cam, ask=None: reopened.append(1) or cam)
    calls = shallow_first_pick(monkeypatch, stop_reason="camera")
    folder, _ = run(script, ["--turns", "1"], [*LIGHT, "", "", "y", "5C", ""])
    assert reopened == [1] and sum("draw_flat" in c for c in calls) == 1


def test_a_pick_the_arm_and_camera_were_both_lost_in_doesnt_use_up_the_rerun_or_a_try(monkeypatch, tmp_path):
    from mahjong import face_down_rig, hardware
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(hardware, "reopen_wrist_camera", lambda cam, ask=None: cam)
    real, calls = face_down_rig.Rig.pick, []

    def lost_three_times(self, name, spot, raise_m=0.0, back_m=0.0):
        pick = real(self, name, spot, raise_m=raise_m, back_m=back_m)
        calls.append(name)
        if len(calls) <= 3:
            self.arm.set_gripper(90.0)
            pick.update(holding=False, arm_lost=True)
            pick["run"].update(stop_reason="camera", camera_problem="torn")
        return pick
    monkeypatch.setattr(face_down_rig.Rig, "pick", lost_three_times)
    folder, _ = run(script, ["--turns", "1"], [*LIGHT, "", "", "5C", ""])
    assert sum("draw" in c for c in calls) == 4 and not events_of(folder, "crude_break")


def test_a_missed_draw_says_the_camera_never_saw_it_and_outlines_the_zone(monkeypatch, tmp_path, capsys):
    from mahjong import face_down_rig
    script = script_in(monkeypatch, tmp_path)
    real = face_down_rig.Rig.pick

    def missing(self, name, spot, raise_m=0.0, back_m=0.0):
        pick = real(self, name, spot, raise_m=raise_m, back_m=back_m)
        if "draw" in name:
            self.arm.set_gripper(90.0)
            pick["holding"] = False
        return pick
    monkeypatch.setattr(face_down_rig.Rig, "pick", missing)
    folder, prompts = run(script, ["--turns", "1"], [*LIGHT, "", "", "h", "", "", "3C", ""])     # h = by hand; the zone step; Enter isn't a name; then the name
    assert any("[by hand] Put the tile on the drop zone" in p for p in prompts)
    assert any("The camera never saw this tile" in p for p in prompts)
    out = capsys.readouterr().out
    assert "no guess to accept" in out and "Noted for the list: draw" in out and "BROKE" not in out
    assert events_of(folder, "crude_read")[0]["name"] == "3C"


def test_a_slot_left_empty_is_said_when_laying_the_hand_and_never_discarded(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(game, "choose_discard", lambda hand, drawn, seen: (None, [{"index": 6, "tile_name": hand[6]}, {"index": 2, "tile_name": hand[2]}]))
    folder, prompts = run(script, ["--turns", "1", "--leave-empty", "S8"], [*LIGHT, "", "", "5C", ""])
    assert any("S8 7C (leave this slot EMPTY" in p for p in prompts)
    (choice,) = events_of(folder, "discard_chosen")
    assert choice["slot"] == "S3"


def test_x_says_the_face_wasnt_visible_and_the_arm_picks_it_up_again_for_a_fresh_read(monkeypatch, tmp_path):
    """A tile held badly shows no face (a 2B hold on 20261120_071428_play_fd): the arm picks it off the drop zone again,
    shows it again and sets it back, and the new photos' guess is the one asked about and scored."""
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(base_cam, "load_reader", lambda: FakeReader())
    guesses = iter([{"name": "5C", "confidence": 0.3, "votes": {"5C": 0.3}}, {"name": "2C", "confidence": 0.9, "votes": {"2C": 0.9}}])
    monkeypatch.setattr(base_cam, "read_held", lambda *a: next(guesses))
    folder, _ = run(script, ["--turns", "1"], [*LIGHT, "", "", "x", "", ""])       # x, then Enter on the second look's 2C
    (read,) = events_of(folder, "crude_read")
    assert read["name"] == "2C" and read["guess"] == "2C" and read["face_hidden"] is False
    assert len(events_of(folder, "crude_regrip")) == 1
    assert [p["step"] for p in events_of(folder, "crude_pick")].count("regrip") == 1
    assert [s["step"] for s in events_of(folder, "crude_set_down")][:2] == ["set_on_zone", "regrip_return"]
    assert [b["step"] for b in events_of(folder, "crude_break")] == ["read"]


def test_after_the_last_regrip_a_hidden_face_is_named_by_a_person_and_its_guess_isnt_scored(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(base_cam, "load_reader", lambda: FakeReader())
    monkeypatch.setattr(base_cam, "read_held", lambda *a: {"name": "5C", "confidence": 0.9, "votes": {"5C": 0.9}})
    folder, _ = run(script, ["--turns", "1"], [*LIGHT, "", "", "x", "x", "2C", ""])
    (read,) = events_of(folder, "crude_read")
    assert read["name"] == "2C" and read["face_hidden"] is True and read["guess"] is None and read["regrips"] == crude_run.REGRIPS
    assert len(events_of(folder, "crude_regrip")) == crude_run.REGRIPS


def test_x_with_no_photos_left_asks_for_the_name_and_sends_the_arm_nowhere(monkeypatch, tmp_path):
    # after the last regrip, X drops the faceless photos; another X has nothing to look at again
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(base_cam, "load_reader", lambda: FakeReader())
    monkeypatch.setattr(base_cam, "read_held", lambda *a: {"name": "5C", "confidence": 0.9, "votes": {"5C": 0.9}})
    folder, _ = run(script, ["--turns", "1"], [*LIGHT, "", "", "x", "x", "x", "2C", ""])
    (read,) = events_of(folder, "crude_read")
    assert read["name"] == "2C" and len(events_of(folder, "crude_regrip")) == crude_run.REGRIPS


def test_enter_accepts_the_readers_guess_and_it_is_scored(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(base_cam, "load_reader", lambda: FakeReader())
    monkeypatch.setattr(base_cam, "read_held", lambda *a: {"name": "5C", "confidence": 0.9, "votes": {"5C": 0.9}})
    folder, _ = run(script, ["--turns", "1"], [*LIGHT, "", "", "", ""])
    (read,) = events_of(folder, "crude_read")
    assert read["name"] == "5C" and read["guess"] == "5C"
    assert json.loads((folder / "crude_summary.json").read_text())["reader_right"] == 1


def test_a_name_that_isnt_a_tile_is_asked_again(monkeypatch, tmp_path, capsys):
    script = script_in(monkeypatch, tmp_path)
    folder, _ = run(script, ["--turns", "1"], [*LIGHT, "", "", "ZZ", "5C", ""])
    assert events_of(folder, "crude_read")[0]["name"] == "5C" and "isn't a tile name" in capsys.readouterr().out


def test_typing_over_the_photos_edits_and_returns_on_enter():
    import crude_run as script
    frames = [np.zeros((480, 640, 3), np.uint8)] * 2
    keys = iter([255, ord("9"), 255, ord("x"), 8, ord("c"), 13])       # 255: OpenCV's "no key this time"
    assert script.type_in_window(frames, None, show=lambda image: None, wait_key=lambda: next(keys)) == "9C"
    keys = iter([27])
    assert script.type_in_window(frames, {"name": "5C", "confidence": 0.9}, show=lambda image: None, wait_key=lambda: next(keys)) is None


def test_the_window_gives_up_on_a_held_wait_only_with_nothing_typed():
    frames = [np.zeros((480, 640, 3), np.uint8)]
    ticks = iter(range(100))
    clock = lambda: next(ticks) * 10.0                 # 10s a call
    assert crude_run.type_in_window(frames, None, show=lambda i: None, wait_key=lambda: 255, give_up_s=25, clock=clock) is crude_run.TIMED_OUT
    keys, ticks = iter([ord("9"), 255, 255, 255, ord("c"), 13]), iter(range(100))
    assert crude_run.type_in_window(frames, None, show=lambda i: None, wait_key=lambda: next(keys), give_up_s=25, clock=clock) == "9C"


def test_a_held_tile_is_set_on_the_zone_when_the_photo_window_waits_too_long(monkeypatch, tmp_path):
    from mahjong import face_down_rig
    script = script_in(monkeypatch, tmp_path)
    answers = iter([crude_run.TIMED_OUT, ""])          # nothing typed for HELD_WAIT_S, then Enter on the guess
    monkeypatch.setattr(crude_run, "type_in_window", lambda frames, guess, **kw: next(answers))
    monkeypatch.setattr(face_down_rig, "close_windows", lambda: None)
    real_run = crude_run.Run.confirm

    def with_window(self, *a):
        self.rig.realsense = self.rig.realsense or object()        # a real run's window path
        return real_run(self, *a)
    monkeypatch.setattr(crude_run.Run, "confirm", with_window)
    monkeypatch.setattr(crude_run.Run, "guess", lambda self, *a, **kw: {"name": "5C", "confidence": 0.9, "votes": {}})
    folder, _ = run(script, ["--turns", "1"], [*LIGHT, "", "", ""])
    assert [e["step"] for e in events_of(folder, "crude_set_down")][0] == "set_on_zone"
    assert events_of(folder, "crude_read")[0]["name"] == "5C"


@pytest.mark.parametrize("argv", [["--station", "X"], ["--turns", "0"], ["--layout", "nope"]])
def test_a_bad_request_fails_before_any_hardware(monkeypatch, tmp_path, argv):
    script = script_in(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        script.main(["--sim", "--hand", HAND, *argv], ask=lambda prompt: pytest.fail("asked a question"))


def test_saving_a_reader_trains_on_every_photo_and_writes_it(monkeypatch, tmp_path):
    import base_cam_train
    image = np.zeros((480, 640, 3), np.uint8)
    rows = []
    for i, name in enumerate(("5C", "9C")):
        path = tmp_path / f"{i}.png"
        cv2.imwrite(str(path), image)
        rows.append({"truth": name, "path": path, "session": "s", "pose": "base_view_1"})
    args = base_cam_train.parse_args(["--save-reader"])
    monkeypatch.setattr(base_cam, "READER", tmp_path / "reader.pt")
    seen = []

    def train(photos, seed, epochs, log, crop_fn):
        seen.extend(cv2.imread(str(p["path"])).shape for p in photos)
        return {"classes": ["5C", "9C"], "model": None}
    saved = base_cam_train.save_reader(rows, args, {"base_view_1": [0, 0, 100, 100]}, train)
    assert saved.exists() and len(seen) == 2 and seen[0][:2] == (name_check.INPUT_PX, name_check.INPUT_PX)


def test_a_camera_that_keeps_tearing_is_rerun_once_then_a_miss_not_retried_forever(monkeypatch, tmp_path):
    """Torn frames stop the pick as "camera", and a torn camera reopens with no prompt: the rerun has to end somewhere."""
    from mahjong import face_down_rig, hardware
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(hardware, "reopen_wrist_camera", lambda cam, ask=None: cam)
    real, calls = face_down_rig.Rig.pick, []

    def torn(self, name, spot, raise_m=0.0, back_m=0.0):
        pick = real(self, name, spot, raise_m=raise_m, back_m=back_m)
        calls.append(name)
        if len(calls) > 20:
            raise RuntimeError("the pick was rerun with no end")
        self.arm.set_gripper(90.0)
        pick["holding"] = False
        pick["run"].update(stop_reason="camera", camera_problem="torn")
        return pick
    monkeypatch.setattr(face_down_rig.Rig, "pick", torn)
    folder, prompts = run(script, ["--turns", "1"], [*LIGHT, "", "", "h"])       # ... h = do the draw by hand
    assert sum("draw" in c for c in calls) == 2             # the pick and its one rerun, then asked
    first = events_of(folder, "crude_break")[0]
    assert first["step"] == "draw" and "camera" in first["what"]
    assert any("Enter = try again, h = do this one by hand" in p for p in prompts)


# --- the pick with no learning ---

def test_the_scripted_pick_draws_from_a_wall_one_high_and_plays(monkeypatch, tmp_path):
    from mahjong.scripted_pick import ScriptedPick
    script = script_in(monkeypatch, tmp_path)
    aimed, aim = [], ScriptedPick.aim
    monkeypatch.setattr(ScriptedPick, "aim", lambda self, xy, yaw, **k: (aimed.append((list(xy), k)), aim(self, xy, yaw, **k))[1])
    folder, _ = run(script, ["--policy", "scripted_pick", "--turns", "1"], [*LIGHT, "", "", "EW", ""])       # thrown
    picks = events_of(folder, "crude_pick")
    assert [p["step"] for p in picks] == ["draw"]
    assert all(p["held"] for p in picks) and len(aimed) == len(picks) and not events_of(folder, "crude_break")
    assert aimed[0][1] == {"level_m": 0.0, "beside_m": 0.0} and events_of(folder, "wall_look")[0]["layer"] == "flat"
    assert {a["policy"] for a in events_of(folder, "attempt")} == {"scripted_pick"}


def test_the_scripted_picks_place_in_the_hand_is_filled_from_the_zone(monkeypatch, tmp_path):
    keeping(monkeypatch)
    script = script_in(monkeypatch, tmp_path)
    folder, _ = run(script, ["--policy", "scripted_pick", "--turns", "1", "--stacked"], [*LIGHT, "", "", "9C", ""])
    assert [p["step"] for p in events_of(folder, "crude_pick")] == ["draw", "pick_from_hand", "pick_from_zone"]
    assert all(p["held"] for p in events_of(folder, "crude_pick")) and events_of(folder, "wall_look")[0]["layer"] == "top"


@pytest.mark.parametrize("argv", [["--layout", "even-hand13"], ["--wall-layout", "wall-stations"], ["--top-back-mm", "5"], ["--dagger-dataset", "Yewy/d"]])
def test_the_scripted_pick_is_refused_where_it_wasnt_measured(argv):
    import crude_run as script
    with pytest.raises(SystemExit):
        script.parse_args(["--hand", HAND, "--policy", "scripted_pick", *argv])


def test_the_scripted_pick_takes_new_pictures_every_turn(monkeypatch, tmp_path):
    """A tile straightened between turns was gone for where it had lain."""
    keeping(monkeypatch)
    script, views = script_in(monkeypatch, tmp_path), []
    draw = crude_run.Run.draw
    monkeypatch.setattr(crude_run.Run, "draw", lambda self, plan: (views.append(self.view), draw(self, plan))[1])
    run(script, ["--policy", "scripted_pick", "--turns", "2"], [*LIGHT, "", "", "9C", "", "", "9C", ""])
    assert views == [None, None]


def test_a_run_of_scripted_grips_off_the_same_way_stops_to_ask(monkeypatch, tmp_path):
    from mahjong import wrist_shadow
    monkeypatch.setattr(wrist_shadow, "log", lambda *a, **k: {"would": "shift", "along_mm": -6.0, "across_mm": 0.0, "crooked_deg": 0.0})
    script, asked = script_in(monkeypatch, tmp_path), []
    script.main(["--sim", "--hand", HAND, "--policy", "scripted_pick", "--turns", "4"], ask=lambda prompt: asked.append(prompt) or ("q" if "too far out" in prompt else "9C" if "name" in prompt.lower() else ""))
    assert "too far out" in "".join(asked)
