"""The wall test: what's tried in what order, how it's scored, and the whole script on the simulated arm."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mahjong import base_cam_collect, camera_poses, config, lay, wall_test
from mahjong.session import read_events

POSE = {j: 0.0 for j in config.ARM_JOINTS}


def test_each_round_tries_every_station_and_case_and_the_order_flips():
    assert wall_test.schedule(["F", "L"], ["flat"], 3) == [(1, "F", "flat"), (1, "L", "flat"), (2, "L", "flat"), (2, "F", "flat"),
                                                           (3, "F", "flat"), (3, "L", "flat")]


def test_a_cycle_draws_top_then_bottom_and_is_fed_every_second_draw():
    plan = wall_test.cycle_plan(5)
    assert [d["layer"] for d in plan] == ["top", "bottom", "top", "bottom", "top"]
    assert [d["feed_before"] for d in plan] == [False, False, True, False, True]
    assert [d["draws_since_feed"] for d in plan] == [0, 1, 0, 1, 0]


def test_a_top_tile_hovers_one_tile_higher_and_its_close_is_measured_from_its_own_level():
    assert wall_test.HOVER_RAISE_M["top"] == config.TILE_THICKNESS_M and wall_test.HOVER_RAISE_M["bottom"] == 0
    assert wall_test.above_own_level_m(0.033, "top") == pytest.approx(0.013)
    assert wall_test.above_own_level_m(0.013, "bottom") == pytest.approx(0.013)
    assert wall_test.above_own_level_m(None, "top") is None


@pytest.mark.parametrize("clean,tries,case,expected", [
    (8, 10, "flat", "carry on"), (7, 10, "top", "try a change, then decide"), (4, 10, "top", "try a change, then decide"), (3, 10, "bottom", "record demos"),
    (4, 5, "control", "control fine"), (3, 5, "control", "control under 80%: fix the setup before reading anything else")])
def test_the_plans_thresholds(clean, tries, case, expected):
    assert wall_test.verdict(clean, tries, case) == expected


def test_too_few_tries_get_no_verdict():
    assert "for 10" in wall_test.verdict(5, 5, "flat")
    assert wall_test.verdict(2, 3, "control") == "too few tries to judge"


def test_a_push_check_passes_on_how_far_pushes_stray_not_on_a_steady_offset():
    steady_but_off = [(0.255, 0.0), (0.2552, 0.0), (0.2548, 0.0)]
    result = wall_test.push_result(steady_but_off, [(0.255, 0.0)] * 3, (0.245, 0.0))
    assert result["passed"] and result["worst_mm"] == pytest.approx(0.2, abs=0.01) and result["offset_from_station_mm"] == pytest.approx(10.0, abs=0.1)
    assert not wall_test.push_result([(0.245, 0.0), (0.253, 0.0)], [], (0.245, 0.0))["passed"]      # 4mm either side of their mean


def test_the_summary_separates_a_cycles_top_and_bottom_draws():
    rows = [{"station": "F", "case": "cycle", "layer": layer, "outcome": outcome, "held": True, "above_own_level_m": 0.01}
            for layer, outcome in (("top", wall_test.CLEAN), ("top", "lifted two tiles"), ("bottom", wall_test.CLEAN))]
    groups = {g["layer"]: g for g in wall_test.summarize(rows)}
    assert groups["top"]["clean"] == 1 and groups["top"]["tries"] == 2 and groups["top"]["not_clean"] == {"lifted two tiles": 1}
    assert groups["bottom"]["clean"] == 1 and groups["bottom"]["close_median_mm"] == 10.0
    assert any("lifted two" in line for line in wall_test.table(wall_test.summarize(rows)))


def test_the_stations_are_in_the_layouts_file_and_every_outcome_key_is_one_character():
    layouts = json.loads(config.LAYOUTS.read_text())
    spots = {s["id"]: s["xy"] for s in layouts[wall_test.LAYOUT]["spots"]}
    assert set(spots) == {"F", "L", "F2", "L2"}
    # F2 and L2 give the hand's tiles more room: F2 further out than F, L2 further left than L, each on F's / L's line
    assert spots["F2"][0] > spots["F"][0] and spots["F2"][1] == spots["F"][1]
    assert spots["L2"][1] > spots["L"][1] and spots["L2"][0] == spots["L"][0]
    assert all(len(k) == 1 for k in wall_test.OUTCOMES) and "q" not in wall_test.OUTCOMES   # q quits


def test_the_moved_station_sits_beside_the_moved_hand_as_the_original_did():
    layouts = json.loads((config.DATA / "layouts.json").read_text())     # the real file: the tests' copy predates it

    def beside_s1(stations, hand):
        """L2 from S1, along and across the hand's rows, in mm; and its turn from theirs."""
        l2, s1 = (next(s for s in layouts[name]["spots"] if s["id"] == i) for name, i in ((stations, "L2"), (hand, "S1")))
        a, dx, dy = math.radians(s1["yaw_deg"]), l2["xy"][0] - s1["xy"][0], l2["xy"][1] - s1["xy"][1]
        return [1000 * (dx * math.cos(a) + dy * math.sin(a)), 1000 * (dy * math.cos(a) - dx * math.sin(a)), l2["yaw_deg"] - s1["yaw_deg"]]

    assert beside_s1("wall-stations-fwd", "even-hand14-fwd") == pytest.approx(beside_s1("wall-stations", "even-hand14"), abs=0.2)


def test_the_stations_around_the_hand_run_straight_with_it():
    """A row 50 mm beyond S1, S3 ... S13, and R2 as far right of S14 as L2 is left of S2: all in the hand's own frame, turned as it is."""
    layouts = json.loads((config.DATA / "layouts.json").read_text())
    hand, wall, l2 = ({s["id"]: s for s in layouts[name]["spots"]} for name in ("even-hand14-fwd", "wall-alone-fwd", "wall-stations-fwd"))
    a = math.radians(hand["S1"]["yaw_deg"])

    def from_slot(spot, slot):
        dx, dy = (1000 * (p - q) for p, q in zip(spot["xy"], hand[slot]["xy"]))
        return [dx * math.cos(a) + dy * math.sin(a), dy * math.cos(a) - dx * math.sin(a)]
    assert {s["yaw_deg"] for s in wall.values()} == {hand["S1"]["yaw_deg"]}
    for station, slot in zip(("F4", "F5", "F6", "F7", "F8", "F9", "F3"), range(1, 14, 2)):
        assert from_slot(wall[station], f"S{slot}") == pytest.approx([50, 0], abs=0.2), station
    along, left = from_slot(l2["L2"], "S2")
    assert from_slot(wall["R2"], "S14") == pytest.approx([along, -left], abs=0.2)


@pytest.mark.parametrize("station, out_m", [("L3", lay.WALL_LEFT_MOST_M["L3"]), *((s, lay.WALL_MOST_M) for s in ("F4", "F5", "F6", "F7", "F8", "F9", "F3", "R2"))])
def test_the_scripted_pick_reaches_a_stack_at_every_station_and_one_that_strayed(station, out_m, monkeypatch):
    """The stations for a stack standing alone (2026-12-29). On L2's own line the next stack out can't be
    lifted: L3 is 8 mm nearer the hand, and still only 4 mm from where that starts (out_m: how far away from the hand it may stray)."""
    from mahjong import scripted_pick as sp
    # the layouts and the table height for where the arm is now (conftest pins the ones from before the move)
    monkeypatch.setattr(config, "TABLE_Z0", -0.0713)
    monkeypatch.setattr(config, "LAYOUTS", config.DATA / "layouts.json")
    spot = next(s for s in json.loads(config.LAYOUTS.read_text())["wall-alone-fwd"]["spots"] if s["id"] == station)
    R, t, turn = sp.scan_map()
    yaw = spot["yaw_deg"] + turn
    side = np.array([-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))])
    for level in (0.0, config.TILE_THICKNESS_M):
        for off in (-lay.WALL_MOST_M, 0.0, out_m):
            tile = R @ np.array(spot["xy"]) + t + off * side
            start = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile, 0.046 + level, yaw)
            assert start is not None, (level, off)
            picker = sp.Picker(tile, yaw, aside_m=sp.ARM_ASIDE_M, level_m=level)
            assert picker.start(start, start), (level, off, picker.why)


ALL_STEPS = [*(wall_test.lay_step(case, "F", f"{case}, try 10/10") for case in wall_test.CASES), wall_test.hover_step("F"), wall_test.push_step("F"),
             wall_test.wall_step("F", 7), wall_test.feed_step("F"), wall_test.put_right_step("F"), wall_test.clear_and_feed_step("F")]


def test_every_line_of_every_instruction_fits_the_camera_window():
    """A long line used to run off the edge of the 848px window, which cut the instruction short."""
    import cv2
    for step in ALL_STEPS:
        for line in step["lines"]:
            width = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
            assert width <= 848 - 20, line


def test_each_instruction_says_how_many_tiles_and_which_side_up_and_matches_its_picture():
    tiles = {"control": 1, "flat": 1, "strip": 2, "alone": 2, "top": 4, "bottom": 3}
    for case, count in tiles.items():
        step = wall_test.lay_step(case, "F", "tag")
        assert sum(cell is not None for row in step["picture"] for cell in row) == count
        assert f"{count} tile" in " ".join(step["lines"])
        assert ("WHITE" if case == "control" else "GREEN") in " ".join(step["lines"])
        assert sum("[" in (cell or "") for row in step["picture"] for cell in row) == 1     # one tile the arm goes for
    assert wall_test.CASES["bottom"]["picture"][0][0] is None                               # nothing on top of the bottom tile
    assert "NOTHING on top" in " ".join(wall_test.lay_step("bottom", "F", "tag")["lines"])
    assert wall_test.push_step("F")["picture"][0][0] == "W" and wall_test.push_step("F")["picture"][1][0] == "G"


def test_the_terminal_shows_the_instruction_the_picture_and_what_the_letters_mean():
    text = wall_test.step_text(wall_test.lay_step("top", "F", "top, try 1/10"))
    assert "[top, try 1/10] Clear station F" in text and "[G]" in text and "W = white side up" in text


def test_the_window_has_no_top_mark_when_which_way_up_doesnt_matter_and_shows_every_line():
    import numpy as np
    from mahjong import base_cam_collect, sim
    mat = sim.SimPerception(tiles=[])
    image, spot = np.zeros((480, 848, 3), np.uint8), {"id": "F", "xy": [0.235, -0.012]}
    plain = base_cam_collect.guide_frame(image, spot, mat.intrinsics, mat.T_cam_to_base, "one", None)
    marked = base_cam_collect.guide_frame(image, spot, mat.intrinsics, mat.T_cam_to_base, "one", 1)
    assert not (plain == marked).all()
    two = base_cam_collect.guide_frame(image, spot, mat.intrinsics, mat.T_cam_to_base, "one\ntwo", None)
    assert two[36:60].any() and not plain[36:60].any()      # the second line has its own row


def test_the_windows_picture_draws_every_step_inside_the_frame():
    import numpy as np
    import wall_test as script
    for step in ALL_STEPS:
        frame = np.zeros((480, 848, 3), np.uint8)
        script.draw_picture(frame, step["picture"])
        assert frame.any()


def prompts_of(script, argv, answers):
    prompts, answers = [], iter(answers)

    def ask(text):
        prompts.append(text)
        return next(answers, "q")
    script.main(["--sim", *argv], ask=ask)
    return prompts


def test_a_simulated_session_prompts_with_what_to_lay_and_no_top_mark(monkeypatch, tmp_path):
    prompts = prompts_of(script_in(monkeypatch, tmp_path), ["--cases", "bottom", "--trials", "1"], [*LIGHT, "n", "", "c"])
    assert any("3 tiles, GREEN side up" in p and "NOTHING on top" in p for p in prompts)
    assert not any("TOP" in p for p in prompts)


def test_a_shifted_hover_starts_nearer_the_robot_and_is_logged(monkeypatch, tmp_path):
    from mahjong import layout
    script = script_in(monkeypatch, tmp_path)
    folder = run(script, ["--layout", "wall-stations", "--stations", "F", "--cases", "top", "--trials", "1", "--hover-back-mm", "10"], [*LIGHT, "n", "", "w"])
    row = attempts_of(folder)[0]
    station = next(s for s in layout.load(wall_test.LAYOUT)["spots"] if s["id"] == "F")
    x, y = station["xy"]            # the sim's arm and camera agree: no hover correction
    assert row["hover_xy"] == pytest.approx([x - 0.010, y]) and row["hover_back_m"] == 0.010
    assert row["outcome"] == "took the wrong tile"


@pytest.mark.parametrize("turned", [False, True])
def test_a_wall_pick_hovers_as_its_policy_was_recorded(monkeypatch, tmp_path, turned):
    from mahjong import layout, sim
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(sim.SimPolicy, "hover", {**config.DEFAULT_HOVER, **({"turned": True} if turned else {})})
    rolls, run_policy = [], sim.SimPolicy.run

    def wrapped(self, arm, *args, **kwargs):
        q = arm.commanded()
        rolls.append(q["wrist_roll"] - q["shoulder_pan"] + 90)
        return run_policy(self, arm, *args, **kwargs)
    monkeypatch.setattr(sim.SimPolicy, "run", wrapped)
    run(script, ["--stations", "L2", "--cases", "flat", "--trials", "1"], [*LIGHT, "n", "", "c"])
    station = next(s for s in layout.load(wall_test.MOVED_LAYOUT)["spots"] if s["id"] == "L2")
    assert rolls and rolls[0] == pytest.approx(layout.jaw_heading(station) if turned else 0.0, abs=0.01)


def test_a_shifted_hover_is_never_pooled_with_the_unshifted_tries():
    rows = [{"station": "F", "case": "top", "layer": "top", "outcome": "took the wrong tile", "held": True, "above_own_level_m": 0.01},       # logged before the option existed
            {"station": "F", "case": "top", "layer": "top", "outcome": wall_test.CLEAN, "held": True, "above_own_level_m": 0.01, "hover_back_m": 0.010}]
    groups = {g["hover_back_mm"]: g for g in wall_test.summarize(rows)}
    assert groups[0]["clean"] == 0 and groups[10]["clean"] == 1 and groups[0]["tries"] == groups[10]["tries"] == 1


def test_two_policies_draws_are_never_pooled():
    row = {"station": "L2", "case": "top", "layer": "top", "outcome": wall_test.CLEAN, "held": True, "above_own_level_m": 0.003}
    groups = {g["policy"]: g["tries"] for g in wall_test.summarize([{**row, "policy": "scripted_pick"}, {**row, "policy": "v20"}, {**row, "policy": "v20"}])}
    assert groups == {"scripted_pick": 1, "v20": 2}


@pytest.mark.parametrize("argv", [["--hover-back-mm", "25"], ["--hover-back-mm", "-25"], ["--hover-back-mm", "5", "--push-check"], ["--hover-back-mm", "5", "--hover-check"]])
def test_a_hover_shift_out_of_range_or_on_a_check_fails_before_any_hardware(monkeypatch, tmp_path, argv):
    script = script_in(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        script.main(["--sim", *argv], ask=lambda prompt: pytest.fail("asked a question"))


def test_a_missed_bottom_tile_is_one_step_clear_and_push_with_a_tile_to_aim_at(monkeypatch, tmp_path):
    prompts = prompts_of(script_in(monkeypatch, tmp_path), ["--cases", "cycle", "--trials", "3"], [*LIGHT, "n", "", "c", "p", "", "c"])
    both = [p for p in prompts if "Lift off anything" in p]
    assert len(both) == 1 and "Push the whole wall" in both[0] and "[G]" in both[0]
    assert not any("[cycle] Feed the wall" in p for p in prompts)       # it isn't asked for a second time


def test_a_clean_bottom_tile_still_gets_the_plain_feed(monkeypatch, tmp_path):
    prompts = prompts_of(script_in(monkeypatch, tmp_path), ["--cases", "cycle", "--trials", "3"], [*LIGHT, "n", "", "c", "c", "", "c"])
    assert sum("[cycle] Feed the wall" in p for p in prompts) == 1 and not any("Lift off anything" in p for p in prompts)


def test_only_top_tiles_get_the_top_shift(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder = run(script, ["--cases", "cycle", "--trials", "2", "--top-back-mm", "10"], [*LIGHT, "n", "", "c", "c"])
    top, bottom = attempts_of(folder)
    assert (top["layer"], top["hover_back_m"]) == ("top", 0.010) and (bottom["layer"], bottom["hover_back_m"]) == ("bottom", 0.0)
    assert bottom["hover_xy"][0] - top["hover_xy"][0] == pytest.approx(0.010, abs=1e-6)
    assert {g["hover_back_mm"]: g["layer"] for g in wall_test.summarize(wall_test.attempts(folder))} == {10: "top", 0: "bottom"}


@pytest.mark.parametrize("argv", [["--top-back-mm", "25", "--cases", "top"], ["--top-back-mm", "10", "--hover-back-mm", "10", "--cases", "top"],
                                  ["--top-back-mm", "10", "--cases", "flat"], ["--top-back-mm", "10", "--cases", "bottom"], ["--top-back-mm", "10", "--push-check"],
                                  ["--top-raise-mm", "25", "--cases", "top"], ["--top-raise-mm", "-5", "--cases", "top"], ["--top-raise-mm", "10", "--cases", "bottom"],
                                  ["--top-raise-mm", "10", "--hover-check"], ["--top-raise-mm", "10", "--cases", "top", "--dagger-dataset", "test/x"]])
def test_a_top_shift_that_wouldnt_do_what_it_says_fails_before_any_hardware(monkeypatch, tmp_path, argv):
    script = script_in(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        script.main(["--sim", *argv], ask=lambda prompt: pytest.fail("asked a question"))


def test_a_session_left_out_says_why_and_stops_counting(monkeypatch, tmp_path, capsys):
    script = script_in(monkeypatch, tmp_path)
    real = tmp_path / "20261110_100000_wall"
    real.mkdir()
    events = [{"type": "session_start", "sim": False},
              {"type": "wall_attempt", "station": "F", "case": "cycle", "layer": "top", "held": False, "above_own_level_m": 0.012, "outcome": "closed on air"}]
    (real / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    script.main(["--exclude-session", real.name, "--why", "the wall was turned 90 degrees"])
    assert wall_test.attempts(real) == [] and wall_test.excluded(real) == "the wall was turned 90 degrees"
    capsys.readouterr()
    script.main(["--report"])
    out = capsys.readouterr().out
    assert "left out (the wall was turned 90 degrees)" in out and "closed on air" not in out


@pytest.mark.parametrize("argv", [["--exclude-session", "20261110_100000_wall"], ["--exclude-session", "20261110_999999_wall", "--why", "x"], ["--exclude-session", "20261110_100000_bench", "--why", "x"]])
def test_leaving_a_session_out_needs_a_real_wall_session_and_a_reason(monkeypatch, tmp_path, argv):
    script = script_in(monkeypatch, tmp_path)
    for name in ("20261110_100000_wall", "20261110_100000_bench"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "events.jsonl").write_text("")
    with pytest.raises(SystemExit):
        script.main(argv)


def test_a_cycle_doesnt_ask_for_the_wall_put_right_after_its_last_draw(monkeypatch, tmp_path):
    prompts = prompts_of(script_in(monkeypatch, tmp_path), ["--cases", "cycle", "--trials", "1"], [*LIGHT, "n", "", "p"])
    assert any("stacks of 2" in p for p in prompts) and not any("Not clean" in p for p in prompts)


def test_a_cycle_says_what_the_wall_should_look_like_after_a_draw_that_wasnt_clean(monkeypatch, tmp_path):
    prompts = prompts_of(script_in(monkeypatch, tmp_path), ["--cases", "cycle", "--trials", "2"], [*LIGHT, "n", "", "p", "", "c"])
    assert any("Take the top tile off by hand" in p for p in prompts)


def test_every_station_is_comfortably_reached_once_the_hover_correction_has_moved_it():
    """The arm goes ~40mm from the RealSense's xy (hover correction): a spot picked from its xy alone looked fine at 0.245 and was at the edge."""
    from mahjong import layout
    from mahjong.hover_correction import HoverCorrection
    correction = HoverCorrection.load()
    for spot in layout.load(wall_test.LAYOUT)["spots"]:
        assert layout.reach_band(*spot["xy"], correction) == "comfortable", spot["id"]


# --- the script on the simulated arm ---

def script_in(monkeypatch, tmp_path):
    import wall_test as script
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr(config, "CAMERA_POSES", tmp_path / "poses.json")
    monkeypatch.setattr(base_cam_collect, "READ_POSES", ("base_view_1",))
    camera_poses.save("base_view_1", POSE, "test")
    return script


def run(script, argv, answers):
    answers = iter(answers)
    return script.main(["--sim", *argv], ask=lambda prompt: next(answers, "q"))


LIGHT = ["", "", ""]


def attempts_of(folder):
    return [e for e in read_events(folder) if e["type"] == "wall_attempt"]


def test_a_simulated_session_alternates_stations_and_keeps_what_each_attempt_needs(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder = run(script, ["--layout", "wall-stations", "--stations", "F,L", "--cases", "flat", "--trials", "2"],
                 [*LIGHT, "n", "y", "", "c", "", "a", "", "c", "", "2"])     # lighting, whites per station, then lay + outcome per attempt
    rows = attempts_of(folder)
    assert [(r["station"], r["outcome"]) for r in rows] == [("F", wall_test.CLEAN), ("L", "closed on air"), ("L", wall_test.CLEAN), ("F", "lifted two tiles")]
    first = rows[0]
    assert first["face"] == "down" and first["layer"] == "flat" and first["white_tiles_near"] is False and rows[1]["white_tiles_near"] is True
    assert first["held"] is True and first["above_own_level_m"] == pytest.approx(first["grasp_clearance_m"])
    attempt = folder / first["attempt_dir"]
    assert (attempt / "base.jpg").exists() and (attempt / "table_before_after.jpg").exists()
    summary = json.loads((folder / "wall_summary.json").read_text())
    assert {(g["station"], g["clean"], g["tries"]) for g in summary} == {("F", 1, 2), ("L", 1, 2)}


def test_a_top_tile_is_hovered_one_tile_higher_on_the_arm(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder = run(script, ["--cases", "flat,top", "--trials", "1"], [*LIGHT, "n", "", "c", "", "c"])
    flat, top = attempts_of(folder)
    assert (flat["layer"], top["layer"]) == ("flat", "top") and top["behind"] == "stack" and top["hover_raise_m"] == config.TILE_THICKNESS_M
    assert top["hover_clearance_m"] - flat["hover_clearance_m"] == pytest.approx(config.TILE_THICKNESS_M, abs=0.004)
    assert top["above_own_level_m"] == pytest.approx(top["grasp_clearance_m"] - config.TILE_THICKNESS_M)


@pytest.mark.parametrize("layer", ["top", "bottom"])
def test_the_scripted_pick_draws_from_the_wall_on_the_simulated_arm(monkeypatch, tmp_path, layer):
    script = script_in(monkeypatch, tmp_path)
    folder = run(script, ["--policy", "scripted_pick", "--cases", layer, "--trials", "1"], [*LIGHT, "n", "", "c"])
    row, = attempts_of(folder)
    assert (row["policy"], row["held"], row["outcome"], row["layer"]) == ("scripted_pick", True, wall_test.CLEAN, layer)


@pytest.mark.parametrize("stations", [["F4", "F6", "F8", "F3"], ["F5", "F7", "F9", "L3"]])       # not R2: out of the simulated arm's reach, which takes the scan's
# place for its own, not of the real one's (the test above). No two side by side: the simulated picture has
@pytest.mark.parametrize("case", ["alone", "flat"])         # white faces, and the overhead look, which wants green backs, takes the gap between two for a tile
def test_the_scripted_pick_draws_from_a_stack_alone_at_each_new_station(monkeypatch, tmp_path, case, stations):
    monkeypatch.setattr(config, "LAYOUTS", config.DATA / "layouts.json")        # the tests' copy is from before these stations
    monkeypatch.setattr(config, "TABLE_Z0", -0.0713)
    script = script_in(monkeypatch, tmp_path)
    folder = run(script, ["--policy", "scripted_pick", "--layout", "wall-alone-fwd", "--stations", ",".join(stations), "--cases", case, "--trials", "1"],
                 [*LIGHT, *["n"] * len(stations), *["", "c"] * len(stations)])
    rows = [e for e in read_events(folder) if e["type"] == "wall_attempt"]
    assert [(r["station"], r["held"], r["outcome"]) for r in rows] == [(s, True, wall_test.CLEAN) for s in stations]


def test_s_after_a_refused_pick_goes_on_to_the_next_station(monkeypatch, tmp_path):
    from mahjong import scripted_pick
    script, real = script_in(monkeypatch, tmp_path), scripted_pick.Picker.start
    monkeypatch.setattr(config, "TABLE_Z0", -0.0713)

    def start(self, *args):
        if self.tile[1] > 0:            # F4's side of the mat
            self.phase, self.why = "gave up", "out of reach"
            return False
        return real(self, *args)
    monkeypatch.setattr(scripted_pick.Picker, "start", start)
    folder = run(script, ["--policy", "scripted_pick", "--layout", "wall-alone-fwd", "--stations", "F4,F3", "--cases", "alone", "--trials", "1"],
                 [*LIGHT, "n", "n", "", "s", "", "c"])
    assert [(r["station"], r["outcome"]) for r in attempts_of(folder)] == [("F3", wall_test.CLEAN)]


def test_a_pick_the_script_refused_is_asked_about_and_run_again_not_scored(monkeypatch, tmp_path):
    from mahjong import scripted_pick
    script, real, left = script_in(monkeypatch, tmp_path), scripted_pick.Picker.start, [1]

    def start(self, *args):
        if left and left.pop():
            self.phase, self.why = "gave up", "out of reach"
            return False
        return real(self, *args)
    monkeypatch.setattr(scripted_pick.Picker, "start", start)
    folder = run(script, ["--policy", "scripted_pick", "--cases", "top", "--trials", "1"], [*LIGHT, "n", "", "", "c"])
    assert [e["why"] for e in read_events(folder) if e["type"] == "wall_refused"] == ["out of reach"]
    row, = attempts_of(folder)
    assert row["outcome"] == wall_test.CLEAN


@pytest.mark.parametrize("option", ["--top-back-mm", "--top-raise-mm"])
def test_the_top_tile_options_take_a_stack_alone(option):
    import wall_test as script
    script.check_cases(script.parse_args([option, "5", "--cases", "alone"]), ["alone"], ["L2"])


def test_a_stack_too_far_out_at_l3_is_for_a_person(monkeypatch):
    """Further out than 4 mm the scripted pick can't lift there; toward the hand, and at the other stations, it's 8 mm."""
    T = np.eye(4)
    monkeypatch.setattr(lay, "near_end", lambda *a, **k: {"why": "hidden"})
    for name, across, far in (("L3", 0.006, True), ("L3", 0.003, False), ("L3", -0.007, False), ("L2", 0.007, False), ("L2", 0.009, True), ("L2", -0.009, True)):
        monkeypatch.setattr(lay, "measure", lambda *a, across=across, **k: {"xy": [0.1, 0.2 + across], "yaw_deg": 0.0, "score": 0.9, "seen": 1.0})
        assert lay.wall(None, {"id": name, "xy": [0.1, 0.2], "yaw_deg": 0.0}, "top", None, T)["far"] == far, (name, across)


def test_the_scripted_pick_doesnt_look_for_a_back_on_a_face_up_tile(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(script.face_down_rig, "look_at_wall", lambda *_: pytest.fail("looked"))
    folder = run(script, ["--policy", "scripted_pick", "--cases", "control", "--trials", "1"], [*LIGHT, "n", "", "c"])
    assert attempts_of(folder)[0]["aim_xy"] is None


def test_the_scripted_pick_aims_at_a_strayed_wall(monkeypatch, tmp_path):
    from mahjong import lay
    from mahjong.scripted_pick import ScriptedPick
    script = script_in(monkeypatch, tmp_path)
    there = [0.0899, 0.1955]      # toward the hand: the simulated arm, which takes the scan's place for its own, can't reach 5 mm the other way
    monkeypatch.setattr(lay, "wall", lambda *_: {"xy": there, "across_m": -0.005, "far": False, "read": {}})
    aimed, aim = [], ScriptedPick.aim
    monkeypatch.setattr(ScriptedPick, "aim", lambda self, xy, *a, **k: (aimed.append(list(xy)), aim(self, xy, *a, **k))[1])
    folder = run(script, ["--policy", "scripted_pick", "--cases", "top", "--trials", "1"], [*LIGHT, "n", "", "c"])
    row, = attempts_of(folder)
    assert aimed == [there] and row["aim_xy"] == there and row["camera_across_m"] == -0.005


@pytest.mark.parametrize("argv", [["--layout", "wall-stations", "--stations", "F"], ["--dagger-dataset", "Yewy/d"], ["--hover-back-mm", "5"],
                                  ["--cases", "top", "--top-raise-mm", "5"]])
def test_the_scripted_pick_takes_no_hover_shift_corrections_or_other_layout(monkeypatch, tmp_path, argv):
    script = script_in(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="scripted_pick"):
        run(script, ["--policy", "scripted_pick", *argv], [])


def test_the_script_runs_only_where_it_is_told_where_the_tile_lies(monkeypatch, tmp_path):
    from mahjong import face_down_rig
    script = script_in(monkeypatch, tmp_path)
    args = script.parse_args(["--sim", "--policy", "scripted_pick"])
    args.script_ok = False
    with pytest.raises(SystemExit, match="doesn't run here"):
        face_down_rig.Rig(args, [{"id": "L2", "xy": [0.09, 0.2]}], ["base_view_1"])


def test_a_cycle_asks_for_a_feed_every_second_draw_and_for_the_wall_put_right_after_a_miss(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder = run(script, ["--cases", "cycle", "--trials", "4"],
                 [*LIGHT, "n", "", "c", "p", "", "c", "c"])     # lay the wall; top clean; bottom pushed, then one step to clear and feed; top; bottom
    events = read_events(folder)
    rows = attempts_of(folder)
    assert [r["layer"] for r in rows] == ["top", "bottom", "top", "bottom"] and [r["feed_index"] for r in rows] == [0, 0, 1, 1]
    assert [e["before_draw"] for e in events if e["type"] == "wall_feed"] == [3]
    assert [e["draw"] for e in events if e["type"] == "wall_put_right"] == [2]


def test_a_try_voided_for_torn_frames_says_torn_not_lost(monkeypatch, tmp_path):
    from mahjong import face_down_rig, hardware
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(hardware, "reopen_wrist_camera", lambda cam: cam)
    real = face_down_rig.Rig.pick

    def torn(self, name, spot, raise_m=0.0, back_m=0.0):
        pick = real(self, name, spot, raise_m=raise_m, back_m=back_m)
        self.arm.set_gripper(90.0)
        pick["holding"] = False
        pick["run"].update(stop_reason="camera", camera_problem="torn")
        return pick
    monkeypatch.setattr(face_down_rig.Rig, "pick", torn)
    prompts, answers = [], iter([*LIGHT, "n", "", "q"])        # lighting, whites, lay; q at the void

    def ask(prompt):
        prompts.append(prompt)
        return next(answers, "q")
    folder = script.main(["--sim", "--trials", "1"], ask=ask)
    (void,) = [e for e in read_events(folder) if e["type"] == "wall_void"]
    assert "torn" in void["why"] and any("torn" in p for p in prompts)


@pytest.mark.parametrize("stop_reason", ["done", "camera"])
def test_a_try_the_arm_was_lost_in_is_void_even_holding_the_tile(monkeypatch, tmp_path, stop_reason):
    """Also when the camera stopped it too: the stop reason stays the camera's, so it's reopened, and the try is still void."""
    from mahjong import face_down_rig, hardware
    script = script_in(monkeypatch, tmp_path)
    reopened = []
    monkeypatch.setattr(hardware, "reopen_wrist_camera", lambda cam: reopened.append(1) or cam)
    real_pick, real_run, picks = face_down_rig.Rig.pick, [], []

    def lost_once(self, name, spot, raise_m=0.0, back_m=0.0):
        if not real_run:
            real_run.append(self.policy.run)

            def run(arm, *args, **kwargs):
                summary = real_run[0](arm, *args, **kwargs)
                if not picks:
                    arm.recoveries += 1             # as Arm._io counts one
                    if stop_reason == "camera":
                        summary = {**summary, "stop_reason": "camera"}
                return summary
            self.policy.run = run
        picks.append(real_pick(self, name, spot, raise_m=raise_m, back_m=back_m))
        return picks[-1]
    monkeypatch.setattr(face_down_rig.Rig, "pick", lost_once)
    prompts, answers = [], iter([*LIGHT, "n", "", "", "c"])      # lighting, whites, lay, run the void again, outcome

    def ask(prompt):
        prompts.append(prompt)
        return next(answers, "q")
    folder = script.main(["--sim", "--layout", "wall-stations", "--stations", "F", "--cases", "flat", "--trials", "1"], ask=ask)
    assert picks[0]["holding"] and picks[0]["arm_lost"] and not picks[1]["arm_lost"]
    (void,) = [e for e in read_events(folder) if e["type"] == "wall_void"]
    assert void["why"] == "arm stopped answering" and any("went in the container" in p for p in prompts)
    assert [r["outcome"] for r in attempts_of(folder)] == [wall_test.CLEAN]
    assert reopened == ([1] if stop_reason == "camera" else [])


def test_quitting_at_the_outcome_keeps_the_attempt_but_doesnt_score_it(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder = run(script, ["--trials", "3"], [*LIGHT, "n", "", "c", "", "q"])
    assert [r["outcome"] for r in attempts_of(folder)] == [wall_test.CLEAN, None]
    assert len(wall_test.attempts(folder)) == 1


def test_the_jaws_must_have_read_a_tile_for_an_attempt_to_be_clean(monkeypatch, capsys):
    import wall_test as script
    monkeypatch.setattr(script, "drain_stdin", lambda: None)
    answers = iter(["c", "", "a"])
    assert script.ask_outcome(lambda _: next(answers), False, None, None) == "closed on air"
    assert "isn't clean" in capsys.readouterr().out


def test_a_push_check_scans_each_push_and_records_the_verdict_without_an_arm(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder = run(script, ["--push-check", "--trials", "3"], ["", "", "", ""])
    assert wall_test.layout_of(folder) == "wall-stations-fwd"
    events = read_events(folder)
    assert len([e for e in events if e["type"] == "wall_push"]) == 3
    summary = next(e for e in events if e["type"] == "wall_push_summary")
    assert summary["passed"] and summary["offset_from_station_mm"] == pytest.approx(0.0, abs=0.01) and folder.name.endswith("_wall_push")


def test_a_hover_check_goes_to_each_station_and_saves_the_wrist_view(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder = run(script, ["--hover-check", "--layout", "wall-stations", "--stations", "F,L"], ["", ""])
    hovers = [e for e in read_events(folder) if e["type"] == "wall_hover"]
    assert [e["station"] for e in hovers] == ["F", "L"] and all(e["reachable"] for e in hovers)
    assert (folder / "hover_F.jpg").exists() and (folder / "hover_L.jpg").exists() and folder.name.endswith("_wall_hover")


def test_the_report_scores_real_sessions_and_leaves_out_simulated_ones(monkeypatch, tmp_path, capsys):
    script = script_in(monkeypatch, tmp_path)
    run(script, ["--trials", "1"], [*LIGHT, "n", "", "c"])          # a simulated session: not evidence
    script.main(["--report"])
    assert "No real wall-test sessions" in capsys.readouterr().out
    real = tmp_path / "20261110_100000_wall"
    real.mkdir()
    events = [{"type": "session_start", "sim": False},
              {"type": "wall_attempt", "station": "F", "case": "top", "layer": "top", "held": True, "above_own_level_m": 0.012, "outcome": wall_test.CLEAN}]
    (real / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    script.main(["--report"])
    out = capsys.readouterr().out
    assert real.name in out and "All 1 session" in out and "1/1" in out


@pytest.mark.parametrize("argv", [["--stations", "X"], ["--cases", "nope"], ["--cases", "cycle,flat"], ["--cases", "cycle", "--layout", "wall-stations", "--stations", "F,L"],
                                  ["--trials", "0"], ["--push-check", "--layout", "wall-stations", "--stations", "F,L"]])
def test_a_bad_request_fails_before_any_hardware(monkeypatch, tmp_path, argv):
    script = script_in(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        script.main(["--sim", *argv], ask=lambda prompt: pytest.fail("asked a question"))


def test_the_default_is_the_moved_l2_and_the_two_l2s_are_never_scored_together(monkeypatch, tmp_path):
    folder = run(script_in(monkeypatch, tmp_path), ["--cases", "flat", "--trials", "1"], [*LIGHT, "n", "", "c"])
    (moved,) = wall_test.attempts(folder)
    assert (moved["layout"], moved["station"]) == ("wall-stations-fwd", "L2")
    groups = wall_test.summarize([moved, {**moved, "layout": "wall-stations", "outcome": "closed on air"}])
    assert [(g["layout"], g["clean"], g["tries"]) for g in groups] == [("wall-stations", 0, 1), ("wall-stations-fwd", 1, 1)]
    assert sum("L2" in line for line in wall_test.table(groups)) == 2


def test_only_top_tiles_get_the_extra_height_and_its_tries_are_scored_apart(monkeypatch, tmp_path):
    folder = run(script_in(monkeypatch, tmp_path), ["--cases", "cycle", "--trials", "2", "--top-back-mm", "10", "--top-raise-mm", "10"], [*LIGHT, "n", "", "c", "c"])
    top, bottom = wall_test.attempts(folder)
    assert (top["hover_raise_m"], top["hover_back_m"], bottom["hover_raise_m"]) == (pytest.approx(config.TILE_THICKNESS_M + 0.010), 0.010, 0.0)
    assert top["hover_clearance_m"] - bottom["hover_clearance_m"] == pytest.approx(config.TILE_THICKNESS_M + 0.010, abs=0.004)
    assert top["above_own_level_m"] == pytest.approx(top["grasp_clearance_m"] - config.TILE_THICKNESS_M)     # the tile is where it was
    usual = {**top, "hover_raise_m": config.TILE_THICKNESS_M}
    unlogged = {k: v for k, v in top.items() if k != "hover_raise_m"}
    assert [(g["extra_raise_mm"], g["tries"]) for g in wall_test.summarize([top, usual, unlogged])] == [(0, 2), (10, 1)]
    assert top["hover_short_mm"] == 0.0 and "hover_short_mm" not in bottom
    assert {wall_test.extra_raise_mm({**top, "hover_short_mm": mm}) for mm in (4.1, 5.6, 6.4, 7.2)} == {5}      # the arm ran out of reach: scored at what it got
    assert wall_test.raise_short_mm(0.040, 0.030, 0.060) == 10.0 and wall_test.raise_short_mm(0.040, 0.030, 0.068) == 0.0


def test_no_script_shifts_a_top_tile_by_default():
    """The 10mm shift was for v8 at F; v20 picks top tiles without it, and demos have to start where play does (2026-12-27)."""
    import crude_run
    import play_face_down
    import record
    import wall_test as script
    assert crude_run.parse_args(["--hand", "x"]).top_back_mm == play_face_down.parse_args([]).top_back_mm == 0
    assert script.parse_args([]).top_back_mm == record.parse_args(["--dataset", "a/b"]).wall_top_back_mm == 0


def test_the_window_names_both_outlines_of_a_stack_clear_of_the_side_view(monkeypatch, tmp_path):
    """In the bottom left the side view covered the words that say which outline is which."""
    from types import SimpleNamespace

    from mahjong import base_cam_collect, face_down_rig
    shown, frame_of = [], base_cam_collect.guide_frame
    monkeypatch.setattr(base_cam_collect, "guide_frame", lambda *a, **k: (shown.append(k["stacked"]), frame_of(*a, **k))[1])
    monkeypatch.setattr(face_down_rig, "close_windows", lambda: None)
    monkeypatch.setattr(face_down_rig.cv2, "imshow", lambda _, image: shown.append(image))
    monkeypatch.setattr(face_down_rig.cv2, "waitKeyEx", lambda _: 13)
    camera = SimpleNamespace(snapshot=lambda: np.zeros((480, 848, 3), np.uint8), intrinsics={"fx": 617.7, "fy": 617.9, "ppx": 428.3, "ppy": 242.6}, T_cam_to_base=np.load(config.T_CAM_TO_BASE))
    rig = SimpleNamespace(arm=SimpleNamespace(rest=lambda: None), realsense=camera)
    station = {"id": "F6", "xy": [0.1995, 0.0425], "yaw_deg": 2.7}
    for case, stacked in (("alone", True), ("top", True), ("flat", False), ("bottom", False)):
        shown.clear()
        assert face_down_rig.prompt(rig, station, wall_test.lay_step(case, "F6", "x"), None) == ""
        lines = len(wall_test.lay_step(case, "F6", "x")["lines"])
        assert shown[0] == stacked and bool(shown[1][12 + 26 * lines:12 + 26 * lines + 18, :500].max(2).min() == 0 and shown[1][12 + 26 * lines:12 + 26 * lines + 18, :300].max() == 255) == stacked
