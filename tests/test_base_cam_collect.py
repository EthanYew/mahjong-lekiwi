"""The arm's hold-up collection (docs/face_down_plan.md): what is short, the poses, and the whole script on the simulated arm."""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mahjong import camera_poses, config, base_cam, base_cam_collect
from mahjong.session import read_events

POSE = {"shoulder_pan": -6.5, "shoulder_lift": 35.8, "elbow_flex": -6.6, "wrist_flex": 91.8, "wrist_roll": -88.7}


def write_session(folder, shots, sim=False, order="interleaved"):
    """A finished hold-up session with one saved photo per (tile, kind, hold); order None is one from before interleaving."""
    folder.mkdir(parents=True)
    lines = [{"type": "session_start", "sim": sim}, {"type": "holdup_conditions", "conditions": {}, "source": "arm",
                                                      **({"order": order} if order else {})}]
    for n, (tile, kind, hold) in enumerate(shots, 1):
        photo = folder / "photos" / tile / f"{kind}_h{hold}_0.jpg"
        photo.parent.mkdir(parents=True, exist_ok=True)
        photo.write_bytes(b"x")
        lines.append({"type": "holdup_shot", "shot": n, "tile": tile, "kind": kind, "hold": hold,
                      "files": [str(photo.relative_to(folder))]})
    (folder / "events.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")


def test_hold_counts_count_holds_across_sessions_and_leave_out_simulated_ones(tmp_path):
    write_session(tmp_path / "20261105_100000_holdup", [("5C", "upright", 1), ("5C", "upright", 2), ("5C", "turned", 1)])
    write_session(tmp_path / "20261105_110000_holdup", [("5C", "upright", 1)])      # a new session's hold 1 is another hold
    write_session(tmp_path / "20261105_120000_holdup", [("3C", "upright", 1)], sim=True)
    assert base_cam_collect.hold_counts(tmp_path) == {("5C", "upright"): 3, ("5C", "turned"): 1}


def test_holds_from_before_interleaving_dont_count_so_their_tiles_are_collected_again(tmp_path):
    write_session(tmp_path / "20261106_105954_holdup", [("EW", "upright", h) for h in range(1, 7)], order=None)
    write_session(tmp_path / "20261106_195636_holdup", [("5C", "upright", 1)])
    assert base_cam_collect.hold_counts(tmp_path) == {("5C", "upright"): 1}
    assert base_cam_collect.wanted(["EW"], base_cam_collect.hold_counts(tmp_path))[0]["missing"] == 6


def test_the_default_is_every_tile_name_and_a_typo_fails_before_any_hardware(monkeypatch, tmp_path):
    import base_cam_collect as script
    from mahjong import detector
    assert list(base_cam_collect.DEFAULT_TILES) == detector.TILE_NAMES and "1F" in base_cam_collect.DEFAULT_TILES
    with pytest.raises(SystemExit, match="not a tile name: 5X"):
        script.main(["--sim", "--tiles", "5C,5X"])


def test_a_fixed_distance_session_from_before_holds_is_left_out_not_a_crash(tmp_path):
    old = tmp_path / "20261105_090000_holdup"
    photo = old / "photos" / "5C" / "20cm_upright_0.jpg"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(b"x")
    (old / "events.jsonl").write_text(json.dumps({"type": "session_start"}) + "\n" + json.dumps(
        {"type": "holdup_shot", "shot": 1, "tile": "5C", "kind": "upright", "distance_cm": 20,
         "files": ["photos/5C/20cm_upright_0.jpg"]}) + "\n")
    write_session(tmp_path / "20261105_100000_holdup", [("5C", "turned", 1)])
    assert base_cam_collect.hold_counts(tmp_path) == {("5C", "turned"): 1}


def test_wanted_puts_the_tile_furthest_short_first_and_drops_the_ones_at_target():
    counts = {("5C", "upright"): 6, ("5C", "turned"): 6, ("3C", "upright"): 5, ("2C", "upright"): 1}
    rows = base_cam_collect.wanted(["5C", "3C", "2C", "9C"], counts, target=6)
    assert [(r["tile"], r["kind"], r["missing"]) for r in rows] == [
        ("9C", "upright", 6), ("9C", "turned", 6), ("2C", "upright", 5), ("2C", "turned", 6), ("3C", "upright", 1), ("3C", "turned", 6)]


def test_every_tile_short_is_laid_at_once_each_with_what_it_needs_itself():
    counts = {**{("5C", k): 6 for k in base_cam.KINDS}, ("2C", "turned"): 4, ("9C", "turned"): 3}
    rows = base_cam_collect.wanted(["9C", "2C", "3C", "5C"], counts, target=6)
    assert base_cam_collect.arrangements(rows, ["9C", "2C", "3C", "5C"], n_spots=14) == [{"tiles": ["3C", "9C", "2C"], "missing": {
        "3C": {"upright": 6, "turned": 6}, "9C": {"upright": 6, "turned": 3}, "2C": {"upright": 6, "turned": 2}}}]


@pytest.mark.parametrize("n, size, sizes", [(7, 14, [7]), (14, 14, [14]), (15, 14, [13, 2]), (38, 14, [14, 14, 10]), (3, 2, [2, 2])])
def test_more_tiles_than_spots_make_a_second_lot_never_of_one_tile(n, size, sizes):
    tiles = list(base_cam_collect.DEFAULT_TILES)[:n]
    groups = base_cam_collect.tile_groups(base_cam_collect.wanted(tiles, {}), tiles, size)
    assert [len(g) for g in groups] == sizes and {t for g in groups for t in g} == set(tiles)


def test_a_lone_short_tile_is_laid_with_another_that_isnt_counted_short():
    rows = base_cam_collect.wanted(["1B", "EW", "7C"], {(t, k): 5 if t == "7C" else 6 for t in ("1B", "EW", "7C") for k in base_cam.KINDS}, target=6)
    assert base_cam_collect.arrangements(rows, ["1B", "EW", "7C"], n_spots=14) == [
        {"tiles": ["7C", "1B"], "missing": {"7C": {"upright": 1, "turned": 1}, "1B": {"upright": 0, "turned": 0}}}]
    assert base_cam_collect.arrangements(rows, ["7C"], n_spots=14)[0]["tiles"] == ["7C"]     # one tile asked for, one laid


def test_a_tiles_holds_never_come_in_a_row_however_unevenly_the_tiles_are_short():
    need, laid = {"1B": 6, "EW": 1, "7C": 3, "5C": 0}, ["1B", "EW", "7C", "5C"]
    picked, got, n = [], dict.fromkeys(laid, 0), 0
    while short := {t for t in laid if got[t] < need[t]}:
        for tile in base_cam_collect.next_round(laid, short, picked[-1] if picked else None, n):
            picked.append(tile)
            got[tile] += 1
        n += 1
    assert all(a != b for a, b in zip(picked, picked[1:])) and got["1B"] == 6 and len(picked) <= 13


def test_the_rounds_follow_the_way_up_once_the_first_photo_has_said_it():
    missing = {"upright": 6, "turned": 2}
    assert base_cam_collect.rounds_for(missing, "as_layout") == 6           # not known yet: the most either needs
    view = {"as_layout": "turned", "rotated": "upright"}
    assert [base_cam_collect.rounds_for(missing, at, view) for at in base_cam_collect.LAYINGS] == [2, 6]
    assert base_cam_collect.rounds_for(missing, "rotated", view, most=3) == 3


def test_the_spots_are_the_whole_layouts_the_far_row_first():
    from mahjong import layout, markers
    spots = {s["id"]: s for s in layout.load(markers.ZONE_TEST_LAYOUT + markers.MOVED_SUFFIX)["spots"]}
    order = base_cam_collect.default_spots(spots)
    assert sorted(order) == sorted(spots) and len(order) == 14
    assert min(spots[s]["xy"][0] for s in order[:7]) > max(spots[s]["xy"][0] for s in order[7:])


def test_tiles_are_read_at_a_saved_pose_and_one_that_isnt_saved_stops_the_script(monkeypatch, tmp_path):
    assert base_cam_collect.read_poses() == ["base_view_5", "base_view_6", "base_view_7"]         # the repo's own data/camera_poses.json has it
    monkeypatch.setattr(config, "CAMERA_POSES", tmp_path / "poses.json")
    with pytest.raises(SystemExit, match="base_view_5"):
        base_cam_collect.read_poses()


def test_a_pose_without_a_tile_box_is_a_problem_the_reader_cant_get_past():
    assert "--mark-boxes" in base_cam_collect.no_box_problem(["a"], {"b": [0, 0, 9, 9]})
    assert base_cam_collect.no_box_problem(["a", "b"], {"b": [0, 0, 9, 9]}) == ""


def test_a_pose_left_out_of_the_read_is_said_only_when_others_are_read():
    box = [0, 0, 9, 9]
    said = base_cam_collect.unused_poses(["a", "b", "c"], {"a": box})
    assert said.startswith("b, c has no tile box") and "--mark-boxes" in said
    assert base_cam_collect.unused_poses(["a", "b"], {"a": box, "b": box}) == ""
    assert base_cam_collect.unused_poses(["a", "b"], {}) == ""          # no_box_problem says that one


def test_jitter_moves_only_pan_flex_and_roll_within_the_limit_and_zero_leaves_the_pose():
    rng = random.Random(1)
    for _ in range(50):
        out = base_cam_collect.jitter(POSE, rng, 2.0)
        assert out["shoulder_lift"] == POSE["shoulder_lift"] and out["elbow_flex"] == POSE["elbow_flex"]
        assert all(abs(out[j] - POSE[j]) <= 2.0 for j in base_cam_collect.JITTER_JOINTS)
    assert base_cam_collect.jitter(POSE, rng, 0) == POSE


def test_one_answer_about_the_first_photo_fixes_what_both_layings_show():
    assert base_cam_collect.learn_view("as_layout", "turned") == {"as_layout": "turned", "rotated": "upright"}
    assert base_cam_collect.learn_view("rotated", "turned") == {"rotated": "turned", "as_layout": "upright"}


def test_the_lay_text_says_where_and_how_without_naming_a_way_up():
    text = base_cam_collect.lay_text("as_layout")
    assert "FACE DOWN" in text and "180" not in text
    assert "180" in base_cam_collect.lay_text("rotated")


def script_in(monkeypatch, tmp_path, poses=2):
    import base_cam_collect as script
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr(config, "CAMERA_POSES", tmp_path / "poses.json")
    monkeypatch.setattr(base_cam_collect, "READ_POSES", tuple(f"base_view_{n}" for n in range(1, poses + 1)))
    for n in range(1, poses + 1):
        camera_poses.save(f"base_view_{n}", POSE, "test")
    return script


def run_script(script, argv, answers):
    answers = iter(answers)
    return script.main(["--sim", "--layout", "even-hand14", "--spots", "S7", *argv], ask=lambda prompt: next(answers, "q"))


def test_a_simulated_run_picks_shows_and_sets_back_down_and_leaves_photos_the_other_scripts_read(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder = run_script(script, ["--tiles", "5C", "--target-holds", "2", "--rounds", "2", "--frames", "2"],
                        ["", "", "", "", "d", ""])  # three lighting answers, lay as_layout, "upside down" about its first photo, lay rotated
    events = read_events(folder)
    kinds = [e["type"] for e in events]
    assert kinds.count("holdup_pick") == 4 and kinds.count("holdup_return") == 4
    assert kinds.count("holdup_view_map") == 1          # asked once, not per hold
    assert next(e for e in events if e["type"] == "holdup_view_map")["view"] == {"as_layout": "turned", "rotated": "upright"}
    rows = base_cam.rows(folder)
    assert len(rows) == 4 * 2 * 2           # 4 holds x 2 poses x 2 frames
    assert {(r["truth"], r["kind"], r["hold"]) for r in rows} == {
        ("5C", "turned", 1), ("5C", "turned", 2), ("5C", "upright", 1), ("5C", "upright", 2)}
    shot = next(e for e in events if e["type"] == "holdup_shot")
    assert shot["source"] == "arm" and shot["frame_poses"] == ["base_view_1"] * 2 + ["base_view_2"] * 2
    assert base_cam.is_sim(folder)


def collect(script, argv, answers):
    prompts, answers = [], iter(answers)

    def ask(prompt):
        prompts.append(prompt)
        return next(answers, "q")
    return script.main(["--sim", "--layout", "even-hand14", *argv], ask=ask), prompts


def test_two_tiles_alternate_on_their_spots_and_are_turned_round_once(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, poses=1)
    folder, prompts = collect(script, ["--spots", "S5,S9", "--tiles", "1B,EW", "--target-holds", "2", "--frames", "1"],
                              ["", "", "", "", "d", ""])         # lighting x3, one Enter for laying both, "upside down", one for turning both
    events = read_events(folder)
    shots = [(e["tile"], e["spot"], e["kind"]) for e in events if e["type"] == "holdup_shot"]
    assert shots == [("1B", "S5", "turned"), ("EW", "S9", "turned")] * 2 + [("1B", "S5", "upright"), ("EW", "S9", "upright")] * 2
    assert len(prompts) == 6 and all("S5 1B, S9 EW" in prompts[i] for i in (3, 5)) and "Turn each" in prompts[5]
    laid = [(e["n"], e["laying"], e["tiles"]) for e in events if e["type"] == "holdup_arrangement"]
    assert laid == [(1, "as_layout", {"S5": "1B", "S9": "EW"}), (2, "rotated", {"S5": "1B", "S9": "EW"})]
    assert base_cam_collect.interleaved(folder)


def test_only_the_way_up_that_is_short_is_collected_once_it_is_known(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, poses=1)
    write_session(tmp_path / "20261105_100000_holdup", [(t, "upright", h) for t in ("1B", "EW") for h in (1, 2)])
    folder, prompts = collect(script, ["--spots", "S5,S9", "--tiles", "1B,EW", "--target-holds", "2", "--frames", "1"],
                              ["", "", "", "", "d"])
    assert [e["kind"] for e in read_events(folder) if e["type"] == "holdup_shot"] == ["turned"] * 4
    assert not any("Turn each" in p for p in prompts)


def test_s_at_the_turn_leaves_that_way_up_out_and_goes_on_to_the_next_group(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, poses=1)
    folder, prompts = collect(script, ["--spots", "S5,S9", "--tiles", "1B,EW,7C,5C", "--target-holds", "1", "--frames", "1"],
                              ["", "", "", "", "d", "s", "", ""])
    assert [(e["tile"], e["kind"]) for e in read_events(folder) if e["type"] == "holdup_shot"] == [
        ("1B", "turned"), ("EW", "turned"), ("7C", "turned"), ("5C", "turned"), ("7C", "upright"), ("5C", "upright")]


def test_going_by_memory_a_person_checks_the_tiles_every_two_pickups(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, poses=1)
    folder, prompts = collect(script, ["--spots", "S7", "--tiles", "5C", "--target-holds", "3", "--frames", "1"],
                              ["", "", "", "", "d", "", "", ""])
    assert ["Straighten" in p for p in prompts] == [False] * 5 + [True, False, True]         # the third pickup each way up
    assert sum(e["type"] == "holdup_shot" for e in read_events(folder)) == 6


def looking(monkeypatch, script, *reads):
    """find_tile with an overhead camera that reads these in turn; returns (rig, what a person was asked)."""
    from types import SimpleNamespace
    reads, asked, fresh = iter(reads), [], []
    monkeypatch.setattr(script.lay, "pictures", lambda camera: asked.append("no fresh frames") if len(fresh) % 2 or not fresh else [])
    monkeypatch.setattr(script.lay, "flat", lambda *a, **k: {"yaw_deg": 0.0, "turned_deg": 0.0, "read": {}, **next(reads)})
    monkeypatch.setattr(script, "put_back_by_hand", lambda rig, placement, spot, ask, why, prompt: asked.append(why) or "")
    session = SimpleNamespace(event=lambda *a, **k: None)
    return SimpleNamespace(scripted=False, realsense=SimpleNamespace(intrinsics=None, T_cam_to_base=None, snapshot=lambda: fresh.append(1)), beside={}, session=session), asked


SPOT = {"id": "S7", "xy": [0.19, 0.0]}


def test_a_tile_the_camera_reads_is_picked_from_there_without_asking(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    rig, asked = looking(monkeypatch, script, *[{"xy": [0.194, 0.002]}] * 5)
    counters = {}
    assert [script.find_tile(rig, {"tile": "5C"}, SPOT, None, counters) for _ in range(5)] == [({"aim_xy": [0.194, 0.002]}, "")] * 5 and not asked


@pytest.mark.parametrize("read", [{"xy": [0.200, 0.0]}, {"xy": [0.19, 0.0], "turned_deg": 14.0},
                                  {"xy": [0.19, 0.0], "read": {"why": "it's turned about 50 degrees or more", "past": True}}])
def test_a_strayed_tile_is_straightened_by_a_person_and_looked_at_again(monkeypatch, tmp_path, read):
    script = script_in(monkeypatch, tmp_path)
    rig, asked = looking(monkeypatch, script, read, {"xy": [0.191, 0.0]})
    assert script.find_tile(rig, {"tile": "5C"}, SPOT, None, {}) == ({"aim_xy": [0.191, 0.0]}, "") and len(asked) == 1


def test_a_tile_still_strayed_after_a_person_is_asked_about_again_never_gone_for(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    crosswise = {"xy": None, "read": {"why": "it's turned about 90 degrees", "past": True}}
    rig, asked = looking(monkeypatch, script, crosswise, crosswise, {"xy": [0.19, 0.0]})
    assert script.find_tile(rig, {"tile": "5C"}, SPOT, None, {}) == ({"aim_xy": [0.19, 0.0]}, "") and len(asked) == 2


def test_a_tile_the_camera_cant_find_is_taken_to_be_there_only_when_a_person_just_put_it_there(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    rig, asked = looking(monkeypatch, script, *[{"xy": None, "read": {"why": "no tile back's green there"}}] * 9)
    counters, seen = {}, []
    for _ in range(3):
        assert script.find_tile(rig, {"tile": "5C"}, SPOT, None, counters) == ({}, "")
        seen.append(len(asked))
    assert seen == [0, 1, 2]


def test_a_tile_set_down_beside_its_spot_on_purpose_hasnt_strayed(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    rig, asked = looking(monkeypatch, script, {"xy": [0.201, 0.0]})
    rig.beside["S7"] = [0.200, 0.0]
    assert script.find_tile(rig, {"tile": "5C"}, SPOT, None, {}) == ({"aim_xy": [0.201, 0.0]}, "") and not asked


def test_seven_tiles_are_laid_once_and_only_the_ones_short_the_other_way_are_turned(monkeypatch, tmp_path):
    script, tiles = script_in(monkeypatch, tmp_path, poses=1), ["1B", "EW", "7C", "5C", "3C", "WW", "4B"]
    write_session(tmp_path / "20261105_100000_holdup", [(t, "upright", 1) for t in tiles[2:]])
    folder, prompts = collect(script, ["--tiles", ",".join(tiles), "--target-holds", "1", "--frames", "1"], ["", "", "", "", "d", ""])
    shots = [(e["tile"], e["kind"]) for e in read_events(folder) if e["type"] == "holdup_shot"]
    assert shots == [(t, "turned") for t in tiles] + [("1B", "upright"), ("EW", "upright")]
    assert len(prompts) == 6 and all(t in prompts[3] for t in tiles) and "S5 1B, S7 EW\n" in prompts[5]


def test_tiles_not_short_of_the_way_up_the_first_photo_shows_are_left_alone(monkeypatch, tmp_path):
    script, tiles = script_in(monkeypatch, tmp_path, poses=1), ["1B", "EW", "7C", "5C"]
    write_session(tmp_path / "20261105_100000_holdup", [(t, "turned", 1) for t in tiles])
    folder, _ = collect(script, ["--tiles", ",".join(tiles), "--target-holds", "1", "--frames", "1"], ["", "", "", "", "d", ""])
    assert [(e["tile"], e["kind"]) for e in read_events(folder) if e["type"] == "holdup_shot"] == [("1B", "turned")] + [(t, "upright") for t in tiles]


def test_when_the_tile_picked_in_between_is_given_up_another_takes_its_place(monkeypatch, tmp_path):
    script, laid = script_in(monkeypatch, tmp_path), [({"id": s}, t) for s, t in (("S5", "1B"), ("S7", "EW"), ("S9", "7C"), ("S3", "5C"))]
    picked = []

    def place(rig, rng, placement, *a):
        if placement["tile"] in ("EW", "7C"):
            return "skip"
        picked.append(placement["tile"])
        return "ok"
    monkeypatch.setattr(script, "do_placement", place)
    from types import SimpleNamespace
    rig = SimpleNamespace(view_map=None, args=SimpleNamespace(rounds=None))
    missing = {t: {"upright": n, "turned": n} for t, n in (("1B", 6), ("EW", 0), ("7C", 0), ("5C", 0))}
    script.run_rounds(rig, None, {"tiles": list(missing), "missing": missing}, "as_layout", laid, None, {})
    assert picked.count("1B") == 6 and all(a != b for a, b in zip(picked, picked[1:]))


def test_s_at_the_laying_skips_the_lot(monkeypatch, tmp_path):
    folder, _ = collect(script_in(monkeypatch, tmp_path, poses=1), ["--tiles", "1B,EW", "--target-holds", "1", "--frames", "1"], ["", "", "", "s"])
    assert not any(e["type"] == "holdup_pick" for e in read_events(folder))


def test_a_tile_left_alone_in_its_group_isnt_collected(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path, poses=1)
    real = script.find_tile
    monkeypatch.setattr(script, "find_tile", lambda rig, placement, *a: ({}, "s") if placement["tile"] == "EW" else real(rig, placement, *a))
    folder, _ = collect(script, ["--spots", "S5,S9", "--tiles", "1B,EW", "--target-holds", "3", "--frames", "1"], ["", "", "", "", "d"])
    assert [e["tile"] for e in read_events(folder) if e["type"] == "holdup_shot"] == ["1B"]          # EW skipped before its first pickup


def test_a_return_is_aimed_from_where_the_camera_saw_the_tile(monkeypatch, tmp_path):
    from mahjong import face_down_rig
    script, real, picked = script_in(monkeypatch, tmp_path, poses=1), face_down_rig.Rig.set_down, []
    monkeypatch.setattr(script, "find_tile", lambda rig, placement, spot, ask, counters: ({"aim_xy": [spot["xy"][0] + 0.003, spot["xy"][1]]}, ""))
    monkeypatch.setattr(face_down_rig.Rig, "set_down", lambda self, pick, at, **k: (picked.append((pick["picked_xy"], at["xy"])), real(self, pick, at, **k))[1])
    collect(script, ["--spots", "S7", "--tiles", "5C", "--target-holds", "1", "--frames", "1"], ["", "", "", "", "d", ""])
    assert len(picked) == 2 and all(xy[0] == pytest.approx(home[0] + 0.003) for xy, home in picked)


def test_laying_and_turning_are_each_asked_in_one_window_with_every_tile_marked(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from mahjong import layout
    from mahjong.sim import SimPerception
    script, mat, shown = script_in(monkeypatch, tmp_path), SimPerception(), []
    monkeypatch.setattr(script, "close_windows", lambda: None)
    monkeypatch.setattr(script, "guide", lambda rs, placement, spot, sign, text=None, overlay=None: (
        overlay(frame := rs.snapshot()), shown.append(frame), "")[-1])
    laid, straight = [({"id": "S5", "xy": [0.19, 0.05]}, "1B"), ({"id": "S9", "xy": [0.19, -0.06]}, "EW")], []
    rig = SimpleNamespace(realsense=mat, args=SimpleNamespace(layout_top="far"), laid=straight.append)
    assert script.lay_group(rig, {"tiles": ["1B", "EW"]}, "as_layout", [spot for spot, _ in laid], "1/1", None) == (laid, "")
    assert script.turn_group(rig, laid, "rotated", "1/1", None) == "" and straight == ["S5", "S9"] * 2
    for spot, _ in laid:
        u, v = (int(c) for c in layout.table_to_pixel([[*spot["xy"], 0.0]], mat.intrinsics, mat.T_cam_to_base)[0])
        near = [frame[v - 25:v + 25, u - 14:u + 14] for frame in (mat.snapshot(), *shown)]
        assert (near[0] != near[1]).any() and (near[1] != near[2]).any()        # marked, and at the other end once turned


def test_several_tiles_need_several_spots(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        run_script(script, ["--tiles", "1B,EW"], [])            # run_script lays on S7 only


def test_nothing_is_collected_when_every_tile_already_has_enough(monkeypatch, tmp_path, capsys):
    script = script_in(monkeypatch, tmp_path, poses=1)
    write_session(tmp_path / "20261105_100000_holdup", [("5C", k, h) for k in base_cam.KINDS for h in (1, 2)])
    run_script(script, ["--tiles", "5C", "--target-holds", "2"], [])
    assert "nothing to collect" in capsys.readouterr().out


def test_the_empty_pass_visits_each_pose_with_nothing_in_the_jaws_and_saves_a_sheet(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    folder = run_script(script, ["--empty"], ["", ""])
    events = read_events(folder)
    assert [e["pose"] for e in events if e["type"] == "holdup_empty_pose"] == ["base_view_1", "base_view_2"]
    assert (folder / "dry_run" / "base_view_1_base.jpg").exists() and (folder / "dry_run_sheet.jpg").exists()
    assert not any(e["type"] == "holdup_pick" for e in events)
    assert folder.name.endswith("_holdup_dry") and not list(tmp_path.glob("*_holdup"))      # the other scripts never see it


def test_a_pose_name_that_isnt_saved_fails_before_any_hardware(monkeypatch, tmp_path):
    script = script_in(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        run_script(script, ["--poses", "nope"], [])


def test_a_miss_reopens_the_window_for_the_same_laying_and_the_answer_decides_what_happens(monkeypatch, tmp_path):
    from types import SimpleNamespace
    script = script_in(monkeypatch, tmp_path)
    seen = []
    monkeypatch.setattr(script, "guide", lambda rs, placement, spot, sign, text=None: seen.append((placement["laying"], sign, text)) or "s")
    monkeypatch.setattr(script, "close_windows", lambda: seen.append("closed"))
    rig = SimpleNamespace(realsense=object(), args=SimpleNamespace(layout_top="far"), laid=lambda spot_id: None)
    placement, spot = {"tile": "5C", "laying": "rotated", "holds": 2}, {"id": "S7", "xy": [0.19, 0.0]}
    answer = script.put_back_by_hand(rig, placement, spot, lambda p: pytest.fail("no terminal prompt with a window"),
                                     "5C: missed", "unused")
    assert answer == "s" and seen[0][:2] == ("rotated", -1)       # the rotated laying's TOP end, as when it was laid
    assert "back FACE DOWN on S7" in seen[0][2] and seen[1] == "closed"
    rig.realsense = None                                           # without the RealSense: the terminal prompt
    assert script.put_back_by_hand(rig, placement, spot, lambda p: " Q ", "5C: missed", "prompt") == "q"


def test_a_missed_pickup_stops_for_the_tile_to_be_put_back_and_skip_moves_on(monkeypatch, tmp_path):
    from mahjong import sim
    script = script_in(monkeypatch, tmp_path)
    original = sim.SimPolicy.run

    def misses(self, arm, camera, trace_dir, abort=None, mark=None, log=print):
        result = original(self, arm, camera, trace_dir, abort, mark, log)
        arm.robot.holding = False       # the jaws closed on nothing
        arm.move_to({"gripper": 40.0}, 0.1)
        return result
    monkeypatch.setattr(sim.SimPolicy, "run", misses)
    folder = run_script(script, ["--tiles", "5C", "--target-holds", "1", "--frames", "1"],
                        ["", "", "", "", "s", "q"])     # lighting x3, lay, "skip this tile" after the miss, quit at the next
    events = read_events(folder)
    picks = [e for e in events if e["type"] == "holdup_pick"]
    assert len(picks) == 1 and picks[0]["success"] is False
    assert not [e for e in events if e["type"] == "holdup_shot"]


def test_repeated_misses_on_a_spot_give_the_tile_up_instead_of_stalling_the_run(monkeypatch, tmp_path):
    from mahjong import sim
    script = script_in(monkeypatch, tmp_path)
    original = sim.SimPolicy.run

    def misses(self, arm, camera, trace_dir, abort=None, mark=None, log=print):
        result = original(self, arm, camera, trace_dir, abort, mark, log)
        arm.robot.holding = False
        arm.move_to({"gripper": 40.0}, 0.1)
        return result
    monkeypatch.setattr(sim.SimPolicy, "run", misses)
    prompts = []
    answers = iter(["", "", "", "", "", "q"])       # lighting x3, lay, "try again" after miss 1; then miss 2 asks nothing

    def ask(prompt):
        prompts.append(prompt)
        return next(answers, "q")
    folder = script.main(["--sim", "--layout", "even-hand14", "--spots", "S7", "--tiles", "5C", "--target-holds", "1",
                          "--max-misses", "2"], ask=ask)
    events = read_events(folder)
    assert [e["success"] for e in events if e["type"] == "holdup_pick"][:2] == [False, False]
    gave_up = [e for e in events if e["type"] == "holdup_gave_up"]
    assert gave_up and gave_up[0]["spot"] == "S7" and gave_up[0]["misses"] == 2
    assert sum("missed" in p for p in prompts) == 1     # asked after the first miss only


def test_the_top_of_the_picture_goes_to_the_far_end_for_as_layout_and_the_near_end_for_rotated():
    assert base_cam_collect.top_end_sign("as_layout") == 1 and base_cam_collect.top_end_sign("rotated") == -1
    assert base_cam_collect.top_end_sign("as_layout", "near") == -1 and base_cam_collect.top_end_sign("rotated", "near") == 1


def test_the_guide_frame_outlines_the_spot_and_marks_the_end_the_top_goes():
    from mahjong.sim import SimPerception
    mat = SimPerception()
    spot = {"id": "S7", "xy": [0.192, -0.012], "yaw_deg": 0.0}
    image = mat.snapshot()
    far = base_cam_collect.guide_frame(image, spot, mat.intrinsics, mat.T_cam_to_base, "Lay 5C", 1)
    near = base_cam_collect.guide_frame(image, spot, mat.intrinsics, mat.T_cam_to_base, "Lay 5C", -1)
    assert far.shape == image.shape and not (far == image).all()
    assert not (far == near).all()          # the thick TOP edge moves to the other end


def test_the_guide_window_shows_live_frames_until_a_key_and_maps_keys_to_answers(monkeypatch, tmp_path):
    from mahjong.sim import SimPerception
    script = script_in(monkeypatch, tmp_path)
    mat = SimPerception()
    spot = {"id": "S7", "xy": [0.192, -0.012]}
    placement = {"tile": "5C", "laying": "rotated", "holds": 1}
    shown = []
    keys = iter([255, 255, ord("s")])
    assert script.guide(mat, placement, spot, -1, show=shown.append, wait_key=lambda: next(keys)) == "s"
    assert len(shown) == 3                  # redrawn every pass, so the view is live
    for key, answer in ((13, ""), (32, ""), (ord("q"), "q"), (27, "q")):
        assert script.guide(mat, placement, spot, 1, show=lambda image: None, wait_key=lambda key=key: key) == answer


def test_a_camera_that_keeps_tearing_is_rerun_once_then_counts_as_a_miss(monkeypatch, tmp_path):
    """Torn frames stop the pick as "camera", and a torn camera reopens with no prompt: the rerun has to end somewhere."""
    from mahjong import hardware, sim
    script = script_in(monkeypatch, tmp_path)
    monkeypatch.setattr(hardware, "reopen_wrist_camera", lambda cam: cam)
    original, calls = sim.SimPolicy.run, []

    def torn(self, arm, camera, trace_dir, abort=None, mark=None, log=print):
        result = original(self, arm, camera, trace_dir, abort, mark, log)
        calls.append(1)
        if len(calls) > 20:
            raise RuntimeError("the pick was rerun with no end")
        arm.robot.holding = False
        arm.move_to({"gripper": 40.0}, 0.1)
        return {**result, "stop_reason": "camera", "camera_problem": "torn"}
    monkeypatch.setattr(sim.SimPolicy, "run", torn)
    folder = script.main(["--sim", "--layout", "even-hand14", "--spots", "S7", "--tiles", "5C", "--target-holds", "1",
                          "--max-misses", "2"], ask=lambda prompt: "")
    gave_up = [e["misses"] for e in read_events(folder) if e["type"] == "holdup_gave_up"]
    assert gave_up and set(gave_up) == {2}
    assert len(calls) == 4 and len(gave_up) == 1          # a pick and its rerun, twice, for the two misses; a tile given up isn't turned round


def test_the_scripted_pick_collects_and_asks_about_a_tile_it_cant_place(monkeypatch, tmp_path):
    from mahjong import lay
    from mahjong.scripted_pick import ScriptedPick
    script = script_in(monkeypatch, tmp_path, poses=1)
    aimed, aim, looks, flat = [], ScriptedPick.aim, [], lay.flat
    monkeypatch.setattr(ScriptedPick, "aim", lambda self, xy, yaw, **k: (aimed.append(list(xy)), aim(self, xy, yaw, **k))[1])

    def looked(*a, **k):
        looks.append(1)
        return {"yaw_deg": 0.0, "turned_deg": 0.0, "xy": None, "read": {"why": "no clear outline there"}} if len(looks) == 1 else flat(*a, **k)
    monkeypatch.setattr(lay, "flat", looked)
    folder = run_script(script, ["--policy", "scripted_pick", "--tiles", "5C", "--target-holds", "1", "--rounds", "1", "--frames", "1"], ["", "", "", "", "", "d", ""])
    picks = [e for e in read_events(folder) if e["type"] == "holdup_pick"]
    assert picks and all(p["success"] and p["policy"] == "scripted_pick" for p in picks)
    assert len(looks) == len(picks) + 1 == len(aimed) + 1        # looked at again once it was laid straight


def test_the_scripted_pick_is_never_sent_without_being_told_where():
    import base_cam_collect as script
    from mahjong import face_down_rig
    args = script.parse_args(["--sim", "--policy", "scripted_pick"])
    rig = face_down_rig.Rig(args, [{"id": "S7", "xy": [0.152, -0.011]}], ["base_view_1"])
    with pytest.raises(ValueError, match="told where"):
        rig.pick("5C", {"id": "S7", "xy": [0.152, -0.011]})
    for argv in (["--layout", "even-hand14"], ["--hover-lower-mm", "3"]):
        with pytest.raises(SystemExit):
            script.parse_args(["--policy", "scripted_pick", *argv])


def test_a_run_of_scripted_grips_off_the_same_way_stops_to_ask(monkeypatch, tmp_path):
    from mahjong import wrist_shadow
    monkeypatch.setattr(wrist_shadow, "log", lambda *a, **k: {"would": "shift", "along_mm": -6.0, "across_mm": 0.0, "crooked_deg": 0.0})
    script = script_in(monkeypatch, tmp_path, poses=1)
    asked, answers = [], iter(["", "", "", "", "d", "q"])
    folder = script.main(["--sim", "--policy", "scripted_pick", "--spots", "S5,S7,S9", "--tiles", "1B,EW,7C", "--target-holds", "2", "--frames", "1"],
                         ask=lambda prompt: asked.append(prompt) or next(answers, "q"))
    assert "too far out" in asked[-1] and sum(e["type"] == "holdup_pick" for e in read_events(folder)) == 3
