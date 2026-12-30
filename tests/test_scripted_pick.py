"""The scripted pick (mahjong/scripted_pick.py): one order, one close, never open again; and the bench around it on the simulated arm."""
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mahjong import config, scripted_pick as sp  # noqa: E402
from sim_twin import spec  # noqa: E402
from sim_twin.rl import real_hovers as rh, scripted  # noqa: E402

GAP = np.array([0.5, -0.8, -0.5, -0.5, -0.2, 0.0])
REAL = json.loads(spec.REAL_HOVERS.read_text())


def pick(spot="S7", on_tile=8.0, off=(0.010, -0.006), up=0.040, sag=0.0, tries=500):
    """(picker, commands, readings) of a whole pick with an arm that hangs GAP short and `sag` degrees more at the elbow on the way down."""
    tile = np.array(REAL["spots"][spot])
    start = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile + off, up, REAL["yaw_deg"])
    p = sp.Picker(tile, REAL["yaw_deg"])
    assert p.start(start, start + GAP)
    read, sent, reads = start, [], []
    while p.phase not in ("hold", "gave up") and len(sent) < tries:
        c = p.step(read)
        read = c - GAP
        read[2] -= sag if p.phase in ("down", "feel", "ease", "close", "check") else 0.0
        read[5] = max(c[5], on_tile)
        sent.append(c)
        reads.append(read)
    return p, np.array(sent), np.array(reads)


@pytest.mark.parametrize("spot", ["S1", "S7", "S14"])
def test_it_closes_once_low_over_the_tile_and_lifts(spot):
    p, sent, reads = pick(spot)
    shut = int(np.flatnonzero(sent[:, 5] < config.GRIP_CLOSED_BELOW)[0])
    centre, up = rh.jaws(rh.true_joints(reads[shut]))
    assert p.phase == "hold" and p.why is None and (np.diff(sent[:, 5]) <= 1e-9).all()
    assert up == pytest.approx(sp.CLOSE_UP_M, abs=0.0015)
    assert np.hypot(*(centre - REAL["spots"][spot])) == pytest.approx(abs(sp.ASIDE_M), abs=0.002)
    assert rh.jaws(rh.true_joints(reads[-1]))[1] > 0.06 and np.abs(np.diff(sent[:, :5], axis=0)).max() <= sp.MOST_STEP_DEG + 1e-9
    assert len(sent) / config.FPS < 7


def test_a_sag_it_did_not_expect_is_corrected_before_the_close():
    p, sent, reads = pick(sag=2.0)
    shut = int(np.flatnonzero(sent[:, 5] < config.GRIP_CLOSED_BELOW)[0])
    assert p.phase == "hold" and rh.jaws(rh.true_joints(reads[shut]))[1] < 0.004


def test_closed_on_nothing_it_lifts_and_stays_shut():
    p, sent, _ = pick(on_tile=0.3)
    assert p.phase == "gave up" and "closed on nothing" in p.why and sent[-1, 5] == 0.0


def test_stuck_too_high_it_never_closes():
    """The readings don't follow under 9 mm (a neighbour's top under a jaw): it goes back up with the jaws open."""
    tile = np.array(REAL["spots"]["S7"])
    start = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile, 0.040, REAL["yaw_deg"])
    p = sp.Picker(tile, REAL["yaw_deg"])
    p.start(start, start + GAP)
    read, sent = start, []
    for _ in range(500):
        c = p.step(read)
        sent.append(c)
        if rh.jaws(rh.true_joints(c - GAP))[1] > 0.009:
            read = c - GAP
        if p.phase == "gave up":
            break
    assert p.phase == "gave up" and "too high to close" in p.why and min(c[5] for c in sent) == sp.NARROW


def test_readings_that_run_high_do_not_keep_it_off_the_mat():
    """The mat stops it where the readings still say 5 mm: two stops there are the mat, and it closes, without pushing on."""
    tile = np.array(REAL["spots"]["S7"])
    start = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile, 0.040, REAL["yaw_deg"])
    p = sp.Picker(tile, REAL["yaw_deg"])
    p.start(start, start + GAP)
    read, least = start, 1.0
    for _ in range(500):
        c = p.step(read)
        up = rh.jaws(rh.true_joints(c - GAP))[1]
        least = min(least, up)
        if up > 0.005:
            read = c - GAP
        read = np.append(read[:5], max(c[5], 8.0))
        if p.phase in ("hold", "gave up"):
            break
    assert p.phase == "hold" and p.why is None and least > -0.004


@pytest.mark.parametrize("top", [0.015, 0.022])
def test_down_on_a_tiles_top_it_goes_back_up_open_without_leaning_on_it(top):
    tile = np.array(REAL["spots"]["S7"])
    start = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile, 0.040, REAL["yaw_deg"])
    p = sp.Picker(tile, REAL["yaw_deg"])
    p.start(start, start + GAP)
    read, ups, grips, after = start, [], [], []
    for _ in range(500):
        c = p.step(read)
        up = rh.jaws(rh.true_joints(c - GAP))[1]
        ups.append(up)
        grips.append(c[5])
        after += [up] if p.phase == "lift" else []
        if up > top:
            read = c - GAP
        if p.phase == "gave up":
            break
    assert p.phase == "gave up" and "too high to close" in p.why and min(grips) == sp.NARROW
    assert min(ups) > top - 0.013 and (np.diff(after) > -0.0005).all()          # pushed under 13 mm, and up means up


def test_never_lined_up_it_does_not_go_down():
    tile = np.array(REAL["spots"]["S7"])
    start = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile + [0.0, 0.015], 0.040, REAL["yaw_deg"])
    p = sp.Picker(tile, REAL["yaw_deg"])
    p.start(start, start + GAP)
    for _ in range(300):
        c = p.step(start)               # an arm that doesn't move
        assert p.phase != "down"
        if p.phase == "gave up":
            break
    assert p.phase == "gave up" and "not going down" in p.why and c[5] == sp.NARROW


def test_past_the_wrists_roll_it_does_not_start():
    """A tile turned 35-45 degrees clockwise at S1, S2 or S4: the roll was cut short at its limit and the jaws went down crooked."""
    tile = np.array(REAL["spots"]["S2"])
    start = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile, 0.040, REAL["yaw_deg"])
    for turned, goes in ((0.0, True), (45.0, True), (-45.0, False)):
        p = sp.Picker(tile, REAL["yaw_deg"] + turned)
        assert p.start(start, start + GAP) == goes and p.ended != goes
    assert "roll" in p.why


def test_out_of_reach_it_does_not_start():
    p = sp.Picker((0.60, 0.0), 0.0)
    q = np.zeros(6)
    assert not p.start(q, q) and p.phase == "gave up"


def test_the_scan_map_puts_the_layouts_spots_where_the_arm_closes():
    R, t, _ = sp.scan_map()
    spots = {s["id"]: s["xy"] for s in json.loads(config.LAYOUTS.read_text())["even-hand14-fwd"]["spots"]}
    assert max(np.hypot(*(R @ np.array(spots[k]) + t - xy)) for k, xy in REAL["spots"].items()) < 0.001


def aimed(turned, spot="S7", scan=None):
    s = next(s for s in json.loads(config.LAYOUTS.read_text())["even-hand14-fwd"]["spots"] if s["id"] == spot)
    p = sp.ScriptedPick()
    p.aim(scan or s["xy"], s["yaw_deg"] + turned)
    return p.tile


def test_a_tile_lying_as_the_demos_did_is_aimed_at_as_before():
    """Every slot and the wall at L2 are laid so, and those picks work: the turned correction leaves them alone."""
    R, t, turn = sp.scan_map()
    layouts = json.loads(config.LAYOUTS.read_text())
    for s in [*layouts["even-hand14-fwd"]["spots"], *layouts["even-hand13-fwd"]["spots"], *layouts["wall-stations-fwd"]["spots"], *layouts["wall-alone-fwd"]["spots"]]:
        p = sp.ScriptedPick()
        p.aim(s["xy"], s["yaw_deg"], level_m=config.TILE_THICKNESS_M)
        assert np.hypot(*(p.tile[0] - (R @ np.array(s["xy"]) + t))) < 1e-5 and p.tile[1] == pytest.approx(s["yaw_deg"] + turn)


@pytest.mark.parametrize("turned", [-40, -20, 20, 40])
def test_the_jaws_sit_as_far_aside_of_a_turned_tile_as_of_a_straight_one(turned):
    """Sideways by the arm's own model, not by a sign worked out by hand: that was got wrong once (2026-12-29)."""
    from mahjong import kinematics

    def moving_jaw(xy, deg):
        z = kinematics.forward(rh.true_joints(sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), xy, 0.03, deg)))[1][:2, 2]
        return z / np.hypot(*z)
    (was, laid), (now, deg) = aimed(0), aimed(turned)
    middle = was + sp.TURNED_ASIDE_M * moving_jaw(was, laid)          # where the slide leaves the tile's own middle
    assert now + sp.TURNED_ASIDE_M * moving_jaw(now, deg) == pytest.approx(middle, abs=2e-4)


def test_the_turned_correction_moves_the_jaws_the_way_the_saved_picks_were_off():
    """Turned anticlockwise (+) tiles sat too near along the jaws (gripped near the far edge), clockwise ones too far: the jaws come back, and go on."""
    along = {t: 1000 * float((aimed(t)[0] - aimed(0)[0]) @ [np.cos(np.radians(aimed(t)[1])), np.sin(np.radians(aimed(t)[1]))]) for t in (30, -30)}
    assert along[30] == pytest.approx(-1.5, abs=0.05) and along[-30] == pytest.approx(1.5, abs=0.05)
    assert 1000 * np.hypot(*(aimed(45)[0] - aimed(0)[0])) < 2.4


def test_a_return_takes_the_turned_correction_back_out(monkeypatch, tmp_path):
    """The tile is laid as the layout has it, not as it was picked: the set-down must land where it would have without the correction."""
    from mahjong import policy
    from mahjong.return_correction import ReturnCorrection, grip_for_return
    spot, p = [0.152, -0.0108], sp.ScriptedPick()
    monkeypatch.setattr(policy, "run", lambda *a, **k: {"grasp_xy": list(np.add([0.16, -0.01], p.shift)), "takeover_step": None})
    p.aim(spot, 2.7 + 45)
    run = p.run(None, None, tmp_path)
    assert 1000 * np.hypot(*run["turned_shift_xy"]) == pytest.approx(2.3, abs=0.05)
    assert grip_for_return(run, spot) == pytest.approx([0.16, -0.01])
    assert ReturnCorrection([]).target(spot, spot, grip_for_return(run, spot)) == pytest.approx([0.16, -0.01])
    assert grip_for_return({**run, "grasp_xy": None}, spot) == spot
    assert grip_for_return({"grasp_xy": [0.1, 0.2]}, spot) == [0.1, 0.2]           # a policy's: nothing to take out
    p.aim(spot, 2.7)
    assert np.hypot(*p.run(None, None, tmp_path)["turned_shift_xy"]) < 1e-5


@pytest.mark.parametrize("jaws, mine", [([18, 18, 12, 12, 12, 11], True), ([18, 18, 13, 13, 12, 13], True), ([18, 18, 12, 12, 19, 12], False), ([18, 18, 18, 18, 18, 12], False)],
                         ids=["only lifted by hand", "taken over as it closed", "opened and closed again by hand", "closed by hand"])
def test_after_a_takeover_the_correction_goes_with_whoever_gripped(monkeypatch, tmp_path, jaws, mine):
    from mahjong import policy
    p = sp.ScriptedPick()
    np.savez(tmp_path / "act_trace.npz", state=np.array([[0, 0, 0, 0, 0, j] for j in jaws], float))
    monkeypatch.setattr(policy, "run", lambda *a, **k: {"grasp_xy": [0.16, -0.01], "takeover_step": 3})
    p.aim([0.152, -0.0108], 2.7 + 45)
    assert bool(np.hypot(*p.run(None, None, tmp_path)["turned_shift_xy"])) is mine
    np.savez(tmp_path / "act_trace.npz", state=np.array([]))          # taken over before a frame came: policy.run saves this
    monkeypatch.setattr(policy, "run", lambda *a, **k: {"grasp_xy": None, "takeover_step": 0})
    assert p.run(None, None, tmp_path)["turned_shift_xy"] == [0.0, 0.0]


def test_the_landings_report_goes_by_the_grip_the_return_aimed_from():
    """After a person's own close the event's grasp_xy is the script's: person_grasp_xy is what was carried back."""
    from mahjong.return_correction import landings
    attempt = {"type": "attempt", "attempt_dir": "001", "tile": "back", "detection_xy": [0.15, 0.0], "hover_xy": [0.16, 0.0], "grasp_xy": [0.162, 0.002], "turned_shift_xy": [0.002, 0.001]}
    after = [{"type": "return", "xy": [0.16, 0.0], "home_xy": [0.15, 0.0]}, {"type": "detections", "label": "after_return", "tiles": []}]
    assert landings([attempt, *after])[0]["grasp_xy"] == pytest.approx([0.16, 0.001])
    person = {**attempt, "person_grasp_xy": [0.17, 0.003], "turned_shift_xy": [0.0, 0.0], "takeover_step": 30}
    assert landings([person, *after])[0]["grasp_xy"] == [0.17, 0.003]


H = config.TILE_THICKNESS_M


def stacked(level_m=0.0, beside_m=0.0, up=0.046, slip=0.0):
    """(picker, commands, readings) of a draw at the wall station; slip: the jaws drop this many degrees of the lift once, near the close."""
    tile, deg = scripted.station()
    start = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile + np.array([-0.006, -0.004]), up + level_m, deg)
    p = sp.Picker(tile, deg, level_m=level_m, beside_m=beside_m)
    assert p.start(start, start + GAP)
    read, sent, reads, down = start, [], [], 0.0
    while p.phase not in ("hold", "gave up") and len(sent) < 500:
        c = p.step(read)
        read = c - GAP
        if p.phase == "ease" and not down:
            down = slip
        read[1] += down if p.phase in ("ease", "raise", "close", "check") else 0.0
        read[5] = max(c[5], 8.0)
        sent.append(c)
        reads.append(read)
    return p, np.array(sent), np.array(reads)


def closed_at(sent, reads):
    return rh.jaws(rh.true_joints(reads[int(np.flatnonzero(sent[:, 5] < config.GRIP_CLOSED_BELOW)[0])]))[1]


def test_a_top_tile_is_closed_on_a_tile_higher_and_not_low_enough_to_take_the_one_under_it():
    p, sent, reads = stacked(level_m=H)
    assert p.phase == "hold" and closed_at(sent, reads) - H == pytest.approx(sp.TOP_UP_M, abs=0.0015)
    assert min(rh.jaws(rh.true_joints(r))[1] for r in reads) - H > sp.LOW_MOST_M and p.feels == 1 and not p.raises      # one way down, no second try
    flat = stacked()[2]
    assert rh.jaws(rh.true_joints(reads[-1]))[1] == pytest.approx(rh.jaws(rh.true_joints(flat[-1]))[1], abs=0.002)        # as high over the mat as any other


def test_beside_a_stack_it_lines_up_over_the_stack_and_closes_as_low_as_ever():
    p, sent, reads = stacked(beside_m=H, up=0.036)
    assert p.phase == "hold" and closed_at(sent, reads) == pytest.approx(sp.CLOSE_UP_M, abs=0.0015)
    assert max(rh.jaws(rh.true_joints(r))[1] for r in reads[:90]) == pytest.approx(sp.OVER_M + H, abs=0.003)


def test_dropped_low_over_a_stack_it_comes_back_up_before_it_closes():
    p, sent, reads = stacked(level_m=H, slip=1.6)
    assert p.phase == "hold" and p.raises and closed_at(sent, reads) - H > sp.LOW_MOST_M


def test_too_low_over_a_stack_and_unable_to_rise_it_never_closes():
    tile, deg = scripted.station()
    start = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile, 0.046 + H, deg)
    p, read = sp.Picker(tile, deg, level_m=H), start
    p.start(start, start + GAP)
    asked = []
    low = sp.path_to(start, tile, H - 0.004, deg)
    for _ in range(500):
        c = p.step(read)
        read = np.append(low[:5], c[5]) if p.phase in ("feel", "ease", "raise") else c - GAP
        asked += [p.at_m] if p.phase == "raise" else []
        if p.ended:
            break
    assert max(asked) - min(asked) < sp.RAISE_MOST_M + 0.001            # over all its tries
    assert p.ended and "too low" in p.why and c[5] > config.GRIP_CLOSED_BELOW


def test_a_close_height_of_zero_is_not_the_default():
    assert sp.Picker([0.1, 0.1], 0.0, close_up_m=0.0, level_m=H).close_up == 0.0 and sp.Picker([0.1, 0.1], 0.0, level_m=H).close_up == sp.TOP_UP_M


def test_the_simulated_wall_stands_two_high_with_the_target_first():
    for which, level in (("top", 1), ("bottom", 0)):
        tiles, there, levels = scripted.wall(which, 3, np.random.default_rng(0))
        assert tiles.shape == (3, 14, 3) and there.all() and (levels[:, 0] == level).all() and levels[0].sum() == (4 if which == "top" else 3)
        under = [j for j in range(1, 14) if np.hypot(*(tiles[0, j, :2] - tiles[0, 0, :2])) < 0.005]
        assert len(under) == level          # the bottom's own top is drawn


def test_a_simulated_stack_can_stand_alone_at_another_station(monkeypatch):
    monkeypatch.setattr(config, "LAYOUTS", config.DATA / "layouts.json")     # the tests' copy is from before these stations
    for which, tall in (("top", 2), ("bottom", 1)):
        tiles, there, levels = scripted.wall(which, 3, np.random.default_rng(0), "F3", stacks=1)
        near = np.hypot(*(tiles[0, :, :2] - tiles[0, 0, :2]).T)
        assert there.all() and (near < 0.005).sum() == tall and levels[0].sum() == tall - 1
        nearest = min(np.hypot(*(np.array(s["base_xy"]) - tiles[0, 0, :2])) for s in spec.spots())
        assert np.sort(near)[tall] == pytest.approx(nearest, abs=0.004)             # the hand's tile beside it is there, whichever is left out


def test_the_simulated_row_can_have_a_stack_on_either_side(monkeypatch):
    monkeypatch.setattr(config, "LAYOUTS", config.DATA / "layouts.json")
    tiles, there, levels = scripted.wall("bottom", 3, np.random.default_rng(0), "F6", stacks=1, beside=["F5", "F7"])
    near = np.hypot(*(tiles[0, :, :2] - tiles[0, 0, :2]).T)
    assert there.all() and levels[0].sum() == 2 and ((near > 0.045) & (near < 0.057)).sum() >= 4


def test_a_held_tile_is_clean_only_if_the_pick_was():
    ok = {"spot": 0, "outcome": "clean", "why": None, "close_m": 0.002, "shove_m": 0.001, "turned_deg": 1.0, "neighbour_m": 0.0, "raised_m": 0.0, "push_n": 40.0, "erratic": False,
          "seconds": 5.0}
    assert scripted.verdict(ok) is None
    for change in ({"close_m": 0.0055}, {"shove_m": 0.006}, {"turned_deg": 12.0}, {"neighbour_m": 0.006}, {"raised_m": 0.015}, {"push_n": 70.0}, {"erratic": True}, {"outcome": "dropped"},
                   {"close_m": float("nan")}):
        assert scripted.verdict({**ok, **change}), change
    got = scripted.summarize([ok, {**ok, "spot": 1, "close_m": 0.007}])
    assert got["clean_pct"] == 50.0 and got["held_pct"] == 100.0 and got["worst_spot"] == ("S2", 0.0) and got["unclean"] == {"closed high": 1}


def test_run_scripted_picks_up_on_the_simulated_arm(tmp_path, monkeypatch):
    import run_scripted
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "")        # the toy arm's return lands off home: "put it back, then Enter"
    run_scripted.main(["--sim", "--trials", "1", "--layout", run_scripted.LAYOUT, "--face-down", "--spots", "S7"])
    folder, = tmp_path.glob("*_scripted")
    attempt = next(e for e in map(json.loads, (folder / "events.jsonl").read_text().splitlines()) if e["type"] == "attempt")
    assert attempt["success"] and attempt["stop_reason"] == "done" and attempt["policy"] == "scripted_pick"
    look = next(e for e in map(json.loads, (folder / "events.jsonl").read_text().splitlines()) if e["type"] == "lay_check")
    assert look["yaw_deg"] == look["layout_yaw_deg"] + look["turned_deg"]


def test_run_scripted_turns_the_jaws_with_a_turned_tile(tmp_path, monkeypatch):
    import run_scripted
    from mahjong import lay
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "")
    monkeypatch.setattr(lay, "flat", lambda frames, xy, yaw, back, *_, **k: {"yaw_deg": yaw + 12, "turned_deg": 12.0, "xy": None, "aim_xy": list(xy), "read": {}})
    aimed, aim = [], sp.ScriptedPick.aim
    monkeypatch.setattr(sp.ScriptedPick, "aim", lambda self, xy, yaw, **k: (aimed.append(yaw), aim(self, xy, yaw, **k))[1])
    for name, extra in (("looks", []), ("doesnt", ["--no-look"])):          # a folder each: a session is named by the second
        monkeypatch.setattr(config, "SESSIONS", tmp_path / name)
        run_scripted.main(["--sim", "--trials", "1", "--layout", run_scripted.LAYOUT, "--face-down", "--spots", "S7", *extra])
    assert aimed == pytest.approx([14.7, 2.7], abs=0.1)


def test_run_scripted_goes_where_the_check_has_a_tile_the_scan_missed(tmp_path, monkeypatch):
    import bench
    import run_scripted
    from types import SimpleNamespace
    from mahjong import lay
    seen, over, aimed = [], [], []
    monkeypatch.setattr(lay, "pictures", lambda _: [])
    monkeypatch.setattr(lay, "flat", lambda frames, xy, yaw, back, k, t, saved: (seen.append(saved), {"yaw_deg": yaw, "turned_deg": 0.0, "xy": [0.11, 0.05] if saved else None, "aim_xy": (0.11, 0.05) if saved else tuple(xy), "read": {"xy": [0.11, 0.05]}})[1])
    monkeypatch.setattr(bench.Bench, "hover_over", lambda self, tile, perturb, spot: over.append(tile["xy"]) or {})
    rig = object.__new__(run_scripted.ScriptedBench)
    rig.args, rig.spots = SimpleNamespace(look=True, face_down=True), []
    rig.realsense, rig.session = SimpleNamespace(intrinsics=None, T_cam_to_base=None), SimpleNamespace(event=lambda *a, **k: None)
    rig.policy = SimpleNamespace(aim=lambda xy, yaw: aimed.append(xy))
    tiles = [{"tile_name": "back", "xy": (0.10, 0.04), **missed} for missed in ({"saved_position": True}, {"wrist_seen": True}, {})]       # wrist_seen: Bench.look_at_home's
    for tile in tiles:
        rig.hover_over(tile, spot={"id": "S6", "xy": [0.10, 0.04]})
    assert seen == [True, True, False] and over == aimed == [(0.11, 0.05), (0.11, 0.05), (0.10, 0.04)]
    assert [t["xy"] for t in tiles] == over         # what the return and the log go by


def test_run_scripted_reads_the_turn_from_pictures_taken_before_the_wrist_look(monkeypatch):
    import bench
    import run_scripted
    from types import SimpleNamespace
    from mahjong import lay
    read = []
    monkeypatch.setattr(lay, "pictures", lambda _: ["now"])
    monkeypatch.setattr(lay, "flat", lambda frames, xy, yaw, *a, **k: read.append(frames) or {"yaw_deg": yaw, "turned_deg": 0.0, "xy": None, "aim_xy": xy, "read": {}})
    monkeypatch.setattr(bench.Bench, "hover_over", lambda self, tile, perturb, spot: {})
    rig = object.__new__(run_scripted.ScriptedBench)
    rig.args, rig.spots = SimpleNamespace(look=True, face_down=True), []
    rig.realsense, rig.session = SimpleNamespace(intrinsics=None, T_cam_to_base=None), SimpleNamespace(event=lambda *a, **k: None)
    rig.policy = SimpleNamespace(aim=lambda xy, yaw: None)
    assert rig.parked_pictures() == ["now"]
    for tile in ({"parked_pictures": ["before"], "wrist_seen": True}, {}):         # the arm is over the first
        rig.hover_over({"tile_name": "back", "xy": (0.10, 0.04), **tile}, spot={"id": "S6", "xy": [0.10, 0.04]})
    assert read == [["before"], ["now"]]


def test_run_scripted_looks_for_a_returned_back_the_scan_missed(monkeypatch):
    import bench
    import run_scripted
    from types import SimpleNamespace
    from mahjong import lay
    home, got, looked = [0.102, 0.053], [], []
    monkeypatch.setattr(lay, "pictures", lambda _: [])
    monkeypatch.setattr(lay, "flat", lambda frames, xy, yaw, back, k, t, saved: looked.append((xy, yaw, saved)) or {"yaw_deg": yaw, "turned_deg": 0.0, "xy": [0.105, 0.05], "read": {}})
    monkeypatch.setattr(bench.Bench, "check_landing", lambda self, held, placed, tiles, n: got.append(tiles))
    rig = object.__new__(run_scripted.ScriptedBench)
    rig.args, rig.spots = SimpleNamespace(look=True), [{"id": "S6", "xy": [0.0996, 0.0378], "yaw_deg": 2.7}]
    rig.realsense, rig.session = SimpleNamespace(intrinsics=None, T_cam_to_base=None), SimpleNamespace(event=lambda *a, **k: None)
    beside, there = {"tile_name": "7C", "xy": (0.099, 0.097)}, {"tile_name": "back", "xy": (0.10, 0.05)}
    rig.check_landing({"home_xy": home, "tile_name": "back", "spot": "S6"}, {}, [beside], 1)
    assert looked == [(home, 2.7, True)] and got[0][0] == beside and got[0][1]["tile_name"] == "back" and got[0][1]["xy"] == (0.105, 0.05)
    rig.check_landing({"home_xy": home, "tile_name": "back", "spot": "S6"}, {}, [beside, there], 1)
    rig.check_landing({"home_xy": home, "tile_name": "8D", "spot": "S6"}, {}, [beside], 1)
    assert len(looked) == 1 and got[1:] == [[beside, there], [beside]]


def test_run_scripted_leaves_a_tile_turned_too_far(tmp_path, monkeypatch):
    import run_scripted
    from mahjong import lay
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "")
    monkeypatch.setattr(lay, "flat", lambda frames, xy, yaw, back, *_, **k: {"yaw_deg": yaw, "turned_deg": 0.0, "xy": None, "read": {"why": "it's turned", "past": True}})
    run_scripted.main(["--sim", "--trials", "1", "--layout", run_scripted.LAYOUT, "--face-down", "--spots", "S7"])
    folder, = tmp_path.glob("*_scripted")
    events = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    assert any(e["type"] == "attempt_skipped" and e["reason"] == "turned_too_far" for e in events) and not any(e["type"] == "attempt" for e in events)


def test_run_scripted_wants_the_forward_layout_on_the_arm():
    import run_scripted
    with pytest.raises(SystemExit):
        run_scripted.parse_args(["--layout", "even-hand14", "--face-down"])
    assert run_scripted.parse_args(["--layout", run_scripted.LAYOUT, "--face-down", "--spots", "S6,S7,S8,S10", "--trials", "2"]).trials == 2


def test_run_scripted_refuses_the_twin(tmp_path, capsys):
    import run_scripted
    (tmp_path / "twin.json").write_text("{}")
    with pytest.raises(SystemExit):
        run_scripted.parse_args(["--sim", "--face-down", "--twin", str(tmp_path / "twin.json"), "--layout", run_scripted.LAYOUT])
    assert "a map of their own" in capsys.readouterr().err


# the four pickups that never closed at all 14 spots (sessions/20261227_092329_scripted): where the scan saw the tile, the reading, the command
NEVER_CLOSED = {
    "S3": ((0.1453, 0.0913), (-37.1, 21.54, 31.78, 43.87, -125.49, 26.55), (-36.6, 20.7, 29.84, 43.08, -126.53, 26.07)),
    "S13": ((0.1617, -0.1655), (39.12, 34.2, 6.37, 59.16, -50.95, 26.55), (39.7, 33.48, 4.46, 58.5, -50.26, 26.21)),
    "S13 again": ((0.1625, -0.1658), (39.12, 34.55, 5.76, 59.25, -51.12, 26.48), (39.61, 33.92, 3.85, 58.68, -50.35, 26.21)),
    "S14": ((0.1087, -0.1682), (51.43, 19.69, 27.74, 51.16, -38.63, 26.48), (51.91, 18.96, 26.81, 50.69, -38.07, 26.27)),
}
UP, DOWN = np.array([0.1, -0.35, 0.2, 1.5, 1.7]), np.array([-0.95, -4.05, -1.9, -0.9, -0.9])       # the arm's command less its reading, each way


def sticking(spot, seed, mat, start=None):
    """(picker, commands, readings) with joints that hang back, catch and need more to start again, as the arm's did in its first 36 picks
    (sessions/20261227_003026_scripted, 20261227_092329_scripted), over a mat the jaws can't read under. start: (tile, degrees, reading, command)."""
    rng = np.random.default_rng(seed)
    up = lambda q: rh.jaws(rh.true_joints(q))[1]  # noqa: E731
    lean, band = (UP + DOWN) / 2 + rng.uniform(-0.5, 0.5, 5), (UP - DOWN) / 2 * rng.uniform(0.8, 1.2, 5)
    stick = np.array(spec.STICK_DEG[:5]) * rng.uniform(0.3, 1.5, 5)
    if start is None:
        tile, deg = np.array(REAL["spots"][spot]), REAL["yaw_deg"]
        read = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile + rng.uniform(-0.008, 0.008, 2), 0.040, deg)
        first = read.copy()
        first[:5] += lean + 0.8 * band * [1, -1, 1, -1, 1]
    else:
        tile, deg, read, first = start
    p = sp.Picker(tile, deg, aside_m=0.0)
    assert p.start(read, first)
    late, going, sent, reads = [first] * 3, np.zeros(5, dtype=bool), [], []
    while p.phase not in ("hold", "gave up") and len(sent) < 500:
        reads.append(read)
        sent.append(p.step(read.copy()))
        late = late[1:] + [sent[-1]]
        gap = late[0][:5] - lean - read[:5]
        over = np.abs(gap) - band
        going = (over > stick) | (going & (over > 0.1 * stick))
        new = read.copy()
        new[:5] += np.where(going, np.sign(gap) * np.clip(0.7 * over, 0, 4), 0)
        new[5] = max(sent[-1][5], 8.0)
        if up(new) < mat:                   # as far as the mat, then nothing goes lower
            share = next((s for s in np.linspace(1, 0, 40) if up(read + s * (new - read)) >= mat), 0.0) if up(read) > mat else float(up(new) >= up(read))
            new[:5], going = (read + share * (new - read))[:5], np.zeros(5, dtype=bool)
        read = new
    return p, np.array(sent), np.array(reads)


@pytest.mark.parametrize("mat", [0.002, 0.0045])
def test_sticking_joints_neither_stop_it_in_mid_air_nor_carry_it_off_the_tile(mat):
    """On the arm it once stopped on nothing up to 14 mm up, and closed 7 mm off at S7."""
    runs = [sticking(spot, seed, mat) for spot in ("S1", "S4", "S7", "S9", "S14") for seed in range(4)]
    assert sum(p.phase == "hold" for p, _, _ in runs) >= 19
    for p, sent, reads in runs:
        assert all(s < mat + 0.003 for s in p.stops)
        if p.phase == "hold":
            shut = int(np.flatnonzero(sent[:, 5] < 15)[0])
            assert np.hypot(*(rh.jaws(rh.true_joints(reads[shut]))[0] - p.tile)) < 0.0075
        assert np.abs(p.push).max() < 0.2           # what it took on the way down is off again by the top


@pytest.mark.parametrize("name", NEVER_CLOSED)
def test_the_arms_pickups_that_never_closed_now_close(name):
    """It took a lift joint still crossing its dead travel (3.7 deg) for contact 33-48 mm up, or ran out of depth 6 mm up, or never ended."""
    (seen, read, command), (R, t, turn) = NEVER_CLOSED[name], sp.scan_map()
    yaw = next(x for x in json.loads(config.LAYOUTS.read_text())["even-hand14-fwd"]["spots"] if x["id"] == name.split()[0]).get("yaw_deg") or 0.0
    for seed in range(6):
        p, sent, reads = sticking(None, seed, 0.0015, (R @ np.array(seen) + t, yaw + turn, np.array(read), np.array(command)))
        assert p.phase == "hold" and not p.stops, (seed, p.why, p.stops)
        shut = int(np.flatnonzero(sent[:, 5] < 15)[0])
        centre, up = rh.jaws(rh.true_joints(reads[shut]))
        assert up < 0.0045 and np.hypot(*(centre - p.tile)) < 0.006


@pytest.mark.parametrize("stuck_at", [0.005, 0.012, 0.030])
def test_the_second_push_goes_no_further_than_the_first(stuck_at):
    """From 30 mm it went 13 mm further, for the jaws to drop if the joint came free."""
    tile = np.array(REAL["spots"]["S7"])
    read = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile + 0.004, 0.040, REAL["yaw_deg"])
    p, asked = sp.Picker(tile, REAL["yaw_deg"], aside_m=0.0), {}
    assert p.start(read, read + GAP)
    for _ in range(500):
        c = p.step(read)
        if p.phase in ("down", "feel") and p.lowest is not None:
            asked.setdefault(len(p.stops), []).append(p._asked_up())
        if p.phase in ("hold", "gave up"):
            break
        read = np.append((c - GAP if rh.jaws(rh.true_joints(c - GAP))[1] >= stuck_at else read)[:5], max(c[5], 8.0))
    assert len(asked) > 1 and min(asked[1]) > min(asked[0]) - 0.0025


@pytest.mark.parametrize("edge", [sp.AIR_M, sp.MAT_MOST_M])
def test_creeping_over_a_height_boundary_does_not_shorten_the_push(edge):
    p = sp.Picker((0.2, 0.0), 0.0)
    heights = iter([edge + 0.0001] + [edge - 0.0001] * 40)
    p.phase, p.lowest, p.falling, p.begun = "feel", edge + 0.0001, True, True
    p.most, p.lowest_at, asked = p._most(edge + 0.0001), 0.0, 0.0
    p._height, p._asked_up = lambda _: next(heights), lambda: asked
    while not p._on_something(None):
        asked -= 0.001
    assert -asked == pytest.approx(p._most(edge + 0.0001), abs=0.0011)


@pytest.mark.parametrize("stuck_at", [0.005, 0.012, 0.030])
def test_whatever_stops_it_it_ends(stuck_at):
    """S13's second try sat at 3.8 mm from 7 s to the 16 s cap."""
    p, sent, _ = sticking("S13", 0, stuck_at)
    assert p.phase in ("hold", "gave up") and len(sent) < 11 * config.FPS and p.ended == (p.phase == "gave up")


@pytest.mark.parametrize("top", [0.012, 0.015, 0.022])
def test_on_a_tiles_top_it_does_not_lean_harder_than_it_has_to(top):
    """The push on lagging joints counts toward how far under the contact the command may go (the first draft went 12 mm under)."""
    tile = np.array(REAL["spots"]["S7"])
    read = sp.path_to(np.array([0, 0, 0, 0, 0, 26.8]), tile + 0.004, 0.040, REAL["yaw_deg"])
    p, under = sp.Picker(tile, REAL["yaw_deg"], aside_m=0.0), []
    assert p.start(read, read + GAP)
    while p.phase not in ("hold", "gave up") and len(under) < 500:
        c = p.step(read)
        up = rh.jaws(rh.true_joints(c - GAP))[1]
        read = np.append((c - GAP if up >= top else read)[:5], c[5])
        under.append(top - up)
    assert p.phase == "gave up" and max(under) < 0.0085 and sum(u > 0.004 for u in under) < 35


# --- every script that picks can use it ---

def events_in(folder):
    return [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]


def bench_run(monkeypatch, tmp_path, argv, tiles=None, main=None):
    """bench.main on the simulated arm, its mat laid as `tiles` ({name: (xy, yaw_deg)}); (the session's folder, its events)."""
    import bench
    from mahjong import sim
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "")
    if tiles:
        connect = sim.connect

        def laid(**k):
            devices = connect(**k)
            devices["realsense"].tiles = [{"tile_name": name, "xy": list(xy), "yaw_deg": yaw, **({"back_up_m": 0.0} if name == config.BACK else {})} for name, xy, yaw in tiles]
            return devices
        monkeypatch.setattr(sim, "connect", laid)
    (main or bench.main)(["--sim", *argv])
    folder, = tmp_path.iterdir()
    return folder, events_in(folder)


def test_the_bench_runs_the_script_as_a_policy_beside_another(monkeypatch, tmp_path):
    folder, events = bench_run(monkeypatch, tmp_path, ["--policy", "scripted_pick,sim", "--layout", "even-hand14-fwd", "--face-down", "--spots", "S7", "--trials", "2"])
    got = [(e["policy"], e["success"]) for e in events if e["type"] == "attempt"]
    assert got == [("scripted_pick", True), ("sim", True), ("sim", True), ("scripted_pick", True)]
    assert folder.name.endswith("_scripted")            # no counted bench result
    assert (folder / "hover_corrections.jsonl").exists() or not any(e["type"] == "attempt" and e["grasp_xy"] for e in events)


def test_with_no_layout_it_picks_tiles_wherever_they_lie(monkeypatch, tmp_path):
    aimed, aim = [], sp.ScriptedPick.aim
    monkeypatch.setattr(sp.ScriptedPick, "aim", lambda self, xy, yaw, **k: (aimed.append((tuple(xy), yaw)), aim(self, xy, yaw, **k))[1])
    laid = [(config.BACK, (0.125, 0.065), 0.0), (config.BACK, (0.128, -0.045), 60.0), (config.BACK, (0.13, -0.14), -35.0)]
    _, events = bench_run(monkeypatch, tmp_path, ["--policy", "scripted_pick", "--face-down", "--trials", "1"], laid)
    found, = [e["spots"] for e in events if e["type"] == "spots_found"]
    assert [s["id"] for s in found] == ["T1", "T2", "T3"]
    assert [round(yaw) for _, yaw in aimed] == pytest.approx([0, 60, -35], abs=4)
    assert [(e["spot"], e["success"]) for e in events if e["type"] == "attempt"] == [("T1", True), ("T2", True), ("T3", True)]


def test_a_tile_moved_between_trials_is_a_new_spot_and_the_rest_keep_theirs(monkeypatch, tmp_path):
    import bench
    import run_scripted
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    b = run_scripted.make_bench(bench.parse_args(["--sim", "--policy", "scripted_pick"]))
    assert b.find_spots()
    before = {s["tile"]: s["id"] for s in b.spots}
    next(t for t in b.realsense.tiles if t["tile_name"] == "3B")["xy"] = [0.11, 0.07]
    assert b.find_spots()
    after = {s["tile"]: s["id"] for s in b.spots}
    assert after["3B"] == "T4" and {k: v for k, v in after.items() if k != "3B"} == {k: v for k, v in before.items() if k != "3B"}
    b.close()


def test_tiles_too_close_or_unread_are_left_alone_and_said(monkeypatch, tmp_path):
    laid = [(config.BACK, (0.125, 0.065), 0.0), (config.BACK, (0.125, 0.0365), 0.0), (config.BACK, (0.13, -0.14), 0.0)]
    from mahjong import lay
    real = lay.any_turn
    monkeypatch.setattr(lay, "any_turn", lambda frames, xy, *a, **k: real(frames, xy, *a, **k) if xy[1] > -0.1 else
                        {"yaw_deg": 0.0, "turned_deg": 0.0, "xy": None, "read": {"why": "it could lie either of two ways", "past": True}})
    monkeypatch.setattr("mahjong.return_place.jaw_room", lambda xy, yaw, others: (-0.005, 0) if any(abs(o[0][1] - xy[1]) < 0.04 for o in others) else (1.0, 0))
    _, events = bench_run(monkeypatch, tmp_path, ["--policy", "scripted_pick", "--face-down", "--trials", "1"], laid)
    assert [e["reason"] for e in events if e["type"] == "attempt_skipped"] == ["no_room_for_jaws", "no_room_for_jaws", "turn_unread"]
    assert not any(e["type"] == "attempt" for e in events)


def test_a_layout_not_measured_and_the_twin_are_refused_and_no_layout_is_not(tmp_path):
    import bench
    for argv in (["--layout", "even-hand14"], ["--sim", "--face-down", "--twin", str(tmp_path)]):
        with pytest.raises(SystemExit):
            bench.parse_args(["--policy", "scripted_pick", *argv])
    assert bench.parse_args(["--policy", "scripted_pick", "--face-down", "--trials", "1", "--unattended"]).layout is None
    with pytest.raises(SystemExit):         # a policy still needs its spots
        bench.parse_args(["--face-down"])


def test_the_area_the_map_was_measured_in(monkeypatch):
    import run_scripted
    assert run_scripted.outside_m([0.125, 0.0]) == 0 and run_scripted.outside_m([0.125, -0.20]) == pytest.approx(0.035, abs=0.003)


def test_play_picks_with_it(monkeypatch, tmp_path):
    import play
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "")
    player = play.Player(play.parse_args(["--sim", "--policy", "scripted_pick", "--no-view"]), ask=lambda *_: "")
    try:
        slot = player.slots[4]["id"]
        assert player.bench.policy.id == "scripted_pick" and player.bench.samples_path.parent == player.session.dir
        assert player.bench.pickup(ask=False, spot=player.spot(slot))
    finally:
        player.close()
    with pytest.raises(SystemExit):
        play.parse_args(["--layout", "even-hand13", "--policy", "scripted_pick"])


def test_record_says_the_script_learns_nothing():
    import record
    with pytest.raises(SystemExit, match="learns nothing"):
        record.main(["--dataset", "Yewy/x", "--policy", "scripted_pick"])


def test_a_pickup_voided_with_no_layout_runs_again(monkeypatch, tmp_path):
    from mahjong import hardware
    runs, run_it = [], sp.ScriptedPick.run

    def torn_once(self, *a, **k):
        runs.append(1)
        if len(runs) == 1:          # it stopped short of the tile
            return {"steps": 40, "duration_s": 1.3, "stop_reason": "camera", "camera_problem": "torn", "torn_frames": 5, "aborted": False, "held_at_s": None, "slipped": False,
                    "stall_warning": False, "descended": False, "floored_steps": 0, "grasp_step": None, "grasp_xy": None, "grasp_clearance_m": None, "marks_s": []}
        return run_it(self, *a, **k)
    monkeypatch.setattr(sp.ScriptedPick, "run", torn_once)
    monkeypatch.setattr(hardware, "reopen_wrist_camera", lambda camera, **_: camera)
    _, events = bench_run(monkeypatch, tmp_path, ["--policy", "scripted_pick", "--face-down", "--trials", "1"], [(config.BACK, (0.125, 0.065), 20.0)])
    assert [e["type"] for e in events if e["type"].startswith("attempt")] == ["attempt_void", "attempt"] and len(runs) == 2


def test_the_report_reads_a_session_with_no_layout(monkeypatch, tmp_path, capsys):
    import session_report
    folder, _ = bench_run(monkeypatch, tmp_path, ["--policy", "scripted_pick", "--face-down", "--trials", "1"])
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["session_report.py", str(folder)])
    session_report.main()
    assert "T1" in capsys.readouterr().out


def free_bench(monkeypatch, tmp_path, tiles):
    import bench
    import run_scripted
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "s")
    b = run_scripted.make_bench(bench.parse_args(["--sim", "--policy", "scripted_pick", "--face-down"]))
    b.realsense.tiles = [{"tile_name": config.BACK, "xy": list(xy), "yaw_deg": yaw, "back_up_m": 0.0} for xy, yaw in tiles]
    return b


def test_a_tile_that_landed_off_its_spot_is_not_its_own_neighbour(monkeypatch, tmp_path):
    b = free_bench(monkeypatch, tmp_path, [((0.125, 0.0), 0.0)])
    try:
        assert b.find_spots()
        b.realsense.tiles[0]["xy"] = [0.125, 0.014]
        tile, = b.scan("choose")
        assert b.no_room(tile, 0.0) is None
        b.realsense.tiles.append({"tile_name": config.BACK, "xy": [0.125, 0.036], "yaw_deg": 0.0, "back_up_m": 0.0})        # one put there since the spots were found
        tile = min(b.scan("choose"), key=lambda t: t["xy"][1])
        assert b.no_room(tile, 0.0)
    finally:
        b.close()


def test_a_tile_set_back_straight_is_no_longer_taken_for_turned(monkeypatch, tmp_path):
    b = free_bench(monkeypatch, tmp_path, [((0.125, -0.05), 60.0)])
    try:
        assert b.find_spots() and b.spots[0]["yaw_deg"] == pytest.approx(60, abs=4)
        b.batch = True
        assert b.pickup(ask=False, spot=b.spots[0])
        b.return_tile()
        assert b.held is None and abs(b.spots[0]["yaw_deg"]) <= 15
    finally:
        b.close()


def test_a_name_one_scan_misread_is_looked_for_again(monkeypatch, tmp_path):
    import run_scripted
    find, looks = run_scripted.Scripted.find_spots, []

    def misread_once(self):
        found = find(self)
        looks.append(1)
        if len(looks) == 1:
            for spot in self.spots:
                spot["tile"] = "6D"
        return found
    monkeypatch.setattr(run_scripted.Scripted, "find_spots", misread_once)
    _, events = bench_run(monkeypatch, tmp_path, ["--policy", "scripted_pick", "--trials", "1", "--tile", "8D"])
    assert [e["tile"] for e in events if e["type"] == "attempt"] == ["8D"] and len(looks) == 2


def test_a_neighbour_the_last_scan_missed_still_counts(monkeypatch, tmp_path):
    b = free_bench(monkeypatch, tmp_path, [((0.125, 0.0), 0.0), ((0.125, 0.022), 0.0)])
    try:
        assert b.find_spots() and len(b.spots) == 2
        b.realsense.hidden_at = [[[0.125, 0.022], 5]]
        tile, = b.scan("choose")
        assert b.no_room(tile, 0.0)["id"] == "T1"
    finally:
        b.close()


@pytest.mark.parametrize("argv, answer, runs", [([], "q", False), ([], "g", True), (["--unattended"], None, True)])
def test_run_scripted_asks_about_a_camera_that_moved_before_anything_runs(tmp_path, monkeypatch, argv, answer, runs):
    import bench
    import run_scripted
    from mahjong import drift_guard
    ran, asked = [], []
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda text="": asked.append(text) or answer)
    monkeypatch.setattr(drift_guard, "camera_ok", lambda arm, table, ask, *a, **k: "quit" if ask("moved?") == "q" else "asked")
    monkeypatch.setattr(bench.Bench, "trials", lambda self, *a: ran.append(a))
    args = ["--sim", "--trials", "1", "--tile", "8D", *argv]
    if runs:
        run_scripted.main(args)
    else:
        with pytest.raises(SystemExit):
            run_scripted.main(args)
    assert bool(ran) is runs and ("moved?" in asked) is (answer is not None)


def test_run_scripted_closes_the_bench_on_ctrl_c_at_the_camera_question(tmp_path, monkeypatch):
    import run_scripted
    from mahjong import drift_guard
    monkeypatch.setattr(config, "SESSIONS", tmp_path)

    def interrupted(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(drift_guard, "camera_ok", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_scripted.main(["--sim", "--trials", "1", "--tile", "8D"])
    folder, = tmp_path.glob("*_scripted")
    assert "session_end" in (folder / "events.jsonl").read_text()


@pytest.mark.parametrize("name, argv", [("bench", ["--face-down", "--trials", "1"]), ("play", ["--no-view"]), ("crude_run", ["--hand", "1C,2C,3C,5C,5C,7C,7C,9C,9C,1B,1B,2C,3C", "--turns", "1"]), ("base_cam_collect", ["--tiles", "5C"])])
def test_wherever_the_script_picks_a_camera_that_moved_stops_it_first(tmp_path, monkeypatch, name, argv):
    import importlib

    from mahjong import base_cam_collect, drift_guard, privacy
    script = importlib.import_module(name)
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "")
    monkeypatch.setattr(privacy, "require", lambda: None)
    monkeypatch.setattr(base_cam_collect, "read_poses", lambda *a: ["base_view_1"])
    monkeypatch.setattr(drift_guard, "camera_ok", lambda *a, **k: "quit")
    picks = []
    monkeypatch.setattr(sp.ScriptedPick, "run", lambda *a, **k: picks.append(1))
    argv = ["--sim", "--policy", "scripted_pick", *argv]
    if name in ("bench", "play"):
        with pytest.raises(SystemExit, match="camera has moved"):
            script.main(argv)
    else:
        script.main(argv, ask=lambda *_: "")
    assert not picks and any(e["type"] == "session_end" for e in events_in(next(tmp_path.iterdir())))


def stays_at_its_hover(monkeypatch):
    start = sp.Picker.start

    def refuse(self, *a):
        start(self, *a)
        del self.points
        self.phase, self.why = "gave up", "out of reach"
        return False
    monkeypatch.setattr(sp.Picker, "start", refuse)


def test_a_pick_that_never_left_its_hover_is_no_attempt_and_is_reported(monkeypatch, tmp_path, capsys):
    """`20261230_103114_scripted`: 4 of 6 attempts were the script staying at its hover, each counted as a miss."""
    import session_report
    stays_at_its_hover(monkeypatch)
    folder, events = bench_run(monkeypatch, tmp_path, ["--policy", "scripted_pick,sim", "--layout", "even-hand14-fwd", "--face-down", "--spots", "S7,S8", "--trials", "1"])
    assert [e["policy"] for e in events if e["type"] == "attempt"] == []
    assert [(e["reason"], e["why"], e["spot"]) for e in events if e["type"] == "attempt_skipped"] == [("refused", "out of reach", "S7"), ("refused", "out of reach", "S8")]
    done, = [e for e in events if e["type"] == "trials_done"]
    assert done["results"] == [] and done["skipped_spots"] == ["S7", "S8"]
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["session_report.py", str(folder)])
    session_report.main()
    assert "not attempted: 2 pick(s) where the script stayed at its hover (out of reach)" in capsys.readouterr().out


def test_a_pick_a_person_took_over_is_an_attempt_whatever_the_script_said():
    assert sp.refused_by({"refused": "out of reach"}) and not sp.refused_by({"refused": "out of reach", "takeover_step": 3}) and not sp.refused_by({})


def test_a_refused_pick_is_nobodys_rescue_and_keeps_the_keys_pressed_during_it(monkeypatch, tmp_path):
    import bench
    import run_scripted
    from mahjong import interventions
    from mahjong.scorecard import policy_rows
    stays_at_its_hover(monkeypatch)
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    b = run_scripted.make_bench(bench.parse_args(["--sim", "--policy", "sim,scripted_pick", "--layout", "even-hand14-fwd", "--face-down", "--spots", "S7", "--trials", "1"]))
    run_ = sp.ScriptedPick.run
    monkeypatch.setattr(sp.ScriptedPick, "run", lambda self, *a, **k: (b.keys.press("b"), run_(self, *a, **k))[1])
    try:
        b.trials(1)
        refused = b.last_attempt
    finally:
        b.close()
    events = events_in(b.session.dir)
    skip, = [e for e in events if e["type"] == "attempt_skipped"]
    assert skip["attempt_dir"] == refused
    pressed, = [e for e in events if e["type"] == "keys"]
    assert pressed["attempt_dir"] == refused and any(e["type"] == "detections" and e.get("attempt_dir") == refused for e in events)
    found = interventions.derive(events)
    assert {(i["kind"], i["attempt_dir"]) for i in found} == {("refused", refused), ("collided", refused)}
    assert policy_rows(events, found)["sim"]["steps"] == 0


def test_a_mark_pressed_over_a_refused_tile_is_kept(monkeypatch, tmp_path):
    import bench
    import run_scripted
    stays_at_its_hover(monkeypatch)
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    b = run_scripted.make_bench(bench.parse_args(["--sim", "--policy", "scripted_pick", "--layout", "even-hand14-fwd", "--face-down", "--spots", "S7", "--trials", "1"]))
    b.mark, run_ = threading.Event(), sp.ScriptedPick.run
    monkeypatch.setattr(sp.ScriptedPick, "run", lambda self, *a, **k: (b.mark.set(), run_(self, *a, **k))[1])
    try:
        b.trials(1)
    finally:
        b.close()
    marked, = [e for e in events_in(b.session.dir) if e["type"] == "intervention"]
    assert (marked["kind"], marked["attempt_dir"]) == ("unspecified", b.last_attempt)
