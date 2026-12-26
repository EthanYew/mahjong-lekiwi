"""The scripted pick (mahjong/scripted_pick.py): one order, one close, never open again; and the bench around it on the simulated arm."""
import json
import sys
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


def test_out_of_reach_it_does_not_start():
    p = sp.Picker((0.60, 0.0), 0.0)
    q = np.zeros(6)
    assert not p.start(q, q) and p.phase == "gave up"


def test_the_scan_map_puts_the_layouts_spots_where_the_arm_closes():
    R, t, _ = sp.scan_map()
    spots = {s["id"]: s["xy"] for s in json.loads(config.LAYOUTS.read_text())["even-hand14-fwd"]["spots"]}
    assert max(np.hypot(*(R @ np.array(spots[k]) + t - xy)) for k, xy in REAL["spots"].items()) < 0.001


def test_a_held_tile_is_clean_only_if_the_pick_was():
    ok = {"spot": 0, "outcome": "clean", "why": None, "close_m": 0.002, "shove_m": 0.001, "turned_deg": 1.0, "neighbour_m": 0.0, "push_n": 40.0, "erratic": False,
          "seconds": 5.0}
    assert scripted.verdict(ok) is None
    for change in ({"close_m": 0.0055}, {"shove_m": 0.006}, {"turned_deg": 12.0}, {"neighbour_m": 0.006}, {"push_n": 70.0}, {"erratic": True}, {"outcome": "dropped"},
                   {"close_m": float("nan")}):
        assert scripted.verdict({**ok, **change}), change
    got = scripted.summarize([ok, {**ok, "spot": 1, "close_m": 0.007}])
    assert got["clean_pct"] == 50.0 and got["held_pct"] == 100.0 and got["worst_spot"] == ("S2", 0.0) and got["unclean"] == {"closed high": 1}


def test_run_scripted_picks_up_on_the_simulated_arm(tmp_path, monkeypatch):
    import run_scripted
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: "")        # the toy arm's return lands off home: "put it back, then Enter"
    run_scripted.main(["--sim", "--trials", "1", "--tile", "8D"])
    folder, = tmp_path.glob("*_scripted")
    attempt = next(e for e in map(json.loads, (folder / "events.jsonl").read_text().splitlines()) if e["type"] == "attempt")
    assert attempt["success"] and attempt["stop_reason"] == "done" and attempt["policy"] == "scripted_pick"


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
