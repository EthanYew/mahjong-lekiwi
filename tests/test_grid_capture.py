"""grid_capture.py (the arm photographs a checkerboard from the wrist at spread-out poses) and mahjong/wrist_grid.py, with fakes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mahjong import config, wrist_grid
from mahjong.session import read_events


def board_image(squares=(10, 7), px=40, margin=60):
    """A checkerboard of `squares` squares, drawn on white."""
    h, w = squares[1] * px + 2 * margin, squares[0] * px + 2 * margin
    image = np.full((h, w, 3), 255, np.uint8)
    for r in range(squares[1]):
        for c in range(squares[0]):
            if (r + c) % 2 == 0:
                image[margin + r * px: margin + (r + 1) * px, margin + c * px: margin + (c + 1) * px] = 0
    return image


def test_the_board_is_found_whole_and_not_when_cut_off():
    image = board_image()
    corners = wrist_grid.find_grid(image)
    assert corners is not None and corners.shape == (54, 2)
    assert wrist_grid.find_grid(image[:, : image.shape[1] // 2]) is None      # half the board is no board


def test_the_poses_spread_over_every_height_and_roll_and_the_disc():
    import grid_capture
    poses = grid_capture.plan_poses(24, 0.03, [0.06, 0.08, 0.10, 0.12], 25.0)
    assert len(poses) == 24 and poses[0] == (0.0, 0.0, 0.06, 0.0)
    pairs = {(round(c, 3), round(r)) for _, _, c, r in poses[1:]}
    assert len(pairs) == 12                                                   # each of 4 heights meets each of 3 rolls
    offsets = np.array([(dx, dy) for dx, dy, _, _ in poses])
    assert np.hypot(*offsets.T).max() <= 0.03 + 1e-9
    assert offsets[:, 0].min() < -0.01 and offsets[:, 0].max() > 0.01 and offsets[:, 1].min() < -0.01 and offsets[:, 1].max() > 0.01


def test_sim_run_saves_a_pose_event_each_and_ends_at_rest(tmp_path, monkeypatch, capsys):
    import grid_capture
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    out = grid_capture.main(["--sim", "--poses", "6", "--frames", "1"])
    events = read_events(out)
    assert next(e for e in events if e["type"] == "grid_located")["source"] == "sim"
    poses = [e for e in events if e["type"] == "grid_pose"]
    assert len(poses) == 6
    assert all(set(e["measured"]) == set(config.JOINTS) for e in poses if "skipped" not in e)
    assert all(p.suffix == ".jpg" for p in (out / "frames_partial").iterdir())     # the sim's blank view never shows a board
    assert "fewer than 15" in capsys.readouterr().out
    assert any(e["type"] == "grid_capture_done" for e in events)


def test_a_malformed_board_position_stops_before_the_arm_moves(tmp_path, monkeypatch):
    import grid_capture
    import pytest
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    with pytest.raises((ValueError, IndexError)):
        grid_capture.main(["--sim", "--grid-xy", "0.17"])
    assert not list(tmp_path.iterdir())


def test_a_hover_lower_than_the_policies_is_refused_before_the_arm_moves(tmp_path, monkeypatch):
    import grid_capture
    import pytest
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    for value in ("10,20", "-5", "60,0"):
        with pytest.raises(SystemExit):
            grid_capture.main(["--sim", "--clearances-mm", value])
    assert not list(tmp_path.iterdir())


def test_an_unreachable_board_is_reported_as_skipped_not_as_not_seen(tmp_path, monkeypatch, capsys):
    import grid_capture
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    out = grid_capture.main(["--sim", "--poses", "3", "--grid-xy", "0.9,0.9"])
    assert all(e.get("skipped") for e in read_events(out) if e["type"] == "grid_pose")
    printed = capsys.readouterr().out
    assert "3 out of reach" in printed and "Frames in" not in printed


def test_every_station_skipped_says_so_and_not_zero_of_zero_poses(tmp_path, monkeypatch, capsys):
    """Found in review: it printed "0 of 0 poses saw the whole board ... raise --poses"."""
    import grid_capture
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr(grid_capture, "place_board", lambda *args: None)
    grid_capture.main(["--sim", "--stations", "2", "--poses", "3"])
    printed = capsys.readouterr().out
    assert printed.count("Skipping this station.") == 2
    assert "No station found the whole board" in printed and "0 of 0" not in printed


def test_bench_poses_hover_as_the_default_policy_does_at_each_station(tmp_path, monkeypatch):
    import grid_capture
    from mahjong import policy
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    out = grid_capture.main(["--sim", "--bench-poses", "--stations", "3", "--poses", "4", "--frames", "1"])
    events = read_events(out)
    located = [e for e in events if e["type"] == "grid_located"]
    assert [tuple(e["centre_xy"]) for e in located] == [xy for _, xy in grid_capture.STATIONS]
    poses = [e for e in events if e["type"] == "grid_pose"]
    assert [e["n"] for e in poses] == list(range(1, 13))                   # numbered on across stations: no file overwritten
    reached = [e for e in poses if "skipped" not in e]
    assert reached, "every bench pose out of reach"
    hover = {**config.DEFAULT_HOVER, **policy.spec()[1].get("hover", {})}
    assert all(e["gripper"] == hover["gripper"] for e in reached)
    assert all(e["roll_offset_deg"] == 0 for e in reached)
    assert {round(e["target_clearance_m"], 3) for e in poses} == {0.04, 0.05}
    assert {e["station"] for e in poses} == {name for name, _ in grid_capture.STATIONS}


def test_stations_with_a_fixed_board_position_are_refused(tmp_path, monkeypatch):
    import grid_capture
    import pytest
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    with pytest.raises(SystemExit):
        grid_capture.main(["--sim", "--stations", "2", "--grid-xy", "0.17,0.0"])
    assert not list(tmp_path.iterdir())


def test_bench_poses_hover_beyond_the_board_where_the_wrist_camera_looks(tmp_path, monkeypatch):
    import grid_capture
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    out = grid_capture.main(["--sim", "--bench-poses", "--poses", "6", "--frames", "1"])
    first = next(e for e in read_events(out) if e["type"] == "grid_pose")      # the first pose is the disc's centre
    assert first["hover_xy"] == [grid_capture.SIM_GRID_XY[0] + grid_capture.BENCH_LEAD_M, grid_capture.SIM_GRID_XY[1]]


def test_a_board_seen_far_from_its_station_is_asked_for_again(monkeypatch):
    """2026-12-03: the RealSense saw the board at station 1's place after the person had moved it to station 2's."""
    import grid_capture
    stations = grid_capture.STATIONS[:2]
    seen = iter([stations[1][1], (0.174, 0.115), stations[1][1]])
    monkeypatch.setattr(grid_capture, "locate_grid", lambda realsense, session, args, station=None: next(seen))
    events, prompts = [], []
    session = type("FakeSession", (), {"event": lambda self, kind, **fields: events.append(kind)})()
    args = grid_capture.parse_args(["--stations", "2"])
    assert grid_capture.place_board(None, session, args, 1, stations, prompts.append) == stations[1][1]   # right first time
    assert grid_capture.place_board(None, session, args, 1, stations, prompts.append) == stations[1][1]   # wrong, then right
    assert len(prompts) == 3 and prompts[-1].startswith("Move the board")
    assert events == ["station_off"]


def test_each_station_prompt_drops_keys_typed_ahead_with_the_shared_helper(monkeypatch):
    """2026-12-03: an Enter typed during station 2's poses answered station 3's prompt. The flush is
    perception.drain_stdin, the one every other prompt uses, not a copy of it."""
    import grid_capture
    from mahjong import perception
    stations = grid_capture.STATIONS[:2]
    monkeypatch.setattr(grid_capture, "locate_grid", lambda realsense, session, args, station=None: stations[1][1])
    order = []
    monkeypatch.setattr(perception, "drain_stdin", lambda: order.append("drained"))
    session = type("FakeSession", (), {"event": lambda self, kind, **fields: None})()
    args = grid_capture.parse_args(["--stations", "2"])
    grid_capture.place_board(None, session, args, 1, stations, lambda prompt: order.append("asked"))
    assert order == ["drained", "asked"]
