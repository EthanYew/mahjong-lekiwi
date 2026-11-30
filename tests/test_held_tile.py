"""The held-tile grip measure (mahjong/held_tile.py) and scripts/grip_report.py, without the segmentation weights: a stub
outlines the tile, so these check the far edge, the band, the owner's marks and the report."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import grip_report                                  # noqa: E402
from mahjong import held_tile                       # noqa: E402
from mahjong.session import read_jsonl              # noqa: E402

BAND = {"low_px": 242, "high_px": 264}


def outline(top, protrusion_top=None):
    """A held tile's outline: tile-wide from `top` down, maybe with something narrower sticking out above it."""
    mask = np.zeros(held_tile.FRAME, np.uint8)
    mask[top:430, 270:430] = 1
    if protrusion_top is not None:
        mask[protrusion_top:top, 320:400] = 1
    return mask


def test_a_segmenter_the_band_was_not_set_with_is_refused(tmp_path, monkeypatch):
    class Stub:
        weights = tmp_path / "other.pt"

        def __call__(self, frame):
            return None

    Stub.weights.write_bytes(b"other weights")
    with pytest.raises(SystemExit, match="grip band"):
        held_tile.band_segmenter(Stub())
    monkeypatch.setattr(held_tile, "settings", lambda: {"segmenter_sha256": held_tile.weights_sha(Stub.weights)})
    stub = Stub()
    assert held_tile.band_segmenter(stub) is stub


def test_the_far_edge_is_where_the_outline_gets_tile_wide():
    assert held_tile.far_edge_of_mask(outline(250)) == pytest.approx(250, abs=2)
    # the camera board behind the tile, which the segmenter sometimes takes in: narrower than a tile
    assert held_tile.far_edge_of_mask(outline(290, protrusion_top=240)) == pytest.approx(290, abs=2)
    assert held_tile.far_edge_of_mask(np.zeros(held_tile.FRAME, np.uint8)) is None
    narrow = np.zeros(held_tile.FRAME, np.uint8)
    narrow[200:420, 320:400] = 1
    assert held_tile.far_edge_of_mask(narrow) is None


def test_a_frame_of_another_size_is_refused():
    with pytest.raises(ValueError, match="640x480"):
        held_tile.far_edge(np.zeros((224, 224, 3), np.uint8), lambda f: outline(250))
    assert held_tile.far_edge(np.zeros((*held_tile.FRAME, 3), np.uint8), lambda f: None) is None


@pytest.mark.parametrize("edge,grip", [(241, "low"), (242, "fine"), (264, "fine"), (265, "high"), (None, None)])
def test_the_band_includes_its_ends(edge, grip):
    assert held_tile.judge(edge, band=BAND) == grip


def test_face_up_has_no_band():
    with pytest.raises(ValueError, match="face-up"):
        held_tile.judge(250, side="up", band=BAND)


def test_an_attempt_counts_its_first_mark_and_shallow_is_not_a_fault():
    row = {"session": "s", "attempt_dir": "a", "side": "down", "edge": 250, "repeat": False}
    rows = [{**row, "sheet": 3, "card": "01", "marks": ["fine"]},
            {**row, "sheet": 1, "card": "07", "marks": ["shallow"]},
            {**row, "sheet": 1, "card": "09", "marks": ["high"], "repeat": True},
            {**row, "attempt_dir": "b", "sheet": 1, "card": "02", "marks": ["unsure"]}]
    assert [r["marks"] for r in held_tile.marked_attempts(rows)] == [["shallow"]]
    assert held_tile.agreement(rows, BAND) == {"bad": 0, "bad_passed": 0, "good": 1, "good_rejected": 0}


@pytest.mark.parametrize("marks,bench,counts", [
    (["high"], [], set()),                      # the bench saw nothing wrong: the bench wins
    (["low"], ["high"], {"high"}),              # ...or saw the other fault
    (["high", "shallow"], ["high"], {"high"}),
    (["fine"], ["low"], set()),                 # a blind mark that said neither stands
    (["shallow"], ["high"], set()),
    (["high"], None, {"high"}),                 # a demo: no bench keys to override with
])
def test_the_bench_overrides_a_blind_low_or_high(marks, bench, counts):
    assert held_tile.grip_marks({"marks": marks, "bench": bench}) == counts


def test_the_marks_still_say_what_the_band_was_decided_on():
    """data/grip_reward.json quotes these numbers: new marks or a new band change them, and the evidence with them."""
    rows = read_jsonl(held_tile.LABELS)
    assert len({(r["sheet"], r["card"]) for r in rows}) == len(rows)
    assert {m for r in rows for m in r["marks"]} <= {"fine", "low", "high", "shallow", "unsure"}
    reward = held_tile.settings()
    a = held_tile.agreement(rows, reward["face_down"])
    assert f"{a['bad_passed']} of {a['bad']} low or high grips" in reward["evidence"]
    assert f"{a['good_rejected']} of {a['good']} other grips" in reward["evidence"]


def test_the_report_runs_on_the_marks(capsys):
    grip_report.main([])
    out = capsys.readouterr().out
    assert "inside the band" in out and "shallow isn't scored" in out


def bench_session(folder, attempts):
    """A bench session folder with one short wrist.mp4 per attempt: (attempt_dir, spot, tile, success)."""
    events = [{"type": "session_start", "kind": "bench"}]
    for name, spot, tile, success in attempts:
        (folder / name).mkdir(parents=True)
        video = cv2.VideoWriter(str(folder / name / "wrist.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
        for _ in range(3):
            video.write(np.zeros((480, 640, 3), np.uint8))
        video.release()
        events.append({"type": "attempt", "attempt_dir": name, "spot": spot, "tile": tile, "success": success,
                       "policy": "p"})
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return folder


def test_a_session_is_measured_by_spot_and_face_up_is_left_alone(tmp_path, capsys):
    folder = bench_session(tmp_path / "s", [("001", "S1", "back", True), ("002", "S10", "back", False),
                                            ("003", "S2", "7B", True)])
    rows = grip_report.session_report(folder, lambda frame: outline(300))
    assert [(r["spot"], r["grip"]) for r in rows] == [("S1", "high"), ("S10", None), ("S2", None)]
    out = capsys.readouterr().out
    assert "1 face-up pickups not judged" in out and "not picked" in out


def test_a_folder_without_a_log_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="events.jsonl"):
        grip_report.main([str(tmp_path)], segment=lambda frame: None)
