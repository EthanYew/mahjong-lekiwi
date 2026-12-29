"""The wrist look the scripted pick only logs (mahjong/wrist_shadow.py): it reads a tile's place and turn between the jaws, and never gets in the arm's way."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mahjong import config, kinematics, scripted_pick as sp, wrist_shadow as ws  # noqa: E402
from sim_twin import spec  # noqa: E402
from sim_twin.rl import real_hovers as rh  # noqa: E402

REAL = json.loads(spec.REAL_HOVERS.read_text())
GREEN = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[38, 130, 90]]]), cv2.COLOR_HSV2BGR)[0, 0])


def hover(up=0.030, spot="S7"):
    return sp.path_to(np.array([0, 0, 0, 0, 0, 18.5]), np.array(REAL["spots"][spot]), up, REAL["yaw_deg"])


def picture(reading, along_mm=0.0, across_mm=0.0, crooked_deg=0.0):
    """What the fitted camera sees of a back lying this far from where held picks had it, and turned this much anticlockwise of the jaws."""
    true = rh.true_joints(reading)
    (K, dist, T), (p, R), jaws = ws.camera(), kinematics.forward(true), rh.jaws(true)[0]
    across = R[:2, 2] / np.hypot(*R[:2, 2])
    along = np.array([-across[1], across[0]])
    tip = R @ T[:3, :3] @ np.array([0, -1.0, 0])        # up the picture is further out
    along = along if along @ tip[:2] > 0 else -along
    middle = jaws + (along * (ws.USUAL_MM[0] + along_mm) + across * (ws.USUAL_MM[1] + across_mm)) / 1000
    a = np.radians(crooked_deg)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    out, side = turn @ along, turn @ across
    long, short = (v / 2 for v in config.TILE_FACE_M)
    z0, sx, sy = spec.touched_mat_plane(source="contact")
    corners = []
    for i, k in ((1, -1), (1, 1), (-1, 1), (-1, -1)):
        xy = middle + i * long * out + k * short * side
        world = np.array([*xy, z0 + sx * xy[0] + sy * xy[1] + ws.TOP_M])
        seen = (R @ T[:3, :3]).T @ (world - p - R @ T[:3, 3])
        corners.append(cv2.projectPoints(seen.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, dist)[0].ravel())
    frame = np.full((480, 640, 3), 200, np.uint8)
    return cv2.fillPoly(frame, [np.round(corners).astype(np.int32)], GREEN)


@pytest.mark.parametrize("lies", [(0, 0, 0), (4, 0, 0), (-4, 0, 0), (0, 5, 0), (0, -5, 0), (0, 0, 15), (0, 0, -15), (3, -6, 12)])
def test_it_reads_how_a_tile_lies_between_the_jaws(lies):
    q = hover()
    seen = ws.measure(picture(q, *lies), q)
    assert (seen["along_mm"], seen["across_mm"]) == pytest.approx(lies[:2], abs=2.5) and seen["crooked_deg"] == pytest.approx(lies[2], abs=3)


@pytest.mark.parametrize("lies, act", [((0, 0, 0), "nothing"), ((0, 0, 15), "turn"), ((0, -8, 0), "shift"), ((5, -6, -18), "turn and shift")])
def test_what_it_would_have_done(lies, act):
    q = hover()
    assert ws.would(ws.measure(picture(q, *lies), q)) == act


def test_no_back_or_only_a_stripe_of_its_green_is_not_read():
    q, bare = hover(), np.full((480, 640, 3), 200, np.uint8)
    stripe = cv2.line(bare.copy(), (300, 0), (420, 479), GREEN, 40)
    for frame in (bare, stripe):
        seen = ws.measure(frame, q)
        assert "why" in seen and ws.would(seen) == "can't tell"


def saved(folder, lies=(0, 0, 15), shut=True):
    """A pickup's files: 6 frames going down from 42 mm; the tile lies `lies` in the last one 28 mm or more up, straight in the rest."""
    folder.mkdir(parents=True, exist_ok=True)
    states = np.array([hover(u) for u in (0.042, 0.036, 0.030, 0.024, 0.016, 0.010)])
    actions = states.copy()
    actions[-1, 5] = 0.0 if shut else 18.5
    np.savez(folder / "act_trace.npz", state=states, action=actions)
    video = cv2.VideoWriter(str(folder / "wrist.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), config.FPS, (640, 480))
    for i, q in enumerate(states):
        video.write(picture(q, *(lies if i == 2 else (0, 0, 0))))
    video.release()
    return folder


def test_it_looks_at_the_last_frame_before_the_descent(tmp_path):
    seen = ws.look(saved(tmp_path / "001"))
    assert (seen["row"], seen["would"]) == (2, "turn") and seen["up_mm"] == pytest.approx(30, abs=1)


def test_a_tile_in_a_stack_is_not_read(tmp_path):
    assert ws.log(saved(tmp_path / "001"), level_m=config.TILE_THICKNESS_M)["would"] == "can't tell"


def test_a_log_that_goes_wrong_is_written_down_not_raised(tmp_path):
    (tmp_path / "001").mkdir()          # no trace, no video
    seen = ws.log(tmp_path / "001", level_m=0.0)
    assert seen["why"].startswith("failed: FileNotFoundError") and json.loads((tmp_path / "001" / ws.NAME).read_text())["would"] == "can't tell"
    ws.log(tmp_path / "gone")           # nowhere to write it either


def session(tmp_path):
    folder = tmp_path / "20261229_120000_scripted"
    events = [{"type": "session_start"}]
    for name, lies, ok, kind in (("001_a", (0, 0, 15), False, None), ("002_b", (0, 0, 0), True, "grip_high")):
        saved(folder / name, lies)
        events += [{"type": "lay_check", "turned_deg": 12.0 if ok else 0.0},
                   {"type": "attempt", "policy": sp.ScriptedPick.id, "attempt_dir": name, "spot": "S7", "success": ok}]
        if kind:
            events.append({"type": "keys", "attempt_dir": name, "during": "pickup", "presses": [{"kind": kind}]})
    events.append({"type": "attempt", "policy": "pickup_mat_cl_v20", "attempt_dir": "003_c", "success": True})
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return folder


def test_the_report_puts_each_look_beside_how_the_pick_went(tmp_path, capsys):
    import wrist_shadow
    folder = session(tmp_path)
    before = sorted(p.name for p in folder.rglob("*"))
    wrist_shadow.main([str(folder)])
    said = capsys.readouterr().out
    assert [(r["spot"], r["held"], r["mark"], r["would"], r["turned_deg"]) for r in ws.picks(folder)] == [("S7", False, "", "turn", 0.0), ("S7", True, "high", "nothing", 12.0)]
    assert "would have acted    1: 1 missed" in said and "nothing to do       1: 0 missed, 1 marked high" in said
    assert sorted(p.name for p in folder.rglob("*")) == before      # it writes nothing


def test_the_report_keeps_what_was_logged_unless_asked_again(tmp_path):
    folder = session(tmp_path)
    (folder / "001_a" / ws.NAME).write_text(json.dumps({"why": "logged", "would": "can't tell", "turned_aside_mm": 3.0}))
    assert ws.picks(folder)[0]["why"] == "logged"
    again = ws.picks(folder, again=True)[0]
    assert again["would"] == "turn" and again["turned_aside_mm"] == 3.0


def test_the_script_logs_its_look_after_each_pick_and_returns_the_run(monkeypatch, tmp_path):
    from mahjong import policy
    order = []
    monkeypatch.setattr(policy, "run", lambda *a, **k: order.append("run") or {"stop_reason": "done"})
    monkeypatch.setattr(ws, "log", lambda folder, **said: order.append((folder, said)) or {"would": "turn", "crooked_deg": 15.0, "along_mm": 0.0, "across_mm": 0.0})
    p = sp.ScriptedPick()
    p.aim([0.152, -0.0108], 2.7 + 20)
    assert p.run(None, None, tmp_path) == {"stop_reason": "done"}
    folder, said = order[1]
    assert order[0] == "run" and folder == tmp_path and set(said) <= set(ws.SAID)
    assert said["aimed_deg"] == pytest.approx(p.tile[1], abs=0.1) and said["turned_aside_mm"] == 1000 * sp.TURNED_ASIDE_M
