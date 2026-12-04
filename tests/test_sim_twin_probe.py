"""sim_twin/probe.py: the image swaps, the planned move, the frame warp and the closed loop, with a fake policy (no GPU)."""
import numpy as np
import pytest

from mahjong import config
from sim_twin import probe, wrist_camera


def striped(h=120, w=160, period=20):
    """Vertical stripes, as the mat's run down the wrist frame."""
    x = np.arange(w)
    row = np.where((x // (period // 2)) % 2 == 0, 200, 40).astype(np.uint8)
    return np.repeat(np.repeat(row[None, :, None], h, 0), 3, 2)


def test_the_mat_under_a_tile_is_filled_down_its_columns():
    frame = striped()
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[40:80, 30:90] = 1
    tiled = frame.copy()
    tiled[mask > 0] = (0, 255, 0)
    assert np.array_equal(probe.fill_columns(tiled, mask), frame)


def test_a_slid_mat_keeps_the_tiles_and_moves_the_stripes():
    frame = striped()
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[40:80, 30:90] = 1
    frame[mask > 0] = (0, 255, 0)
    out = probe.slide(frame, mask, 10)
    assert np.array_equal(out[mask > 0], frame[mask > 0])
    assert np.array_equal(out[:, 20:30], frame[:, 10:20])      # half a period: the stripes moved
    assert not np.array_equal(out[:, 20:30], frame[:, 20:30])


def test_a_plain_surface_keeps_the_tiles_and_has_one_colour():
    frame = striped()
    mask = np.zeros(frame.shape[:2], np.uint8)
    mask[40:80, 30:90] = 1
    out = probe.plain(frame, mask, (25, 25, 25))
    assert np.array_equal(out[mask > 0], frame[mask > 0])
    assert out[mask == 0].std() < 3 and abs(float(out[mask == 0].mean()) - 25) < 5


def test_a_chunk_that_stays_put_plans_no_move():
    anchor = np.array([0.0, -30.0, 40.0, 70.0, -90.0, 20.0])
    chunk = np.zeros((100, 6))
    plan = probe.planned(chunk, anchor)
    assert plan == pytest.approx({"pan": 0.0, "roll": 0.0, "dx_mm": 0.0, "dy_mm": 0.0})
    chunk[:, probe.PAN] = 2.0
    plan = probe.planned(chunk, anchor)
    assert plan["pan"] == 2.0 and abs(plan["dy_mm"]) > 1.0     # turning the pan moves the jaws sideways


def test_spots_are_compared_with_their_own_spot():
    real = [{"spot": "S1", "pan": 1.0, "roll": 0, "dx_mm": 0, "dy_mm": 20}, {"spot": "S14", "pan": 0, "roll": 0,
                                                                            "dx_mm": 0, "dy_mm": -10}]
    twin = [{"spot": "S1", "pan": 1.5, "roll": 0, "dx_mm": 0, "dy_mm": 22}] * 2      # no S14, S1 twice
    gap, n = probe.against(twin, real)
    assert n == 1 and gap["dy_mm"] == pytest.approx(2.0) and gap["pan"] == pytest.approx(0.5)
    assert probe.against(twin, [{"spot": "S9", "pan": 0, "roll": 0, "dx_mm": 0, "dy_mm": 0}]) == (None, 0)


@pytest.fixture
def warp_setup():
    model = wrist_camera.load("bench_frames_2026_12_04")
    q0 = dict(zip(config.JOINTS, [0.0, -25.0, 45.0, 70.0, -90.0, 20.0], strict=True))
    rng = np.random.default_rng(0)
    frame = (rng.uniform(0, 255, (48, 64, 3))).astype(np.uint8)
    frame = np.kron(frame, np.ones((10, 10, 1), np.uint8))          # 480x640 of 10 px blocks
    return model, q0, frame


def test_the_warp_at_the_first_pose_is_the_first_frame(warp_setup):
    model, q0, frame = warp_setup
    warp = probe.FrameWarp(frame, q0, model, (-0.0625, -0.125, -0.014))
    same = warp.at(q0)
    assert np.abs(same.astype(int) - frame.astype(int))[20:-20, 20:-20].mean() < 3
    turned = warp.at({**q0, "shoulder_pan": q0["shoulder_pan"] + 2.0})
    assert np.abs(turned.astype(int) - frame.astype(int)).mean() > 20


def test_the_warp_keeps_the_jaws(warp_setup):
    model, q0, frame = warp_setup
    keep = np.zeros(frame.shape[:2], np.uint8)
    keep[400:, :200] = 1
    out = probe.FrameWarp(frame, q0, model, (-0.0625, -0.125, -0.014), keep=keep).at({**q0, "shoulder_pan": 3.0})
    assert np.array_equal(out[keep > 0], frame[keep > 0])


class StillPolicy:
    """Always asks for the anchor: what the arm model alone does."""

    def __init__(self):
        self.frames = []

    def reset(self):
        self.frames = []

    def step(self, frame, state_delta):
        self.frames.append(frame)
        return np.zeros(6, np.float32)


def test_the_arm_models_follow_at_once_or_late(warp_setup):
    model, q0, frame = warp_setup
    anchor = np.array([q0[j] for j in config.JOINTS])
    sag = np.zeros(6)
    sag[config.JOINTS.index("elbow_flex")] = 3.0
    warp = probe.FrameWarp(frame, q0, model, (-0.0625, -0.125, -0.014))
    policy = StillPolicy()
    follow = probe.closed_loop(policy, warp, anchor, anchor, "follow", sag, steps=20)
    elbow = config.JOINTS.index("elbow_flex")
    assert follow[1, elbow] == pytest.approx(0.9) and follow[-1, elbow] == pytest.approx(3.0, abs=0.01)
    assert np.allclose(follow[:, probe.PAN], 0.0)
    assert len(policy.frames) == 20 and policy.frames[0] is frame
    late = probe.closed_loop(policy, warp, anchor, anchor, "lag6", sag, steps=20)
    assert np.allclose(late[:probe.LAG_STEPS + 1], 0.0) and late[-1, elbow] > 2.5
    with pytest.raises(ValueError):
        probe.arm_step("stiff", anchor, [anchor], 0, sag)


def test_render_jobs_take_each_spots_first_start_and_every_tile_and_the_frames_come_back(tmp_path):
    import json

    import cv2
    sdir = tmp_path / "twin"
    spots = ("S2", "S10", "S2")
    for k in range(len(spots)):
        d = sdir / f"00{k}"
        d.mkdir(parents=True)
        np.savez(d / "act_trace.npz", state=np.full((3, 6), float(k), np.float32))
    events = [{"type": "attempt", "policy": probe.POLICY, "spot": s, "attempt_dir": f"00{k}"} for k, s in enumerate(spots)]
    (sdir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (sdir / "twin_layout.json").write_text(json.dumps({"spots": [{"true_xy": [0.2, 0.01], "yaw_deg": 3.0}]}))
    jobs = probe.render_jobs(tmp_path, tmp_path / "out", twin="twin")
    assert [j["name"] for j in jobs] == ["S2", "S10"] and jobs[0]["q"]["shoulder_pan"] == 0.0
    assert jobs[1]["q"]["gripper"] == 1.0 and jobs[0]["tiles"] == [[0.2, 0.01, 3.0]]
    assert (tmp_path / "out" / "twin_layout.json").exists()
    cv2.imwrite(str(tmp_path / "out" / "S2_sim.png"), np.full((48, 64, 3), 7, np.uint8))
    assert (probe.twin_frame("S2", None, tmp_path / "out") == 7).all()
    with pytest.raises(FileNotFoundError):
        probe.twin_frame("S10", None, tmp_path / "out")
