"""mahjong/isaac_twin.py and sim_twin/twin.py: the repo's half of step 5 (the Isaac half, scene.py --serve, needs Isaac Lab).
A fake server stands in for it: joints that read their command plus a sag, tiles the jaws take when they shut low over one."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from mahjong import config, isaac_twin, kinematics
from mahjong.session import read_events
from sim_twin import twin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

SPOTS = [{"id": "L", "xy": [0.21, 0.02]}, {"id": "R", "xy": [0.160, -0.165]}]
SAG = {"shoulder_lift": 0.9, "elbow_flex": 2.9}
HELD_READING = 8.1


class FakeTwin:
    """scene.py --serve's requests, answered in memory: the client's send()/recv() pair."""

    def __init__(self, tiles_xy):
        self.start = [list(xy) for xy in tiles_xy]
        self.requests, self.restored = [], []
        self.reset()

    def reset(self):
        self.goal = dict(config.REST_POSE)
        self.tiles = [{"xy": list(xy), "yaw_deg": 0.0, "above_rest_m": 0.0} for xy in self.start]
        self.held = None

    def present(self):
        q = {j: v + SAG.get(j, 0.0) for j, v in self.goal.items()}
        if self.held is not None:
            q["gripper"] = max(q["gripper"], HELD_READING)
        return q

    def send(self, message):
        op, arg = message
        self.requests.append(op)
        if op == "reset":
            self.reset()
            self.reply = True
        elif op == "read":
            self.reply = {"goal": dict(self.goal), "present": self.present()}
        elif op == "send":
            was = self.goal["gripper"]
            self.goal = dict(arg)
            q = self.present()
            tool = kinematics.tool_point(q)
            if self.held is None and was >= 5 > self.goal["gripper"] and kinematics.tip_clearance(q) < 0.012:
                near = min(range(len(self.tiles)), key=lambda i: math.dist(self.tiles[i]["xy"], tool[:2]))
                # 25mm: the sag leaves the scripted policy's jaws ~18mm short in x (the real arm falls short too)
                if math.dist(self.tiles[near]["xy"], tool[:2]) < 0.025:
                    self.held = near
            if self.held is not None and self.goal["gripper"] > HELD_READING + 4:      # a return opens 6 past it
                self.tiles[self.held].update(xy=[float(v) for v in tool[:2]], above_rest_m=0.0)
                self.held = None
            if self.held is not None:
                self.tiles[self.held].update(xy=[float(v) for v in tool[:2]], above_rest_m=float(kinematics.tip_clearance(q)))
            self.reply = True
        elif op in ("step", "mark"):
            self.reply = True
        elif op == "render":
            self.reply = np.zeros((480, 640, 3), np.uint8)
        elif op == "tiles":
            self.reply = [dict(t) for t in self.tiles]
        elif op == "restore":
            assert self.held is None and isaac_twin.at_rest(self.goal)
            for i in arg:
                self.tiles[i] = {"xy": list(self.start[i]), "yaw_deg": 0.0, "above_rest_m": 0.0}
            self.restored.append(list(arg))
            self.reply = True
        else:
            self.reply = {"error": f"unknown request {op!r}"}

    def recv(self):
        return self.reply

    def close(self):
        pass


def write_layout(path):
    path.write_text(json.dumps({
        "session": "ref", "policy": "p", "table_plane": [config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y],
        "arm_offsets_deg": {}, "gripper_shift_pct": 0.0, "sag_deg": SAG,
        "realsense_to_sim": {"R": [[1.0, 0.0], [0.0, 1.0]], "t": [0.0, 0.0], "dz": 0.0},
        "spots": [{"id": s["id"], "true_xy": s["xy"], "yaw_deg": 0.0} for s in SPOTS]}))
    return path


def twin_bench(tmp_path, monkeypatch, argv=()):
    import bench
    from mahjong import layout, sim
    from mahjong.hover_correction import HoverCorrection
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    monkeypatch.setattr(config, "LAYOUTS", tmp_path / "layouts.json")
    layout.save("down", SPOTS)
    fake = FakeTwin([s["xy"] for s in SPOTS])
    client = isaac_twin.TwinClient(connection=fake)
    monkeypatch.setattr(isaac_twin, "TwinClient", lambda: client)
    monkeypatch.setattr(HoverCorrection, "load", classmethod(lambda cls, *a, **k: HoverCorrection([])))
    # the real policy needs the GPU: a scripted one that descends, shuts the jaws and lifts, through the same arm
    monkeypatch.setattr(bench.Bench, "load_policies", lambda self, ids: [sim.SimPolicy(policy_id=i or "p") for i in ids])
    argv = ["--sim", "--twin", str(write_layout(tmp_path / "twin.json")), "--layout", "down", "--face-down", *argv]
    return bench.Bench(bench.parse_args(argv)), fake


def test_the_bench_runs_on_the_twin_and_logs_its_ground_truth(tmp_path, monkeypatch):
    b, fake = twin_bench(tmp_path, monkeypatch, ["--trials", "1", "--unattended"])
    try:
        b.arm.rest()
        b.trials(1)
        # the arm reads its command plus the sag, as the real one does
        assert b.arm.measured()["elbow_flex"] - b.arm.commanded()["elbow_flex"] == pytest.approx(SAG["elbow_flex"])
        ok, frame = b.camera.read()
        assert ok and frame.shape == (480, 640, 3) and fake.requests[-1] == "render"
    finally:
        b.close()
    events = read_events(b.session.dir)
    attempts = [e for e in events if e["type"] == "attempt"]
    assert [a["spot"] for a in attempts] == ["L", "R"] and all(a["success"] for a in attempts)
    assert [e["session"] for e in events if e["type"] == "twin"] == ["ref"]
    assert next(e for e in events if e["type"] == "session_start")["sim"] is True       # a twin run never counts
    for a, index in zip(attempts, (0, 1), strict=True):
        truth = json.loads((b.session.dir / a["attempt_dir"] / "twin_truth.json").read_text())
        assert truth["target"] == index and truth["lifted_mm"] > 30 and truth["bumped"] == []
    assert {"reset", "step", "tiles"} <= set(fake.requests)


def test_a_tile_knocked_off_its_spot_is_put_back_at_rest_before_the_next_pickup(tmp_path, monkeypatch):
    b, fake = twin_bench(tmp_path, monkeypatch, ["--trials", "1", "--unattended"])
    try:
        b.arm.rest()
        fake.tiles[1].update(xy=[SPOTS[1]["xy"][0], SPOTS[1]["xy"][1] + 0.02])    # knocked 20 mm
        b.trials(1)
    finally:
        b.close()
    assert fake.restored[0] == [1]                  # before L's pickup; then L's own return, which lands short here
    attempts = [e for e in read_events(b.session.dir) if e["type"] == "attempt"]
    assert [a["spot"] for a in attempts] == ["L", "R"] and all(a["success"] for a in attempts)
    put_back = [json.loads((b.session.dir / a["attempt_dir"] / "twin_truth.json").read_text())["put_back"]
                for a in attempts]
    assert put_back == [[1], [0]]


def test_only_the_scan_before_a_pickup_puts_tiles_back_and_a_stacked_one_too():
    fake = FakeTwin([s["xy"] for s in SPOTS])
    layout = {"realsense_to_sim": {"R": [[1.0, 0.0], [0.0, 1.0]], "t": [0.0, 0.0]},
              "spots": [{"id": s["id"], "true_xy": s["xy"], "yaw_deg": 0.0} for s in SPOTS]}
    client = isaac_twin.TwinClient(connection=fake)
    mat = isaac_twin.TwinPerception(client, layout)
    mat.robot = isaac_twin.IsaacRobot(client, mat=mat)
    fake.tiles[1].update(xy=list(SPOTS[0]["xy"]), above_rest_m=0.020)        # one tile lying on the other
    mat.detect_tiles()                                  # an after-return scan sees the mat as the arm left it
    assert fake.restored == []
    mat.before_pickup()
    mat.detect_tiles()
    assert fake.restored == [[1]] and len(mat.tiles) == 2


def test_a_person_puts_back_tiles_moved_turned_or_not_flat_but_not_one_turned_half_round():
    layout = {"spots": [{"true_xy": [0.2, 0.0], "yaw_deg": 10.0}] * 5}
    tiles = [{"xy": [0.2, 0.004], "yaw_deg": 14.0, "above_rest_m": 0.001},      # within every limit
             {"xy": [0.2, 0.006], "yaw_deg": 10.0, "above_rest_m": 0.0},        # moved 6 mm
             {"xy": [0.2, 0.0], "yaw_deg": 16.0, "above_rest_m": 0.0},          # turned 6 degrees
             {"xy": [0.2, 0.0], "yaw_deg": 10.0, "above_rest_m": 0.003},        # tipped
             {"xy": [0.2, 0.0], "yaw_deg": -170.0, "above_rest_m": 0.0}]        # half round: a back looks the same
    assert isaac_twin.off_their_spots(tiles, layout) == [1, 2, 3]
    assert isaac_twin.at_rest(config.REST_POSE) and isaac_twin.at_rest({**config.RAISED_REST, "gripper": 50.0})
    assert not isaac_twin.at_rest({**config.REST_POSE, "shoulder_pan": config.REST_POSE["shoulder_pan"] + 5})


def test_a_neighbour_that_rose_counts_as_bumped():
    before = [{"xy": [0.2, 0.0], "yaw_deg": 0.0, "above_rest_m": 0.0}, {"xy": [0.2, 0.05], "yaw_deg": 0.0, "above_rest_m": 0.0}]
    after = [dict(before[0]), {**before[1], "above_rest_m": 0.004}]
    truth = isaac_twin.judge_truth(before, after, hover_xy=[0.2, 0.0])
    assert truth["neighbours"][0]["rose_mm"] == 4.0 and truth["bumped"] == [1]
    after[1]["above_rest_m"] = 0.002
    assert isaac_twin.judge_truth(before, after, hover_xy=[0.2, 0.0])["bumped"] == []


def test_twin_needs_sim_and_face_down(tmp_path):
    import bench
    with pytest.raises(SystemExit):
        bench.parse_args(["--twin", "x.json", "--layout", "down", "--face-down"])
    with pytest.raises(SystemExit):
        bench.parse_args(["--sim", "--twin", "x.json", "--layout", "down"])


def test_the_mat_reports_a_tile_where_the_realsense_would_see_it():
    a = math.radians(2.0)
    layout = {"realsense_to_sim": {"R": [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], "t": [0.05, 0.01], "dz": 0.0},
              "spots": [{"id": "S1", "true_xy": [0.25, 0.10], "yaw_deg": 0.0}]}
    seen = isaac_twin.TwinPerception(None, layout).seen_at([0.25, 0.10])
    R, t = np.array(layout["realsense_to_sim"]["R"]), np.array(layout["realsense_to_sim"]["t"])
    assert np.allclose(R @ seen + t, [0.25, 0.10])


def test_a_neighbour_counts_as_bumped_past_5mm_or_5_degrees():
    before = [{"xy": [0.2, 0.0], "yaw_deg": 0.0, "above_rest_m": 0.0}, {"xy": [0.2, 0.05], "yaw_deg": 0.0, "above_rest_m": 0.0},
              {"xy": [0.2, -0.05], "yaw_deg": 179.0, "above_rest_m": 0.0}]
    after = [{"xy": [0.2, 0.0], "yaw_deg": 0.0, "above_rest_m": 0.09}, {"xy": [0.2, 0.054], "yaw_deg": 0.0, "above_rest_m": 0.0},
             {"xy": [0.2, -0.05], "yaw_deg": -178.0, "above_rest_m": 0.0}]
    truth = isaac_twin.judge_truth(before, after)
    assert truth["target"] == 0 and truth["lifted_mm"] == 90.0 and truth["bumped"] == []     # 4mm, and 3 degrees across ±180
    after[1]["xy"] = [0.2, 0.056]
    assert isaac_twin.judge_truth(before, after)["bumped"] == [1]


def test_spearman_ignores_a_constant_offset_and_ranks_ties_together():
    real = [8.0, 12.0, 10.0, 15.0, 9.0]
    assert twin.spearman([r + 5 for r in real], real) == pytest.approx(1.0)
    assert twin.spearman([-r for r in real], real) == pytest.approx(-1.0)
    assert list(twin.ranks([3.0, 1.0, 3.0])) == [2.5, 1.0, 2.5]
    c = twin.compare({"S1": 13.0, "S2": 17.0, "S3": 15.0}, {"S1": 8.0, "S2": 12.0, "S3": 10.0, "S4": 9.0})
    assert c["spots"] == 3 and c["offset_mm"] == pytest.approx(5.0) and c["mean_abs_after_mm"] == pytest.approx(0.0)


def test_the_clean_rates_range_is_wilsons():
    lo, hi = twin.wilson(23, 28)
    assert lo == pytest.approx(0.64, abs=0.01) and hi == pytest.approx(0.92, abs=0.01)
    assert twin.wilson(0, 0) == (0.0, 1.0)


def test_the_sag_is_the_nearest_spots_and_falls_back_to_one_number():
    near = kinematics.hover_command(0.19, 0.01, 0.045, 20.0)[0]          # an S8-like hover
    far = kinematics.hover_command(0.23, 0.01, 0.045, 20.0)[0]
    spots = [{"spot": "S7", "xy": [0.23, 0.01], "shoulder_lift": 0.5, "elbow_flex": 3.0},
             {"spot": "S8", "xy": [0.19, 0.01], "shoulder_lift": 0.2, "elbow_flex": 0.0}]
    layout = {"sag_by_spot": spots, "sag_deg": {"shoulder_lift": 0.9, "elbow_flex": 2.9}}
    at_near, at_far = isaac_twin.sag_at(near, layout), isaac_twin.sag_at(far, layout)
    assert at_near["elbow_flex"] < 0.5 < 2.5 < at_far["elbow_flex"]
    assert isaac_twin.sag_at(near, {"sag_deg": {"elbow_flex": 2.9}}) == {"elbow_flex": 2.9}


def test_the_sag_is_the_reading_past_the_command_a_step_later():
    action = np.zeros((4, 6))
    state = np.zeros((4, 6))
    state[1:, 1], state[1:, 2] = 1.0, 3.0
    assert twin.sag([{"state": state, "action": action}]) == {"shoulder_lift": 1.0, "elbow_flex": 3.0}


def test_jaws_minus_tile_at_the_close_reads_each_attempts_close_against_its_tile(tmp_path):
    from sim_twin import replay
    q = kinematics.hover_command(0.22, 0.02, 0.01, 20.0)[0]
    row = [q[j] for j in config.JOINTS]
    centre = [0.0, 0.0, -0.1]
    jaws = replay.grip_point(replay._q(row), centre)[:2]
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "act_trace.npz", state=np.array([row] * 5, dtype=np.float32))
    layout = {"spots": [{"true_xy": [float(jaws[0]) - 0.002, float(jaws[1]) - 0.010]}],
              "realsense_to_sim": {"R": [[1.0, 0.0], [0.0, 1.0]], "t": [0.001, 0.0]}}
    attempts = [{"spot": "S1", "attempt_dir": "a", "grasp_step": 3, "truth": {"target": 0}},       # an older session
                {"spot": "S1", "attempt_dir": "b", "grasp_step": 9,                              # past the trace's end
                 "truth": {"target": 0, "target_xy": [float(jaws[0]), float(jaws[1]) - 0.004]}},
                {"spot": "S2", "attempt_dir": "a", "grasp_step": None, "truth": {"target": 0}}]    # never closed
    got = twin.close_offsets(tmp_path, attempts, twin.twin_tile_xy(layout), centre)
    assert list(got) == ["S1"] and np.allclose(got["S1"], [(2.0, 10.0), (0.0, 4.0)], atol=0.01)
    s = twin.summarise_offsets(got)
    assert s["n"] == 2 and s["y_median_mm"] == 7.0 and s["by_spot"]["S1"] == [1.0, 7.0]
    real = [{"spot": "S1", "attempt_dir": "a", "grasp_step": 0, "detection_xy": [float(jaws[0]), float(jaws[1])]}]
    got = twin.close_offsets(tmp_path, real, twin.real_tile_xy(layout), centre)
    assert np.allclose(got["S1"], [(-1.0, 0.0)], atol=0.01)        # the map's 1 mm in x
    assert twin.summarise_offsets({}) == {"n": 0}


def test_the_truth_keeps_where_the_target_was():
    before = [{"xy": [0.2, 0.0], "yaw_deg": 0.0, "above_rest_m": 0.0},
              {"xy": [0.2, 0.05], "yaw_deg": 0.0, "above_rest_m": 0.0}]
    truth = isaac_twin.judge_truth(before, before, hover_xy=[0.2, 0.049])
    assert truth["target"] == 1 and truth["target_xy"] == [0.2, 0.05]
