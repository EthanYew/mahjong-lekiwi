"""sim_twin/rl: the parts of the pickup's RL task that run without Isaac (docs/sim_rl_pickup.md).

The batched kinematics the task's rewards use, the training layouts and even-hand14, the start pool's low poses, and
the evaluation's pass marks. The task itself (mdp.py, env_cfg.py) needs Isaac Lab: check.py's scripted pick is its test.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mahjong import config, kinematics  # noqa: E402
from sim_twin import spec  # noqa: E402
from sim_twin.rl import hover_pool, kin, layouts, real_frames, real_swap, widen  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_twin.rl import evaluate  # noqa: E402

POOL = Path(hover_pool.OUT)


def _q(rng):
    limits = {**kinematics.JOINT_LIMITS_DEG, "wrist_roll": (-170.0, 170.0)}
    return rng.uniform([limits[j][0] for j in config.ARM_JOINTS], [limits[j][1] for j in config.ARM_JOINTS])


def test_the_batched_kinematics_is_the_benchs():
    rng = np.random.default_rng(0)
    qs = np.array([_q(rng) for _ in range(20)])
    p, R = kin.forward(torch.tensor(qs, dtype=torch.float64))
    tip = kin.pincer_tip(torch.tensor(qs, dtype=torch.float64))
    for k, q in enumerate(qs):
        d = dict(zip(config.ARM_JOINTS, q, strict=True))
        p0, R0 = kinematics.forward(d)
        assert np.allclose(p[k].numpy(), p0, atol=1e-9) and np.allclose(R[k].numpy(), R0, atol=1e-9)
        assert np.allclose(tip[k].numpy(), kinematics.pincer_tip(d), atol=1e-9)


def test_a_point_in_the_tool_moves_with_the_tool():
    q = torch.tensor([[10.0, 20.0, 30.0, 60.0, -40.0]], dtype=torch.float64)
    p, R = kin.forward(q)
    off = [0.01, -0.02, 0.005]
    assert torch.allclose(kin.point_in_tool(q, off)[0], p[0] + R[0] @ torch.tensor(off, dtype=torch.float64))


def test_training_layouts_keep_the_target_where_asked_and_the_tiles_apart():
    g = torch.Generator().manual_seed(3)
    target = torch.tensor([[0.2, 0.0]] * 400)
    tiles, present = layouts.training_layouts(target, generator=g)
    assert tiles.shape == (400, 14, 3) and present[:, 0].all()
    assert torch.allclose(tiles[:, 0, :2], target)
    # every pair of tiles in a hand clears MIN_GAP_M, less what the jitter can take
    a, b = torch.triu_indices(14, 14, 1)
    gaps = layouts.min_gap(tiles[:, a], tiles[:, b])
    assert gaps.min() > layouts.MIN_GAP_M - 0.0025
    kept = present[:, 1:].float().mean(1)
    assert (kept == 0).float().mean() > 0.2          # lone tiles happen
    assert (kept > 0.8).float().mean() > 0.2         # full hands too


def test_even_hand_puts_the_spot_first_and_its_neighbours_on_their_spots():
    spots = spec.spots()
    tiles, present = layouts.even_hand(torch.tensor([0, 9]))
    assert present.all()
    assert np.allclose(tiles[1, 0, :2].numpy(), spots[9]["base_xy"], atol=1e-6)
    rest = sorted(map(tuple, tiles[1, 1:, :2].double().numpy().round(5)))
    want = sorted(tuple(np.round(s["base_xy"], 5)) for k, s in enumerate(spots) if k != 9)
    assert np.allclose(rest, want, atol=1e-5)
    a, b = torch.triu_indices(14, 14, 1)
    assert layouts.min_gap(tiles[0, a], tiles[0, b]).min() == pytest.approx(0.015, abs=0.001)


def test_a_low_start_puts_the_jaws_centre_over_the_tile_at_the_close():
    rng = np.random.default_rng(5)
    x, y = 0.2, -0.05
    hover, _ = kinematics.hover_command(x, y, hover_pool.HOVER_CLEARANCE_M, 0.0)
    q = hover_pool.low_pose(x, y, hover["wrist_roll"], rng)
    assert q is not None
    d = dict(zip(config.ARM_JOINTS, q, strict=True))
    assert d["wrist_roll"] == hover["wrist_roll"]
    p, R = kinematics.forward(d)
    centre = p + R @ hover_pool.GRIP_POINT_TOOL
    assert np.hypot(centre[0] - x, centre[1] - y) <= hover_pool.LOW_ERROR_M * np.sqrt(2) + 0.0005
    tip_over_grasp = kinematics.pincer_tip(d)[2] - config.grasp_z(*kinematics.pincer_tip(d)[:2])
    assert tip_over_grasp == pytest.approx(hover_pool.LOW_CLEARANCE_M, abs=0.004)


def test_a_start_over_a_raised_bench_table_hovers_and_closes_over_that_table():
    """A row's `plane` raises config's table under it: the hover and the low pose keep their heights over the raised one."""
    x, y, plane = 0.2, -0.05, 0.004
    row = hover_pool.solve([x, y, 0.0, 0.0, 0.0, plane])
    flat = hover_pool.solve([x, y, 0.0, 0.0, 0.0, 0.0])
    assert row[-1] == plane and len(row) == len(hover_pool.COLUMNS)

    def over(q):
        tip = kinematics.pincer_tip(dict(zip(config.ARM_JOINTS, q, strict=True)))
        return tip[2] - config.grasp_z(*tip[:2])

    assert over(row[5:10]) == pytest.approx(over(flat[5:10]) + plane, abs=0.0005)
    assert over(row[10:15]) == pytest.approx(hover_pool.LOW_CLEARANCE_M + plane, abs=0.004)
    assert hover_pool.solve_eval([x, y, 0.0, 0.0, 0.0, 0.0])[-1] == 0.0


@pytest.mark.skipif(not POOL.exists(), reason="the start pool isn't built")
def test_the_start_pool_has_starts_everywhere_and_eval_starts_at_every_spot():
    d = np.load(POOL)
    assert list(d["columns"]) == hover_pool.COLUMNS
    train, ev = d["train"], d["eval"]
    assert len(train) > 50000 and np.isfinite(train[:, 10:20]).mean() > 0.9
    assert np.isnan(ev[:, 10:20]).all()                  # the evaluation always starts at the hover
    assert (ev[:, 20] == 0).all()                        # ... over config's table as it stands
    assert np.abs(train[:, 20]).max() <= hover_pool.PLANE_M and train[:, 20].std() > hover_pool.PLANE_M / 3
    assert np.bincount(d["eval_spot"]).tolist() == [len(ev) // 14] * 14
    for s, spot in enumerate(spec.spots()):
        assert np.allclose(ev[d["eval_spot"] == s, :2], spot["base_xy"], atol=1e-6)


def _row(spot, outcome="clean", close=0.003, shove=0.0, **kw):
    return {"spot": spot, "outcome": evaluate_outcomes().index(outcome), "close_clearance": close,
            "close_clearance_true": close + 0.005, "along": 0.002, "depth": 0.01, "quality": 0.9, "shove": shove,
            "squeeze": 30.0, **kw}


def evaluate_outcomes():
    return ["clean", "dropped", "shoved", "knocked", "pressed", "unstable", "time_out"]


def _summarise(rows, teacher=None, n_spots=2, measure="reading"):
    return evaluate.summarise(rows, evaluate_outcomes(), (0.0, 0.005), 0.003, n_spots, teacher, measure)


def test_the_band_is_scored_by_the_true_height_unless_asked_for_the_reading(tmp_path):
    # read 3 mm, truly 8: out of band by the truth (the default since 2026-12-22), in it by the reading
    rows = [_row(s) for s in range(2) for _ in range(20)]
    assert evaluate.BAND_MEASURE == "true"
    spots, overall = evaluate.summarise(rows, evaluate_outcomes(), (0.0, 0.005), 0.003, 2)
    assert overall["spots_failing"] == [1, 2] and spots[0]["closes_in_band"] == 0.0 and overall["band_measure"] == "true"
    assert _summarise(rows)[1]["passes"]
    from sim_twin.rl import rescore
    f = tmp_path / "evaluation.json"
    f.write_text(json.dumps({"marks": {"band_m": [0.0, 0.005], "shove_free_m": 0.003},
                             "spots": [{"endings": {o: 0 for o in evaluate_outcomes()}}] * 2, "episodes": rows,
                             "teacher_result": None}))
    assert rescore.rescore(f, "reading")[1]["passes"] and not rescore.rescore(f, "true")[1]["passes"]
    held = json.loads(f.read_text())
    held["teacher_result"] = "elsewhere/evaluation.json"                       # not here: its kept rates still hold it
    held["spots"] = [{"endings": {o: 0 for o in evaluate_outcomes()}, "teacher_clean_rate": 1.0}] * 2
    held["episodes"] = rows[:17] + [_row(0, "dropped")] * 3 + rows[20:]
    f.write_text(json.dumps(held))
    assert "under the teacher" in rescore.rescore(f, "reading")[0][0]["fails"][-1]
    held["marks"]["clean_min"] = 0.9                                           # its own marks, not today's
    f.write_text(json.dumps(held))
    assert any("clean 0.85 < 0.9" in w for w in rescore.rescore(f, "reading")[0][0]["fails"])


def test_the_evaluation_passes_only_when_every_spot_does():
    good = [_row(s) for s in range(2) for _ in range(20)]
    spots, overall = _summarise(good)
    assert overall["passes"] and spots[0]["clean_rate"] == 1.0 and spots[1]["closes_in_band"] == 1.0
    low = [_row(0) for _ in range(20)] + [_row(1) for _ in range(16)] + [_row(1, "dropped") for _ in range(4)]
    spots, overall = _summarise(low)
    assert overall["spots_failing"] == [2] and "clean 0.8" in spots[1]["fails"][0]


def test_closes_out_of_the_band_and_shoved_picks_fail_a_spot():
    rows = [_row(0) for _ in range(17)] + [_row(0, close=0.008) for _ in range(3)] + [_row(1) for _ in range(20)]
    assert _summarise(rows)[1]["spots_failing"] == [1]
    rows = [_row(0) for _ in range(17)] + [_row(0, shove=0.006) for _ in range(3)] + [_row(1) for _ in range(20)]
    spots, overall = _summarise(rows)
    assert overall["spots_failing"] == [1] and spots[0]["clean_with_shove"] == 0.15


def test_a_student_is_held_within_ten_points_of_the_teacher_at_every_spot():
    teacher = [{"clean_rate": 1.0}, {"clean_rate": 0.95}]
    rows = [_row(0) for _ in range(18)] + [_row(0, "dropped") for _ in range(2)] \
        + [_row(1) for _ in range(17)] + [_row(1, "knocked") for _ in range(3)]
    spots, overall = _summarise(rows, teacher)
    assert overall["passes"]                             # 0.90 vs 1.0 and 0.85 vs 0.95: within 10 points
    rows[-4] = _row(1, "knocked")
    spots, overall = _summarise(rows, teacher)
    assert overall["spots_failing"] == [2] and "under the teacher" in spots[1]["fails"][-1]


def test_wilson_lower_bound():
    assert evaluate.wilson_low(0, 0) == 0.0
    assert evaluate.wilson_low(128, 128) < 1.0
    assert evaluate.wilson_low(110, 128) == pytest.approx(0.80, abs=0.02)


def test_the_camera_fit_used_by_the_student_sees_its_own_jaws():
    fit = json.loads((Path(__file__).resolve().parents[1] / "sim_twin" / "assets" / "wrist_camera.json").read_text())
    assert fit["fits"]["jaws_2026_12_10"]["own_jaws"]


def test_a_shift_without_its_size_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["widen", str(tmp_path / "in.pt"), str(tmp_path / "out.pt"), "--shift-at", "18"])
    with pytest.raises(SystemExit):
        widen.main()


def test_a_checkpoint_given_a_learning_rate_resumes_at_it():
    """rsl_rl restores the optimiser's state, rate included, so the rate must be set in the checkpoint."""
    net = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    net(torch.ones(1, 3)).sum().backward()
    opt.step()
    ck = {"student_state_dict": net.state_dict(), "optimizer_state_dict": opt.state_dict(), "iter": 7}
    out = widen.set_learning_rate(ck, 1e-4)
    resumed = torch.optim.Adam(net.parameters(), lr=5e-4)
    resumed.load_state_dict(out["optimizer_state_dict"])
    assert [g["lr"] for g in resumed.param_groups] == [1e-4]
    assert ck["optimizer_state_dict"]["param_groups"][0]["lr"] == 5e-4      # the input is left alone
    assert out["iter"] == 7 and out["student_state_dict"] is ck["student_state_dict"]


def test_a_student_given_a_new_teacher_keeps_its_own_weights():
    student = {"student_state_dict": {"w": torch.ones(2)}, "teacher_state_dict": {"w": torch.zeros(2)}, "iter": 5}
    teacher = {"actor_state_dict": {"w": torch.full((2,), 3.0)}, "critic_state_dict": {}}
    out = widen.with_teacher(student, teacher)
    assert out["teacher_state_dict"] is teacher["actor_state_dict"]
    assert out["student_state_dict"] is student["student_state_dict"] and out["iter"] == 5


def test_a_teacher_of_another_shape_is_refused():
    student = {"student_state_dict": {}, "teacher_state_dict": {"mlp.0.weight": torch.zeros(4, 74)}}
    with pytest.raises(ValueError):
        widen.with_teacher(student, {"actor_state_dict": {"mlp.0.weight": torch.zeros(4, 75)}})


def test_the_evaluation_narrows_each_draw_on_its_own_and_leaves_nominal_and_the_stage_alone():
    stage = {"offset_deg": 1.0, "table_dz_m": 0.003, "lay_m": 0.0015}
    assert evaluate.eval_ranges(stage, 0.3, 0.001) == {"offset_deg": 0.3, "table_dz_m": 0.001, "lay_m": 0.0015}
    assert stage["offset_deg"] == 1.0
    assert evaluate.eval_ranges({"offset_deg": 0.0, "table_dz_m": 0.003}, 0.3, 0.001)["table_dz_m"] == 0.001
    assert evaluate.eval_ranges(None, 0.3, 0.001) == {}


def test_clean_picks_are_split_by_how_far_off_and_how_high_the_hover_was():
    rows = [{"outcome": o, "off_tile": off, "up": up} for o, off, up in ((0, 0.003, 0.040), (0, 0.024, 0.055), (1, 0.025, 0.040))]
    out = evaluate.by_hover(rows, ["clean", "knocked"])
    assert [(b["episodes"], b["clean"]) for b in out["off_tile_mm"]] == [(1, 1), (0, 0), (0, 0), (2, 1)]
    assert [b["clean_rate"] for b in out["up_mm"]] == [None, 0.5, None, 1.0]


def test_a_student_is_held_only_to_a_teacher_scored_over_the_same_draws():
    run = {"seed": 1001, "lone": False, "ranges": {"offset_deg": 0.3}, "offsets_deg": {"within": 0.3}}
    assert evaluate.teacher_mismatch(dict(run, spots=[]), run) == []
    assert evaluate.teacher_mismatch(dict(run, seed=2002), run) == ["seed"]
    assert evaluate.teacher_mismatch({"seed": 1001, "lone": False, "spots": []}, run) == ["ranges", "offsets_deg"]
    over_config = dict(run, mat=None)        # a file from before "mat" was recorded was over config's table
    assert evaluate.teacher_mismatch(dict(run, spots=[]), over_config) == []
    assert evaluate.teacher_mismatch(dict(run, spots=[]), dict(run, mat="touched")) == ["mat"]


def test_by_default_the_twins_mat_is_configs_table_and_lays_tiles_where_it_did():
    assert spec.MAT_SOURCE is None and spec.MAT_PLANE == spec.TABLE_PLANE and spec.POLICY_TABLE_SOURCE is None
    assert spec.POOL_FILE == "hover_pool.npz" and hover_pool.mat_rise(0.19, 0.1) == 0.0
    xy = torch.tensor([[0.15, 0.02], [0.24, -0.1]])
    assert torch.allclose(layouts.mat_z_base(xy), layouts.table_z_base(xy))


def test_the_touched_mat_is_level_in_the_world_and_puts_the_real_touches_on_it():
    """In a process of its own (the spec reads SIMTWIN_MAT once): the mat the touch test measured against the twin's
    arm becomes the level world table, the bench's table stays config's, and the touches' tips (readings + the arm
    check's offsets, FK) land on the world's table top."""
    import os
    import subprocess
    code = """
import json, sys
import numpy as np
from mahjong import config, kinematics
from sim_twin import spec
data = json.loads(spec.TOUCHED_TABLE.read_text())
assert spec.MAT_SOURCE == "touched"
assert spec.TABLE_PLANE == [config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y]
p = data["twin_model_plane"]
assert spec.MAT_PLANE == [p["z0"], p["slope_x"], p["slope_y"]]
for x, y in ((0.13, -0.15), (0.20, 0.11), (0.165, 0.0)):
    assert abs(spec.base_to_world([x, y, spec.mat_z(x, y)])[2]) < 1e-9
for s in spec.spots():
    assert abs(s["world_pos"][2] - spec.TILE_SIZE_M[2] / 2) < 1e-9
print("ok")
"""
    env = {**os.environ, "SIMTWIN_MAT": "touched"}
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stderr
    replay = subprocess.run([sys.executable, "-c", "from sim_twin import spec; spec.set_table_plane(-0.07, 0, 0)"],
                            env=env, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert replay.returncode != 0 and "unset SIMTWIN_MAT" in replay.stderr      # a replay's plane can't replace it
    code2 = """
import json
from mahjong import config
from sim_twin import spec
from sim_twin.rl import hover_pool
p = json.loads(spec.TOUCHED_TABLE.read_text())["readings_plane"]
assert spec.TABLE_PLANE == [p["z0"], p["slope_x"], p["slope_y"]] and spec.POLICY_TABLE_SOURCE == "touched"
assert spec.POOL_FILE == "hover_pool_touched.npz" and hover_pool.OUT.name == "hover_pool_touched.npz"
assert hover_pool.mat_rise(0.19, 0.1) > 0.012                     # the far column: the mat well over config's
print("ok")
"""
    both = {**env, "SIMTWIN_POLICY_TABLE": "touched"}
    out = subprocess.run([sys.executable, "-c", code2], env=both, cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stderr
    alone = subprocess.run([sys.executable, "-c", "import sim_twin.spec"],
                           env={**os.environ, "SIMTWIN_MAT": "", "SIMTWIN_POLICY_TABLE": "touched"},
                           cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert alone.returncode != 0 and "needs SIMTWIN_MAT=touched" in alone.stderr
    bad = subprocess.run([sys.executable, "-c", "import sim_twin.spec"], env={**os.environ, "SIMTWIN_MAT": "x"},
                         cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert bad.returncode != 0 and "SIMTWIN_MAT" in bad.stderr


def test_the_contact_mat_is_the_touched_one_lowered_to_the_jaws():
    """The jaws' lowest point was on the mat at the touches, and the twin's sit under its pincer tip: SIMTWIN_MAT=contact is
    4-6 mm under "touched" across the forward hand, where the policy's own table stays the readings'."""
    import os
    import subprocess
    code = """
import json
from sim_twin import spec
data = json.loads(spec.TOUCHED_TABLE.read_text())
p, old = data["jaw_contact_plane"], data["twin_model_plane"]
assert spec.MAT_PLANE == [p["z0"], p["slope_x"], p["slope_y"]] and spec.POOL_FILE == "hover_pool_contact.npz"
r = data["readings_plane"]
assert spec.TABLE_PLANE == [r["z0"], r["slope_x"], r["slope_y"]]
for x, y in ((0.146, 0.171), (0.238, -0.151), (0.168, 0.007)):
    assert 0.004 < old["z0"] + old["slope_x"] * x + old["slope_y"] * y - spec.mat_z(x, y) < 0.006
print("ok")
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                         env={**os.environ, "SIMTWIN_MAT": "contact", "SIMTWIN_POLICY_TABLE": "touched"})
    assert out.stdout.strip() == "ok", out.stderr


def test_the_touched_mat_asset_fits_the_touches_it_names():
    """twin_model_plane is the readings + the arm check's offsets, as mdp.ARM_CHECK_OFFSETS has them now."""
    import ast
    import re
    text = (Path(layouts.__file__).parent / "mdp.py").read_text()          # mdp needs Isaac; its offsets are a literal
    offsets = ast.literal_eval(re.search(r"^ARM_CHECK_OFFSETS = (\{.*\})$", text, re.M).group(1))
    data = json.loads(spec.TOUCHED_TABLE.read_text())
    assert data["twin_model_plane"]["offsets_deg"] == offsets


def test_an_averaged_student_is_the_mean_of_its_checkpoints_and_keeps_the_first_ones_rest():
    def ck(v, it):
        return {"student_state_dict": {"w": torch.full((2,), v), "obs_normalizer.count": torch.tensor(it)},
                "teacher_state_dict": {"w": torch.zeros(2)}, "iter": it}
    out = widen.average([ck(1.0, 9), ck(2.0, 7), ck(6.0, 8)])
    assert torch.equal(out["student_state_dict"]["w"], torch.full((2,), 3.0))
    assert int(out["student_state_dict"]["obs_normalizer.count"]) == 9 and out["iter"] == 9


def test_a_widened_checkpoint_acts_as_before_on_the_old_inputs():
    torch.manual_seed(0)

    def net(n_in):
        return {"obs_normalizer._mean": torch.randn(1, n_in), "obs_normalizer._var": torch.rand(1, n_in) + 0.5,
                "obs_normalizer._std": None, "obs_normalizer.count": torch.tensor(1e6),
                "mlp.0.weight": torch.randn(8, n_in), "mlp.0.bias": torch.randn(8), "mlp.2.weight": torch.randn(3, 8)}

    ck = {"actor_state_dict": net(5), "critic_state_dict": net(7), "iter": 300}
    for sd in (ck["actor_state_dict"], ck["critic_state_dict"]):
        sd["obs_normalizer._std"] = sd["obs_normalizer._var"].sqrt()
    shapes = [(8, 5), (8,), (3, 8), (8, 7)]
    ck["optimizer_state_dict"] = {"param_groups": [{"params": [0, 1, 2, 3]}],
                                  "state": {i: {"step": torch.tensor(1.0), "exp_avg": torch.randn(sh),
                                                "exp_avg_sq": torch.rand(sh)} for i, sh in enumerate(shapes)}}
    w = widen.widen(ck, at=2)

    def first_layer(sd, x):
        return ((x - sd["obs_normalizer._mean"]) / sd["obs_normalizer._std"]) @ sd["mlp.0.weight"].T + sd["mlp.0.bias"]

    for name, n_in in (("actor_state_dict", 5), ("critic_state_dict", 7)):
        x = torch.randn(4, n_in)
        x_new = torch.cat([x[:, :2], torch.randn(4, 1), x[:, 2:]], 1)    # the new input, whatever its value
        assert torch.allclose(first_layer(ck[name], x), first_layer(w[name], x_new), atol=1e-5)
        assert w[name]["mlp.2.weight"] is ck[name]["mlp.2.weight"]
    st = w["optimizer_state_dict"]["state"]
    assert st[0]["exp_avg"].shape == (8, 6) and st[3]["exp_avg_sq"].shape == (8, 8)
    assert torch.equal(st[0]["exp_avg"][:, 2], torch.zeros(8)) and st[2]["exp_avg"].shape == (3, 8)


def test_a_shifted_input_acts_as_the_input_moved_by_that_much():
    torch.manual_seed(1)
    sd = {"obs_normalizer._mean": torch.randn(1, 5), "obs_normalizer._std": torch.rand(1, 5) + 0.5,
          "mlp.0.weight": torch.randn(8, 5), "mlp.0.bias": torch.randn(8)}
    ck = {"actor_state_dict": sd, "critic_state_dict": {"mlp.0.bias": torch.zeros(3)}}
    out = widen.shift_input(ck, at=3, by=0.1)

    def first_layer(s, x):
        return ((x - s["obs_normalizer._mean"]) / (s["obs_normalizer._std"] + widen.NORMALIZER_EPS)) \
            @ s["mlp.0.weight"].T + s["mlp.0.bias"]

    x = torch.randn(4, 5)
    moved = x.clone()
    moved[:, 3] += 0.1
    assert torch.allclose(first_layer(out["actor_state_dict"], x), first_layer(sd, moved), atol=1e-5)
    assert out["critic_state_dict"] is ck["critic_state_dict"]


def test_a_student_is_shifted_by_its_joint_input_and_its_teacher_left_alone():
    torch.manual_seed(1)
    sd = {"obs_normalizer._mean": torch.randn(1, 5), "obs_normalizer._std": torch.rand(1, 5) + 0.5,
          "mlp.0.weight": torch.randn(8, 9), "mlp.0.bias": torch.randn(8)}       # 5 joint inputs, then the picture's 4
    ck = {"student_state_dict": sd, "teacher_state_dict": {"mlp.0.bias": torch.zeros(3)}}
    out = widen.shift_input(ck, at=3, by=0.1)

    def first_layer(s, x):
        joints = (x[:, :5] - s["obs_normalizer._mean"]) / (s["obs_normalizer._std"] + widen.NORMALIZER_EPS)
        return torch.cat([joints, x[:, 5:]], 1) @ s["mlp.0.weight"].T + s["mlp.0.bias"]

    x = torch.randn(4, 9)
    moved = x.clone()
    moved[:, 3] += 0.1
    assert torch.allclose(first_layer(out["student_state_dict"], x), first_layer(sd, moved), atol=1e-5)
    assert out["teacher_state_dict"] is ck["teacher_state_dict"]
    with pytest.raises(ValueError, match="picture"):
        widen.shift_input(ck, at=6, by=0.1)


# --- the student on real frames (real_frames.py) ---

def _attempt(n=4):
    state = np.array([[0.0, 30.0, 20.0, 50.0, -100.0, 20.0]] * n, dtype=np.float32)
    state[:, 1] += np.arange(n)                      # the shoulder lifts a degree a step
    command = state + np.float32(2.0)
    return state, command


def test_the_student_sees_the_command_sent_before_each_step_and_its_change_as_its_last_action():
    state, command = _attempt()
    before = real_frames.commands_before(state, command)
    assert np.array_equal(before[0], state[0])              # the sim's command starts at the start's reading
    assert np.array_equal(before[1:], command[:-1])
    last = real_frames.last_actions(state, command)
    assert np.array_equal(last[0], np.zeros(6))             # as after a reset
    assert last[1] == pytest.approx((command[0] - state[0]) / np.asarray(kin.STEP))
    assert last[2][1] == pytest.approx(1.0 / kin.STEP_DEG)


def test_the_real_joint_inputs_are_laid_out_as_the_sims():
    state, command = _attempt()
    anchor = state[0]
    p = real_frames.proprioception(state, command, anchor)
    assert p.shape == (4, real_frames.PROPRIO)
    before = real_frames.commands_before(state, command)
    clear = real_frames.clearances(state)
    expected = np.concatenate([state / 90.0, (state - anchor) / 10.0, (before - anchor) / 10.0, clear[:, None] / 0.05,
                               real_frames.last_actions(state, command)], 1)
    assert p == pytest.approx(expected, abs=1e-6)


def test_the_tip_height_is_the_benchs_and_follows_the_sessions_own_table():
    state, _ = _attempt(1)
    q = dict(zip(config.JOINTS, state[0].tolist()))
    now = real_frames.clearances(state)[0]
    assert now == pytest.approx(kinematics.tip_clearance(q), abs=1e-6)
    tip = kin.pincer_tip(torch.as_tensor(state[:, :5]))[0]
    assert now == pytest.approx(float(tip[2] - layouts.table_z_base(tip[:2]) - config.GRASP_POINT_ABOVE_TABLE_M), abs=1e-6)
    higher = (config.TABLE_Z0 + 0.0035, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y)
    assert real_frames.clearances(state, higher)[0] == pytest.approx(now - 0.0035, abs=1e-6)
    assert real_frames.table_plane(None) == (config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y)


def test_a_wrist_frame_becomes_the_students_picture_with_the_one_before_it_oldest_first():
    bgr = np.zeros((480, 640, 3), np.uint8)
    bgr[..., 0] = 255                                       # blue, as cv2 holds it
    pic = real_frames.picture(bgr)
    assert pic.shape == (96, 128, 3) and pic[0, 0].tolist() == [0, 0, 255]
    frames = np.stack([np.full((96, 128, 3), v, np.uint8) for v in (0, 255)])
    s = real_frames.stacked(frames)
    assert s.shape == (2, 6, 96, 128)
    assert s[0].max() == 0.0                                # the first step repeats its own frame
    assert s[1, :3].max() == 0.0 and s[1, 3:].min() == 1.0  # then the older frame first


def test_another_attempts_frame_comes_with_its_own_frame_before_it():
    frames = np.stack([np.full((2, 2, 3), v, np.uint8) for v in range(0, 250, 25)])   # 10 steps
    idx = real_frames.matched(frames, 4)
    assert idx.tolist() == [0, 3, 6, 9]
    s = real_frames.stacked(frames, idx) * 255
    assert [round(float(x)) for x in s[:, 0, 0, 0]] == [0, 50, 125, 200]   # one real step back, not the last pick
    assert [round(float(x)) for x in s[:, 3, 0, 0]] == [0, 75, 150, 225]


def test_a_last_action_is_never_more_than_one_step():
    state, command = _attempt()
    command[2, 5] -= 40.0                                   # the jaws narrowed 40 points in one step
    assert real_frames.last_actions(state, command)[3, 5] == -1.0


def _session(root, name, kind="bench", takeover=-1, steps=14):
    import cv2
    sdir = root / name
    adir = sdir / "001_100352_back"
    adir.mkdir(parents=True)
    state = np.array([[0.0, 30.0, 20.0, 50.0, -100.0, 21.0]] * steps, dtype=np.float32)
    state[:, 1] += np.arange(steps) * 0.5
    command = state.copy()
    command[12:, 5] = 0.0                                   # the policy shuts the jaws at step 12
    np.savez(adir / "act_trace.npz", state=state, action=command, anchor=state[0], joints=np.array(config.JOINTS),
             takeover_step=np.array(takeover))
    video = cv2.VideoWriter(str(adir / "wrist.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), config.FPS, (640, 480))
    for i in range(steps):
        video.write(np.full((480, 640, 3), 10 * i, np.uint8))
    video.release()
    events = [{"time": "2026-11-29T10:00:00", "type": "session_start", "kind": kind, "commit": None},
              {"time": "2026-11-29T10:01:00", "type": "detections",
               "tiles": [{"xy": [0.10, 0.00]}, {"xy": [0.19, 0.14]}, {"xy": [0.14, 0.14]}]},
              {"type": "attempt", "attempt_dir": "001_100352_back", "spot": "S01", "policy": "pickup_mat_cl_v13",
               "success": True, "layout": "even-hand14", "detection_xy": [0.191, 0.141]}]
    (sdir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return state


def test_prepare_and_report_run_end_to_end_on_the_policys_own_attempts(tmp_path, capsys, monkeypatch):
    pytest.importorskip("cv2")
    root, out = tmp_path / "sessions", tmp_path / "out"
    out.mkdir()
    state = _session(root, "a_bench")
    _session(root, "b_bench")
    _session(root, "c_bench", takeover=5)
    _session(root, "d_rl", kind="rl")
    real_frames.prepare(out, ["a_bench", "b_bench", "c_bench", "d_rl"], root)
    said = capsys.readouterr().out
    assert "took over at step 5, left out" in said and "not a bench session (rl), left out" in said
    rows = json.loads((out / "samples.json").read_text())
    assert [r["session"] for r in rows] == ["a_bench", "b_bench"]
    assert rows[0]["close_step"] == 12
    d = np.load(out / rows[0]["file"])
    assert d["frames"].shape == (13, 96, 128, 3) and d["proprio"].shape == (13, real_frames.PROPRIO)
    hover = json.loads(config.POLICIES.read_text())["policies"]["pickup_mat_cl_v13"]["hover"]["gripper"]
    assert d["proprio"][0, 6 + 5] == pytest.approx((state[0, 5] - hover) / 10.0)   # the anchor's opening: the hover's
    for r in rows:                                          # what act writes, without the student
        n = r["close_step"] + 1
        moves = {k: np.zeros((n, 6), np.float32) for k in ("real", "other", "grey")}
        moves.update({f"bright_{b}": np.zeros((n, 6), np.float32) for b in real_frames.BRIGHTNESS})
        moves["grey"][:, 1] = -1.0                          # on grey the shoulder lifts
        np.savez(out / f"act__{r['file']}", **moves)
    real_frames.report(out)
    rep = json.loads((out / "report.json").read_text())
    assert set(rep["phases"]) == set(real_frames.PHASES)
    assert rep["phases"]["hover"]["grey_went_down"] == 0
    assert (out / "sheet.png").exists()
    assert not (out / "paired_report.json").exists()     # no drawn pictures yet: no side-by-side

    # the side-by-side: the moments, from each session's scan map (stood in for here: twin.layout needs real closes)
    from sim_twin import twin
    plane = [config.TABLE_Z0 + 0.002, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y]
    monkeypatch.setattr(twin, "layout", lambda root, out, session: {
        "realsense_to_sim": {"R": [[1.0, 0.0], [0.0, 1.0]], "t": [0.05, 0.0]}, "map_fit_mm": {"median": 4.0},
        "table_plane": plane, "arm_offsets_deg": {"elbow_flex": -7.66}, "tile_shift_m": [0.0, 0.0, 0.0]})
    real_frames.moments(out, root)
    jobs = json.loads((out / "moments.json").read_text())
    assert len(jobs) == 2 * len(real_frames.MOMENTS)
    first = jobs[0]
    assert first["moment"] == "hover" and first["steps"] == list(real_frames.moment_steps(13)["hover"])
    assert first["tiles"][0][:2] == pytest.approx([0.24, 0.14])        # the target, first, carried 5 cm out
    assert first["plane"] == plane and first["offsets_deg"] == {"elbow_flex": -7.66}
    assert first["readings"][1] == pytest.approx(state[first["steps"][1]].tolist())

    # as real_render and act would leave it: the drawn pictures' answers go down, the real one's not
    draws = 3
    np.savez(out / "drawn.npz", pictures=np.zeros((len(jobs), draws, 6, 96, 128), np.uint8))
    answers = np.zeros((len(jobs), draws, 6), np.float32)
    answers[:, :, 1] = 0.5                                  # the shoulder lowers on every drawn picture
    np.save(out / "act_drawn.npy", answers)
    moved = np.repeat(answers[None, :, :2], 2, 0)
    moved[..., 1] = 0.6                                     # with the tiles moved it lowers a little more
    np.save(out / "act_drawn_shift.npy", moved)
    real_frames.report(out)
    paired = json.loads((out / "paired_report.json").read_text())
    hover = paired["moments"]["hover"]
    assert hover["n"] == len(rows) and hover["sim_goes_down"] == len(rows) and hover["real_goes_down"] == 0
    assert hover["sim_spread"] == pytest.approx(0.0, abs=1e-6) and hover["real_to_sim"] > hover["shift"] > 0.0
    assert (out / "drawn_sheet.png").exists()

    # a --limit render drew only the first moments: the report takes those
    np.save(out / "act_drawn.npy", answers[:2])
    np.save(out / "act_drawn_shift.npy", moved[:, :2])
    np.savez(out / "drawn.npz", pictures=np.zeros((2, draws, 6, 96, 128), np.uint8))
    real_frames.report(out)
    assert sum(m["n"] for m in json.loads((out / "paired_report.json").read_text())["moments"].values()) == 2


def test_the_moments_are_the_phases_middles_each_with_the_step_before():
    steps = real_frames.moment_steps(101)
    assert steps == {"hover": (4, 5), "descent": (49, 50), "preclose": (91, 92)}
    assert real_frames.moment_steps(2)["hover"] == (0, 0)  # at the start the step before is the step, as a reset has it


def test_the_scans_tiles_are_laid_target_first_turned_as_their_spot_and_carried_by_the_sessions_map():
    scan = [[0.10, 0.00], [0.20, 0.05], [0.19, 0.04]]
    spots = [(0.10, 0.00, 0.0), (0.19, 0.04, 30.0)]
    laid = real_frames.laid_tiles(scan, (0.191, 0.041), spots)
    assert [t[:2] for t in laid] == [[0.19, 0.04], [0.20, 0.05], [0.10, 0.00]]
    assert [t[2] for t in laid] == [30.0, 30.0, 0.0]
    turn = np.radians(90.0)
    rs = {"R": [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]], "t": [0.05, 0.01]}
    moved = real_frames.laid_tiles(scan, (0.191, 0.041), spots, rs, n_max=1)
    assert len(moved) == 1
    assert moved[0] == pytest.approx([0.05 - 0.04, 0.01 + 0.19, 120.0])


def test_the_layout_spots_are_even_hand14s_and_a_missing_commit_or_layout_falls_back():
    spots = real_frames.layout_spots(None)
    assert len(spots) == 14 and all(len(s) == 3 for s in spots)
    assert real_frames.layout_spots("0000000") == spots     # a commit this clone hasn't: now's
    assert real_frames.layout_spots(None, "no-such-layout") == []


def test_each_attempt_takes_the_commit_in_force_when_it_ran():
    events = [{"type": "session_start", "commit": "a"}, {"type": "attempt", "attempt_dir": "001"},
              {"type": "session_reopened", "commit": "b"}, {"type": "attempt", "attempt_dir": "002"}]
    assert real_frames.commits_at_attempts(events) == {"001": "a", "002": "b"}


def test_a_tile_laid_for_its_top_has_its_top_where_the_scan_map_says():
    plane = torch.tensor([[-0.0681, -0.125, -0.0139]], dtype=torch.float64)         # a session's own table, not config's
    xy = torch.tensor([[0.20, -0.10], [0.28, 0.12]], dtype=torch.float64)
    laid = layouts.laid_for_tops(xy, plane)
    stand = layouts.base_to_world(torch.cat([laid, layouts.table_z_base(laid)[:, None]], -1))     # as place_tiles does
    asked = torch.cat([xy, (plane[:, 0] + (plane[:, 1:] * xy).sum(-1) + config.TILE_THICKNESS_M)[:, None]], -1)
    assert torch.allclose(stand[:, :2], layouts.base_to_world(asked)[:, :2], atol=1e-6)     # the top is over where it stands
    assert (xy - laid)[:, 0].min() > 0.003                                           # the map's xy as they were: 4 mm out


# --- the swap test (real_swap.py) ---

def _swap_pair():
    rng = np.random.default_rng(0)
    real = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
    drawn = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
    mask = np.full((96, 128), real_swap.MAT, np.uint8)
    mask[70:, 10:30] = real_swap.JAW
    mask[20:40, 50:80] = real_swap.TILE
    return real, drawn, mask


def test_the_swap_parts_cover_the_picture_once_and_the_jaws_take_their_edge():
    real, drawn, mask = _swap_pair()
    p = real_swap.parts(mask, real)
    total = p["jaws"].astype(int) + p["tiles"] + p["mat"]
    assert (total == 1).all()
    assert p["jaws"][69, 20] and not p["jaws"][60, 20]          # grown by JAW_GROW_PX, no more
    assert p["tiles"][30, 60] and p["sim_tiles"][30, 60]


def test_the_plain_variants_are_their_pictures_and_a_paste_changes_only_its_part():
    real, drawn, mask = _swap_pair()
    p = real_swap.parts(mask, real)
    assert (real_swap.variant("drawn", real, drawn, p) == drawn).all()
    assert (real_swap.variant("real", real, drawn, p) == real).all()
    jaws = real_swap.variant("drawn + real jaws", real, drawn, p)
    assert (jaws[80, 20] == real[80, 20]).all()                 # inside the jaws: the real picture's
    assert (jaws[10, 100] == drawn[10, 100]).all()              # far from them: the drawn one's
    back = real_swap.variant("drawn + real mat and tiles", real, drawn, p)       # the jaws' reverse
    assert (back[80, 20] == drawn[80, 20]).all() and (back[10, 100] == real[10, 100]).all()
    for name in real_swap.VARIANTS:
        assert real_swap.variant(name, real, drawn, p).shape == real.shape


def test_a_real_tile_is_its_top_and_side_not_the_ochre_stripe_or_a_far_shadow():
    import cv2
    hsv = np.full((96, 128, 3), (100, 30, 200), np.uint8)
    hsv[40:60, 20:40] = (25, 200, 80)        # a sunlit top, warmer than probe.tile_mask's green
    hsv[:, 60:70] = (21, 180, 150)           # the ochre stripe
    hsv[70:90, 80:100] = (32, 255, 12)       # black: a tile in shadow or the gripper's, by where it is
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    t = real_swap.real_tiles(rgb)
    assert t[50, 30] and t[40 - real_swap.SIDE_PX, 30] and not t[30, 30]
    assert not t[:, 60:70].any() and not t[80, 90]
    near = np.zeros((96, 128), bool)
    near[72:88, 82:98] = True
    assert real_swap.real_tiles(rgb, near)[80, 90]


def test_real_tiles_without_the_real_mat_leave_the_sims_colour_where_only_the_sim_has_a_tile():
    real, drawn, mask = _swap_pair()
    drawn[:] = (90, 90, 90)
    drawn[20:40, 50:80] = (10, 120, 10)
    real[:] = (200, 10, 10)
    p = real_swap.parts(mask, real)
    assert not p["real_tiles"].any()
    assert (real_swap.variant("drawn + real tiles", real, drawn, p)[30, 65] == (200, 10, 10)).all()
    assert (real_swap.variant("drawn + real tiles, no real mat", real, drawn, p)[30, 65] == (90, 90, 90)).all()


def test_the_swap_test_refuses_files_made_for_other_moments(tmp_path):
    jobs = [{"key": "s/001", "steps": [0, 1]}, {"key": "s/002", "steps": [0, 1]}]
    (tmp_path / "moments.json").write_text(json.dumps(jobs))
    saved = {"moments": 1, "moments_id": real_frames.moments_id(jobs[:1])}
    assert real_swap.jobs_of(tmp_path, saved, "x.npz", "y") == jobs[:1]
    (tmp_path / "moments.json").write_text(json.dumps(jobs[::-1]))
    with pytest.raises(SystemExit):
        real_swap.jobs_of(tmp_path, saved, "x.npz", "y")


def _swap_table(**closed):
    v = {n: {"closed": closed.get(n, 0.0)} for n in real_swap.VARIANTS}
    row = {"variants": v, "teacher_to_real": 20, "teacher_to_drawn": 7}
    return {"all | all": row, "all | a": row, "all | b": row}


def test_the_swap_rule_names_a_cause_or_says_the_parts_add_up():
    one = real_swap.verdict(_swap_table(**{"drawn + real mat": 0.7, "drawn + real jaws and tiles": 0.2}))
    assert one[0].startswith("Cause: drawn + real mat")
    many = real_swap.verdict(_swap_table(**{"drawn + real mat": 0.28, "drawn + real tiles": 0.25,
                                            "drawn + real mat and tiles": 0.8}))
    assert "several parts add up" in many[0]


def test_a_part_recoloured_keeps_its_place_and_takes_the_other_pictures_colours():
    onto = np.zeros((20, 20, 3), np.uint8)
    onto[5:10, 5:10] = (40, 60, 80)
    onto[7, 7] = (60, 80, 100)
    source = np.full((20, 20, 3), 200, np.uint8)
    source[12:18, 12:18] = (10, 150, 30)
    source[13, 13] = (30, 170, 50)
    a, b = np.zeros((20, 20), bool), np.zeros((20, 20), bool)
    a[5:10, 5:10], b[12:18, 12:18] = True, True
    out = real_swap.recoloured(onto, source, a, b)
    assert np.abs(out[6, 6].astype(int) - (10, 150, 30)).max() <= 3     # its own place, the other's colour
    assert (out[0, 0] == 0).all() and (out[15, 15] == 0).all()           # nothing moved there


def test_the_share_of_the_gap_closed_runs_from_the_drawn_answer_to_the_real_one():
    closed = real_swap.gap_closed([-30, -20, -10, -25], [-30, -30, -30, -25], [-10, -10, -10, -24])
    assert closed[:3] == pytest.approx([0.0, 0.5, 1.0])
    assert np.isnan(closed[3])                                           # under MIN_GAP_MM apart: not counted


def test_the_teacher_sees_the_real_moments_joints_and_last_action_and_the_sims_tiles():
    sim = np.arange(2 * real_swap.TEACHER_IN, dtype=np.float32).reshape(2, -1)
    proprio = -np.ones((2, real_frames.PROPRIO), np.float32)
    t = real_swap.teacher_inputs(sim, proprio)
    joints = np.arange(real_swap.JOINT_INPUTS) != real_swap.ROLL_INPUT
    assert (t[:, :real_swap.JOINT_INPUTS][:, joints] == -1).all() and (t[:, -6:] == -1).all()
    assert t[:, real_swap.ROLL_INPUT] * 90 == pytest.approx(-90 - real_swap.ASSET_ROLL_DEG)   # turned as the sim's joint
    assert (t[:, real_swap.JOINT_INPUTS:-6] == sim[:, real_swap.JOINT_INPUTS:-6]).all()


# --- the look (look.py): the mat's print and the light ---

def _lit_scene(n=2):
    """A level mat with a tile's side on it, as Newton shades them, half in a shadow."""
    from sim_twin.rl import look
    normals = torch.zeros(n, 4, 6, 3)
    normals[..., 2] = 1.0
    normals[:, :, 4:] = torch.tensor([0.6, 0.0, 0.8])
    albedo = torch.full((n, 4, 6, 3), 0.3) * torch.tensor([1.0, 0.8, 0.5])
    travel = torch.tensor(look.NEWTON_LIGHT)
    facing = (normals * -travel).sum(-1).clamp_min(0)
    seen = torch.ones(n, 4, 6)
    seen[:, 2:] = look.SHADOW_LEFT
    return look, normals, albedo, travel, facing * seen, albedo * (look.ambient(normals) + (facing * seen)[..., None])


def test_the_light_comes_apart_from_the_colour_and_goes_back_as_newton_drew_it():
    look, normals, albedo, travel, direct, hdr = _lit_scene()
    found = look.direct_light(hdr, albedo, normals)
    assert torch.allclose(found, direct, atol=1e-4)
    d = look.fixed(2, "cpu", printed=False, lit=False)
    view = torch.tensor([0.0, 0.0, -1.0]).expand(2, 4, 6, 3)
    again = look.relight(d, albedo, normals, found, travel, view, torch.zeros(2, 4, 6))
    assert torch.allclose(again, look.to_srgb(hdr), atol=0.02)


def test_a_darker_shadow_darkens_only_the_shadow():
    look, normals, albedo, travel, direct, _ = _lit_scene()
    view = torch.tensor([0.0, 0.0, -1.0]).expand(2, 4, 6, 3)
    d = look.fixed(2, "cpu", printed=False, lit=False)
    before = look.relight(d, albedo, normals, direct, travel, view, torch.zeros(2, 4, 6))
    d.shadow[:] = 0.0
    after = look.relight(d, albedo, normals, direct, travel, view, torch.zeros(2, 4, 6))
    assert torch.allclose(before[:, :2], after[:, :2], atol=1e-5) and (after[:, 2:] < before[:, 2:] - 0.02).all()


def test_the_printed_photo_lies_as_the_twins_mat_does():
    import cv2
    from sim_twin import fit_mat
    from sim_twin.rl import look
    meta = json.loads((look.ASSETS / "standard_mat.json").read_text())
    y = np.linspace(-0.25, 0.25, 41)
    xy = torch.stack([torch.full((41,), 0.2), torch.as_tensor(y, dtype=torch.float32)], -1)[None, None]
    got = look.to_srgb(look.printed(look.fixed(1, "cpu"), look.MatPhoto("cpu"), xy))[0, 0].numpy()
    texture = cv2.cvtColor(cv2.imread(str(look.ASSETS / "standard_mat.jpg")), cv2.COLOR_BGR2RGB)
    v = fit_mat.v_of(y, meta["size_m"][1], meta["y_offset_m"], meta["y_flip"])
    want = texture[np.clip(((1 - v) * len(texture)).astype(int), 0, len(texture) - 1), 900:1100].mean(1) / 255
    assert np.median(np.abs(got - want)) < 0.04


def test_training_looks_draw_every_print_and_a_reset_changes_only_its_copies():
    from sim_twin.rl import look
    g = torch.Generator().manual_seed(0)
    d = look.draw(600, "cpu", g)
    assert all(0.25 < float((d.kind == k).float().mean()) < 0.42 for k in (look.PLAIN, look.PHOTO, look.STRIPES))
    assert float(d.edges[:, -1].min()) > 1.0                        # the stripes reach across the table
    before = d.level.clone()
    d.put(torch.tensor([3, 5]), look.draw(2, "cpu", g))
    assert ((d.level != before).nonzero().flatten() == torch.tensor([3, 5])).all()


def test_alike_asks_for_the_same_moments_not_the_same_mean():
    from sim_twin.rl import real_look
    rng = np.random.default_rng(0)
    b = rng.normal(size=(60, 3))
    phase, session = np.repeat(["hover", "descent"], 30), np.tile(["a", "b"], 30)
    assert real_look.alike(2 * b + 5, b, phase, session) == pytest.approx(1.0)
    assert abs(real_look.alike(rng.normal(size=(60, 3)) + 5, b + 5, phase, session)) < 0.3      # both move, not together
    assert np.isnan(real_look.alike(np.zeros((60, 3)), b, phase, session))


def test_the_real_hovers_keep_the_hands_spacing_and_fit_picks_they_never_saw():
    """The forward test of 2026-12-26 let its fit stretch the hand (55 mm along the rows for 51), which made its gaps easier."""
    real = json.loads(spec.REAL_HOVERS.read_text())
    lay = {s["id"]: s["xy"] for s in json.loads((spec.config.DATA / "layouts.json").read_text())[real["layout"]]["spots"]}
    for a in lay:
        for b in lay:
            assert np.hypot(*np.subtract(real["spots"][a], real["spots"][b])) == pytest.approx(
                np.hypot(*np.subtract(lay[a], lay[b])), abs=0.0003)
    for seen in ("held_out", "bench_v18_v19"):
        check = real["check"][seen]
        assert check["close_from_tile_mm"][1] < 6 and abs(check["close_height_mm"][1]) < 1
        assert check["hover_from_tile_mm"][2] < real["wide_mm"]["radius"]          # training's range covers every real hover
        assert real["wide_mm"]["low"] < check["hover_height_mm"][0] and check["hover_height_mm"][2] < real["wide_mm"]["high"]


def test_a_contact_start_puts_the_true_jaws_where_it_says():
    from sim_twin.rl import real_hovers
    row = hover_pool.solve_contact([0.19, 0.02, 0.015, -0.010, 0.045, 0.002, 1])
    q = dict(zip(spec.config.JOINTS, [*row[5:10], 0.0], strict=True))
    centre, up = real_hovers.jaws(q)
    assert centre == pytest.approx([0.205, 0.010], abs=0.001) and up == pytest.approx(0.045, abs=0.001)
    low = dict(zip(spec.config.JOINTS, [*row[10:15], 0.0], strict=True))
    centre, up = real_hovers.jaws(low)
    assert np.hypot(*(centre - [0.19, 0.02])) < 0.005 and up == pytest.approx(0.003, abs=0.003)     # the close, on the raised mat
