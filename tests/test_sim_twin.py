"""The twin's scene numbers (sim_twin/spec.py) and its mat texture: no Isaac needed."""
import json

import numpy as np
import pytest

from mahjong import config
from sim_twin import make_mat, spec


def test_the_table_comes_out_level_in_the_world():
    for x, y in [(0.0, 0.0), (0.142, 0.141), (0.192, -0.165), (0.3, 0.2)]:
        world = spec.base_to_world([x, y, config.table_z(x, y)])
        assert world[2] == pytest.approx(0.0, abs=1e-9)
    assert spec.base_rotation() @ spec.table_normal_base() == pytest.approx([0, 0, 1], abs=1e-12)


def test_the_base_rotation_is_a_rotation_and_its_quaternion_matches():
    R = spec.base_rotation()
    assert R @ R.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)
    w, x, y, z = spec.quat_wxyz(R)
    rebuilt = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    assert rebuilt == pytest.approx(R, abs=1e-6)


def test_each_spot_s_tile_rests_on_the_table_under_its_spot():
    spots = spec.spots()
    assert [s["id"] for s in spots] == [f"S{i}" for i in range(1, 15)]
    for s in spots:
        assert s["world_pos"][2] == pytest.approx(spec.TILE_SIZE_M[2] / 2)
        x, y = s["base_xy"]
        under = spec.base_to_world([x, y, config.table_z(x, y)])
        assert s["world_pos"][:2] == pytest.approx(under[:2].tolist(), abs=1e-9)
        assert abs(s["world_yaw"]) < 0.01


def test_spacing_on_the_table_matches_the_layout():
    """even-hand14 is 51 mm along a row and 50 mm between rows, measured on the real table."""
    by_id = {s["id"]: np.array(s["world_pos"]) for s in spec.spots()}
    along_row = np.linalg.norm(by_id["S1"] - by_id["S3"])
    between_rows = np.linalg.norm(by_id["S1"] - by_id["S2"])
    assert along_row == pytest.approx(0.051, abs=0.0005)
    # the layout's 50 mm is in the base frame's x; on the pitched-up table the same spots are a little further apart
    assert between_rows == pytest.approx(0.050 / spec.table_normal_base()[2], abs=0.0005)


def test_the_tile_is_the_measured_one():
    assert spec.TILE_SIZE_M == (0.035, 0.026, 0.020)
    assert spec.TILE_MASS_KG == 0.040
    assert 0 < spec.BACK_LAYER_M < spec.TILE_SIZE_M[2]


def test_the_scene_spec_is_plain_json():
    json.dumps(spec.scene_spec())


def test_the_mat_texture_covers_its_range_at_its_scale():
    photo = np.zeros((4032, 2268, 3), np.uint8)
    photo[::50] = 255                                       # stripes across the photo's height
    texture, size_m = make_mat.make(photo)
    length = spec.MAT_X_RANGE_M[1] - spec.MAT_X_RANGE_M[0]
    assert size_m[0] == pytest.approx(length, abs=0.001)
    trimmed_mm = (4032 - 2 * make_mat.EDGE_TRIM_PX) / spec.MAT_PHOTO_PX_PER_MM
    assert size_m[1] * 1000 == pytest.approx(trimmed_mm, abs=1)
    assert texture.shape[1] == round(length * 1000 * spec.MAT_TEXTURE_PX_PER_MM)


def test_the_committed_mat_matches_its_metadata():
    meta = json.loads((make_mat.ASSETS / "standard_mat.json").read_text())
    assert meta["x_range_m"] == list(spec.MAT_X_RANGE_M)
    assert meta["px_per_mm"] == spec.MAT_TEXTURE_PX_PER_MM


def test_the_stripe_fit_finds_a_known_direction_and_offset():
    from sim_twin import fit_mat
    rng = np.random.default_rng(1)
    prof = rng.uniform(0, 255, (400, 3)).repeat(4, axis=0)        # stripes 4 rows wide
    width = 0.42
    y = rng.uniform(-0.15, 0.15, 5000)
    real = fit_mat.colour_at(prof, fit_mat.v_of(y, width, 0.0205, True)) * 0.6 + 20 + rng.normal(0, 5, (len(y), 3))
    scores = {(f, float(o)): fit_mat.score(y, real, prof, width, o, f) for f in (False, True) for o in fit_mat.OFFSETS_M}
    assert max(scores, key=scores.get) == (True, 0.0205)


def test_the_texture_mirrors_past_its_edges_and_flips_as_usd_does():
    from sim_twin import fit_mat
    y0 = spec.MAT_Y_CENTRE_M - 0.2
    assert fit_mat.v_of([y0, y0 + 0.1, y0 + 0.2, y0 + 0.3], 0.2, tex_y0=y0) == pytest.approx([0.0, 0.5, 1.0, 0.5])
    assert fit_mat.v_of([y0 - 0.05], 0.2, tex_y0=y0, flip=True) == pytest.approx([0.75])


def test_the_tile_is_a_closed_rounded_box_in_two_layers():
    from sim_twin import tile_mesh
    size, r = spec.TILE_SIZE_M, spec.TILE_EDGE_RADIUS_M
    points, normals, quads, _ = tile_mesh.rounded_box(size, r, size[2] / 2 - spec.BACK_LAYER_M)
    assert np.allclose(np.abs(points).max(axis=0) * 2, size)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    a, b, c = (points[quads[:, k]] for k in range(3))
    outward = np.einsum("ij,ij->i", np.cross(b - a, c - a), normals[quads].mean(axis=1))
    assert (outward > 0).all()                                  # every quad faces out: no holes in the shading
    corner = np.array(size) / 2
    assert np.linalg.norm(points - corner, axis=1).min() == pytest.approx(r * (np.sqrt(3) - 1), abs=1e-4)   # rounded
    parts = tile_mesh.layers(size, r, spec.BACK_LAYER_M)
    seam = size[2] / 2 - spec.BACK_LAYER_M
    assert parts["back"][0][:, 2].min() == pytest.approx(seam) and parts["face"][0][:, 2].max() == pytest.approx(seam)
    assert len(parts["back"][2]) + len(parts["face"][2]) == len(quads)
    assert all(q.max() < len(p) for p, _, q in parts.values())


def test_the_stripe_fit_command_reads_a_session_and_writes_the_json(tmp_path, monkeypatch):
    import cv2

    from sim_twin import fit_mat, probe
    layout = {"table_plane": [-0.0625, -0.125, -0.014],
              "wrist_camera": {"K": [[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]], "dist": [0.0, 0.0],
                               "T_tool_cam": np.eye(4).tolist()}}
    layout["wrist_camera"]["T_tool_cam"][2][3] = -0.12
    (tmp_path / "layout.json").write_text(json.dumps(layout))
    q = [config.REST_POSE[j] for j in config.JOINTS]
    q[1], q[2], q[3] = -20.0, 20.0, 80.0
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    for name in fit_mat.REFERENCES:
        d = tmp_path / name / "001"
        d.mkdir(parents=True)
        np.savez(d / "act_trace.npz", state=np.array([q], np.float32))
        cv2.imwrite(str(d / "wrist_0000.jpg"), frame)
        (tmp_path / name / "events.jsonl").write_text(json.dumps(
            {"type": "attempt", "policy": probe.POLICY, "spot": "S1", "attempt_dir": "001"}) + "\n")
    meta = tmp_path / "standard_mat.json"
    meta.write_text((fit_mat.ASSETS / "standard_mat.json").read_text())
    monkeypatch.setattr(fit_mat, "MAT_JSON", meta)
    monkeypatch.setattr(fit_mat, "OFFSETS_M", np.array([0.0, 0.01]))
    monkeypatch.setattr("sys.argv", ["fit_mat", "--sessions", str(tmp_path), "--layout", str(tmp_path / "layout.json")])
    fit_mat.main()
    got = json.loads(meta.read_text())
    assert got["y_offset_m"] in (0.0, 0.01) and got["stripe_fit"]["frames"] == 2


def test_lift_outcomes_calls_an_edge_pinch_precarious_not_empty():
    """The bench reads a tile pinched off centre as empty (the jaws close to their command); the sim knows it rose."""
    from sim_twin import twin
    attempts = [
        {"spot": "S1", "success": True, "grasp_step": 90, "truth": {"lifted_mm": 94.0}},
        {"spot": "S2", "success": False, "grasp_step": 90, "truth": {"lifted_mm": 67.5}},   # lifted, called a miss
        {"spot": "S3", "success": False, "truth": {"lifted_mm": 0.0}},       # never closed: no offset of its own
        {"spot": "S3", "success": True, "grasp_step": 90, "truth": {"lifted_mm": 105.0}},   # lifted, 8 mm off centre
        {"spot": "S11", "success": False, "grasp_step": 90, "truth": {"lifted_mm": 0.0}},   # a real miss
        {"spot": "S5", "success": True, "grasp_step": 90, "truth": None},    # no truth: left out
    ]
    out = twin.lift_outcomes(attempts, {"S1": [(0.0, 1.0)], "S3": [(0.0, -8.0)]})
    assert [(o["spot"], o["lifted"], o["precarious"]) for o in out] == [
        ("S1", True, False), ("S2", True, True), ("S3", False, False), ("S3", True, True), ("S11", False, False)]
