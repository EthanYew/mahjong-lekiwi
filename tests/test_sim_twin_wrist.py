"""The sim twin's wrist camera model (sim_twin/wrist_camera.py) and its fit's helpers: no Isaac, no sessions."""
import json

import cv2
import numpy as np
import pytest

from mahjong import config, kinematics
from sim_twin import fit_jaw_camera, fit_wrist_camera, wrist_camera, wrist_sheet


def test_the_jaw_fitted_camera_sees_the_sims_own_jaws_and_older_ones_do_not():
    m = wrist_camera.load("jaws_2026_12_10")
    assert m["own_jaws"] and set(m["joint_offsets_deg"]) == {"shoulder_lift", "elbow_flex", "wrist_flex"}
    assert not wrist_camera.load()["own_jaws"] and not wrist_camera.load("bench_frames_2026_12_04")["own_jaws"]


def test_a_jaw_silhouette_covers_a_triangle_in_front_of_the_camera_and_not_one_behind():
    lens = wrist_camera.Lens(model())
    faces = np.array([[0, 1, 2]])
    corners = np.array([[-0.03, -0.02, 0.1], [0.03, -0.02, 0.1], [0.0, 0.03, 0.1]])
    pose = np.zeros(6)                                      # the camera at the origin, looking along z
    seen = fit_jaw_camera.silhouette([(corners, faces)], pose, lens, scale=1.0)
    px = lens.project(corners)
    u, v = px.mean(0).round().astype(int)
    assert seen[v, u] and seen.sum() == pytest.approx(cv2.contourArea(px.astype(np.float32)), rel=0.05)
    assert not fit_jaw_camera.silhouette([(corners * [1, 1, -1], faces)], pose, lens, scale=1.0).any()
    assert fit_jaw_camera.iou(seen, seen) == 1.0 and fit_jaw_camera.iou(seen, ~seen) == 0.0


def test_sheet_tiles_are_carried_into_a_twin_layouts_frame(tmp_path):
    path = tmp_path / "twin.json"
    path.write_text(json.dumps({"realsense_to_sim": {"R": [[0, -1], [1, 0]], "t": [0.01, 0.02]}}))
    assert wrist_sheet.mapped([[0.2, 0.0, 5.0]], path)[0] == pytest.approx([0.01, 0.22, 95.0])
    assert wrist_sheet.mapped([[0.2, 0.0, 5.0]], None) == [[0.2, 0.0, 5.0]]


def model(k1=-0.018, k2=0.0, offsets=None):
    return {"K": np.array([[331.0, 0, 326], [0, 325, 260], [0, 0, 1]]), "dist": np.array([k1, k2]),
            "T_tool_cam": np.eye(4), "joint_offsets_deg": offsets or {}}


def test_the_stored_model_loads_and_its_lens_has_an_inverse():
    m = wrist_camera.load()
    assert m["K"].shape == (3, 3) and m["dist"].shape == (2,)
    lens = wrist_camera.Lens(m)
    assert lens.width >= wrist_camera.SIZE[0] and lens.height >= wrist_camera.SIZE[1]


def test_the_lens_projects_as_opencv_does():
    m = model()
    lens = wrist_camera.Lens(m)
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-0.08, 0.08, (50, 2)), rng.uniform(0.08, 0.2, 50)]
    cv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), m["K"], np.r_[m["dist"], 0, 0, 0])
    assert lens.project(pts) == pytest.approx(cv.reshape(-1, 2), abs=1e-6)


def test_distort_samples_the_render_where_the_lens_bends_each_pixel():
    """A point drawn in the pinhole render lands, after distort, at the pixel the real lens puts it."""
    m = model()
    lens = wrist_camera.Lens(m)
    point = np.array([[0.05, -0.03, 0.12]])
    x, y = point[0, :2] / point[0, 2]
    render = np.zeros((lens.height, lens.width, 3), np.uint8)
    u, v = lens.K_render[0, 0] * x + lens.K_render[0, 2], lens.K_render[1, 1] * y + lens.K_render[1, 2]
    cv2.circle(render, (round(u), round(v)), 6, (255, 255, 255), -1)
    frame = lens.distort(render)
    assert frame.shape == (480, 640, 3)
    ys, xs = np.nonzero(frame[..., 0] > 128)
    assert [xs.mean(), ys.mean()] == pytest.approx(lens.project(point)[0], abs=1.0)


def test_a_lens_that_folds_back_inside_the_frame_is_refused():
    with pytest.raises(ValueError, match="folds back"):
        wrist_camera.Lens(model(k1=0.062, k2=-0.098))


def test_the_camera_pose_is_fk_at_the_corrected_joints_then_the_mount():
    mount = np.eye(4)
    mount[:3, 3] = [-0.06, -0.003, 0.009]
    m = {**model(offsets={"elbow_flex": -7.35, "shoulder_lift": 7.27}), "T_tool_cam": mount}
    q = dict(config.RAISED_REST)
    T = wrist_camera.pose_base(q, m)
    p, R = kinematics.forward({**q, "elbow_flex": q["elbow_flex"] - 7.35, "shoulder_lift": q["shoulder_lift"] + 7.27})
    assert T[:3, :3] == pytest.approx(R, abs=1e-12)
    assert T[:3, 3] == pytest.approx(p + R @ mount[:3, 3], abs=1e-12)
    assert wrist_camera.corrected(q, m)["shoulder_pan"] == q["shoulder_pan"]


def test_the_jaws_cover_the_frame_only_where_the_layer_is_opaque():
    frame = np.full((4, 4, 3), 100, np.uint8)
    layer = np.zeros((4, 4, 4), np.uint8)
    layer[0, 0] = [10, 20, 30, 255]          # BGR + alpha
    out = wrist_camera.Lens.paste_jaws(frame, layer)
    assert out[0, 0].tolist() == [30, 20, 10]   # RGB
    assert (out[1:] == 100).all() and (out[0, 1:] == 100).all()


def test_the_board_fit_recovers_a_scaled_moved_square():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(20, 3))
    R = cv2.Rodrigues(np.array([0.2, -0.4, 0.1]))[0]
    B = 1.05 * A @ R.T + [0.1, -0.2, 0.3]
    s, R_fit, t = fit_wrist_camera.similarity(A, B)
    assert s == pytest.approx(1.05) and R_fit == pytest.approx(R) and t == pytest.approx([0.1, -0.2, 0.3])
