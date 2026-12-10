"""The sim twin's wrist camera: where it is for given joints, and its lens. No Isaac or OpenCV, so both venvs use it.

The model is fitted by sim_twin/fit_wrist_camera.py from checkerboard runs at bench poses and stored in
assets/wrist_camera.json. The camera's pose comes from the joints corrected by the model's offsets, through
mahjong.kinematics, then the mount: so the sim's camera is posed from the joints each frame rather than fixed to the
simulated gripper, whose pose (plain joints) the model says is a little off at bench poses (README, "Wrist camera").

Isaac renders a plain pinhole image; `Lens.distort` turns it into the real camera's 640x480 frame. A model with
`own_jaws` (fit_jaw_camera.py) sits where the camera really is on the gripper, so the sim's jaws are in the frame. The
older models don't: the sim hides its gripper from them and `Lens.paste_jaws` lays the real hover jaws over the render.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import kinematics  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
MODEL = "bench_2026_12_03"
SIZE = (640, 480)


def load(name=MODEL, path=ASSETS / "wrist_camera.json"):
    return from_fit(json.loads(Path(path).read_text())["fits"][name])


def from_fit(f):
    """A model from a stored fit (wrist_camera.json's, or a twin layout's `wrist_camera`)."""
    return {"K": np.array(f["K"], float), "dist": np.array(f["dist"][:2], float), "T_tool_cam": np.array(f["T_tool_cam"]),
            "joint_offsets_deg": f.get("joint_offsets_deg", {}), "own_jaws": f.get("own_jaws", False)}


def corrected(q, model):
    return {**q, **{j: q[j] + d for j, d in model["joint_offsets_deg"].items()}}


def pose_base(q, model):
    """The camera's pose (4x4, OpenCV axes: +z forward, +y down) in the arm's base frame, for lerobot joints q."""
    p, R = kinematics.forward(corrected(q, model))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T @ model["T_tool_cam"]


def _undistort_normalised(xd, yd, k1, k2, iterations=30):
    """The ideal (pinhole) normalised point that the lens bends to (xd, yd): x_d = x_u (1 + k1 r^2 + k2 r^4)."""
    xu, yu = xd.copy(), yd.copy()
    for _ in range(iterations):
        r2 = xu * xu + yu * yu
        scale = 1 + k1 * r2 + k2 * r2 * r2
        xu, yu = xd / scale, yd / scale
    return xu, yu


class Lens:
    """The real lens as a pinhole render plus a resample. The render (`width`, `height`, `K_render`) has the same focal
    length and covers every ray the real frame sees, with a margin."""

    def __init__(self, model, margin_px=8):
        K, (k1, k2) = model["K"], model["dist"]
        self.K, self.k1, self.k2 = K, k1, k2
        w, h = SIZE
        u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        xd, yd = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        xu, yu = _undistort_normalised(xd, yd, k1, k2)
        r2 = xu * xu + yu * yu
        back = np.hypot(xu, yu) * (1 + k1 * r2 + k2 * r2 * r2)
        if not np.allclose(back, np.hypot(xd, yd), atol=1e-4):
            raise ValueError(f"lens k1 {k1}, k2 {k2} has no inverse over the whole frame (it folds back): refit it")
        # The render: one focal length and the principal point at its centre, all a USD pinhole can be (Isaac's camera
        # ignores an off-centre point and averages fx and fy: 21 px off vertically at 640x480, 2026-12-04). The real
        # lens's own fx, fy and centre are in the resample.
        f = max(K[0, 0], K[1, 1])
        half_w = max(-xu.min(), xu.max()) * f + margin_px
        half_h = max(-yu.min(), yu.max()) * f + margin_px
        self.width, self.height = 2 * int(np.ceil(half_w)), 2 * int(np.ceil(half_h))
        self.K_render = np.array([[f, 0, self.width / 2], [0, f, self.height / 2], [0, 0, 1.0]])
        self.map_x = xu * f + self.width / 2         # where each real-frame pixel samples the render
        self.map_y = yu * f + self.height / 2

    def distort(self, render):
        """The real 640x480 frame from a pinhole render (H x W x C, the render's size), bilinear."""
        x0, y0 = np.floor(self.map_x).astype(int), np.floor(self.map_y).astype(int)
        ax, ay = (self.map_x - x0)[..., None], (self.map_y - y0)[..., None]
        x0, y0 = np.clip(x0, 0, self.width - 2), np.clip(y0, 0, self.height - 2)
        img = render.astype(np.float32)
        out = (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x0 + 1] * ax * (1 - ay) +
               img[y0 + 1, x0] * (1 - ax) * ay + img[y0 + 1, x0 + 1] * ax * ay)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    @staticmethod
    def paste_jaws(frame, layer_rgba):
        """The real jaws (sim_twin/jaw_layer.py's RGBA layer, OpenCV's BGR order) over a frame in RGB."""
        a = layer_rgba[..., 3:].astype(np.float32) / 255
        jaws = layer_rgba[..., 2::-1].astype(np.float32)           # BGR -> RGB
        return np.clip(frame * (1 - a) + jaws * a + 0.5, 0, 255).astype(np.uint8)

    def project(self, points_cam):
        """Pixels of camera-frame points through the real lens (for checks)."""
        x, y = points_cam[:, 0] / points_cam[:, 2], points_cam[:, 1] / points_cam[:, 2]
        r2 = x * x + y * y
        s = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return np.c_[self.K[0, 0] * x * s + self.K[0, 2], self.K[1, 1] * y * s + self.K[1, 2]]
