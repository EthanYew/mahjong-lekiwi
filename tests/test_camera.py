"""camera.torn: a frame whose rows jumped from the one before it (USB data lost), told from the arm's own motion.
camera.blank: a picture with nothing in it."""
import numpy as np

import pytest

from mahjong.camera import BLANK_DETAIL, blank, detail, torn


def scene(shift=0):
    """A textured view of the mat, moved `shift` px down and right (the arm's motion between two frames at 30fps)."""
    y, x = np.mgrid[0:480, 0:640]
    grey = (127 + 60 * np.sin((x + shift) / 9.0) + 40 * np.cos((y + shift) / 13.0)).astype(np.uint8)
    return np.dstack([grey] * 3)


def test_a_band_of_garbage_rows_is_torn():
    tear = scene().copy()
    tear[200:380] = np.random.default_rng(0).integers(0, 255, (180, 640, 3), dtype=np.uint8)
    assert torn(scene(), tear)


def test_rows_shifted_sideways_are_torn():
    tear = scene().copy()
    tear[150:450] = np.roll(tear[150:450], 256, axis=1)     # a lost USB packet shifts the rest of the frame along
    assert torn(scene(), tear)


def test_motion_and_a_change_in_light_are_not():
    assert not torn(scene(), scene(shift=3))
    assert not torn(scene(), np.clip(scene().astype(int) + 25, 0, 255).astype(np.uint8))


def test_nothing_to_compare_with_is_not_torn():
    assert not torn(None, scene())
    assert not torn(scene()[:240], scene())


class Live:
    """A real camera, to `blank`: no `simulated`."""


@pytest.mark.parametrize("level", [0, 4, 128, 250])
def test_a_flat_picture_is_blank_whatever_its_level_and_noise(level):
    flat = np.full((480, 640, 3), float(level))
    noise = np.random.default_rng(0).normal(0, 6, flat.shape)
    assert blank(Live(), flat.astype(np.uint8)) and blank(Live(), np.clip(flat + noise, 0, 255).astype(np.uint8))


def test_light_leaking_round_a_covered_lens_is_blank():
    y, x = np.mgrid[0:480, 0:640]
    glow = np.exp(-((x - 500) ** 2 + (y - 100) ** 2) / (2 * 260 ** 2))[..., None] * np.array([20, 30, 150])
    assert blank(Live(), (glow + 10).astype(np.uint8))


def test_the_mat_is_not_blank_in_dim_light_or_out_of_focus():
    import cv2
    mat = np.full((480, 640, 3), 60, np.uint8)
    for k in range(0, 640, 80):                         # stripes, then a tile and the jaws
        mat[:, k:k + 40] = (150, 170, 180)
    mat[160:300, 260:370] = (40, 110, 90)
    assert detail(mat) > 2 * BLANK_DETAIL
    assert not blank(Live(), (mat * 0.5).astype(np.uint8)) and not blank(Live(), cv2.GaussianBlur(mat, (0, 0), 5))


def test_a_simulated_camera_s_empty_frames_are_not_blank():
    from mahjong.sim import SimCamera
    assert not blank(SimCamera(), SimCamera().read()[1])
