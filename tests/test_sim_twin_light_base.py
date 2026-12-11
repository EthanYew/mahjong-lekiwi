"""sim_twin/fit_lighting.py and fit_base.py: the lights tried and the base's shape (no Isaac, no frames)."""
import numpy as np

from sim_twin import fit_base, fit_lighting


def test_every_light_tried_puts_the_same_light_on_a_level_surface():
    lights = fit_lighting.candidates()
    assert len(lights) == len(fit_lighting.AZIMUTHS) * len(fit_lighting.ELEVATIONS) * len(fit_lighting.FILL_SHARES)
    for lighting in lights.values():
        k = lighting["key"]
        level = k["intensity"] * np.sin(np.radians(k["elevation_deg"])) + lighting["fill"] * fit_lighting.DOME_PER_KEY
        assert abs(level - fit_lighting.LEVEL_KEY) < 1.0


def test_a_twin_frame_like_the_real_one_scores_zero():
    rng = np.random.default_rng(0)
    real = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    keep = np.ones((480, 640), bool)
    m = fit_lighting.compare(real, real, keep)
    assert abs(m["exposure"] - 1.0) < 1e-6 and m["shade"] < 1e-6


def test_the_wheels_sit_on_the_table_either_side_of_straight_ahead():
    p = dict(fit_base.START)
    table = -0.08
    body, left, right = fit_base.solids(p, table)
    assert np.isclose(body[:, 2].min(), table) and np.isclose(body[:, 2].max(), p["top"])
    for wheel, side in ((left, -1), (right, 1)):
        assert np.isclose(wheel[:, 2].min(), table, atol=1e-3)          # touches the table
        centre = wheel.mean(0)
        assert np.sign(centre[1] - p["cy"]) == side and centre[0] > p["cx"]
        assert np.isclose(np.hypot(centre[0] - p["cx"], centre[1] - p["cy"]), p["rho"])
