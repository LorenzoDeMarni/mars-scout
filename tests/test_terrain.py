"""Checks the terrain layers on synthetic surfaces where the right answer is known.
Run: uv run pytest -q
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "planner"))
from terrain import build_layers, fit_planes, max_step, patches  # noqa: E402


def ramp(deg, size=40):
    """A plane tilted `deg` degrees, rising toward +x, sampled every 1 m."""
    x = np.arange(size, dtype=np.float32)
    return np.tile(x * math.tan(math.radians(deg)), (size, 1))


def interior(a, pad=2):
    return a[pad:-pad, pad:-pad]


@pytest.mark.parametrize("deg", [0, 5, 15, 24, 40])
def test_plane_slope_is_exact_on_a_ramp(deg):
    layers = build_layers(ramp(deg), 1.0, 4, 6, slope_limit=25, step_limit=0.65)
    s = interior(layers.slope_deg, 1)
    assert np.allclose(s, deg, atol=1e-3)
    assert np.allclose(interior(layers.rough_m, 1), 0, atol=1e-4)


def test_slope_direction_does_not_matter():
    a = ramp(12)
    for surface in (a, a.T, a[::-1], a[:, ::-1]):
        s, _, _, step = fit_planes(patches(surface, 4, 6)[1:-1, 1:-1], 1.0)
        assert np.allclose(step, 0, atol=1e-4)  # a steady slope is not a step
        assert np.allclose(s, 12, atol=1e-3)


def test_steep_ground_is_blocked_and_gentle_ground_is_not():
    assert interior(build_layers(ramp(30), 1.0, 4, 6, 25, 0.65).blocked, 1).all()
    assert not interior(build_layers(ramp(10), 1.0, 4, 6, 25, 0.65).blocked, 1).any()


def test_a_ledge_is_found_and_blocked():
    dem = np.zeros((40, 40), np.float32)
    dem[:, 21:] = 1.0  # a 1 m ledge between columns 20 and 21
    layers = build_layers(dem, 1.0, 4, 6, 25, 0.65)
    # with the patch's tilt removed, a sharp 1 m ledge reads as roughly three quarters of its height
    # (0.74 m when it is centred in the patch, a little more when it isn't); border cells are NaN
    assert 0.7 < np.nanmax(layers.step_m) < 0.8
    assert layers.blocked[:, 5].all()           # the cells whose patches contain the ledge
    assert not layers.blocked[3:-3, 1].any()    # flat ground well away from it


def test_bumpy_ground_is_rougher_than_smooth_ground():
    rng = np.random.default_rng(0)
    smooth = ramp(8)
    bumpy = smooth + rng.normal(0, 0.1, smooth.shape).astype(np.float32)
    r_smooth = interior(build_layers(smooth, 1.0, 4, 6, 25, 0.65).rough_m, 1).mean()
    r_bumpy = interior(build_layers(bumpy, 1.0, 4, 6, 25, 0.65).rough_m, 1).mean()
    assert r_smooth < 1e-4 < 0.05 < r_bumpy < 0.15


def test_missing_data_blocks_the_cell():
    dem = ramp(5)
    dem[17:19, 17:19] = np.nan
    layers = build_layers(dem, 1.0, 4, 6, 25, 0.65)
    assert layers.blocked[4, 4]
    assert np.isnan(layers.slope_deg[4, 4])


def test_clearance_grows_away_from_a_wall():
    dem = np.zeros((80, 80), np.float32)
    dem[:, :4] = 10.0  # a cliff along the left edge
    c = build_layers(dem, 1.0, 4, 6, 25, 0.65).clearance_m
    row = c[10]
    assert row[0] == 0
    assert all(row[i] < row[i + 1] for i in range(1, 10))


def test_max_step_ignores_diagonal_neighbours_only_in_count():
    p = np.zeros((1, 1, 3, 3), np.float32)
    p[0, 0, 2, 2] = 0.4
    assert max_step(p)[0, 0] == pytest.approx(0.4)
