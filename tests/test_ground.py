"""End-to-end check of the stereo ground analysis on synthetic scenes where the answer is known.

A stereo pair is rendered by ray tracing: two pinhole cameras 42 cm apart, 1.9 m above textured ground, looking
20 degrees down. The same code as the app then matches the pair, builds 3D points, finds the ground and measures
rocks and slopes.
Run: uv run pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "planner"))
import ground  # noqa: E402
from stereo import Rectified, disparity, level  # noqa: E402

SIZE = 512
F = 612.0          # focal length for a 45 degree field of view at 512 px
BASE = 0.4233
DOWN = np.radians(20)


def camera():
    # rectified frame rows: x right (baseline), y down the image, z forward. Rover frame: x fwd, y right, z down.
    z = np.array([np.cos(DOWN), 0, np.sin(DOWN)])
    x = np.array([0.0, 1.0, 0.0])
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    C = np.array([1.0, 0.0, -1.9])
    return Rectified(SIZE, F, (SIZE - 1) / 2, R, C, BASE, None, None)


def texture(a, b):
    """Fine random texture over the ground, so the stereo matcher has something to lock onto."""
    rng = np.random.default_rng(7)
    tile = rng.integers(40, 215, (512, 512)).astype(np.float32)
    i = np.floor(a * 40).astype(int) % 512
    j = np.floor(b * 40).astype(int) % 512
    return tile[i, j]


def render(rect, centre, slope_deg=0.0, rock=None):
    """Grey image seen from camera centre `centre`. Ground: z = -tan(slope) * y (tilted sideways, rising to the
    right). Rock: an axis-aligned box ((x0, y0), (x1, y1), height) standing on the ground."""
    u, v = np.meshgrid(np.arange(SIZE, dtype=float), np.arange(SIZE, dtype=float))
    d = np.stack([(u - rect.c) / rect.f, (v - rect.c) / rect.f, np.ones_like(u)], -1) @ rect.R
    k = np.tan(np.radians(slope_deg))
    # ray: P = centre + t d; ground plane z + k y = 0
    t = -(centre[2] + k * centre[1]) / (d[..., 2] + k * d[..., 1])
    t = np.where(t > 0, t, np.inf)
    img = np.zeros((SIZE, SIZE), np.float32)
    hitp = centre + t[..., None] * d
    ok = np.isfinite(t)
    img[ok] = texture(hitp[ok][:, 0], hitp[ok][:, 1])
    if rock is not None:
        (x0, y0), (x1, y1), h = rock
        lo, hi = np.array([x0, y0, -h]), np.array([x1, y1, 0.0])
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1 / d
        t1, t2 = (lo - centre) * inv, (hi - centre) * inv
        near = np.nanmax(np.minimum(t1, t2), -1)
        far = np.nanmin(np.maximum(t1, t2), -1)
        box = (far >= near) & (near > 0) & (near < t)
        p = centre + near[..., None] * d
        img[box] = texture(p[box][:, 0] + 3 * p[box][:, 2], p[box][:, 1] - 2 * p[box][:, 2])
    return np.clip(img, 1, 255).astype(np.uint8)


def analyse(slope_deg=0.0, rock=None):
    rect = camera()
    right_c = rect.C_left + rect.R[0] * BASE
    left = render(rect, rect.C_left, slope_deg, rock)
    right = render(rect, right_c, slope_deg, rock)
    d = disparity(left, right, rect.f, rect.baseline)
    pts = rect.points(d)
    lvl = level(pts, 0, 0, 0)
    return ground.check(pts, lvl, level(rect.C_left, 0, 0, 0), SIZE)


def test_flat_ground_has_no_rocks_and_no_tilt():
    g = analyse()
    assert g.coverage > 0.4
    assert g.rocks == []
    assert g.tilt_deg == pytest.approx(0, abs=1.0)
    assert np.nanmedian(np.abs(g.height)) < 0.03


def test_a_30cm_rock_5m_ahead_is_found_and_measured():
    g = analyse(rock=((5.5, -0.3), (6.0, 0.3), 0.30))  # 5.5 m from the rover's centre = 4.5 m from the camera
    assert len(g.rocks) == 1
    rock = g.rocks[0]
    assert rock.height_m == pytest.approx(0.30, abs=0.06)
    assert rock.distance_m == pytest.approx(4.6, abs=0.4)
    assert not rock.hazard
    assert abs(rock.east_m) < 0.3  # straight ahead


def test_a_60cm_rock_is_a_hazard():
    g = analyse(rock=((6.0, 0.5), (6.6, 1.2), 0.60))
    assert len(g.rocks) == 1
    assert g.rocks[0].height_m == pytest.approx(0.60, abs=0.08)
    assert g.rocks[0].hazard
    assert g.rocks[0].east_m > 0.3  # to the right


def test_tilted_ground_measures_its_slope_and_is_not_a_rock():
    g = analyse(slope_deg=12)
    assert g.tilt_deg == pytest.approx(12, abs=1.5)
    assert np.nanmedian(g.slope) == pytest.approx(12, abs=2)
    assert g.rocks == []


def test_points_on_the_rover_body_are_masked_and_ground_never_is():
    deck = np.array([[0.0, 0.0, -1.1], [-1.7, 0.3, -1.0], [1.2, 0.0, -0.4]])   # deck, power source, a front wheel
    ground_pts = np.array([[3.0, 0.0, 0.0], [2.0, 1.6, 0.0], [-3.0, -2.0, 0.05]])
    assert ground.in_rover(deck).all()
    assert not ground.in_rover(ground_pts).any()
