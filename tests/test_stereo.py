"""Stereo geometry, checked against NASA's real camera models for a sol 4810 pair and against synthetic scenes.
Run: uv run pytest -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "planner"))
from stereo import Cahvor, attitude, level, rectify  # noqa: E402

PAIR = json.loads((Path(__file__).parent / "fixtures/navcam_pair_sol4810.json").read_text())
LEFT, RIGHT = Cahvor.parse(PAIR["left"]["model"]), Cahvor.parse(PAIR["right"]["model"])


def ground_points(n=500, seed=0):
    """Points 2-20 m in front of the cameras, on roughly flat ground 1.9 m below them."""
    rng = np.random.default_rng(seed)
    fwd = LEFT.A * np.array([1, 1, 0])
    fwd /= np.linalg.norm(fwd)
    side = np.cross([0, 0, 1], fwd)
    d = rng.uniform(2.5, 20, n)
    s = rng.uniform(-0.3, 0.3, n) * d
    return LEFT.C + d[:, None] * fwd + s[:, None] * side + np.array([0, 0, 1.9]) + rng.normal(0, 0.2, (n, 3)) * [0, 0, 1]


def test_parse_reads_six_vectors():
    assert LEFT.C.shape == (3,) and LEFT.R.shape == (3,)
    assert np.isclose(np.linalg.norm(LEFT.A), 1, atol=1e-4)
    with pytest.raises(ValueError):
        Cahvor.parse("(1,2,3);(4,5,6)")


def test_baseline_is_curiositys_42_cm():
    assert np.linalg.norm(RIGHT.C - LEFT.C) == pytest.approx(0.4233, abs=0.001)


def test_without_distortion_cahvor_is_a_pinhole():
    cam = Cahvor(np.zeros(3), np.array([0, 0, 1.0]), np.array([1000, 0, 512.0]), np.array([0, 1000, 512.0]),
                 np.array([0, 0, 1.0]), np.zeros(3))
    px = cam.project(np.array([[0.5, -0.25, 2.0]]))[0]
    assert px == pytest.approx([512 + 1000 * 0.25, 512 - 1000 * 0.125])


def test_the_pointing_axis_lands_near_the_image_centre():
    px = LEFT.project(LEFT.C + 10 * LEFT.A)
    _, _, hc, vc = LEFT.pinhole()
    assert px == pytest.approx([hc, vc], abs=0.5)
    assert 480 < hc < 545 and 480 < vc < 545


def test_points_behind_the_camera_do_not_project():
    assert np.isnan(LEFT.project(LEFT.C - 5 * LEFT.A)).all()


@pytest.fixture(scope="module")
def rect():
    return rectify(LEFT, RIGHT, 768)


def test_rectified_axes_are_orthonormal_and_x_runs_left_to_right(rect):
    assert rect.R @ rect.R.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(rect.R) == pytest.approx(1)
    assert rect.R[0] @ (RIGHT.C - LEFT.C) == pytest.approx(rect.baseline)


def test_a_point_appears_on_the_same_row_in_both_rectified_images(rect):
    P = ground_points()
    left = rect.project_left(P)
    right = rect.project_left(P - (RIGHT.C - LEFT.C))  # same shared orientation, right camera's centre
    assert np.abs(left[:, 1] - right[:, 1]).max() < 1e-6


def test_disparity_gives_back_the_exact_3d_point(rect):
    P = ground_points()
    uv = rect.project_left(P)
    d = uv[:, 0] - rect.project_left(P - (RIGHT.C - LEFT.C))[:, 0]
    disp = np.full((rect.size, rect.size), np.nan)
    rows, cols = np.round(uv[:, 1]).astype(int), np.round(uv[:, 0]).astype(int)
    ok = (rows >= 0) & (rows < rect.size) & (cols >= 0) & (cols < rect.size)
    # exact pixel centres, so the reconstruction must match to rounding error
    P2 = []
    for (u, v), dd in zip(uv[ok], d[ok]):
        z = rect.f * rect.baseline / dd
        cam = np.array([(u - rect.c) * z / rect.f, (v - rect.c) * z / rect.f, z])
        P2.append(cam @ rect.R + rect.C_left)
    assert np.abs(np.array(P2) - P[ok]).max() < 1e-9
    assert ok.sum() > 300
    disp[rows[ok], cols[ok]] = d[ok]
    pts = rect.points(disp)
    assert np.isfinite(pts[rows[ok], cols[ok]]).all()


def test_rectification_maps_point_at_the_real_photo_pixels(rect):
    """Re-projecting a rectified pixel must sample the spot where the real camera model says that point is."""
    P = ground_points(seed=3)
    uv = rect.project_left(P)
    ok = (uv >= 0).all(1) & (uv < rect.size - 1).all(1)
    i, j = np.floor(uv[ok, 1]).astype(int), np.floor(uv[ok, 0]).astype(int)
    # the map stores, for each rectified pixel, where to sample the original photo
    want = LEFT.project(rect.C_left + np.stack([(j - rect.c) / rect.f, (i - rect.c) / rect.f, np.ones_like(i, float)], -1) @ rect.R)
    got = np.stack([rect.map_left[0][i, j], rect.map_left[1][i, j]], -1)
    assert np.abs(got - want).max() < 1e-3


def test_attitude_rotates_nose_to_heading():
    north = level(np.array([1.0, 0, 0]), 0, 0, 90)  # yaw 90: nose points east
    assert north == pytest.approx([0, 1, 0], abs=1e-12)
    R = attitude(5, -7, 123)
    assert R @ R.T == pytest.approx(np.eye(3), abs=1e-12)
    # pitching the nose up 10 degrees lifts a forward point (z is down, so z goes negative)
    assert level(np.array([1.0, 0, 0]), 0, 10, 0)[2] == pytest.approx(-np.sin(np.radians(10)))
