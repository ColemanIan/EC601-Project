"""Tests for cage/geometry/focal.py: focal length and depth shift of an affine-invariant point map. No dataset is needed."""
import numpy as np
import pytest

from cage.geometry import focal as F
from cage.geometry.camera import unproject_depth
from cage.geometry.frames import fov_x_degrees, moge_K_to_pixels, pixels_to_moge_K

WIDTH, HEIGHT = 320, 240
K = np.array([[280.0, 0.0, (WIDTH - 1) / 2], [0.0, 280.0, (HEIGHT - 1) / 2], [0.0, 0.0, 1.0]])


def scene_points(seed=0):
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH]
    depth = 3.0 + 0.004 * u + 0.006 * v + 0.3 * np.sin(u / 23.0) + rng.uniform(0, 0.02, (HEIGHT, WIDTH))
    return unproject_depth(depth, K)[0]


def test_view_plane_uv_has_unit_half_diagonal_and_matches_the_pixel_grid():
    uv = F.normalized_view_plane_uv(WIDTH, HEIGHT)
    assert uv.shape == (HEIGHT, WIDTH, 2)
    assert np.allclose(uv[0, 0], -uv[-1, -1])                                # symmetric about the center
    corner = uv[-1, -1] * [WIDTH / (WIDTH - 1), HEIGHT / (HEIGHT - 1)]         # the outer corner of the last pixel
    assert np.linalg.norm(corner) == pytest.approx(1.0)
    half_diagonal_px = (WIDTH ** 2 + HEIGHT ** 2) ** 0.5 / 2
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH]
    assert np.allclose(uv[..., 0] * half_diagonal_px, u - (WIDTH - 1) / 2)     # u in pixels from the center
    assert np.allclose(uv[..., 1] * half_diagonal_px, v - (HEIGHT - 1) / 2)


@pytest.mark.parametrize("scale, shift", [(1.0, 0.0), (0.37, 0.8), (2.5, -0.6)])
def test_recovers_focal_and_shift_of_a_distorted_point_map(scale, shift):
    """Distort true points the way MoGe's output is distorted, then undo it."""
    true_points = scene_points()
    affine = (true_points - [0.0, 0.0, shift]) / scale                         # unknown scale, unknown z shift
    focal, recovered_shift = F.recover_focal_shift(affine)
    assert recovered_shift * scale == pytest.approx(shift, abs=2e-3)
    assert np.allclose(F.moge_focal_to_K(focal, WIDTH, HEIGHT), K, rtol=2e-3)
    restored = (affine + [0.0, 0.0, recovered_shift]) * scale
    assert np.abs(restored - true_points).max() < 5e-3


def test_known_field_of_view_fixes_the_focal_length():
    affine = scene_points() - [0.0, 0.0, 0.5]
    focal = F.moge_focal_from_fov_x(fov_x_degrees(K, WIDTH), WIDTH, HEIGHT)
    given, shift = F.recover_focal_shift(affine, focal=focal)
    assert given == focal and shift == pytest.approx(0.5, abs=5e-3)


def test_fov_and_focal_are_consistent():
    """fov_x = 2 atan(W / (2 fx)) and the focal length relative to the half diagonal describe the same camera."""
    focal = F.moge_focal_from_fov_x(60.0, WIDTH, HEIGHT)
    K_from_focal = F.moge_focal_to_K(focal, WIDTH, HEIGHT)
    assert fov_x_degrees(K_from_focal, WIDTH) == pytest.approx(60.0)


def test_mask_restricts_the_solve_and_an_empty_mask_gives_the_identity():
    affine = scene_points() - [0.0, 0.0, 0.4]
    mask = np.zeros((HEIGHT, WIDTH), bool)
    mask[:, : WIDTH // 2] = True
    corrupted = affine.copy()
    corrupted[~mask] = 99.0                                                    # garbage outside the mask must not matter
    assert F.recover_focal_shift(corrupted, mask)[1] == pytest.approx(0.4, abs=5e-3)
    assert F.recover_focal_shift(affine, np.zeros((HEIGHT, WIDTH), bool)) == (1.0, 0.0)


def test_moge_intrinsics_round_trip_and_pixel_center_convention():
    normalized = pixels_to_moge_K(K, WIDTH, HEIGHT)
    assert normalized[0, 2] == pytest.approx(0.5) and normalized[1, 2] == pytest.approx(0.5)
    assert np.allclose(moge_K_to_pixels(normalized, WIDTH, HEIGHT), K)
