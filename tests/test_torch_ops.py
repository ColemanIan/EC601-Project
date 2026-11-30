"""Every function of cage/geometry/torch_ops.py against its numpy reference, on the same random input.

The numpy functions are tested against independent sources (tests/test_frames.py and others). These tests carry
that trust over to the PyTorch versions, which are the ones the model and the losses use.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cage.geometry import box_encoding as enc
from cage.geometry import boxes, camera, focal, frames
from cage.geometry import torch_ops as tg

RNG = np.random.default_rng(0)
K = np.array([[500.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
BOX = np.array([1.0, 2.0, 9.0, 3.9, 1.6, 1.5, -1.1])
R_A, R_B = frames.gravity_from_total3d(-0.30, 0.05), frames.gravity_from_total3d(-0.25, -0.02)


def t(array):
    return torch.as_tensor(np.asarray(array, dtype=np.float64))


def close(tensor, array, atol=1e-9):
    np.testing.assert_allclose(np.asarray(tensor), array, atol=atol)


def test_unproject_and_project():
    depth = RNG.uniform(0.5, 20.0, (48, 64))
    points = tg.unproject_depth(t(depth[None]), t(K[None]))
    close(points[0], camera.unproject_depth(depth, K)[0])
    close(tg.project_points(points, t(K[None]))[0], camera.project_points(camera.unproject_depth(depth, K)[0], K), atol=1e-6)


def test_view_plane_uv():
    close(tg.normalized_view_plane_uv(64, 48, 64 / 48, t(0.0)), focal.normalized_view_plane_uv(64, 48))
    close(tg.normalized_view_plane_uv(9, 7, 1.3, t(0.0)), focal.normalized_view_plane_uv(9, 7, aspect=1.3))


def test_rot_y_and_box_corners():
    close(tg.rot_y(t([0.7]))[0], frames.rot_y(0.7))
    close(tg.box3d_corners(t(BOX[None]))[0], boxes.box3d_corners(BOX[:3], BOX[3:6], BOX[6]))


def test_points_in_box():
    points = RNG.normal(size=(500, 3)) * 2 + BOX[:3]
    inside = tg.points_in_box(t(points), t(BOX))
    assert (np.asarray(inside) == boxes.points_in_box(points, BOX[:3], BOX[3:6], BOX[6])).all() and 0 < inside.sum() < 500


def test_gravity_and_its_inverse():
    close(tg.gravity_from_pitch_roll(t([-0.3]), t([0.1]))[0], frames.gravity_from_total3d(-0.3, 0.1))
    pitch, roll = tg.pitch_roll_from_gravity(t(R_A[None]))
    assert (float(pitch[0]), float(roll[0])) == pytest.approx(frames.pitch_roll_from_gravity(R_A))


@pytest.mark.parametrize("bins", [frames.PITCH_BINS, frames.ROLL_BINS])
def test_angle_bins(bins):
    for angle in np.linspace(bins.min() - 0.1, bins.max() + 0.1, 17):
        bin_index, residual = tg.angle_to_bin(bins, t([angle]))
        expected = frames.angle_to_bin(bins, angle)
        assert (int(bin_index[0]), float(residual[0])) == pytest.approx(expected)
        assert float(tg.angle_from_bin(bins, bin_index, residual)[0]) == pytest.approx(angle)


def test_frustum_angle_and_frame():
    box2d = np.array([[100.0, 150.0, 220.0, 260.0]])
    ray_upright = R_A @ np.linalg.inv(K) @ np.array([160.0, 205.0, 1.0])
    angle = tg.frustum_angle(t(box2d), t(K[None]), t(R_A[None]))
    assert float(angle[0]) == pytest.approx(frames.frustum_angle(ray_upright))
    points = RNG.normal(size=(1, 50, 3))
    close(tg.to_frustum_frame(t(points), angle)[0], frames.to_frustum_frame(points[0], float(angle[0])))
    close(tg.from_frustum_frame(tg.to_frustum_frame(t(points), angle), angle), points)
    close(tg.to_frustum_frame(t(ray_upright[None, None]), angle)[0, 0, 0], 0.0)          # the box's ray has no x left


def test_box_frame_changes():
    angle = t([0.4])
    in_frustum = tg.box_to_frustum_frame(t(BOX[None]), angle)
    close(in_frustum[0], enc.box_to_frustum_frame(BOX, 0.4))
    close(tg.box_from_frustum_frame(in_frustum, angle)[0], BOX)
    close(tg.box_between_upright_frames(t(BOX[None]), t(R_A[None]), t(R_B[None]))[0], frames.box_between_upright_frames(BOX, R_A, R_B))


def test_heading_and_size_encoding():
    headings = np.linspace(-7.0, 7.0, 50)
    bins, residuals = tg.encode_heading(t(headings))
    reference_bins, reference_residuals = enc.encode_heading(headings)
    assert (np.asarray(bins) == reference_bins).all()
    close(residuals, reference_residuals)
    close(tg.decode_heading(bins, residuals), enc.decode_heading(reference_bins, reference_residuals))
    template = np.array([4.0, 1.6, 1.5])
    close(tg.encode_size(t(BOX[3:6]), t(template)), enc.encode_size(BOX[3:6], template))
    close(tg.decode_size(tg.encode_size(t(BOX[3:6]), t(template)), t(template)), BOX[3:6])


@pytest.mark.parametrize("heading", [-3.0, -0.9, -np.pi / 4, 0.3, np.pi / 4, 1.7, 2.9])
def test_canonical_layout(heading):
    room = np.array([0.3, -0.2, 2.5, 5.0, 3.0, 2.6, heading])
    close(tg.canonical_layout(t(room[None]))[0], enc.canonical_layout(room))


def test_mesh_placement():
    model_points = RNG.uniform(-1, 1, (1, 200, 3)) * [0.2, 1.0, 0.5]
    close(tg.normalize_to_unit_cube(t(model_points))[0], frames.normalize_to_unit_cube(model_points[0]))
    cube = RNG.uniform(-1, 1, (1, 200, 3))
    placed = tg.place_model_points(t(cube), t(BOX[None]))
    close(placed[0], frames.place_model_points(cube[0], BOX[:3], BOX[3:6], BOX[6]))
    assert tg.points_in_box(placed[0], t(BOX + [0, 0, 0, 1e-6, 1e-6, 1e-6, 0])).all()     # a cube-filling mesh fills its box
