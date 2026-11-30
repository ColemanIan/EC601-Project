"""Tests for cage/geometry/box_encoding.py: the numbers the box head regresses. No dataset is needed."""
import numpy as np
import pytest

from cage.geometry import box_encoding as enc
from cage.geometry import boxes, frames
from cage.geometry.boxes import box3d_corners
from cage.geometry.frames import NUM_HEADING_BINS, to_frustum_frame, wrap_angle

TEMPLATE = np.array([3.9, 1.6, 1.5])


def angle2class(angle, num_class):                       # copied from frustum-pointnets/train/provider.py
    angle = angle % (2 * np.pi)
    angle_per_class = 2 * np.pi / float(num_class)
    shifted_angle = (angle + angle_per_class / 2) % (2 * np.pi)
    class_id = int(shifted_angle / angle_per_class)
    return class_id, shifted_angle - (class_id * angle_per_class + angle_per_class / 2)


def test_heading_bins_are_30_degrees_wide_and_centered_on_multiples_of_30():
    assert NUM_HEADING_BINS == 12
    for degrees, expected_bin in ((0, 0), (14.9, 0), (15.1, 1), (-14.9, 0), (-15.1, 11), (180, 6), (345.1, 0)):
        assert enc.encode_heading(np.radians(degrees))[0] == expected_bin, degrees


@pytest.mark.parametrize("heading", np.linspace(-7.0, 7.0, 57))
def test_heading_encoding_matches_frustum_pointnets_and_inverts(heading):
    bin_index, residual = enc.encode_heading(heading)
    ref_bin, ref_residual = angle2class(heading, NUM_HEADING_BINS)
    assert bin_index == ref_bin and residual * (np.pi / NUM_HEADING_BINS) == pytest.approx(ref_residual, abs=1e-12)
    assert -1.0 <= residual < 1.0
    assert enc.decode_heading(bin_index, residual) == pytest.approx(wrap_angle(heading), abs=1e-9)


def test_heading_encoding_accepts_arrays():
    headings = np.linspace(-3, 3, 11)
    bins, residuals = enc.encode_heading(headings)
    assert bins.shape == residuals.shape == (11,)
    assert np.allclose(enc.decode_heading(bins, residuals), headings)


def test_size_encoding_is_relative_to_the_template_and_inverts():
    size = np.array([4.29, 1.6, 1.35])
    residual = enc.encode_size(size, TEMPLATE)
    assert np.allclose(residual, [0.1, 0.0, -0.1])                              # +10%, 0%, -10%
    assert np.allclose(enc.decode_size(residual, TEMPLATE), size)
    assert np.allclose(enc.encode_size(TEMPLATE, TEMPLATE), 0.0)


@pytest.mark.parametrize("angle", [-0.9, 0.0, 0.4, 2.0])
def test_box_moves_into_the_frustum_frame_like_its_corners(angle):
    """Rotating the 8 corners must give the corners of the rotated box: center and heading move together."""
    box = np.array([2.0, 1.2, 9.0, 3.9, 1.6, 1.5, -1.1])
    in_frustum = enc.box_to_frustum_frame(box, angle)
    assert np.allclose(box3d_corners(in_frustum[:3], in_frustum[3:6], in_frustum[6]),
                       to_frustum_frame(box3d_corners(box[:3], box[3:6], box[6]), angle))
    back = enc.box_from_frustum_frame(in_frustum, angle)
    assert np.allclose(back[:6], box[:6]) and wrap_angle(back[6] - box[6]) == pytest.approx(0.0, abs=1e-9)


def test_frustum_frame_puts_a_centered_object_straight_ahead():
    box = np.array([3.0, 1.0, 4.0, 1.0, 1.0, 1.0, 0.0])                         # at 36.87 degrees to the right
    in_frustum = enc.box_to_frustum_frame(box, np.arctan2(3.0, 4.0))
    assert np.allclose(in_frustum[:3], [0.0, 1.0, 5.0])                         # on the +z axis, same distance


# ---------------------------------------------------------------- room layout and camera angle bins

def occupied(box7, points):
    return boxes.points_in_box(points, box7[:3], box7[3:6], box7[6])


@pytest.mark.parametrize("heading", [-3.1, -2.0, -0.9, -0.7, 0.0, 0.5, 0.8, 1.6, 2.4, 3.1, np.pi / 4, -np.pi / 4])
def test_canonical_layout_is_the_same_room_with_a_small_heading(heading):
    room = np.array([0.3, -0.2, 2.5, 5.0, 3.0, 2.6, heading])
    canonical = enc.canonical_layout(room)
    assert -np.pi / 4 <= canonical[6] < np.pi / 4
    probes = np.random.default_rng(0).uniform(-4, 6, (4000, 3))
    assert (occupied(room, probes) == occupied(canonical, probes)).all()
    assert sorted(canonical[3:5]) == [3.0, 5.0] and canonical[5] == 2.6


def test_canonical_layout_leaves_a_canonical_room_unchanged():
    room = np.array([0.0, 0.0, 3.0, 5.0, 3.0, 2.6, 0.3])
    np.testing.assert_allclose(enc.canonical_layout(room), room)
    np.testing.assert_allclose(enc.canonical_layout(enc.canonical_layout(room + [0, 0, 0, 0, 0, 0, 1.7])),
                               enc.canonical_layout(room + [0, 0, 0, 0, 0, 0, 1.7]))


@pytest.mark.parametrize("bins", [frames.PITCH_BINS, frames.ROLL_BINS])
def test_angle_bins_round_trip(bins):
    for angle in np.linspace(bins.min() - 0.2, bins.max() + 0.2, 41):
        bin_index, residual = frames.angle_to_bin(bins, angle)
        assert frames.angle_from_bin(bins, bin_index, residual) == pytest.approx(angle)
        if bins.min() <= angle < bins.max():
            assert bins[bin_index][0] <= angle < bins[bin_index][1] and abs(residual) <= 0.5


def test_angle_bin_matches_total3d_convention():
    # Total3D: pitch bins [-60, -20] and [-20, 20] degrees; -25 degrees is in bin 0 at 15/40 of a bin above its center
    bin_index, residual = frames.angle_to_bin(frames.PITCH_BINS, np.deg2rad(-25.0))
    assert bin_index == 0 and residual == pytest.approx(0.375)
