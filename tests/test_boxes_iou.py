"""Tests for the 3D intersection over union in cage/geometry/boxes.py. No dataset is needed.

Three kinds of evidence: cases whose answer follows from arithmetic, properties every IoU must have, and a
Monte Carlo estimate that shares no code with the polygon clipping.
"""
import numpy as np
import pytest

from cage.geometry.boxes import box2d_iou, box3d_iou, box7_from_dict, box7_to_dict, clip_polygon, points_in_box, polygon_area

CAR = np.array([1.0, 1.5, 12.0, 4.0, 1.6, 1.5, 0.3])            # box7: center, (l, w, h), heading


def test_polygon_area_and_clipping_of_two_squares():
    square = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=float)
    assert polygon_area(square) == pytest.approx(4.0) and polygon_area(square[::-1]) == pytest.approx(4.0)
    assert polygon_area(clip_polygon(square, square + [1.0, 1.0])) == pytest.approx(1.0)       # a 1 x 1 overlap
    assert polygon_area(clip_polygon(square, square[::-1] + [1.0, 0.0])) == pytest.approx(2.0)  # winding does not matter
    assert len(clip_polygon(square, square + [5.0, 0.0])) == 0                                  # disjoint


def test_identical_boxes_have_iou_one():
    assert box3d_iou(CAR, CAR) == pytest.approx(1.0)


def test_shift_along_the_length_axis():
    """A box moved by d along its own length overlaps on (l - d) of its length: IoU = (l - d) / (l + d)."""
    length, shift = CAR[3], 0.2
    moved = CAR.copy()
    moved[:3] += shift * np.array([np.cos(CAR[6]), 0.0, -np.sin(CAR[6])])
    assert box3d_iou(CAR, moved) == pytest.approx((length - shift) / (length + shift))
    assert (4.0 - 0.2) / (4.0 + 0.2) == pytest.approx(0.905, abs=1e-3)                          # the plan's example


def test_box_twice_as_large_has_iou_one_eighth():
    big = CAR.copy()
    big[3:6] *= 2
    assert box3d_iou(CAR, big) == pytest.approx(1 / 8)


def test_vertical_offset_reduces_only_the_height_overlap():
    raised = CAR.copy()
    raised[1] -= 0.5                                                                            # y points down
    height = CAR[5]
    assert box3d_iou(CAR, raised) == pytest.approx((height - 0.5) / (height + 0.5))
    raised[1] -= 5.0
    assert box3d_iou(CAR, raised) == 0.0


def test_half_turn_is_the_same_box_and_quarter_turn_of_a_square_too():
    turned = CAR.copy()
    turned[6] += np.pi
    assert box3d_iou(CAR, turned) == pytest.approx(1.0)
    square = np.array([0.0, 0.0, 5.0, 2.0, 2.0, 1.0, 0.4])
    quarter = square.copy()
    quarter[6] += np.pi / 2
    assert box3d_iou(square, quarter) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(6))
def test_iou_is_symmetric_bounded_and_matches_monte_carlo(seed):
    rng = np.random.default_rng(seed)
    a = np.concatenate([rng.uniform(-1, 1, 3), rng.uniform(1, 4, 3), rng.uniform(-np.pi, np.pi, 1)])
    b = np.concatenate([a[:3] + rng.uniform(-1, 1, 3), rng.uniform(1, 4, 3), rng.uniform(-np.pi, np.pi, 1)])
    iou = box3d_iou(a, b)
    assert 0.0 <= iou <= 1.0 and iou == pytest.approx(box3d_iou(b, a))
    points = rng.uniform(-6, 6, (400000, 3))                                                    # independent estimate
    in_a, in_b = points_in_box(points, a[:3], a[3:6], a[6]), points_in_box(points, b[:3], b[3:6], b[6])
    assert iou == pytest.approx((in_a & in_b).sum() / max((in_a | in_b).sum(), 1), abs=0.02)


def test_box2d_iou_and_box7_round_trip():
    assert box2d_iou([0, 0, 2, 2], [1, 1, 3, 3]) == pytest.approx(1 / 7)
    assert box2d_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0
    assert np.allclose(box7_from_dict(box7_to_dict(CAR)), CAR)
