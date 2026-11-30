"""Tests for cage/eval/boxes3d.py: average precision and box errors on hand-made detections. No dataset is needed."""
import numpy as np
import pytest

from cage.eval.boxes3d import average_precision, box_errors, detection_ap, evaluate_boxes, match_detections

BOX = np.array([0.0, 1.0, 10.0, 4.0, 1.6, 1.5, 0.3])


def shifted(dx):
    box = BOX.copy()
    box[0] += dx
    return box


def test_average_precision_of_perfect_and_empty_detections():
    assert average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1.0)
    assert average_precision([], [], 2) == 0.0
    assert np.isnan(average_precision([0.5], [False], 0))                     # a class with no ground truth has no AP


def test_average_precision_by_hand():
    """Scores sorted: TP, FP, TP with 2 objects. Precision 1, 1/2, 2/3 at recall 1/2, 1/2, 1.
    Envelope: 1 up to recall 1/2, then 2/3. Area = 0.5 * 1 + 0.5 * 2/3 = 5/6."""
    assert average_precision([0.9, 0.8, 0.7], [True, False, True], 2) == pytest.approx(5 / 6)
    # 11 points 0, 0.1, ..., 1: six of them (0 to 0.5) see precision 1, five see 2/3.
    assert average_precision([0.9, 0.8, 0.7], [True, False, True], 2, recall_points=11) == pytest.approx((6 + 5 * 2 / 3) / 11)
    # 40 points 1/40, ..., 1: twenty see precision 1, twenty see 2/3.
    assert average_precision([0.9, 0.8, 0.7], [True, False, True], 2, recall_points=40) == pytest.approx((20 + 20 * 2 / 3) / 40)


def test_order_of_the_input_does_not_matter():
    assert average_precision([0.7, 0.9, 0.8], [True, True, False], 2) == pytest.approx(5 / 6)


def test_a_ground_truth_box_is_matched_once():
    """Two detections on one object: the higher score is the true positive, the other a false positive."""
    detections = [("img", 0.6, shifted(0.05)), ("img", 0.9, shifted(0.0))]
    scores, hits, matched = match_detections(detections, {"img": [BOX]}, 0.25)
    assert scores == [0.9, 0.6] and hits == [True, False] and matched == [("img", 0), None]
    assert detection_ap(detections, {"img": [BOX]}, 0.25) == pytest.approx(1.0)       # recall 1 is reached at precision 1


def test_detections_are_matched_within_their_own_image_only():
    detections = [("a", 0.9, BOX)]
    assert detection_ap(detections, {"b": [BOX]}, 0.25) == 0.0


def test_threshold_decides_a_shifted_box():
    """A 4 m long box moved 1 m along its own length has IoU (4 - 1) / (4 + 1) = 0.6."""
    moved = BOX.copy()
    moved[:3] += 1.0 * np.array([np.cos(BOX[6]), 0.0, -np.sin(BOX[6])])
    detections = [("img", 0.9, moved)]
    assert detection_ap(detections, {"img": [BOX]}, 0.5) == pytest.approx(1.0)
    assert detection_ap(detections, {"img": [BOX]}, 0.7) == 0.0


def test_box_errors_in_physical_units():
    pred = BOX.copy()
    pred[:3] += [0.3, 0.0, 0.4]
    pred[3:6] *= [1.1, 1.0, 0.9]
    pred[6] += np.radians(30)
    errors = box_errors(pred, BOX)
    assert errors["center_m"] == pytest.approx(0.5)
    assert errors["size_pct"] == pytest.approx(100 * (0.1 + 0.0 + 0.1) / 3)
    assert errors["heading_deg"] == pytest.approx(30.0) and errors["heading_flip_deg"] == pytest.approx(30.0)


def test_heading_error_of_a_reversed_box():
    pred = BOX.copy()
    pred[6] += np.pi - np.radians(10)
    errors = box_errors(pred, BOX)
    assert errors["heading_deg"] == pytest.approx(10.0) and errors["heading_flip_deg"] == pytest.approx(170.0)


def test_evaluate_boxes_reports_per_class_ap_their_mean_and_matched_errors():
    detections = {"chair": [("a", 0.9, BOX)], "table": [("a", 0.8, shifted(50.0))]}
    truths = {"chair": {"a": [BOX]}, "table": {"a": [BOX]}}
    out = evaluate_boxes(detections, truths, ["chair", "table", "bed"], iou_thresholds=(0.25,))
    assert out["ap0.25/chair"] == pytest.approx(1.0) and out["ap0.25/table"] == 0.0 and np.isnan(out["ap0.25/bed"])
    assert out["map0.25"] == pytest.approx(0.5)                               # the mean skips classes without ground truth
    assert out["matched/center_m"] == pytest.approx(0.0)
