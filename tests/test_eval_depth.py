"""Tests for cage/eval/depth.py: cases whose answers follow from arithmetic. No dataset is needed."""
import numpy as np
import pytest

from cage.eval import depth as D


@pytest.fixture
def gt():
    rng = np.random.default_rng(0)
    depth = rng.uniform(2.0, 40.0, (40, 60))
    depth[:5] = 0.0                                             # rows without ground truth
    return depth


def test_prediction_equal_to_ground_truth_scores_perfectly(gt):
    metrics = D.depth_metrics(gt, gt)
    for name, value in metrics.items():
        expected = 1.0 if name == "coverage" or "delta" in name else 0.0
        assert value == pytest.approx(expected, abs=1e-9), name


def test_depth_times_1p1(gt):
    """A prediction 10% too large everywhere: a pure scale error."""
    metrics = D.depth_metrics(gt * 1.1, gt)
    assert metrics["metric/abs_rel"] == pytest.approx(0.1)
    assert metrics["kitti/abs_rel"] == pytest.approx(0.1) and metrics["kitti/sq_rel"] == pytest.approx(0.01)
    assert metrics["kitti/silog"] == pytest.approx(0.0, abs=1e-7)             # scale-invariant by construction
    assert metrics["kitti/log_mae"] == pytest.approx(np.log(1.1))
    assert metrics["metric/delta1"] == 1.0                                    # 1.1 < 1.25
    assert metrics["scale/abs_rel"] == pytest.approx(0.0, abs=1e-9)           # removed by the scale alignment
    assert metrics["affine/abs_rel"] == pytest.approx(0.0, abs=1e-9)


def test_depth_plus_half_a_meter_is_removed_only_by_the_affine_alignment(gt):
    metrics = D.depth_metrics(np.where(gt > 0, gt + 0.5, 0.0), gt)
    assert metrics["kitti/mae"] == pytest.approx(0.5) and metrics["kitti/rmse"] == pytest.approx(0.5)
    assert metrics["scale/abs_rel"] > 1e-3
    assert metrics["affine/abs_rel"] == pytest.approx(0.0, abs=1e-9)


def test_the_two_squared_relative_errors_differ():
    gt, pred = np.full((4, 4), 10.0), np.full((4, 4), 12.0)
    assert D.kitti_depth_errors(pred, gt)["sq_rel"] == pytest.approx((2 / 10) ** 2)          # devkit: mean((e / gt)^2)
    assert D.eigen_depth_metrics(pred, gt)["sq_rel_eigen"] == pytest.approx(2 ** 2 / 10)     # Eigen: mean(e^2 / gt), meters


def test_inverse_depth_errors_and_delta_thresholds():
    gt, pred = np.full((2, 2), 10.0), np.full((2, 2), 15.0)
    kitti = D.kitti_depth_errors(pred, gt)
    assert kitti["imae"] == pytest.approx(1 / 30) and kitti["irmse"] == pytest.approx(1 / 30)    # |1/10 - 1/15|
    eigen = D.eigen_depth_metrics(pred, gt)
    assert (eigen["delta1"], eigen["delta2"], eigen["delta3"]) == (0.0, 1.0, 1.0)            # ratio 1.5: above 1.25, below 1.5625


def test_pixels_without_a_prediction_lower_the_coverage_not_the_error(gt):
    pred = gt.copy()
    pred[:, :30] = 0.0
    metrics = D.depth_metrics(pred, gt)
    assert metrics["coverage"] == pytest.approx(0.5) and metrics["metric/abs_rel"] == pytest.approx(0.0, abs=1e-12)
    assert D.depth_metrics(np.zeros_like(gt), gt) == {"coverage": 0.0}


def test_point_metrics():
    gt = np.random.default_rng(1).uniform(1, 5, (10, 10, 3))
    valid = np.ones((10, 10), bool)
    assert D.point_metrics(gt, gt, valid) == {"rel_point": 0.0, "delta_point": 1.0}
    scaled = D.point_metrics(gt * 1.1, gt, valid)
    assert scaled["rel_point"] == pytest.approx(0.1, abs=1e-6) and scaled["delta_point"] == 1.0


def test_mean_of_dicts_averages_each_key_over_the_images_that_have_it():
    assert D.mean_of_dicts([{"a": 1.0, "b": 2.0}, {"a": 3.0}]) == {"a": 2.0, "b": 2.0}


@pytest.mark.parametrize("name", ["metric/abs_rel", "kitti/rmse", "kitti/silog"])
def test_error_grows_with_noise(gt, name):
    """More noise must never give a better score: a bump in this curve would mean a bug (plan task E5.2)."""
    rng = np.random.default_rng(2)
    noise = rng.normal(size=gt.shape)
    values = [D.depth_metrics(np.where(gt > 0, gt * np.exp(level * noise), 0.0), gt)[name] for level in (0.001, 0.01, 0.05, 0.2)]
    assert values == sorted(values)
