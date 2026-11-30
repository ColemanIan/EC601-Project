"""Tests for cage/geometry/alignment.py. No dataset is needed.

The solvers minimize a sum of absolute errors. Minimizing a sum of absolute values under linear constraints is a
linear program, so scipy's linear-programming solver gives an independent answer to compare with.
"""
import numpy as np
import pytest
from scipy.optimize import linprog

from cage.geometry.alignment import align_points_scale_z_shift, align_scale, align_scale_shift


def l1_optimum(design, target, weight):
    """min over theta of sum_i w_i |design_i . theta - target_i|, solved as a linear program -> (theta, loss)."""
    n, k = design.shape
    cost = np.concatenate([np.zeros(k), weight])                            # variables: theta, then one slack e_i per term
    upper = np.block([[design, -np.eye(n)], [-design, -np.eye(n)]])        # design.theta - e <= target, and the mirror
    result = linprog(cost, A_ub=upper, b_ub=np.concatenate([target, -target]), bounds=[(None, None)] * k + [(0, None)] * n)
    return result.x[:k], result.fun


@pytest.mark.parametrize("seed", range(5))
def test_align_scale_is_the_l1_optimum(seed):
    rng = np.random.default_rng(seed)
    x, w = rng.uniform(0.5, 10, 60), rng.uniform(0.1, 2, 60)
    y = 1.7 * x + rng.normal(0, 0.3, 60)
    y[:5] += 40                                                             # outliers
    scale, loss = align_scale(x, y, w)
    _, best = l1_optimum(x[:, None], y, w)
    assert loss == pytest.approx(best, rel=1e-6)
    assert abs(scale - 1.7) < 0.1                                           # the outliers did not move it


def test_align_scale_recovers_an_exact_factor_and_ignores_zero_weights():
    x = np.linspace(1, 5, 20)
    y = 3.0 * x
    y[3] = -100.0
    weight = np.ones(20)
    weight[3] = 0.0
    assert align_scale(x, y, weight) == pytest.approx((3.0, 0.0))
    assert align_scale(x, y, np.zeros(20)) == (1.0, 0.0)


@pytest.mark.parametrize("seed", range(5))
def test_align_scale_shift_is_the_l1_optimum(seed):
    rng = np.random.default_rng(seed)
    x, w = rng.uniform(0.5, 10, 50), rng.uniform(0.1, 2, 50)
    y = 0.8 * x + 2.5 + rng.normal(0, 0.2, 50)
    scale, shift = align_scale_shift(x, y, w)
    _, best = l1_optimum(np.stack([x, np.ones(50)], 1), y, w)
    assert np.sum(w * np.abs(scale * x + shift - y)) == pytest.approx(best, rel=1e-6)


@pytest.mark.parametrize("seed", range(4))
def test_align_points_scale_z_shift_is_the_l1_optimum(seed):
    rng = np.random.default_rng(seed)
    target = rng.uniform(-2, 2, (40, 3)) + [0, 0, 6]
    points = (target - [0, 0, 1.5]) / 2.0 + rng.normal(0, 0.02, (40, 3))    # true scale 2, true z shift 1.5
    w = rng.uniform(0.1, 1, 40)
    scale, shift = align_points_scale_z_shift(points, target, w)
    design = np.concatenate([np.stack([points[:, 0], np.zeros(40)], 1), np.stack([points[:, 1], np.zeros(40)], 1),
                             np.stack([points[:, 2], np.ones(40)], 1)])
    _, best = l1_optimum(design, target.T.ravel(), np.tile(w, 3))
    aligned = scale * points + [0, 0, shift]
    assert np.sum(w[:, None] * np.abs(aligned - target)) == pytest.approx(best, rel=1e-6)
    assert scale == pytest.approx(2.0, abs=0.05) and shift == pytest.approx(1.5, abs=0.1)
