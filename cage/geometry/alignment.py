"""Optimal alignment of a prediction to the ground truth before scoring it (numpy reference).

MoGe predicts geometry that is correct up to an unknown scale, or an unknown scale and shift. To score the SHAPE
of such a prediction, the best scale (and shift) is solved first. "Best" means the one that minimizes the weighted
sum of absolute errors, sum_i w_i |s x_i + t - y_i|. Absolute errors make the solution robust: a few wrong pixels
cannot drag it away, as they would with squared errors.

The solvers are exact, and rest on one fact: the minimum of a sum of weighted absolute values lies at a kink of the
sum, which is a point where one term is exactly zero.

Ported from moge/utils/alignment.py::align (the branch without truncation), align_depth_affine and
align_points_scale_z_shift; MoGe is MIT-licensed, Copyright (c) Microsoft Corporation. The PyTorch versions used in
the losses (cage/losses/pointmap.py) are tested against these.
"""
import numpy as np


def align_scale(x, y, weight):
    """argmin over s of sum_i w_i |s x_i - y_i|  ->  (s, loss).

    Each term is w_i |x_i| * |s - y_i / x_i|, so s is the weighted median of the ratios y_i / x_i with weights
    w_i |x_i|: sort the ratios, and stop at the first one where the weights below it reach half of the total.
    """
    x, y, weight = (np.asarray(a, dtype=np.float64).ravel() for a in (x, y, weight))
    keep = (weight > 0) & (np.abs(x) > 1e-12)
    if not keep.any():
        return 1.0, 0.0
    ratio, mass = y[keep] / x[keep], weight[keep] * np.abs(x[keep])
    order = np.argsort(ratio)
    cumulative = np.cumsum(mass[order])
    scale = float(ratio[order][np.searchsorted(cumulative, cumulative[-1] / 2.0)])
    return scale, float(np.sum(weight * np.abs(scale * x - y)))


def _spread(n, limit):
    """Indices of at most `limit` anchors spread evenly over n candidates (integer arithmetic, so that the PyTorch
    version in cage/losses/pointmap.py picks exactly the same anchors)."""
    return np.arange(n) if n <= limit else np.arange(limit) * (n - 1) // (limit - 1)


def align_scale_shift(x, y, weight, max_anchors=512):
    """argmin over (s, t) of sum_i w_i |s x_i + t - y_i|  ->  (s, t).

    An optimal line passes exactly through at least one data point j ("anchor"), which fixes t = y_j - s x_j and
    leaves the one-dimensional problem  sum_i w_i |s (x_i - x_j) - (y_i - y_j)|. Every anchor is tried and the
    best is kept. With more than max_anchors points the anchors are an even subsample, which is then approximate.
    """
    x, y, weight = (np.asarray(a, dtype=np.float64).ravel() for a in (x, y, weight))
    candidates = np.nonzero(weight > 0)[0]
    best = (1.0, 0.0, np.inf)
    for j in candidates[_spread(len(candidates), max_anchors)]:
        scale, loss = align_scale(x - x[j], y - y[j], weight)
        if loss < best[2]:
            best = (scale, float(y[j] - scale * x[j]), loss)
    return best[0], best[1]


def align_points_scale_z_shift(points, target, weight, max_anchors=512):
    """argmin over (s, t) of sum_i w_i |s p_i + (0, 0, t) - q_i|_1  ->  (s, t).   points, target [N, 3]; weight [N].

    This is the freedom MoGe's point map has: one scale for x, y and z and one shift along z. The anchor is the z
    coordinate of one point; the x and y coordinates enter the one-dimensional problem without a shift.
    """
    points, target = np.asarray(points, dtype=np.float64), np.asarray(target, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64).ravel()
    weight3 = np.repeat(weight, 3)
    candidates = np.nonzero(weight > 0)[0]
    best = (1.0, 0.0, np.inf)
    for j in candidates[_spread(len(candidates), max_anchors)]:
        shifted_points, shifted_target = points.copy(), target.copy()
        shifted_points[:, 2] -= points[j, 2]
        shifted_target[:, 2] -= target[j, 2]
        scale, loss = align_scale(shifted_points.ravel(), shifted_target.ravel(), weight3)
        if loss < best[2]:
            best = (scale, float(target[j, 2] - scale * points[j, 2]), loss)
    return best[0], best[1]
