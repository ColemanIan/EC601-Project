"""Tests for cage/losses/pointmap.py: the alignment solver against its numpy reference, and what each loss term
is invariant to. A point-map loss must not change when the prediction is rescaled or shifted along z, because MoGe's
points head is free in exactly those two ways."""
import numpy as np
import pytest

import synthetic

torch = pytest.importorskip("torch")

from cage.geometry import alignment
from cage.geometry import torch_ops as tg
from cage.losses import pointmap


def random_points(n, seed=0):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(n, 3)) * [1.0, 1.0, 0.5] + [0.0, 0.0, 3.0]
    target = 2.5 * points + [0.0, 0.0, 0.7] + rng.laplace(size=(n, 3)) * 0.05
    return points, target, 1.0 / target[:, 2]


def test_weighted_median_matches_the_numpy_solver():
    rng = np.random.default_rng(1)
    x, y, w = rng.normal(size=200), rng.normal(size=200), rng.uniform(0.1, 1.0, 200)
    scale, _ = alignment.align_scale(x, y, w)
    median = pointmap.weighted_median(torch.as_tensor((y / x)[None]), torch.as_tensor((w * np.abs(x))[None]))
    assert float(median[0]) == pytest.approx(scale, rel=1e-12)


@pytest.mark.parametrize("n", [40, 300])            # fewer and more points than anchors
def test_alignment_matches_the_numpy_reference(n):
    points, target, weight = random_points(n)
    scale, shift = pointmap.align_points_scale_z_shift(torch.as_tensor(points), torch.as_tensor(target), torch.as_tensor(weight))
    reference = alignment.align_points_scale_z_shift(points, target, weight, max_anchors=pointmap.ALIGN_ANCHORS)
    assert (float(scale), float(shift)) == pytest.approx(reference, rel=1e-9)


def test_alignment_recovers_an_exact_scale_and_shift():
    points, _, weight = random_points(100)
    scale, shift = pointmap.align_points_scale_z_shift(torch.as_tensor(points), torch.as_tensor(1.7 * points + [0, 0, -0.4]), torch.as_tensor(weight))
    assert float(scale) == pytest.approx(1.7) and float(shift) == pytest.approx(-0.4)


def scene_batch():
    scene = synthetic.scene()
    depth = torch.as_tensor(scene["depth"][None].astype(np.float32))
    return {"depth": depth, "K": torch.as_tensor(synthetic.K[None].astype(np.float32)),
            "pixel_valid": torch.ones(depth.shape, dtype=torch.bool), "meta": [{"depth_source": "sensor"}]}


def geometry_for(batch, scale=1.0, shift=0.0, metric_scale=1.0):
    """A MoGe-like output whose point map is the true one, divided by `scale` and moved by -shift along z."""
    points = tg.unproject_depth(batch["depth"], batch["K"]) / scale
    points[..., 2] -= shift
    return {"points": points, "mask": (batch["depth"] > 0).float(), "metric_scale": torch.tensor([metric_scale])}


@pytest.mark.parametrize("scale, shift", [(1.0, 0.0), (3.0, 0.0), (0.5, 0.8)])
def test_global_loss_is_zero_for_any_scale_and_z_shift_of_the_truth(scale, shift):
    batch = scene_batch()
    terms = pointmap.pointmap_terms(geometry_for(batch, scale, shift, metric_scale=scale), batch)
    assert float(terms["pointmap_global"]) < 1e-4
    assert float(terms["pointmap_scale"]) < 1e-6          # the scale head's target is the alignment's scale
    assert float(terms["pointmap_mask"]) < 1e-4


def test_global_loss_grows_with_a_distortion_that_no_scale_or_shift_removes():
    batch = scene_batch()
    geometry = geometry_for(batch)
    geometry["points"][..., 0] *= 1.3                      # stretch x only
    assert float(pointmap.pointmap_terms(geometry, batch)["pointmap_global"]) > 0.01


def test_scale_term_measures_the_log_ratio():
    batch = scene_batch()
    terms = pointmap.pointmap_terms(geometry_for(batch, scale=2.0, metric_scale=2.0 * np.e), batch)
    assert float(terms["pointmap_scale"]) == pytest.approx(1.0, abs=1e-3)       # (log(2e) - log 2)^2 = 1


def test_edge_loss_ignores_scale_and_sees_a_tilted_surface():
    batch = scene_batch()
    true_points = tg.unproject_depth(batch["depth"], batch["K"])
    valid = batch["depth"] > 0
    lowest = np.radians(0.1) * 2 * float(valid[:, :-1].float().mean()) / min(true_points.shape[1:3])   # every angle clamped to 0.1 degrees
    assert float(pointmap.edge_loss(true_points * 4.0, true_points, valid)) <= lowest * 1.01
    tilted = true_points.clone()
    tilted[..., 2] += 0.5 * tilted[..., 0]
    assert float(pointmap.edge_loss(tilted, true_points, valid)) > 5 * lowest


def test_mask_term_is_skipped_for_sparse_depth():
    batch = scene_batch()
    batch["meta"] = [{"depth_source": "velodyne_projected"}]
    assert "pointmap_mask" not in pointmap.pointmap_terms(geometry_for(batch), batch)
