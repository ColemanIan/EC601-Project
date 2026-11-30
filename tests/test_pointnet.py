"""Tests of the frustum networks (cage/models/pointnet.py): shapes, the properties a PointNet must have, the two
differentiable hand-offs, and decode as the inverse of the training targets."""
import pytest

torch = pytest.importorskip("torch")

import tiny
from cage.geometry import torch_ops as tg
from cage.geometry.frames import NUM_HEADING_BINS, NUM_OBJECT_POINTS
from cage.models import pointnet

N, M, K = 3, 200, len(tiny.TEMPLATES)


def random_frustums(seed=0):
    torch.manual_seed(seed)
    return {"xyz": torch.randn(N, M, 3) + torch.tensor([0.0, 0.0, 4.0]), "features": torch.rand(N, M, 4),
            "valid": torch.rand(N, M) > 0.1, "angle": torch.zeros(N)}


@pytest.fixture
def nets():
    torch.manual_seed(0)
    return pointnet.FrustumNets(tiny.TEMPLATES).eval()                     # eval: BatchNorm uses fixed statistics


def test_output_shapes(nets):
    out = nets(random_frustums(), torch.tensor([0, 1, 2]))
    assert out["seg_logits"].shape == (N, 2, M) and out["foreground"].shape == (N, M)
    assert out["center"].shape == out["stage1_center"].shape == (N, 3)
    assert out["heading_scores"].shape == out["heading_residuals"].shape == (N, NUM_HEADING_BINS)
    assert out["size_scores"].shape == (N, K) and out["size_residuals"].shape == (N, K, 3)
    assert nets.decode(out, torch.tensor([0, 1, 2])).shape == (N, 7)


def test_point_order_does_not_change_the_box(nets):
    """A point set has no order. The maximum over points makes the box independent of it."""
    frustums, classes = random_frustums(), torch.tensor([0, 1, 2])
    order = torch.randperm(M)
    shuffled = {k: v[:, order] if v.dim() > 1 else v for k, v in frustums.items()}
    a, b = nets(frustums, classes), nets(shuffled, classes)
    assert torch.allclose(a["center"], b["center"], atol=1e-4) and torch.allclose(a["heading_scores"], b["heading_scores"], atol=1e-4)
    assert torch.allclose(a["seg_logits"][:, :, order], b["seg_logits"], atol=1e-4)


def test_invalid_points_have_no_influence(nets):
    frustums, classes = random_frustums(), torch.tensor([0, 1, 2])
    changed = dict(frustums, xyz=torch.where(frustums["valid"][..., None], frustums["xyz"], torch.full_like(frustums["xyz"], 99.0)))
    a, b = nets(frustums, classes), nets(changed, classes)
    assert torch.allclose(a["center"], b["center"], atol=1e-4)
    assert torch.allclose(a["seg_logits"][frustums["valid"][:, None].expand(-1, 2, -1)], b["seg_logits"][frustums["valid"][:, None].expand(-1, 2, -1)], atol=1e-4)


def test_max_over_points_of_an_object_without_valid_points_is_zero():
    pooled = pointnet.max_over_points(torch.randn(2, 5, 7), torch.tensor([[True] * 7, [False] * 7]))
    assert torch.isfinite(pooled).all() and (pooled[1] == 0).all()


def test_soft_centroid_equals_the_mean_for_a_hard_mask():
    xyz = torch.randn(1, 50, 3)
    foreground = (torch.arange(50) < 20).float()[None]
    valid = torch.ones(1, 50, dtype=torch.bool)
    assert torch.allclose(pointnet.soft_centroid(xyz, foreground, valid)[0], xyz[0, :20].mean(dim=0), atol=1e-6)
    valid[0, :10] = False                                                   # invalid points are left out of the mean
    assert torch.allclose(pointnet.soft_centroid(xyz, foreground, valid)[0], xyz[0, 10:20].mean(dim=0), atol=1e-6)


def test_selected_points_are_the_most_foreground_ones_relative_to_the_centroid():
    xyz = torch.randn(1, 600, 3)
    foreground = torch.linspace(0, 1, 600)[None]
    valid = torch.ones(1, 600, dtype=torch.bool)
    centroid = torch.tensor([[1.0, 2.0, 3.0]])
    chosen = pointnet.select_object_points(xyz, foreground, valid, centroid)
    assert chosen.shape == (1, 4, NUM_OBJECT_POINTS)
    assert float(chosen[0, 3].min()) >= float(foreground[0, 600 - NUM_OBJECT_POINTS]) - 1e-6
    assert torch.allclose(chosen[0, :3, 0], xyz[0, -1] - centroid[0], atol=1e-6)        # the most foreground point comes first


def test_decode_inverts_the_targets(nets):
    """Feed the network outputs that encode a known box exactly; decode must return that box."""
    box = torch.tensor([[0.3, -0.2, 5.0, 1.3, 0.8, 0.9, 2.0]])
    heading_bin, heading_residual = tg.encode_heading(box[:, 6])
    size_class = torch.tensor([1])
    heading_residuals, size_residuals = torch.zeros(1, NUM_HEADING_BINS), torch.zeros(1, K, 3)
    heading_residuals[0, heading_bin[0]] = heading_residual[0]
    size_residuals[0, 1] = tg.encode_size(box[0, 3:6], nets.templates[1])
    out = {"center": box[:, :3], "heading_scores": torch.nn.functional.one_hot(heading_bin, NUM_HEADING_BINS).float(),
           "heading_residuals": heading_residuals, "size_scores": torch.zeros(1, K), "size_residuals": size_residuals}
    assert torch.allclose(nets.decode(out, size_class), box, atol=1e-5)


def test_gradient_reaches_the_points_and_the_mask_probability(nets):
    """The two hand-offs that make CAGE end to end: a loss on the box must send gradient into the 3D points (MoGe's
    side) and into the 2D mask probability carried as a point feature (the detector's side)."""
    frustums = random_frustums()
    frustums["xyz"].requires_grad_(True)
    frustums["features"].requires_grad_(True)
    out = nets(frustums, torch.tensor([0, 1, 2]))
    (out["center"].sum() + out["size_residuals"].sum()).backward()
    assert frustums["xyz"].grad.abs().sum() > 0
    assert frustums["features"].grad[..., 3].abs().sum() > 0
    assert frustums["xyz"].grad[~frustums["valid"]].abs().sum() == 0        # and none into points that do not exist
