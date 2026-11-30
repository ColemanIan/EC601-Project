"""Tests of cage/losses/frustum.py: each term is zero for a perfect output, measures what it says it measures, and
sends gradient only where it should."""
import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

import tiny
from cage.geometry import torch_ops as tg
from cage.geometry.frames import NUM_HEADING_BINS
from cage.losses import frustum as losses
from cage.losses.weights import GROUPS

TEMPLATES = torch.tensor(tiny.TEMPLATES)
K = len(tiny.TEMPLATES)
BOXES = torch.tensor([[0.3, -0.2, 5.0, 1.3, 0.8, 0.9, 2.0], [-1.0, 0.1, 7.0, 0.9, 0.6, 1.1, -0.4]])


def target_for(boxes, size_class):
    heading_bin, heading_residual = tg.encode_heading(boxes[:, 6])
    return {"has_box": torch.ones(len(boxes), dtype=torch.bool), "box7": boxes, "heading_bin": heading_bin,
            "heading_residual": heading_residual, "size_class": size_class,
            "size_residual": tg.encode_size(boxes[:, 3:6], TEMPLATES[size_class])}


def perfect_output(target, labels, confidence=30.0):
    n = len(target["box7"])
    rows = torch.arange(n)
    heading_residuals, size_residuals = torch.zeros(n, NUM_HEADING_BINS), torch.zeros(n, K, 3)
    heading_residuals[rows, target["heading_bin"]] = target["heading_residual"]
    size_residuals[rows, target["size_class"]] = target["size_residual"]
    seg_logits = torch.stack([-confidence * (2 * labels.float() - 1), confidence * (2 * labels.float() - 1)], dim=1)
    return {"seg_logits": seg_logits, "foreground": seg_logits.softmax(dim=1)[:, 1],
            "center": target["box7"][:, :3].clone(), "stage1_center": target["box7"][:, :3].clone(),
            "heading_scores": confidence * F.one_hot(target["heading_bin"], NUM_HEADING_BINS).float(), "heading_residuals": heading_residuals,
            "size_scores": confidence * F.one_hot(target["size_class"], K).float(), "size_residuals": size_residuals}


@pytest.fixture
def case():
    labels = (torch.arange(40)[None] < torch.tensor([[15], [25]])).long()
    target = target_for(BOXES, torch.tensor([1, 4]))
    return perfect_output(target, labels), labels, target


def test_term_names_are_the_frustum_group_of_the_weight_table(case):
    assert set(losses.frustum_terms(*case, TEMPLATES)) == set(GROUPS["frustum"])


def test_every_term_is_zero_for_a_perfect_output(case):
    for name, value in losses.frustum_terms(*case, TEMPLATES).items():
        assert float(value) < 1e-5, name


def test_center_term_is_the_huber_loss_of_the_distance(case):
    out, labels, target = case
    out["center"] = out["center"] + torch.tensor([0.5, 0.0, 0.0])            # 0.5 m off: quadratic zone, 0.5 * 0.5^2
    assert float(losses.frustum_terms(out, labels, target, TEMPLATES)["center"]) == pytest.approx(0.125, abs=1e-5)
    out["center"] = out["center"] + torch.tensor([3.5, 0.0, 0.0])            # 4 m off: linear zone, 2 * (4 - 1)
    assert float(losses.frustum_terms(out, labels, target, TEMPLATES)["center"]) == pytest.approx(6.0, abs=1e-4)


def test_residuals_of_other_bins_and_classes_are_not_supervised(case):
    out, labels, target = case
    wrong_bin = (target["heading_bin"] + 3) % NUM_HEADING_BINS
    out["heading_residuals"][torch.arange(2), wrong_bin] = 5.0
    out["size_residuals"][:, 0] = 5.0                                         # class 0 is neither object's class
    terms = losses.frustum_terms(out, labels, target, TEMPLATES)
    assert float(terms["heading_residual"]) < 1e-6 and float(terms["size_residual"]) < 1e-6 and float(terms["corner"]) < 1e-5


def test_corner_distance_accepts_a_half_turn_and_penalizes_a_quarter_turn():
    center, size = BOXES[:, :3], BOXES[:, 3:6]
    assert float(losses.corner_distance(center, BOXES[:, 6] + math.pi, size, BOXES).max()) < 1e-5
    assert float(losses.corner_distance(center, BOXES[:, 6] + math.pi / 2, size, BOXES).min()) > 0.05


def test_ignored_points_do_not_count_in_the_segmentation_loss(case):
    out, labels, target = case
    wrong = out["seg_logits"].flip(1)                                          # confidently wrong everywhere
    assert float(losses.segmentation_loss(wrong, labels)) > 10
    assert float(losses.segmentation_loss(wrong, torch.full_like(labels, -1))) == 0.0
    mixed = labels.clone()
    mixed[:, 20:] = -1                                                         # the loss is the mean over the labeled points
    half_right = torch.cat([out["seg_logits"][:, :, :20], wrong[:, :, 20:]], dim=2)
    assert float(losses.segmentation_loss(half_right, mixed)) < 1e-5


def test_without_any_labeled_box_only_the_segmentation_term_is_returned(case):
    out, labels, target = case
    target = dict(target, has_box=torch.zeros(2, dtype=torch.bool))
    assert set(losses.frustum_terms(out, labels, target, TEMPLATES)) == {"seg"}


def test_consistency_is_lowest_when_both_sides_agree():
    valid = torch.ones(1, 6, dtype=torch.bool)
    p = torch.tensor([[0.9, 0.9, 0.1, 0.1, 0.9, 0.1]])
    agree = losses.mask_consistency_loss(p, p, valid)
    disagree = losses.mask_consistency_loss(p, 1 - p, valid)
    assert float(disagree) > 4 * float(agree)


@pytest.mark.parametrize("weight_2d, expect_2d_gradient", [(0.0, False), (0.5, True)])
def test_consistency_gradient_goes_to_the_sides_the_weight_selects(weight_2d, expect_2d_gradient):
    p3d = torch.tensor([[0.2, 0.7, 0.6]], requires_grad=True)
    p2d = torch.tensor([[0.9, 0.4, 0.5]], requires_grad=True)
    losses.mask_consistency_loss(p3d, p2d, torch.ones(1, 3, dtype=torch.bool), weight_2d).backward()
    assert p3d.grad.abs().sum() > 0
    assert (p2d.grad.abs().sum() > 0) == expect_2d_gradient
    assert p3d.grad[0, 0] < 0                                                  # 3D says 0.2, 2D says 0.9: raise the 3D probability


def test_consistency_ignores_invalid_points():
    p3d, p2d = torch.tensor([[0.2, 0.7]]), torch.tensor([[0.2, 0.01]])
    only_first = losses.mask_consistency_loss(p3d, p2d, torch.tensor([[True, False]]))
    assert float(only_first) == pytest.approx(float(F.binary_cross_entropy(torch.tensor(0.2), torch.tensor(0.2))), abs=1e-6)
    assert float(losses.mask_consistency_loss(p3d, p2d, torch.zeros(1, 2, dtype=torch.bool))) == 0.0
