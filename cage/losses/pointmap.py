"""Losses for MoGe's heads (plan task P4.7), following MoGe-2's training losses in a reduced form.

MoGe's point map is affine-invariant: it is correct up to a scale s and a shift t along z. Its loss therefore first
finds the (s, t) that best align the prediction with the ground truth, and only then measures the error:

    (s*, t*) = argmin  sum_i  w_i | s p_i + (0, 0, t) - g_i |_1          w_i = 1 / g_i,z
    global   = mean_i  w_i | s* p_i + (0, 0, t*) - g_i |_1

The weight 1 / z makes the error relative, so near and far surfaces count alike. s* and t* are treated as constants
(no gradient flows through the solve), as in MoGe. The metric scale head is trained separately toward s*.

Used here: global loss, edge loss, metric scale loss, mask loss. Not used (a deliberate reduction from MoGe's
recipe, see the plan's list of changes): the local patch losses and the normal-map loss.
Sources: moge/train/losses.py and moge/utils/alignment.py (MIT license, Copyright (c) Microsoft Corporation).
The numpy reference of the alignment is cage/geometry/alignment.py; tests/test_losses_pointmap.py compares the two.
"""
import math

import torch

from cage.geometry import torch_ops as tg

ALIGN_POINTS = 4096          # pixels per image used to solve the alignment
ALIGN_ANCHORS = 64           # candidate shifts tried; see align_points_scale_z_shift
SPARSE_DEPTH_SOURCES = ("kitti_annotated", "velodyne_projected")     # meta.depth_source values that come from LiDAR


def spread(n, limit, device):
    """Indices of at most `limit` items spread evenly over n (same rule as cage/geometry/alignment.py::_spread)."""
    return torch.arange(n, device=device) if n <= limit else torch.arange(limit, device=device) * (n - 1) // (limit - 1)


def weighted_median(values, mass):
    """Row-wise weighted median. values, mass [A, n] -> [A]: the first value (in sorted order) at which the mass of
    the values up to it reaches half of the row's total."""
    order = values.argsort(dim=1)
    cumulative = mass.gather(1, order).cumsum(dim=1)
    position = torch.searchsorted(cumulative, cumulative[:, -1:] / 2.0).clamp(max=values.shape[1] - 1)
    return values.gather(1, order.gather(1, position))[:, 0]


@torch.no_grad()
def align_points_scale_z_shift(points, target, weight, max_anchors=ALIGN_ANCHORS):
    """argmin over (s, t) of sum_i w_i |s p_i + (0, 0, t) - q_i|_1 -> (s, t), both 0-dim tensors.

    points, target [n, 3]; weight [n], all > 0. The optimum passes exactly through the z of one point (the anchor),
    which fixes t and leaves a one-dimensional problem whose solution is a weighted median. All anchors are solved
    at once as the rows of a matrix; the anchor with the smallest loss wins.
    """
    anchors = spread(len(points), max_anchors, points.device)

    def measured_from_anchors(p):                    # [n, 3] -> [A, 3n]: row a holds p with z measured from anchor a's z
        shifted = p[None].repeat(len(anchors), 1, 1)
        shifted[..., 2] -= p[anchors, 2][:, None]
        return shifted.flatten(1)

    x, y = measured_from_anchors(points), measured_from_anchors(target)
    w = weight.repeat_interleave(3)[None]
    usable = x.abs() > 1e-12
    ratio = torch.where(usable, y / torch.where(usable, x, torch.ones_like(x)), torch.zeros_like(x))
    scale = weighted_median(ratio, w * x.abs() * usable)
    loss = (w * (scale[:, None] * x - y).abs()).sum(dim=1)
    best = loss.argmin()
    return scale[best], target[anchors[best], 2] - scale[best] * points[anchors[best], 2]


def global_loss(pred_points, true_points, valid):
    """One image: pred_points, true_points [H, W, 3]; valid bool [H, W] -> (loss, s*, t*).

    The alignment is solved on at most ALIGN_POINTS evenly spread valid pixels; the loss is taken over all of them.
    """
    predicted, true = pred_points[valid], true_points[valid]
    weight = 1.0 / true[:, 2].clamp(min=1e-3)
    chosen = spread(len(predicted), ALIGN_POINTS, predicted.device)
    scale, shift = align_points_scale_z_shift(predicted[chosen].detach(), true[chosen], weight[chosen])
    aligned = torch.cat([scale * predicted[:, :2], scale * predicted[:, 2:] + shift], dim=1)
    return (weight[:, None] * (aligned - true).abs()).sum(dim=-1).mean(), scale, shift


def angle_between(a, b):
    """Angle in radians between vectors a and b [..., 3]; stable near 0 and pi (atan2 of the cross and dot products)."""
    return torch.atan2(torch.cross(a, b, dim=-1).norm(dim=-1), (a * b).sum(dim=-1))


def smooth_l1(error, beta):
    """Quadratic below beta, linear above, continuous at beta: 0.5 e^2 / beta, or e - 0.5 beta. (MoGe's _smooth.)"""
    return torch.where(error < beta, 0.5 * error.square() / beta, error - 0.5 * beta)


def edge_loss(pred_points, true_points, valid):
    """Compare the DIRECTION of the step from each pixel to its neighbor (down and right) in the two point maps.

    This penalizes wrong surface orientation and blurred depth edges, and needs no alignment: directions do not
    change under a scale, and a shift along z changes them little. The angle between the two steps is clamped to
    [0.1, 90] degrees and passed through smooth_l1 with beta = 3 degrees, so small angles count quadratically.
    pred_points, true_points [B, H, W, 3]; valid [B, H, W]. Ported from moge/train/losses.py::edge_loss.
    """
    low, high, beta = math.radians(0.1), math.radians(90.0), math.radians(3.0)
    total = 0.0
    for axis in (1, 2):                                                             # neighbors along rows, then columns
        both = valid & valid.roll(-1, dims=axis)
        both = both[:, :-1] if axis == 1 else both[:, :, :-1]
        angle = angle_between(torch.diff(pred_points, dim=axis), torch.diff(true_points, dim=axis)).clamp(low, high)
        total = total + (smooth_l1(angle, beta) * both).mean(dim=(1, 2))
    return (total / min(pred_points.shape[1:3])).mean()


def supervises_depth(meta):
    """False for a frame of the KITTI depth benchmark's validation drives. Those drives are kitti_depth_val's test
    frames, so their depth must not reach any loss (plan task P4.7, step 3), even when the frame also belongs to
    kitti_object."""
    return meta.get("depth_bench_split") != "val"


def pointmap_terms(geometry, batch):
    """Unweighted loss terms of the geometry branch -> {name: scalar}, following MoGe-2's loss groups
    (moge/configs/train/v2.json): group B for depth-sensor data, group C for LiDAR data.

    geometry: points [B, H, W, 3] (affine), mask [B, H, W], metric_scale [B], padded to the batch's size.
    batch: a collated scene batch with depth, K, pixel_valid and meta.
      pointmap_global   the aligned, depth-weighted L1 error described at the top of this file    (groups B and C)
      pointmap_scale    (log metric_scale - log s*)^2: the scale head learns the scale that aligns its own point map
                                                                                                    (groups B and C)
      pointmap_edge     edge_loss; dense depth only, as MoGe applies it only to group B
      pointmap_mask     -log(mask) at every pixel with a depth measurement, divided by the image's pixel count
                        (MoGe's mask_bce_loss with no negative pixels: neither dataset labels sky or other
                        infinite regions, so a pixel without depth says nothing)                    (groups B and C)
    Frames for which supervises_depth is false contribute nothing. A term is absent when no frame qualifies.
    """
    true_points = tg.unproject_depth(batch["depth"], batch["K"])
    supervised = torch.tensor([supervises_depth(meta) for meta in batch["meta"]], device=true_points.device)
    dense = torch.tensor([meta["depth_source"] not in SPARSE_DEPTH_SOURCES for meta in batch["meta"]], device=true_points.device)
    valid = (batch["depth"] > 0) & batch["pixel_valid"] & supervised[:, None, None]
    global_losses, scale_errors, mask_losses = [], [], []
    for b in range(len(true_points)):
        if valid[b].sum() < 16:
            continue
        loss, scale, _ = global_loss(geometry["points"][b], true_points[b], valid[b])
        global_losses.append(loss)
        if scale > 0:
            scale_errors.append((geometry["metric_scale"][b].log() - scale.log()) ** 2)
        measured = geometry["mask"][b][valid[b]].clamp(1e-6, 1.0)
        mask_losses.append(-measured.log().sum() / batch["pixel_valid"][b].sum())
    terms = {}
    for name, values in (("pointmap_global", global_losses), ("pointmap_scale", scale_errors), ("pointmap_mask", mask_losses)):
        if values:
            terms[name] = torch.stack(values).mean()
    edge_rows = dense & (valid.flatten(1).sum(dim=1) >= 16)
    if edge_rows.any():
        terms["pointmap_edge"] = edge_loss(geometry["points"][edge_rows], true_points[edge_rows], valid[edge_rows])
    return terms
