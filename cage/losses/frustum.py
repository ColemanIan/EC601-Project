"""Losses of the frustum branch (plan tasks F3 and P4.4).

frustum_terms follows Frustum PointNets' get_loss (models/model_util.py, Apache 2.0) term by term; the weights of
the terms are in cage/losses/terms.py. mask_consistency_loss is CAGE's own.

Huber loss with threshold d:  0.5 e^2 for |e| <= d,  d (|e| - 0.5 d) beyond. It is quadratic near zero and linear
for large errors, so one badly wrong object does not dominate a batch.
"""
import math

import torch
import torch.nn.functional as F

from cage.geometry import torch_ops as tg


def huber(error, delta):
    return F.huber_loss(error, torch.zeros_like(error), delta=delta)


def segmentation_loss(seg_logits, labels):
    """Cross-entropy over the two classes at every point; label -1 is ignored. seg_logits [N, 2, M], labels [N, M]."""
    if not (labels >= 0).any():
        return seg_logits.sum() * 0.0
    return F.cross_entropy(seg_logits, labels, ignore_index=-1)


def corner_distance(center, heading, size_lwh, target_box7):
    """Per corner, the distance from the predicted box to the true box or to the true box turned by half a turn,
    whichever is smaller -> [N, 8]. A box and its half-turned copy occupy the same space."""
    predicted = tg.box3d_corners(torch.cat([center, size_lwh, heading[:, None]], dim=-1))
    flipped = torch.cat([target_box7[:, :6], target_box7[:, 6:] + math.pi], dim=-1)
    to_true = (predicted - tg.box3d_corners(target_box7)).norm(dim=-1)
    to_flipped = (predicted - tg.box3d_corners(flipped)).norm(dim=-1)
    return torch.minimum(to_true, to_flipped)


def frustum_terms(out, labels, target, templates):
    """Every unweighted loss term of the frustum branch -> {name: scalar}.

    out: FrustumNets.forward output; labels [N, M] from frustum_labels; target: the dict from box_targets.
    The box terms use only the proposals whose matched object has a 3D box; without any, only 'seg' is returned.
    The residual terms read the network's residual for the TRUE bin and the TRUE size class: the residual of any
    other bin has no target.
    """
    terms = {"seg": segmentation_loss(out["seg_logits"], labels)}
    rows = target["has_box"]
    if not rows.any():
        return terms
    box7, heading_bin, size_class = target["box7"][rows], target["heading_bin"][rows], target["size_class"][rows]
    heading_residual = out["heading_residuals"][rows].gather(1, heading_bin[:, None])[:, 0]
    size_residual = out["size_residuals"][rows].gather(1, size_class[:, None, None].expand(-1, 1, 3))[:, 0]
    terms["center"] = huber((out["center"][rows] - box7[:, :3]).norm(dim=-1), delta=2.0)
    terms["stage1_center"] = huber((out["stage1_center"][rows] - box7[:, :3]).norm(dim=-1), delta=1.0)
    terms["heading_class"] = F.cross_entropy(out["heading_scores"][rows], heading_bin)
    terms["heading_residual"] = huber(heading_residual - target["heading_residual"][rows], delta=1.0)
    terms["size_class"] = F.cross_entropy(out["size_scores"][rows], size_class)
    terms["size_residual"] = huber((size_residual - target["size_residual"][rows]).norm(dim=-1), delta=1.0)
    terms["corner"] = huber(corner_distance(out["center"][rows], tg.decode_heading(heading_bin, heading_residual),
                                            tg.decode_size(size_residual, templates[size_class]), box7), delta=1.0)
    return terms


def mask_consistency_loss(foreground_3d, mask_prob_2d, valid, weight_2d=0.5):
    """Make the 3D segmentation and the 2D mask agree at every frustum point (CAGE's own loss).

    Both arguments are probabilities at the same pixels, [N, M]. Each is trained toward the other, which is held
    fixed (detached) for that half:  (1 - w) BCE(p3d -> p2d) + w BCE(p2d -> p3d).
    A pixel inside the 2D mask whose 3D point lies far behind the object gets a low 3D probability, and the second
    half lowers the 2D mask there. With weight_2d = 0 only the 3D side learns (used while the detector is frozen).
    """
    if not valid.any():
        return foreground_3d.sum() * 0.0
    with torch.autocast(foreground_3d.device.type, enabled=False):              # BCE on probabilities needs float32
        p3d, p2d = foreground_3d[valid].float().clamp(1e-6, 1 - 1e-6), mask_prob_2d[valid].float().clamp(1e-6, 1 - 1e-6)
        to_3d = F.binary_cross_entropy(p3d, p2d.detach())
        to_2d = F.binary_cross_entropy(p2d, p3d.detach())
    return (1 - weight_2d) * to_3d + weight_2d * to_2d
