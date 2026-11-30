"""Losses of the layout head (plan task P5.2), after Total3D's PoseLoss (total3d/models/loss.py).

An angle is learned as a classification over bins plus a regression inside the bin. Classification alone would be
coarse; regression alone over the whole range is hard to fit. The residual is supervised only for the TRUE bin: the
other bins' residuals have no target.
"""
import torch
import torch.nn.functional as F

from cage.geometry import torch_ops as tg
from cage.geometry.frames import PITCH_BINS, ROLL_BINS


def layout_terms(out, batch, head):
    """Unweighted loss terms -> {name: scalar}. out: LayoutHead.forward; head: the LayoutHead (for mean_size).

    Camera terms use every image (R_gravity is always labeled). Room terms use the images that have a layout label,
    and are absent from the result when the batch has none.
      layout_pitch_class, layout_roll_class         cross-entropy over the bins
      layout_pitch_residual, layout_roll_residual   smooth L1 on the residual of the true bin
      layout_center, layout_size, layout_heading    smooth L1 on meters, log size ratio and radians
      layout_corner                                 mean distance between the 8 predicted and true corners, meters
    """
    terms = {}
    for name, bins, angle in zip(("pitch", "roll"), (PITCH_BINS, ROLL_BINS), tg.pitch_roll_from_gravity(batch["R_gravity"])):
        true_bin, true_residual = tg.angle_to_bin(bins, angle)
        terms[f"layout_{name}_class"] = F.cross_entropy(out[f"{name}_scores"], true_bin)
        terms[f"layout_{name}_residual"] = F.smooth_l1_loss(out[f"{name}_residuals"].gather(1, true_bin[:, None])[:, 0], true_residual)
    rows = [b for b, layout in enumerate(batch["layout"]) if layout is not None]
    if rows:
        true_box = tg.canonical_layout(torch.stack([batch["layout"][b] for b in rows]))
        center, log_ratio, heading = out["center"][rows], out["size_log_ratio"][rows], out["heading"][rows]
        terms["layout_center"] = F.smooth_l1_loss(center, true_box[:, :3])
        terms["layout_size"] = F.smooth_l1_loss(log_ratio, (true_box[:, 3:6] / head.mean_size).log())
        terms["layout_heading"] = F.smooth_l1_loss(heading, true_box[:, 6])
        predicted_box = torch.cat([center, head.mean_size * log_ratio.exp(), heading[:, None]], dim=-1)
        terms["layout_corner"] = (tg.box3d_corners(predicted_box) - tg.box3d_corners(true_box)).norm(dim=-1).mean()
    return terms
