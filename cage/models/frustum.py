"""The frustum lifter (plan tasks F2.3 to F2.5): from 2D boxes and a point map to per-object point sets.

WHERE IT SITS IN CAGE
  detector (or labels) --2D boxes, mask probabilities--+
  geometry (or labels) --point map, K-------------------+--> [this lifter] --frustums--> FrustumNets (pointnet.py)
  layout head (or labels) --R_gravity------------------+
  It has NO weights. It is plain geometry: sampling, rotation, and the bookkeeping that pairs each box with its
  labeled object. Gradients pass through it, into the point map (MoGe) and into the mask probabilities (detector).

WHAT A FRUSTUM IS
  The part of space that projects into an object's 2D box. CAGE's point map has one 3D point per pixel, so a
  frustum is a crop of the point map: a FRUSTUM_GRID x FRUSTUM_GRID (32 x 32 = 1,024) grid of pixels laid evenly over
  the box after the box has grown by BOX_EXPAND (10%) on every side. Each grid pixel gives one point with seven
  numbers: x, y, z in the frustum frame; r, g, b in [0, 1]; and the 2D mask probability of that pixel.
  The frustum frame: camera frame -> upright frame (p_U = R_gravity p_C) -> turned about the vertical axis by the
  angle of the ray through the box center, so that the ray lies on +z (p_F = R_y(-angle) p_U). Every object is then
  seen "straight ahead", and the networks need not learn each shape once per viewing direction.

DATA IN (for N boxes over B images of size H x W)
  points [B, H, W, 3] camera frame, meters; valid bool [B, H, W]; image [B, 3, H, W]; K, R_gravity [B, 3, 3]
  proposals  boxes [N, 4] (x0, y0, x1, y1) pixels; class_index [N]; scores [N]; mask_probs [N, 1, H, W];
             batch_idx [N] the image of each box; match [N] the index of the labeled object (within its image) that
             box n stands for, or -1. From the labels (ground_truth_proposals, teacher forcing) or from the detector
             (cage/models/instance2d.py, then match_proposals).
DATA OUT
  frustums   xyz [N, M, 3] frustum frame; features [N, M, 4] (r, g, b, mask probability); valid [N, M];
             pixel_index [N, M] flat index y * W + x of each point's pixel; angle [N]; batch_idx [N];  M = 1,024
  labels     [N, M] 1 object / 0 background / -1 ignored        (frustum_labels, for the segmentation loss)
  targets    the matched 3D box in the frustum frame, encoded   (box_targets, for the box loss)
tests/test_walkthrough_frustum.py prints every one of these on a synthetic scene; run it with  pytest -s.
"""
import torch
import torch.nn.functional as F
from torchvision.ops import box_iou

from cage.geometry import torch_ops as tg
from cage.geometry.frames import BOX_EXPAND, FRUSTUM_GRID, MATCH_IOU


def box_grid(boxes, height, width, grid=FRUSTUM_GRID, expand=BOX_EXPAND):
    """boxes [N, 4] pixels -> sampling positions [N, S, S, 2] in [-1, 1] for grid_sample (align_corners=True),
    and pixel_index [N, S*S]: the flat index y * width + x of the pixel nearest to each position.

    Each box first grows by `expand` of its size on every side, so a slightly small box still holds its object.
    height and width are those of the (padded) maps that will be sampled.
    """
    x0, y0, x1, y1 = boxes.unbind(-1)
    dx, dy = (x1 - x0) * expand, (y1 - y0) * expand
    x0, x1 = (x0 - dx).clamp(0, width - 1), (x1 + dx).clamp(0, width - 1)
    y0, y1 = (y0 - dy).clamp(0, height - 1), (y1 + dy).clamp(0, height - 1)
    steps = torch.linspace(0, 1, grid, device=boxes.device, dtype=boxes.dtype)
    xs = x0[:, None] + (x1 - x0)[:, None] * steps                               # [N, S] pixel columns
    ys = y0[:, None] + (y1 - y0)[:, None] * steps                               # [N, S] pixel rows
    normalized_x, normalized_y = 2 * xs / (width - 1) - 1, 2 * ys / (height - 1) - 1
    positions = torch.stack(torch.broadcast_tensors(normalized_x[:, None, :], normalized_y[:, :, None]), dim=-1)
    pixel_index = ys.round().long()[:, :, None] * width + xs.round().long()[:, None, :]
    return positions, pixel_index.flatten(1)


def sample_maps(maps, batch_idx, positions, mode):
    """maps [B, C, H, W]; batch_idx [N] names each box's image -> [N, S*S, C].

    mode="nearest" copies one real pixel (used for 3D points, where averaging across a depth edge would invent a
    point floating between two surfaces); mode="bilinear" blends (used for colors and probabilities).
    """
    sampled = F.grid_sample(maps[batch_idx], positions, mode=mode, align_corners=True)     # [N, C, S, S]
    return sampled.flatten(2).transpose(1, 2)


def jitter_boxes(boxes, amount=0.1):
    """Random shift and rescale of 2D boxes, so the 3D networks do not rely on perfectly tight boxes.

    The center moves by up to +-amount of the width and height; each side is scaled by 1 +- amount.
    Ported from frustum-pointnets/kitti/prepare_data.py::random_shift_box2d.
    """
    width, height = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    uniform = lambda: torch.rand(len(boxes), device=boxes.device, dtype=boxes.dtype) * 2 - 1
    center_x = (boxes[:, 0] + boxes[:, 2]) / 2 + width * amount * uniform()
    center_y = (boxes[:, 1] + boxes[:, 3]) / 2 + height * amount * uniform()
    new_width, new_height = width * (1 + amount * uniform()), height * (1 + amount * uniform())
    return torch.stack([center_x - new_width / 2, center_y - new_height / 2,
                        center_x + new_width / 2, center_y + new_height / 2], dim=-1)


def ground_truth_proposals(batch, jitter=False):
    """Teacher forcing: the labeled amodal boxes as proposals, with the true visible masks as mask probabilities.

    Objects without a visible pixel and boxes thinner than one pixel are left out, as in the detector's targets.
    """
    boxes, class_index, batch_idx, match, masks = [], [], [], [], []
    for b, (image_boxes, labels, ids) in enumerate(zip(batch["boxes2d"], batch["labels"], batch["instance_ids"])):
        object_masks = batch["instances"][b][None] == ids[:, None, None]        # [n, H, W]
        keep = object_masks.flatten(1).any(dim=1) & (image_boxes[:, 2] > image_boxes[:, 0] + 1) & (image_boxes[:, 3] > image_boxes[:, 1] + 1)
        boxes.append(image_boxes[keep]); class_index.append(labels[keep]); masks.append(object_masks[keep])
        batch_idx.append(torch.full((int(keep.sum()),), b, dtype=torch.long, device=image_boxes.device))
        match.append(torch.nonzero(keep)[:, 0])
    boxes = torch.cat(boxes)
    return {"boxes": jitter_boxes(boxes) if jitter else boxes, "class_index": torch.cat(class_index),
            "scores": torch.ones(len(boxes), device=boxes.device), "mask_probs": torch.cat(masks)[:, None].to(boxes.dtype),
            "batch_idx": torch.cat(batch_idx), "match": torch.cat(match)}


def match_boxes(boxes, labeled_boxes, threshold=MATCH_IOU):
    """boxes [N, 4], labeled_boxes [G, 4] -> [N]: the index of the labeled box with the highest IoU, or -1 below threshold."""
    if len(boxes) == 0 or len(labeled_boxes) == 0:
        return torch.full((len(boxes),), -1, dtype=torch.long, device=boxes.device)
    best, index = box_iou(boxes, labeled_boxes).max(dim=1)
    return torch.where(best >= threshold, index, torch.full_like(index, -1))


def match_proposals(proposals, batch):
    """Fill proposals['match'] for detector boxes: each box is matched to a labeled amodal box of its own image."""
    match = torch.full_like(proposals["batch_idx"], -1)
    for b, labeled in enumerate(batch["boxes2d"]):
        of_image = proposals["batch_idx"] == b
        match[of_image] = match_boxes(proposals["boxes"][of_image], labeled)
    return dict(proposals, match=match)


def lift_frustums(points, valid, image, proposals, K, R_gravity):
    """Lift every proposal into a set of FRUSTUM_GRID^2 points in its own frustum frame.

    points [B, H, W, 3] camera frame; valid bool [B, H, W]; image [B, 3, H, W]; K, R_gravity [B, 3, 3].
    K must be the intrinsics the points were made with. The frame chain is camera -> upright (R_gravity) -> frustum
    (a turn about the vertical axis that puts the ray through the box center on the +z axis).
    """
    height, width = points.shape[1:3]
    batch_idx = proposals["batch_idx"]
    positions, pixel_index = box_grid(proposals["boxes"], height, width)
    xyz = sample_maps(points.permute(0, 3, 1, 2), batch_idx, positions, "nearest")                    # [N, M, 3]
    is_valid = sample_maps(valid[:, None].to(points.dtype), batch_idx, positions, "nearest")[..., 0] > 0.5
    rgb = sample_maps(image, batch_idx, positions, "bilinear")                                        # [N, M, 3]
    mask_prob = F.grid_sample(proposals["mask_probs"], positions, mode="bilinear", align_corners=True).flatten(2).transpose(1, 2)
    R = R_gravity[batch_idx]
    angle = tg.frustum_angle(proposals["boxes"], K[batch_idx], R)
    xyz = tg.to_frustum_frame(xyz @ R.transpose(-1, -2), angle)
    return {"xyz": xyz, "features": torch.cat([rgb, mask_prob], dim=-1), "valid": is_valid,
            "pixel_index": pixel_index, "angle": angle, "batch_idx": batch_idx}


def frustum_labels(frustums, batch, match):
    """Per-point segmentation labels [N, M]: 1 object, 0 background, -1 ignored.

    Labels are assigned by PIXEL: a point is foreground when its pixel belongs to the matched object's visible mask.
    That stays correct when the predicted depth is wrong, where "inside the true 3D box" would teach the network
    to treat misplaced object points as background. Only an object without a mask (a KITTI label that KINS does not
    cover) falls back to the 3D rule, on the ground-truth depth. A proposal without a matched object is all
    background. Points without depth in the point source are ignored.
    """
    labels = torch.zeros_like(frustums["pixel_index"])
    for n in range(len(match)):
        b, j = int(frustums["batch_idx"][n]), int(match[n])
        if j < 0:
            continue
        pixels = frustums["pixel_index"][n]
        object_id = batch["instance_ids"][b][j]
        instances = batch["instances"][b].flatten()
        if (instances == object_id).any():
            labels[n] = (instances[pixels] == object_id).long()
        elif batch["has_box3d"][b][j]:
            depth = batch["depth"][b].flatten()[pixels]
            true_points = tg.unproject_depth(batch["depth"][b:b + 1], batch["K"][b:b + 1])[0].reshape(-1, 3)[pixels]
            inside = tg.points_in_box(true_points @ batch["R_gravity"][b].T, batch["boxes3d"][b][j])
            labels[n] = torch.where(depth > 0, inside.long(), torch.full_like(labels[n], -1))
        else:
            labels[n] = -1
    return labels.masked_fill(~frustums["valid"], -1)


def box_targets(frustums, batch, match, R_gravity, templates):
    """What the box head must output for each proposal: the matched object's 3D box, written in the frustum frame.

    R_gravity [B, 3, 3] is the gravity rotation the frustums were lifted with. The labeled boxes live in the upright
    frame of the TRUE gravity; when the lifter used a predicted gravity they are first moved into its frame.
    templates [C, 3] holds the mean (l, w, h) of each class. Returns has_box [N] and, for every proposal (zeros where
    has_box is false): box7 [N, 7], heading_bin [N], heading_residual [N], size_class [N], size_residual [N, 3].
    """
    n = len(match)
    box7 = frustums["xyz"].new_zeros(n, 7)
    box7[:, 3:6] = 1.0                                                          # a harmless size for rows without a box
    has_box = torch.zeros(n, dtype=torch.bool, device=box7.device)
    size_class = torch.zeros(n, dtype=torch.long, device=box7.device)
    for k in range(n):
        b, j = int(frustums["batch_idx"][k]), int(match[k])
        if j >= 0 and batch["has_box3d"][b][j]:
            box = tg.box_between_upright_frames(batch["boxes3d"][b][j][None], batch["R_gravity"][b][None], R_gravity[b][None].detach())
            box7[k], has_box[k], size_class[k] = box[0], True, batch["labels"][b][j]
    box7 = tg.box_to_frustum_frame(box7, frustums["angle"].detach())
    heading_bin, heading_residual = tg.encode_heading(box7[:, 6])
    return {"has_box": has_box, "box7": box7, "heading_bin": heading_bin, "heading_residual": heading_residual,
            "size_class": size_class, "size_residual": tg.encode_size(box7[:, 3:6], templates[size_class])}
