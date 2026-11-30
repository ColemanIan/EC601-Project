"""Frustum metrics (plan task E4.3): how well a 2D box captures its object, and how well its points are labeled. numpy only."""
import numpy as np

from cage.geometry.boxes import box2d_iou, points_in_box
from cage.geometry.frames import BOX_EXPAND, MATCH_IOU


def expand_box(box, share=BOX_EXPAND):
    """[x1, y1, x2, y2] grown by `share` of its width and height on every side, as the frustum lifter does."""
    x1, y1, x2, y2 = box
    dx, dy = share * (x2 - x1), share * (y2 - y1)
    return [x1 - dx, y1 - dy, x2 + dx, y2 + dy]


def frustum_recall(instances, instance_ids, depth_valid, pred_boxes, gt_boxes):
    """Per ground-truth object: the share of its visible pixels that have depth and lie inside the (expanded)
    predicted box matched to it. 0 when no predicted box overlaps its amodal box by MATCH_IOU; NaN when the object has
    no visible pixel with depth. A low value means the detector cut the object off before the 3D stages saw it.
    """
    recall = np.full(len(instance_ids), np.nan)
    for n, object_id in enumerate(instance_ids):
        ys, xs = np.nonzero((instances == object_id) & depth_valid)
        if len(xs) == 0:
            continue
        overlaps = [box2d_iou(gt_boxes[n], box) for box in pred_boxes]
        if not overlaps or max(overlaps) < MATCH_IOU:
            recall[n] = 0.0
            continue
        x1, y1, x2, y2 = expand_box(pred_boxes[int(np.argmax(overlaps))])
        recall[n] = np.mean((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2))
    return recall


def segmentation_scores(foreground_probability, labels):
    """Per-point 3D segmentation quality on the labeled points (label 1 foreground, 0 background, -1 ignored).

    accuracy = share of labeled points classified correctly at probability 0.5; iou = |pred & true| / |pred | true|.
    """
    labeled = labels >= 0
    predicted, truth = foreground_probability[labeled] > 0.5, labels[labeled] == 1
    union = (predicted | truth).sum()
    return {"seg_accuracy": float((predicted == truth).mean()) if labeled.any() else float("nan"),
            "seg_iou": float((predicted & truth).sum() / union) if union else float("nan")}


def foreground_in_box_rate(foreground_points, box7, enlarge=1.1):
    """Share of an object's foreground points that lie inside its true 3D box, enlarged by 10% per dimension.

    Points and box must be in the same frame. Close to 1 with true depth; lower when the depth source misplaces
    the object's surface.
    """
    box7 = np.asarray(box7, dtype=np.float64)
    return float(points_in_box(foreground_points, box7[:3], box7[3:6] * enlarge, box7[6]).mean())
