"""3D box metrics (plan task E3): average precision and errors in physical units. numpy only."""
import numpy as np

from cage.geometry.boxes import box3d_iou
from cage.geometry.frames import wrap_angle


def average_precision(scores, is_true_positive, n_ground_truth, recall_points=None):
    """Area under the precision-recall curve of one class.

    Detections are sorted by score; after the k-th one, precision = TP / k and recall = TP / n_ground_truth.
    Precision is first replaced by its running maximum from the right (the best precision reachable at that recall
    or a higher one). recall_points=None integrates that envelope exactly (PASCAL VOC 2010+, used for SUN RGB-D).
    recall_points=11 or 40 averages it at evenly spaced recalls (KITTI's R11, from 0, and R40, from 1/40).
    """
    if n_ground_truth == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    hits = np.asarray(is_true_positive, dtype=bool)[order]
    true_positives = np.cumsum(hits)
    recall = true_positives / n_ground_truth
    precision = true_positives / np.arange(1, len(hits) + 1)
    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.concatenate([[0.0], precision, [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]                 # the envelope
    if recall_points is None:
        steps = np.nonzero(recall[1:] != recall[:-1])[0]
        return float(np.sum((recall[steps + 1] - recall[steps]) * precision[steps + 1]))
    levels = np.linspace(0.0, 1.0, 11) if recall_points == 11 else np.linspace(1 / recall_points, 1.0, recall_points)
    return float(np.mean([precision[recall >= level].max() if (recall >= level).any() else 0.0 for level in levels]))


def match_detections(detections, ground_truth, iou_threshold, iou=box3d_iou):
    """Decide which detections of ONE class are true positives.

    detections: list of (image_id, score, box); ground_truth: {image_id: [box, ...]}.
    In order of falling score, a detection is a true positive when its best-overlapping ground-truth box in the same
    image reaches the threshold and has not been claimed by a higher-scoring detection (Frustum PointNets' eval_det_cls).
    Returns (scores, is_true_positive, matched), where matched[k] is (image_id, index of the ground-truth box) or None.
    """
    claimed = {image_id: np.zeros(len(boxes), bool) for image_id, boxes in ground_truth.items()}
    order = sorted(range(len(detections)), key=lambda k: -detections[k][1])
    scores, hits, matched = [], [], []
    for k in order:
        image_id, score, box = detections[k]
        candidates = ground_truth.get(image_id, [])
        overlaps = [iou(box, other) for other in candidates]
        best = int(np.argmax(overlaps)) if overlaps else -1
        hit = best >= 0 and overlaps[best] >= iou_threshold and not claimed[image_id][best]
        if hit:
            claimed[image_id][best] = True
        scores.append(score); hits.append(hit); matched.append((image_id, best) if hit else None)
    return scores, hits, matched


def detection_ap(detections, ground_truth, iou_threshold, recall_points=None, iou=box3d_iou):
    """Average precision of one class. Arguments as in match_detections."""
    scores, hits, _ = match_detections(detections, ground_truth, iou_threshold, iou)
    return average_precision(scores, hits, sum(len(boxes) for boxes in ground_truth.values()), recall_points)


def box_errors(pred_box7, gt_box7):
    """Errors of one matched box in physical units; they explain why an AP is low.

    center_m     distance between the centers, meters
    size_pct     mean over l, w, h of |pred - gt| / gt, percent
    heading_deg  smallest angle between the two length axes as LINES, in [0, 90] degrees: a box turned by half a
                 turn is the same box, and many furniture labels have no defined front
    heading_flip_deg  the angle between them as DIRECTIONS, in [0, 180] degrees; it counts a reversed front as 180
    """
    pred_box7, gt_box7 = np.asarray(pred_box7, dtype=np.float64), np.asarray(gt_box7, dtype=np.float64)
    direction = abs(np.degrees(wrap_angle(pred_box7[6] - gt_box7[6])))
    return {"center_m": float(np.linalg.norm(pred_box7[:3] - gt_box7[:3])),
            "size_pct": float(100 * np.mean(np.abs(pred_box7[3:6] - gt_box7[3:6]) / gt_box7[3:6])),
            "heading_deg": float(min(direction, 180.0 - direction)), "heading_flip_deg": float(direction)}


def evaluate_boxes(detections, ground_truth, classes, iou_thresholds=(0.25,), recall_points=None):
    """detections: {class: [(image_id, score, box7)]}; ground_truth: {class: {image_id: [box7]}} -> flat metric dict.

    Per threshold t: 'ap<t>/<class>' and their mean 'map<t>'. The physical errors are averaged over the true
    positives at the first threshold.
    """
    out, errors = {}, []
    for threshold in iou_thresholds:
        per_class = []
        for name in classes:
            dets, gts = detections.get(name, []), ground_truth.get(name, {})
            scores, hits, matched = match_detections(dets, gts, threshold)
            ap = average_precision(scores, hits, sum(len(b) for b in gts.values()), recall_points)
            out[f"ap{threshold:g}/{name}"] = ap
            per_class.append(ap)
            if threshold == iou_thresholds[0]:
                order = sorted(range(len(dets)), key=lambda k: -dets[k][1])
                errors += [box_errors(dets[k][2], gts[m[0]][m[1]]) for k, m in zip(order, matched) if m]
        out[f"map{threshold:g}"] = float(np.nanmean(per_class)) if np.isfinite(per_class).any() else float("nan")
    for key in ("center_m", "size_pct", "heading_deg", "heading_flip_deg"):
        if errors:
            out[f"matched/{key}"] = float(np.mean([e[key] for e in errors]))
    return out
