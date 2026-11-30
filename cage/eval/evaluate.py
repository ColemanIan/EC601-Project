"""Score one prediction folder against one processed dataset split (plan task E5.3).

evaluate_split reads each sample's ground truth and its prediction and runs every metric whose inputs exist in
both. scripts/eval.py is the command-line front end; it prints the table and appends it to results.csv.
"""
import json
from pathlib import Path

import numpy as np

from cage.config import PROCESSED
from cage.data.sample_io import read_sample, read_split
from cage.eval import depth as depth_eval
from cage.eval.boxes3d import evaluate_boxes
from cage.eval.frustum import frustum_recall
from cage.eval.layout import camera_errors, layout_iou
from cage.eval.mesh import chamfer_by_group, chamfer_distance, one_way_distance
from cage.eval.predictions import read_prediction
from cage.eval.scene import scene_abs_rel
from cage.geometry.boxes import box2d_iou, box7_from_dict
from cage.geometry.camera import unproject_depth
from cage.geometry.frames import KITTI_CLASSES, MATCH_IOU, SUNRGBD_CLASSES, box_between_upright_frames, fov_x_degrees
from cage.geometry.mesh_ops import sample_surface

# What each scene dataset is scored with: its classes, the 3D IoU thresholds, and how AP is averaged.
BOX_PROTOCOL = {"sunrgbd": (SUNRGBD_CLASSES, (0.25, 0.15), None),          # Frustum PointNets' and Total3D's thresholds
                "kitti_object": (KITTI_CLASSES, (0.7, 0.5), 11)}            # KITTI's thresholds, 11 recall points (R11)
MESH_POINTS = 10000


def box_in_true_upright_frame(box, R_gravity_pred, R_gravity_gt):
    """A predicted box7 lives in the upright frame of the PREDICTED gravity; move it to the true upright frame.
    Without a predicted gravity the stage used the true one, and the box is already there."""
    return box if R_gravity_pred is None else box_between_upright_frames(box, R_gravity_pred, R_gravity_gt)


def match_by_box2d(pred_boxes, gt_boxes):
    """For each predicted 2D box: the index of the ground-truth box it overlaps most, or -1 below MATCH_IOU."""
    matches = []
    for box in pred_boxes:
        overlaps = [box2d_iou(box, other) for other in gt_boxes]
        best = int(np.argmax(overlaps)) if overlaps else -1
        matches.append(best if best >= 0 and overlaps[best] >= MATCH_IOU else -1)
    return matches


def evaluate_scene_split(pred_root, dataset, split, limit=None, processed=PROCESSED):
    root = Path(processed) / dataset
    classes, thresholds, recall_points = BOX_PROTOCOL.get(dataset, ((), (), None))
    per_image, detections, truths, gt_instances, pred_instances = [], {}, {}, [], []
    ids = read_split(root, split)[:limit]
    n_found = 0
    for sample_id in ids:
        folder = Path(pred_root) / sample_id
        if not folder.exists():
            continue
        n_found += 1
        gt, pred = read_sample(root, sample_id), read_prediction(folder)
        meta, row = gt["meta"], {}
        K_gt, R_gt = np.array(meta["K"]), np.array(meta["R_gravity"])
        if pred["depth"] is not None and gt["depth"] is not None:
            row.update(depth_eval.depth_metrics(pred["depth"], gt["depth"]))
            if pred["K"] is not None:
                valid = depth_eval.valid_pair(pred["depth"], gt["depth"])
                if valid.any():
                    row.update(depth_eval.point_metrics(unproject_depth(pred["depth"], pred["K"])[0],
                                                        unproject_depth(gt["depth"], K_gt)[0], valid))
        if pred["K"] is not None:
            row["fov_x_err_deg"] = abs(fov_x_degrees(pred["K"], meta["width"]) - fov_x_degrees(K_gt, meta["width"]))
        if pred["R_gravity"] is not None and meta["has_layout"]:
            row.update(camera_errors(pred["R_gravity"], R_gt))
        if pred["layout"] is not None and gt["layout"] is not None:
            row["layout_iou"] = layout_iou(box_in_true_upright_frame(box7_from_dict(pred["layout"]), pred["R_gravity"], R_gt),
                                           box7_from_dict(gt["layout"]))
        objects = pred["objects"] or []
        gt_objects = [o for o in gt["objects"] if o["class"] in classes]
        for obj in gt_objects:
            if obj["box3d"] is not None:
                truths.setdefault(obj["class"], {}).setdefault(sample_id, []).append(box7_from_dict(obj["box3d"]))
        for obj in objects:
            if obj.get("box3d") is not None and obj["class"] in classes:
                box = box_in_true_upright_frame(box7_from_dict(obj["box3d"]), pred["R_gravity"], R_gt)
                detections.setdefault(obj["class"], []).append((sample_id, obj.get("score", 1.0), box))
        matches = match_by_box2d([o["bbox2d_amodal"] for o in objects], [o["bbox2d_amodal"] for o in gt_objects])
        if objects and gt["instances"] is not None and gt_objects and gt["depth"] is not None:
            recall = frustum_recall(gt["instances"], [o["id"] for o in gt_objects], gt["depth"] > 0,
                                    [o["bbox2d_amodal"] for o in objects], [o["bbox2d_amodal"] for o in gt_objects])
            if np.isfinite(recall).any():
                row["frustum_recall"] = float(np.nanmean(recall))
        if pred["masks"] is not None and gt["instances"] is not None:
            size = {"image_id": len(gt_instances) + 1, "height": meta["height"], "width": meta["width"]}   # COCO wants integer ids
            gt_instances.append(dict(size, objects=[{"class": o["class"], "bbox": o["bbox2d_amodal"], "mask": gt["instances"] == o["id"]}
                                                    for o in gt_objects if o["has_mask"]]))
            pred_instances.append(dict(size, objects=[{"class": o["class"], "bbox": o["bbox2d_amodal"], "mask": m.astype(bool),
                                                       "score": o.get("score", 1.0)} for o, m in zip(objects, pred["masks"])]))
        if pred["meshes"] is not None and gt["depth"] is not None:
            row.update(scene_abs_rel(pred["meshes"], pred["background"], K_gt, gt["depth"]))
            points_gt = unproject_depth(gt["depth"], K_gt)[0]
            front = []
            for mesh, j in zip(pred["meshes"], matches):
                if mesh is None or j < 0 or gt["instances"] is None:
                    continue
                visible = (gt["instances"] == gt_objects[j]["id"]) & (gt["depth"] > 0)
                if visible.sum() >= 20:
                    front.append(one_way_distance(points_gt[visible], sample_surface(mesh[0], mesh[1], MESH_POINTS)))
            if front:
                row["mesh/front_distance_m"] = float(np.mean(front))
        per_image.append(row)
    out = depth_eval.mean_of_dicts(per_image)
    out["samples"] = n_found
    if detections and thresholds:
        out.update(evaluate_boxes(detections, truths, classes, thresholds, recall_points))
    if pred_instances:
        from cage.eval.instances2d import instance_ap
        out.update(instance_ap(gt_instances, pred_instances, list(classes)))
    return out


def evaluate_shape_split(pred_root, split, limit=None, processed=PROCESSED):
    """pix3d: the full-shape chamfer distance between each predicted mesh and the sample's points, by occlusion flag.

    Both are in the normalized model frame. The predicted mesh is stored as mesh 0 of the sample's meshes.npz.
    """
    root = Path(processed) / "pix3d"
    distances, groups = [], []
    for sample_id in read_split(root, split)[:limit]:
        mesh_file = Path(pred_root) / sample_id / "meshes.npz"
        if not mesh_file.exists():
            continue
        stored = np.load(mesh_file)
        meta = json.loads((root / "samples" / sample_id / "meta.json").read_text())
        predicted = sample_surface(stored["vertices_0"], stored["faces_0"], MESH_POINTS)
        distances.append(chamfer_distance(predicted, np.load(root / "samples" / sample_id / "points.npy")))
        groups.append(meta["occlusion"])
    if not distances:
        return {"samples": 0}
    return dict(chamfer_by_group(distances, groups), samples=len(distances))


def evaluate_split(pred_root, dataset, split, limit=None, processed=PROCESSED):
    """-> {metric name: value} for the prediction folder <...>/<dataset>/<split>."""
    if dataset == "pix3d":
        return evaluate_shape_split(pred_root, split, limit, processed)
    return evaluate_scene_split(pred_root, dataset, split, limit, processed)
