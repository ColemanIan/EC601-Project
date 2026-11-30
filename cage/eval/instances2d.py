"""2D instance metrics (plan task E4.1): mask and box AP by the standard COCO evaluation code (pycocotools)."""
import numpy as np


def coco_ground_truth(samples, classes):
    """samples: [{'image_id', 'height', 'width', 'objects': [{'class', 'bbox', 'mask'}]}] -> a COCO dataset dict.

    bbox is [x1, y1, x2, y2] (CAGE); COCO wants [x, y, width, height]. mask is a bool [H, W] array.
    """
    from pycocotools import mask as mask_utils
    images, annotations = [], []
    for sample in samples:
        images.append({"id": sample["image_id"], "height": sample["height"], "width": sample["width"]})
        for obj in sample["objects"]:
            if obj["class"] not in classes:
                continue
            x1, y1, x2, y2 = obj["bbox"]
            rle = mask_utils.encode(np.asfortranarray(obj["mask"].astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            annotations.append({"id": len(annotations) + 1, "image_id": sample["image_id"],
                                "category_id": classes.index(obj["class"]) + 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                                "segmentation": rle, "area": float(obj["mask"].sum()), "iscrowd": 0})
    return {"images": images, "annotations": annotations,
            "categories": [{"id": k + 1, "name": name} for k, name in enumerate(classes)]}


def coco_results(samples, classes):
    """The same sample structure with a 'score' per object -> a COCO results list."""
    from pycocotools import mask as mask_utils
    results = []
    for sample in samples:
        for obj in sample["objects"]:
            if obj["class"] not in classes:
                continue
            x1, y1, x2, y2 = obj["bbox"]
            rle = mask_utils.encode(np.asfortranarray(obj["mask"].astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            results.append({"image_id": sample["image_id"], "category_id": classes.index(obj["class"]) + 1,
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "segmentation": rle, "score": float(obj["score"])})
    return results


def instance_ap(gt_samples, pred_samples, classes):
    """-> {'mask/ap', 'mask/ap50', 'box/ap', 'box/ap50'}. AP averages IoU thresholds 0.50 to 0.95; AP50 uses 0.50 only."""
    import contextlib
    import io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    results = coco_results(pred_samples, classes)
    if not results:
        return {"mask/ap": 0.0, "mask/ap50": 0.0, "box/ap": 0.0, "box/ap50": 0.0}
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):                    # pycocotools prints its own tables
        gt = COCO()
        gt.dataset = coco_ground_truth(gt_samples, classes)
        gt.createIndex()
        detections = gt.loadRes(results)
        for name, kind in (("mask", "segm"), ("box", "bbox")):
            evaluation = COCOeval(gt, detections, kind)
            evaluation.evaluate(); evaluation.accumulate(); evaluation.summarize()
            out[f"{name}/ap"], out[f"{name}/ap50"] = float(evaluation.stats[0]), float(evaluation.stats[1])
    return out
