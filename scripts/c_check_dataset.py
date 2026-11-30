import argparse, random
import numpy as np
from cage.config import PROCESSED
from cage.data.sample_io import read_sample, read_split
from cage.geometry.camera import unproject_depth, project_points
from cage.geometry.boxes import box3d_corners, points_in_box

def iou2d(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h + 1e-9)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--n", type=int, default=50)
    args = p.parse_args()
    root = PROCESSED / args.dataset
    ids = [i for split in ("train", "val", "test") for i in read_split(root, split)]
    random.seed(0)
    pick = random.sample(ids, min(args.n, len(ids)))
    results = {}

    # 1. Completeness: every listed sample loads, and its arrays have the image's size
    bad = []
    for i in ids:
        try:
            s = read_sample(root, i)
            H, W = s["image"].shape[:2]
            assert s["depth"] is None or s["depth"].shape == (H, W)
            assert s["instances"] is None or s["instances"].shape == (H, W)
        except Exception as e:
            bad.append((i, repr(e)))
    results["completeness"] = (not bad, f"{len(bad)} of {len(ids)} samples fail" + (f"; first: {bad[0]}" if bad else ""))

    ious, empty, tall, valid_ratio, medians = [], 0, 0, [], []
    for i in pick:
        s = read_sample(root, i)
        m = s["meta"]
        K, R = np.array(m["K"]), np.array(m["R_gravity"])
        if s["depth"] is not None:
            pts, valid = unproject_depth(s["depth"], K)
            valid_ratio.append(valid.mean())
            medians.append(np.median(s["depth"][valid]))
            pts_U = pts[valid] @ R.T                       # into the upright frame, like the boxes
        for o in s["objects"]:
            if o["box3d"] is None:
                continue
            b = o["box3d"]
            corners_cam = box3d_corners(b["center"], b["size_lwh"], b["heading"]) @ R    # upright -> camera
            if (corners_cam[:, 2] > 0.1).all():
                uv = project_points(corners_cam, K)
                proj = [max(uv[:, 0].min(), 0), max(uv[:, 1].min(), 0),
                        min(uv[:, 0].max(), m["width"] - 1), min(uv[:, 1].max(), m["height"] - 1)]
                ious.append(iou2d(proj, o["bbox2d_amodal"]))
            x1, y1, x2, y2 = o["bbox2d_amodal"]
            if s["depth"] is not None and y2 - y1 >= 25:
                tall += 1
                empty += not points_in_box(pts_U, b["center"], b["size_lwh"], b["heading"]).any()

    # 2. Box reprojection: box3d, K and R_gravity agree with the stored amodal 2D box
    if ious:
        results["box reprojection"] = (np.median(ious) > 0.99, f"median IoU {np.median(ious):.3f} (needs > 0.99)")
    # 3. Points in boxes: depth and boxes are in the same place
    if tall:
        results["points in boxes"] = (empty / tall < 0.05, f"{empty} of {tall} boxes at least 25 px tall hold no depth point (needs < 5%)")
    # 4. Depth statistics, compared by eye with the expectations in D7.4
    if valid_ratio:
        results["depth statistics"] = (True, f"valid-pixel ratio {np.mean(valid_ratio):.3f}, median depth {np.median(medians):.2f} m")

    for name, (ok, msg) in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}")

if __name__ == "__main__":
    main()