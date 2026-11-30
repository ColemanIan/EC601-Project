"""Metric-against-noise curves (plan task E5.2): every curve must move in one direction only.

python scripts/noise_curves.py --dataset sunrgbd --split val --n 20      # writes $CAGE_RUNS/noise_curves.png

Gaussian noise of growing size is added to the ground-truth depth and to the ground-truth box centers, and each
metric is computed against the clean ground truth. A curve that goes down and then up again points to a bug in the
metric. The figure goes into the report as evidence that the metrics behave.
"""
import argparse

import numpy as np

from cage.config import PROCESSED, RUNS
from cage.data.sample_io import read_sample, read_split
from cage.eval.boxes3d import evaluate_boxes
from cage.eval.depth import depth_metrics, mean_of_dicts
from cage.eval.evaluate import BOX_PROTOCOL
from cage.geometry.boxes import box7_from_dict

DEPTH_NOISE = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05)                         # relative, 0.1% to 5%
CENTER_NOISE = (0.05, 0.1, 0.2, 0.5)                                          # meters
DEPTH_METRICS = ("metric/abs_rel", "kitti/rmse", "kitti/silog", "metric/delta1")


def curves(samples, classes, threshold, rng):
    depth_rows = {level: [] for level in DEPTH_NOISE}
    for sample in samples:
        gt = sample["depth"]
        for level in DEPTH_NOISE:
            noisy = np.where(gt > 0, gt * (1 + level * rng.normal(size=gt.shape)), 0.0)
            depth_rows[level].append(depth_metrics(noisy, gt, alignments=("metric",)))
    depth_curves = {name: [mean_of_dicts(depth_rows[level])[name] for level in DEPTH_NOISE] for name in DEPTH_METRICS}
    truths, box_curve = {}, []
    for sample in samples:
        for obj in sample["objects"]:
            if obj["box3d"] and obj["class"] in classes:
                truths.setdefault(obj["class"], {}).setdefault(sample["meta"]["sample_id"], []).append(box7_from_dict(obj["box3d"]))
    for level in CENTER_NOISE:
        detections = {name: [(image_id, 1.0, box + np.r_[level * rng.normal(size=3), 0, 0, 0, 0]) for image_id, boxes in per_image.items() for box in boxes]
                      for name, per_image in truths.items()}
        box_curve.append(evaluate_boxes(detections, truths, classes, (threshold,))[f"map{threshold:g}"])
    return depth_curves, box_curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sunrgbd")
    parser.add_argument("--split", default="val")
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = PROCESSED / args.dataset
    samples = [read_sample(root, i) for i in read_split(root, args.split)[:args.n]]
    classes, thresholds, _ = BOX_PROTOCOL[args.dataset]
    depth_curves, box_curve = curves(samples, classes, thresholds[0], np.random.default_rng(0))
    fig, axes = plt.subplots(1, len(DEPTH_METRICS) + 1, figsize=(4 * (len(DEPTH_METRICS) + 1), 3.2))
    for ax, name in zip(axes, DEPTH_METRICS):
        ax.plot(DEPTH_NOISE, depth_curves[name], marker="o"); ax.set_xscale("log"); ax.set_title(name); ax.set_xlabel("relative depth noise")
    axes[-1].plot(CENTER_NOISE, box_curve, marker="o"); axes[-1].set_title(f"3D box mAP at IoU {thresholds[0]}"); axes[-1].set_xlabel("center noise (m)")
    fig.tight_layout()
    out = RUNS / "noise_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    for name, values in {**depth_curves, "box mAP": box_curve}.items():
        steps = np.sign(np.diff(values))
        print(f"{'ok ' if len(set(steps[steps != 0])) <= 1 else 'BUMP'}  {name}: {np.round(values, 4).tolist()}")


if __name__ == "__main__":
    main()
