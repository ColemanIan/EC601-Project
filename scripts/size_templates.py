"""Compute the mean box size of every class (and the mean room) from a training split (plan task P4.3).

python scripts/size_templates.py --dataset sunrgbd        ->  configs/size_templates_sunrgbd.json
python scripts/size_templates.py --dataset kitti_object   ->  configs/size_templates_kitti_object.json

Commit the JSON files: the frustum networks and the layout head are trained against these numbers.
"""
import argparse
import json

from cage.config import PROCESSED, REPO
from cage.data.templates import size_templates
from cage.geometry.frames import KITTI_CLASSES, SUNRGBD_CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["sunrgbd", "kitti_object"])
    args = parser.parse_args()
    classes = SUNRGBD_CLASSES if args.dataset == "sunrgbd" else KITTI_CLASSES
    stats = size_templates(PROCESSED / args.dataset, classes)
    out = REPO / "configs" / f"size_templates_{args.dataset}.json"
    out.write_text(json.dumps(stats, indent=1))
    for name in classes:
        print(f"{name:14s} {stats['counts'][name]:6d} boxes   l, w, h = {stats['classes'][name]}")
    print(f"layout: {stats['layout']}\nwrote {out}")


if __name__ == "__main__":
    main()
