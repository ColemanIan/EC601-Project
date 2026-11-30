"""Write predicted KITTI boxes as KITTI label files for the official C++ evaluator (plan task E3).

python scripts/write_kitti_labels.py --pred $CAGE_RUNS/<experiment>/kitti_object/val --out $CAGE_RUNS/<experiment>/kitti_labels
frustum-pointnets/train/kitti_eval/evaluate_object_3d_offline $CAGE_DATA/raw/kitti/object/training/label_2 $CAGE_RUNS/<experiment>/kitti_labels

The line format is in cage/eval/kitti_labels.py. The evaluator reads <out>/data/<sample_id>.txt and scores only the samples that have a file.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cage.config import PROCESSED
from cage.eval.kitti_labels import kitti_label_line
from cage.eval.predictions import read_prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out) / "data"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for folder in sorted(p for p in Path(args.pred).iterdir() if p.is_dir()):
        meta = json.loads((PROCESSED / "kitti_object" / "samples" / folder.name / "meta.json").read_text())
        objects = read_prediction(folder)["objects"] or []
        lines = [kitti_label_line(o, np.array(meta["t_cam2"])) for o in objects if o.get("box3d")]
        (out / f"{folder.name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n += 1
    print(f"wrote {n} label files to {out}")


if __name__ == "__main__":
    main()
