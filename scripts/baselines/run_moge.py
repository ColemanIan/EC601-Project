"""Run MoGe's OWN code over a split and write depth and intrinsics in the prediction format (plan task E6).

Runs in the moge-ref environment (jobs/gpu_job_mogeref.sh), which has MoGe's dependencies. It serves two purposes:
  the MoGe baselines   scripts/eval.py scores the folders it writes
  the prediction cache SceneDataset(point_source="moge2") reads the same folders during training

python scripts/baselines/run_moge.py --model moge2 --dataset sunrgbd --split train
    -> $CAGE_DATA/cache/moge2/sunrgbd/train/<sample_id>/{depth.png, camera.json}

MoGe returns intrinsics normalized by the image size, with the image spanning [0, 1]; cage/geometry/frames.py::
moge_K_to_pixels converts them to CAGE's pixel convention.
"""
import argparse
import importlib

import numpy as np
import torch

from cage.config import CACHE, PROCESSED
from cage.data.sample_io import read_sample, read_split
from cage.eval.predictions import prediction_dir, write_prediction
from cage.geometry.frames import moge_K_to_pixels

MODELS = {"moge2": ("v2", "Ruicheng/moge-2-vitb-normal"), "moge3": ("v3", "Ruicheng/moge-3-vitl")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--ckpt", help="a local model.pt; default: the Hugging Face name of the model")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    version, name = MODELS[args.model]
    model = importlib.import_module(f"moge.model.{version}").MoGeModel.from_pretrained(args.ckpt or name).cuda().eval()
    root = PROCESSED / args.dataset
    ids = read_split(root, args.split)[:args.limit]
    for count, sample_id in enumerate(ids, 1):
        sample = read_sample(root, sample_id)
        image = torch.from_numpy(sample["image"].copy()).permute(2, 0, 1).float().cuda() / 255.0
        output = model.infer(image)
        height, width = image.shape[1:]
        depth = output["depth"].float().cpu().numpy()
        depth = np.where(np.isfinite(depth) & output["mask"].cpu().numpy(), depth, 0.0)          # 0 = no prediction
        K = moge_K_to_pixels(output["intrinsics"].float().cpu().numpy(), width, height)
        write_prediction(prediction_dir(CACHE / args.model, args.dataset, args.split, sample_id), depth=depth, K=K)
        if count % 200 == 0 or count == len(ids):
            print(f"{count} / {len(ids)}", flush=True)
    print(f"wrote {CACHE / args.model / args.dataset / args.split}")


if __name__ == "__main__":
    main()
