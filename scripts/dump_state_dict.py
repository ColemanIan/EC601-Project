"""List the tensors inside a checkpoint: name, shape, and a total per top-level part.

python scripts/dump_state_dict.py $CAGE_DATA/weights/moge2/model.pt
python scripts/dump_state_dict.py $CAGE_RUNS/frustum_gt_sunrgbd/last.pt --part frustum.box
python scripts/dump_state_dict.py $CAGE_DATA/weights/total3d/pretrained_model.pth --trusted

Works on the three kinds of file CAGE reads (cage/train/checkpoint.py). Use it when a strict load fails: the error
names the keys, and this shows what the file really holds. --trusted is needed for Total3D's file, which is an old
pickle that PyTorch's safe loader refuses; use it only on files from a source you trust.
"""
import argparse
from collections import Counter

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--part", default="", help="list only the keys that start with this prefix")
    parser.add_argument("--trusted", action="store_true")
    args = parser.parse_args()
    checkpoint = torch.load(args.file, map_location="cpu", weights_only=not args.trusted)
    print("top-level keys:", list(checkpoint))
    state = next(checkpoint[key] for key in ("model", "model_state_dict") if key in checkpoint)
    totals = Counter()
    for name, tensor in state.items():
        totals[name.split(".")[0]] += tensor.numel()
        if args.part and name.startswith(args.part):
            print(f"  {name:70s} {tuple(tensor.shape)}")
    for part, count in totals.items():
        print(f"{part:30s} {count:14,d} values")


if __name__ == "__main__":
    main()
