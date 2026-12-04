"""Print the size of the model a stage file builds: learned weights and stored statistics per branch, and memory.

python scripts/model_size.py --stage configs/stages/system_stagewise.yaml
python scripts/model_size.py --stage configs/stages/system_stagewise.yaml --forward --dataset sunrgbd --split test

Weights are the parameters an optimizer can change. Buffers are tensors stored beside the weights that no optimizer
changes (BatchNorm running statistics, size templates). Both are 32-bit floating point (4 bytes per number) unless
the dtype column says otherwise.

Without --forward only the MoGe-2 file is read (the file holds the configuration of the geometry branch); sizes do
not depend on weight values, so the checkpoints of earlier stages are not needed and the table can be printed before
any training. --forward loads every file the stage names, runs the model on one image in evaluation mode on the GPU
and reports the peak GPU memory, which includes the activations of every layer and is larger than the weights. The
peak depends on the number of detected objects, so --forward needs the trained checkpoints.
"""
import argparse
import copy
from collections import Counter

import torch

from cage.train import engine
from cage.train.stages import BRANCHES, load_stage


def branch_sizes(model):
    """-> {branch: {"weights": count, "buffers": count, "bytes": total bytes, "dtypes": set of names}}."""
    sizes = {}
    for branch in BRANCHES:
        module = getattr(model, branch, None)
        if module is None:
            continue
        weights, buffers = list(module.parameters()), list(module.buffers())
        sizes[branch] = {"weights": sum(t.numel() for t in weights), "buffers": sum(t.numel() for t in buffers),
                         "bytes": sum(t.numel() * t.element_size() for t in weights + buffers),
                         "dtypes": Counter(str(t.dtype).replace("torch.", "") for t in weights)}
    return sizes


def construction_only(stage):
    """A copy of the stage whose `model.init` keeps only the entry needed to construct the model."""
    stage = copy.deepcopy(stage)
    stage["model"]["init"] = [entry for entry in stage["model"].get("init", []) if entry.get("source") == "moge2"]
    return stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--forward", action="store_true", help="also measure peak GPU memory of one forward pass")
    parser.add_argument("--dataset", default="sunrgbd")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    stage = load_stage(args.stage, for_training=False)
    model = engine.build_model(stage if args.forward else construction_only(stage), pretrained_detector=args.forward).eval()
    sizes = branch_sizes(model)
    print(f"{'branch':10s} {'weights':>14s} {'buffers':>12s} {'megabytes':>10s}   dtype of the weights")
    for branch, row in sizes.items():
        print(f"{branch:10s} {row['weights']:14,d} {row['buffers']:12,d} {row['bytes'] / 1e6:10.1f}   {dict(row['dtypes'])}")
    total = {key: sum(row[key] for row in sizes.values()) for key in ("weights", "buffers", "bytes")}
    print(f"{'total':10s} {total['weights']:14,d} {total['buffers']:12,d} {total['bytes'] / 1e6:10.1f}")
    if args.forward:
        from cage.data.loaders import make_loader
        model.cuda()
        point_source = stage["sources"]["points"] if stage["sources"]["points"] in ("moge2", "moge3") else None
        batch = engine.to_device(next(iter(make_loader(args.dataset, args.split, 1, model.classes, train=False, num_workers=0,
                                                       limit=1, point_source=point_source))), "cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            model(batch, stage["sources"])
        print(f"peak GPU memory, one image, evaluation mode: {torch.cuda.max_memory_allocated() / 1e6:,.0f} MB")


if __name__ == "__main__":
    main()
