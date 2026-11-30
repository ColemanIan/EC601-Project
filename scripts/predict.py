"""Write a model's predictions for a split, in the prediction format that scripts/eval.py scores.

python scripts/predict.py --stage configs/stages/frustum_gt_sunrgbd.yaml --dataset sunrgbd --split test
python scripts/predict.py --stage ... --dataset sunrgbd --split test --set boxes=detector points=moge2
python scripts/predict.py --stage configs/stages/mesh_clean.yaml --dataset pix3d --split test [--occlude]

The model is built from the stage file (branches and init), then $CAGE_RUNS/<name>/last.pt is loaded if it exists
(or --ckpt; --init-only skips it, to score the weights a stage starts from). --set overrides entries of the stage's `sources` for this run, which is how a network trained with
teacher forcing is scored on predicted inputs. --name gives the output its own experiment name:
predictions go to $CAGE_RUNS/<name>/predictions/<dataset>/<split>/.
"""
import argparse
from pathlib import Path

import torch

from cage.config import RUNS
from cage.eval.predict import predict_shapes, predict_split
from cage.train import checkpoint, engine
from cage.train.stages import SOURCE_CHOICES, load_stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--ckpt", help="a CAGE checkpoint; default $CAGE_RUNS/<stage name>/last.pt when it exists")
    parser.add_argument("--init-only", action="store_true", help="do not load last.pt: score the weights the stage starts from")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override sources, e.g. boxes=detector")
    parser.add_argument("--name", help="experiment name of the output; default: the stage name")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--occlude", action="store_true", help="pix3d only: paste each sample's fixed occluder before predicting")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    stage = load_stage(args.stage, for_training=False)
    sources = dict(stage["sources"])
    for item in args.set:
        key, value = item.split("=")
        sources[key] = None if value in ("none", "null") else value
        assert sources[key] in SOURCE_CHOICES[key], f"{key}={value}: choices are {SOURCE_CHOICES[key]}"
    model = engine.build_model(stage)
    file = Path(args.ckpt) if args.ckpt else RUNS / stage["name"] / "last.pt"
    if args.init_only:
        print("using the stage's init weights only")
    elif args.ckpt or file.exists():
        checkpoint.load_strict(model, torch.load(file, map_location="cpu", weights_only=True)["model"], str(file))
        print(f"loaded {file}")
    model.to(args.device).eval()
    root = RUNS / (args.name or stage["name"]) / "predictions"
    if args.dataset == "pix3d":                                  # the mesh head alone, on Pix3D crops
        predict_shapes(model, args.split, root, args.limit, args.occlude, args.device)
    else:
        point_source = sources["points"] if sources["points"] in ("moge2", "moge3") else None
        predict_split(model, sources, args.dataset, args.split, root, args.limit, point_source, args.device)
    print(f"wrote {root / args.dataset / args.split}\nscore it with: python scripts/eval.py --pred {root / args.dataset / args.split} "
          f"--dataset {args.dataset} --split {args.split} --experiment {args.name or stage['name']}")


if __name__ == "__main__":
    main()
