"""Train one stage (every training task of the plan).

python scripts/train.py --stage configs/stages/frustum_gt_sunrgbd.yaml --check         # read and check the file only
python scripts/train.py --stage configs/stages/frustum_gt_sunrgbd.yaml --describe      # build the model, print what learns
python scripts/train.py --stage configs/stages/frustum_gt_sunrgbd.yaml --limit 8       # overfit 8 samples (a correctness check)
python scripts/train.py --stage configs/stages/frustum_gt_sunrgbd.yaml                 # the real run; resumes from last.pt

Outputs go to $CAGE_RUNS/<stage name>/: stage.json (the settings used), log.jsonl (every loss term), last.pt.
"""
import argparse

from cage.train.stages import load_stage, term_weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--check", action="store_true", help="check the stage file and stop (needs no GPU and no data)")
    parser.add_argument("--describe", action="store_true", help="build the model, print trainable parts and loss weights, and stop")
    parser.add_argument("--limit", type=int, help="train on the first N samples only, into <name>_overfit/")
    parser.add_argument("--max-steps", type=int, help="stop after N steps and log every step")
    parser.add_argument("--epochs", type=int, help="override schedule.epochs (use with --limit)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    stage = load_stage(args.stage)
    if args.epochs:
        stage["schedule"]["epochs"] = args.epochs
    print(f"stage {stage['name']} ({stage['track']}): branches {stage['model']['branches']}, sources {stage['sources']}")
    weights = term_weights(stage)
    from cage.losses.weights import GROUPS
    for group in stage["losses"]:
        print(f"  {group:12s} " + ", ".join(f"{term} x {weights[term]:g}" for term in GROUPS[group]))
    if args.check:
        return
    from cage.train import engine, freeze
    if args.describe:
        model = engine.build_model(stage)
        freeze.train_mode(model, stage)
        print(freeze.format_description(freeze.describe(model)))
        return
    run = engine.train(stage, args.limit, args.max_steps, args.device, args.workers)
    print(f"done: {run}")


if __name__ == "__main__":
    main()
