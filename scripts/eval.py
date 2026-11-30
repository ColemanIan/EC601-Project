"""Score a prediction folder and record the numbers (plan task E5.3).

python scripts/eval.py --pred $CAGE_RUNS/<experiment>/sunrgbd/test --dataset sunrgbd --split test
python scripts/eval.py --pred ... --dataset sunrgbd --split test --experiment my_name --no-record

The experiment name defaults to the folder three levels above the split folder: <experiment>/<dataset>/<split>.
"""
import argparse
from pathlib import Path

from cage.eval.evaluate import evaluate_split
from cage.eval.results import append_results, results_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="the folder that holds one sub-folder per sample id")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--experiment")
    parser.add_argument("--limit", type=int, help="score the first N samples of the split only")
    parser.add_argument("--no-record", action="store_true", help="print the table without appending to results.csv")
    args = parser.parse_args()
    experiment = args.experiment or Path(args.pred).resolve().parents[1].name
    metrics = evaluate_split(args.pred, args.dataset, args.split, args.limit)
    print(f"{experiment}  {args.dataset}/{args.split}  ({metrics.get('samples', 0)} samples)")
    for name, value in metrics.items():
        print(f"  {name:<28}{value:>12.4f}")
    if metrics.get("samples", 0) == 0:
        raise SystemExit(f"no sample of {args.dataset}/{args.split} has a folder under {args.pred}")
    if not args.no_record:
        append_results(experiment, args.dataset, args.split, metrics)
        print(f"appended {len(metrics)} rows to {results_path()}")


if __name__ == "__main__":
    main()
