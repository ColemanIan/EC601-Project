"""results.csv -> the tables of the report (plan Phase 7), as Markdown.

python scripts/make_tables.py                                   # every table below, all experiments
python scripts/make_tables.py --experiments moge2 moge3 cage_indoor --out docs/tables.md

One table per (dataset, split): a row per experiment, a column per metric of TABLES, in results.csv's latest value
for that cell (a re-run replaces the older number). A cell is empty when the experiment has no such metric.
"""
import argparse
from pathlib import Path

from cage.eval.results import read_results

TABLES = {       # table title -> metric names as written by scripts/eval.py
    "Depth": ["metric/abs_rel", "metric/delta1", "scale/abs_rel", "affine/abs_rel", "coverage"],
    "Camera and layout": ["fov_x_err_deg", "pitch_err_deg", "roll_err_deg", "layout_iou"],
    "3D boxes": ["map0.25", "map0.15", "map0.7", "map0.5", "matched/center_m", "matched/size_pct", "matched/heading_deg"],
    "Scene": ["scene/abs_rel", "mesh/front_distance_m", "frustum_recall"],
    "Shapes": ["chamfer/all", "chamfer/none", "chamfer/slight", "chamfer/occluded"],
}


def latest(rows):
    """{(experiment, dataset, split, metric): value}, keeping the last row written for each cell."""
    return {(r["experiment"], r["dataset"], r["split"], r["metric"]): r["value"] for r in rows}


def table(cells, dataset, split, title, metrics, experiments):
    metrics = [m for m in metrics if any((e, dataset, split, m) in cells for e in experiments)]
    if not metrics:
        return ""
    lines = [f"### {title}: {dataset}/{split}", "", "| experiment | " + " | ".join(metrics) + " |", "|---|" + "---:|" * len(metrics)]
    for experiment in experiments:
        values = [cells.get((experiment, dataset, split, m)) for m in metrics]
        if any(v is not None for v in values):
            lines.append(f"| {experiment} | " + " | ".join("" if v is None else f"{v:.4g}" for v in values) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="*")
    parser.add_argument("--out")
    args = parser.parse_args()
    cells = latest(read_results())
    experiments = args.experiments or sorted({key[0] for key in cells})
    text = "\n".join(filter(None, (table(cells, dataset, split, title, metrics, experiments)
                                   for dataset, split in sorted({key[1:3] for key in cells}) for title, metrics in TABLES.items())))
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
