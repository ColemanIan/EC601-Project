"""results.csv: one row per number the project reports (plan task E5.3).

Columns: date, git_commit, experiment, dataset, split, metric, value. The commit ties every number to the code
that produced it. The file lives in the repository root unless $CAGE_RESULTS names another path.
"""
import csv
import datetime
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COLUMNS = ["date", "git_commit", "experiment", "dataset", "split", "metric", "value"]


def results_path():
    return Path(os.environ.get("CAGE_RESULTS", REPO / "results.csv"))


def git_commit():
    """Short hash of the checked-out commit, with '+' appended when files differ from it; 'unknown' outside git."""
    run = lambda *args: subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    commit = run("rev-parse", "--short", "HEAD")
    if commit.returncode != 0:
        return "unknown"
    return commit.stdout.strip() + ("+" if run("status", "--porcelain", "--untracked-files=no").stdout.strip() else "")


def append_results(experiment, dataset, split, metrics, path=None):
    """metrics: {name: value}. Appends one row per metric and returns the rows."""
    path = Path(path) if path else results_path()
    today, commit = datetime.date.today().isoformat(), git_commit()
    rows = [[today, commit, experiment, dataset, split, name, f"{float(value):.6g}"] for name, value in metrics.items()]
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(COLUMNS)
        writer.writerows(rows)
    return rows


def read_results(path=None):
    """-> list of dicts, one per row, with 'value' as a float."""
    path = Path(path) if path else results_path()
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [dict(row, value=float(row["value"])) for row in csv.DictReader(f)]
