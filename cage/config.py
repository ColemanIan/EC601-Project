import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("CAGE_DATA", Path(__file__).resolve().parents[1] / "data"))
RAW = DATA_ROOT / "raw"
PROCESSED = DATA_ROOT / "processed"
CACHE = DATA_ROOT / "cache"
RUNS = Path(os.environ.get("CAGE_RUNS", DATA_ROOT.parent / "runs"))
WEIGHTS = DATA_ROOT / "weights"                 # third-party checkpoints: weights/moge2/model.pt, weights/total3d/...
REPO = Path(__file__).resolve().parents[1]


def resolve(path):
    """A path from a stage file -> Path. "$CAGE_DATA", "$CAGE_RUNS" and "$REPO" at its start are replaced by the
    folders above, so stage files hold no machine-specific paths."""
    path = str(path)
    for name, folder in (("$CAGE_DATA", DATA_ROOT), ("$CAGE_RUNS", RUNS), ("$REPO", REPO)):
        if path.startswith(name):
            return folder / path[len(name):].lstrip("/")
    return Path(path)
