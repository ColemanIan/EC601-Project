"""Size statistics of a processed dataset's training split (plan task P4.3), numpy only.

The box head does not regress an object's size directly. It classifies which CLASS the size belongs to and
regresses the relative difference from that class's mean size (the "template"). The templates are computed once
from the training labels and stored in configs/size_templates_<dataset>.json, which is committed, so the numbers a
checkpoint was trained with are in the repository's history.
"""
import json
from pathlib import Path

import numpy as np

from cage.data.sample_io import read_split
from cage.geometry.box_encoding import canonical_layout
from cage.geometry.boxes import box7_from_dict


def size_templates(root, classes, split="train"):
    """-> {"classes": {name: mean [l, w, h]}, "counts": {name: boxes}, "layout": {"center", "size_lwh"} or None}.

    Reads only objects.json and layout.json of every sample. The layout statistics are taken over the canonical
    form of each room box, the form the layout head predicts. A class without any box is an error.
    """
    root = Path(root)
    sizes, layouts = {name: [] for name in classes}, []
    for sample_id in read_split(root, split):
        folder = root / "samples" / sample_id
        for obj in json.loads((folder / "objects.json").read_text()):
            if obj["class"] in sizes and obj["box3d"] is not None:
                sizes[obj["class"]].append(obj["box3d"]["size_lwh"])
        if (folder / "layout.json").exists():
            layouts.append(canonical_layout(box7_from_dict(json.loads((folder / "layout.json").read_text()))))
    empty = [name for name, values in sizes.items() if not values]
    if empty:
        raise ValueError(f"no 3D box of class {empty} in {root}/{split}")
    layout = None
    if layouts:
        mean = np.mean(layouts, axis=0)
        layout = {"center": mean[:3].round(4).tolist(), "size_lwh": mean[3:6].round(4).tolist()}
    return {"classes": {name: np.mean(values, axis=0).round(4).tolist() for name, values in sizes.items()},
            "counts": {name: len(values) for name, values in sizes.items()}, "layout": layout}
