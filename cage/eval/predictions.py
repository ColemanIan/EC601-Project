"""The prediction format (plan task E0): what a model or a baseline writes for one image, and how it is read back.

Every model stage, every baseline and the MoGe cache write the same layout, so one evaluation serves all of them:

  <root>/<dataset>/<split>/<sample_id>/
    depth.png       uint16, meters x 256, 0 = no prediction     (the ground-truth encoding, D2.1)
    camera.json     {"K": 3x3 in pixels, "R_gravity": 3x3}      either key may be absent
    objects.json    the D2.1 object fields plus "score"; "box3d" is in the upright frame of the PREDICTED R_gravity
    masks.npz       'masks' uint8 [N, H, W], in objects.json order
    layout.json     {"center", "size_lwh", "heading"}, upright frame
    meshes.npz      'vertices_<k>' float32 [V, 3] in the camera frame and 'faces_<k>' int32 [F, 3], k = position in objects.json
    background.npy  float32 [M, 3] points in the camera frame that belong to no object

Only the files a stage produces are written; a reader gets None for the rest.
"""
import json
from pathlib import Path

import numpy as np

from cage.data.io_depth import read_depth_png, write_depth_png


def prediction_dir(root, dataset, split, sample_id):
    return Path(root) / dataset / split / sample_id


def write_prediction(folder, depth=None, K=None, R_gravity=None, objects=None, masks=None, layout=None,
                     meshes=None, background=None):
    """Write the given parts of one image's prediction into `folder`. meshes: list of (vertices, faces) or None per object."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if depth is not None:
        write_depth_png(folder / "depth.png", depth)
    camera = {name: np.asarray(value, dtype=np.float64).tolist() for name, value in (("K", K), ("R_gravity", R_gravity)) if value is not None}
    if camera:
        (folder / "camera.json").write_text(json.dumps(camera))
    if objects is not None:
        (folder / "objects.json").write_text(json.dumps(objects, indent=1))
    if masks is not None:
        np.savez_compressed(folder / "masks.npz", masks=np.asarray(masks, dtype=np.uint8))
    if layout is not None:
        (folder / "layout.json").write_text(json.dumps(layout))
    if meshes is not None:
        arrays = {}
        for k, mesh in enumerate(meshes):
            if mesh is not None:
                arrays[f"vertices_{k}"], arrays[f"faces_{k}"] = np.asarray(mesh[0], np.float32), np.asarray(mesh[1], np.int32)
        np.savez_compressed(folder / "meshes.npz", **arrays)
    if background is not None:
        np.save(folder / "background.npy", np.asarray(background, dtype=np.float32))


def read_prediction(folder):
    """-> dict with keys depth, K, R_gravity, objects, masks, layout, meshes, background; None where a file is absent."""
    folder = Path(folder)
    load_json = lambda name: json.loads((folder / name).read_text()) if (folder / name).exists() else None
    camera = load_json("camera.json") or {}
    objects = load_json("objects.json")
    meshes = None
    if (folder / "meshes.npz").exists():
        stored = np.load(folder / "meshes.npz")
        meshes = [(stored[f"vertices_{k}"], stored[f"faces_{k}"]) if f"vertices_{k}" in stored else None
                  for k in range(len(objects or []))]
    return {"depth": read_depth_png(folder / "depth.png") if (folder / "depth.png").exists() else None,
            "K": np.array(camera["K"]) if "K" in camera else None,
            "R_gravity": np.array(camera["R_gravity"]) if "R_gravity" in camera else None,
            "objects": objects,
            "masks": np.load(folder / "masks.npz")["masks"] if (folder / "masks.npz").exists() else None,
            "layout": load_json("layout.json"),
            "meshes": meshes,
            "background": np.load(folder / "background.npy") if (folder / "background.npy").exists() else None}
