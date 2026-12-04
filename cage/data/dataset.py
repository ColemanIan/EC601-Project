"""PyTorch Dataset classes over the processed datasets (plan task D7.1).

SceneDataset reads one split of a scene dataset (kitti_depth_val, kitti_object, kitti_object_occ, sunrgbd).
ObjectShapeDataset reads one split of pix3d. RandomFlip and OccludeCrop are their training-time transforms.
Class lists and the mirror matrix come from the frame registry.

With point_source="moge2" (or "moge3") a sample also carries the cached prediction of that model for the image:
depth_pred [H, W] and K_pred [3, 3], read from $CAGE_DATA/cache/<point_source>/<dataset>/<split>/<sample_id>/ in the
prediction format (cage/eval/predictions.py). The cache is written by scripts/baselines/run_moge.py.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils

from cage.config import CACHE, PROCESSED
from cage.data.occlusion import occlude_array
from cage.data.sample_io import read_sample, read_split
from cage.eval.predictions import prediction_dir, read_prediction
from cage.geometry.frames import KITTI_CLASSES, M_MIRROR, SUNRGBD_CLASSES  # noqa: F401  (the class lists are re-exported: version 1 code imports them from here)


def box7(b):
    """box3d dict (or None) -> [cx, cy, cz, l, w, h, heading]; zeros for None."""
    return [*b["center"], *b["size_lwh"], b["heading"]] if b else [0.0] * 7

class SceneDataset(torch.utils.data.Dataset):
    """One split of a scene dataset in the D2.1 format. `root` replaces processed/<name> and `cache_root` replaces
    $CAGE_DATA/cache/<point_source>, for tests. require_masks drops the images without instance masks: a detector
    trained on them would learn that their (unlabeled) objects are background."""
    def __init__(self, name, split, classes=None, transform=None, root=None, point_source=None, cache_root=None, require_masks=False):
        self.root = Path(root) if root is not None else PROCESSED / name
        self.name, self.split, self.ids = name, split, read_split(self.root, split)
        if require_masks:                 # keep only the images whose objects have instance masks (KITTI: those KINS covers)
            self.ids = [i for i in self.ids if json.loads((self.root / "samples" / i / "meta.json").read_text())["has_masks"]]
        self.classes, self.transform = classes, transform
        self.cache = None if point_source is None else Path(cache_root) if cache_root is not None else CACHE / point_source

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        s = read_sample(self.root, self.ids[i])
        m = s["meta"]
        H, W = m["height"], m["width"]
        objs = [o for o in s["objects"] if self.classes is None or o["class"] in self.classes]
        amodal = None
        if m["has_amodal_masks"]:
            amodal = torch.from_numpy(np.stack(
                [mask_utils.decode(o["mask_amodal"]) if o["mask_amodal"] else np.zeros((H, W), np.uint8) for o in objs]
                or [np.zeros((0, H, W), np.uint8)]).reshape(-1, H, W))
        out = {
            "image": torch.from_numpy(s["image"].copy()).permute(2, 0, 1).float() / 255.0,     # [3, H, W] in [0, 1]
            "depth": torch.from_numpy(s["depth"]) if s["depth"] is not None else torch.zeros(H, W),   # 0 = invalid
            "K": torch.tensor(m["K"], dtype=torch.float32),
            "R_gravity": torch.tensor(m["R_gravity"], dtype=torch.float32),
            "instances": torch.from_numpy(s["instances"]).long() if s["instances"] is not None else torch.zeros(H, W, dtype=torch.int64),
            "has_masks": bool(m["has_masks"]),                # false: `instances` is all zeros and means "no labels"
            "boxes2d": torch.tensor([o["bbox2d_amodal"] for o in objs], dtype=torch.float32).reshape(-1, 4),
            "boxes2d_vis": torch.tensor([o["bbox2d_visible"] for o in objs], dtype=torch.float32).reshape(-1, 4),
            "boxes3d": torch.tensor([box7(o["box3d"]) for o in objs], dtype=torch.float32).reshape(-1, 7),
            "has_box3d": torch.tensor([o["box3d"] is not None for o in objs], dtype=torch.bool),
            "labels": torch.tensor([self.classes.index(o["class"]) if self.classes else 0 for o in objs], dtype=torch.int64),
            "instance_ids": torch.tensor([o["id"] for o in objs], dtype=torch.int64),
            "masks_amodal": amodal,                                                         # [N, H, W] uint8 or None
            "layout": torch.tensor(box7(s["layout"]), dtype=torch.float32) if s["layout"] else None,
            "meta": m,
        }
        if self.cache is not None:
            cached = read_prediction(prediction_dir(self.cache, self.name, self.split, self.ids[i]))
            if cached["depth"] is None or cached["K"] is None:
                raise FileNotFoundError(f"no cached prediction for {self.name}/{self.split}/{self.ids[i]} under {self.cache}")
            out["depth_pred"] = torch.from_numpy(cached["depth"])                            # [H, W] meters, 0 = invalid
            out["K_pred"] = torch.tensor(cached["K"], dtype=torch.float32)
        return self.transform(out) if self.transform else out

class RandomFlip:
    """Horizontal flip of a SceneDataset sample with probability p."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, s):
        if torch.rand(()) >= self.p:
            return s
        W = s["image"].shape[-1]
        M = torch.tensor(M_MIRROR, dtype=s["R_gravity"].dtype)      # mirrors x; from the frame registry
        for k in ("image", "depth", "instances", "masks_amodal", "depth_pred"):
            if s.get(k) is not None:
                s[k] = s[k].flip(-1)
        for k in ("boxes2d", "boxes2d_vis"):
            b = s[k].clone()
            s[k][:, 0], s[k][:, 2] = W - 1 - b[:, 2], W - 1 - b[:, 0]
        for k in ("K", "K_pred"):
            if k in s:
                s[k] = s[k].clone()
                s[k][0, 2] = W - 1 - s[k][0, 2]                     # cx' = W - 1 - cx
        s["R_gravity"] = M @ s["R_gravity"] @ M                    # mirrored camera, mirrored upright frame
        for k in ("boxes3d",) + (("layout",) if s["layout"] is not None else ()):
            b = s[k]
            b[..., 0] = -b[..., 0]                                  # center x mirrored
            b[..., 6] = torch.remainder(2 * torch.pi - b[..., 6], 2 * torch.pi) - torch.pi   # heading' = pi - heading, wrapped to [-pi, pi)
        return s

def collate_scenes(samples):
    """Pad the per-pixel maps (bottom and right, so K stays valid) and stack them; keep per-object fields as lists.

    The padding value is 0 everywhere: no depth, no instance, and pixel_valid = False.
    """
    Hm = max(s["image"].shape[1] for s in samples)
    Wm = max(s["image"].shape[2] for s in samples)
    pad = lambda t: F.pad(t, (0, Wm - t.shape[-1], 0, Hm - t.shape[-2]))
    batch = {
        "image": torch.stack([pad(s["image"]) for s in samples]),
        "depth": torch.stack([pad(s["depth"]) for s in samples]),
        "instances": torch.stack([pad(s["instances"]) for s in samples]),               # [B, H, W] int64
        "has_masks": torch.tensor([s["has_masks"] for s in samples]),
        "pixel_valid": torch.stack([pad(torch.ones(s["image"].shape[1:], dtype=torch.bool)) for s in samples]),
        "K": torch.stack([s["K"] for s in samples]),
        "R_gravity": torch.stack([s["R_gravity"] for s in samples]),
    }
    if "depth_pred" in samples[0]:
        batch["depth_pred"] = torch.stack([pad(s["depth_pred"]) for s in samples])
        batch["K_pred"] = torch.stack([s["K_pred"] for s in samples])
    for k in ("boxes2d", "boxes2d_vis", "boxes3d", "has_box3d", "labels", "instance_ids", "masks_amodal", "layout", "meta"):
        batch[k] = [s[k] for s in samples]
    return batch

class ObjectShapeDataset(torch.utils.data.Dataset):
    """One split of processed/pix3d (D5.2). `root` replaces processed/pix3d, for tests."""
    def __init__(self, split, classes=None, transform=None, size=256, root=None):
        self.root = Path(root) if root is not None else PROCESSED / "pix3d"
        ids = read_split(self.root, split)
        if classes is not None:
            ids = [i for i in ids if json.load(open(self.root / "samples" / i / "meta.json"))["class"] in classes]
        self.ids, self.transform, self.size = ids, transform, size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        d = self.root / "samples" / self.ids[i]
        meta = json.load(open(d / "meta.json"))
        crop = Image.open(d / "crop.png").convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        out = {"crop": torch.from_numpy(np.asarray(crop).copy()).permute(2, 0, 1).float() / 255.0,   # [3, 256, 256]
               "points": torch.from_numpy(np.load(d / "points.npy")),                               # [10000, 3]
               "label": torch.tensor(meta["class_id"]),
               "meta": meta}
        return self.transform(out) if self.transform else out

class OccludeCrop:
    """Paste one indoor cut-out over a Pix3D crop; the shape target is left unchanged (D6).

    With fixed=True every sample always gets the same occluder, chosen from its id, so an evaluation repeats.
    """
    def __init__(self, p=0.5, cover=(0.1, 0.5), fixed=False, root=None):
        self.files = sorted((Path(root) if root is not None else PROCESSED / "occluders_indoor").glob("*.png"))
        self.p, self.cover, self.fixed = p, cover, fixed

    def __call__(self, s):
        rng = np.random.default_rng(int(s["meta"]["sample_id"]) if self.fixed else None)
        if not self.fixed and rng.random() >= self.p:
            return s
        rgba = np.asarray(Image.open(self.files[int(rng.integers(len(self.files)))]).convert("RGBA"))
        crop = (s["crop"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        s["crop"] = torch.from_numpy(occlude_array(crop, rgba, rng, self.cover).copy()).permute(2, 0, 1).float() / 255.0
        return s
