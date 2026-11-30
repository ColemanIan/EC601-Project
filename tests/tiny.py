"""Small stand-ins for CAGE's large parts, shared by the tests. Not a test file.

The real geometry branch needs MoGe's checkpoint and the real detector needs minutes on a CPU. The tests of the
combined model, of freezing and of the training loop need neither: they need parts with the SAME INTERFACE and
the same names, small enough to run in a second.
  TinyGeometry    MoGe2's attribute names (encoder, neck, points_head, mask_head, scale_head) and output dict
  TinyDetector    stands in for Mask R-CNN through the two functions the model calls (see use_tiny_detector)
  sphere_template a 12-vertex icosahedron saved in the format of Total3D's sphere2562.pkl
  scene_batch     a collated batch of the synthetic scenes of tests/synthetic.py
  tiny_model      a CAGEModel made of these, for any list of branches
"""
import pickle

import numpy as np
import scipy.sparse
import torch
import torch.nn as nn
import torch.nn.functional as F

import synthetic
from cage.data.dataset import SceneDataset, collate_scenes
from cage.geometry import torch_ops as tg
from cage.geometry.frames import KITTI_CLASSES, SUNRGBD_CLASSES
from cage.models import frustum as lifter
from cage.models.layout import LayoutHead
from cage.models.mesh import MeshNet
from cage.models.pointnet import FrustumNets
from cage.models.scene import CAGEModel

TEMPLATES = [[1.0, 0.7, 0.8]] * len(SUNRGBD_CLASSES)
LAYOUT_STATS = {"center": [0.0, 0.0, 3.0], "size_lwh": [6.0, 5.0, 2.6]}


class TinyEncoder(nn.Module):
    dim_features = 8

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())
        self.output_projections = nn.ModuleList([nn.Conv2d(8, 6, 1)])


class TinyGeometry(nn.Module):
    """Predicts the affine point map as (true ray direction) * exp(a learned log-depth), so its output is a valid
    point map from the first step and its heads have something to learn."""
    def __init__(self):
        super().__init__()
        self.encoder = TinyEncoder()
        self.neck = nn.Conv2d(6, 6, 3, padding=1)
        self.points_head, self.mask_head = nn.Conv2d(6, 3, 1), nn.Conv2d(6, 1, 1)
        self.scale_head = nn.Linear(8, 1)

    def forward(self, image, num_tokens):
        features = self.encoder.backbone(image)
        tokens = self.encoder.output_projections[0](F.avg_pool2d(features, 8))
        pyramid = F.interpolate(self.neck(tokens), image.shape[-2:], mode="bilinear", align_corners=False)
        raw = self.points_head(pyramid).permute(0, 2, 3, 1)
        z = torch.exp(raw[..., 2:] * 0.1 + 1.0)
        uv = tg.normalized_view_plane_uv(image.shape[-1], image.shape[-2], image.shape[-1] / image.shape[-2], image)
        return {"points": torch.cat([(uv + 0.01 * raw[..., :2]) * z / 1.2, z], dim=-1),
                "mask": (self.mask_head(pyramid)[:, 0] + 4.0).sigmoid(),
                "metric_scale": self.scale_head(features.mean(dim=(2, 3)))[:, 0].exp(),
                "tokens": tokens, "cls_token": features.mean(dim=(2, 3))}


class TinyDetector(nn.Module):
    """One convolution that outputs a mask logit per pixel; its 'detections' are the labeled boxes."""
    def __init__(self):
        super().__init__()
        self.mask = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.Conv2d(4, 1, 1))


def tiny_detections(detector, batch, score_threshold=0.5):
    """The labeled boxes as detections, with mask probabilities from the tiny network inside each true mask."""
    proposals = lifter.ground_truth_proposals(batch)
    learned = detector.mask(batch["image"]).sigmoid()[proposals["batch_idx"]]
    return dict(proposals, mask_probs=(0.5 + 0.5 * learned) * proposals["mask_probs"])


def use_tiny_detector(monkeypatch):
    """Route the two detector entry points of cage/models/instance2d.py to TinyDetector."""
    from cage.models import instance2d
    monkeypatch.setattr(instance2d, "detect", lambda model, batch, threshold=0.5: tiny_detections(model, batch))
    monkeypatch.setattr(instance2d, "detect_and_losses",
                        lambda model, batch, threshold=0.5: (tiny_detections(model, batch),
                                                             {"loss_mask": model.mask(batch["image"]).pow(2).mean()}))


def sphere_template(path):
    """Write an icosahedron in the format of total3d/data/sphere2562.pkl (1-based indices, sparse edge2face) -> path."""
    g = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g],
                  [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]], dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    edges = np.array(sorted({tuple(sorted((int(face[i]), int(face[(i + 1) % 3])))) for face in f for i in range(3)}))
    edge2face = np.array([[set(edge) <= set(face) for face in f] for edge in edges])
    with open(path, "wb") as file:
        pickle.dump({"v": np.hstack([v, v]), "f": f + 1, "edges": edges + 1, "edge2face": scipy.sparse.csr_matrix(edge2face)}, file)
    return path


def scene_batch(tmp_path, ids=("a", "b"), dataset="sunrgbd"):
    """A collated batch of synthetic scenes (written under tmp_path and read back through SceneDataset)."""
    root = tmp_path / "processed" / dataset
    synthetic.write_dataset(root, ids, dataset)
    classes = SUNRGBD_CLASSES if dataset == "sunrgbd" else KITTI_CLASSES
    data = SceneDataset(dataset, "train", classes, root=root)
    return collate_scenes([data[i] for i in range(len(ids))])


def tiny_model(tmp_path, branches, track="indoor"):
    parts = {}
    if "geometry" in branches:
        parts["geometry"] = TinyGeometry()
    if "detector" in branches:
        parts["detector"] = TinyDetector()
    if "frustum" in branches:
        parts["frustum"] = FrustumNets(TEMPLATES if track == "indoor" else TEMPLATES[:len(KITTI_CLASSES)])
    if "layout" in branches:
        parts["layout"] = LayoutHead(TinyEncoder.dim_features + 6, LAYOUT_STATS["center"], LAYOUT_STATS["size_lwh"])
    if "mesh" in branches:
        parts["mesh"] = MeshNet(sphere_template(tmp_path / "sphere.pkl"))
    return CAGEModel(track, **parts)
