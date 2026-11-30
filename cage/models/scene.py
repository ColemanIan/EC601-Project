"""CAGEModel: every branch of CAGE in one module, connected in one compute graph (plan task P5.5).

  image --geometry (MoGe-2)--> point map, intrinsics, mask, global feature
        --layout head-------->  camera tilt (R_gravity) and the room box            [indoor track]
        --detector----------->  2D boxes, classes, mask probabilities
  point map + boxes --lift--> frustums --frustum networks--> 3D boxes
  image crops --mesh head---> meshes, placed in the 3D boxes                          [indoor track]

A branch can be absent (None): a stage builds only the branches it needs. Where a branch's output is needed but the
branch is absent or not trusted yet, the `sources` argument of forward names a stand-in, which is how each part is
trained on its own before the parts are trained together (teacher forcing):

  sources["points"]     "model"  the geometry branch          "gt"  the labeled depth and K
                        "moge2" / "moge3"  the cached prediction of that model (cage/data/dataset.py)
  sources["intrinsics"] "model"  K solved from the point map   "gt"  the labeled K        (only with points = "model")
  sources["gravity"]    "model"  the layout head               "gt"  the labeled R_gravity
  sources["boxes"]      "detector", "gt" (labeled amodal boxes), "gt_jitter" (the same, randomly moved), or None
                        (stop after the scene-level branches)
  sources["placement"]  "model"  meshes go into the predicted 3D boxes      "gt"  into the labeled boxes
                        None     the mesh branch is not run

Every tensor in the result is differentiable with respect to the branches that produced it. forward does no
freezing; cage/train/freeze.py sets requires_grad and train/eval modes before it is called.
"""
import torch
import torch.nn as nn
from torchvision.ops import roi_align

from cage.geometry import torch_ops as tg
from cage.geometry.frames import KITTI_CLASSES, PIX3D_CLASSES, SUNRGBD_CLASSES, SUNRGBD_TO_PIX3D_CLASS
from cage.models import frustum as lifter
from cage.models import instance2d
from cage.models.mesh import CROP_SIZE
from cage.models.moge2 import metric_point_map
from cage.train.stages import SOURCE_CHOICES

TRACK_CLASSES = {"indoor": SUNRGBD_CLASSES, "outdoor": KITTI_CLASSES}


def trains(module):
    """True when at least one parameter of the module will receive a gradient."""
    return any(p.requires_grad for p in module.parameters())


class CAGEModel(nn.Module):
    def __init__(self, track, geometry=None, detector=None, frustum=None, layout=None, mesh=None, num_tokens=1200,
                 score_threshold=0.5):
        super().__init__()
        assert track in TRACK_CLASSES
        self.track, self.classes = track, TRACK_CLASSES[track]
        self.geometry, self.detector, self.frustum, self.layout, self.mesh = geometry, detector, frustum, layout, mesh
        self.num_tokens, self.score_threshold = num_tokens, score_threshold
        if track == "indoor":                       # which Pix3D shape class the mesh head is told for each CAGE class
            self.register_buffer("shape_class", torch.tensor([PIX3D_CLASSES.index(SUNRGBD_TO_PIX3D_CLASS[c]) for c in self.classes]),
                                 persistent=False)

    # ------------------------------------------------------------------ scene-level branches

    def run_geometry(self, batch, known_intrinsics):
        """MoGe-2 on every image WITHOUT its padding, since MoGe assumes the principal point at the image center.

        Images of equal size share one pass. Results are padded back to the batch's size with zeros.
        -> points_affine [B, H, W, 3], mask [B, H, W], metric_scale [B], feature [B, D] (for the layout head),
           depth [B, H, W], K [B, 3, 3], points [B, H, W, 3] metric camera frame, valid bool [B, H, W].
        """
        batch_size, _, height, width = batch["image"].shape
        sizes = [(meta["height"], meta["width"]) for meta in batch["meta"]]
        like = batch["image"]
        out = {"points_affine": like.new_zeros(batch_size, height, width, 3), "mask": like.new_zeros(batch_size, height, width),
               "depth": like.new_zeros(batch_size, height, width), "points": like.new_zeros(batch_size, height, width, 3),
               "valid": torch.zeros(batch_size, height, width, dtype=torch.bool, device=like.device)}
        per_image = {"metric_scale": [None] * batch_size, "feature": [None] * batch_size, "K": [None] * batch_size}
        with torch.set_grad_enabled(torch.is_grad_enabled() and trains(self.geometry)):
            for h, w in sorted(set(sizes)):
                rows = [b for b, size in enumerate(sizes) if size == (h, w)]
                raw = self.geometry(batch["image"][rows][:, :, :h, :w], self.num_tokens)
                depth, K, points, valid = metric_point_map(raw, batch["K"][rows] if known_intrinsics else None)
                feature = torch.cat([raw["cls_token"], raw["tokens"].mean(dim=(2, 3))], dim=1)
                for name, value in (("points_affine", raw["points"]), ("mask", raw["mask"]), ("depth", depth), ("points", points), ("valid", valid)):
                    out[name][rows, :h, :w] = value
                for k, b in enumerate(rows):
                    per_image["metric_scale"][b], per_image["feature"][b], per_image["K"][b] = raw["metric_scale"][k], feature[k], K[k]
        return {**out, **{name: torch.stack(values) for name, values in per_image.items()}}

    def scene_points(self, batch, sources, geometry):
        """-> (points [B, H, W, 3] camera frame, valid [B, H, W], K [B, 3, 3]) from the chosen point source."""
        if sources["points"] == "model":
            return geometry["points"], geometry["valid"], geometry["K"]
        depth, K = (batch["depth"], batch["K"]) if sources["points"] == "gt" else (batch["depth_pred"], batch["K_pred"])
        return tg.unproject_depth(depth, K), depth > 0, K

    # ------------------------------------------------------------------ object-level branches

    def proposals(self, batch, source):
        """-> (proposals, detector losses or None). See cage/models/frustum.py for the proposals dict."""
        if source in ("gt", "gt_jitter"):
            return lifter.ground_truth_proposals(batch, jitter=source == "gt_jitter"), None
        if self.detector.training:
            found, losses = instance2d.detect_and_losses(self.detector, batch, self.score_threshold)
        else:
            found, losses = instance2d.detect(self.detector, batch, self.score_threshold), None
        return lifter.match_proposals(found, batch), losses

    def object_crops(self, batch, proposals):
        """Each proposal's 2D box, cut from the image and resized to the mesh head's input -> [N, 3, 256, 256]."""
        rois = torch.cat([proposals["batch_idx"][:, None].to(proposals["boxes"].dtype), proposals["boxes"].detach()], dim=1)
        return roi_align(batch["image"], rois, output_size=CROP_SIZE, sampling_ratio=2, aligned=True)

    def place_meshes(self, vertices, box7, R_gravity):
        """Mesh-head vertices [n, V, 3] -> the meshes inside their boxes, in the upright frame and in the camera frame.

        The mesh is first normalized to fill [-1, 1]^3 (as Total3D does), so the BOX decides the size and the mesh
        head decides only the shape. p_C = R_gravity^T p_U, written for row vectors as p_U @ R_gravity.
        """
        upright = tg.place_model_points(tg.normalize_to_unit_cube(vertices), box7)
        return upright, upright @ R_gravity

    # ------------------------------------------------------------------ the whole pass

    def forward(self, batch, sources):
        """batch: a collated scene batch (cage/data/dataset.py). Returns a dict; a key is present only when its
        branch ran:
          geometry      run_geometry's dict                     points, valid, K     what the lifter used
          layout        LayoutHead.forward's dict               layout_box [B, 7]    decoded room, upright frame
          R_gravity     [B, 3, 3] used for lifting              proposals            2D boxes that were lifted
          detector_losses  torchvision's five losses            frustums             lift_frustums' dict
          frustum       FrustumNets.forward's dict              boxes3d [N, 7]       decoded boxes, upright frame
          mesh          MeshNet.forward's dict for mesh_rows    mesh_rows [n]        which proposals have a mesh
          mesh_boxes [n, 7]   the boxes the meshes were put in  mesh_upright, mesh_camera [n, V, 3]
        """
        for name, value in sources.items():
            assert value in SOURCE_CHOICES[name], f"sources[{name!r}] = {value!r}; choices: {SOURCE_CHOICES[name]}"
        out = {}
        if self.geometry is not None and (sources["points"] == "model" or self.layout is not None):
            out["geometry"] = self.run_geometry(batch, known_intrinsics=sources["intrinsics"] == "gt")
        out["points"], out["valid"], out["K"] = self.scene_points(batch, sources, out.get("geometry"))
        out["R_gravity"] = batch["R_gravity"]
        if self.layout is not None:
            out["layout"] = self.layout(out["geometry"]["feature"])
            predicted_gravity, out["layout_box"] = self.layout.decode(out["layout"])
            if sources["gravity"] == "model":
                out["R_gravity"] = predicted_gravity
        if sources["boxes"] is None:
            return out

        out["proposals"], detector_losses = self.proposals(batch, sources["boxes"])
        if detector_losses is not None:
            out["detector_losses"] = detector_losses
        proposals = out["proposals"]
        if self.frustum is not None and len(proposals["boxes"]) >= (2 if self.frustum.training else 1):   # BatchNorm needs 2 in training
            out["frustums"] = lifter.lift_frustums(out["points"], out["valid"], batch["image"], proposals, out["K"], out["R_gravity"])
            out["frustum"] = self.frustum(out["frustums"], proposals["class_index"])
            out["boxes3d"] = tg.box_from_frustum_frame(self.frustum.decode(out["frustum"], proposals["class_index"]), out["frustums"]["angle"])
        if self.mesh is not None and sources["placement"] is not None:
            rows, boxes = self.placement_boxes(batch, out, sources["placement"])
            if len(rows) >= (2 if self.mesh.training else 1):
                out["mesh"] = self.mesh(self.object_crops(batch, proposals)[rows], self.shape_class[proposals["class_index"][rows]])
                out["mesh_rows"], out["mesh_boxes"] = rows, boxes
                out["mesh_upright"], out["mesh_camera"] = self.place_meshes(out["mesh"]["vertices"], boxes, out["R_gravity"][proposals["batch_idx"][rows]])
        return out

    def placement_boxes(self, batch, out, source):
        """Which proposals get a mesh, and the box each mesh is put in -> (rows [n] into the proposals, box7 [n, 7]).

        "model": every proposal, in its predicted box. "gt": the proposals matched to an object with a labeled 3D
        box, in that box. Labeled boxes live in the TRUE upright frame and are moved into the frame in use.
        """
        proposals = out["proposals"]
        device = proposals["boxes"].device
        if source == "model":
            boxes = out.get("boxes3d", proposals["boxes"].new_zeros(0, 7))
            return torch.arange(len(boxes), device=device), boxes
        labeled = [(n, batch["boxes3d"][b][j]) for n, (b, j) in enumerate(zip(proposals["batch_idx"].tolist(), proposals["match"].tolist()))
                   if j >= 0 and batch["has_box3d"][b][j]]
        if not labeled:
            return torch.zeros(0, dtype=torch.long, device=device), proposals["boxes"].new_zeros(0, 7)
        rows = torch.tensor([n for n, _ in labeled], dtype=torch.long, device=device)
        image = proposals["batch_idx"][rows]
        return rows, tg.box_between_upright_frames(torch.stack([box for _, box in labeled]), batch["R_gravity"][image], out["R_gravity"][image].detach())

    def forward_shapes(self, batch):
        """A Pix3D batch (crop [N, 3, 256, 256], label [N]) through the mesh head alone -> MeshNet.forward's dict."""
        return self.mesh(batch["crop"], batch["label"])
