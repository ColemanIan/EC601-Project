"""The three frustum networks (plan tasks P4.1 to P4.3): a PyTorch port of Frustum PointNets v1.

  InstanceSegNet   per point: does it belong to the object?           (get_instance_seg_v1_net)
  CenterTNet       a first, coarse estimate of the object's center    (get_center_regression_net)
  BoxNet           the full box: center, heading, size                (get_3d_box_estimation_v1_net)
FrustumNets chains them. Sources: frustum-pointnets/models/frustum_pointnets_v1.py and model_util.py (Apache 2.0).

Points are laid out [N, C, M] (objects, channels, points), which is what Conv1d expects. A Conv1d with kernel 1
applies the same small fully connected layer to every point; a maximum over points then gives one feature vector
for the whole set that does not depend on the order of the points. That pair is the PointNet idea.

Two changes from the original keep gradients flowing end to end (plan, "Differentiable hand-offs"):
  - the centroid of the object is a WEIGHTED mean with the foreground probability as weight, not the mean of a hard mask
  - the foreground probability travels with the selected points as a fourth channel
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from cage.geometry import torch_ops as tg
from cage.geometry.frames import NUM_HEADING_BINS, NUM_OBJECT_POINTS


def point_layers(*channels):
    """Conv1d(kernel 1) + BatchNorm + ReLU for each consecutive pair of channel counts."""
    return nn.Sequential(*[layer for c_in, c_out in zip(channels[:-1], channels[1:])
                           for layer in (nn.Conv1d(c_in, c_out, 1), nn.BatchNorm1d(c_out), nn.ReLU())])


def vector_layers(*channels):
    """Linear + BatchNorm + ReLU for each consecutive pair of channel counts."""
    return nn.Sequential(*[layer for c_in, c_out in zip(channels[:-1], channels[1:])
                           for layer in (nn.Linear(c_in, c_out), nn.BatchNorm1d(c_out), nn.ReLU())])


def max_over_points(features, valid=None):
    """features [N, C, M] -> [N, C]; points with valid = False cannot win the maximum."""
    if valid is not None:
        features = features.masked_fill(~valid[:, None, :], float("-inf"))
    pooled = features.max(dim=2).values
    return torch.where(torch.isfinite(pooled), pooled, torch.zeros_like(pooled))       # an object with no valid point


class InstanceSegNet(nn.Module):
    """points [N, C, M], one_hot [N, k], valid [N, M] -> logits [N, 2, M] (channel 1 = object)."""
    def __init__(self, point_channels, num_classes):
        super().__init__()
        self.local = point_layers(point_channels, 64, 64, 64)                # its output is the per-point feature
        self.deep = point_layers(64, 128, 1024)                              # its maximum is the global feature
        self.decoder = point_layers(64 + 1024 + num_classes, 512, 256, 128, 128)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Conv1d(128, 2, 1)

    def forward(self, points, one_hot, valid):
        point_feature = self.local(points)
        global_feature = torch.cat([max_over_points(self.deep(point_feature), valid), one_hot], dim=1)
        tiled = global_feature[:, :, None].expand(-1, -1, points.shape[2])
        return self.classifier(self.dropout(self.decoder(torch.cat([point_feature, tiled], dim=1))))


class CenterTNet(nn.Module):
    """object_points [N, 4, P], one_hot [N, k] -> a correction [N, 3] to add to the centroid."""
    def __init__(self, num_classes, point_channels=4):
        super().__init__()
        self.points = point_layers(point_channels, 128, 128, 256)
        self.head = nn.Sequential(vector_layers(256 + num_classes, 256, 128), nn.Linear(128, 3))

    def forward(self, object_points, one_hot):
        return self.head(torch.cat([max_over_points(self.points(object_points)), one_hot], dim=1))


class BoxNet(nn.Module):
    """object_points [N, 4, P], one_hot [N, k] -> [N, 3 + 2 * NUM_HEADING_BINS + 4 * num_classes] raw box numbers."""
    def __init__(self, num_classes, point_channels=4):
        super().__init__()
        self.points = point_layers(point_channels, 128, 128, 256, 512)
        self.head = nn.Sequential(vector_layers(512 + num_classes, 512, 256),
                                  nn.Linear(256, 3 + 2 * NUM_HEADING_BINS + 4 * num_classes))

    def forward(self, object_points, one_hot):
        return self.head(torch.cat([max_over_points(self.points(object_points)), one_hot], dim=1))


def soft_centroid(xyz, foreground, valid):
    """Mean of xyz [N, M, 3] weighted by the foreground probability [N, M] over the valid points -> [N, 3].

    With probabilities of exactly 0 or 1 this is the plain mean of the foreground points, as in the original.
    """
    weight = foreground * valid.to(foreground.dtype)
    return (weight[..., None] * xyz).sum(dim=1) / weight.sum(dim=1, keepdim=True).clamp(min=1e-6)


def select_object_points(xyz, foreground, valid, centroid, count=NUM_OBJECT_POINTS):
    """Keep the `count` most-foreground valid points of each object -> [N, 4, count]: xyz - centroid, and the probability.

    Which points are chosen is a hard decision (no gradient); the chosen coordinates and probabilities carry gradient.
    An invalid point that gets chosen (an object with fewer than `count` valid points) is placed on the centroid with
    probability 0, where it cannot affect the maximum over points.
    """
    ranking = torch.where(valid, foreground.detach(), torch.full_like(foreground, -1.0))
    chosen = ranking.topk(min(count, xyz.shape[1]), dim=1).indices                           # [N, P]
    chosen_valid = valid.gather(1, chosen)
    chosen_xyz = xyz.gather(1, chosen[..., None].expand(-1, -1, 3)) - centroid[:, None]
    chosen_xyz = chosen_xyz * chosen_valid[..., None]
    chosen_foreground = foreground.gather(1, chosen) * chosen_valid
    return torch.cat([chosen_xyz, chosen_foreground[..., None]], dim=-1).transpose(1, 2)


class FrustumNets(nn.Module):
    """Segmentation, T-Net and box network of the CAGE model.

    templates [k, 3]: the mean (l, w, h) of each class (configs/size_templates_<dataset>.json), stored as a buffer so
    it is saved in the checkpoint with the weights that were trained against it.
    """
    def __init__(self, templates, feature_channels=4):
        super().__init__()
        templates = torch.as_tensor(templates, dtype=torch.float32)
        self.register_buffer("templates", templates)
        self.num_classes = len(templates)
        self.seg = InstanceSegNet(3 + feature_channels, self.num_classes)
        self.tnet = CenterTNet(self.num_classes)
        self.box = BoxNet(self.num_classes)

    def forward(self, frustums, class_index):
        """frustums: the dict from lift_frustums; class_index [N]: each object's class. All boxes are in the frustum frame.

        Returns seg_logits [N, 2, M], foreground [N, M], stage1_center [N, 3] (centroid + T-Net), center [N, 3],
        heading_scores [N, H], heading_residuals [N, H] (normalized), size_scores [N, k], size_residuals [N, k, 3] (normalized).
        """
        one_hot = F.one_hot(class_index, self.num_classes).to(frustums["xyz"].dtype)
        points = torch.cat([frustums["xyz"], frustums["features"]], dim=-1).transpose(1, 2)        # [N, 7, M]
        seg_logits = self.seg(points, one_hot, frustums["valid"])
        foreground = seg_logits.softmax(dim=1)[:, 1]
        centroid = soft_centroid(frustums["xyz"], foreground, frustums["valid"])
        object_points = select_object_points(frustums["xyz"], foreground, frustums["valid"], centroid)
        center_delta = self.tnet(object_points, one_hot)
        stage1_center = centroid + center_delta
        recentered = torch.cat([object_points[:, :3] - center_delta[:, :, None], object_points[:, 3:]], dim=1)
        raw = self.box(recentered, one_hot)
        h, k = NUM_HEADING_BINS, self.num_classes
        return {"seg_logits": seg_logits, "foreground": foreground, "stage1_center": stage1_center,
                "center": stage1_center + raw[:, :3],
                "heading_scores": raw[:, 3:3 + h], "heading_residuals": raw[:, 3 + h:3 + 2 * h],
                "size_scores": raw[:, 3 + 2 * h:3 + 2 * h + k], "size_residuals": raw[:, 3 + 2 * h + k:].reshape(-1, k, 3)}

    def decode(self, out, class_index=None):
        """Network output -> box7 [N, 7] in the frustum frame: the best heading bin with its residual, and the size
        template of class_index (or of the best size score when class_index is None) with its residual."""
        heading_bin = out["heading_scores"].argmax(dim=1)
        size_class = out["size_scores"].argmax(dim=1) if class_index is None else class_index
        heading = tg.decode_heading(heading_bin, out["heading_residuals"].gather(1, heading_bin[:, None])[:, 0])
        residual = out["size_residuals"].gather(1, size_class[:, None, None].expand(-1, 1, 3))[:, 0]
        return torch.cat([out["center"], tg.decode_size(residual, self.templates[size_class]), heading[:, None]], dim=-1)
