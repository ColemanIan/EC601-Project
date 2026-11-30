"""The mesh head (plan task P5.3): a port of Total3D's Mesh Generation Network (DensTMNet), forward pass only.

Idea (from AtlasNet and Topology Modification Networks): start from a sphere with 2562 vertices and move every
vertex. A decoder receives, for each vertex, its current position joined with one code for the whole image crop,
and returns a displacement. Two decoders run one after the other. Between them an edge classifier scores every
edge of the sphere; edges with a low score are cut, which lets the surface open holes (the space between the legs
of a chair) that a deformed sphere could not have.

Source: total3d/models/total3d/modules/mesh_reconstruction.py (MIT license, Copyright (c) 2020 Yinyu Nie).
Module and parameter names equal Total3D's, so its checkpoint loads strictly (cage/train/checkpoint.py):
  encoder            ResNet-18 -> a 1024-number code           decoders[0], decoders[1]   vertex displacement
  error_estimators[0]   the edge classifier
The output mesh is in the Pix3D model frame at an arbitrary size; cage/geometry/torch_ops.py::place_model_points
puts it into a 3D box.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from cage.geometry.frames import PIX3D_CLASSES
from cage.geometry.mesh_ops import load_sphere_template

CROP_SIZE = 256                                   # the crop the encoder was trained on, pixels
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class PointDecoder(nn.Module):
    """[N, C, V] (per vertex: position and image code) -> [N, out, V]. Total3D's PointGenCon and EREstimate."""
    def __init__(self, channels, out_channels, bounded):
        super().__init__()
        widths = [channels, channels, channels // 2, channels // 4]
        self.conv1, self.conv2, self.conv3 = (nn.Conv1d(a, b, 1) for a, b in zip(widths[:-1], widths[1:]))
        self.conv4 = nn.Conv1d(widths[-1], out_channels, 1)
        self.bn1, self.bn2, self.bn3 = (nn.BatchNorm1d(b) for b in widths[1:])
        self.bounded = bounded                    # a displacement is limited to (-1, 1) by tanh; an edge score is not

    def forward(self, x):
        for conv, bn in ((self.conv1, self.bn1), (self.conv2, self.bn2), (self.conv3, self.bn3)):
            x = F.relu(bn(conv(x)))
        return torch.tanh(self.conv4(x)) if self.bounded else self.conv4(x)


class MeshNet(nn.Module):
    """template: path of total3d/data/sphere2562.pkl."""
    def __init__(self, template, num_classes=len(PIX3D_CLASSES), code_size=1024):
        super().__init__()
        self.num_classes = num_classes
        self.encoder = torchvision.models.resnet18(num_classes=code_size)
        self.encoder.avgpool = nn.AvgPool2d(7)                 # as in Total3D's resnet18_full; a 256-pixel crop gives 1 x 1
        channels = 3 + code_size + num_classes
        self.decoders = nn.ModuleList([PointDecoder(channels, 3, bounded=True) for _ in range(2)])
        self.error_estimators = nn.ModuleList([PointDecoder(channels, 1, bounded=False)])
        sphere = load_sphere_template(template)
        for name in ("vertices", "faces", "edges", "edge_faces"):       # not saved in checkpoints: they are data, not weights
            self.register_buffer(name, torch.as_tensor(sphere[name]), persistent=False)

    def forward(self, crops, class_index, cut_threshold=0.1):
        """crops [N, 3, 256, 256] in [0, 1]; class_index [N] Pix3D class of each object.

        Returns vertices [N, V, 3] (after the second decoder), coarse [N, V, 3] (after the first), edge_kept bool
        [N, E] and face_kept bool [N, F]. A face is dropped when any of its edges is cut. Use self.faces[face_kept[n]]
        as the triangles of object n.
        """
        mean, std = (crops.new_tensor(v).view(1, 3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))
        code = torch.cat([self.encoder((crops - mean) / std), F.one_hot(class_index, self.num_classes).to(crops.dtype)], dim=1)

        def with_code(positions):                               # [N, P, 3] -> [N, 3 + code, P]
            return torch.cat([positions.transpose(1, 2), code[:, :, None].expand(-1, -1, positions.shape[1])], dim=1)

        sphere = self.vertices[None].expand(len(crops), -1, -1)
        coarse = sphere + self.decoders[0](with_code(sphere)).transpose(1, 2)
        midpoints = (coarse[:, self.edges[:, 0]] + coarse[:, self.edges[:, 1]]) / 2.0          # Total3D's test-time edge sample
        edge_kept = torch.sigmoid(self.error_estimators[0](with_code(midpoints))[:, 0]) >= cut_threshold
        face_kept = ~((~edge_kept).to(coarse.dtype) @ self.edge_faces.to(coarse.dtype) > 0)
        vertices = coarse + self.decoders[1](with_code(coarse)).transpose(1, 2)
        return {"vertices": vertices, "coarse": coarse, "edge_kept": edge_kept, "face_kept": face_kept}
