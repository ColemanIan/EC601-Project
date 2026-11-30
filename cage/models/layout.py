"""The layout head (plan task P5.2): camera tilt and the room box from one global image feature.

Input: MoGe's class token joined with the mean of its token grid (cage/models/scene.py::global_feature).
Outputs, all per image:
  camera tilt   pitch and roll in Total3D's encoding: a class over the angle bins of the frame registry
                (total3d_bins_deg) and, for every bin, a residual measured in bin widths
  room box      box7 in the upright frame, written canonically (heading in [-45, 45) degrees, see
                cage/geometry/box_encoding.py::canonical_layout):
                center = mean_center + delta,  size = mean_size * exp(log_ratio),  heading = one number
mean_center and mean_size are the training set's averages (scripts/size_templates.py); starting from them, a head
that outputs zeros already predicts the average room. They are buffers, so a checkpoint carries them.
"""
import torch
import torch.nn as nn

from cage.geometry import torch_ops as tg
from cage.geometry.frames import PITCH_BINS, ROLL_BINS


class LayoutHead(nn.Module):
    def __init__(self, feature_dim, mean_center, mean_size, hidden=1024):
        super().__init__()
        self.register_buffer("mean_center", torch.as_tensor(mean_center, dtype=torch.float32))
        self.register_buffer("mean_size", torch.as_tensor(mean_size, dtype=torch.float32))
        self.trunk = nn.Sequential(nn.Linear(feature_dim, hidden), nn.ReLU(), nn.Dropout(0.5), nn.Linear(hidden, 512), nn.ReLU())
        self.camera = nn.Linear(512, 2 * len(PITCH_BINS) + 2 * len(ROLL_BINS))
        self.room = nn.Linear(512, 7)

    def forward(self, feature):
        """feature [B, feature_dim] -> pitch_scores, pitch_residuals [B, bins]; roll_scores, roll_residuals [B, bins];
        center [B, 3]; size_log_ratio [B, 3]; heading [B]."""
        hidden = self.trunk(feature)
        camera, room = self.camera(hidden), self.room(hidden)
        p, r = len(PITCH_BINS), len(ROLL_BINS)
        return {"pitch_scores": camera[:, :p], "pitch_residuals": camera[:, p:2 * p],
                "roll_scores": camera[:, 2 * p:2 * p + r], "roll_residuals": camera[:, 2 * p + r:],
                "center": self.mean_center + room[:, :3], "size_log_ratio": room[:, 3:6], "heading": room[:, 6]}

    def decode(self, out):
        """-> (R_gravity [B, 3, 3], layout box7 [B, 7]): the best bin of each angle with that bin's residual."""
        angles = []
        for name, bins in (("pitch", PITCH_BINS), ("roll", ROLL_BINS)):
            best = out[f"{name}_scores"].argmax(dim=1)
            angles.append(tg.angle_from_bin(bins, best, out[f"{name}_residuals"].gather(1, best[:, None])[:, 0]))
        box7 = torch.cat([out["center"], self.mean_size * out["size_log_ratio"].exp(), out["heading"][:, None]], dim=-1)
        return tg.gravity_from_pitch_roll(*angles), box7
