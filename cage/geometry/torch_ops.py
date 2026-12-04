"""PyTorch versions of the geometry in cage/geometry: batched, on any device, and differentiable.

Rule of the repository: the numpy function is the reference, because it is tested against an independent source.
Each function here has the same name as its numpy reference and one test that feeds both the same random input
(tests/test_torch_ops.py). Constants come from cage/geometry/frames.py and are converted to tensors here; no
convention is defined in this file.

Shapes: B images, N objects, M points per object. Points are rows, so "apply R to every point" is  p @ R^T.
"""
import math

import torch

from cage.geometry import frames


def constant(array, like):
    """A registry constant as a tensor with the dtype and device of `like`."""
    return torch.as_tensor(array, dtype=like.dtype, device=like.device)


# ---------------------------------------------------------------- camera (reference: cage/geometry/camera.py)

def unproject_depth(depth, K):
    """depth [B, H, W] meters (0 = invalid), K [B, 3, 3] -> points [B, H, W, 3] in the camera frame.

    p = depth * K^-1 (u, v, 1). Differentiable in depth and in K. An invalid pixel gives the point (0, 0, 0).
    """
    height, width = depth.shape[-2:]
    v, u = torch.meshgrid(torch.arange(height, device=depth.device, dtype=depth.dtype),
                          torch.arange(width, device=depth.device, dtype=depth.dtype), indexing="ij")
    pixels = torch.stack([u, v, torch.ones_like(u)], dim=-1)                       # [H, W, 3]
    rays = pixels @ torch.linalg.inv(K).transpose(-1, -2)[:, None]                 # [B, H, W, 3], each with z = 1
    return rays * depth[..., None]


def project_points(points, K):
    """points [B, ..., 3] in the camera frame, K [B, 3, 3] -> pixels [B, ..., 2]."""
    shape = points.shape
    uvw = points.reshape(shape[0], -1, 3) @ K.transpose(-1, -2)
    return (uvw[..., :2] / uvw[..., 2:].clamp(min=1e-6)).reshape(*shape[:-1], 2)


def normalized_view_plane_uv(width, height, aspect, like):
    """-> [H, W, 2]: (u, v) of every cell center of a width x height grid over an image of the given aspect ratio,
    with the image corners at distance 1 from the center (reference: cage/geometry/focal.py)."""
    span_x, span_y = aspect / (1 + aspect ** 2) ** 0.5, 1 / (1 + aspect ** 2) ** 0.5
    u = torch.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width, device=like.device, dtype=like.dtype)
    v = torch.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height, device=like.device, dtype=like.dtype)
    return torch.stack(torch.meshgrid(u, v, indexing="xy"), dim=-1)


# ---------------------------------------------------------------- rotations and boxes (frames.py, boxes.py)

def rot_y(angle):
    """angle [...] -> [..., 3, 3]; rot_y(h) @ (1, 0, 0) = (cos h, 0, -sin h)."""
    c, s, zero, one = torch.cos(angle), torch.sin(angle), torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack([torch.stack([c, zero, s], -1), torch.stack([zero, one, zero], -1), torch.stack([-s, zero, c], -1)], -2)


def gravity_from_pitch_roll(pitch, roll):
    """Total3D's pitch and roll [B] -> R_gravity [B, 3, 3] = R_x(pitch) R_z(roll), with p_U = R_gravity p_C."""
    cp, sp, cr, sr = torch.cos(pitch), torch.sin(pitch), torch.cos(roll), torch.sin(roll)
    zero = torch.zeros_like(pitch)
    return torch.stack([torch.stack([cr, -sr, zero], -1),
                        torch.stack([cp * sr, cp * cr, -sp], -1),
                        torch.stack([sp * sr, sp * cr, cp], -1)], -2)


def pitch_roll_from_gravity(R_gravity):
    """The inverse of gravity_from_pitch_roll: R_gravity [B, 3, 3] -> (pitch [B], roll [B])."""
    return torch.atan2(-R_gravity[:, 1, 2], R_gravity[:, 2, 2]), torch.atan2(-R_gravity[:, 0, 1], R_gravity[:, 0, 0])


def angle_from_bin(bins, bin_index, residual):
    """Total3D's angle encoding: the center of the chosen bin plus the residual in bin widths. bins [n, 2] radians."""
    bins = constant(bins, residual)
    return bins.mean(dim=1)[bin_index] + residual * (bins[0, 1] - bins[0, 0])


def angle_to_bin(bins, angle):
    """The inverse of angle_from_bin: angle [...] -> (bin index long [...], residual in bin widths [...])."""
    bins = constant(bins, angle)
    bin_width = bins[0, 1] - bins[0, 0]
    bin_index = torch.clamp(torch.floor((angle - bins[0, 0]) / bin_width).long(), 0, len(bins) - 1)
    return bin_index, (angle - bins.mean(dim=1)[bin_index]) / bin_width


def box3d_corners(box7):
    """box7 [..., 7] -> corners [..., 8, 3] in CAGE's corner order."""
    signs = constant(frames.CAGE_CORNER_SIGNS, box7)                               # [8, 3]
    half = torch.stack([box7[..., 3], box7[..., 5], box7[..., 4]], dim=-1) / 2.0   # x = length, y = height, z = width
    local = signs * half[..., None, :]
    return local @ rot_y(box7[..., 6]).transpose(-1, -2) + box7[..., None, :3]


def points_in_box(points, box7):
    """points [M, 3] and box7 [7] in the same frame -> bool [M]."""
    local = (points - box7[:3]) @ rot_y(box7[6])                                   # into the box's own frame
    half = torch.stack([box7[3], box7[5], box7[4]]) / 2.0
    return (local.abs() <= half).all(dim=-1)


# ---------------------------------------------------------------- frustum frame (frames.py, box_encoding.py)

def frustum_angle(boxes2d, K, R_gravity):
    """Angle about the upright y axis of the ray through each 2D box center. boxes2d [N, 4]; K, R_gravity [N, 3, 3] -> [N]."""
    u, v = (boxes2d[:, 0] + boxes2d[:, 2]) / 2.0, (boxes2d[:, 1] + boxes2d[:, 3]) / 2.0
    ray_camera = torch.stack([u, v, torch.ones_like(u)], dim=-1)[:, None] @ torch.linalg.inv(K).transpose(-1, -2)
    ray_upright = (ray_camera @ R_gravity.transpose(-1, -2))[:, 0]
    return torch.atan2(ray_upright[:, 0], ray_upright[:, 2])


def to_frustum_frame(points, angle):
    """points [N, M, 3], angle [N]: rotate about y so that the ray at `angle` becomes +z. p_F = rot_y(-angle) p."""
    return points @ rot_y(-angle).transpose(-1, -2)


def from_frustum_frame(points, angle):
    return points @ rot_y(angle).transpose(-1, -2)


def wrap_angle(angle):
    """Any angle -> the same direction in [-pi, pi)."""
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def box_to_frustum_frame(box7, angle):
    """box7 [N, 7] in the upright frame, angle [N] -> box7 in each frustum's frame."""
    center = to_frustum_frame(box7[:, None, :3], angle)[:, 0]
    return torch.cat([center, box7[:, 3:6], wrap_angle(box7[:, 6] - angle)[:, None]], dim=-1)


def box_from_frustum_frame(box7, angle):
    center = from_frustum_frame(box7[:, None, :3], angle)[:, 0]
    return torch.cat([center, box7[:, 3:6], wrap_angle(box7[:, 6] + angle)[:, None]], dim=-1)


def box_between_upright_frames(box7, R_from, R_to):
    """box7 [N, 7] in the upright frame of R_from [N, 3, 3] -> the same boxes in the upright frame of R_to [N, 3, 3]."""
    turn = R_to @ R_from.transpose(-1, -2)
    center = (turn @ box7[:, :3, None])[..., 0]
    heading = box7[:, 6]
    axis = torch.stack([torch.cos(heading), torch.zeros_like(heading), -torch.sin(heading)], dim=-1)
    axis = (turn @ axis[..., None])[..., 0]
    return torch.cat([center, box7[:, 3:6], torch.atan2(-axis[:, 2], axis[:, 0])[:, None]], dim=-1)


# ---------------------------------------------------------------- box encoding (box_encoding.py)

def encode_heading(heading, num_bins=frames.NUM_HEADING_BINS):
    """heading [...] -> (bin index long [...], normalized residual in [-1, 1))."""
    bin_width = 2.0 * math.pi / num_bins
    shifted = torch.remainder(torch.remainder(heading, 2.0 * math.pi) + bin_width / 2.0, 2.0 * math.pi)
    bin_index = torch.clamp(torch.floor(shifted / bin_width).long(), max=num_bins - 1)
    bin_center = bin_index.to(heading.dtype) * bin_width + bin_width / 2.0     # .to(): long * float would be float32
    return bin_index, (shifted - bin_center) / (bin_width / 2.0)


def decode_heading(bin_index, residual_normalized, num_bins=frames.NUM_HEADING_BINS):
    bin_width = 2.0 * math.pi / num_bins
    return wrap_angle(bin_index.to(residual_normalized.dtype) * bin_width + residual_normalized * (bin_width / 2.0))


def encode_size(size_lwh, template_lwh):
    return (size_lwh - template_lwh) / template_lwh


def decode_size(residual_normalized, template_lwh):
    return template_lwh * (1.0 + residual_normalized)


def canonical_layout(box7):
    """Room boxes [..., 7] -> the same rooms written with heading in [-pi/4, pi/4) (length and width exchanged for an
    odd number of quarter turns)."""
    quarter_turns = torch.floor(box7[..., 6] / (math.pi / 2.0) + 0.5)
    odd = torch.remainder(quarter_turns, 2.0) == 1.0
    length, width = torch.where(odd, box7[..., 4], box7[..., 3]), torch.where(odd, box7[..., 3], box7[..., 4])
    return torch.stack([box7[..., 0], box7[..., 1], box7[..., 2], length, width, box7[..., 5],
                        box7[..., 6] - quarter_turns * (math.pi / 2.0)], dim=-1)


# ---------------------------------------------------------------- meshes (frames.py)

def normalize_to_unit_cube(points):
    """points [N, V, 3] -> each set centered on its bounding box and scaled per axis to [-1, 1].

    The center and the extent are treated as constants (detached), as in Total3D: gradients move the vertices,
    not the normalization.
    """
    low, high = points.min(dim=1, keepdim=True).values.detach(), points.max(dim=1, keepdim=True).values.detach()
    return (points - (low + high) / 2.0) / ((high - low) / 2.0).clamp(min=1e-9)


def place_model_points(model_points, box7):
    """Model-frame points [N, V, 3] that fill [-1, 1]^3 and boxes [N, 7] -> points inside each box [N, V, 3], upright frame.

    p_U = center + rot_y(heading) diag(l/2, h/2, w/2) MODEL_TO_BOX n
    """
    half = torch.stack([box7[:, 3], box7[:, 5], box7[:, 4]], dim=-1) / 2.0         # [N, 3]: length, height, width
    local = (model_points @ constant(frames.MODEL_TO_BOX, model_points).T) * half[:, None]
    return local @ rot_y(box7[:, 6]).transpose(-1, -2) + box7[:, None, :3]
