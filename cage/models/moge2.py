"""MoGe-2 inside CAGE (plan task F4): the scene geometry branch.

MoGe-2 maps an image to an AFFINE-INVARIANT point map (correct up to one scale and one shift along z), a validity
mask, a normal map and one number, the metric scale. This file is a port of moge/moge/model/v2.py and its modules
(MIT license, Copyright (c) Microsoft Corporation). It is a port and not an import for two reasons: CAGE needs the
encoder's tokens for the layout head, and CAGE trains parts of the network, so the forward pass must be code that
this repository owns and tests. Module and parameter names are kept identical to MoGe's, so that a MoGe checkpoint
loads with strict=True (tests/test_checkpoints.py) and the outputs match MoGe's (tests/test_moge2_equivalence.py).

What is left out, because it creates no parameters: gradient checkpointing, ONNX mode, mixed precision.

Parts (the names used by the stage files to freeze or train them):
  encoder       DINOv2 vision transformer + one 1x1 convolution per tapped layer
  neck          ConvStack: turns the token grid into a 5-level feature pyramid
  points_head   ConvStack -> 3 channels     normal_head -> 3 channels     mask_head -> 1 channel
  scale_head    MLP on the class token -> log of the metric scale
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cage.geometry import focal as focal_solver
from cage.geometry import torch_ops as tg

PATCH = 14                                        # DINOv2's patch size in pixels


class DINOv2Encoder(nn.Module):
    """image [B, 3, H, W] in [0, 1] -> (tokens [B, dim_out, rows, cols], class token [B, dim_features])."""
    def __init__(self, backbone, intermediate_layers, dim_out, **unused):
        super().__init__()
        from cage.models.third_party.dinov2.hub import backbones       # copied from moge/moge/model/modules/dinov2
        self.intermediate_layers = intermediate_layers
        self.backbone = getattr(backbones, backbone)(pretrained=False)
        self.dim_features = self.backbone.blocks[0].attn.qkv.in_features
        num_layers = intermediate_layers if isinstance(intermediate_layers, int) else len(intermediate_layers)
        self.output_projections = nn.ModuleList([nn.Conv2d(self.dim_features, dim_out, 1) for _ in range(num_layers)])
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def enable_gradient_checkpointing(self):
        """Trade time for memory when the encoder is trained: the activations inside each transformer block are not
        kept for the backward pass but recomputed during it (torch.utils.checkpoint). Outputs are unchanged."""
        from torch.utils.checkpoint import checkpoint
        for block in self.backbone.blocks:
            block.forward = lambda *inputs, run=block.forward: checkpoint(run, *inputs, use_reentrant=False)

    def forward(self, image, token_rows, token_cols):
        resized = F.interpolate(image, (token_rows * PATCH, token_cols * PATCH), mode="bilinear", align_corners=False, antialias=True)
        layers = self.backbone.get_intermediate_layers((resized - self.image_mean) / self.image_std,
                                                       n=self.intermediate_layers, return_class_token=True)
        grids = [projection(tokens.permute(0, 2, 1).unflatten(2, (token_rows, token_cols)).contiguous())
                 for projection, (tokens, _) in zip(self.output_projections, layers)]
        return torch.stack(grids, dim=1).sum(dim=1), layers[-1][1]


def normalization(kind, channels):
    return {"group_norm": lambda: nn.GroupNorm(channels // 32, channels), "layer_norm": lambda: nn.GroupNorm(1, channels),
            "instance_norm": lambda: nn.InstanceNorm2d(channels), "none": nn.Identity}[kind]()


def activation_layer(kind):
    return {"relu": nn.ReLU, "leaky_relu": lambda: nn.LeakyReLU(0.2), "silu": nn.SiLU, "elu": nn.ELU}[kind]()


def conv3x3(c_in, c_out):
    return nn.Conv2d(c_in, c_out, 3, padding=1, padding_mode="replicate")


class ResidualConvBlock(nn.Module):
    """x + conv(act(norm(conv(act(norm(x)))))); a 1x1 convolution on the skip path when the channel count changes."""
    def __init__(self, c_in, c_out, c_hidden, activation="relu", in_norm="layer_norm", hidden_norm="group_norm"):
        super().__init__()
        self.layers = nn.Sequential(normalization(in_norm, c_in), activation_layer(activation), conv3x3(c_in, c_hidden),
                                    normalization(hidden_norm, c_hidden), activation_layer(activation), conv3x3(c_hidden, c_out))
        self.skip_connection = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return self.layers(x) + self.skip_connection(x)


def resampler(kind, c_in, c_out):
    """One change of resolution by a factor of 2. The layer order fixes the parameter names (0, 1, 2), as in MoGe."""
    layers = {"pixel_shuffle": lambda: [conv3x3(c_in, c_out * 4), nn.PixelShuffle(2), conv3x3(c_out, c_out)],
              "nearest": lambda: [nn.Upsample(scale_factor=2, mode="nearest"), conv3x3(c_in, c_out)],
              "bilinear": lambda: [nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), conv3x3(c_in, c_out)],
              "conv_transpose": lambda: [nn.ConvTranspose2d(c_in, c_out, 2, stride=2), conv3x3(c_out, c_out)],
              "pixel_unshuffle": lambda: [nn.PixelUnshuffle(2), conv3x3(c_in * 4, c_out)],
              "avg_pool": lambda: [conv3x3(c_in, c_out), nn.AvgPool2d(2, 2)],
              "max_pool": lambda: [conv3x3(c_in, c_out), nn.MaxPool2d(2, 2)]}[kind]()
    return nn.Sequential(*layers)


def per_level(value, levels):
    """A configuration value given once (or as a list) -> one value per level."""
    return [value] * levels if isinstance(value, (str, int, type(None))) else list(value)


class ConvStack(nn.Module):
    """A pyramid of residual blocks. Level i adds its own input (if any) to the upsampled output of level i - 1, and
    every level can emit an output. forward takes and returns one tensor (or None) per level."""
    def __init__(self, dim_in, dim_res_blocks, dim_out, resamplers, dim_times_res_block_hidden=1, num_res_blocks=1,
                 res_block_in_norm="layer_norm", res_block_hidden_norm="group_norm", activation="relu", **unused):
        super().__init__()
        levels = len(dim_res_blocks)
        self.input_blocks = nn.ModuleList([nn.Conv2d(c_in, c, 1) if c_in is not None else nn.Identity()
                                           for c_in, c in zip(per_level(dim_in, levels), dim_res_blocks)])
        self.resamplers = nn.ModuleList([resampler(kind, c_previous, c_next) for c_previous, c_next, kind in
                                         zip(dim_res_blocks[:-1], dim_res_blocks[1:], per_level(resamplers, levels - 1))])
        self.res_blocks = nn.ModuleList([
            nn.Sequential(*[ResidualConvBlock(c, c, dim_times_res_block_hidden * c, activation, res_block_in_norm, res_block_hidden_norm)
                            for _ in range(count)])
            for c, count in zip(dim_res_blocks, per_level(num_res_blocks, levels))])
        self.output_blocks = nn.ModuleList([nn.Conv2d(c, c_out, 1) if c_out is not None else nn.Identity()
                                            for c_out, c in zip(per_level(dim_out, levels), dim_res_blocks)])

    def forward(self, features):
        outputs, x = [], None
        for level, blocks in enumerate(self.res_blocks):
            feature = self.input_blocks[level](features[level])
            x = blocks(feature if x is None else x + feature)
            outputs.append(self.output_blocks[level](x))
            if level < len(self.res_blocks) - 1:
                x = self.resamplers[level](x)
        return outputs


def mlp(dims):
    """Linear layers with ReLU between them; the parameter names (0, 2, 4, ...) match MoGe's MLP."""
    layers = [layer for d_in, d_out in zip(dims[:-2], dims[1:-1]) for layer in (nn.Linear(d_in, d_out), nn.ReLU(inplace=True))]
    return nn.Sequential(*layers, nn.Linear(dims[-2], dims[-1]))


def remap_points(raw, mode):
    """The network's 3 raw channels -> a point. With 'exp', z = exp(raw_z) > 0 and (x, y) = raw_xy * z."""
    if mode == "linear":
        return raw
    if mode == "sinh":
        return torch.sinh(raw)
    xy, z = raw[..., :2], torch.exp(raw[..., 2:])
    if mode == "exp":
        return torch.cat([xy * z, z], dim=-1)
    if mode == "sinh_exp":
        return torch.cat([torch.sinh(xy), z], dim=-1)
    raise ValueError(f"unknown remap_output: {mode}")


class MoGe2(nn.Module):
    """The constructor takes the keys of a MoGe checkpoint's 'model_config'."""
    def __init__(self, encoder, neck, points_head, mask_head, scale_head, normal_head=None, remap_output="exp",
                 num_tokens_range=(1200, 3600), **unused):
        super().__init__()
        self.remap_output, self.num_tokens_range = remap_output, tuple(num_tokens_range)
        self.encoder = DINOv2Encoder(**encoder)
        self.neck = ConvStack(**neck)
        self.points_head = ConvStack(**points_head)
        self.mask_head = ConvStack(**mask_head)
        self.scale_head = mlp(scale_head["dims"])
        if normal_head is not None:
            self.normal_head = ConvStack(**normal_head)

    @classmethod
    def from_checkpoint(cls, path):
        """Build the model a MoGe-2 checkpoint describes and load its weights. Every key must match (strict)."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model"], strict=True)
        return model

    def forward(self, image, num_tokens):
        """image [B, 3, H, W] in [0, 1]; num_tokens: the approximate number of 14-pixel patches the image is resized to.

        Returns points [B, H, W, 3] (affine-invariant: true point = scale * (point + (0, 0, shift))), mask [B, H, W]
        (probability that a pixel has geometry), metric_scale [B], normal [B, H, W, 3] if the model has that head,
        and two things for CAGE's layout head: tokens [B, C, rows, cols] and cls_token [B, dim_features].
        """
        batch, _, height, width = image.shape
        aspect = width / height
        rows, cols = round((num_tokens / aspect) ** 0.5), round((num_tokens * aspect) ** 0.5)     # rows * cols ~ num_tokens
        tokens, cls_token = self.encoder(image, rows, cols)
        # every pyramid level also receives each cell's position on the image plane, which tells the network the aspect ratio
        uv = [tg.normalized_view_plane_uv(cols * 2 ** level, rows * 2 ** level, aspect, image).permute(2, 0, 1)[None].expand(batch, -1, -1, -1)
              for level in range(5)]
        features = self.neck([torch.cat([tokens, uv[0]], dim=1), *uv[1:]])
        full_size = lambda x: F.interpolate(x, (height, width), mode="bilinear", align_corners=False)
        out = {"points": remap_points(full_size(self.points_head(features)[-1]).permute(0, 2, 3, 1), self.remap_output),
               "mask": full_size(self.mask_head(features)[-1])[:, 0].sigmoid(),
               "metric_scale": self.scale_head(cls_token)[:, 0].exp(),
               "tokens": tokens, "cls_token": cls_token}
        if hasattr(self, "normal_head"):
            out["normal"] = F.normalize(full_size(self.normal_head(features)[-1]).permute(0, 2, 3, 1), dim=-1)
        return out


def metric_point_map(out, K=None):
    """MoGe's raw output -> metric depth, intrinsics and a metric point map that agrees with them (plan task F4.4).

    Follows MoGeModel.infer:
      1. focal and shift: the affine point map (x, y, z) must satisfy u = f x / (z + shift) at every pixel, where
         (u, v) is the pixel's position on the image plane. That is solved for (f, shift) by least squares
         (cage/geometry/focal.py), on detached values: no gradient flows through the solve. With K given (known
         intrinsics, [B, 3, 3] pixels) only the shift is solved.
      2. depth = (z + shift) * metric_scale. Gradients reach the points head through z and the scale head through
         metric_scale.
      3. the point map is rebuilt from depth and K, so that it is exactly what the camera K would see.
    Returns depth [B, H, W], K [B, 3, 3] pixels, points [B, H, W, 3] meters, valid bool [B, H, W].
    """
    points, mask = out["points"], out["mask"] > 0.5
    height, width = points.shape[1:3]
    shifts, intrinsics = [], []
    for b in range(len(points)):
        known = None if K is None else focal_solver.moge_focal_from_fov_x(
            float(torch.rad2deg(2 * torch.atan(width / (2 * K[b, 0, 0])))), width, height)
        focal, shift = focal_solver.recover_focal_shift(points[b].detach().float().cpu().numpy(), mask[b].cpu().numpy(), focal=known)
        shifts.append(shift)
        intrinsics.append(focal_solver.moge_focal_to_K(focal, width, height))
    shift = torch.as_tensor(shifts, dtype=points.dtype, device=points.device)
    if K is None:
        K = torch.as_tensor(np.stack(intrinsics), dtype=points.dtype, device=points.device)
    depth = (points[..., 2] + shift[:, None, None]) * out["metric_scale"][:, None, None]
    valid = mask & (depth > 0)
    depth = torch.where(valid, depth, torch.zeros_like(depth))
    return depth, K, tg.unproject_depth(depth, K), valid
