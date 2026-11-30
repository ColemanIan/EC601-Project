"""Recover the focal length and the depth shift of a MoGe point map (numpy).

MoGe's network outputs an "affine-invariant" point map: the true camera-frame points, scaled by an unknown factor
and with an unknown constant subtracted from every z. A pinhole camera constrains them: a point (x, y, z) seen at
normalized image position (u, v) satisfies  u = f x / z,  v = f y / z. So the shift t and the focal length f are
the pair that makes  f x / (z + t)  agree best with the known pixel positions. The scale cancels in x / z and is
predicted separately by MoGe's scale head.

Image positions are normalized so that the image center is (0, 0) and the image's half diagonal has length 1;
f is in the same unit. moge_focal_to_K converts it to pixels.

Ported from moge/utils/geometry_numpy.py::solve_optimal_focal_shift, solve_optimal_shift and
moge/utils/geometry_torch.py::normalized_view_plane_uv, recover_focal_shift. MIT license,
Copyright (c) Microsoft Corporation.
"""
import numpy as np
from scipy.optimize import least_squares

DOWNSAMPLE = (64, 64)       # the solve uses this many rows and columns of the map, as MoGe does


def normalized_view_plane_uv(width, height, aspect=None):
    """-> [H, W, 2]: the (u, v) of every pixel center, with the image corners at distance 1 from the center.

    aspect = width / height of the IMAGE. It is given separately when the grid is coarser than the image (MoGe's
    token grids), whose own width / height is only a rounded version of the image's.
    """
    aspect = width / height if aspect is None else aspect
    span_x, span_y = aspect / (1 + aspect ** 2) ** 0.5, 1 / (1 + aspect ** 2) ** 0.5
    u = np.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width)
    v = np.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height)
    return np.stack(np.meshgrid(u, v, indexing="xy"), axis=-1)


def _projection(xy, z, shift):
    return xy / (z + shift)[:, None]


def solve_focal_shift(uv, xyz):
    """min over (f, t) of |f xy / (z + t) - uv|^2  ->  (f, t).   uv [N, 2], xyz [N, 3].

    For a fixed t the best f has a closed form (a least-squares slope), so only t is searched.
    """
    xy, z = xyz[:, :2], xyz[:, 2]

    def residual(shift):
        projected = _projection(xy, z, shift)
        focal = (projected * uv).sum() / np.square(projected).sum()
        return (focal * projected - uv).ravel()

    shift = float(least_squares(residual, x0=0.0, ftol=1e-3, method="lm").x[0])
    projected = _projection(xy, z, np.array(shift))
    return float((projected * uv).sum() / np.square(projected).sum()), shift


def solve_shift(uv, xyz, focal):
    """min over t of |f xy / (z + t) - uv|^2 for a known focal length  ->  t."""
    xy, z = xyz[:, :2], xyz[:, 2]
    return float(least_squares(lambda shift: (focal * _projection(xy, z, shift) - uv).ravel(), x0=0.0, ftol=1e-3, method="lm").x[0])


def recover_focal_shift(points, mask=None, focal=None):
    """points [H, W, 3] (affine-invariant), mask bool [H, W] or None -> (focal, shift).

    The map is first reduced to DOWNSAMPLE by taking every k-th pixel ("nearest" resizing), which makes the solve
    fast and changes the answer very little. With fewer than 2 usable pixels it returns (1, 0), as MoGe does.
    """
    height, width = points.shape[:2]
    rows = np.floor(np.arange(DOWNSAMPLE[0]) * height / DOWNSAMPLE[0]).astype(np.int64)
    cols = np.floor(np.arange(DOWNSAMPLE[1]) * width / DOWNSAMPLE[1]).astype(np.int64)
    uv = normalized_view_plane_uv(width, height)[rows][:, cols].reshape(-1, 2)
    xyz = np.asarray(points, dtype=np.float64)[rows][:, cols].reshape(-1, 3)
    if mask is not None:
        keep = np.asarray(mask, dtype=bool)[rows][:, cols].ravel()
        uv, xyz = uv[keep], xyz[keep]
    if len(uv) < 2:
        return (1.0 if focal is None else float(focal)), 0.0
    if focal is None:
        return solve_focal_shift(uv, xyz)
    return float(focal), solve_shift(uv, xyz, focal)


def moge_focal_to_K(focal, width, height):
    """Focal length relative to the half diagonal -> K in pixels, principal point at the image center.

    Half the diagonal is sqrt(W^2 + H^2) / 2 pixels, so f_pixels = focal * sqrt(W^2 + H^2) / 2 for both axes.
    The center of the image lies between the two middle pixels: cx = (W - 1) / 2 in CAGE's pixel convention.
    """
    f_pixels = float(focal) * (width ** 2 + height ** 2) ** 0.5 / 2.0
    return np.array([[f_pixels, 0.0, (width - 1) / 2.0], [0.0, f_pixels, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


def moge_focal_from_fov_x(fov_x_deg, width, height):
    """Horizontal field of view in degrees -> focal length relative to the half diagonal."""
    aspect = width / height
    return float(aspect / (1 + aspect ** 2) ** 0.5 / np.tan(np.radians(fov_x_deg) / 2.0))
