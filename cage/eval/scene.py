"""Whole-scene depth (plan tasks E4.3 and P5.6): render the predicted scene back into a depth map and score it.

The scene is a set of 3D points in the camera frame: points sampled on every object mesh, plus the background
points. Rendering is a z-buffer: each point is projected, and each pixel keeps its nearest point. This needs no
rendering library, and for a metric it is enough; a pixel between sampled points stays empty and is not scored.
"""
import numpy as np

from cage.geometry.camera import project_points
from cage.geometry.mesh_ops import sample_surface, triangle_areas

POINTS_PER_SQUARE_METER = 40000         # sampling density on meshes: one point per 5 mm x 5 mm


def render_depth(points, K, height, width):
    """points [N, 3] in the camera frame -> depth [height, width], 0 where no point lands."""
    points = np.asarray(points, dtype=np.float64)
    points = points[points[:, 2] > 1e-3]
    pixels = np.round(project_points(points, K)).astype(np.int64)
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    depth = np.full((height, width), np.inf)
    np.minimum.at(depth, (pixels[inside, 1], pixels[inside, 0]), points[inside, 2])
    depth[np.isinf(depth)] = 0.0
    return depth.astype(np.float32)


def scene_points(meshes, background, rng=None):
    """Object meshes [(vertices, faces) or None] and background points -> all scene points [N, 3], camera frame."""
    rng = rng or np.random.default_rng(0)
    parts = [np.asarray(background, dtype=np.float64).reshape(-1, 3)] if background is not None else []
    for mesh in meshes or []:
        if mesh is not None and len(mesh[1]):
            n = int(np.clip(triangle_areas(*mesh).sum() * POINTS_PER_SQUARE_METER, 2000, 400000))
            parts.append(sample_surface(mesh[0], mesh[1], n, rng))
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def scene_abs_rel(meshes, background, K, gt_depth):
    """Render the scene with the ground-truth K and return {'scene/abs_rel', 'scene/coverage'} against gt_depth."""
    rendered = render_depth(scene_points(meshes, background), K, *gt_depth.shape)
    both = (rendered > 0) & (gt_depth > 0)
    if not both.any():
        return {"scene/coverage": 0.0}
    return {"scene/abs_rel": float(np.mean(np.abs(rendered[both] - gt_depth[both]) / gt_depth[both])),
            "scene/coverage": float(both.sum() / max((gt_depth > 0).sum(), 1))}
