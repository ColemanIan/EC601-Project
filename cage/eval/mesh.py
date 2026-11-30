"""Mesh metrics (plan task E4.3): chamfer distances between point sets. numpy and scipy only.

A mesh is compared through points sampled on its surface (cage/geometry/mesh_ops.py::sample_surface).
"""
import numpy as np
from scipy.spatial import cKDTree


def nearest_distance(source, target):
    """For every point of source [N, 3]: the distance to its nearest point of target [M, 3] -> [N]."""
    return cKDTree(np.asarray(target, dtype=np.float64)).query(np.asarray(source, dtype=np.float64))[0]


def chamfer_distance(a, b):
    """Symmetric chamfer distance as Total3D defines it: mean squared nearest distance a -> b plus the same b -> a.

    Squared meters for scene points; squared units of the normalized model frame for Pix3D shapes.
    """
    return float(np.mean(nearest_distance(a, b) ** 2) + np.mean(nearest_distance(b, a) ** 2))


def one_way_distance(source, target):
    """Mean nearest distance from source to target, not squared. With source = the depth points of an object and
    target = points on its placed mesh, it measures how far the visible surface is from the mesh (front surface only)."""
    return float(np.mean(nearest_distance(source, target)))


def chamfer_by_group(distances, groups):
    """distances [N] with one group name each -> {'chamfer/<group>': mean, ..., 'chamfer/all': mean}."""
    distances, groups = np.asarray(distances, dtype=np.float64), np.asarray(groups)
    out = {f"chamfer/{g}": float(distances[groups == g].mean()) for g in sorted(set(groups.tolist()))}
    out["chamfer/all"] = float(distances.mean())
    return out
