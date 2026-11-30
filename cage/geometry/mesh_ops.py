"""Triangle meshes as plain arrays (numpy): vertices [V, 3] float, faces [F, 3] int (0-based vertex indices)."""
import pickle

import numpy as np

from cage.geometry.boxes import BOX_TRIANGLES


def triangle_areas(vertices, faces):
    a, b, c = (np.asarray(vertices, dtype=np.float64)[np.asarray(faces)[:, k]] for k in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def sample_surface(vertices, faces, n, rng=None):
    """n points spread uniformly over the surface of a mesh -> [n, 3].

    A triangle is drawn with probability proportional to its area, then a point inside it with the square-root
    trick: for r1, r2 uniform in [0, 1],  p = (1 - sqrt(r1)) a + sqrt(r1) (1 - r2) b + sqrt(r1) r2 c  is uniform.
    """
    rng = rng or np.random.default_rng(0)
    vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces)
    areas = triangle_areas(vertices, faces)
    chosen = faces[rng.choice(len(faces), size=n, p=areas / areas.sum())]
    root, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    a, b, c = vertices[chosen[:, 0]], vertices[chosen[:, 1]], vertices[chosen[:, 2]]
    return (1 - root) * a + root * (1 - r2) * b + root * r2 * c


def box_mesh(corners):
    """The 8 corners of a box (CAGE order) -> (vertices [8, 3], faces [12, 3]), for exporting a box as a mesh."""
    return np.asarray(corners, dtype=np.float64), np.array(BOX_TRIANGLES, dtype=np.int64)


def merge_meshes(meshes):
    """[(vertices, faces), ...] -> one (vertices, faces); face indices are shifted to stay valid."""
    vertices, faces, offset = [], [], 0
    for v, f in meshes:
        vertices.append(np.asarray(v, dtype=np.float64))
        faces.append(np.asarray(f, dtype=np.int64) + offset)
        offset += len(v)
    if not vertices:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(vertices), np.concatenate(faces)


def load_sphere_template(path):
    """Total3D's data/sphere2562.pkl -> dict of arrays, converted to 0-based indices.

    vertices [2562, 3] on the unit sphere; faces [5120, 3]; edges [7680, 2]; edge_faces bool [7680, 5120], true where
    a face touches an edge. Total3D stores vertex indices starting at 1.
    """
    with open(path, "rb") as f:
        template = pickle.load(f)
    return {"vertices": np.asarray(template["v"], dtype=np.float32)[:, :3],
            "faces": np.asarray(template["f"], dtype=np.int64) - 1,
            "edges": np.asarray(template["edges"], dtype=np.int64) - 1,
            "edge_faces": np.asarray(template["edge2face"].todense(), dtype=bool)}
