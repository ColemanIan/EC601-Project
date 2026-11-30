"""3D boxes in CAGE's convention (numpy).

A box is a center, a size (length, width, height) and a heading: a rotation about the y axis. As an array it is
box7 = [cx, cy, cz, l, w, h, heading]. Indoor boxes are stored in the upright frame U. KITTI boxes are stored in
the camera frame, which on KITTI is the same thing, because its R_gravity is the identity. The corner order
comes from the frame registry.
"""
import numpy as np

from cage.geometry.frames import CAGE_CORNER_SIGNS, rot_y

# The 12 edges of a box as pairs of corner indices: bottom face, top face, then the four vertical edges.
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
# The 12 triangles of a box as triples of corner indices, for writing a box as a mesh.
BOX_TRIANGLES = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1),
                 (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]


def box7_from_dict(box):
    """{"center", "size_lwh", "heading"} (the objects.json form) -> box7."""
    return np.array([*box["center"], *box["size_lwh"], box["heading"]], dtype=np.float64)


def box7_to_dict(box7):
    box7 = [float(v) for v in box7]
    return {"center": box7[:3], "size_lwh": box7[3:6], "heading": box7[6]}


def box3d_corners(center, size_lwh, heading):
    """-> [8, 3] corners in Frustum PointNets' order: corners 0-3 are the bottom face, 4-7 the top face.

    In the box's own frame x is its length, y its height (pointing down) and z its width, so corner i sits
    at sign_i * (l/2, h/2, w/2). rot_y(heading) turns that frame into the box's actual direction.
    """
    length, width, height = size_lwh
    local = CAGE_CORNER_SIGNS * np.array([length, height, width]) / 2.0
    return local @ rot_y(heading).T + np.asarray(center, dtype=np.float64)


def points_in_box(points, center, size_lwh, heading):
    """points [N, 3], in the same frame as the box -> bool [N]."""
    local = (np.asarray(points) - np.asarray(center)) @ rot_y(heading)      # into the box's own frame
    half = np.array([size_lwh[0], size_lwh[2], size_lwh[1]]) / 2.0         # x = length, y = height, z = width
    return np.all(np.abs(local) <= half, axis=1)


# ---------------------------------------------------------------- 3D intersection over union

def polygon_area(polygon):
    """Area of a simple polygon [N, 2] by the shoelace formula; positive for either winding."""
    x, y = np.asarray(polygon, dtype=np.float64).T
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _counter_clockwise(polygon):
    x, y = polygon.T
    signed = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    return polygon if signed >= 0 else polygon[::-1]


def clip_polygon(subject, clip):
    """Intersection of two convex polygons [N, 2] and [M, 2] -> [K, 2] (K = 0 when they do not overlap).

    Sutherland-Hodgman clipping: the subject is cut by each edge of the clip polygon in turn, keeping the part on
    the inner side of that edge. Correct when the clip polygon is convex, which a box footprint always is.
    """
    output = _counter_clockwise(np.asarray(subject, dtype=np.float64))
    clip = _counter_clockwise(np.asarray(clip, dtype=np.float64))
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        if len(output) == 0:
            break
        edge = b - a
        side = edge[0] * (output[:, 1] - a[1]) - edge[1] * (output[:, 0] - a[0])       # >= 0: on the inner (left) side
        kept = []
        for i in range(len(output)):
            p, q, side_p, side_q = output[i], output[(i + 1) % len(output)], side[i], side[(i + 1) % len(output)]
            if side_p >= 0:
                kept.append(p)
            if (side_p >= 0) != (side_q >= 0):                                         # the segment p-q crosses the edge
                kept.append(p + (q - p) * side_p / (side_p - side_q))
        output = np.array(kept).reshape(-1, 2)
    return output


def box3d_iou(box7_a, box7_b):
    """Intersection over union of two boxes that both rotate about the y axis (so both must be in the upright frame).

    Their footprints on the horizontal x-z plane are intersected as polygons, and the result is multiplied by the
    overlap of their y intervals. This is Frustum PointNets' box3d_iou (train/box_util.py).
    """
    box7_a, box7_b = np.asarray(box7_a, dtype=np.float64), np.asarray(box7_b, dtype=np.float64)
    footprint = lambda box: box3d_corners(box[:3], box[3:6], box[6])[:4][:, [0, 2]]     # bottom face, (x, z)
    overlapping = clip_polygon(footprint(box7_a), footprint(box7_b))
    overlap_area = polygon_area(overlapping) if len(overlapping) >= 3 else 0.0
    y_low = max(box7_a[1] - box7_a[5] / 2, box7_b[1] - box7_b[5] / 2)
    y_high = min(box7_a[1] + box7_a[5] / 2, box7_b[1] + box7_b[5] / 2)
    intersection = overlap_area * max(0.0, y_high - y_low)
    union = np.prod(box7_a[3:6]) + np.prod(box7_b[3:6]) - intersection
    return float(intersection / union) if union > 0 else 0.0


def box2d_iou(box_a, box_b):
    """Intersection over union of two [x1, y1, x2, y2] boxes."""
    width = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    height = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    area = lambda box: max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    union = area(box_a) + area(box_b) - width * height
    return float(width * height / union) if union > 0 else 0.0
