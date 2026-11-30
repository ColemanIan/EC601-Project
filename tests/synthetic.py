"""Synthetic scenes with exact, mutually consistent labels, shared by the tests. Not a test file.

A scene is a floor and a few boxes seen by a tilted pinhole camera. The depth map is computed by intersecting each
pixel's ray with the floor and the boxes, so depth, masks, 2D boxes, 3D boxes, K and R_gravity all describe the same
geometry exactly. A test that feeds such a scene through the code knows the right answer in advance.
"""
import numpy as np

from cage.data.sample_io import write_sample, write_splits
from cage.geometry.boxes import box3d_corners
from cage.geometry.camera import project_points
from cage.geometry.frames import gravity_from_total3d, rot_y

WIDTH, HEIGHT = 160, 120
K = np.array([[140.0, 0.0, 79.5], [0.0, 140.0, 59.5], [0.0, 0.0, 1.0]])
FLOOR_Y = 1.3                                             # the floor is 1.3 m below the camera (y points down)
# box7 in the upright frame: center, (l, w, h), heading. Both stand on the floor.
BOXES = [np.array([-0.5, FLOOR_Y - 0.4, 3.0, 0.9, 0.6, 0.8, 0.5]),
         np.array([0.8, FLOOR_Y - 0.3, 4.2, 1.2, 0.7, 0.6, -0.9])]
CLASSES = ["chair", "table"]
LAYOUT = np.array([0.0, FLOOR_Y - 1.25, 3.5, 7.0, 5.0, 2.5, 0.1])


def ray_box_depth(rays_upright, box7):
    """Depth (camera z, the ray parameter) at which each ray from the origin first enters the box; inf for a miss."""
    half = np.array([box7[3], box7[5], box7[4]]) / 2.0                       # x = length, y = height, z = width
    turn = rot_y(box7[6])
    origin = (-box7[:3]) @ turn
    direction = rays_upright @ turn
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-half - origin) / direction, (half - origin) / direction
    enter, leave = np.minimum(t1, t2).max(axis=-1), np.maximum(t1, t2).min(axis=-1)
    return np.where((leave >= enter) & (enter > 0), enter, np.inf)


def render(R_gravity, boxes=BOXES, width=WIDTH, height=HEIGHT, K=K, floor=True):
    """-> depth float32 [H, W] (0 where nothing is hit), instances uint16 [H, W] (object k has id k + 1)."""
    v, u = np.mgrid[0:height, 0:width]
    rays = np.stack([u, v, np.ones_like(u)], -1).astype(np.float64) @ np.linalg.inv(K).T @ R_gravity.T   # upright frame, camera z = 1
    with np.errstate(divide="ignore"):
        floor_depth = np.where(rays[..., 1] > 1e-9, FLOOR_Y / rays[..., 1], np.inf) if floor else np.full(rays.shape[:2], np.inf)
    layers = np.stack([floor_depth] + [ray_box_depth(rays, box) for box in boxes])
    nearest = layers.argmin(axis=0)
    depth = layers.min(axis=0)
    hit = np.isfinite(depth) & (depth < 60.0)
    return np.where(hit, depth, 0.0).astype(np.float32), np.where(hit, nearest, 0).astype(np.uint16)


def scene(pitch=-0.35, roll=0.06, boxes=BOXES, classes=CLASSES):
    """-> dict with image, depth, instances, objects (D2.1 entries), K, R_gravity, layout."""
    R_gravity = gravity_from_total3d(pitch, roll)
    depth, instances = render(R_gravity, boxes)
    image = np.stack([40 + 60 * instances, 255 * (depth > 0), np.clip(depth * 40, 0, 255)], -1).astype(np.uint8)
    objects = []
    for k, (box, name) in enumerate(zip(boxes, classes)):
        pixels = project_points(box3d_corners(box[:3], box[3:6], box[6]) @ R_gravity, K)       # upright -> camera -> pixels
        amodal = [max(pixels[:, 0].min(), 0.0), max(pixels[:, 1].min(), 0.0),
                  min(pixels[:, 0].max(), WIDTH - 1.0), min(pixels[:, 1].max(), HEIGHT - 1.0)]
        ys, xs = np.nonzero(instances == k + 1)
        visible = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) else amodal
        objects.append({"id": k + 1, "class": name, "bbox2d_visible": visible, "bbox2d_amodal": [float(x) for x in amodal],
                        "box3d": {"center": box[:3].tolist(), "size_lwh": box[3:6].tolist(), "heading": float(box[6])},
                        "truncated": None, "occluded": None, "has_mask": bool(len(xs)), "mask_amodal": None})
    layout = {"center": LAYOUT[:3].tolist(), "size_lwh": LAYOUT[3:6].tolist(), "heading": float(LAYOUT[6])}
    return {"image": image, "depth": depth, "instances": instances, "objects": objects, "K": K, "R_gravity": R_gravity, "layout": layout}


def write_scene(root, sample_id, split="train", dataset="sunrgbd", **scene_arguments):
    """Write one synthetic scene as a processed sample under `root` (= processed/<dataset>) and return the scene dict."""
    s = scene(**scene_arguments)
    indoor = dataset == "sunrgbd"
    meta = {"dataset": dataset, "sample_id": sample_id, "split": split, "width": WIDTH, "height": HEIGHT,
            "K": s["K"].tolist(), "R_gravity": s["R_gravity"].tolist(), "depth_source": "synthetic", "depth_bench_split": None,
            "label_type": "sensor" if indoor else "lidar", "has_depth": True, "has_masks": True, "has_amodal_masks": False,
            "has_boxes3d": True, "has_layout": indoor, "raw_ref": sample_id}
    write_sample(root, sample_id, s["image"], meta, s["objects"], depth=s["depth"], instances=s["instances"],
                 layout=s["layout"] if indoor else None)
    return s


def write_dataset(root, ids=("a", "b", "c"), dataset="sunrgbd", split="train"):
    """A small dataset of scenes with different camera tilts; kitti datasets get a level camera and KITTI class names."""
    scenes = {}
    for k, sample_id in enumerate(ids):
        tilt = dict(pitch=-0.35 + 0.05 * k, roll=0.06 - 0.04 * k) if dataset == "sunrgbd" else dict(pitch=0.0, roll=0.0, classes=["Car", "Pedestrian"])
        scenes[sample_id] = write_scene(root, sample_id, split, dataset, **tilt)
    write_splits(root, {split: list(ids)})
    return scenes
