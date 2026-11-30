"""KITTI label lines for the official C++ evaluator (plan task E3).

A result line has 16 columns: type, truncated, occluded, alpha, the 2D box (4), the dimensions as height, width,
length (3), the bottom center in the rectified camera-0 frame (3), rotation_y, and the score. A detector does not
know truncation and occlusion, and writes -1 for both.
"""
import numpy as np

from cage.geometry.frames import box_to_kitti_label


def kitti_label_line(obj, t_cam2):
    """One predicted object (prediction format, with 'box3d' in the upright frame) -> one line of a KITTI result file.

    alpha = rotation_y - atan2(x, z): the object's heading as seen along the ray from the camera to the object,
    which is what the object's appearance in the image determines.
    """
    box = obj["box3d"]
    dimensions_hwl, location, rotation_y = box_to_kitti_label(box["center"], box["size_lwh"], box["heading"], t_cam2)
    alpha = rotation_y - np.arctan2(location[0], location[2])
    numbers = [alpha, *obj["bbox2d_amodal"], *dimensions_hwl, *location, rotation_y, obj.get("score", 1.0)]
    return f"{obj['class']} -1 -1 " + " ".join(f"{float(value):.4f}" for value in numbers)
