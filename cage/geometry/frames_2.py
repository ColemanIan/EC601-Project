import json
import os
from pathlib import Path

import numpy as np


# All camera frame information stored in frames.json
# ex: 
# "directions": {
#     "about": "Shared vocabulary for axis meanings, written as unit vectors in the OpenCV camera frame. 'front' is the object-relative name for 'forward': an object frame is described as if the object faced the camera's forward direction.",
#     "right": [1, 0, 0],
#     "left": [-1, 0, 0],
#     "down": [0, 1, 0],
#     "up": [0, -1, 0],
#     "forward": [0, 0, 1],
#     "back": [0, 0, -1],
#     "front": [0, 0, 1]
#   },
#   "frames": {
#     "opencv_camera": {
#       "axes": ["right", "down", "forward"],
#       "used_by": "CAGE camera frame C, MoGe, KITTI rectified cameras, KITTI depth maps"
#     },

REGISTRY_PATH = Path(os.environ.get("CAGE_FRAMES", Path(__file__).resolve().parents[2] / "configs" / "frames.json") #try CAGE_FRAMES else try to resolves the path
REGISTRY = json.loads(REGISTRY_PATH.read_text())


## ------------------ Loaded frames from frames.json

T_TOTAL3D = _matrix("axis_changes", "T")                    # Total3D axes <-> OpenCV axes, and W -> U. Its own inverse.
F_OPEN3D = _matrix("axis_changes", "F_open3d")              # C or U -> Open3D's display frame. For viewing only.
P_PYTORCH3D = _matrix("axis_changes", "P_pytorch3d")        # C -> PyTorch3D camera coordinates.
VELO_TO_CAM_IDEAL = _matrix("axis_changes", "VELO_TO_CAM_IDEAL")   # V -> C without the small calibration angles.
MODEL_TO_BOX = _matrix("axis_changes", "MODEL_TO_BOX")      # Pix3D model axes -> the box's own axes.
M_MIRROR = _matrix("reflections", "M_mirror")               # horizontal flip of the camera frame.

PITCH_BINS = np.deg2rad(REGISTRY["total3d_bins_deg"]["pitch"])     # [2, 2] radians
ROLL_BINS = np.deg2rad(REGISTRY["total3d_bins_deg"]["roll"])

CAGE_CORNER_SIGNS = np.array(REGISTRY["box_corners"]["cage_order"]["signs"], dtype=np.float64)        # [8, 3]
TOTAL3D_CORNER_SIGNS = np.array(REGISTRY["box_corners"]["total3d_order"]["signs"], dtype=np.float64)  # [8, 3]
TOTAL3D_TO_CAGE_CORNER = list(REGISTRY["box_corners"]["total3d_to_cage_index"])

DEPTH_PNG_SCALE = float(REGISTRY["encodings"]["depth_png_scale"])            # stored value = meters x 256
SUNRGBD_DEPTH_CAP_M = float(REGISTRY["encodings"]["sunrgbd_depth_cap_m"])    # Total3D clipped depth at 8 m

KITTI_CLASSES = list(REGISTRY["classes"]["kitti"])
SUNRGBD_CLASSES = list(REGISTRY["classes"]["sunrgbd"])
PIX3D_CLASSES = list(REGISTRY["classes"]["pix3d"])          # index = Total3D's class_id
NYU40_CLASSES = list(REGISTRY["classes"]["nyu40"])          # index = Total3D's size_cls
KINS_TO_KITTI_CLASS = dict(REGISTRY["classes"]["kins_to_kitti"])


## ------------------ Elementary rotations
# FrustumPointsNet used elementary rotations sequentially
# Not sure if these are actually needed


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], 
                     [0.0, c, -s], 
                     [0.0, s, c]])


def rot_y(angle):
    """Rotation about the y axis, the vertical axis of the upright frame. rot_y(h) @ [1, 0, 0] = (cos h, 0, -sin h)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0], 
                     [-s, 0.0, c]])


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], 
                     [s, c, 0.0], 
                     [0.0, 0.0, 1.0]])


def wrap_angle(angle):
    """Any angle -> the same direction in [-pi, pi)."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


## ------------------ Boxes

def length_axis(heading):
    """Unit vector along a box's length axis (the direction the object faces)."""
    return np.array([np.cos(heading), 0.0, -np.sin(heading)])


def heading_of(direction):
    """Inverse of length_axis: a horizontal direction -> heading."""
    return float(np.arctan2(-direction[2], direction[0]))
