"""Camera and room-layout metrics (plan task E4.2). numpy only."""
import numpy as np

from cage.geometry.boxes import box3d_iou
from cage.geometry.frames import pitch_roll_from_gravity


def camera_errors(R_gravity_pred, R_gravity_gt):
    """Absolute pitch and roll errors in degrees, and the angle between the two gravity directions.

    The gravity direction in the camera frame is R_gravity^T (0, 1, 0): the upright frame's "down" axis as the
    camera sees it. Its angle error does not depend on how the tilt is split into pitch and roll.
    """
    pitch_p, roll_p = pitch_roll_from_gravity(R_gravity_pred)
    pitch_g, roll_g = pitch_roll_from_gravity(R_gravity_gt)
    down_p, down_g = np.asarray(R_gravity_pred)[1], np.asarray(R_gravity_gt)[1]        # row 1 = R^T (0, 1, 0)
    return {"pitch_err_deg": abs(np.degrees(pitch_p - pitch_g)), "roll_err_deg": abs(np.degrees(roll_p - roll_g)),
            "gravity_err_deg": float(np.degrees(np.arccos(np.clip(down_p @ down_g, -1.0, 1.0))))}


def layout_iou(layout_box7_pred, layout_box7_gt):
    """3D IoU of the predicted and the true room box; both are gravity-aligned boxes in the upright frame."""
    return box3d_iou(layout_box7_pred, layout_box7_gt)
