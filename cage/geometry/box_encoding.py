"""How the box head writes a 3D box (numpy reference; Frustum PointNets' parameterization).

A network regresses small numbers more easily than large ones, so a box is written as a choice plus a correction:

  heading  one of NUM_HEADING_BINS directions 30 degrees apart, plus a residual in [-15, 15) degrees.
           The network outputs residual / (pi / NUM_HEADING_BINS), which lies in [-1, 1).
  size     the class's mean size (its "template"), plus a residual.
           The network outputs (size - template) / template.
  center   a 3D point, regressed directly in the frustum frame.

encode_* turns a ground-truth box into the numbers the network must output; decode_* is the inverse. The PyTorch
versions in cage/geometry/torch_ops.py are tested against these.
"""
import numpy as np

from cage.geometry.frames import NUM_HEADING_BINS, from_frustum_frame, to_frustum_frame, wrap_angle


def encode_heading(heading, num_bins=NUM_HEADING_BINS):
    """heading(s) in radians, any range -> (bin index, normalized residual in [-1, 1)).

    Bin k is centered on k * 2 pi / num_bins, so bin 0 covers [-15, 15) degrees for 12 bins.
    Ported from frustum-pointnets/train/provider.py::angle2class.
    """
    bin_width = 2.0 * np.pi / num_bins
    shifted = (np.asarray(heading, dtype=np.float64) % (2.0 * np.pi) + bin_width / 2.0) % (2.0 * np.pi)
    bin_index = np.minimum(np.floor(shifted / bin_width).astype(np.int64), num_bins - 1)
    residual = shifted - (bin_index * bin_width + bin_width / 2.0)
    return bin_index, residual / (bin_width / 2.0)


def decode_heading(bin_index, residual_normalized, num_bins=NUM_HEADING_BINS):
    """Inverse of encode_heading -> heading in [-pi, pi)."""
    bin_width = 2.0 * np.pi / num_bins
    heading = np.asarray(bin_index) * bin_width + np.asarray(residual_normalized) * (bin_width / 2.0)
    return (heading + np.pi) % (2.0 * np.pi) - np.pi


def encode_size(size_lwh, template_lwh):
    """(l, w, h) and the class template -> normalized residual (size - template) / template."""
    template_lwh = np.asarray(template_lwh, dtype=np.float64)
    return (np.asarray(size_lwh, dtype=np.float64) - template_lwh) / template_lwh


def decode_size(residual_normalized, template_lwh):
    return np.asarray(template_lwh, dtype=np.float64) * (1.0 + np.asarray(residual_normalized, dtype=np.float64))


def box_to_frustum_frame(box7, angle):
    """box7 in the upright frame -> box7 in the frustum frame whose center ray is at `angle` (F2.4).

    The center is rotated like any point; the heading loses the same angle; the size does not change.
    """
    box7 = np.array(box7, dtype=np.float64)
    box7[:3] = to_frustum_frame(box7[:3], angle)
    box7[6] = wrap_angle(box7[6] - angle)
    return box7


def box_from_frustum_frame(box7, angle):
    """Inverse of box_to_frustum_frame."""
    box7 = np.array(box7, dtype=np.float64)
    box7[:3] = from_frustum_frame(box7[:3], angle)
    box7[6] = wrap_angle(box7[6] + angle)
    return box7


def canonical_layout(box7):
    """A room box [cx, cy, cz, l, w, h, heading] -> the same box written with heading in [-pi/4, pi/4).

    A box turned by a quarter turn with its length and width exchanged occupies the same space, so a room has four
    equivalent descriptions. The layout head regresses one number for the heading; this picks the description it
    is trained on, and keeps that number away from the wrap-around at +-pi.
    """
    box7 = np.asarray(box7, dtype=np.float64).copy()
    quarter_turns = int(np.floor(box7[6] / (np.pi / 2.0) + 0.5))       # the nearest quarter turn; a tie goes up
    box7[6] -= quarter_turns * (np.pi / 2.0)
    if quarter_turns % 2:
        box7[3], box7[4] = box7[4], box7[3]
    return box7
