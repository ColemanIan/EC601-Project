"""Depth and point-map metrics (plan tasks E1 and E2). All inputs are numpy arrays in meters.

Two families, kept under different names because they define "squared relative error" differently:
  kitti_depth_errors    the nine errors of the KITTI depth devkit (cpp/evaluate_depth.cpp), per image
  eigen_depth_metrics   the metrics most monocular-depth papers report (Eigen et al., 2014)
A depth of 0 means "no value" in both the ground truth and a prediction.
"""
import numpy as np

from cage.geometry.alignment import align_scale, align_scale_shift

KITTI_NAMES = ["mae", "rmse", "imae", "irmse", "log_mae", "log_rmse", "silog", "abs_rel", "sq_rel"]
ALIGNMENTS = ("metric", "scale", "affine")
MAX_ALIGN_PIXELS = 4096                 # the alignment is solved on an even subsample of this many pixels


def valid_pair(pred, gt):
    """The pixels that can be scored: the ground truth has a value and so does the prediction."""
    return (gt > 0) & (pred > 0) & np.isfinite(pred)


def coverage(pred, gt):
    """Share of the ground-truth pixels for which the prediction has a value."""
    return float(valid_pair(pred, gt).sum() / max((gt > 0).sum(), 1))


def kitti_depth_errors(pred, gt):
    """The devkit's nine errors for one image, as fractions and meters (the leaderboard rescales some of them).

    mae, rmse            meters                    imae, irmse   1/meters, errors of inverse depth
    log_mae, log_rmse    errors of log depth       silog         sqrt(mean(d^2) - mean(d)^2), d = log gt - log pred
    abs_rel              mean(|e| / gt)            sq_rel        mean((e / gt)^2)   <- the devkit's own definition
    """
    keep = valid_pair(pred, gt)
    g, p = gt[keep].astype(np.float64), pred[keep].astype(np.float64)
    error, log_error, inverse_error = np.abs(g - p), np.log(g) - np.log(p), np.abs(1 / g - 1 / p)
    return {"mae": error.mean(), "rmse": np.sqrt((error ** 2).mean()),
            "imae": inverse_error.mean(), "irmse": np.sqrt((inverse_error ** 2).mean()),
            "log_mae": np.abs(log_error).mean(), "log_rmse": np.sqrt((log_error ** 2).mean()),
            "silog": np.sqrt(max((log_error ** 2).mean() - log_error.mean() ** 2, 0.0)),
            "abs_rel": (error / g).mean(), "sq_rel": ((error / g) ** 2).mean()}


def eigen_depth_metrics(pred, gt):
    """abs_rel, sq_rel_eigen (= mean(e^2 / gt), in meters), rmse, rmse_log, and delta1..3.

    delta_k is the share of pixels whose ratio max(pred / gt, gt / pred) is below 1.25^k.
    """
    keep = valid_pair(pred, gt)
    g, p = gt[keep].astype(np.float64), pred[keep].astype(np.float64)
    ratio = np.maximum(p / g, g / p)
    return {"abs_rel": (np.abs(p - g) / g).mean(), "sq_rel_eigen": ((p - g) ** 2 / g).mean(),
            "rmse": np.sqrt(((p - g) ** 2).mean()), "rmse_log": np.sqrt(((np.log(p) - np.log(g)) ** 2).mean()),
            "delta1": (ratio < 1.25).mean(), "delta2": (ratio < 1.25 ** 2).mean(), "delta3": (ratio < 1.25 ** 3).mean()}


def align_depth(pred, gt, mode):
    """Return pred after the alignment that `mode` allows: 'metric' none, 'scale' one factor, 'affine' factor and shift.

    The factor (and shift) minimize sum |s pred + t - gt| / gt over the scored pixels, MoGe's choice of weights:
    dividing by gt makes it a relative error, so far pixels do not dominate.
    """
    if mode == "metric":
        return pred
    keep = np.nonzero(valid_pair(pred, gt).ravel())[0]
    if len(keep) == 0:
        return pred
    keep = keep[np.linspace(0, len(keep) - 1, min(len(keep), MAX_ALIGN_PIXELS)).astype(np.int64)]
    p, g = pred.ravel()[keep].astype(np.float64), gt.ravel()[keep].astype(np.float64)
    scale, shift = (align_scale(p, g, 1 / g)[0], 0.0) if mode == "scale" else align_scale_shift(p, g, 1 / g)
    return np.where(pred > 0, np.maximum(scale * pred + shift, 1e-6), 0.0)


def depth_metrics(pred, gt, alignments=ALIGNMENTS):
    """Every depth metric of one image as one flat dict: 'kitti/<name>', '<alignment>/<name>' and 'coverage'."""
    out = {"coverage": coverage(pred, gt)}
    if not valid_pair(pred, gt).any():
        return out
    out.update({f"kitti/{k}": v for k, v in kitti_depth_errors(pred, gt).items()})
    for mode in alignments:
        out.update({f"{mode}/{k}": v for k, v in eigen_depth_metrics(align_depth(pred, gt, mode), gt).items()})
    return out


def point_metrics(pred_points, gt_points, valid):
    """MoGe's point-map metrics on the valid pixels (moge/test/metrics.py::rel_point, delta_point).

    rel_point = mean(|p - g| / |g|);  delta_point = share of points with |p - g| < 0.25 min(|p|, |g|).
    """
    p, g = pred_points[valid].astype(np.float64), gt_points[valid].astype(np.float64)
    error, norm_p, norm_g = np.linalg.norm(p - g, axis=-1), np.linalg.norm(p, axis=-1), np.linalg.norm(g, axis=-1)
    return {"rel_point": (error / (norm_g + 1e-6)).mean(), "delta_point": (error < 0.25 * np.minimum(norm_p, norm_g)).mean()}


def mean_of_dicts(rows):
    """Average a list of per-image metric dicts key by key; an image contributes only to the keys it has."""
    keys = sorted({k for row in rows for k in row})
    return {k: float(np.mean([row[k] for row in rows if k in row])) for k in keys}
