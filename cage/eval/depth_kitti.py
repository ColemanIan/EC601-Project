# cage/eval/depth_kitti.py
import numpy as np

KITTI_NAMES = ["mae", "rmse", "imae", "irmse", "log_mae", "log_rmse", "silog", "abs_rel", "sq_rel"]

def kitti_depth_errors(pred, gt):
    """pred, gt: float arrays in meters, same shape. gt == 0 means invalid.
    pred must be > 0 wherever gt is valid (the devkit fills holes first)."""
    v = gt > 0
    g, p = gt[v].astype(np.float64), pred[v].astype(np.float64)
    err = np.abs(g - p)
    d_log = np.log(g) - np.log(p)
    return {
        "mae": err.mean(),
        "rmse": np.sqrt((err ** 2).mean()),
        "imae": np.abs(1 / g - 1 / p).mean(),
        "irmse": np.sqrt(((1 / g - 1 / p) ** 2).mean()),
        "log_mae": np.abs(d_log).mean(),
        "log_rmse": np.sqrt((d_log ** 2).mean()),
        "silog": np.sqrt((d_log ** 2).mean() - d_log.mean() ** 2),
        "abs_rel": (err / g).mean(),
        "sq_rel": ((err / g) ** 2).mean(),
    }

def kitti_depth_benchmark(pairs):
    """pairs: iterable of (pred, gt). The mean of per-image values, as the devkit computes it."""
    rows = [kitti_depth_errors(p, g) for p, g in pairs]
    return {k: float(np.mean([r[k] for r in rows])) for k in KITTI_NAMES}