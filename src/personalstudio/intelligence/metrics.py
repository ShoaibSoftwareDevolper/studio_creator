"""Optional CPU pixel measurements. Scores are evidence, never calibrated probabilities."""

import math

import cv2
import numpy as np


def image_metrics(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    edges = cv2.Canny(gray, 70, 140)
    # Fixed 32-level bins avoid random clustering and excessive palette memory.
    bins = (rgb[::4, ::4] // 32).reshape(-1, 3)
    colors, counts = np.unique(bins, axis=0, return_counts=True)
    order = np.argsort(-counts, kind="stable")[:5]
    h, w = gray.shape
    return {
        "mean_encoded_luma": float(gray.mean()),
        "luma_percentiles": np.percentile(gray, [5, 50, 95]).tolist(),
        "contrast_std": float(gray.std()),
        "saturation_mean": float(hsv[:, :, 1].mean() / 255),
        "near_black_fraction": float((gray <= 3).mean()),
        "near_white_fraction": float((gray >= 252).mean()),
        "edge_density": float((edges > 0).mean()),
        "sharpness_laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "regional_luma": [
            [float(x.mean()) for x in np.array_split(row, 3, axis=1)]
            for row in np.array_split(gray, 3, axis=0)
        ],
        "center_edge_density": float((edges[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] > 0).mean()),
        "palette": [
            {"rgb": (colors[i] * 32 + 16).tolist(), "weight": float(counts[i] / counts.sum())}
            for i in order
        ],
    }


def motion_metrics(previous, current, seconds, method="sparse"):
    if seconds <= 0:
        return {"status": "UNRELIABLE", "reason": "nonpositive interval"}
    a, b = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (previous, current)]
    h, w = a.shape
    if a.shape != b.shape:
        return {"status": "UNRELIABLE", "reason": "dimensions changed"}
    if method == "dense":
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        points = (
            np.indices(a.shape)
            .transpose(1, 2, 0)[:, :, ::-1][::8, ::8]
            .reshape(-1, 2)
            .astype(np.float32)
        )
        delta = flow[::8, ::8].reshape(-1, 2)
        target = points + delta
    else:
        points = cv2.goodFeaturesToTrack(a, 150, 0.01, 7)
        if points is None or len(points) < 4:
            return {"status": "UNRELIABLE", "reason": "insufficient texture"}
        target, status, _ = cv2.calcOpticalFlowPyrLK(
            a, b, points, None, winSize=(21, 21), maxLevel=2
        )
        if target is None:
            return {"status": "UNRELIABLE", "reason": "tracking failed"}
        back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, target, None, winSize=(21, 21), maxLevel=2)
        if back is None:
            return {"status": "UNRELIABLE", "reason": "reverse tracking failed"}
        keep = (
            (status.ravel() == 1)
            & (valid.ravel() == 1)
            & (np.linalg.norm(back - points, axis=2).ravel() < 1.5)
        )
        points = points.reshape(-1, 2)[keep]
        target = target.reshape(-1, 2)[keep]
        delta = target - points
    finite = np.isfinite(delta).all(axis=1)
    points, target, delta = points[finite], target[finite], delta[finite]
    if len(delta) < 4:
        return {"status": "UNRELIABLE", "reason": "insufficient consistent tracks"}
    affine, inliers = cv2.estimateAffinePartial2D(
        points, target, method=cv2.RANSAC, ransacReprojThreshold=2
    )
    median = np.median(delta, axis=0)
    mag = np.linalg.norm(delta / [w, h], axis=1) / seconds
    return {
        "status": "ESTIMATED",
        "method": method,
        "tracks": len(delta),
        "median_dx_pixels": float(median[0]),
        "median_dy_pixels": float(median[1]),
        "dx_widths_per_second": float(median[0] / w / seconds),
        "dy_heights_per_second": float(median[1] / h / seconds),
        "magnitude_normalized_per_second": float(np.median(mag)),
        "direction_radians": float(math.atan2(median[1], median[0])),
        "affine_scale": None if affine is None else float(math.hypot(affine[0, 0], affine[1, 0])),
        "affine_rotation_radians": None
        if affine is None
        else float(math.atan2(affine[1, 0], affine[0, 0])),
        "global_fit_inlier_fraction": None if inliers is None else float(inliers.mean()),
        "interpretation": "apparent image motion; camera/layer/subject causes unresolved",
    }
