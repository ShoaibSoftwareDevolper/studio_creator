"""CPU operators. Pixels are straight RGB, confidence and coverage are separate 8-bit planes."""

import cv2 as cv
import numpy as np

from .recipe import polygon_ok


def outline(stroke, i):
    if not stroke.keys[0].frame <= i < stroke.end:
        return None
    a = stroke.keys[0]
    for b in stroke.keys[1:]:
        if i < b.frame:
            f = (i - a.frame) / (b.frame - a.frame)
            pts = np.rint((1 - f) * np.array(a.points) + f * np.array(b.points)).astype(np.int32)
            if not polygon_ok(list(map(tuple, pts.tolist()))):
                raise ValueError("Crossing during interpolation")
            return pts
        a = b
    return np.int32(a.points)


def stencil(shape, points):
    return cv.fillPoly(np.zeros(shape, np.uint8), [np.int32(points)], 255, lineType=cv.LINE_AA)


def adjust(mask, strokes, phase):
    for action, poly in strokes:
        if (action in ("protect", "exclude")) != phase:
            continue
        a = stencil(mask.shape, poly)
        if action in ("add", "protect"):
            mask = cv.max(mask, a)
        elif action == "intersect":
            mask = cv.min(mask, a)
        else:
            mask = cv.min(mask, 255 - a)
    return mask


def grab(rgb, plan, strokes):
    h, w = rgb.shape[:2]
    scale = min(1, 800 / max(h, w))
    guide = np.zeros((h, w), np.uint8)
    if plan.box:
        x, y, a, b = plan.box
        guide[y : y + b, x : x + a] = cv.GC_PR_FGD
    if plan.polygon:
        cv.fillPoly(guide, [np.int32(plan.polygon)], cv.GC_PR_FGD)
    for k, p in strokes:
        if k in ("protect", "exclude"):
            cv.fillPoly(guide, [p], int(k == "protect"))
    image = cv.resize(rgb, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    labels = cv.resize(guide, image.shape[1::-1], interpolation=cv.INTER_NEAREST)
    if min(np.bincount((labels % 2).ravel(), minlength=2)) < 5:
        raise ValueError("Need distinct foreground and background seeds")
    cv.setRNGSeed(13)
    cv.grabCut(image, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv.GC_INIT_WITH_MASK)
    return cv.resize((labels % 2) * 255, (w, h))


def transfer(a, t, s):
    if s == 0:
        return (a >= t).astype(np.uint8) * 255
    x = np.clip((a.astype(np.float32) - t) / s * 0.5 + 0.5, 0, 1)
    return np.rint(x * x * (3 - 2 * x) * 255).astype(np.uint8)


def chroma(rgb, key, tolerance, softness):
    # Compare chromaticity independent of screen brightness. Black is protected.
    k = np.float32(key)
    if k.max() < 20 or np.ptp(k) < 15:
        raise ValueError("Select a chromatic key")
    v = rgb.astype(np.float32)
    v /= np.maximum(v.max(axis=2, keepdims=True), 20)
    d = np.linalg.norm(v - k / k.max(), axis=2) * 180
    return transfer(d, tolerance + softness / 2, softness / 2)


def despill(rgb, key, strength):
    if not strength:
        return rgb
    out = rgb.copy()
    i = int(np.argmax(key))
    c = rgb[:, :, i].astype(np.float32)
    ceiling = np.maximum(rgb[:, :, (i + 1) % 3], rgb[:, :, (i + 2) % 3])
    out[:, :, i] = np.rint(c - np.maximum(0, c - ceiling) * strength / 255)
    return out


def guided(rgb, a, r):
    # Local linear grayscale guided filter, regularized for flat patches.
    luma = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    z = a.astype(np.float32)

    def mean(x):
        return cv.blur(x, (2 * r + 1,) * 2)

    u, v = mean(luma), mean(z)
    slope = (mean(luma * z) - u * v) / (mean(luma * luma) - u * u + 64)
    return np.rint(np.clip(mean(slope) * luma + mean(v - slope * u), 0, 255)).astype(np.uint8)


def prune(a, area, holes):
    _, labels, stats, _ = cv.connectedComponentsWithStats(
        (a < 128 if holes else a >= 128).astype(np.uint8)
    )
    small = stats[:, cv.CC_STAT_AREA] <= area
    small[0] = False
    if holes:
        small[labels[[0, -1]]] = False
        small[labels[:, [0, -1]]] = False
    a[small[labels]] = 255 if holes else 0


def refine(rgb, mask, e, diagnostics=None):
    if mask.shape != rgb.shape[:2] or mask.dtype != np.uint8:
        raise ValueError("Coverage dimensions or type")
    a = mask.copy()

    def sample(label):
        if diagnostics is not None:
            diagnostics[label] = a.copy()

    scale = min(a.shape) / 720
    if (e.threshold, e.softness) != (128, 128):
        a = transfer(a, e.threshold, e.softness)
    sample("threshold")
    for op, r, name in [
        (cv.MORPH_OPEN, e.opening, "open"),
        (cv.MORPH_CLOSE, e.closing, "close"),
        (cv.MORPH_DILATE if e.expand > 0 else cv.MORPH_ERODE, abs(e.expand), "offset"),
    ]:
        if r:
            k = max(1, round(r * scale)) * 2 + 1
            a = cv.morphologyEx(a, op, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))
            sample(name)
    for area, holes in [(e.islands, False), (e.holes, True)]:
        if area:
            prune(a, max(1, round(area * scale**2)), holes)
            sample("holes" if holes else "islands")
    if e.smooth:
        a = cv.medianBlur(a, 2 * max(1, round(e.smooth * scale)) + 1)
        sample("smooth")
    if e.guided:
        a = guided(rgb, a, max(1, round(e.guided * scale)))
        sample("guided")
    if e.feather:
        a = cv.GaussianBlur(a, (0, 0), max(0.25, scale * e.feather))
        sample("feather")
    return a


def reduced(rgb, width):
    g = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    if g.shape[1] <= width:
        return g
    return cv.resize(
        g, (width, max(16, round(g.shape[0] * width / g.shape[1]))), interpolation=cv.INTER_AREA
    )


def stabilize(prev, gray, last, current, weight):
    if not weight:
        return current

    def flow(a, b):
        return cv.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    back = flow(gray, prev)
    forward = flow(prev, gray)
    y, x = np.indices(gray.shape, dtype=np.float32)
    grid = back + np.dstack((x, y))

    def warp(a):
        return cv.remap(a, grid, None, cv.INTER_LINEAR)

    error = np.linalg.norm(warp(forward) + back, axis=2)
    ok = (error < 1.25) & (cv.absdiff(gray, warp(prev)) < 24) & (np.linalg.norm(back, axis=2) < 20)
    h, w = current.shape
    scaled = cv.resize(back, (w, h)) * np.float32([w / gray.shape[1], h / gray.shape[0]])
    y, x = np.indices(current.shape, dtype=np.float32)
    prior = cv.remap(last, x + scaled[:, :, 0], y + scaled[:, :, 1], cv.INTER_LINEAR)
    d = cv.absdiff(prior, current)
    blend = (
        cv.resize(ok.astype(np.float32), (w, h))
        * np.maximum(0, 1 - d.astype(np.float32) / 100)
        * min(weight / 255, 0.75)
    )
    return np.rint(current + (prior.astype(np.float32) - current) * blend).astype(np.uint8)


def fit(a, b):
    if len(a) < 5:
        return None
    m, inliers = cv.estimateAffinePartial2D(
        a, b, method=cv.RANSAC, ransacReprojThreshold=2, maxIters=300
    )
    if m is None or not np.isfinite(m).all() or inliers.sum() < 5 or inliers.mean() < 0.55:
        return None
    error = np.linalg.norm(a @ m[:, :2].T + m[:, 2] - b, axis=1)
    valid = inliers.ravel().astype(bool)
    rms = float(np.sqrt(np.mean(error[valid] ** 2)))
    if not 0.82 < np.linalg.det(m[:, :2]) < 1.23 or abs(m[0, 1]) > 0.32 or rms > 1.8:
        return None
    if np.linalg.norm(np.ptp(a[valid], axis=0)) < 6:
        return None
    return m, valid, rms


class Tracker:
    """Only propagate surviving original features. Explicit anchors restart after loss."""

    def __init__(self):
        self.points = None

    def step(self, gray, reset, box, poly=None):
        if reset:
            self.points = None
        status = "tracked"
        rms = 0.0
        if box is not None or poly is not None:
            mask = np.zeros_like(gray)
            if poly is not None:
                pts = np.int32(poly)
                cv.fillPoly(mask, [pts], 255)
                box = cv.boundingRect(pts)
            else:
                x, y, w, h = box
                mask[y : y + h, x : x + w] = 255
            x, y, w, h = box
            self.center = np.array([x + w / 2, y + h / 2, 1])
            self.rect = box
            self.points = cv.goodFeaturesToTrack(gray, 120, 0.01, 4, mask=mask)
            self.initial = 0 if self.points is None else len(self.points)
            self.matrix = np.eye(3)
            status = "anchor"
        elif self.points is not None:
            a = self.points
            opt = dict(winSize=(19, 19), maxLevel=3)
            b, good, err = cv.calcOpticalFlowPyrLK(self.last, gray, a, None, **opt)
            c, rev, _ = cv.calcOpticalFlowPyrLK(gray, self.last, b, None, **opt)
            keep = (
                (good * rev).ravel().astype(bool)
                & (np.linalg.norm(c - a, axis=2).ravel() < 1.3)
                & (err.ravel() < 23)
            )
            p, q = a[keep, 0], b[keep, 0]
            solution = fit(p, q)
            self.points = None
            if solution:
                m, valid, rms = solution
                combined = np.vstack([m, [0, 0, 1]]) @ self.matrix
                x, y, _ = combined @ self.center
                if (
                    0 <= x < gray.shape[1]
                    and 0 <= y < gray.shape[0]
                    and 0.25 < np.linalg.det(combined) < 4
                    and np.linalg.norm((combined - self.matrix) @ self.center)
                    < max(gray.shape) * 0.2
                ):
                    self.points = q[valid, None, :]
                    self.matrix = combined
        self.last = gray
        if self.points is None or len(self.points) < max(5, self.initial * 0.18):
            self.points = None
            return dict(status="lost", confidence=0)
        return dict(
            status=status,
            confidence=round(1000 * len(self.points) / self.initial),
            matrix=np.rint(self.matrix[:2] * 1e6).astype(int).tolist(),
            center=np.rint((self.matrix @ self.center)[:2] * 1000).astype(int).tolist(),
            rms_milli=round(rms * 1000),
            features=len(self.points),
        )
