"""Bounded measurements, D65 RGB descriptors and advisory shot-level matching."""

import cv2 as cv
import numpy as np

from .models import Primary
from .signal import luma, transfer


def sample(x, patch):
    if patch is None:
        return x
    h, w = x.shape[:2]
    a, b, u, v = patch
    crop = x[int(b * h) : int(np.ceil(v * h)), int(a * w) : int(np.ceil(u * w))]
    if crop.size < 3:
        raise ValueError("Empty patch")
    return crop


def profile(x, patch=None):
    x = sample(x, patch)
    y = luma(x)
    rgb = x.reshape(-1, 3)
    spread = np.ptp(x, axis=2)
    neutral = (spread < 0.08) & (y > 0.13) & (y < 0.85)
    if patch is not None:
        neutral = (y > 0.05) & (y < 0.94)

    def center(mask):
        return np.median(x[mask], axis=0).tolist() if mask.any() else None

    bins, counts = np.unique((np.minimum(rgb * 8, 7).astype(int) @ [64, 8, 1]), return_counts=True)
    palette = []
    for k in counts.argsort()[-5:][::-1]:
        code = bins[k]
        palette.append(
            dict(
                rgb=[(int(j) + 0.5) / 8 for j in (code // 64, code // 8 % 8, code % 8)],
                fraction=float(counts[k] / len(rgb)),
            )
        )
    lo, mid, hi = np.percentile(y, [5, 50, 95]).tolist()
    return dict(
        p05=lo,
        median=mid,
        p95=hi,
        contrast=hi - lo,
        mean=float(y.mean()),
        black=float((y <= 0.004).mean()),
        white=float((y >= 0.996).mean()),
        low_rgb=(rgb <= 0.004).mean(0).tolist(),
        high_rgb=(rgb >= 0.996).mean(0).tolist(),
        shadow=center(y < 0.25),
        midtone=center((y >= 0.25) & (y < 0.75)),
        highlight=center(y >= 0.75),
        zones=np.histogram(y, bins=[-1, 0.25, 0.75, 2])[0].tolist(),
        neutral=center(neutral),
        neutral_fraction=float(neutral.mean()),
        patch=patch,
        mean_rgb=rgb.mean(0, dtype=float).tolist(),
        saturation=float(spread.mean()),
        sat_percentiles=np.percentile(spread, [10, 50, 90]).tolist(),
        palette=palette,
        local_contrast=float(np.mean(abs(y - cv.GaussianBlur(y, (0, 0), 3)))),
        histograms=[
            np.histogram(channel, bins=64, range=(0, 1))[0].tolist()
            for channel in (y, *cv.split(x))
        ],
    )


def balance(p):
    if not p["neutral"] or p["neutral_fraction"] < 0.03:
        return [0.0, 0.0, 0.0]
    light = transfer(np.array(p["neutral"]))
    logs = np.log2(np.maximum(light, 0.001))
    cap = 0.65 if p["patch"] else 0.11
    return np.clip(logs.mean() - logs, -cap, cap).tolist()


def propose(p, intent="normal"):
    uncertain = (
        intent != "normal"
        or p["median"] < 0.18
        or p["median"] > 0.8
        or p["saturation"] > 0.36
        or p["saturation"] < 0.012
    )
    reasons = []
    if uncertain:
        reasons.append("Intentional or extreme lighting possible. Leave neutral and review.")
    if p["neutral"] is None or p["neutral_fraction"] < 0.03:
        reasons.append("No credible neutral support")
    if p["black"] > 0.02 or p["white"] > 0.02:
        reasons.append("Inspect lost detail. No reconstruction.")
    control = (
        Primary()
        if uncertain
        else Primary(
            exposure=float(np.clip((0.44 - p["median"]) * 0.85, -0.19, 0.19)),
            contrast=1 + float(np.clip((0.63 - p["contrast"]) * 0.18, -0.06, 0.06)),
            balance=balance(p),
            black=float(np.clip((0.04 - p["p05"]) * 0.45, -0.055, 0.035)),
            white=float(np.clip((0.94 - p["p95"]) * 0.28, -0.05, 0.04)),
            midtones=float(np.clip((0.45 - p["median"]) * 0.1, -0.04, 0.04)),
            shadows=0.04 if p["p05"] < 0.04 else 0,
            roll=0.28 if p["p95"] > 0.93 else 0,
            saturation=1 + float(np.clip((0.13 - p["saturation"]) * 0.25, -0.05, 0.035)),
        )
    )
    return dict(primary=control.model_dump(), warnings=reasons, approval=False)


def match(source, refs, weights, *, related=False, creative=False):
    if (
        not 1 <= len(refs) <= 8
        or len(refs) != len(weights)
        or min(weights) < 0
        or not np.isfinite(weights).all()
        or sum(weights) <= 0
    ):
        raise ValueError("Select references and weights")

    def target(k):
        return float(np.average([p[k] for p in refs], weights=weights))

    strength = 1 if related else 0.65 if creative else 0.28
    floor = 0.02
    stops = np.log2(max(floor, transfer(target("median"))) / max(floor, transfer(source["median"])))
    correction = np.array(balance(source)) - np.average(
        [balance(p) for p in refs], axis=0, weights=weights
    )
    ratio = target("saturation") / max(0.025, source["saturation"])
    if source["saturation"] < 0.025:
        ratio = 1
    light = 2 ** (float(stops) * 0.45)
    contrast = target("contrast") / max(0.06, source["contrast"] * light)
    return Primary(
        exposure=float(np.clip(stops, -0.7, 0.7) * strength),
        balance=(np.clip(correction, -0.35, 0.35) * strength).tolist(),
        saturation=1 + float(np.clip(ratio / light - 1, -0.2, 0.2) * strength),
        contrast=1 + float(np.clip(contrast - 1, -0.14, 0.14) * strength),
    )


def track(doc, *, start=0, count=None):
    from .models import Keyframe

    w, h = doc["dimensions"]
    keys = []
    for i, row in enumerate(doc["rows"][start : None if count is None else start + count]):
        t = row.get("track")
        ok = bool(t and t["status"] in ("anchor", "tracked", "corrected") and t.get("center"))
        x, y = t["center"] if ok else (-1, -1)
        ok = ok and 0 <= x <= w * 1000 and 0 <= y <= h * 1000
        scale = np.hypot(*t["matrix"][0][:2]) / 1e6 if ok else 1.0
        keys.append(
            Keyframe(
                at=i,
                center=[x / w / 1000, y / h / 1000] if ok else [0.5, 0.5],
                scale=float(np.clip(scale, 0.2, 4)),
                confidence=t["confidence"] / 1000 if ok else 0,
                lost=not ok,
            )
        )
    if not keys:
        raise ValueError("Empty motion evidence")
    return keys
