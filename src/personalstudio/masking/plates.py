"""Render only verified planes copied into private job scratch."""

import numpy as np
from PIL import Image


def combine(rgb, alpha, spill, key):
    if spill:
        from .vision import despill

        rgb = Image.fromarray(despill(np.asarray(rgb), key, spill))
    result = rgb.convert("RGBA")
    result.putalpha(alpha)
    result.paste((0, 0, 0, 0), mask=alpha.point(lambda x: 255 if x == 0 else 0))
    return result


def frame(data, i):
    channel = data["channel"]
    hashes = data["frames"][i]

    def load(k):
        with Image.open("plates/" + hashes[k] + ".png", formats=["PNG"]) as im:
            if im.width * im.height > 2073600:
                raise ValueError("Frame budget")
            return im.copy()

    if channel in ("rgb", "mask", "raw"):
        return load(channel).convert("RGBA")
    return combine(
        load("rgb"),
        load("raw" if channel == "initial" else "mask"),
        data["spill"] if channel == "cutout" else 0,
        data["key"],
    )
