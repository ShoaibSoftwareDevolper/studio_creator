"""Bounded adapter for a renderer straight sRGB overlay and a BT.709 plate."""

import numpy as np

from personalstudio.color.engine import render
from personalstudio.color.signal import rgba_over


def composite(plate, overlay, grade, frame, *, load=None, table=None):
    """Grade the footage, then composite the graphics/compositing RGBA8 output in linear light."""
    if (
        overlay.mode != "RGBA"
        or plate.ndim != 3
        or plate.shape[2] != 3
        or overlay.size != plate.shape[:2][::-1]
        or plate.dtype != np.float32
        or plate.size > 2073600 * 3
        or not np.isfinite(plate).all()
        or np.min(plate) < 0
        or np.max(plate) > 1
    ):
        raise ValueError("Expected registered SDR plate and straight RGBA layer")
    rgba = np.asarray(overlay, dtype=np.float32) / 255
    if grade.protect_graphics:
        y, masks, lost, cost = render(plate, grade, frame, table, load)
        return rgba_over(y, rgba), masks, lost, cost
    return render(rgba_over(plate, rgba), grade, frame, table, load)
