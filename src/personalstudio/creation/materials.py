"""Seeded multiscale surface simulations in display colors, in bounded scanline strips."""

import math

import cv2
import numpy as np


def rgb(value):
    return np.array(list(bytes.fromhex(value[1:])), np.float32)


def octave(w, h, step, rng):
    grid = rng.standard_normal((max(2, round(h / step)), max(2, round(w / step))), dtype=np.float32)
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)


def material(layer, w, h, rng, focal, quiet):
    base, tint = rgb(layer.color), rgb(layer.light)
    out = np.empty((h, w, 4), np.uint8)
    coarse = octave(w, h, max(8, w / 8), rng)
    medium = octave(w, h, max(3, w / 60), rng)
    detail = octave(w, h, max(1.2, w / 380), rng)
    a = math.radians(layer.direction)
    cs, sn = math.cos(a), math.sin(a)
    for j in range(0, h, 128):
        end = min(h, j + 128)
        y, x = np.ogrid[j:end, 0:w]
        x, y = x.astype("float32") / w, y.astype("float32") / h
        u = (x - 0.5) * cs + (y - 0.5) * sn
        d = ((x - focal[0]) * 1.45) ** 2 + ((y - focal[1]) * 0.98) ** 2
        attenuation = 1
        if quiet:
            qx, qy, qw, qh = quiet
            dx = np.maximum(0, abs(x - (qx + qw / 2)) - qw / 2)
            dy = np.maximum(0, abs(y - (qy + qh / 2)) - qh / 2)
            attenuation = 1 - 0.84 * np.exp(-65 * (dx**2 + dy**2))
        cloud, marble, fiber = (k[j:end] for k in (coarse, medium, detail))
        dust = rng.standard_normal(cloud.shape, dtype=np.float32)
        if layer.op == "paper":
            worn = (np.abs(fiber - 0.7 * marble) > 0.98).astype(np.float32)
            grain = (
                cloud * 3
                + marble * 2
                + fiber * 4
                + dust * 7
                + np.minimum(0, dust + 1.3) * worn * 17
            ) * (0.3 + layer.roughness)
            falloff = 0.14 * (1 - d) + np.maximum(0, cloud - 0.2) * 0.018
            coverage = 1
        elif layer.op == "metal":
            grain = (
                np.repeat(rng.standard_normal((end - j, 1), dtype=np.float32), w, axis=1) * 8
                + cv2.blur(dust, (19, 1)) * 28
                + dust * 3
            )
            falloff = (
                0.18
                + 0.6 * np.exp(-(((u + 0.22) * 6) ** 2))
                + 0.78 * np.exp(-(((u - 0.25) * 15) ** 2))
                + 0.26 * np.cos(u * 14)
            )
            coverage = 1
        elif layer.op == "spot":
            falloff = np.ones_like(d)
            grain = dust
            coverage = np.exp(-d * (5 + 60 * layer.roughness))
        else:
            grain = cloud * 2 + marble * 0.9 + dust * 2.8
            falloff = (np.exp(-d * 4) * 0.7 + 0.42 * np.exp(-(((u - 0.23) * 6) ** 2) - d * 2)) * (
                0.94 + 0.06 * cloud
            )
            coverage = 1
        tone = np.clip(falloff * layer.intensity * attenuation, 0, 1)
        for k in range(3):
            out[j:end, :, k] = np.clip(
                base[k] + (tint[k] - base[k]) * tone + grain * layer.intensity * attenuation, 0, 255
            )
        out[j:end, :, 3] = np.rint(coverage * 255)
    if layer.op == "paper":
        # Hairline fibres and isolated pits are sparse rather than periodic.
        for _ in range(int(w * h * layer.density / 22000)):
            x, y = int(rng.integers(w)), int(rng.integers(h))
            angle = a + float(rng.normal(0, 1.1))
            length = int(rng.exponential(3) + 1)
            color = tuple(
                map(
                    int,
                    np.clip(
                        out[y, x, :3].astype(float) + rng.normal(0, 23) * layer.roughness, 0, 255
                    ),
                )
            ) + (255,)
            cv2.line(
                out,
                (x, y),
                (x + round(length * math.cos(angle)), y + round(length * math.sin(angle))),
                color,
                1,
                cv2.LINE_AA,
            )
    return out
