"""Signal plots in normalized encoded BT.709, independent of display calibration."""

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .engine import evaluate
from .signal import luma, transfer

INK = "#101823"
PAPER = "#e5edf5"
MINT = "#80e3c0"
COLORS = ["#fc836d", "#73e4b5", "#79baff"]


def title(d, x, y, v, size=16, color=PAPER):
    d.text(
        (x, y),
        v,
        font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size),
        fill=color,
    )


def picture(x):
    return Image.fromarray(
        np.rint(np.clip(transfer(transfer(x), False, "srgb"), 0, 1) * 255).astype(np.uint8)
    )


def density(x, y, w, h, color):
    a = np.clip(np.rint(x * (w - 1)), 0, w - 1).astype(int)
    b = np.clip(np.rint((1 - y) * (h - 1)), 0, h - 1).astype(int)
    counts = np.bincount((a + w * b).ravel(), minlength=w * h).reshape(h, w)
    z = np.clip(np.log1p(counts) / np.log(1 + max(4, np.percentile(counts, 99.8))), 0, 1)
    return Image.fromarray((np.array([15, 24, 36]) + z[..., None] * color).astype(np.uint8))


def plots(before, after):
    canvas = Image.new("RGB", (1360, 1070), INK)
    d = ImageDraw.Draw(canvas)
    title(d, 28, 20, "Signal review    /    SDR 709", 26)
    title(d, 865, 30, "Encoded RGB     •     Y′  0–100     •     D65", 17, MINT)
    for col, x in enumerate([before, after]):
        left = 54 + col * 676
        w = 592
        h = 160
        y = luma(x)
        title(d, left, 74, "01     SOURCE" if not col else "02     GRADE", 18, MINT)
        axis = np.broadcast_to(np.linspace(0, 1, x.shape[1]), y.shape)
        for pos, label in [
            (142, "Luma waveform     /     horizontal position"),
            (363, "RGB parade     /     R                         G                         B"),
        ]:
            title(d, left, pos - 27, label)
            if pos == 142:
                canvas.paste(density(axis, y, w, h, [95, 202, 175]), (left, pos))
            else:
                for k, c in enumerate([[235, 90, 73], [91, 220, 151], [82, 145, 218]]):
                    canvas.paste(density(axis, x[:, :, k], 196, h, c), (left + k * 198, pos))
            for v in range(0, 101, 25):
                j = pos + h - 1 - int((h - 1) * v / 100)
                title(d, left - 34, j - 8, str(v), 12)
                for m in range(left, left + w, 10):
                    d.point((m, j), fill="#9aadbd")
        title(d, left, 553, "Vectorscope    /    Cb, Cr")
        title(d, left + 298, 553, "Histogram    /    log counts")
        a, b, c = cv.split(x)
        u = 0.5 + (c - y) / 1.8556
        v = 0.5 + (a - y) / 1.5748
        canvas.paste(density(u, v, 238, 238, [155, 220, 196]), (left, 587))
        d.ellipse((left, 587, left + 237, 824), outline="#43596c")
        d.line((left, 706, left + 237, 706), fill="#43596c")
        d.line((left + 119, 587, left + 119, 824), fill="#43596c")
        for name, r, g, blue in [
            ("R", 1, 0, 0),
            ("G", 0, 1, 0),
            ("B", 0, 0, 1),
            ("C", 0, 1, 1),
            ("M", 1, 0, 1),
            ("Y", 1, 1, 0),
        ]:
            yy = 0.2126 * r + 0.7152 * g + 0.0722 * blue
            title(
                d, left + 114 + 178 * (blue - yy) / 1.8556, 698 - 178 * (r - yy) / 1.5748, name, 12
            )
        for i, ch in enumerate([a, b, c, y]):
            hist = np.log1p(np.histogram(ch, 128, (0, 1))[0])
            d.line(
                [
                    (left + 298 + j * 2.26, 805 - vv * 216 / np.log1p(ch.size))
                    for j, vv in enumerate(hist)
                ],
                fill=(COLORS + [PAPER])[i],
                width=2,
            )
        title(d, left + 298, 809, "0                  channel value                  1", 13)
        title(d, left, 852, "False color  /  10, 35, 65, 90%")
        title(d, left + 300, 852, "Clipping    /    black or white")
        bands = np.array(
            [[37, 55, 127], [70, 151, 180], [102, 178, 143], [238, 170, 76], [233, 82, 66]],
            np.uint8,
        )
        false = bands[np.digitize(y, [0.10, 0.35, 0.65, 0.90])]
        overlay = np.repeat((y[:, :, None] * 165).astype("u1"), 3, axis=-1)
        overlay[y <= 0.004] = [65, 113, 243]
        overlay[y >= 0.996] = [255, 78, 64]
        for i, z in enumerate((false, overlay)):
            pic = Image.fromarray(z)
            pic.thumbnail((286, 155))
            canvas.paste(pic, (left + i * 300, 881))
    title(
        d,
        54,
        1043,
        "Blue = low     •     Red = high     /     Clipping marks Y′ ≤ 0.004 or ≥ 0.996     /     inspect per-channel clipping in report.json",
        14,
    )
    canvas.save("scopes.png")


def plot_curves(c):
    im = Image.new("RGB", (900, 660), INK)
    d = ImageDraw.Draw(im)
    for i, (k, line) in enumerate(c.model_dump().items()):
        x = 22 + i % 3 * 294
        y = 12 + i // 3 * 217
        title(d, x, y, k.replace("_", " ").title())
        d.rectangle((x, y + 32, x + 262, y + 200), outline="#506075")
        t = np.linspace(0, 1, 263)
        z = (
            evaluate(line, t, k.startswith("hue"))
            if line
            else np.full_like(t, 0.5)
            if "_" in k
            else t
        )
        d.line([(x + j, y + 200 - v * 168) for j, v in enumerate(z)], fill=MINT, width=2)
        for a, b in line:
            u, v = x + 262 * a, y + 200 - b * 168
            d.ellipse((u - 3, v - 3, u + 3, v + 3), fill=PAPER)
    im.save("curves.png")


def compare(x, y):
    a, b = picture(x), picture(y)
    a.save("source.png")
    b.save("grade.png")
    mid = a.width // 2
    split = a.copy()
    split.paste(b.crop((mid, 0, b.width, b.height)), (mid, 0))
    split.save("split.png")
    plots(x, y)
