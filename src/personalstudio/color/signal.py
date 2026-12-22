"""SDR encoded RGB is the grade interface. Linear light for exposure and alpha."""

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
WEIGHTS = np.array([[0.2126, 0.7152, 0.0722]], np.float32)


def luma(x):
    return cv.transform(x, WEIGHTS)


def transfer(x, decode=True, space="bt709"):
    x = np.maximum(x, 0)
    if space == "srgb":
        a, b, c, p = 0.055, 0.0031308, 12.92, 1 / 2.4
    else:
        a, b, c, p = 0.099, 0.018, 4.5, 0.45
    if decode:
        return np.where(x < b * c, x / c, ((x + a) / (1 + a)) ** (1 / p))
    return np.where(x < b, x * c, (1 + a) * x**p - a)


def rgba_over(background, layer, premultiplied=False):
    """Normalized sRGB straight or encoded-premultiplied RGBA over BT.709."""
    a = layer[..., 3:4]
    rgb = layer[..., :3]
    if premultiplied:
        rgb = np.divide(rgb, a, out=np.zeros_like(rgb), where=a > 0)
    result = transfer(transfer(rgb, space="srgb") * a + transfer(background) * (1 - a), False)
    return np.where(a == 0, background, result)


def interpret(tags, src):
    if src.camera != "sdr":
        raise ValueError("Review HDR, log or unidentified camera encoding")
    keys = ("primaries", "matrix", "transfer", "range")
    supported = [
        {"bt709"},
        {"bt709", "bt470bg", "smpte170m", "rgb"},
        {"bt709", "srgb"},
        {"full", "limited"},
    ]
    missing = []
    conflicts = []
    resolved = {}
    for k, values in zip(keys, supported, strict=True):
        value = tags.get(k)
        new = getattr(src.assume, k) if src.assume else value
        if value in (None, "unknown", "unspecified"):
            missing.append(k)
        elif value not in values:
            raise ValueError("Unsupported primaries, matrix or transfer")
        elif new != value:
            conflicts.append(k)
        resolved[k] = new
    if missing and not src.assume:
        raise ValueError("Missing color tags require a recorded interpretation")
    if conflicts and not src.assume.override:
        raise ValueError("Conflicting interpretation needs explicit override")
    if (resolved["matrix"] == "rgb") != (tags["format"] == "rgba") or (
        tags["format"] == "rgba" and resolved["range"] != "full"
    ):
        raise ValueError("RGB / YUV mismatch")
    return dict(
        **resolved,
        tags=tags,
        missing=missing,
        overridden=conflicts,
        reason=src.assume.reason if src.assume else None,
        status="override" if conflicts else "assumption" if missing else "metadata",
    )


def tags(s):
    c = s.codec_context

    def name(v, table):
        return table.get(v, "unsupported-" + str(v))

    if c.format.name not in ("yuv420p", "yuvj420p"):
        raise ValueError("Only progressive eight-bit planar 4:2:0")
    return dict(
        format=c.format.name,
        bits=8,
        chroma="420",
        alpha="none",
        primaries=name(c.color_primaries, {1: "bt709", 2: "unknown"}),
        matrix=name(c.colorspace, {1: "bt709", 2: "unknown", 5: "bt470bg", 6: "smpte170m"}),
        transfer=name(c.color_trc, {1: "bt709", 2: "unknown", 13: "srgb"}),
        range=name(c.color_range, {0: "unknown", 1: "limited", 2: "full"}),
    )


def matrix(standard="bt709"):
    r, b = (0.2126, 0.0722) if standard == "bt709" else (0.299, 0.114)
    g = 1 - r - b
    return np.array(
        [
            [r, g, b],
            [-r / (2 - 2 * b), -g / (2 - 2 * b), 0.5],
            [0.5, -g / (2 - 2 * r), -b / (2 - 2 * r)],
        ],
        np.float32,
    )


def conversion(info):
    scale = np.array([219, 224, 224] if info["range"] == "limited" else [255] * 3, np.float32)
    shift = np.array([16 if info["range"] == "limited" else 0, 128, 128], np.float32)
    return matrix(info["matrix"]) * scale[:, None], shift


def from_yuv(yuv, info):
    mat, off = conversion(info)
    inv = np.linalg.inv(mat)
    return cv.transform(yuv.astype(np.float32), np.column_stack([inv, -inv @ off]))


def to_yuv(x, info):
    mat, off = conversion(info)
    return cv.transform(x, np.column_stack([mat, off]))


OUTPUT = dict(matrix="bt709", range="limited")


def decode(f, info):
    if f.interlaced_frame or f.rotation:
        raise ValueError("Unsupported field or rotation")
    planes = []
    for plane in f.planes:
        v = np.frombuffer(plane, "u1").reshape(plane.height, plane.line_size)[:, : plane.width]
        if plane.width != f.width:
            v = cv.resize(v.astype(np.float32), (f.width, f.height), interpolation=cv.INTER_LINEAR)
        planes.append(v.astype(np.float32, copy=False))
    raw = from_yuv(cv.merge(planes), info)
    outside = float(((raw < -0.00001) | (raw > 1.00001)).mean())
    x = np.clip(raw, 0, 1)
    if info["transfer"] == "srgb":
        x = transfer(transfer(x, space="srgb"), False)
    return x, outside


def encode(x):
    import av

    h, w = x.shape[:2]
    y, u, v = cv.split(to_yuv(x, OUTPUT))
    buf = np.empty((h + h // 2, w), np.uint8)
    buf[:h] = np.rint(np.clip(y, 16, 235))
    uv = buf[h:].reshape(2, h // 2, w // 2)
    for i, plane in enumerate([u, v]):
        uv[i] = np.rint(
            np.clip(cv.resize(plane, (w // 2, h // 2), interpolation=cv.INTER_AREA), 16, 240)
        )
    return av.VideoFrame.from_ndarray(buf, format="yuv420p")


def lab(x):
    """CIE 1976 Lab, 2 degree D65, BT.709 primaries, no chromatic adaptation."""
    m = np.array(
        [
            [0.4123908, 0.35758434, 0.18048079],
            [0.212639, 0.71516868, 0.07219232],
            [0.01933082, 0.11919478, 0.95053215],
        ]
    )
    t = transfer(np.asarray(x, dtype=float)) @ m.T / m.sum(axis=1)
    d = 6 / 29
    a, b, c = np.moveaxis(np.where(t > d**3, np.cbrt(t), t / (3 * d * d) + 4 / 29), -1, 0)
    return np.stack([116 * b - 16, 500 * (a - b), 200 * (b - c)], axis=-1)
