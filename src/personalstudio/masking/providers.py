"""One qualified DNN. No automatic model acquisition or pickled weights."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from personalstudio.core.errors import StudioError
from personalstudio.intelligence.models import AnalysisError
from personalstudio.intelligence.source import pinned

MODEL = Path("models/vision/human_segmentation_pphumanseg_2023mar.onnx")
SHA = "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24"
SIZE = 6163938
UPSTREAM = "https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg"
SOURCE = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/human_segmentation_pphumanseg/"
    + MODEL.name
)


def model(paths):
    with pinned(paths, MODEL, SHA, max_bytes=SIZE) as (fd, _):
        import os

        if os.fstat(fd).st_size != SIZE:
            raise ValueError("Model length mismatch")
        return os.pread(fd, SIZE, 0)


def capabilities(paths):
    reasons = []
    versions = {}
    for name in ["opencv-python-headless", "numpy", "av", "pillow"]:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            reasons.append("Install locked analysis group: " + name)
    valid = False
    try:
        model(paths)
        valid = True
    except (OSError, ValueError, StudioError):
        pass
    providers = {}
    for name, ops in {
        "pphumanseg-2023mar": ["person"],
        "opencv": [
            "grabcut",
            "propagate",
            "point",
            "region",
            "chroma",
            "polygon",
            "gray",
            "alpha",
            "refine",
            "stabilize",
        ],
    }.items():
        errors = reasons.copy()
        if "person" in ops and not valid:
            errors.append(
                "Missing or invalid model. Install the pinned file per docs/owner/manual.md"
            )
        providers[name] = dict(features=ops, available=not errors, reasons=errors)
    return dict(
        version=1,
        providers=providers,
        versions=versions,
        device="cpu",
        fallback="none",
        profiles=["draft", "balanced", "high", "assisted"],
        inputs=["PNG", "JPEG", "MP4", "MOV", "WebM", "Matroska"],
        budget=dict(frames=180, pixels=2073600, estimated_mib=640),
        model=dict(
            id="pphumanseg-2023mar",
            sha256=SHA,
            size=SIZE,
            path=str(MODEL),
            installed=valid,
            url=SOURCE,
            license=UPSTREAM.replace("/tree/", "/blob/") + "/LICENSE",
            input="1x3x192x192 RGB [-1,1]",
            qualified="opencv-python-headless 5.1.0.95 CPU",
        ),
    )


def load(data):
    import hashlib

    import cv2 as cv
    import numpy as np

    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA:
        raise AnalysisError("MODEL_INVALID", "Expected pinned PP-HumanSeg ONNX")
    net = cv.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
    net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    return net


def person(net, rgb):
    import cv2 as cv
    import numpy as np

    net.setInput(cv.dnn.blobFromImage(rgb, 1 / 127.5, (192, 192), (127.5,) * 3))
    out = net.forward()
    if (
        out.shape != (1, 2, 192, 192)
        or not np.isfinite(out).all()
        or out.min() < -0.001
        or out.max() > 1.001
        or np.max(abs(out.sum(axis=1) - 1)) > 0.005
    ):
        raise ValueError("Unexpected PP-HumanSeg probabilities")
    return cv.resize(np.rint(out[0, 1] * 255).astype("uint8"), rgb.shape[1::-1])
