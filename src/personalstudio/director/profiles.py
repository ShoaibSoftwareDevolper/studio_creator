"""Render from source on the brief's exact clock. No silent quality fallback."""

from fractions import Fraction
from pathlib import Path
from typing import Literal

from pydantic import Field

from personalstudio.editorial.speech import Strict, check
from personalstudio.media.probe import probe_media

SIZES = {
    "16:9": [(640, 360), (1280, 720), (1920, 1080)],
    "9:16": [(360, 640), (720, 1280), (1080, 1920)],
    "1:1": [(480, 480), (720, 720), (1080, 1080)],
    "4:5": [(400, 500), (720, 900), (1080, 1350)],
}


class Output(Strict):
    quality: Literal["draft", "preview", "high", "original", "custom"] = "draft"
    width: int | None = Field(None, ge=240, le=1920)
    height: int | None = Field(None, ge=240, le=1920)
    framing: Literal["smart", "fit", "fill", "background"] = "smart"
    crf: int | None = Field(None, ge=12, le=23)
    video: Literal["h264"] = "h264"
    pixel_format: Literal["yuv420p"] = "yuv420p"
    audio: Literal["aac"] = "aac"
    sample_rate: Literal[48000] = 48000

    def resolve(self, b, original=None):
        name = self.quality
        if name == "custom":
            check(self.width and self.height, "Supply both custom dimensions")
            w, h = self.width, self.height
        else:
            check(self.width is None and self.height is None, "Use custom for explicit dimensions")
            if name == "original":
                check(original, "Original requires one registered, upright video")
                w, h = original
            else:
                w, h = SIZES[b.aspect][["draft", "preview", "high"].index(name)]
        check(
            240 <= min(w, h)
            and max(w, h) <= 1920
            and not (w % 2 or h % 2)
            and w * h <= 2073600
            and Fraction(w, h) == Fraction(b.aspect.replace(":", "/")),
            "Match the brief aspect with even dimensions up to 1080p",
        )
        plates = any(s.layout not in ("insert", "footage") for s in b.scenes)
        scale = {360: "draft", 720: "review", 1080: "final"}.get(min(w, h))
        if plates and not scale:
            check(b.kind == "dialogue", "Motion plates require a standard resolution")
            scale = "review" if h <= 720 else "final"
        return dict(
            size=[w, h],
            framing=self.framing,
            crf=self.crf or (13 if name == "high" else 16 if name == "preview" else 18),
            quality=name,
            plate=scale,
            fps=b.fps,
            aspect=b.aspect,
            sample_rate=self.sample_rate,
            video=self.video,
            pixel_format=self.pixel_format,
            audio=self.audio,
        )


def resolve(d, output):
    original = None
    if output.quality == "original" and d.b.raw:
        m = probe_media(
            Path(d.p.path) / "Raw" / d.b.raw, workspace=d.lib.paths, runner=d.lib.runner
        )
        check(
            len(m.video_streams) == 1
            and not m.video_streams[0].rotation_degrees
            and m.content_sha256 == d.files["Raw/" + d.b.raw],
            "Original requires a single upright source",
        )
        v = m.video_streams[0]
        original = (v.width, v.height)
    return output.resolve(d.b, original)
