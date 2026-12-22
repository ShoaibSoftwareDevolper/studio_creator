"""Read only verified private copies. Run inside the supervised media worker."""

import json
import wave
from fractions import Fraction
from pathlib import Path

import av

from personalstudio.color.signal import tags
from personalstudio.color.verify import audio
from personalstudio.editorial.speech import check


def inspect(spec):
    n = spec["samples"]
    frames = spec["frames"]
    fps = Fraction(spec["output"]["fps"])
    check(abs(Fraction(frames * 48000, 1) / fps - n) <= 1, "Picture and dialogue clocks disagree")
    result = {}
    with wave.open("Voice.wav", "rb") as f:
        check(
            (f.getnchannels(), f.getframerate(), f.getsampwidth(), f.getnframes(), f.getcomptype())
            == (1, 48000, 2, n, "NONE"),
            "Expected mono PCM16",
        )
        count = 0
        while block := f.readframes(32768):
            count += len(block)
        check(count == n * 2, "Truncated dialogue")
        result["Voice.wav"] = dict(samples=n, rate=48000, channels=1)
    for name, layout in [("Simple-Cuts.mp4", "mono"), ("Final-Edit.mp4", "stereo")]:
        sound = audio(name)
        check(sound["duration"] == n, "Audio duration mismatch")
        with av.open(name, options={"format_whitelist": "mov"}) as movie:
            check(
                len(movie.streams) == 2
                and len(movie.streams.video) == len(movie.streams.audio) == 1,
                "Incorrect streams",
            )
            s = movie.streams.video[0]
            s.thread_count = 2
            meta = tags(s)
            check(movie.streams.audio[0].layout.name == layout, "Wrong channel layout")
            check(
                s.codec_context.name == "h264"
                and meta["format"] == "yuv420p"
                and [s.width, s.height] == spec["output"]["size"]
                and s.sample_aspect_ratio in (None, 0, 1)
                and s.duration * s.time_base == frames / fps,
                "Wrong video projection",
            )
            check(
                [meta[k] for k in ("matrix", "primaries", "transfer", "range")]
                == ["bt709"] * 3 + ["limited"],
                "SDR tags changed",
            )
            count = 0
            for f in movie.decode(s):
                check(
                    f.pts * f.time_base == count / fps and not f.is_corrupt,
                    "Corrupt frame or timing gap",
                )
                count += 1
            check(count == frames, "Incomplete video")
            result[name] = dict(frames=count, tags=meta, layout=layout, audio=sound)
    return result


if __name__ == "__main__":
    Path("inspection.json").write_text(
        json.dumps(inspect(json.loads(Path("package.json").read_bytes())))
    )
