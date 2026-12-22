"""Supervised optional analysis worker. Inputs are inherited pinned descriptors only."""

import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
import wave
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scenedetect import FrameTimecode
from scenedetect.detectors import AdaptiveDetector, ContentDetector, ThresholdDetector

from .clock import frame_record, validate_clock
from .metrics import image_metrics, motion_metrics
from .models import AnalysisError, Recipe, fraction, rational

cv2.setNumThreads(1)
cv2.setRNGSeed(0)


def exact(value):
    return Fraction(value.numerator, value.denominator) if value is not None else None


def save(name, data):
    with open(name, "x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def versions():
    return {
        x: importlib.metadata.version(x)
        for x in ["av", "numpy", "pillow", "opencv-python-headless", "scenedetect"]
    }


def container(fd):
    os.lseek(fd, 0, os.SEEK_SET)
    return av.open(
        os.fdopen(os.dup(fd), "rb"),
        mode="r",
        options={
            "protocol_whitelist": "file",
            "format_whitelist": "mov,matroska,webm,wav,mp3,flac,ogg,aac",
            "enable_drefs": "0",
            "use_absolute_path": "0",
        },
    )


def stream_at(c, index, kind):
    streams = [s for s in c.streams if s.type == kind and (index is None or s.index == index)]
    if not streams:
        raise AnalysisError("SOURCE_STREAM_UNAVAILABLE", "Selected stream is unavailable")
    s = streams[0]
    s.codec_context.thread_count = 2
    if kind == "video" and (s.width * s.height > 33_177_600 or not s.width or not s.height):
        raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Unsupported source dimensions")
    return s


def oriented(frame, width, rotation, sar):
    # Convert once at reduced resolution; preserve pixel aspect before quarter-turn rotation.
    if rotation % 90:
        raise AnalysisError(
            "FRAME_DECODE_FAILED", "Only quarter-turn display matrices are qualified"
        )
    aspect = Fraction(frame.width, frame.height) * (sar or 1)
    w = min(width, frame.width)
    h = max(1, round(w / float(aspect)))
    if h > 4096:
        raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Extreme display aspect ratio")
    rgb = frame.reformat(width=w, height=h, format="rgb24").to_ndarray()
    return np.ascontiguousarray(np.rot90(rgb, round(rotation / 90) % 4))


def scan(fd, request):
    recipe = Recipe.model_validate(request["recipe"])
    rows = []
    measures = []
    motions = []
    candidates = []
    detector_seconds = motion_seconds = 0.0
    content_scores = {}
    rotation = request.get("rotation", 0)
    previous = None
    prevrow = None
    origin = None
    last = None
    limit_reason = None
    content = ContentDetector(threshold=recipe.threshold, min_scene_len=1)
    adaptive = AdaptiveDetector(
        adaptive_threshold=3, min_scene_len=1, min_content_val=recipe.threshold / 2
    )
    fade = ThresholdDetector(threshold=12, min_scene_len=1)
    detectors = [("content", content), ("adaptive", adaptive), ("threshold_fade", fade)]
    with container(fd) as c:
        s = stream_at(c, recipe.video_stream, "video")
        sar = exact(s.sample_aspect_ratio)
        raster = [s.codec_context.width, s.codec_context.height]
        display = [round(raster[0] * (sar or 1)), raster[1]]
        if rotation % 180:
            display.reverse()
        with open("timing-index.jsonl", "x") as index:
            for n, frame in enumerate(c.decode(s)):
                if n >= recipe.max_frames:
                    limit_reason = "frame_limit"
                    break
                if frame.pts is None:
                    raise AnalysisError("FRAME_TIMESTAMP_UNAVAILABLE", "Missing decoded PTS")
                raw = frame.pts * exact(frame.time_base)
                if origin is None:
                    origin = raw
                row = frame_record(
                    n,
                    frame.pts,
                    exact(frame.time_base),
                    origin,
                    getattr(frame, "duration", None),
                    frame.dts,
                )
                if last is not None and raw <= last:
                    raise AnalysisError(
                        "UNSUPPORTED_MEDIA_TIMING", "Duplicate/decreasing decoded PTS"
                    )
                last = raw
                t = raw - origin
                end = (
                    recipe.end.fraction
                    if recipe.end
                    else recipe.start.fraction + recipe.max_seconds
                )
                if t >= end:
                    limit_reason = "requested_end" if recipe.end else "duration_limit"
                    break
                if t < recipe.start.fraction:
                    continue
                rgb = oriented(frame, recipe.analysis_width, rotation, sar)
                row["fingerprint"] = (
                    cv2.resize(rgb, (8, 8), interpolation=cv2.INTER_AREA).flatten().tolist()
                )
                row["display_dimensions"] = [rgb.shape[1], rgb.shape[0]]
                index.write(json.dumps(row, separators=(",", ":")) + "\n")
                rows.append(row)
                metric = image_metrics(rgb)
                metric["index"] = n
                metric["time"] = row["time"]
                measures.append(metric)
                local = len(rows) - 1
                tick = time.perf_counter()
                for name, detector in detectors:
                    cuts = detector.process_frame(
                        FrameTimecode(local, fps=Fraction(24)), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    )
                    if name == "content":
                        content_scores[local] = getattr(content, "_frame_score", None)
                    for cut in cuts:
                        cut = cut.get_frames()
                        if 0 <= cut < len(rows):
                            cr = rows[cut]
                            candidates.append(
                                {
                                    "index": cr["index"],
                                    "time": cr["time"],
                                    "detector": name,
                                    "score": content_scores.get(cut) if name == "content" else None,
                                    "kind": "possible_fade"
                                    if name == "threshold_fade"
                                    else "possible_cut",
                                    "status": "CANDIDATE",
                                    "uncertainty": "flash, movement, dissolve or compression can trigger",
                                }
                            )
                detector_seconds += time.perf_counter() - tick
                cut_now = any(x["index"] == n for x in candidates)
                if (
                    previous is not None
                    and recipe.motion != "none"
                    and recipe.profile != "quick"
                    and not cut_now
                ):
                    tick = time.perf_counter()
                    m = motion_metrics(
                        previous, rgb, float(t - fraction(prevrow["time"])), recipe.motion
                    )
                    motion_seconds += time.perf_counter() - tick
                    motions.append({"from": prevrow["index"], "to": n, "time": row["time"], **m})
                previous = rgb
                prevrow = row
        clock = validate_clock(rows)
        # Exact-time minimum separation avoids nominal-FPS assumptions for VFR.
        # Keep the strongest content evidence in each exact-time neighborhood.
        # Fade candidates remain separate; they are not automatically editorial cuts.
        filtered = []
        cuts = [c for c in candidates if c["kind"] == "possible_cut"]
        for cut in sorted(cuts, key=lambda c: (-(c["score"] or 0), c["index"])):
            if not any(
                abs(fraction(cut["time"]) - fraction(other["time"]))
                < Fraction(str(recipe.min_shot_seconds))
                or cut["index"] == other["index"]
                for other in filtered
            ):
                filtered.append(cut)
        filtered.sort(key=lambda c: fraction(c["time"]))
        boundaries = [fraction(rows[0]["time"])] + [
            fraction(x["time"]) for x in filtered if x["index"] != rows[0]["index"]
        ]
        end_time = fraction(clock["end"]) if clock["end"] else fraction(rows[-1]["time"])
        boundaries.append(end_time)
        durations = [b - a for a, b in zip(boundaries, boundaries[1:]) if b > a]
        floats = sorted(float(x) for x in durations)
        pacing = {
            "candidate_shots": len(durations),
            "duration_distribution": [rational(x) for x in durations],
            "mean_seconds": sum(floats) / len(floats) if floats else None,
            "median_seconds": float(np.median(floats)) if floats else None,
            "min_seconds": min(floats) if floats else None,
            "max_seconds": max(floats) if floats else None,
            "cuts_per_second": len(filtered) / float(end_time - boundaries[0])
            if end_time > boundaries[0]
            else None,
            "rapid_clusters": [i for i, x in enumerate(durations) if x < Fraction(1, 2)],
            "stable_sections": [i for i, x in enumerate(durations) if x >= 3],
            "end_duration_known": clock["end"] is not None,
        }
        span = end_time - boundaries[0]
        pacing["thirds"] = [
            {
                "section": name,
                "candidate_cuts": sum(
                    boundaries[0] + span * i / 3
                    <= fraction(x["time"])
                    < boundaries[0] + span * (i + 1) / 3
                    for x in filtered
                ),
            }
            for i, name in enumerate(["opening", "middle", "ending"])
        ]
        save(
            "shots.json",
            {
                "candidates": filtered,
                "all_detector_candidates": candidates,
                "fade_candidates": [c for c in candidates if c["kind"] == "possible_fade"],
                "pacing": pacing,
                "detectors": {
                    "scenedetect": versions()["scenedetect"],
                    "threshold": recipe.threshold,
                },
                "review_overrides": [],
            },
        )
        cut_indices = {c["index"] for c in candidates}
        motions = [m for m in motions if not any(m["from"] < cut <= m["to"] for cut in cut_indices)]
        save(
            "motion.json",
            {"pairs": motions, "excluded_candidate_cuts": True, "original_keyframes": "UNKNOWN"},
        )
        save(
            "color.json",
            {
                "frames": measures,
                "representation": "decoder RGB8; encoded luma proxy, not calibrated or linear",
                "palette_weighting": "per-frame palettes; black transitions not pooled",
                "semantic_saliency": False,
            },
        )
        palette = Image.new("RGB", (720, 48 + min(8, len(measures)) * 64), "#141b23")
        pd = ImageDraw.Draw(palette)
        font = ImageFont.load_default(size=15)
        pd.text(
            (12, 12),
            "Measured RGB8 palettes | source times | color calibration unknown",
            font=font,
            fill="white",
        )
        for j, idx in enumerate(
            np.linspace(0, len(measures) - 1, min(8, len(measures)), dtype=int)
        ):
            item = measures[idx]
            pd.text(
                (12, 54 + j * 64), f"{float(fraction(item['time'])):.3f}s", font=font, fill="white"
            )
            for k, color in enumerate(item["palette"]):
                pd.rectangle(
                    (110 + k * 120, 52 + j * 64, 224 + k * 120, 102 + j * 64),
                    fill=tuple(color["rgb"]),
                )
        palette.save("palette.png")
        speeds = [
            m["magnitude_normalized_per_second"] for m in motions if m["status"] == "ESTIMATED"
        ]
        save(
            "scan.json",
            {
                "clock": clock,
                "motion_summary": {
                    "method": "none" if recipe.profile == "quick" else recipe.motion,
                    "estimated_pairs": len(speeds),
                    "unreliable_pairs": len(motions) - len(speeds),
                    "median_normalized_speed": float(np.median(speeds)) if speeds else None,
                    "pair_evidence": "motion.json",
                },
                "color_summary": {
                    "frame_mean_luma_percentiles": np.percentile(
                        [m["mean_encoded_luma"] for m in measures], [5, 50, 95]
                    ).tolist(),
                    "method": "decoder RGB8 encoded luma proxy, p05/p50/p95 across analyzed frames",
                    "palettes": "color.json",
                },
                "detector_loop_seconds": detector_seconds,
                "motion_compute_seconds": motion_seconds,
                "stream_index": s.index,
                "display_dimensions": display,
                "analysis_dimensions": rows[0]["display_dimensions"],
                "sar_treatment": "reported" if sar else "unknown, square pixel fallback",
                "origin": rational(origin),
                "sample_aspect_ratio": rational(sar) if sar else None,
                "rotation": rotation,
                "coverage": {
                    "start": rows[0]["time"],
                    "last": rows[-1]["time"],
                    "end": clock["end"],
                    "full_source": limit_reason is None and recipe.start.fraction == 0,
                    "stop_reason": limit_reason or "EOF",
                    "decoded_frames": n + 1,
                },
                "versions": versions(),
                "color_metadata": request.get("color", {}),
            },
        )


def frames(fd, request):
    indices = set(request["indices"])
    wanted = request.get("expected", {})
    records = []
    if not indices or len(indices) > 96 or min(indices) < 0 or max(indices) >= 18000:
        raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Invalid selected frame budget")
    with container(fd) as c:
        s = stream_at(c, request["stream"], "video")
        origin = None
        for n, frame in enumerate(c.decode(s)):
            if origin is None:
                if frame.pts is None:
                    raise AnalysisError("FRAME_TIMESTAMP_UNAVAILABLE", "Missing PTS")
                origin = frame.pts * exact(frame.time_base)
            if n > max(indices):
                break
            if n not in indices:
                continue
            row = frame_record(
                n,
                frame.pts,
                exact(frame.time_base),
                origin,
                getattr(frame, "duration", None),
                frame.dts,
            )
            expected = wanted.get(str(n))
            if expected and (
                any(row[k] != expected[k] for k in ("pts", "time_base", "time", "origin"))
            ):
                raise AnalysisError(
                    "EVIDENCE_VALIDATION_FAILED", "Extracted frame clock differs from index"
                )
            rgb = oriented(
                frame,
                request.get("width", 1280),
                request.get("rotation", 0),
                exact(s.sample_aspect_ratio),
            )
            if expected and "requested" in expected:
                row["requested"] = expected["requested"]
                row["selection"] = expected["selection"]
            im = Image.fromarray(rgb)
            roi = request.get("roi")
            if roi:
                x, y, w, h = roi
                if min(x, y) < 0 or min(w, h) <= 0 or x + w > im.width or y + h > im.height:
                    raise AnalysisError(
                        "EVIDENCE_VALIDATION_FAILED", "Crop exceeds oriented extraction coordinates"
                    )
                im = im.crop((x, y, x + w, y + h))
            name = f"frame-{n:06d}.png"
            im.save(name)
            records.append(
                {
                    **row,
                    "path": name,
                    "media_id": request["media_id"],
                    "source_sha256": request["source_sha256"],
                    "stream_index": s.index,
                    "shot": request.get("shots", {}).get(str(n)),
                    "extraction_width_limit": request.get("width", 1280),
                    "sha256": hashlib.sha256(Path(name).read_bytes()).hexdigest(),
                    "dimensions": list(im.size),
                    "roi": roi,
                    "orientation": "display quarter-turn; SAR corrected",
                    "color": "decoder RGB8; source interpretation may be unknown",
                }
            )
    if len(records) != len(indices):
        raise AnalysisError("FRAME_DECODE_FAILED", "Requested frames were not decoded")
    save("frames.json", records)


def sheets(request):
    cells = request["cells"]
    pages = []
    font = ImageFont.load_default(size=16)
    for page in range(math.ceil(len(cells) / 12)):
        group = cells[page * 12 : (page + 1) * 12]
        out = Image.new("RGB", (1008, 48 + math.ceil(len(group) / 3) * 238), "#141b23")
        draw = ImageDraw.Draw(out)
        draw.text(
            (16, 12),
            request.get("title", "Source evidence — not timeline time"),
            font=font,
            fill="white",
        )
        for i, cell in enumerate(group):
            with Image.open(cell["path"]) as image:
                tile = ImageOps.contain(image.convert("RGB"), (320, 180))
            x = 8 + (i % 3) * 336
            y = 48 + (i // 3) * 238
            out.paste(tile, (x + (320 - tile.width) // 2, y + (180 - tile.height) // 2))
            t = fraction(cell["time"])
            label = f"t={float(t):.6f}s | F{cell['index']}"
            draw.text((x, y + 184), label, font=font, fill="white")
            extra = cell.get("label", f"PTS {cell['pts']}")
            draw.text((x, y + 205), extra[:38], font=font, fill="#a7c3d4")
        name = f"sheet-{page + 1:02d}.jpg"
        out.save(name, quality=92, subsampling=0)
        pages.append({"path": name, "cells": group})
    save("sheets.json", pages)


def audio(fd, request):
    recipe = Recipe.model_validate(request["recipe"])
    blocks = []
    source_blocks = []
    total = 0
    origin = None
    previous_end = None
    gaps = []
    stop_reason = "EOF"
    with container(fd) as c:
        s = stream_at(c, recipe.audio_stream, "audio")
        if not s.rate or s.codec_context.channels > 8:
            raise AnalysisError("AUDIO_STREAM_UNAVAILABLE", "Unsupported audio layout")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=recipe.sample_rate)
        with wave.open("analysis.wav", "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(recipe.sample_rate)

            def consume(frame):
                nonlocal total
                a = frame.to_ndarray().reshape(-1)
                if total + len(a) > recipe.max_seconds * recipe.sample_rate:
                    raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Audio sample budget exceeded")
                wav.writeframes(a.astype("<i2").tobytes())
                x = a.astype(np.float64) / 32768
                spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
                frequencies = np.fft.rfftfreq(len(x), 1 / recipe.sample_rate)
                centroid = (
                    float(np.sum(spectrum * frequencies) / spectrum.sum())
                    if spectrum.sum()
                    else None
                )
                blocks.append(
                    {
                        "sample_start": str(total),
                        "samples": str(len(a)),
                        "pts": None if frame.pts is None else str(frame.pts),
                        "time_base": rational(exact(frame.time_base)) if frame.time_base else None,
                        "rms": float(np.sqrt(np.mean(x * x))),
                        "peak": float(np.abs(x).max()),
                        "spectral_centroid_hz": centroid,
                        "low_energy_candidate": bool(np.sqrt(np.mean(x * x)) < 0.001),
                    }
                )
                total += len(a)

            for n, f in enumerate(c.decode(s)):
                if n >= 30000:
                    raise AnalysisError("ANALYSIS_LIMIT_EXCEEDED", "Audio block budget exceeded")
                if f.pts is None:
                    raise AnalysisError("FRAME_TIMESTAMP_UNAVAILABLE", "Audio block lacks PTS")
                raw = f.pts * exact(f.time_base)
                if origin is None:
                    origin = raw
                if previous_end is not None and raw != previous_end:
                    gaps.append({"at": rational(raw), "previous_end": rational(previous_end)})
                previous_end = raw + Fraction(f.samples, f.sample_rate)
                relative = raw - origin
                end = (
                    recipe.end.fraction
                    if recipe.end
                    else recipe.start.fraction + recipe.max_seconds
                )
                if relative >= end:
                    stop_reason = "requested_end" if recipe.end else "duration_limit"
                    break
                if relative < recipe.start.fraction:
                    continue
                if previous_end - origin - recipe.start.fraction > recipe.max_seconds:
                    stop_reason = "duration_limit"
                    break
                source_blocks.append(
                    {
                        "pts": str(f.pts),
                        "time_base": rational(exact(f.time_base)),
                        "samples": str(f.samples),
                        "rate": f.sample_rate,
                    }
                )
                for converted in resampler.resample(f):
                    consume(converted)
            for converted in resampler.resample(None):
                consume(converted)
        if not blocks:
            raise AnalysisError("AUDIO_STREAM_UNAVAILABLE", "No selected audio samples")
        save(
            "audio.json",
            {
                "stream_index": s.index,
                "source_origin": rational(origin),
                "sample_rate": recipe.sample_rate,
                "channels": 1,
                "source_channels": s.codec_context.channels,
                "sample_count": str(total),
                "duration": rational(Fraction(total, recipe.sample_rate)),
                "coverage": {
                    "stop_reason": stop_reason,
                    "full_source": stop_reason == "EOF" and recipe.start.fraction == 0,
                    "first_block_time": rational(
                        int(source_blocks[0]["pts"]) * fraction(source_blocks[0]["time_base"])
                        - origin
                    ),
                    "last_block_end": rational(
                        int(source_blocks[-1]["pts"]) * fraction(source_blocks[-1]["time_base"])
                        + Fraction(int(source_blocks[-1]["samples"]), source_blocks[-1]["rate"])
                        - origin
                    ),
                    "boundary_accuracy": "whole blocks; may exclude start overlap or extend past requested end",
                },
                "source_blocks": source_blocks,
                "energy": blocks,
                "gaps": gaps,
                "alignment": "decoded block PTS and output sample offsets; codec priming handled by decoder, sample-exact edit alignment UNVERIFIED",
                "range_selection": "whole decoded audio blocks whose starts fall in requested range; no editorial trim",
                "speech_or_music_classification": "UNAVAILABLE",
                "listened": False,
            },
        )
        image = Image.new("RGB", (1000, 280), "#141b23")
        d = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=16)
        peak_rms = max(b["rms"] for b in blocks)
        d.text(
            (12, 10),
            "Mono RMS energy | output sample clock | not speech/music classification",
            fill="white",
            font=font,
        )
        d.text(
            (12, 36),
            f"Vertical scale: 0 to {peak_rms:.4f} full scale; sample count {total}",
            fill="#a7c3d4",
            font=font,
        )
        for block in blocks:
            x = 50 + round(int(block["sample_start"]) * 900 / max(1, total))
            v = block["rms"] / max(peak_rms, 1e-10) * 155
            d.line((x, 230, x, 230 - v), fill="#66d9cf")
        d.line((50, 230, 950, 230), fill="#a7c3d4")
        for j in range(5):
            x = 50 + j * 225
            d.text(
                (x - 15, 243), f"{total / recipe.sample_rate * j / 4:.2f}s", fill="white", font=font
            )
        image.save("waveform.png")


def main():
    started = time.monotonic()
    request = json.loads(Path(sys.argv[1]).read_text())
    mode = request["mode"]
    fd = request.get("fd")
    try:
        if mode == "scan":
            scan(fd, request)
        elif mode == "frames":
            frames(fd, request)
        elif mode == "audio":
            audio(fd, request)
        elif mode == "sheets":
            sheets(request)
        else:
            raise ValueError("unknown mode")
        print(
            json.dumps({"ok": True, "seconds": time.monotonic() - started, "versions": versions()})
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "code": getattr(exc, "code", "FRAME_DECODE_FAILED"),
                    "type": type(exc).__name__,
                }
            )
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
