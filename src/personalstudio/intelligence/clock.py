"""Presentation indexing, selection and independently decoded proxy conformance."""

import re
from fractions import Fraction

from .models import AnalysisError, fraction, rational


def frame_record(index, pts, time_base, origin, duration=None, dts=None):
    if (
        type(index) is not int
        or index < 0
        or type(pts) is not int
        or not isinstance(time_base, Fraction)
        or time_base <= 0
        or not isinstance(origin, Fraction)
        or (duration is not None and type(duration) is not int)
        or (dts is not None and type(dts) is not int)
    ):
        raise AnalysisError(
            "FRAME_TIMESTAMP_UNAVAILABLE", "Decoder supplied no valid presentation clock"
        )
    raw = pts * time_base
    return {
        "index": index,
        "pts": str(pts),
        "dts": None if dts is None else str(dts),
        "time_base": rational(time_base),
        "raw_time": rational(raw),
        "time": rational(raw - origin),
        "origin": rational(origin),
        "duration": rational(duration * time_base) if duration and duration > 0 else None,
        "timestamp_method": "decoded_frame_pts",
        "order": "decoder_presentation",
    }


def validate_clock(rows):
    if not rows:
        raise AnalysisError("FRAME_DECODE_FAILED", "No frames in selected interval")
    try:
        times = []
        origin = fraction(rows[0]["origin"])
        previous_index = -1
        for row in rows:
            if (
                type(row["index"]) is not int
                or row["index"] <= previous_index
                or not isinstance(row["pts"], str)
                or not re.fullmatch(r"0|-[1-9][0-9]{0,127}|[1-9][0-9]{0,127}", row["pts"])
            ):
                raise ValueError("invalid presentation identity")
            base = fraction(row["time_base"])
            raw = fraction(row["raw_time"])
            normalized = fraction(row["time"])
            if (
                base <= 0
                or raw != int(row["pts"]) * base
                or fraction(row["origin"]) != origin
                or normalized != raw - origin
                or normalized < 0
                or (row["duration"] is not None and fraction(row["duration"]) <= 0)
            ):
                raise ValueError("inconsistent presentation clock")
            times.append(normalized)
            previous_index = row["index"]
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise AnalysisError(
            "UNSUPPORTED_MEDIA_TIMING", "Malformed or inconsistent presentation clock"
        ) from error
    gaps = [b - a for a, b in zip(times, times[1:])]
    if any(g <= 0 for g in gaps):
        raise AnalysisError(
            "UNSUPPORTED_MEDIA_TIMING", "Duplicate or decreasing presentation timestamps"
        )
    return {
        "mode": "unknown"
        if not gaps
        else "CFR_OBSERVED"
        if len(set(gaps)) == 1
        else "VFR_OBSERVED",
        "frames": len(rows),
        "first": rows[0]["time"],
        "end": rational(times[-1] + fraction(rows[-1]["duration"]))
        if rows[-1]["duration"]
        else None,
        "last_duration_status": "DECODED" if rows[-1]["duration"] else "UNKNOWN",
        "gaps": [
            rows[i + 1]["index"]
            for i, g in enumerate(gaps)
            if rows[i]["duration"] and g > fraction(rows[i]["duration"])
        ],
        "decode_order": "not reconstructed; DTS evidence only",
    }


def select_time(rows, requested):
    """First presentation frame at or after requested normalized source time."""
    validate_clock(rows)
    if isinstance(requested, (float, bool)):
        raise AnalysisError("FRAME_TIMESTAMP_UNAVAILABLE", "Requested time must be exact")
    requested = Fraction(requested)
    if requested < 0:
        raise AnalysisError(
            "FRAME_TIMESTAMP_UNAVAILABLE", "Requested normalized time must be nonnegative"
        )
    for row in rows:
        if fraction(row["time"]) >= requested:
            return {**row, "requested": rational(requested), "selection": "at_or_after"}
    raise AnalysisError("FRAME_TIMESTAMP_UNAVAILABLE", "Requested time is outside indexed coverage")


def proxy_mapping(source, proxy):
    if len(source) != len(proxy) or not source:
        raise AnalysisError("PROXY_MAPPING_INVALID", "Decoded proxy/source frame counts differ")
    try:
        validate_clock(source)
        validate_clock(proxy)
    except AnalysisError as error:
        raise AnalysisError(
            "PROXY_MAPPING_INVALID", "Invalid source/proxy presentation clock"
        ) from error
    start = fraction(source[0]["time"])
    origin = fraction(proxy[0]["time"])
    source_tail = source[-1]["duration"]
    proxy_tail = proxy[-1]["duration"]
    if (
        source_tail is not None
        and proxy_tail is not None
        and fraction(source_tail) != fraction(proxy_tail)
    ):
        raise AnalysisError(
            "PROXY_MAPPING_INVALID", "Decoded proxy terminal-frame duration differs from source"
        )
    result = []
    for s, p in zip(source, proxy, strict=True):
        if fraction(s["time"]) - start != fraction(p["time"]) - origin:
            raise AnalysisError(
                "PROXY_MAPPING_INVALID", "Decoded proxy timestamp differs from source"
            )
        a, b = s.get("fingerprint"), p.get("fingerprint")
        if (
            not isinstance(a, list)
            or not isinstance(b, list)
            or len(a) != 192
            or len(b) != 192
            or any(type(v) is not int or not 0 <= v <= 255 for v in [*a, *b])
        ):
            raise AnalysisError("PROXY_MAPPING_INVALID", "Decoded visual identity evidence missing")
        error = sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)
        if error > 18:
            raise AnalysisError("PROXY_MAPPING_INVALID", "Proxy visual correspondence failed")
        result.append(
            {
                "source_index": s["index"],
                "source_pts": s["pts"],
                "source_time": s["time"],
                "proxy_index": p["index"],
                "proxy_pts": p["pts"],
                "proxy_time": p["time"],
                "fingerprint_mae": error,
            }
        )
    return result
