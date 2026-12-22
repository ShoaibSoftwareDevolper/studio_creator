"""Strict UTF-8 plain SRT/WebVTT subset. Exact source clock retained separately."""

import re
from fractions import Fraction
from hashlib import sha256

from .captions import Cue, Document, plain, q
from .errors import TypeFailure, require


def read(data, fmt, *, language="und", media_id="unbound", stream=0, origin=q(Fraction(0))):
    require(fmt in ("srt", "vtt") and 0 < len(data) <= 1048576, "CAPTION_FORMAT_INVALID")
    try:
        text = data.decode("utf-8-sig").replace("\r\n", "\n").rstrip("\n")
        vtt = fmt == "vtt"
        if vtt:
            require(text.startswith("WEBVTT\n\n"), "CAPTION_FORMAT_INVALID")
            text = text[8:]
        blocks = text.split("\n\n")
        require(len(blocks) <= 2000, "CAPTION_FORMAT_INVALID")

        def clock(s):
            pattern = (
                r"(?:(\d{2}):)?([0-5]\d):([0-5]\d)\.(\d{3})"
                if vtt
                else r"(\d{2}):([0-5]\d):([0-5]\d),(\d{3})"
            )
            m = re.fullmatch(pattern, s, re.ASCII)
            require(m, "CAPTION_FORMAT_INVALID")
            h, mi, sec, ms = m.groups()
            return q(
                Fraction((int(h or 0) * 3600 + int(mi) * 60 + int(sec)) * 1000 + int(ms), 1000)
            )

        cues = []
        for i, part in enumerate(blocks):
            lines = part.split("\n")
            label = f"cue{i}"
            if not vtt:
                require(re.fullmatch("[0-9]{1,7}", lines.pop(0)), "CAPTION_FORMAT_INVALID", label)
            elif "-->" not in lines[0]:
                label = lines.pop(0)
                require(not label.startswith(("NOTE", "STYLE", "REGION")), "CAPTION_FORMAT_INVALID")
            a, b = map(clock, lines.pop(0).split(" --> "))
            require(
                a.fraction < b.fraction and (not cues or cues[-1].end.fraction <= a.fraction),
                "CAPTION_TIMING_INVALID",
                f"cue{i}",
            )
            payload = "\n".join(lines)
            plain(payload)
            cues.append(Cue(id=label, text=payload, start=a, end=b))
        return Document(
            id="subtitles",
            transcript=sha256(data).hexdigest(),
            language=language,
            origin=origin,
            media_id=media_id,
            stream=stream,
            status="IMPORTED_UNVERIFIED",
            provenance=fmt,
            cues=tuple(cues),
        )
    except (ValueError, IndexError, OverflowError):
        raise TypeFailure("CAPTION_FORMAT_INVALID") from None


def export(doc, fmt):
    require(fmt in ("vtt", "srt") and doc.cues, "CAPTION_FORMAT_INVALID")

    def clock(ms):
        s, m = divmod(ms, 1000)
        minute, s = divmod(s, 60)
        h, minute = divmod(minute, 60)
        return f"{h:02}:{minute:02}:{s:02}" + ("," if fmt == "srt" else ".") + f"{m:03}"

    result = ["WEBVTT"] if fmt == "vtt" else []
    for i, c in enumerate(doc.cues, 1):
        a, b = round(c.start.fraction * 1000), round(c.end.fraction * 1000)
        require(a < b, "CAPTION_TIMING_INVALID", c.id)
        result.append(f"{i if fmt == 'srt' else 'c' + str(i)}\n{clock(a)} --> {clock(b)}\n{c.text}")
    out = "\n\n".join(result) + "\n"
    require(len(out.encode()) <= 1048576, "CAPTION_FORMAT_INVALID")
    return out
