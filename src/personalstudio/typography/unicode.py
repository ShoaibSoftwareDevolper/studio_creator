"""ICU 74 on the qualified Linux host. Public offsets always count source code points."""

import ctypes as c
import unicodedata
from functools import lru_cache

from .errors import require

Integer = c.c_int32
P = c.c_void_p
U = c.c_uint8


@lru_cache(maxsize=1)
def api():
    lib = c.CDLL("libicuuc.so.74")

    def fn(name, result, *args):
        symbol = getattr(lib, name + "_74")
        symbol.restype = result
        symbol.argtypes = args
        return symbol

    return dict(
        open=fn("ubidi_open", P),
        close=fn("ubidi_close", None, P),
        para=fn("ubidi_setPara", None, P, P, Integer, U, P, P),
        line=fn("ubidi_setLine", None, P, Integer, Integer, P, P),
        runs=fn("ubidi_countRuns", Integer, P, P),
        run=fn("ubidi_getVisualRun", Integer, P, Integer, P, P),
        level=fn("ubidi_getParaLevel", U, P),
        iterator=fn("ubrk_open", P, Integer, c.c_char_p, P, Integer, P),
        next=fn("ubrk_next", Integer, P),
        finish=fn("ubrk_close", None, P),
    )


def safe(text):
    depth = 0
    for ch in text:
        if ch in "\u2066\u2067\u2068":
            depth += 1
        elif ch == "\u2069":
            depth -= 1
        elif ch not in "\n\u200c\u200d":
            require(
                unicodedata.category(ch) not in ("Cc", "Cf", "Cs", "Zl", "Zp") and ch != "\ufffd",
                "CONTROL_INVALID",
            )
        require(0 <= depth <= 8 and (ch != "\n" or depth == 0), "CONTROL_INVALID")
    require(not depth, "CONTROL_INVALID")
    return text


def utf16(text):
    offsets = [0]
    for ch in text:
        offsets.append(offsets[-1] + 1 + (ord(ch) > 65535))
    return (
        c.create_string_buffer(text.encode("utf-16-le")),
        offsets,
        {x: i for i, x in enumerate(offsets)},
    )


@lru_cache(maxsize=128)
def boundaries(text, unit="grapheme"):
    lib = api()
    raw, offsets, scalar = utf16(text)
    code = Integer()
    it = lib["iterator"](
        {"grapheme": 0, "word": 1, "line": 2}[unit], b"root", raw, offsets[-1], c.byref(code)
    )
    try:
        require(it and code.value <= 0, "SEGMENTATION_FAILED")
        points = [0]
        while (at := lib["next"](it)) != -1:
            points.append(scalar[at])
        return tuple(points)
    finally:
        if it:
            lib["finish"](it)


def runs(text, start, end, direction):
    require(0 <= start < end <= len(text) <= 1024, "DIRECTION_INVALID")
    lib = api()
    raw, offsets, scalar = utf16(text)
    para, line = lib["open"](), lib["open"]()
    err = Integer()
    try:
        require(para and line, "RESOURCE_BLOCKED")
        lib["para"](
            para, raw, offsets[-1], {"auto": 254, "ltr": 0, "rtl": 1}[direction], None, c.byref(err)
        )
        require(err.value <= 0, "DIRECTION_INVALID")
        lib["line"](para, offsets[start], offsets[end], line, c.byref(err))
        require(err.value <= 0, "DIRECTION_INVALID")
        count = lib["runs"](line, c.byref(err))
        require(err.value <= 0 and count > 0, "DIRECTION_INVALID")
        result = []
        for i in range(count):
            pos, length = Integer(), Integer()
            rtl = lib["run"](line, i, c.byref(pos), c.byref(length))
            a = pos.value + offsets[start]
            result.append((scalar[a], scalar[a + length.value], "rtl" if rtl else "ltr"))
        return bool(lib["level"](para) & 1), result
    finally:
        for ptr in (line, para):
            if ptr:
                lib["close"](ptr)
