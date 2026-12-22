"""Offline stage worker. No user-controlled commands or URLs. All paths staged locally."""

import json
import math
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from .dsp import RATE, amp, audio, blocks, db, decide, measures, process
from .models import Chain

clock = time.perf_counter
LATENCY = 480


def ff(*args):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-n",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            *args,
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )


def raw(path, ch):
    return ["-f", "f32le", "-ar", "48000", "-ac", str(ch), "-i", path]


def save(path, obj):
    Path(path).write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False))


def meter(path, ch, label):
    """Time series from the FFmpeg R128 scanner, supplemented by a 4x peak guard."""
    t = clock()
    filename = label + ".levels"
    x = audio(path, ch)
    ff(
        *raw(path, ch),
        "-af",
        "ebur128=peak=true:metadata=1,ametadata=print:file=" + filename,
        "-f",
        "null",
        "-",
    )
    series = []
    for line in Path(filename).read_text().splitlines():
        if line.startswith("frame:"):
            series.append({})
        if line.startswith("lavfi.r128."):
            k, v = line[11:].split("=")
            if k in ("I", "M", "S", "LRA", "true_peak"):
                val = float(v)
                series[-1][k] = val if math.isfinite(val) else None
    last = series[-1] if series else {}
    peak = max(float(np.max(abs(y))) for _, y in blocks(x))
    over = 0.0
    for i, y in blocks(x):
        a = max(0, i - 32)
        interp = signal.resample_poly(x[a : i + len(y) + 32], 4, 1, axis=0)
        over = max(over, float(np.max(abs(interp[(i - a) * 4 : (i - a + len(y)) * 4]))))
    true = last.get("true_peak") or 0
    integrated = last.get("I")
    return dict(
        integrated=integrated
        if len(x) >= 19200 and integrated is not None and integrated > -70
        else None,
        lra=last.get("LRA") if len(x) >= 3 * RATE else None,
        sample_db=float(db(peak)),
        ebu_true_db=float(db(true)) if true else None,
        guard_dbtp=float(db(max(over, true, peak))),
        timeline=series,
        seconds=clock() - t,
    )


def pcm_info():
    with wave.open("source.wav") as src:
        ch = src.getnchannels()
        rate = src.getframerate()
        frames = src.getnframes()
        width = src.getsampwidth()
        if (
            ch not in (1, 2)
            or rate not in (44100, 48000, 88200, 96000)
            or width not in (2, 3, 4)
            or not 0 < frames <= 300 * rate
        ):
            raise ValueError("Expected signed integer mono/stereo PCM up to 300 s")
        src.setpos(frames - 1)
        if len(src.readframes(1)) != ch * width:
            raise ValueError("Truncated input")
    ff("-f", "wav", "-i", "source.wav", "-map", "0:a:0", "-ar", "48000", "-f", "f32le", "input.pcm")
    x = audio("input.pcm", ch)
    expected = round(frames * RATE / rate)
    if not expected or abs(len(x) - expected) > 1:
        raise ValueError("Ambiguous sample conversion")
    return x, dict(channels=ch, rate=rate, frames=frames, width=width, converted=len(x))


def master(x, c, gain, path, headroom=False):
    """4x peak control with centered 5 ms lookahead. Direct sample indices are unchanged."""
    rng = np.random.default_rng(15)
    ch = x.shape[1]
    reduction = []
    with wave.open(path, "wb") as file:
        file.setparams((ch, 2, RATE, len(x), "NONE", "PCM"))
        for start, y in blocks(x):
            pad = 4096
            a = max(0, start - pad)
            segment = np.asarray(x[a : start + len(y) + pad], dtype=np.float64)
            ratio = amp(gain)
            peak = (
                np.max(abs(signal.resample_poly(segment, 4, 1, axis=0)), axis=1)
                .reshape(-1, 4)
                .max(axis=1)
            )
            if headroom or c.bypass:
                control = np.ones(len(segment))
            else:
                cap = amp(c.ceiling - 0.14)
                brick = ndimage.maximum_filter1d(peak, size=481, mode="nearest")
                safe = np.minimum(1, cap / np.maximum(1e-12, brick * ratio))
                control = ndimage.uniform_filter1d(safe, 241, mode="nearest")
            sel = control[start - a : start - a + len(y)]
            z = y * ratio * sel[:, None]
            if not np.isfinite(z).all() or np.max(abs(z)) > 1.000001:
                raise ValueError("Unsafe PCM range")
            dither = (
                0 if c.bypass else (rng.random(z.shape) - rng.random(z.shape)) * (np.abs(z) > 1e-12)
            )
            data = np.clip(np.rint(z * 32768 + dither), -32768, 32767).astype("<i2")
            file.writeframesraw(data.tobytes())
            reduction.extend(
                [round(float(-db(np.min(sel[i : i + 4800]))), 3) for i in range(0, len(y), 4800)]
            )
    return reduction


def run():
    start = clock()
    config = json.loads(Path("request.json").read_text())
    c = Chain.model_validate(config["chain"])
    x, info = pcm_info()
    ch = info["channels"]
    stats = measures(x, c.phrases)
    before = meter("input.pcm", ch, "before")
    decision = decide(c, stats, Path("model").exists() and ch == 1)
    if c.denoise == "rnnoise" and not c.bypass and ch != 1:
        raise ValueError("Neural dialogue requires mono")
    result = dict(source=info, diagnosis=stats, before=before, decision=decision)
    times = dict(analysis=clock() - start, neural=0.0)
    Path("progress").write_text("analysis")
    if config["analyze"]:
        save("report.json", dict(**result, times=times))
        return
    neural = None
    if decision["provider"] == "rnnoise":
        if ch != 1:
            raise ValueError("Use linked Wiener processing for stereo")
        t = clock()
        ff(
            *raw("input.pcm", ch),
            "-af",
            "apad=pad_len=1920,arnndn=m=model",
            "-f",
            "f32le",
            "neural.pcm",
        )
        neural = audio("neural.pcm", ch)[LATENCY : LATENCY + len(x)]
        if neural.shape != x.shape:
            raise ValueError("Neural flush failed")
        times["neural"] = clock() - t
        result["neural_delay_removed"] = LATENCY
    t = clock()
    dsp = process(x, c, stats, decision, neural)
    times["processing"] = clock() - t
    work = audio("work.pcm", ch)
    pre = meter("work.pcm", ch, "pre")
    stem_db = min(0.0, -6.2 - pre["guard_dbtp"])
    gain = 0.0
    if not c.bypass:
        if c.target is not None and pre["integrated"] is not None:
            gain = min(12, c.target - pre["integrated"])
        gain = min(gain, c.ceiling - pre["guard_dbtp"] + 5.0)
    t = clock()
    master(work, c, stem_db, "stem.wav", True)
    for i in range(3):
        name = f"pass{i}"
        red = master(work, c, gain, name + ".wav")
        ff("-i", name + ".wav", "-f", "f32le", name + ".pcm")
        after = meter(name + ".pcm", ch, name)
        if c.bypass or after["guard_dbtp"] <= c.ceiling:
            Path(name + ".wav").rename("voice.wav")
            break
        gain -= after["guard_dbtp"] - c.ceiling + 0.15
    else:
        raise ValueError("Unresolved peak constraint")
    times["master"] = clock() - t
    times["meter"] = before["seconds"] + pre["seconds"] + after["seconds"]
    times["wall"] = clock() - start
    issues = []
    if c.target is not None and (
        after["integrated"] is None or abs(c.target - after["integrated"]) > 0.5
    ):
        issues.append("Loudness unresolved. Check silence, peak ceiling and gain cap")
    if c.bypass and after["guard_dbtp"] > c.ceiling:
        issues.append("Bypass retains original peaks")
    if max(red) > 4:
        issues.append("Review strong peak reduction")
    if max((a[1] for a in dsp["trace"]), default=0) > 6:
        issues.append("Review diction")
    save(
        "report.json",
        dict(
            **result,
            times=times,
            pre=pre,
            after=after,
            stem_gain=stem_db,
            gain=gain,
            reduction=red,
            processing=dsp,
            warnings=issues,
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ff("-i", "picture.mp4", "-map", "0:a:0", "-f", "f32le", "decoded.pcm")
        save("decoded.json", meter("decoded.pcm", int(sys.argv[1]), "encoded"))
    else:
        run()
