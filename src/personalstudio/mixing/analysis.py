"""Short-time spectral observations on 48 kHz PCM. No automatic semantic labels."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage, signal

from personalstudio.voice.dsp import audio, db
from personalstudio.voice.worker import ff, meter

from .models import MAX
from .models import RATE as R

HOP = 480


def grid(onsets, n):
    """Retain observed accents and expose tempo ambiguity, never label bar one."""
    gaps = np.diff(onsets)
    good = gaps[(gaps >= R * 0.27) & (gaps <= R * 1.55)]
    none = dict(bpm=None, beats=[], reliable=False, reason="Insufficient periodic evidence")
    if len(good) < 4:
        return none
    periods = [np.median(good)]
    hist = np.bincount(np.rint(good / HOP).astype(int))
    periods.extend((np.argsort(hist)[-4:] * HOP).tolist())
    best = None
    times = np.asarray(onsets)
    for step in periods:
        if step < R * 0.27:
            continue
        for phase in times[:12]:
            delta = (times - phase + step / 2) % step - step / 2
            mask = abs(delta) < min(0.09 * step, 0.038 * R)
            score = min(1.0, mask.sum() / max(1, (times[-1] - times[0]) / step + 1)) * mask.mean()
            if best is None or score > best[0]:
                best = (score, step, mask)
    if not best:
        return none
    score, step, mask = best
    local = []
    for a in range(0, n, 4 * R):
        v = np.diff(times[(times >= a) & (times < a + 4 * R)])
        if len(v) >= 2 and np.median(v) >= 0.25 * R:
            local.append([a, round(60 * R / float(np.median(v)), 2)])
    if score < 0.48 or times[-1] - times[0] < 0.45 * n:
        return dict(none, local_bpm=local, regularity=float(score))
    bpm = round(60 * R / float(step), 3)
    return dict(
        bpm=bpm,
        beats=times[mask].tolist(),
        reliable=True,
        regularity=float(score),
        interpretations=[bpm / 2, bpm * 2],
        local_bpm=local,
        downbeats="unknown",
    )


def inspect(x):
    t = perf_counter()
    n, ch = x.shape
    levels = []
    flux = []
    centroid = []
    contrast = []
    noise = []
    pitch = []
    attack = 0
    peak = 0
    total = 0.0
    strongest = 0.0
    prev = np.zeros(513)
    window = np.hanning(960)
    hz = np.fft.rfftfreq(1024, 1 / R)
    valid = (hz >= 70) & (hz <= 4600)
    bins = np.rint(69 + 12 * np.log2(hz[valid] / 440)).astype(int) % 12
    for i in range(0, n, R):
        y = x[i : i + R].astype(float)
        if not np.isfinite(y).all() or abs(y).max() > 2:
            raise ValueError("Invalid signal")
        total += float((y * y).sum())
        v = abs(y).max(axis=1)
        if v.max() > strongest:
            peak = int(i + v.argmax())
            strongest = float(v.max())
        count = (len(y) + HOP - 1) // HOP
        # Max channel power avoids phase cancellation during detection.
        a = max(0, i - 240)
        chunk = np.pad(x[a : i + count * HOP + 240], ((max(0, 240 - i), 960), (0, 0)))
        z = np.lib.stride_tricks.sliding_window_view(chunk, 960, axis=0)[::HOP][:count]
        mag = abs(np.fft.rfft(z * window, n=1024, axis=-1)).max(axis=1) / 240
        log = np.log1p(160 * mag)
        flux.extend(np.maximum(0, np.diff(log, axis=0, prepend=prev[None, :])).mean(axis=1))
        prev = log[-1]
        energy = mag.sum(axis=1) + 1e-10
        levels.extend(db(np.sqrt(np.mean(z[:, :, 240:720] ** 2, axis=(1, 2)))).tolist())
        centroid.extend((mag @ hz / energy).tolist())
        contrast.append(float(np.percentile(db(mag), 90) - np.percentile(db(mag), 20)))
        noise.append(
            float(
                np.mean(np.exp(np.mean(np.log(mag + 1e-12), axis=1)) / (mag.mean(axis=1) + 1e-12))
            )
        )
        chroma = np.bincount(bins, weights=mag[:, valid].mean(axis=0), minlength=12)
        pitch.append(np.round(chroma / (chroma.sum() + 1e-9), 4).tolist())
    f = np.array(flux)
    gate = ndimage.median_filter(f, 41) * 1.65 + max(0.004, float(f.max()) * 0.075)
    peaks = signal.find_peaks(f, height=gate, distance=18, prominence=0.003)[0]
    attack = next(
        (i * HOP for i, level in enumerate(levels) if level > max(-78, max(levels) - 30)), 0
    )
    onsets = []
    for k in peaks:
        a = max(0, int(k) * HOP - 240)
        sample = abs(x[a : a + 1200]).max(axis=1)
        if len(sample) and sample.max() > 0.001:
            onsets.append(int(a + np.argmax(sample > 0.25 * sample.max())))
    timing = grid(onsets, n)
    analysis = perf_counter() - t
    t = perf_counter()
    level = np.array(levels)
    seconds = np.array([np.percentile(level[i : i + 100], 75) for i in range(0, len(level), 100)])
    features = np.column_stack([np.array(pitch) * 3, np.clip(seconds / 20, -4, 0)])
    distances = np.linalg.norm(np.diff(features, axis=0), axis=1)
    cuts = (
        signal.find_peaks(
            np.r_[0.0, distances, 0.0],
            distance=3,
            height=max(0.38, np.median(distances) * 1.7 if len(distances) else 0),
        )[0]
        * R
    ).tolist()
    edges = [0, *cuts, n]
    sections = [
        dict(start=a, end=b, level=float(np.mean(seconds[a // R : (b + R - 1) // R])))
        for a, b in zip(edges, edges[1:], strict=False)
    ]
    loops = []
    beats = timing["beats"]
    for a, b in zip(beats, beats[8:], strict=False):
        if b + 2400 > n:
            continue
        dist = float(np.linalg.norm(features[a // R] - features[b // R]))
        jump = float(np.max(abs(x[a] - x[b - 1])))
        loops.append(dict(start=a, end=b, distance=dist, step=jump))
    return dict(
        samples=n,
        rate=R,
        channels=ch,
        seconds=n / R,
        rms_db=float(db(np.sqrt(total / (ch * n)))),
        peak=peak,
        attack=attack,
        tail=n - peak - 1,
        peak_db=float(db(strongest)),
        onsets=onsets,
        grid=timing,
        energy_db=levels,
        spread=float(np.percentile(level, 90) - np.percentile(level, 15)),
        centroid_hz=float(np.mean(centroid)),
        contrast_db=float(np.mean(contrast)),
        flatness=float(np.mean(noise)),
        chroma=pitch,
        transients_second=len(onsets) * R / n,
        sections=sections,
        quiet=int(seconds.argmin()) * R,
        intense=int(seconds.argmax()) * R,
        loops=sorted(loops, key=lambda r: r["distance"] + r["step"])[:6],
        times=dict(spectrum_beats=analysis, structure=perf_counter() - t),
    )


def analyze():
    ch = int(Path("channels").read_text())
    if ch not in (1, 2):
        raise ValueError("Channels")
    ff(
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,webm,wav,mp3,flac,ogg,aac",
        "-i",
        "source",
        "-map",
        "0:a:0",
        "-t",
        "181",
        "-ar",
        "48000",
        "-f",
        "f32le",
        "editing.pcm",
    )
    x = audio("editing.pcm", ch)
    if not 0 < len(x) <= MAX:
        raise ValueError("Duration")
    d = inspect(x)
    d["meter"] = meter("editing.pcm", ch, "music")
    Path("analysis.json").write_text(json.dumps(d, allow_nan=False))


if __name__ == "__main__":
    analyze()
