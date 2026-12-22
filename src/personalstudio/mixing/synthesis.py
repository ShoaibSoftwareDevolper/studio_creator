"""Deterministic, original short sounds and four families of underscore."""

import json
import math
import wave
from pathlib import Path

import numpy as np
from scipy import signal

from .models import BEDS, Synth
from .models import RATE as R


def stereo(y, p):
    a = (np.asarray(p) + 1) * np.pi / 4
    return np.stack((y * np.cos(a), y * np.sin(a)), axis=1)


def effect(c, rng):
    s = c.style
    seconds = (
        c.seconds
        or dict(
            air=0.78,
            directional=0.63,
            reverse=0.91,
            impact=0.55,
            bass=1.25,
            data=0.16,
            counter=0.074,
            interface=0.21,
            rise=2.1,
            fall=1.1,
            shimmer=2.5,
            atmosphere=7,
            paper=0.55,
            room=6,
            deep=1.3,
            camera=0.31,
            transition=0.78,
            environment=8,
            fast=0.27,
            cinematic=1.7,
        )[s]
    )
    n = round(seconds * R)
    t = np.arange(n) / R
    u = t / seconds

    def air(a, b):
        y = signal.sosfilt(
            signal.butter(2, [a, b], fs=R, output="sos", btype="bandpass"), rng.normal(size=n)
        )
        return y / max(y.std(), 1e-8)

    def tone(a, b):
        return signal.chirp(t, a, seconds, b, method="logarithmic", phi=-90)

    def hit(at, d):
        x = np.maximum(t - at, 0)
        return (1 - np.exp(-x / 0.001)) * np.exp(-x / d)

    pan = 0.0
    if s == "air":
        y = air(2100, 10100) * np.sin(np.pi * u) ** 3
    elif s == "directional":
        y = (air(450, 3900) * 0.65 + tone(540, 145) * 0.32) * np.exp(-(((u - 0.56) / 0.18) ** 2))
        pan = 1.65 * u - 0.825
    elif s == "reverse":
        y = (air(950, 7200) + 0.4 * tone(210, 1340)) * u**4
    elif s in ("impact", "cinematic", "bass"):
        f, tail = {"impact": (124, 0.11), "bass": (55, 0.36), "cinematic": (70, 0.55)}[s]
        y = np.sin(2 * np.pi * (t * f + 2.4 * (1 - np.exp(-t / 0.016)))) * hit(0.002, tail)
        y += 0.19 * air(400, 3000) * hit(0.004, 0.015 if s != "cinematic" else 0.12)
        if s == "cinematic":
            y += 0.26 * air(65, 330) * hit(0.07, 0.31)
        if s == "bass":
            y += 0.2 * tone(116, 88) * hit(0.036, 0.2)
    elif s == "data":
        y = tone(947, 1330) * hit(0.002, 0.032) + 0.5 * tone(1620, 1860) * hit(0.044, 0.04)
    elif s == "counter":
        y = (0.45 * air(2100, 6650) + tone(2300, 900)) * hit(0.001, 0.009)
    elif s == "interface":
        y = tone(605, 445) * hit(0.001, 0.036) + 0.35 * tone(1210, 890) * hit(0.001, 0.022)
    elif s == "rise":
        y = (tone(116, 825) + 0.43 * tone(174, 1238) + 0.21 * air(900, 5600)) * u**1.6
    elif s == "fall":
        y = (tone(830, 92) + 0.32 * air(440, 2600)) * np.sin(np.pi * u) ** 0.5 * (1 - u)
    elif s == "shimmer":
        y = sum(
            tone(f, f * 1.002) * hit(i * 0.061, 0.36 + i * 0.05) / (i + 1) ** 0.45
            for i, f in enumerate([880, 1320, 1760, 2217, 2637, 3520])
        )
        pan = 0.45 * np.sin(6 * t)
    elif s == "paper":
        y = air(720, 8200) * (
            sum(hit(at, 0.012) for at in rng.uniform(0.02, 0.43, 26)) + 0.4 * np.sin(np.pi * u)
        )
        pan = u - 0.5
    elif s == "camera":
        y = sum((air(420, 4500) + tone(345, 230)) * hit(a, 0.013) for a in (0.01, 0.024, 0.103))
    elif s in ("room", "environment", "atmosphere"):
        y = air(115, 1450) * 0.14
        if s == "atmosphere":
            y += 0.5 * tone(146.83, 146.83) + 0.28 * tone(220, 220) + 0.24 * tone(293.7, 294.25)
        if s == "environment":
            y += air(250, 4600) * (0.31 + 0.15 * np.cos(3 * t)) + 0.27 * air(65, 250)
        y *= np.sin(np.pi * u) ** 0.4
        pan = 0.15 * np.sin(2 * t)
    elif s == "deep":
        y = air(80, 510) * np.sin(np.pi * u) ** 4
    elif s == "transition":
        y = (
            (air(580, 8100) + 0.3 * np.sin(2 * np.pi * 240 * t))
            * np.sin(np.pi * u) ** 3
            * (0.5 + 0.5 * np.cos(39 * t))
        )
    else:
        y = (air(2000, 9500) + 0.55 * tone(1250, 340)) * np.sin(np.pi * u) ** 5
    out = stereo(y, pan)
    if s in ("shimmer", "cinematic", "atmosphere", "paper"):
        for i, delay in enumerate([0.031, 0.047, 0.073, 0.109, 0.16]):
            k = round(delay * R)
            if k < n:
                out[k:] += stereo(y[:-k], (-1) ** i * 0.65) * (0.15 / (1 + i * 0.37))
    return out


def bed(c, rng):
    n = round((c.seconds or 36) * R)
    out = np.zeros((n, 2))
    beat = 60 / c.bpm
    style = c.style
    notes = c.notes

    def place(t, y, pan=0):
        start = round(t * R)
        if start < n:
            v = y[: n - start]
            out[start : start + len(v)] += stereo(v, pan)

    def key(t, note, length, vol, pan=0, soft=False):
        a = np.arange(round(length * R)) / R
        hz = 440 * 2 ** ((note - 69) / 12)
        p = 2 * np.pi * hz * a
        env = (
            np.sin(np.pi * a / length) ** 1.5
            if soft
            else (1 - np.exp(-a / 0.004)) * np.exp(-a / c.decay) * np.clip((length - a) * 16, 0, 1)
        )
        place(t, vol * env * (np.sin(p) + 0.2 * np.sin(2.001 * p) + 0.06 * np.sin(3 * p)), pan)

    for bar in range(math.ceil(n / R / (beat * 4))):
        at = bar * 4 * beat
        root = (
            [0, -5, -2, -7, 0, 3, -5, -7][bar % 8] if style != "ledger" else [0, -1, 0, 3][bar % 4]
        )
        level = 0.78 + 0.2 * np.sin(2 * np.pi * bar / 8)
        for i, interval in enumerate([0, 7, 14 if bar % 2 else 15]):
            key(at, notes[0] + root + interval, 5.1 * beat, 0.27 * level, -0.38 + 0.38 * i, True)
        if style == "still":
            key(at + 0.7 * beat, notes[(bar + 2) % len(notes)] + 12, 3 * beat, 0.13, 0.32, True)
            continue
        if style == "glass":
            for j, idx in enumerate([0, 3, 2, 1]):
                key(
                    at + beat * (0.5 + j * 0.75),
                    notes[(idx + bar) % len(notes)] + 12,
                    1.7,
                    0.33 / (1 + j * 0.24),
                    (-1) ** j * 0.42,
                )
            continue
        for j in range(4):
            t = at + j * beat
            key(
                t,
                notes[0] + root - 12 + (7 if j == 3 else 0),
                beat * 0.86,
                0.43 if j % 2 == 0 else 0.28,
            )
            a = np.arange(round(0.21 * R)) / R
            if j % 2 == 0 or style == "pulse":
                place(
                    t,
                    np.sin(2 * np.pi * (56 * a + 1.8 * (1 - np.exp(-a / 0.014))))
                    * np.exp(-a / 0.055)
                    * 0.65,
                )
            if style == "pulse":
                tick = signal.sosfilt(
                    signal.butter(2, 5500, fs=R, btype="highpass", output="sos"),
                    rng.normal(size=len(a)),
                )
                place(t + 0.5 * beat, tick * np.exp(-a / 0.023) * 0.085, 0.4)
                if j % 2:
                    place(t, rng.normal(size=len(a)) * np.exp(-a / 0.045) * 0.09, -0.2)
                key(
                    t + 0.25 * beat, notes[(j + bar * 2) % len(notes)], beat, 0.25, (-1) ** j * 0.33
                )
            elif j in (1, 3):
                key(t + 0.5 * beat, notes[(bar + j) % len(notes)], 0.7, 0.13, -0.36)
    return out


def synth(c, name):
    rng = np.random.default_rng(c.seed)
    x = (bed if c.style in BEDS else effect)(c, rng)
    x -= x.mean(axis=0)
    ramp = min(len(x) // 4, round((0.16 if c.style in BEDS else 0.003) * R))
    edge = np.sin(np.linspace(0, np.pi / 2, ramp))[:, None] ** 2
    x[:ramp] *= edge
    x[-ramp:] *= edge[::-1]
    y = np.rint(x * (32767 * 10 ** (c.peak / 20) / np.max(abs(x)))).astype("<i2")
    if np.any(y[[0, -1]]) or max(abs(y.mean(axis=0))) > 32:
        raise ValueError("Boundary or DC")
    with wave.open(name, "wb") as f:
        f.setparams((2, 2, R, len(y), "NONE", "PCM"))
        f.writeframes(y.tobytes())
    return dict(
        samples=len(y),
        peak=int(np.argmax(abs(y).max(axis=1))),
        dc=(y.mean(axis=0) / 32768).tolist(),
        recipe=c.model_dump(),
    )


if __name__ == "__main__":
    import time

    t = time.perf_counter()
    results = [
        synth(Synth.model_validate(c), f"item{i}.wav")
        for i, c in enumerate(json.loads(Path("sounds.json").read_text()))
    ]
    Path("generation.json").write_text(
        json.dumps(dict(items=results, seconds=time.perf_counter() - t))
    )
