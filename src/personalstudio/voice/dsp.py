"""Bounded float processing. The 48 kHz clock never advances on a control change."""

import math
import time
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from .models import RATE, Band

HOP = 480
BLOCK = RATE


def db(x):
    return 20 * np.log10(np.maximum(1e-9, x))


def amp(d):
    return np.power(10.0, np.asarray(d) / 20.0)


def audio(path, channels, mode="r", n=None):
    return (
        np.memmap(path, mode=mode, dtype="<f4", shape=(n, channels))
        if n
        else np.memmap(path, mode=mode, dtype="<f4").reshape(-1, channels)
    )


def blocks(x):
    for i in range(0, len(x), BLOCK):
        yield i, np.asarray(x[i : i + BLOCK], dtype=np.float64)


def biquad(b):
    """RBJ cookbook coefficients, normalized by a0."""
    w = 2 * np.pi * b.hz / RATE
    c = np.cos(w)
    alpha = np.sin(w) / (2 * b.q)
    a = 10 ** (b.gain / 40)
    t = 2 * math.sqrt(a) * alpha
    m, p = a - 1, a + 1
    den = [1 + alpha, -2 * c, 1 - alpha]
    if b.mode == "bell":
        num = [1 + alpha * a, -2 * c, 1 - alpha * a]
        den = [1 + alpha / a, -2 * c, 1 - alpha / a]
    elif b.mode in ("high", "low"):
        s = 1 if b.mode == "high" else -1
        num = [a * (p + s * m * c + t), -2 * a * (m * s + p * c), a * (p + s * m * c - t)]
        den = [p - s * m * c + t, 2 * (s * m - p * c), p - s * m * c - t]
    elif b.mode == "notch":
        depth = 10 ** (b.gain / 20) if b.gain < 0 else 0
        num = [1 + depth * alpha, -2 * c, 1 - depth * alpha]
    elif b.mode == "highpass":
        num = [(1 + c) / 2, -1 - c, (1 + c) / 2]
    else:
        num = [(1 - c) / 2, 1 - c, (1 - c) / 2]
    row = np.asarray(num + den) / den[0]
    if np.max(np.abs(np.roots(row[3:]))) >= 1:
        raise ValueError("Unstable EQ")
    return row


class Filter:
    def __init__(self, bands, channels):
        self.sos = np.asarray([biquad(b) for b in bands if b.enabled for _ in range(b.order // 2)])
        self.state = np.zeros((len(self.sos), 2, channels))

    def __call__(self, x):
        if not len(self.sos):
            return x
        y, self.state = signal.sosfilt(self.sos, x, axis=0, zi=self.state)
        return y

    def curve(self):
        hz = np.geomspace(16, 21000, 320)
        h = np.ones(len(hz), complex)
        for row in self.sos:
            h *= signal.freqz(row[:3], row[3:], worN=hz, fs=RATE)[1]
        return list(zip(hz.tolist(), db(abs(h)).tolist(), strict=True))


def measures(x, phrases=()):
    n, ch = x.shape
    if not 0 < n <= 300 * RATE:
        raise ValueError("Duration limit")
    peaks = np.zeros(ch)
    sums = peaks.copy()
    sq = peaks.copy()
    cross = 0.0
    spectrum = []
    levels = []
    clips = 0
    impulses = []
    indicators = []
    air = []
    spikes = []
    for i, y in blocks(x):
        if not np.isfinite(y).all() or np.max(abs(y)) > 16:
            raise ValueError("Invalid PCM")
        peaks = np.maximum(peaks, np.max(abs(y), axis=0))
        sums += y.sum(axis=0)
        sq += (y * y).sum(axis=0)
        cross += np.dot(y[:, 0], y[:, -1])
        clips += int((abs(y) >= 0.9999).sum())
        p = np.abs(np.fft.rfft(y * np.hanning(len(y))[:, None], n=RATE, axis=0)).max(axis=1)
        spectrum.append(p[:501] * 4 / max(1, len(y)))
        z = np.pad(y, ((0, -len(y) % HOP), (0, 0))).reshape(-1, HOP, ch)
        rms = np.sqrt((z * z).mean(axis=(1, 2)))
        levels.extend(db(rms).tolist())
        f = abs(np.fft.rfft(z * np.hanning(HOP)[None, :, None], axis=1)) ** 2
        energy = f.sum(axis=(1, 2)) + 1e-14
        # Aperiodic mid/high energy can indicate breath or background between words.
        mid = f[:, 5:145].sum(axis=2) + 1e-18
        flat = np.exp(np.log(mid).mean(axis=1)) / mid.mean(axis=1)
        air.extend(
            (
                (flat > 0.18) & (rms > 0.002) & (rms < 0.06) & (mid.sum(axis=1) > 0.45 * energy)
            ).tolist()
        )
        for j, (low, high) in enumerate(
            zip(
                f[:, :2].sum(axis=(1, 2)) / energy,
                f[:, 48:110].sum(axis=(1, 2)) / energy,
                strict=True,
            )
        ):
            if rms[j] > 0.005 and (low > 0.72 or high > 0.42) and len(indicators) < 300:
                indicators.append(
                    [
                        i + j * HOP,
                        "low burst" if low > 0.72 else "bright",
                        round(float(max(low, high)), 3),
                    ]
                )
        # A sharp isolated reversal, not a sustained noisy section.
        if len(y) > 100:
            d = np.diff(y, axis=0)
            indices = (
                np.where(((d[1:] * d[:-1] < -0.015) & (abs(d[1:] + d[:-1]) < 0.06)).any(axis=1))[0]
                + 1
            )
            for j in indices[:80]:
                if j < 32 or j + 32 >= len(y):
                    continue
                local = np.max(abs(np.concatenate((d[j - 32 : j - 1], d[j + 1 : j + 32]))))
                if np.max(abs(d[j])) > max(0.15, local * 5) and len(impulses) < 96:
                    segment = y[j - 32 : j + 32]
                    fft = abs(np.fft.rfft(segment * np.hanning(64)[:, None], axis=0)) ** 2
                    fraction = float(fft[8:].sum() / max(1e-15, fft.sum()))
                    spikes.append(
                        dict(sample=int(i + j), upper_fraction=fraction, neighbor_step=float(local))
                    )
                    if fraction > 0.15:
                        impulses.append(int(i + j))
    median = np.median(spectrum, axis=0)
    hum = []
    if n >= RATE:
        for hz in (50, 60, 100, 120, 150, 180, 200, 240):
            j = hz - 1 + int(np.argmax(median[hz - 1 : hz + 2]))
            prominence = db(median[j]) - db(np.median(median[j - 8 : j + 9]))
            if prominence > 14 and db(median[j]) > -58:
                hum.append(dict(hz=j, prominence=float(prominence), db=float(db(median[j]))))
    candidates = []
    mask = np.array(air)
    for s in phrases:
        mask[s.start // HOP : math.ceil(s.end / HOP)] = False
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for a, b in edges.reshape(-1, 2):
        if 8 <= b - a <= 65 and len(candidates) < 100:
            candidates.append([int(a * HOP), int(min(n, b * HOP))])
    low, high = np.percentile(levels, [15, 90])
    rms = np.sqrt(sq / n)
    correlation = cross / max(1e-16, math.sqrt(sq[0] * sq[-1])) if ch == 2 else None
    assessment = []
    if peaks.max() < 0.001:
        assessment.append("Silent or near silent")
    if clips:
        assessment.append("Possible overload. Inspect before repair")
    if hum:
        assessment.append("Persistent narrow lines")
    if correlation is not None and correlation < -0.65:
        assessment.append("Possible reversed polarity. Keep channels separate")
    if abs(db(rms[0]) - db(rms[-1])) > 4:
        assessment.append("Check channel imbalance")
    if low > -45:
        assessment.append("Elevated background or continuous programme")
    if len(impulses):
        assessment.append("Inspect isolated spikes")
    return dict(
        samples=n,
        channels=ch,
        rate=RATE,
        seconds=n / RATE,
        sample_peak_db=db(peaks).tolist(),
        rms_db=db(rms).tolist(),
        dc=(sums / n).tolist(),
        crest_db=(db(peaks) - db(rms)).tolist(),
        overload_samples=clips,
        correlation=correlation,
        noise_proxy_db=float(low),
        spread_db=float(high - low),
        silence_fraction=float(np.mean(np.array(levels) < -60)),
        rumble_db=float(db(median[15:46].max())),
        hum=hum,
        impulses=impulses,
        bursts=indicators,
        possible_breath_or_noise=candidates,
        spike_evidence=spikes[:96],
        levels_db=[round(level, 2) for level in levels],
        review=assessment or ["No strong measured warning"],
        unknown=["room decay", "codec damage", "speaker identity", "absolute SNR", "breath intent"],
    )


def decide(c, report, model):
    if c.bypass:
        return dict(provider="off", bands=[], dc=False, reason="Complete bypass")
    bands = []
    noisy = report["noise_proxy_db"] > -52 and report["spread_db"] > 8
    cutoff = c.highpass or (55 if c.adaptive and report["rumble_db"] > -42 else 0)
    if cutoff:
        bands.append(Band(mode="highpass", hz=cutoff))
    if c.hum:
        bands.extend(Band(mode="notch", hz=h["hz"], gain=-22, q=20) for h in report["hum"])
    provider = c.denoise
    if provider == "auto":
        provider = "wiener" if c.adaptive and noisy else "off"
    if not c.wet:
        provider = "off"
    return dict(
        provider=provider,
        bands=[b.model_dump() for b in bands] + [b.model_dump() for b in c.eq],
        dc=c.dc or (c.adaptive and max(map(abs, report["dc"])) > 0.003),
        neural_available=model,
        reason="Classical preference from fan control. Floor and spread heuristic. Confirm nonspeech."
        if c.denoise == "auto"
        else "Explicit selection",
        noisy=noisy,
        cutoff=cutoff,
    )


def frame_stack(x, i, count):
    # Each frame starts one hop before its center. Extra hops are discarded.
    part = x[max(0, i - HOP) : i + (count + 1) * HOP]
    pad = max(0, HOP - i)
    z = np.pad(part, ((pad, (count + 2) * HOP - len(part) - pad), (0, 0)))
    return np.lib.stride_tricks.sliding_window_view(z, 2 * HOP, axis=0)[::HOP].transpose(0, 2, 1)


WIN = np.sqrt(np.hanning(2 * HOP + 1)[:-1])[:, None]


def noise_estimate(x, c, levels):
    if c.noise:
        a, b = c.noise.start, c.noise.end
        if any(t.start < b and t.end > a for t in c.phrases):
            raise ValueError("Profile overlaps speech")
        if np.median(levels[a // HOP : b // HOP]) > np.percentile(levels, 25) + 4:
            raise ValueError("Profile too loud")
        indices = np.linspace(a + HOP, b - HOP, 64, dtype=int)
    else:
        quiet = np.argsort(levels)[: max(1, len(levels) // 5)]
        indices = quiet[:: max(1, len(quiet) // 100)][:100] * HOP
    frames = np.array([frame_stack(x, int(i), 1)[0] for i in indices])
    return np.median(abs(np.fft.rfft(frames * WIN, axis=1)) ** 2, axis=0)


def wiener(x, i, n, noise, wet):
    count = math.ceil(n / HOP)
    y = frame_stack(x, i, count)
    f = np.fft.rfft(y * WIN, axis=1)
    power = ndimage.uniform_filter1d(abs(f) ** 2, 5, axis=1)
    # Linked gain preserves stereo image.
    ratio = noise.mean(axis=1)[None, :] / np.maximum(1e-12, power.mean(axis=2))
    gain = ndimage.uniform_filter1d(np.clip(1 - 1.4 * ratio, 0.12, 1), 5, axis=1)
    y = np.fft.irfft(f * (1 - wet + wet * gain[:, :, None]), axis=1) * WIN
    return (y[:-1, HOP:] + y[1:, :HOP]).reshape(-1, x.shape[1])[:n]


def smooth(target, state, attack, release):
    # Ten-ms side-chain cells, interpolated back to the original sample grid.
    result = [state]
    for v in target:
        tau = attack if v > state else release
        state = v + (state - v) * math.exp(-10 / tau)
        result.append(float(state))
    return result


def envelope(values, n):
    return np.interp(np.arange(n), np.arange(len(values)) * HOP, values)[:, None]


def dynamics(values, c):
    above = np.asarray(values) - c.threshold
    if c.knee:
        excess = np.where(
            above <= -c.knee / 2,
            0,
            np.where(above >= c.knee / 2, above, (above + c.knee / 2) ** 2 / (2 * c.knee)),
        )
    else:
        excess = np.maximum(above, 0)
    return np.minimum(c.limit, excess * (1 - 1 / c.ratio))


def level_plan(c, stats):
    lev = np.asarray(stats["levels_db"])
    phrases = list(c.phrases)
    if not phrases and c.level:
        from .models import Span

        for i in range(0, len(lev), 80):
            phrases.append(Span(start=i * HOP, end=min(stats["samples"], (i + 80) * HOP)))
    out = []
    for p in phrases:
        v = lev[p.start // HOP : math.ceil(p.end / HOP)]
        live = v[v > max(-65, min(-38, stats["noise_proxy_db"] + 6))]
        if len(live) < 4:
            continue
        out.append([p.start, p.end, float(np.median(live))])
    if not out or not c.level:
        return []
    target = np.median([o[2] for o in out])
    return [[a, b, float(np.clip(0.8 * (target - v), -c.level, c.level))] for a, b, v in out]


def fade(a, b, start, n, ramp=720):
    at = np.arange(start, start + n)
    return np.clip(np.minimum(at - a, b - 1 - at) / min(ramp, max(1, (b - a) // 3)), 0, 1)[:, None]


def process(x, c, stats, plan, neural=None):
    ch = x.shape[1]
    for r in [*c.edits, *c.phrases, *([c.noise] if c.noise else [])]:
        if r.end > len(x):
            raise ValueError("Outside programme")
    if c.channels_db and len(c.channels_db) != ch:
        raise ValueError("Channel configuration")
    filt = Filter([Band(**b) for b in plan["bands"]], ch)
    noise = noise_estimate(x, c, stats["levels_db"]) if plan["provider"] == "wiener" else None
    gain = level_plan(c, stats)
    low = Filter([Band(mode="lowpass", hz=155)], ch)
    if c.ess:
        split = signal.butter(2, [c.ess.low, c.ess.high], btype="bandpass", fs=RATE, output="sos")
        state = np.zeros((len(split), 2, ch))
    out = audio("work.pcm", ch, "w+", len(x))
    prev = de = duck = 0.0
    trace = []
    costs = dict(spectral=0.0, dynamics=0.0)
    impulses = [(e.start, e.end) for e in c.edits if e.action == "click"]
    if c.clicks:
        impulses.extend(
            (j, j + 1)
            for j in stats["impulses"]
            if not any(t.start <= j < t.end for t in c.phrases)
        )
    for start, dry in blocks(x):
        Path("progress").write_text(str(start))
        n = len(dry)
        if c.bypass:
            out[start : start + n] = dry
            continue
        t = time.perf_counter()
        y = dry.copy()
        if noise is not None:
            y = wiener(x, start, n, noise, c.wet)
        if neural is not None:
            y = y * (1 - c.wet) + c.wet * neural[start : start + n]
        costs["spectral"] += time.perf_counter() - t
        t = time.perf_counter()
        for a, b in impulses:
            if a >= start + n or b <= start:
                continue
            if a <= 0 or b >= len(x):
                raise ValueError("Click needs two handles")
            lo, hi = max(start, a), min(b, start + n)
            u = (np.arange(lo, hi) - a + 1)[:, None] / (b - a + 1)
            y[lo - start : hi - start] = (1 - u) * x[a - 1] + u * x[b]
        if plan["dc"]:
            y -= np.array(stats["dc"])
        y *= amp(c.clip_db + np.asarray(c.channels_db or [0]))
        bass = low(y)
        for r in c.edits:
            if r.start >= start + n or r.end <= start:
                continue
            if r.action in ("gain", "breath", "plosive"):
                y += (
                    (bass if r.action == "plosive" else y)
                    * (amp(r.db) - 1)
                    * fade(r.start, r.end, start, n)
                )
        y = filt(y)

        def energy(z):
            return np.sqrt(
                np.mean(np.pad(z, ((0, -n % HOP), (0, 0))).reshape(-1, HOP, ch) ** 2, axis=(1, 2))
            )

        rms = energy(y)
        lev = db(rms)
        de_values = [0.0] * (len(lev) + 1)
        if c.ess:
            s = c.ess
            high, state = signal.sosfilt(split, y, axis=0, zi=state)
            target = np.where(
                lev > -55, np.clip(db(energy(high)) - lev - s.threshold, 0, s.reduction), 0
            )
            de_values = smooth(target, de, s.attack, s.release)
            de = de_values[-1]
            y += (amp(-envelope(de_values, n)) - 1) * high
        at = start + np.arange(len(lev)) * HOP
        voice = np.zeros(len(at), bool)
        for r in c.phrases:
            voice |= (at < r.end) & (at + HOP > r.start)
        reduction = np.where(
            voice, 0, c.expand * np.clip((min(-32, stats["noise_proxy_db"] + 9) - lev) / 12, 0, 1)
        )
        if c.tail and c.phrases:
            # Late-tail attenuation only after speech. Not blind reflection inversion.
            for r in c.phrases:
                reduction += np.where(
                    (at >= r.end + 2400) & (at < r.end + 19200) & (~voice) & (lev < -35), c.tail, 0
                )
        red = smooth(np.minimum(reduction, 9), duck, 100, 22)
        duck = red[-1]
        auto = np.full((n, 1), c.track_db, dtype=float)
        if gain and not c.phrases:
            # Interpolate between adjacent block centers without periodic gain resets.
            auto[:, 0] += np.interp(
                start + np.arange(n), [(a + b) / 2 for a, b, v in gain], [v for a, b, v in gain]
            )
        else:
            for a, b, v in gain:
                if a < start + n and b > start:
                    auto += fade(a, b, start, n, 2400) * v
        y *= amp(auto - envelope(red, n))
        comp = c.compressor
        reductions = [0.0] * (len(lev) + 1)
        if comp:
            reductions = smooth(dynamics(db(energy(y)), comp), prev, comp.attack, comp.release)
            prev = reductions[-1]
            y *= 1 - comp.mix + comp.mix * amp(comp.makeup - envelope(reductions, n))
        for r in c.edits:
            if r.action == "restore" and r.start < start + n and r.end > start:
                y += (dry - y) * fade(r.start, r.end, start, n)
        if not np.isfinite(y).all() or np.max(abs(y)) > 64:
            raise ValueError("Unstable output")
        out[start : start + n] = y
        costs["dynamics"] += time.perf_counter() - t
        trace.extend(
            [
                [int(a), float(d), float(g), float(v)]
                for a, d, g, v in zip(
                    at, de_values[1:], reductions[1:], auto[::HOP, 0], strict=True
                )
            ]
        )
    out.flush()
    return dict(automation=gain, trace=trace, clicks=impulses, curve=filt.curve(), costs=costs)
