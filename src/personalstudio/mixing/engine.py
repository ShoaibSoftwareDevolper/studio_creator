"""Fixed bus graph and bounded, sample-indexed controls. No implicit level matching."""

import json
import wave
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage, signal

from personalstudio.voice.dsp import amp, audio, db
from personalstudio.voice.models import Chain
from personalstudio.voice.worker import ff, master, meter

from .models import RATE as R
from .models import Mix

BUS = ("dialogue", "music", "sfx", "ambience")
CELL = 240


def curve(points, t, base=0):
    if not points:
        return base
    pos = np.array([p.at for p in points])
    val = np.array([p.value for p in points])
    k = np.maximum(0, np.searchsorted(pos, t, side="right") - 1)
    j = np.minimum(len(pos) - 1, k + 1)
    dur = np.maximum(1, pos[j] - pos[k])
    u = np.clip((t - pos[k]) / dur, 0, 1)
    hold = np.array([p.curve == "hold" for p in points])[k]
    smooth = np.array([p.curve == "smooth" for p in points])[k]
    u = np.where(hold, np.clip(1 - (pos[j] - t) / np.minimum(dur, 240), 0, 1), u)
    return val[k] + (val[j] - val[k]) * np.where(smooth | hold, u * u * (3 - 2 * u), u)


def fade(c, t):
    v = np.minimum(
        np.clip(t / max(1, c.fade_in - 1), 0, 1) if c.fade_in else 1,
        np.clip((c.length - 1 - t) / max(1, c.fade_out - 1), 0, 1) if c.fade_out else 1,
    )
    if c.law == "power":
        return np.sin(v * np.pi / 2)
    if c.law == "smooth":
        return v * v * (3 - 2 * v)
    return v


def controls(x, c, t, clip=False):
    if c.mute:
        return np.zeros((len(t), 2))
    vol = amp(c.db + (0 if c.bypass else curve(c.gain, t)))
    if clip:
        vol = vol * fade(c, t)
    p = np.clip(c.pan + (0 if c.bypass else curve(c.move, t)), -1, 1)
    if x.shape[1] == 1:
        theta = (p + 1) * np.pi / 4
        return np.column_stack((x[:, 0] * (vol * np.cos(theta)), x[:, 0] * (vol * np.sin(theta))))
    return np.column_stack(
        (
            x[:, 0] * vol * np.cos(np.maximum(0, p) * np.pi / 2),
            x[:, 1] * vol * np.cos(np.minimum(0, p) * np.pi / 2),
        )
    )


def duck(levels, spans, c):
    t = np.arange(len(levels)) * CELL
    live = np.zeros(len(t), bool)
    for a, b in spans:
        live |= (t < b) & (t + CELL > a)
    energy = np.clip((np.array(levels) - c.threshold) / 12, 0, 1)
    active = live | (energy > 0.6)
    if c.mode == "speech":
        trigger = np.maximum(live.astype(float), energy)
        before, after = c.ahead // 5, c.hold // 5
        width = before + after + 1
        trigger = ndimage.maximum_filter1d(
            trigger, width, origin=after - width // 2, mode="constant"
        )
    elif c.mode == "sidechain":
        trigger = energy
    else:
        trigger = np.zeros_like(energy)
    desired = trigger * c.depth
    for region in c.overrides:
        desired[(t >= region.start) & (t < region.end)] = region.amount
    v = 0.0
    gain = []
    for amount in np.minimum(-c.floor, desired):
        tau = c.attack if amount > v else c.release
        v = amount + (v - amount) * np.exp(-5 / tau)
        gain.append(float(v))
    return active, np.array(gain)


def writer(name, ch, n):
    f = wave.open(name + ".wav", "wb")
    f.setparams((ch, 3, R, n, "NONE", "PCM"))
    return f


def pcm24(y):
    if not np.isfinite(y).all() or np.max(abs(y)) >= 1:
        raise ValueError("Reduce bus levels before mastering")
    value = np.clip(np.rint(y * 8388608), -8388608, 8388607).astype("<i4")
    return value.view("u1").reshape(-1, 4)[:, :3].tobytes(), value


def stats(p, ch):
    return meter(p, ch, Path(p).stem + "-stats")


def render():
    start = perf_counter()
    data = json.loads(Path("config.json").read_text())
    mix = Mix.model_validate(data["mix"])
    n = mix.samples
    ch = mix.channels
    assets = {k: audio(a["file"], a["channels"]) for k, a in data["sources"].items()}
    dialog = None
    if data["dialogue"]:
        ff("-i", "stem.wav", "-f", "f32le", "dry.pcm")
        dialog = audio("dry.pcm", 1)
        if len(dialog) != n:
            raise ValueError("Stem clock")
    levels = []
    for i in range(0, n, R):
        d = dialog[i : i + R, 0].astype(float) if dialog is not None else np.zeros(min(n - i, R))
        levels.extend(
            db(
                np.sqrt((np.pad(d, (0, -len(d) % CELL)).reshape(-1, CELL) ** 2).mean(axis=1))
            ).tolist()
        )
    t = perf_counter()
    active, gain = duck(levels, data["phrases"], mix.duck)
    if (
        mix.dialogue.mute
        or mix.music.bypass
        or any(getattr(mix, k).solo for k in BUS[1:])
        and not mix.dialogue.solo
    ):
        gain.fill(0)
    times = {"duck": perf_counter() - t, "routing": 0.0, "stems": 0.0}
    files = {k: writer("SFX" if k == "sfx" else k.title(), ch, n) for k in (*BUS, "premaster")}
    prem = audio("premix.pcm", ch, "w+", n)
    energies = np.zeros((2, 4))
    counts = np.zeros(2)
    peaks = np.zeros(4)
    matrix = np.zeros((ch, ch))
    join = 0.0
    last = None
    err = 0
    boundaries = []
    history = []
    solo = any(getattr(mix, k).solo for k in BUS)
    selected = {c.route for c in mix.cues if c.solo}
    eq = signal.butter(2, [800, 4200], fs=R, btype="bandpass", output="sos")
    state = np.zeros((len(eq), 2, 2))
    for i in range(0, n, R):
        Path("progress").write_text(str(i))
        t = perf_counter()
        end = min(i + R, n)
        clock = np.arange(i, end)
        amount = np.interp(clock, np.arange(len(gain)) * CELL, gain)
        vector = amp(-amount)
        if last is not None:
            join = max(join, abs(float(vector[0]) - last))
        join = max(join, float(np.max(abs(np.diff(vector)), initial=0)))
        last = float(vector[-1])
        total = np.zeros((end - i, ch))
        reconstructed = np.zeros_like(total, dtype=np.int64)
        mask = active[clock // CELL]
        counts += np.array([(~mask).sum(), mask.sum()]) * ch
        for b, key in enumerate(BUS):
            bus = getattr(mix, key)
            y = np.zeros((len(clock), 2))
            if key == "dialogue" and dialog is not None:
                y[:] = dialog[i:end] / np.sqrt(2)
            for c in mix.cues:
                if c.route != key or (key in selected and not c.solo):
                    continue
                a = max(i, c.start)
                z = min(end, c.start + c.length)
                if z <= a:
                    continue
                pos = c.offset + a - c.start
                part = assets[c.asset][pos : pos + z - a]
                if len(part) != z - a:
                    raise ValueError("Missing cue tail")
                y[a - i : z - i] += controls(part, c, np.arange(a, z) - c.start, True)
            if solo and not bus.solo:
                y.fill(0)
            y = controls(y, bus, clock)
            if key == "music" and not bus.bypass:
                if mix.duck.mid_cut:
                    mid, state = signal.sosfilt(eq, y, axis=0, zi=state)
                    y += (
                        mid
                        * (
                            amp(-mix.duck.mid_cut * np.clip(amount / max(1, mix.duck.depth), 0, 1))
                            - 1
                        )[:, None]
                    )
                y *= vector[:, None]
            if key == "sfx" and not bus.bypass:
                y *= amp(-mix.duck.protect_fx * np.clip(amount / max(1, mix.duck.depth), 0, 1))[
                    :, None
                ]
            if ch == 1:
                y = y.sum(axis=1, keepdims=True) / np.sqrt(2)
            peaks[b] = max(peaks[b], float(np.max(abs(y))))
            energies[:, b] += [np.sum(y[~mask] ** 2), np.sum(y[mask] ** 2)]
            total += y
            write = perf_counter()
            payload, quant = pcm24(y)
            files[key].writeframesraw(payload)
            reconstructed += quant
            times["stems"] += perf_counter() - write
        matrix += total.T @ total
        payload, quant = pcm24(total)
        files["premaster"].writeframesraw(payload)
        err = max(err, int(np.max(abs(quant - reconstructed))))
        master_curve = (
            np.zeros(len(clock))
            if mix.master.bypass
            else mix.master.db + curve(mix.master.gain, clock)
        )
        prem[i:end] = total * np.broadcast_to(amp(master_curve), (len(clock),))[:, None]
        if mix.master.mute:
            prem[i:end] = 0
        boundaries.append(float(np.max(abs(total[0] - prem[i - 1]))) if i > 0 else 0.0)
        history.extend(np.max(abs(total), axis=1)[::4800].tolist())
        times["routing"] += perf_counter() - t
    for f in files.values():
        f.close()
    prem.flush()
    if err > 4:
        raise ValueError("Stem reconstruction")
    paths = ["premix.pcm"]
    pre = stats(paths[0], ch)
    comp = Chain(target=mix.target, ceiling=mix.ceiling, bypass=mix.master.bypass)
    boost = 0.0
    if not mix.master.bypass:
        if mix.target is not None and pre["integrated"] is not None:
            boost = min(12, mix.target - pre["integrated"])
        boost = min(boost, mix.ceiling - pre["guard_dbtp"] + 4)
    t = perf_counter()
    for attempt in range(3):
        reduction = master(prem, comp, boost, "Master.wav")
        path = f"post{attempt}.pcm"
        ff("-i", "Master.wav", "-f", "f32le", path)
        final = stats(path, ch)
        if final["guard_dbtp"] <= mix.ceiling or mix.master.bypass:
            break
        boost -= final["guard_dbtp"] - mix.ceiling + 0.2
    else:
        raise ValueError("Unsafe target")
    times.update(
        master=perf_counter() - t,
        meter=pre["seconds"] + final["seconds"],
        wall=perf_counter() - start,
    )
    issues = []
    if mix.target is not None and (
        final["integrated"] is None or abs(final["integrated"] - mix.target) > 0.5
    ):
        issues.append("Target conflict")
    if final["guard_dbtp"] > mix.ceiling:
        issues.append("Bypassed ceiling")
    if max(reduction) > 3:
        issues.append("Review strong limiting")
    correlation = float(matrix[0, -1] / max(1e-12, np.sqrt(matrix[0, 0] * matrix[-1, -1])))
    if correlation < -0.3:
        issues.append("Check mono cancellation")
    result = dict(
        times=times,
        issues=issues,
        levels=levels,
        active=active.astype(int).tolist(),
        duck=gain.tolist(),
        peak_gain_step=join,
        history=history,
        boundary_steps=boundaries,
        pre=pre,
        final=final,
        master_gain=boost,
        reduction=reduction,
        correlation=correlation,
        counts=counts.tolist(),
        bus_peak_db=db(peaks).tolist(),
        bus_rms=[
            db(np.sqrt(row / count)).tolist() if count else None
            for row, count in zip(energies, counts, strict=True)
        ],
        error_lsb=err,
    )
    Path("mix.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    render()
