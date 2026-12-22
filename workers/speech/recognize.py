"""Isolated CPU-only transcription. Input files are pinned by the parent."""

import json
import os
import wave
from importlib.metadata import version
from pathlib import Path
from time import perf_counter as clock

os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import get_speech_timestamps


def run():
    request = json.loads(Path("config.json").read_bytes())
    t = clock()
    with wave.open("analysis.wav") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (16000, 2, 1)
        n = wav.getnframes()
        assert 0 < n <= 300 * 16000
        audio = np.frombuffer(wav.readframes(n), dtype="<i2").astype("float32") / 32768
        assert len(audio) == n
    # The supervisor caps the analysis interval. The decoder uses Whisper's 30s windows.
    cells = audio[: n - n % 320].reshape(-1, 320)
    levels = np.rint(200 * np.log10(np.sqrt((cells * cells).mean(axis=1)) + 1e-6)).astype(int)
    loaded = clock()
    vad = get_speech_timestamps(
        audio,
        min_speech_duration_ms=request["min_voice"],
        min_silence_duration_ms=request["release"],
        speech_pad_ms=request["pad"],
        threshold=request["threshold"] / 100,
    )
    marked = clock()
    net = WhisperModel(
        "weights",
        device="cpu",
        compute_type="int8",
        cpu_threads=3,
        num_workers=1,
        local_files_only=True,
    )
    ready = clock()
    segments = []
    lang = request["language"]
    detected = None
    if vad:
        stream, info = net.transcribe(
            audio,
            task="transcribe",
            language=None if lang == "auto" else lang,
            word_timestamps=True,
            beam_size=3,
            condition_on_previous_text=False,
            temperature=0,
            without_timestamps=False,
        )
        lang = info.language
        detected = info.language_probability
        for i, seg in enumerate(stream):
            if i >= 1200:
                raise ValueError("Segment limit")
            segments.append(
                dict(
                    start=round(seg.start * 16000),
                    end=round(seg.end * 16000),
                    text=seg.text,
                    logp=seg.avg_logprob,
                    no_speech=seg.no_speech_prob,
                    words=[
                        dict(
                            start=round(w.start * 16000),
                            end=round(w.end * 16000),
                            text=w.word,
                            p=w.probability,
                        )
                        for w in seg.words or ()
                    ],
                )
            )
            Path("progress").write_text(str(i + 1))
    result = dict(
        rate=16000,
        samples=n,
        language=lang,
        detected_probability=detected if request["language"] == "auto" else None,
        segments=segments,
        speech=[[int(x["start"]), int(x["end"])] for x in vad],
        levels=levels.tolist(),
        floor=int(np.percentile(levels, 15)) if len(levels) else -1200,
        clipped=int((abs(audio) > 0.999).sum()),
        versions={k: version(k) for k in ("faster-whisper", "ctranslate2", "onnxruntime", "numpy")},
        seconds=dict(
            measure=loaded - t,
            vad=marked - loaded,
            model=ready - marked,
            recognition=clock() - ready,
        ),
    )
    Path("result.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    run()
