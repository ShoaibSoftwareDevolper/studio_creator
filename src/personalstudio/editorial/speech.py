"""Evidence rooted in an existing analysis manifest and a verified local checkpoint."""

import json
import os
from fractions import Fraction as F
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from personalstudio.core.hashing import content_hash, hash_file
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.intelligence.models import AnalysisError, Recipe
from personalstudio.intelligence.source import pinned
from personalstudio.timeline.sources import bind, q
from personalstudio.typography.captions import Cue, Document
from personalstudio.typography.subtitles import export

ROOT = Path(__file__).resolve().parents[3]
ENV = ROOT / "workers/speech"
MODEL = ROOT / "models/speech/tiny"
FILES = {
    "config.json": (2249, "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8"),
    "model.bin": (75538270, "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
    "tokenizer.json": (2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
    "vocabulary.txt": (459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
}
CACHE = Path(".state/editorial")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class Speech(Strict):
    language: Literal["auto", "en", "ur", "hi"] = "auto"
    min_voice: int = Field(ge=50, le=1000, default=120)
    release: int = Field(ge=60, le=1500, default=180)
    pad: int = Field(ge=0, le=300, default=50)
    threshold: int = Field(ge=15, le=90, default=45)


def check(ok, message):
    if not ok:
        raise AnalysisError("EDIT_INVALID", message)


def model_check():
    check((ENV / ".venv/bin/python").is_file(), "Sync workers/speech with its uv lock")
    for name, (size, digest) in FILES.items():
        p = MODEL / name
        check(
            p.is_file()
            and not p.is_symlink()
            and p.stat().st_size == size
            and hash_file(p) == digest,
            "Missing or damaged Tiny model. See docs/owner/manual.md",
        )
    return dict(
        model="Systran/faster-whisper-tiny",
        sha256=FILES["model.bin"][1],
        runtime=hash_file(ENV / "uv.lock"),
        engine=hash_file(ENV / "recognize.py"),
        device="cpu:int8",
        task="transcribe",
    )


def put(lib, p, data):
    from hashlib import sha256

    if lib.paths.read_path(p).exists():
        with pinned(lib.paths, p, sha256(data).hexdigest()):
            pass
    else:
        lib.paths.write_bytes(p, data)


def verified(lib, p, digest=None, limit=16_000_000):
    with pinned(lib.paths, p, digest, max_bytes=limit) as (fd, _):
        return os.pread(fd, limit, 0)


def document(data):
    audio = data["audio"]
    cues = []
    for s in data["phrases"]:
        cues.append(
            Cue(
                id=s["id"], start=q(F(s["start"], 16000)), end=q(F(s["end"], 16000)), text=s["text"]
            )
        )
    return Document(
        id="speech",
        language=data["language"],
        transcript=content_hash(data["segments"]),
        media_id=audio["media_id"],
        stream=audio["stream"],
        origin=audio["origin"],
        provenance="Faster Whisper Tiny. Estimated speech timings",
        status="ESTIMATED",
        cues=tuple(cues),
    )


def phrases(result):
    last = 0
    words = []
    groups = []
    for j, seg in enumerate(result["segments"]):
        group = []
        for i, x in enumerate(seg["words"]):
            text = x["text"].strip()
            a = max(last, x["start"])
            b = min(x["end"], result["samples"])
            if b <= a or not text:
                result["flags"].append(f"unresolved:s{j}w{i}")
                continue
            item = dict(
                id=f"s{j}w{i}",
                start=a,
                end=b,
                text=text,
                p=x["p"],
                review=x["p"] < 0.60 or seg["no_speech"] > 0.45,
            )
            words.append(item)
            group.append(item)
            last = b
            if text.endswith((".", "?", "!", "۔", "؟")) or len(group) >= 16:
                groups.append(group)
                group = []
        if group:
            groups.append(group)
    result["words"] = words
    result["phrases"] = [
        dict(
            id="p" + str(i),
            start=g[0]["start"],
            end=g[-1]["end"],
            text=" ".join(x["text"] for x in g),
            words=[x["id"] for x in g],
            review=any(x["review"] for x in g),
        )
        for i, g in enumerate(groups)
    ]


def transcribe(lib, project, manifest, config=Speech(), event=None, force=False):
    audio = bind(lib, project, "speech", manifest, "audio")
    info = lib.verify_manifest(lib.paths.read_path(manifest))
    check(
        info["measured"]["audio"]["sample_rate"] == 16000 and audio.first.num == 0,
        "Use full analysis 16 kHz analysis",
    )
    ident = dict(
        provider=model_check(),
        audio=audio.model_dump(mode="json"),
        config=config.model_dump(),
        adapter=hash_file(Path(__file__)),
    )
    key = content_hash(ident)
    path = CACHE / project.id / "analysis" / key
    index = path / "ready.json"
    if not force and lib.paths.read_path(index).exists():
        record = json.loads(verified(lib, index))
        job = lib.jobs.get(record["job"])
        check(
            job.kind == "speech"
            and job.input_identity == key
            and job.state == "SUCCEEDED"
            and job.artifacts == [record],
            "Uncommitted speech result",
        )
        data = json.loads(verified(lib, path / record["job"] / "speech.json", record["sha256"]))
        check(all(data[k] == v for k, v in ident.items()), "Analysis identity changed")
        return data
    lib.monitor.admit(
        estimated_peak_bytes=768 * 1024**2, estimated_scratch_bytes=160000000
    ).require()
    with lib.operation("speech", key, Recipe(timeout=900, scratch_bytes=160000000), event) as st:
        try:
            wav = next(x for x in info["artifacts"] if x["name"] == "analysis.wav")
            lib.paths.write_bytes(
                st.path / "analysis.wav",
                verified(lib, lib.artifact(info, "analysis.wav"), wav["sha256"]),
            )
            lib.paths.write_json(st.path / "config.json", config)
            for n, (size, digest) in FILES.items():
                import hashlib

                model = (MODEL / n).read_bytes()
                check(
                    len(model) == size and hashlib.sha256(model).hexdigest() == digest,
                    "Changed weights",
                )
                lib.paths.write_bytes(st.path / "weights" / n, model)
                del model
            st.run([str(ENV / ".venv/bin/python"), "-I", str(ENV / "recognize.py")], label="speech")
            data = json.loads(verified(lib, st.path / "result.json"))
            data.update(
                **ident,
                key=key,
                job=st.job.id,
                flags=[],
                workers=st.telemetry,
                scratch=st.peak_scratch_bytes,
            )
            phrases(data)
            folder = path / st.job.id
            data["folder"] = str(folder)
            put(lib, folder / "speech.json", encode(data))
            put(
                lib,
                folder / "transcript.txt",
                (
                    "\n".join(
                        f"{s['id']} {s['start'] / 16000:.3f} {s['text']}" for s in data["phrases"]
                    )
                    + "\n"
                ).encode(),
            )
            record = dict(
                job=st.job.id, sha256=hash_file(lib.paths.read_path(folder / "speech.json"))
            )
            st.check()
            lib.jobs.succeed(st.job.id, st.job.owner_token, artifacts=[record])
            lib.paths.write_json(index, record, overwrite=force)
            return data
        finally:
            lib.paths.delete_regenerable(st.path)


def subtitles(lib, data):
    doc = document(data)
    for fmt in ("srt", "vtt"):
        result = export(doc, fmt)
        put(
            lib,
            Path(data["folder"]) / ("transcript." + fmt),
            result.encode() if isinstance(result, str) else result,
        )
