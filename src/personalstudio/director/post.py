"""Grade only the intended picture and copy the verified audio stream."""

import sys
from fractions import Fraction
from math import lcm
from pathlib import Path

from personalstudio.color import service
from personalstudio.color.models import Interpretation, Review, Source
from personalstudio.core.hashing import content_hash, hash_file
from personalstudio.core.serialization import loads_json
from personalstudio.editorial.speech import check, verified
from personalstudio.intelligence.source import pinned
from personalstudio.voice.service import produce, transfer


def execute(c, n):
    lib, p, b, k = c.lib, c.p, c.b, n.name
    talk = b.kind == "dialogue"
    if k == "grade":
        src = c[n.deps[0]]
        name = "edit.mp4" if talk else "picture.mp4"
        sha = src["files"][name]
        dest = service.STATE / p.id / "studies" / sha
        if not lib.paths.read_path(dest).exists():
            transfer(lib, c, Path(src["folder"]) / name, dest, sha)
        with pinned(lib.paths, dest, sha):
            pass
        source = Source(
            kind="study",
            id=sha,
            sha=sha,
            assume=Interpretation(reason="Internal controlled SDR YUV420p preview"),
        )
        return service.execute(
            lib,
            p,
            Review(
                source=source,
                grade=b.grade,
                still=0,
                quality="high" if c.output["quality"] == "high" else "balanced",
            ),
            event=c.event,
        )
    spec = dict(
        stage=k,
        output=c.output,
        parents=[c[x].get("key", content_hash(c[x])) for x in n.deps],
        parameters=n.settings,
        version=hash_file(__file__),
        worker=hash_file(Path(__file__).with_name("worker.py")),
        fps=b.fps,
    )

    def build(st):
        def take(key, name, dst):
            row = c[key]
            transfer(lib, st, Path(row["folder"]) / name, st.path / dst, row["files"][name])

        def audio():
            take("soundtrack", "sound.m4a", "reference.mp4")

        cfg = dict(
            fps=b.fps,
            size=c.output["size"],
            crf=c.output["crf"],
            sources=[],
            treatments={},
            overlays={},
            qa=k == "qa",
        )
        if k == "mux":
            audio()
            pic = n.deps[0]
            take(pic, "picture.mp4" if pic == "picture" else "Final-Edit.mp4", "picture.mp4")
            scale = lcm(48000, Fraction(b.fps).numerator)
            st.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-n",
                    "-threads",
                    "1",
                    "-i",
                    "picture.mp4",
                    "-i",
                    "reference.mp4",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-map_metadata",
                    "-1",
                    "-c",
                    "copy",
                    "-movie_timescale",
                    str(scale),
                    "-movflags",
                    "+faststart",
                    "Final-Edit.mp4",
                ],
                label="copy picture and sound",
            )
            return ["Final-Edit.mp4"], dict(audio=c["soundtrack"]["job"], picture=pic)
        names = []
        if k == "qa":
            audio()
            take("mux", "Final-Edit.mp4", "Final-Edit.mp4")
            pic = c["mux"]["summary"]["picture"]
            take(pic, "picture.mp4" if pic == "picture" else "Final-Edit.mp4", "picture.mp4")
            take("mix", "Master.wav", "Master.wav")
            names.extend(["Final-Edit.mp4", "review.jpg", "encoded.json"])
            cfg.update(
                duration=c["mix"]["spec"]["samples"],
                talk=talk,
                ceiling=-1,
                size=c.output["size"],
            )
            lib.paths.write_json(st.path / "delivery.json", cfg)
            if talk:
                for field in ["spine", "revision"]:
                    check(
                        c["simple"][field] == c["final"][field] == c["enhance"]["editorial"][field],
                        "Incompatible projections",
                    )
                take("simple", "edit.mp4", "Simple-Cuts.mp4")
                take("enhance", "voice.wav", "Voice.wav")
                names.extend(["Voice.wav", "Simple-Cuts.mp4"])
                if b.edit.captions:
                    take("final", "edited.vtt", "edited.vtt")
                    names.append("edited.vtt")
        else:
            names.append("picture.mp4")
            if talk:
                take("grade", "Final-Edit.mp4", "base.mp4")
                cfg["sources"].append(["base.mp4", c["grade"]["summary"]["frames"], False])
            for i, s in enumerate(b.scenes):
                if s.layout in ("footage", "insert"):
                    continue
                if talk:
                    check(s.end <= cfg["sources"][0][1], "Retarget artwork after trim")
                for j, part in enumerate(c["art-" + s.id]["parts"]):
                    a = part["artifact"]
                    name = f"layer{i}-{j}." + ("zip" if talk else "mp4")
                    transfer(lib, st, a["path"], st.path / name, a["content_sha256"])
                    if talk:
                        for z in range(j * 32, min((j + 1) * 32, s.end - s.start)):
                            cfg["overlays"][str(s.start + z)] = [
                                name,
                                f"{z:06}.png",
                                min(1, (z + 1) / 6, (s.end - s.start - z) / 8),
                            ]
                    else:
                        cfg["sources"].append([name, s.end - s.start, s.transition == "fade"])
                        treatment = {}
                        if s.layout == "folio":
                            surface = c["surface-" + s.id]
                            treatment["paper"] = f"surface{i}.png"
                            transfer(
                                lib,
                                st,
                                surface["file"],
                                st.path / treatment["paper"],
                                surface["sha"],
                            )
                        if s.mask:
                            sha = c["mask-" + s.id]["edge"]
                            treatment["mask"] = f"mask{i}.png"
                            treatment["hero"] = c["art-" + s.id]["hero"]
                            transfer(
                                lib,
                                st,
                                Path(".state/masks/png") / (sha + ".png"),
                                st.path / treatment["mask"],
                                sha,
                            )
                        cfg["treatments"][name] = treatment
        lib.paths.write_json(st.path / "director.json", cfg)
        st.run(
            [sys.executable, "-m", "personalstudio.director.worker"],
            label="decode review" if k == "qa" else "assemble plates",
        )
        result = loads_json(verified(lib, st.path / "checked.json"))
        if k == "qa":
            result.update(
                approval=None,
                review=[
                    "meaning and pacing",
                    "listen for masking and clicks",
                    "inspect captions and edges",
                    "rights and credits",
                ],
                editorial=c["edit"]["revision"] if talk else None,
            )
        return names + ["checked.json"], result

    return produce(lib, p, spec, build, c.event, group="director")
