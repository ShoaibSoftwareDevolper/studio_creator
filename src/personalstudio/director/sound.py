"""mix cues follow the final editorial clock. Picture studies use their own frame clock."""

from fractions import Fraction
from math import lcm
from pathlib import Path

from personalstudio.core.hashing import content_hash
from personalstudio.editorial.speech import check
from personalstudio.mixing import library, planning, service
from personalstudio.mixing.models import Event, Mix, frame
from personalstudio.voice import service as voice


def verify(c, k, d):
    if "asset" in d:
        check(library.live(c.lib, d["asset"]).sha256 == d["sha"], "Changed score source")
    if k == "mix":
        service.resolve(c.lib, c.p, d["job"], d["revision"])
    voice.verify(c.lib, c.p, d["job"], d["key"], group=d.get("group", "mix"))


def execute(c, n):
    lib, p, b, k = c.lib, c.p, c.b, n.name
    talk = b.kind == "dialogue"
    if k == "soundtrack":
        mix = c["mix"]

        def build(st):
            voice.transfer(
                lib,
                st,
                Path(mix["folder"]) / "Master.wav",
                st.path / "Master.wav",
                mix["files"]["Master.wav"],
            )
            st.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-n",
                    "-i",
                    "Master.wav",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-threads",
                    "1",
                    "-movie_timescale",
                    str(lcm(48000, Fraction(b.fps).numerator)),
                    "sound.m4a",
                ],
                label="encode soundtrack",
            )
            return ["sound.m4a"], {}

        return dict(
            voice.produce(
                lib,
                p,
                dict(
                    kind="score",
                    mix=mix["key"],
                    fps=b.fps,
                    engine=content_hash(Path(__file__).read_text()),
                ),
                build,
                c.event,
                group="director",
            ),
            group="director",
        )
    if k != "mix":
        generated = None
        if recipe := n.settings["recipe"]:
            generated = library.generate(lib, [recipe], event=c.event, project=p)
            path = generated["items"][0]["path"]
            sha = generated["items"][0]["sha"]
        else:
            path = Path(p.path) / "Assets" / b.sound.local
            sha = c.files["Assets/" + b.sound.local]
        r = library.register(lib, path)
        check(
            r.sha256 == sha and str(path).startswith(p.path + "/Assets/"),
            "Different soundtrack input",
        )
        row = library.analyze(lib, p, r.catalog_id, event=c.event)
        return dict(
            row,
            asset=r.catalog_id,
            sha=sha,
            generation=generated,
            license=n.settings.get("license"),
        )
    args = {}
    if talk:
        v = c["enhance"]
        args["binding"] = service.Binding(
            voice=v["job"], revision=v["audio_revision"], picture=c["final"]["job"]
        )
        samples = v["summary"]["source"]["converted"]
    else:
        samples = frame(b.scenes[-1].end, b.fps)
        args["study"] = dict(
            samples=samples, fps=b.fps, revision=content_hash([p.id, b.fps, samples])
        )
    cues = []
    events = []
    if "bed" in n.deps:
        bed = c["bed"]
        cues = planning.fit(
            bed["asset"],
            bed["summary"]["samples"],
            samples,
            start=frame(b.sound.music_start, b.fps),
            db=b.sound.level,
        )
    for scene in b.scenes:
        if scene.id in b.sound.effects:
            d = c["cue-" + scene.id]
            e = Event(id=scene.id, at=frame(scene.start + 10, b.fps), kind="title", priority=3)
            events.append(e)
            cues.append(
                planning.place(d["asset"], d["summary"], e, samples, db=-20 if talk else -13)
            )
    check(talk or cues, "Select an authorized bed or sound cue")
    mix = Mix(samples=samples, cues=cues, events=events, target=-20, ceiling=-4)
    return service.arrange(lib, p, mix, event=c.event, **args)
