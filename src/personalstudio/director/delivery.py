"""Local release of a specifically selected dialogue review. Never overwrite a version."""

import ctypes
import os
import re
import sys
import uuid
from pathlib import Path

from personalstudio.acquisition.organization import locked
from personalstudio.core.atomic import directory_fd
from personalstudio.core.hashing import content_hash
from personalstudio.core.serialization import loads_json
from personalstudio.editorial.service import store
from personalstudio.editorial.speech import check, verified
from personalstudio.intelligence.models import Recipe
from personalstudio.intelligence.source import pinned
from personalstudio.voice.service import LIMIT, transfer

from .sources import selected

NAMES = ("Voice.wav", "Simple-Cuts.mp4", "Final-Edit.mp4")


def audit(d, path, doc):
    lib = d.lib
    with directory_fd(lib.paths.read_path(path)) as fd:
        check(set(os.listdir(fd)) == set(NAMES), "Unexpected package contents")
    with lib.operation(
        "delivery", content_hash(doc), Recipe(timeout=900, scratch_bytes=750000000), d.event
    ) as st:
        try:
            for name in NAMES:
                transfer(lib, st, path / name, st.path / name, doc["files"][name])
            lib.paths.write_json(st.path / "package.json", doc)
            st.run(
                [sys.executable, "-m", "personalstudio.director.inspect_package"],
                label="Decode local delivery",
            )
            result = loads_json(verified(lib, st.path / "inspection.json"))
            check(result["Final-Edit.mp4"]["audio"] == doc["audio"], "Final mix changed")
            for name in NAMES:
                with pinned(lib.paths, path / name, doc["files"][name]):
                    pass
            lib.jobs.succeed(st.job.id, st.job.owner_token)
            return result
        finally:
            lib.paths.delete_regenerable(st.path)


def verify(d, version):
    check(re.fullmatch("v[0-9]{3,8}", version), "Use v001 or another generated version")
    with d.lock(), locked(d.lib.paths):
        doc = d.get("packages", d.read(Path("versions") / version)["sha"])
        check(doc["version"] == version, "Version mismatch")
        d.load(doc["revision"])
        check(selected(d.lib, d.p, d.b) == d.files, "Restore selected inputs before verification")
        result = audit(d, Path(d.p.path) / "Delivery" / version, doc)
        check(result == doc["decode"], "Verification changed")
        return dict(
            doc,
            verified=True,
            editorial_approved=bool(store(d.lib, d.p)._approval(doc["editorial"])),
        )


def deliver(d, revision, output):
    check(
        re.fullmatch("[0-9a-f]{64}", revision) and revision == d.head(), "Specify active revision"
    )
    d.load(revision)
    check(d.b.kind == "dialogue", "Three files require dialogue")
    run = d.run(rid=revision, output=output)
    check(
        run["state"] == "COMPLETED" and "qa" in d.results, "Run and resolve incomplete review first"
    )
    qa = d["qa"]
    q = qa["summary"]
    lib = d.lib
    root = Path(d.p.path) / "Delivery"
    with d.lock(), locked(lib.paths), directory_fd(lib.paths.read_path(root)) as parent:
        check(
            d.head() == revision and selected(lib, d.p, d.b) == d.files,
            "Project changed during review",
        )
        found = os.listdir(parent)
        num = max([int(n[1:]) for n in found if re.fullmatch("v[0-9]{3,8}", n)], default=0) + 1
        while d.read(Path("versions") / f"v{num:03}"):
            num += 1
        check(num < 100000000, "Delivery numbering exhausted")
        version = f"v{num:03}"
        doc = dict(
            project=d.p.id,
            version=version,
            path=str(root / version),
            revision=revision,
            qa=run["rows"]["qa"]["receipt"],
            files={n: qa["files"][n] for n in NAMES},
            output=d.output,
            creative_approval=None,
            editorial_approved=bool(store(lib, d.p)._approval(q["editorial"])),
            **{
                k: q[k]
                for k in (
                    "editorial",
                    "frames",
                    "samples",
                    "audio",
                    "true_peak",
                    "loudness",
                    "black",
                    "freeze",
                    "jumps",
                    "review",
                )
            },
        )
        tmp = ".partial-" + uuid.uuid4().hex
        os.mkdir(tmp, 0o700, dir_fd=parent)
        with directory_fd(lib.paths.read_path(root / tmp)) as folder:
            for name, digest in doc["files"].items():
                with (
                    pinned(lib.paths, Path(qa["folder"]) / name, digest, max_bytes=LIMIT) as (
                        source,
                        _,
                    ),
                    os.fdopen(
                        os.open(
                            name,
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            0o600,
                            dir_fd=folder,
                        ),
                        "wb",
                    ) as dst,
                ):
                    while chunk := os.read(source, 1024 * 1024):
                        d.check()
                        dst.write(chunk)
                    dst.flush()
                    os.fsync(dst.fileno())
            os.fsync(folder)
            doc["decode"] = audit(d, root / tmp, doc)
            check(
                os.fstat(folder).st_ino == os.stat(tmp, dir_fd=parent, follow_symlinks=False).st_ino
                and set(os.listdir(folder)) == set(NAMES),
                "Staging directory changed",
            )
            d.write(Path("versions") / version, dict(sha=d.save("packages", doc)))
            # Linux RENAME_NOREPLACE prevents even an empty competing version being replaced.
            rename = ctypes.CDLL(None, use_errno=True).renameat2
            check(
                rename(parent, tmp.encode(), parent, version.encode(), 1) == 0,
                "Version conflict or unsupported filesystem",
            )
            os.fsync(parent)
        return dict(doc, verified=True)
