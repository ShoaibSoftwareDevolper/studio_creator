"""Serialized local execution. Immutable decisions and receipts, replaceable progress."""

import fcntl
import re
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from personalstudio.core.atomic import directory_fd
from personalstudio.core.hashing import content_hash, hash_file
from personalstudio.core.serialization import canonical_json_bytes as encode
from personalstudio.core.serialization import loads_json
from personalstudio.editorial import preview, service
from personalstudio.editorial.speech import check, put, verified
from personalstudio.masking.store import inspect
from personalstudio.voice import service as voice

from . import profiles, sources
from .graph import LEVEL, graph, order, transition
from .models import Brief


def adapt(k):
    if k.startswith(("art-", "surface-", "assets-")):
        return "visual"
    if k in ("bed", "mix", "soundtrack") or k.startswith("cue-"):
        return "sound"
    if k in ("picture", "motion", "grade", "mux", "qa"):
        return "post"
    return "sources"


def engines(lib):
    base = Path(__file__).resolve().parent.parent
    common = dict(versions=lib.versions(), lock=hash_file(base.parents[1] / "uv.lock"))
    result = {}
    for name, groups in dict(
        sources=["editorial", "intelligence", "masking", "voice", "timeline"],
        visual=[
            "assets",
            "creation",
            "rendering",
            "typography",
            "scene",
            "animation",
            "compositing",
        ],
        sound=["mixing", "voice"],
        post=["color", "voice"],
    ).items():
        files = [base / "director" / (name + ".py"), base / "director" / "models.py"] + [
            p for g in groups for p in (base / g).rglob("*.py")
        ]
        if name == "post":
            files.append(base / "director" / "worker.py")
        if name == "visual":
            graphics = base.parents[1] / "graphics"
            files += [p for p in graphics.joinpath("src").rglob("*.ts*") if ".test." not in p.name]
            files += [graphics / "package-lock.json", graphics / "stamp.mjs"]
        result[name] = content_hash(
            [
                common,
                {str(p.relative_to(base.parents[1])): hash_file(p) for p in files if p.is_file()},
            ]
        )
    from shutil import which

    from personalstudio.editorial.speech import ENV, FILES, MODEL

    def file_identity(path):
        return hash_file(path) if path and Path(path).is_file() else None

    tool = content_hash(
        [
            file_identity(which("ffmpeg")),
            file_identity(which("ffprobe")),
            hash_file(base / "director/profiles.py"),
        ]
    )
    for name in result:
        result[name] = content_hash([result[name], tool])
    result["speech"] = content_hash(
        [
            result["sources"],
            file_identity(ENV / "uv.lock"),
            file_identity(ENV / "recognize.py"),
            *[file_identity(MODEL / f) for f in FILES],
        ]
    )
    result["enhance"] = content_hash(
        [result["sources"], file_identity(lib.paths.read_path(voice.MODEL))]
    )
    result["final"] = content_hash(
        [result["sources"], file_identity("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]
    )
    result["tracking"] = content_hash(
        [
            result["sources"],
            file_identity(
                lib.paths.read_path("models/vision/human_segmentation_pphumanseg_2023mar.onnx")
            ),
        ]
    )
    return result


def decisions(b, r):
    doc = b.model_dump(mode="json")
    doc.update(r.changes)
    targets = set(r.scenes)
    for s in doc["scenes"]:
        if s["id"] in targets:
            patch = r.scenes[s["id"]]
            check("id" not in patch, "Preserve scene ID")
            targets.remove(s["id"])
            s.update(patch)
    check(not targets, "Review unknown scene IDs")
    return Brief.model_validate_json(encode(doc))


def identities(b, files, versions, output=None):
    nodes = graph(b, files, output or profiles.Output().resolve(b))
    rows = {}
    for k in order(nodes):
        n = nodes[k]
        rows[k] = dict(
            state="PENDING",
            key=n.key(
                rows, versions.get("tracking" if k.startswith("mask-") else k, versions[adapt(k)])
            ),
            deps=n.deps,
            peak_estimate_mib=n.memory,
            level=n.level,
            optional_skip=n.skip,
        )
    return nodes, rows


class Director:
    def __init__(self, lib, p, client, project, event=None):
        self.lib, self.p = lib, p
        self.client, self.project = client, project
        self.event = event or threading.Event()
        self.base = Path(".state/director") / p.id
        self.results = {}
        self.owned = set()
        self.debug = None

    def report(self, run):
        """Findings have explicit evidence. Owner decisions remain separate."""
        flags = []
        for k, d in self.results.items():
            if k.startswith("art-"):
                for step in d["corrections"]:
                    if not step["accepted"]:
                        flags.append(
                            dict(
                                stage=k,
                                kind="title width",
                                evidence=step,
                                resolution=d["corrections"][-1],
                            )
                        )
            if d.get("lost"):
                flags.append(dict(stage=k, kind="tracking lost", frames=d["lost"]))
            if k == "qa":
                q = d["summary"]
                for key in ("black", "jumps", "freeze"):
                    if q[key] and (key != "freeze" or q[key] >= 12):
                        flags.append(dict(stage=k, kind=key, evidence=q[key]))
                if q["frames"] != self.b.scenes[-1].end:
                    flags.append(dict(stage=k, kind="check planned duration", frames=q["frames"]))
            if k in ("mix", "enhance"):
                summary = d["summary"]
                if v := summary.get("warnings", summary.get("issues")):
                    flags.append(dict(stage=k, kind="audio", evidence=v))
        if "qa" in self.results:
            run["findings"] = flags
            run["owner_review"] = self["qa"]["summary"]["review"]
            run["review"] = self["qa"]["folder"]
        return run

    def check(self):
        check(not self.event.is_set(), "Cancelled")

    def __getitem__(self, k):
        return self.results[k]

    @contextmanager
    def lock(self):
        with directory_fd(self.lib.paths.ensure_directory(".state/director")) as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                check(False, "Another director is active")
            yield

    def read(self, file, default=None):
        path = self.base / file
        return (
            loads_json(verified(self.lib, path))
            if self.lib.paths.read_path(path).exists()
            else default
        )

    def write(self, file, data):
        self.lib.paths.write_json(self.base / file, loads_json(encode(data)), overwrite=True)

    def save(self, group, data):
        h = content_hash(data)
        put(self.lib, self.base / group / h, encode(data))
        return h

    def get(self, group, h):
        check(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h), "Invalid revision or receipt")
        d = loads_json(verified(self.lib, self.base / group / h, h))
        check(d["project"] == self.p.id, "Different project")
        return d

    def head(self):
        return self.read("active.json", {}).get("revision")

    def load(self, rid=None):
        self.rid = rid or self.head()
        doc = self.get("decisions", self.rid)
        self.b = Brief.model_validate_json(encode(doc["brief"]))
        self.files = doc["files"]
        return doc

    def update(self, b=None, r=None, dry=False):
        with self.lock():
            parent = self.head()
            check(
                (not parent and b is not None) or (parent and r and r.parent == parent),
                "Supply current parent to revise",
            )
            previous = {}
            versions = engines(self.lib)
            if r:
                self.load(parent)
                previous = identities(self.b, self.files, versions)[1]
                if r.restore:
                    self.load(r.restore)
                b = decisions(self.b, r)
            check(
                (self.client, self.project) == (b.client, b.project),
                "Use the selected client and project names",
            )
            files = sources.selected(self.lib, self.p, b)
            if r and r.restore:
                check(files == self.files, "Restore requires the original inputs")
            rows = identities(b, files, versions)[1]
            changed = [
                k
                for k in previous.keys() | rows.keys()
                if previous.get(k, {}).get("key") != rows.get(k, {}).get("key")
            ]
            doc = dict(
                project=self.p.id,
                parent=parent,
                request=r,
                brief=b,
                files=files,
                changed=sorted(changed),
                approval=None,
            )
            if not dry:
                rid = self.save("decisions", doc)
                self.write("active.json", dict(revision=rid))
            return dict(
                revision=content_hash(doc),
                dry=dry,
                parent=parent,
                changed=sorted(changed),
                approval=None,
            )

    def memory(self, rid=None):
        if not self.head():
            return dict(next="brief", inventory=sources.inventory(self.lib, self.p))
        doc = self.load(rid)
        latest = self.read(Path("journal") / self.rid, {})
        current = sources.selected(self.lib, self.p, self.b)
        rows = latest.get("rows", {})
        return dict(
            revision=self.rid,
            parent=doc["parent"],
            active=self.head(),
            changed_sources=[k for k, v in self.files.items() if current.get(k) != v],
            brief=str(self.base / "decisions" / self.rid),
            objective=self.b.objective,
            feedback=(doc["request"] or {}).get("feedback"),
            pending=self.b.pending,
            last_run=latest.get("archive"),
            review=latest.get("review"),
            findings=latest.get("findings", [])[:16],
            approval=None,
            last=latest.get("last"),
            next=latest.get("next", "run"),
            state=latest.get("state", "NEW"),
            stages={
                k: {a: v for a, v in row.items() if a in ("state", "receipt", "reason", "reuse")}
                for k, row in rows.items()
            },
        )

    def verify(self, k, d):
        lib, p = self.lib, self.p
        if k == "raw" or k.startswith("reference-"):
            check(
                lib.verify_manifest(d["manifest"])["source_sha256"] == d["source"],
                "Source mismatch",
            )
        elif k == "speech":
            service.load_analysis(lib, p, d["analysis"])
        elif k == "edit":
            service.store(lib, p).get(d["revision"])
        elif k in ("simple", "voice", "final"):
            preview.verify(lib, p, d["job"], d["key"])
        elif k == "tracking" or k.startswith("mask-"):
            inspect(lib, d["revision"])
        elif k == "enhance":
            voice.verify(lib, p, d["job"], d["key"])
        elif adapt(k) == "visual":
            from .visual import verify

            verify(self, k, d)
        elif adapt(k) == "sound":
            from .sound import verify

            verify(self, k, d)
        elif adapt(k) == "post":
            voice.verify(lib, p, d["job"], d["key"], group="color" if k == "grade" else "director")
        elif k == "fusion" and d.get("manifest"):
            lib.verify_manifest(d["manifest"])

    def cached(self, k, key):
        h = self.read(Path("ready") / key)
        if not h:
            return None
        doc = self.get("receipts", h["sha"])
        check(doc["key"] == key and doc["name"] == k, "Invalid receipt")
        self.verify(k, doc["result"])
        self.results[k] = doc["result"]
        return h["sha"]

    def perform(self, n):
        from importlib import import_module

        return import_module("." + adapt(n.name), __package__).execute(self, n)

    def run(self, mode="full", stage=None, rid=None, dry=False, verify=False, output=None):
        with self.lock():
            self.load(rid)
            check(self.rid == self.head() or dry or verify, "Only run the current revision")
            versions = engines(self.lib)
            self.output = profiles.resolve(self, output or profiles.Output())
            nodes, rows = identities(self.b, self.files, versions, self.output)
            check(mode in LEVEL and (not stage or stage in nodes), "Unknown workflow mode or stage")
            wanted = set()

            def need(k):
                if k not in wanted:
                    wanted.add(k)
                    for dep in nodes[k].deps:
                        need(dep)

            for k, n in nodes.items():
                if stage == k if stage else n.level <= LEVEL[mode]:
                    need(k)
            journal = Path("journal") / self.rid
            prev = self.read(journal, {})
            run = dict(
                project=self.p.id,
                revision=self.rid,
                id=uuid.uuid4().hex,
                mode=mode,
                stage=stage,
                versions=versions,
                output=self.output,
                rows=rows,
                approval=None,
                state="RUNNING",
                next="resume",
                started=time.time(),
            )
            if dry:
                return dict(run, selected=sorted(wanted), state="DRY_RUN")
            if not verify:
                if prev.get("id"):
                    run["previous"] = prev.get("archive") or self.save("runs", prev)
                run["recovered"] = self.lib.jobs.recover_stale()
                if prev.get("state") == "RUNNING":
                    run["interrupted"] = self.save("runs", prev)

            def checkpoint():
                if not verify:
                    self.write(journal, run)

            current = sources.selected(self.lib, self.p, self.b)
            stale = [k for k, v in self.files.items() if current.get(k) != v]
            self.results = {}
            self.owned = set()
            for k, row in rows.items():
                if k not in wanted:
                    continue
                n = nodes[k]
                if self.event.is_set():
                    break
                if n.skip:
                    transition(row, "SKIPPED")
                    continue
                if any(rows[d]["state"] != "COMPLETED" for d in n.deps):
                    transition(row, "BLOCKED")
                    continue
                if n.level >= 2 and self.b.pending:
                    transition(row, "WAITING_OWNER")
                    continue
                inputs = [
                    n.settings.get("source"),
                    n.settings.get("local"),
                    *n.settings.get("inputs", []),
                    *n.settings.get("required", []),
                ]
                if any(v and v.get("path") in stale for v in inputs):
                    transition(row, "WAITING_INPUT")
                    row["reason"] = "Reconcile changed sources"
                    continue
                if any(v and v.get("sha") is None for v in inputs) or (
                    n.level >= 2
                    and any(not current.get("Assets/" + a) for a in self.b.required_assets)
                ):
                    transition(row, "WAITING_INPUT")
                    row["reason"] = "Select an existing authorized input and revise"
                    continue
                transition(row, "READY")
                t = time.monotonic()
                key = row["key"]
                try:
                    try:
                        h = self.cached(k, key)
                    except Exception:
                        transition(row, "STALE")
                        row["reason"] = "Invalid cache, inspect immutable evidence"
                        h = None
                    if h:
                        transition(row, "COMPLETED")
                        row.update(reuse=True, receipt=h)
                    elif verify:
                        if row["state"] == "READY":
                            transition(row, "STALE")
                        continue
                    else:
                        if k == "edit":
                            ancestor = self.rid
                            for _ in range(128):
                                ancestor = self.get("decisions", ancestor)["parent"]
                                if not ancestor:
                                    break
                                old = (
                                    self.read(Path("journal") / ancestor, {})
                                    .get("rows", {})
                                    .get("edit", {})
                                )
                                if old.get("receipt"):
                                    self.owned.add(
                                        self.get("receipts", old["receipt"])["result"]["revision"]
                                    )
                        if k == "edit":
                            timeline = service.store(self.lib, self.p)
                            if timeline.head_path.exists():
                                head = timeline.inspect_snapshot().manifest.revision
                                check(
                                    not timeline._approval(head),
                                    "Approved editorial work requires separate owner review",
                                )
                        self.lib.monitor.admit(
                            estimated_peak_bytes=n.memory * 1024**2,
                            estimated_scratch_bytes=990000000,
                        ).require()
                        transition(row, "RUNNING")
                        checkpoint()
                        out = loads_json(encode(self.perform(n)))
                        self.verify(k, out)
                        if any(inputs) and any(
                            v
                            and sources.selected(self.lib, self.p, self.b).get(v["path"])
                            != v["sha"]
                            for v in inputs
                        ):
                            transition(row, "STALE")
                            row["reason"] = "Source changed during execution"
                            continue
                        h = self.save(
                            "receipts",
                            dict(project=self.p.id, name=k, key=key, result=out, revision=self.rid),
                        )
                        self.write(Path("ready") / key, dict(sha=h))
                        self.results[k] = out
                        transition(row, "COMPLETED")
                        row.update(reuse=False, receipt=h)
                    run["last"] = k
                except (Exception, KeyboardInterrupt) as exc:
                    if self.debug:
                        self.debug(k, exc)
                    if isinstance(exc, KeyboardInterrupt):
                        self.event.set()
                    code = getattr(exc, "code", type(exc).__name__)
                    state = (
                        "CANCELLED"
                        if self.event.is_set()
                        else "WAITING_RESOURCE"
                        if row["state"] != "RUNNING"
                        or any(v in code for v in ["RESOURCE", "DISK", "MEMORY"])
                        else "FAILED"
                    )
                    if row["state"] == "RUNNING":
                        transition(row, state)
                    else:
                        transition(row, "WAITING_RESOURCE")
                    row.update(reason=code)
                finally:
                    row.update(seconds=round(time.monotonic() - t, 4))
                    checkpoint()
            run.update(stale=stale, finished=time.time())
            ok = not stale and all(rows[k]["state"] in ("COMPLETED", "SKIPPED") for k in wanted)
            run.update(
                state="CANCELLED" if self.event.is_set() else "COMPLETED" if ok else "INCOMPLETE",
                next=("owner review" if "qa" in self.results else "run")
                if ok
                else "revise inputs"
                if stale
                else "inspect and resume",
            )
            self.report(run)
            if not verify:
                run["archive"] = self.save("runs", run)
            checkpoint()
            return run
