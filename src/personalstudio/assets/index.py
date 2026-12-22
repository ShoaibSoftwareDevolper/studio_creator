"""library schema extension in the existing operational database."""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from personalstudio.acquisition.models import now
from personalstudio.core.serialization import canonical_json
from personalstudio.intelligence.service import Intelligence
from personalstudio.intelligence.source import pinned
from personalstudio.storage.cache import CacheStore

from .models import Annotation, AssetError, Record
from .search import document, words

DDL = (
    """CREATE TABLE IF NOT EXISTS asset_locations_v1(
        location TEXT UNIQUE, catalog TEXT UNIQUE, domain TEXT, path TEXT, name TEXT,
        sha TEXT, present INTEGER, seen TEXT, payload TEXT)""",
    "CREATE INDEX IF NOT EXISTS asset_scope_v1 ON asset_locations_v1(domain,present,sha)",
    """CREATE TABLE IF NOT EXISTS asset_runs_v1(
        job TEXT,domain TEXT,started TEXT,report TEXT, PRIMARY KEY(job,domain))""",
)
TABLE = "asset_locations_v1"
FTS = "asset_text_v1"


@dataclass(frozen=True)
class Root:
    path: Path
    scope: str
    client: str | None = None
    project: str | None = None

    @property
    def domain(self):
        return self.scope + ":" + (self.project or self.client or "shared")


def roots(service, scope, client, project):
    result = []
    if scope in ("global", "combined"):
        result.append(Root(Path("Assets"), "global"))
    if scope in ("client", "project", "combined") and client:
        c = service.org.resolve("client", client)
        if scope != "project":
            result.extend(Root(Path(c.path) / n, "client", c.id) for n in ("Assets", "Brand"))
        if scope != "client" and project:
            p = service.project(c.id, project)
            result.append(Root(Path(p.path) / "Assets", "project", c.id, p.id))
        elif scope == "project" or project:
            raise AssetError("SCOPE_INVALID", "Supply project in project or combined scope")
    elif scope != "global" or project or client:
        raise AssetError(
            "SCOPE_INVALID", "Use global or select a specific client and optional project"
        )
    return tuple(result)


def placeholders(items):
    return ",".join("?" for _ in items)


def initialize(db):
    with db.transaction() as c:
        for sql in DDL:
            c.execute(sql)
        try:
            c.execute("CREATE VIRTUAL TABLE temp.asset_probe USING fts5(t)")
        except sqlite3.OperationalError:
            return False
        exists = c.execute("SELECT 1 FROM sqlite_master WHERE name=?", (FTS,)).fetchone()
        if not exists:
            c.execute(
                "CREATE VIRTUAL TABLE asset_text_v1 USING fts5(body,tokenize='unicode61',prefix='2 3')"
            )
            for row in c.execute("SELECT rowid,payload FROM asset_locations_v1"):
                c.execute(
                    "INSERT INTO asset_text_v1(rowid,body) VALUES(?,?)",
                    (row[0], document(Record.model_validate_json(row[1]))),
                )
        return True


class Index(Intelligence):
    def __init__(self, root, scope="global", client=None, project=None, *, config=None):
        super().__init__(root, config=config)
        self.roots = roots(self, scope, client, project)
        self.domains = tuple(dict.fromkeys(r.domain for r in self.roots))
        self.where = f"domain IN ({placeholders(self.domains)})"
        self.cache = CacheStore(self.paths, quota_bytes=self.config.resources.cache_quota_bytes)
        self.fts = initialize(self.database)

    def authorize(self, r):
        for root in self.roots:
            if (r.scope, r.client_id, r.project_id) == (
                root.scope,
                root.client,
                root.project,
            ) and root.path in Path(r.path).parents:
                return root
        raise AssetError("SCOPE_INVALID", "Asset is outside the selected context")

    def records(self, *, tokens=(), scopes=(), condition="1", params=(), connection=None):
        if condition not in (
            "1",
            "location=?",
            "catalog=?",
            "sha=? AND domain=? AND present=1 AND path<>?",
        ):
            raise AssetError("SEARCH_INVALID", "Unsupported record filter")
        domains = tuple(d for d in self.domains if not scopes or d.partition(":")[0] in scopes)
        if not domains:
            return
        sql = f"SELECT payload FROM {TABLE} WHERE domain IN ({placeholders(domains)}) AND ({condition})"
        values = [*domains, *params]
        if tokens and self.fts:
            sql += f" AND rowid IN (SELECT rowid FROM {FTS} WHERE {FTS} MATCH ?)"
            values.append(" AND ".join('"' + t + '"*' for t in tokens))

        def stream(c):
            for n, row in enumerate(c.execute(sql, values)):
                if n >= 20000:
                    raise AssetError(
                        "LIMIT_EXCEEDED", "Narrow search scope or text to at most 20000 rows"
                    )
                r = Record.model_validate_json(row[0])
                self.authorize(r)
                if (
                    not tokens
                    or self.fts
                    or all(any(w.startswith(t) for w in words(document(r))) for t in tokens)
                ):
                    yield r

        if connection is not None:
            yield from stream(connection)
        else:
            with self.database.connect() as c:
                yield from stream(c)

    def get(self, catalog_id, connection=None):
        r = next(
            self.records(condition="catalog=?", params=(catalog_id,), connection=connection), None
        )
        if not r:
            raise AssetError("NOT_FOUND", "No such record in this scope. Rescan and check identity")
        return r

    def save(self, c, r, run=None):
        domain = self.authorize(r).domain
        r = Record.model_validate_json(r.model_dump_json())
        row = c.execute(
            """INSERT INTO asset_locations_v1 VALUES(?,?,?,?,?,?,?,?,?)
        ON CONFLICT(location) DO UPDATE SET catalog=excluded.catalog,sha=excluded.sha,
        seen=coalesce(excluded.seen,seen),present=excluded.present,payload=excluded.payload
        RETURNING rowid""",
            (
                r.location_id,
                r.catalog_id,
                domain,
                r.path,
                r.filename.casefold(),
                r.sha256,
                {"available": 1, "missing": 0, "blocked": -1}[r.availability],
                run,
                canonical_json(r),
            ),
        ).fetchone()[0]
        if self.fts:
            c.execute("DELETE FROM asset_text_v1 WHERE rowid=?", (row,))
            c.execute("INSERT INTO asset_text_v1(rowid,body) VALUES(?,?)", (row, document(r)))

    def annotation_path(self, r):
        return Path(".state/asset-notes") / r.catalog_id[:2] / (r.catalog_id + ".json")

    def notes(self, r):
        path = self.paths.read_path(self.annotation_path(r))
        if not path.exists():
            return []
        if path.stat().st_size > 2_000_000:
            raise AssetError("LIMIT_EXCEEDED", "Note history exceeds 2 MB")
        data = self.read_json(path)
        if (
            data["catalog_id"] != r.catalog_id
            or data["schema_version"] != 1
            or len(data["history"]) > 128
        ):
            raise AssetError("IDENTITY_MISMATCH", "Check durable annotation history")
        return data["history"]

    def hydrate(self, r):
        r.annotations = {}
        for event in self.notes(r):
            note = Annotation.model_validate(event["note"])
            r.annotations[note.origin] = note
        return r

    def annotate(self, catalog_id, note: Annotation):
        from personalstudio.core.serialization import canonical_json_bytes

        with self.database.transaction() as c:
            r = self.get(catalog_id, c)
            with pinned(self.paths, r.path, r.sha256, max_bytes=4 * 1024**3):
                history = self.notes(r)
                self.hydrate(r)
                merged = r.annotations.get(note.origin, Annotation(origin=note.origin)).model_dump()
                merged.update(note.model_dump(exclude_unset=True))
                r.annotations[note.origin] = Annotation.model_validate(merged)
                history.append(dict(at=now(), note=merged))
                data = canonical_json_bytes(
                    dict(schema_version=1, catalog_id=r.catalog_id, history=history)
                )
                if len(history) > 128 or len(data) > 2_000_000:
                    raise AssetError("LIMIT_EXCEEDED", "Note history is full")
                path = self.annotation_path(r)
                self.paths.ensure_directory(path.parent)
                self.paths.write_bytes(path, data, overwrite=True)
                self.save(c, r)
        return dict(catalog_id=r.catalog_id, annotations=r.model_dump()["annotations"])

    def status(self):
        import json

        with self.database.connect() as c:
            return {
                d: dict(
                    available=c.execute(
                        f"SELECT count(*) FROM {TABLE} WHERE domain=? AND present=1", (d,)
                    ).fetchone()[0],
                    latest=next(
                        (
                            json.loads(row[0])
                            for row in c.execute(
                                "SELECT report FROM asset_runs_v1 WHERE domain=? ORDER BY started DESC LIMIT 1",
                                (d,),
                            )
                        ),
                        None,
                    ),
                )
                for d in self.domains
            }

    def duplicates(self, *, names=False, limit=12, offset=0):
        if not 1 <= limit <= 50 or not 0 <= offset <= 1000:
            raise AssetError("SEARCH_INVALID", "Invalid page")
        column = "name" if names else "sha"
        groups = []
        with self.database.connect() as c:
            for key, n in c.execute(
                f"SELECT {column},count(*) FROM {TABLE} WHERE {self.where} AND present=1 GROUP BY {column} HAVING {'count(distinct sha)' if names else 'count(*)'}>1 ORDER BY 1 LIMIT ? OFFSET ?",
                (*self.domains, limit, offset),
            ):
                items = c.execute(
                    f"SELECT catalog,path,sha FROM {TABLE} WHERE {self.where} AND present=1 AND {column}=? ORDER BY path LIMIT 12",
                    (*self.domains, key),
                )
                groups.append(dict(key=key, count=n, locations=[dict(row) for row in items]))
        return dict(group_by=column, groups=groups)
