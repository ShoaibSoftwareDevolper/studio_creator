"""Ordered, transactional operational-schema migrations (never creative content)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime

from personalstudio.core.errors import StorageError


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    statements: tuple[str, ...]


MIGRATIONS = (
    Migration(
        1,
        "persistent_jobs",
        (
            """CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN
                    ('QUEUED','RUNNING','SUCCEEDED','FAILED','CANCELLED','INTERRUPTED')),
                heavy INTEGER NOT NULL CHECK(heavy IN (0,1)),
                created_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                input_identity TEXT NOT NULL,
                metadata TEXT NOT NULL,
                artifacts TEXT NOT NULL DEFAULT '[]',
                error TEXT,
                attempt INTEGER NOT NULL DEFAULT 0 CHECK(attempt >= 0),
                owner_token TEXT,
                owner_pid INTEGER,
                owner_created_at REAL,
                owner_boot_time REAL,
                heartbeat_at REAL,
                lease_expires_at REAL,
                cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK(cancel_requested IN (0,1)),
                CHECK(state != 'RUNNING' OR
                    (owner_token IS NOT NULL AND owner_pid IS NOT NULL
                    AND owner_created_at IS NOT NULL AND owner_boot_time IS NOT NULL
                    AND heartbeat_at IS NOT NULL AND lease_expires_at IS NOT NULL))
            )""",
            """CREATE TABLE job_events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                previous_state TEXT,
                state TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '{}'
            )""",
        ),
    ),
    Migration(
        2,
        "job_claim_and_history_indexes",
        (
            "CREATE INDEX jobs_claim ON jobs(state, heavy, created_at, id)",
            "CREATE INDEX jobs_lease ON jobs(state, lease_expires_at)",
            "CREATE INDEX job_events_history ON job_events(job_id, sequence)",
        ),
    ),
)
SCHEMA_VERSION = MIGRATIONS[-1].version


def migrate(connection: sqlite3.Connection, migrations: tuple[Migration, ...] = MIGRATIONS) -> int:
    """Apply all outstanding steps in one transaction; rollback DDL and version together.

    The caller must use an autocommit-mode connection and must not already hold a
    transaction. Each statement is executed separately: executescript would change
    transaction boundaries. Custom migrations are useful for future upgrades/tests.
    """
    if [m.version for m in migrations] != list(range(1, len(migrations) + 1)):
        raise StorageError(
            "Migrations must be contiguous and ordered from version 1.",
            operation="database.migrate",
        )
    if connection.in_transaction:
        raise StorageError(
            "Migration requires a connection without an active transaction.",
            operation="database.migrate",
        )
    try:
        connection.execute("BEGIN IMMEDIATE")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if not 0 <= version <= len(migrations):
            raise StorageError(
                "Database schema version is unsupported.",
                operation="database.migrate",
                details={"version": version},
                next_step="Use the matching application version; do not reset the database.",
            )
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        if version == 0 and tables:
            raise StorageError(
                "Unversioned nonempty database cannot be adopted.", operation="database.migrate"
            )
        if version:
            if "schema_migrations" not in tables:
                raise StorageError(
                    "Database migration history is missing.", operation="database.migrate"
                )
            history = list(
                connection.execute("SELECT version, name FROM schema_migrations ORDER BY version")
            )
            expected = [(m.version, m.name) for m in migrations[:version]]
            if [tuple(row) for row in history] != expected:
                raise StorageError(
                    "Database migration history does not match its schema version.",
                    operation="database.migrate",
                )
        else:
            connection.execute("""CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL
            )""")
        for migration in migrations[version:]:
            for statement in migration.statements:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO schema_migrations VALUES (?, ?, ?)",
                (migration.version, migration.name, datetime.now(UTC).isoformat()),
            )
            connection.execute(f"PRAGMA user_version = {migration.version}")
        connection.commit()
        return len(migrations)
    except BaseException:
        if connection.in_transaction:
            connection.rollback()
        raise
