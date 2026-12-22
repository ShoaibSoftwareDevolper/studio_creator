"""Local SQLite connection ownership and explicit transaction boundaries."""

from __future__ import annotations

import os
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from personalstudio.core.atomic import directory_fd
from personalstudio.core.errors import StorageError, WorkspacePathError
from personalstudio.core.paths import WorkspacePaths
from personalstudio.storage.migrations import migrate


class Database:
    """Operational database restricted to .state; no automatic job recovery on open.

    Connections are never shared across threads. DELETE rollback journaling avoids
    unqualified WAL behavior on the system SQLite build. FULL
    synchronous mode requests SQLite's durable commits; disk/controller guarantees
    still apply. Do not place .state on a network or cloud-synchronized filesystem.
    """

    def __init__(
        self,
        paths: WorkspacePaths,
        path: str | Path = ".state/operational.sqlite3",
        *,
        busy_timeout_ms: int = 5000,
    ) -> None:
        if type(busy_timeout_ms) is not int or not 0 <= busy_timeout_ms <= 60_000:
            raise StorageError(
                "Busy timeout must be an integer from 0 to 60000 ms.",
                operation="database.configure",
            )
        self.paths = paths
        self.path = paths.write_path(path)
        state_root = paths.root / ".state"
        if not self.path.is_relative_to(state_root) or self.path == state_root:
            raise WorkspacePathError(
                "Operational databases must be inside .state.", operation="database.configure"
            )
        self.busy_timeout_ms = busy_timeout_ms

    def _validate_paths(self) -> None:
        self.paths.write_path(self.path)
        for suffix in ("-wal", "-shm", "-journal"):
            self.paths.write_path(str(self.path) + suffix)
        if self.path.exists() and not self.path.is_file():
            raise StorageError(
                "Database destination is not a regular file.", operation="database.open"
            )
        if self.path.exists() and self.path.stat().st_nlink > 1:
            raise WorkspacePathError(
                "Hard-linked operational databases are not supported.", operation="database.open"
            )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a short-lived connection. Call initialize explicitly before use."""
        self._validate_paths()
        connection: sqlite3.Connection | None = None
        held_fd: int | None = None
        try:
            self.paths.ensure_directory(self.path.parent)
            self._validate_paths()
            # Precreate without following links; mode=rw prevents SQLite from
            # creating a newly substituted destination outside the workspace.
            with directory_fd(self.path.parent) as parent:
                held_fd = os.open(
                    self.path.name,
                    os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                    0o600,
                    dir_fd=parent,
                )
                expected = os.fstat(held_fd)
                if not stat.S_ISREG(expected.st_mode) or expected.st_nlink != 1:
                    raise WorkspacePathError("Database must be an unlinked regular file")
                connection = sqlite3.connect(
                    self.path.as_uri() + "?mode=rw",
                    uri=True,
                    timeout=self.busy_timeout_ms / 1000,
                    isolation_level=None,
                )
                # sqlite3 lacks the C API's SQLITE_OPEN_NOFOLLOW flag. Recheck
                # before executing any SQL, catching persistent substitution at
                # the SQLite open boundary. This is NOT an adversarial same-UID
                # filesystem sandbox or protection against swap-and-restore.
                self._validate_paths()
                current = os.stat(self.path.name, dir_fd=parent, follow_symlinks=False)
                parent_now = self.path.parent.stat()
                parent_held = os.fstat(parent)
                if (current.st_dev, current.st_ino, current.st_nlink) != (
                    expected.st_dev,
                    expected.st_ino,
                    1,
                ) or (parent_now.st_dev, parent_now.st_ino) != (
                    parent_held.st_dev,
                    parent_held.st_ino,
                ):
                    raise WorkspacePathError("Database path changed during connection opening")
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
            connection.execute("PRAGMA synchronous = FULL")
            yield connection
        except sqlite3.Error as error:
            raise StorageError(
                "Operational database operation failed.",
                operation="database.access",
                details={"sqlite_code": getattr(error, "sqlite_errorname", "SQLITE_ERROR")},
                retryable=(getattr(error, "sqlite_errorcode", 0) & 0xFF)
                in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED),
                next_step="Retry contention; inspect schema and disk health for persistent failures.",
            ) from error
        except OSError as error:
            raise StorageError(
                "Cannot access the operational database directory.",
                operation="database.open",
                details={"errno": error.errno},
            ) from error
        finally:
            if connection is not None:
                if connection.in_transaction:
                    connection.rollback()
                connection.close()
            if held_fd is not None:
                os.close(held_fd)

    def initialize(self) -> int:
        with self.connect() as connection:
            mode = connection.execute("PRAGMA journal_mode = DELETE").fetchone()[0]
            if str(mode).lower() != "delete":
                raise StorageError(
                    "The operational database could not enable rollback journaling.",
                    operation="database.initialize",
                )
            version = migrate(connection)
            connection.execute(
                "SELECT id,state,owner_token,owner_pid,lease_expires_at FROM jobs LIMIT 0"
            )
            connection.execute("SELECT job_id,sequence FROM job_events LIMIT 0")
            return version

    def schema_version(self) -> int:
        with self.connect() as connection:
            return int(connection.execute("PRAGMA user_version").fetchone()[0])

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        """A new connection and one transaction; any BaseException rolls it back."""
        with self.connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
                yield connection
                connection.commit()
            except BaseException:
                if connection.in_transaction:
                    connection.rollback()
                raise
