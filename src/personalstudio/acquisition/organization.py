"""Typed user-facing records, fixed layouts, identity lookup and serialized updates."""

import fcntl
import os
import stat
import unicodedata
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from personalstudio.core.atomic import atomic_write_json, directory_fd
from personalstudio.core.paths import WorkspacePaths, validate_name
from personalstudio.core.serialization import loads_json

from .models import AcquisitionError, Profile, now

LIBRARIES = (
    "Personal",
    "Generated",
    "Downloaded",
    "Music/Personal",
    "Music/Downloaded",
    "SFX",
    "Fonts",
    "Textures",
    "LUTs",
    "Presets",
    "Images",
    "Videos",
    "Overlays",
    "Templates",
)
PROJECT_FOLDERS = (
    "Raw",
    "References",
    "Assets",
    "Project",
    "Previews",
    "Delivery",
    "Brief",
    "Music",
    "Feedback",
)


@contextmanager
def locked(paths):
    directory = paths.ensure_directory(".state")
    with directory_fd(directory) as parent:
        fd = os.open(
            "organization.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600, dir_fd=parent
        )
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise AcquisitionError("PUBLICATION_CONFLICT", "Unsafe operation lock")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


class Organization:
    def __init__(self, paths: WorkspacePaths):
        self.paths = paths

    def directory(self, relative):
        # This manager only calls this with fixed layouts or validated names.
        target = self.paths.read_path(relative)
        if not target.is_relative_to(self.paths.root):
            raise AcquisitionError("DOWNLOAD_DESTINATION_INVALID", "Destination outside workspace")
        with directory_fd(target, create=True):
            pass
        return target

    def read(self, path):
        path = self.paths.read_path(path)
        with directory_fd(path.parent) as parent:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 1_048_576:
                raise AcquisitionError("METADATA_INVALID", "Invalid metadata file")
            return loads_json(stream.read(1_048_577))

    def list(self, kind, client=None):
        if kind not in ("client", "project"):
            raise AcquisitionError("METADATA_INVALID", "Unknown organization kind")
        expected_client = None
        base = self.paths.root / "Clients"
        if kind == "project":
            expected_client = self.resolve("client", client)
            base = self.paths.root / expected_client.path / "Projects"
        if not base.exists():
            return []
        self.paths.read_path(base)
        results = []
        for folder in sorted(base.iterdir()):
            self.paths.read_path(folder)
            if not folder.is_dir():
                continue
            filename = "profile.json" if kind == "client" else "Project/project.json"
            try:
                value = Profile.model_validate(self.read(folder / filename))
                if (
                    value.kind != kind
                    or value.path != folder.relative_to(self.paths.root).as_posix()
                    or value.directory != folder.name
                ):
                    raise ValueError("identity/path mismatch")
                if value.client_id != (expected_client.id if expected_client else None):
                    raise ValueError("project/client identity mismatch")
                if any(item.id == value.id for item in results):
                    raise ValueError("duplicate stable identity")
                results.append(value)
            except (OSError, ValueError, ValidationError) as exc:
                raise AcquisitionError(
                    "METADATA_INVALID",
                    "Missing, moved or corrupt profile; restore metadata before continuing",
                ) from exc
        return results

    def resolve(self, kind, query, client=None):
        matches = [
            p
            for p in self.list(kind, client)
            if p.id == query or p.name.casefold() == str(query).casefold()
        ]
        if len(matches) != 1:
            raise AcquisitionError(
                f"{kind.upper()}_NOT_FOUND" if not matches else f"{kind.upper()}_NAME_CONFLICT",
                "Use a stable identifier or unambiguous name",
            )
        return matches[0]

    def create(self, kind, name, client=None):
        name = unicodedata.normalize("NFC", name)
        validate_name(name)
        with locked(self.paths):
            existing = [p for p in self.list(kind, client) if p.name.casefold() == name.casefold()]
            if len(existing) == 1:
                if kind == "project":
                    for child in PROJECT_FOLDERS:
                        self.directory(Path(existing[0].path) / child)
                return existing[0]
            parent = self.resolve("client", client) if kind == "project" else None
            base = Path(parent.path) / "Projects" if parent else Path("Clients")
            directory = name.replace(" ", "-")
            validate_name(directory)
            target = self.paths.read_path(base / directory)
            if target.exists():
                raise AcquisitionError(
                    "CLIENT_NAME_CONFLICT" if not parent else "PROJECT_NAME_CONFLICT",
                    "Directory already exists; no content adopted or overwritten",
                )
            value = Profile(
                kind=kind,
                name=name,
                directory=directory,
                path=(base / directory).as_posix(),
                client_id=parent.id if parent else None,
            )
            self.directory(value.path)
            for child in (
                PROJECT_FOLDERS if parent else ("Brand", "Assets", "References", "Projects")
            ):
                self.directory(Path(value.path) / child)
            filename = "Project/project.json" if parent else "profile.json"
            atomic_write_json(target / filename, value, overwrite=False)
            return value

    def update(self, kind, query, changes, client=None):
        allowed = {
            "notes",
            "archived",
            "brand",
            "delivery",
            "brief",
            "reference_notes",
            "status",
            "aspect",
            "resolution",
            "fps_num",
            "fps_den",
        }
        if not isinstance(changes, dict) or not set(changes) <= allowed:
            raise AcquisitionError(
                "METADATA_INVALID", "Identity, paths and revisions cannot be changed here"
            )
        with locked(self.paths):
            value = self.resolve(kind, query, client)
            value = Profile.model_validate({**value.model_dump(), **changes, "updated_at": now()})
            filename = "profile.json" if kind == "client" else "Project/project.json"
            atomic_write_json(self.paths.read_path(Path(value.path) / filename), value)
            return value

    def assets(self):
        return [
            str(self.directory(Path("Assets") / p).relative_to(self.paths.root)) for p in LIBRARIES
        ]

    def destination(self, client=None, project=None, role="Raw", library=None):
        if library is not None:
            if client or project or library not in LIBRARIES:
                raise AcquisitionError(
                    "DOWNLOAD_DESTINATION_INVALID", "Select one known global library or a project"
                )
            return self.directory(Path("Assets") / library), None
        if role not in ("Raw", "References", "Assets"):
            raise AcquisitionError(
                "DOWNLOAD_DESTINATION_INVALID",
                "Acquisition cannot write Delivery, Brand or Revisions",
            )
        p = self.resolve("project", project, client)
        return self.directory(Path(p.path) / role), p

    def validate(self, client, project):
        p = self.resolve("project", project, client)
        missing = [
            name
            for name in PROJECT_FOLDERS
            if not self.paths.read_path(Path(p.path) / name).is_dir()
        ]
        return {
            "project": p.model_dump(mode="json"),
            "missing_folders": missing,
            "valid": not missing,
        }
