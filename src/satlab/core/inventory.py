"""Read-only checksums and format checks for a local data directory."""

import gzip
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import polars as pl

_WORK_DIRS = {"__pycache__", "scratch", "scripts", "tmp", ".tmp"}
_SCRIPT_SUFFIXES = {
    ".py",
    ".pyc",
    ".pyo",
    ".r",
    ".ps1",
    ".sh",
    ".bat",
    ".cmd",
    ".ipynb",
}
_TEMP_SUFFIXES = (
    ".part",
    ".partial",
    ".tmp",
    ".download",
    ".crdownload",
    "-wal",
    "-shm",
    "-journal",
    "~",
)
_BLOCK_SIZE = 1024 * 1024


def inventory(root: Path, *, hashes_only: bool = False) -> dict[str, dict]:
    """Return stable relative-path entries, retaining files that fail validation."""
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)

    entries = {}
    for directory, subdirectories, names in os.walk(root, onerror=_raise):
        folder = Path(directory)
        subdirectories[:] = sorted(
            name
            for name in subdirectories
            if name.casefold() not in _WORK_DIRS
            and not (folder == root and name.casefold() == "research")
            and not (folder / name).is_symlink()
        )
        for name in sorted(names):
            path = folder / name
            if (
                path.suffix.casefold() in _SCRIPT_SUFFIXES
                or name.casefold().endswith(_TEMP_SUFFIXES)
                or path.is_symlink()
                or not path.is_file()
            ):
                continue
            entries[path.relative_to(root).as_posix()] = _inspect(path, hashes_only)
    return dict(sorted(entries.items()))


def _raise(error):
    raise error


def _inspect(path: Path, hashes_only: bool) -> dict:
    entry = {"bytes": None, "sha256": None, "integrity": "ok"}
    try:
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            entry["bytes"] = before.st_size
            entry["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if not hashes_only:
            entry.update(_validate(path))
        after = path.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise ValueError("file changed while being checked")
    except (
        OSError,
        ValueError,
        RuntimeError,
        EOFError,
        BadZipFile,
        sqlite3.Error,
        pl.exceptions.PolarsError,
    ) as exc:
        entry.update(integrity="invalid", error=str(exc))
    return entry


def _validate(path: Path) -> dict:
    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        schema = pl.read_parquet_schema(path)
        rows = pl.scan_parquet(path, glob=False).select(pl.len()).collect().item()
        return {
            "rows": rows,
            "schema": {name: str(dtype) for name, dtype in schema.items()},
        }
    if suffix == ".zip":
        with ZipFile(path) as archive:
            broken = archive.testzip()
            if broken is not None:
                raise ValueError(f"ZIP checksum mismatch for member {broken!r}")
    elif suffix in (".sqlite", ".sqlite3", ".db"):
        with path.open("rb") as stream:
            if stream.read(16) != b"SQLite format 3\x00":
                raise ValueError("invalid SQLite header")
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as connection:
            if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite quick_check failed")
    elif suffix == ".pdf":
        with path.open("rb") as stream:
            if not stream.read(5) == b"%PDF-":
                raise ValueError("invalid PDF header")
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4096))
            if b"%%EOF" not in stream.read():
                raise ValueError("missing PDF end marker")
    elif suffix == ".json":
        with path.open(encoding="utf-8-sig") as stream:
            json.load(stream)
    elif suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            while stream.read(_BLOCK_SIZE):
                pass
    return {}
