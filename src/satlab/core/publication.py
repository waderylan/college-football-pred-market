"""Immutable local table exports. These do not establish point-in-time availability."""

import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from satlab.core.inventory import inventory
from satlab.core.store import ID_PATTERN, canonical_json


def _checked(path: Path) -> dict:
    result = inventory(path)
    if not result:
        raise ValueError(f"empty directory {path}")
    for name, data in result.items():
        if data["integrity"] != "ok":
            raise ValueError(f"invalid file {name}: {data['error']}")
    return result


def _compare(label: str, expected: dict, actual: dict) -> None:
    if expected != actual:
        changed = sorted(
            key
            for key in expected.keys() | actual.keys()
            if expected.get(key) != actual.get(key)
        )
        raise ValueError(f"{label} changed ({len(changed)}): {changed[:5]}")


def _check_output(folder: Path, digest: str) -> dict:
    if not ID_PATTERN.fullmatch(digest) or folder.is_symlink():
        raise ValueError("invalid publication ID or path")
    raw = (folder / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("manifest checksum mismatch")
    data = json.loads(raw)
    _compare("tables", data["tables"], _checked(folder / "tables"))
    return data


def _recheck_sources(root: Path, expected: dict, label: str) -> None:
    # Identical bytes preserve the original schema, CRC and integrity checks.
    actual = inventory(root, hashes_only=True)
    _compare(
        label,
        {k: v["sha256"] for k, v in expected.items()},
        {k: v["sha256"] if v["integrity"] == "ok" else None for k, v in actual.items()},
    )


def verify(root: Path, home: Path, recipe: dict) -> Path:
    """Fail closed on drift, including missing or newly added source files."""
    digest = (home / "CURRENT").read_text(encoding="ascii").strip()
    folder = home / digest
    data = _check_output(folder, digest)
    _compare("recipe", data["recipe"], recipe)
    _recheck_sources(root, data["inputs"], "inputs")
    return folder


def publish(
    root: Path, home: Path, recipe: dict, build: Callable[[Path, Path, dict], dict]
) -> Path:
    """Validate both sides of a build before replacing the current pointer."""
    root, home = root.resolve(), home.resolve()
    if home.is_relative_to(root) or root.is_relative_to(home):
        raise ValueError("input and publication roots must be separate")
    inputs = _checked(root)
    home.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=home) as work:
        temp = Path(work)
        stage = temp / "version"
        tables = stage / "tables"
        tables.mkdir(parents=True)
        summary = build(root, tables, inputs)
        outputs = _checked(tables)
        _recheck_sources(root, inputs, "inputs during build")
        raw = canonical_json(
            {"recipe": recipe, "inputs": inputs, "tables": outputs, "summary": summary}
        ).encode()
        digest = sha256(raw).hexdigest()
        folder = home / digest
        (stage / "manifest.json").write_bytes(raw)
        if not folder.exists():
            stage.rename(folder)
        _check_output(folder, digest)
        pointer = temp / "CURRENT"
        pointer.write_text(digest + "\n", encoding="ascii")
        pointer.replace(home / "CURRENT")
        return folder
