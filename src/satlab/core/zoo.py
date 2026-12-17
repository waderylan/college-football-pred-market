"""Portable research catalog. No production alias or local training-data dependency."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from satlab.core.store import canonical_json

PREFIX = "window.ZOO = "


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def publish(directory: Path, catalog: dict, models: dict) -> None:
    """Write into an empty staging directory. The caller decides when to publish."""
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "models.zip"
    if archive.exists() or (directory / "catalog.js").exists():
        raise FileExistsError(directory)
    ids = [run["id"] for run in catalog["runs"]]
    if len(set(ids)) != len(ids) or set(ids) != models.keys() or not ids:
        raise ValueError("missing or duplicate model version")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as output:
        written = set()
        for run in catalog["runs"]:
            content = canonical_json(models[run["id"]]).encode()
            digest = checksum(content)
            if digest not in written:
                output.writestr(digest + ".json", content)
                written.add(digest)
            run.update(sha256=digest, bytes=len(content))
    catalog["archive_sha256"] = checksum(archive.read_bytes())
    (directory / "catalog.js").write_bytes(
        (PREFIX + canonical_json(catalog) + ";\n").encode()
    )
    verify(directory)


def read_catalog(directory: Path) -> dict:
    """Read the dashboard payload as data, without executing JavaScript."""
    source = (directory / "catalog.js").read_text(encoding="utf8").strip()
    if not source.startswith(PREFIX) or not source.endswith(";"):
        raise ValueError("invalid catalog payload")
    data = json.loads(source[len(PREFIX) : -1])
    ids = [item["id"] for item in data["runs"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("missing or duplicate run IDs")
    return data


def _read(archive, run):
    data = archive.read(run["sha256"] + ".json")
    if checksum(data) != run["sha256"] or len(data) != run["bytes"]:
        raise ValueError("model checksum mismatch")
    state = json.loads(data)
    if state["columns"] != run["features"] or state["algorithm"] != run["algorithm"]:
        raise ValueError("model definition mismatch")
    return state


def verify(directory: Path) -> dict:
    catalog = read_catalog(directory)
    path = directory / "models.zip"
    if checksum(path.read_bytes()) != catalog["archive_sha256"]:
        raise ValueError("archive checksum mismatch")
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(
            {run["sha256"] + ".json" for run in catalog["runs"]}
        ):
            raise ValueError("unexpected model files")
        for run in catalog["runs"]:
            _read(archive, run)
    return catalog


def load(directory: Path, run_id: str) -> dict:
    """Return a fitted state for satlab.models.portable.predict."""
    run = next((r for r in read_catalog(directory)["runs"] if r["id"] == run_id), None)
    if run is None:
        raise KeyError(run_id)
    with ZipFile(directory / "models.zip") as archive:
        return _read(archive, run)
