import hashlib
import json
import sqlite3
from contextlib import closing
from zipfile import ZIP_STORED, ZipFile

import polars as pl
import pytest

from satlab.core.inventory import inventory


def test_inventory_checks_local_data_and_ignores_work_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    parquet = source / "sample.parquet"
    pl.DataFrame({"year": [2004, 2025], "name": ["a", "b"]}).write_parquet(parquet)
    for name in (
        "research/report.txt",
        "scratch/file.csv",
        "scripts/config.json",
        "source/run.py",
        "source/working.parquet.part",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("excluded", encoding="utf-8")
    csv = source / "sample.csv"
    csv.write_bytes(b"year\n2025\n")
    report = inventory(tmp_path)
    assert set(report) == {"source/sample.parquet", "source/sample.csv"}
    assert report["source/sample.parquet"] == {
        "bytes": parquet.stat().st_size,
        "sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
        "integrity": "ok",
        "rows": 2,
        "schema": {"year": "Int64", "name": "String"},
    }
    assert json.loads(json.dumps(report)) == report
    with pytest.raises(NotADirectoryError):
        inventory(tmp_path / "missing")


def test_inventory_keeps_corrupt_entries_with_checksums(tmp_path):
    parquet = tmp_path / "sample.parquet"
    pl.DataFrame({"n": [7]}).write_parquet(parquet)
    archive = tmp_path / "sample.zip"
    with ZipFile(archive, "w", compression=ZIP_STORED) as zip_file:
        zip_file.writestr("value.txt", b"unique message")
    database = tmp_path / "sample.sqlite3"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE records (value TEXT NOT NULL)")
        connection.execute("INSERT INTO records VALUES ('a')")
    paths = (parquet, archive, database)
    before = inventory(tmp_path)
    assert all(before[path.name]["integrity"] == "ok" for path in paths)
    parquet.write_bytes(parquet.read_bytes()[:-8])
    archive.write_bytes(
        archive.read_bytes().replace(b"unique message", b"broken message")
    )
    database.write_bytes(database.read_bytes()[:99])
    after = inventory(tmp_path)
    for path in paths:
        event = after[path.name]
        assert event["integrity"] == "invalid"
        assert event["bytes"] == path.stat().st_size
        assert event["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert event["sha256"] != before[path.name]["sha256"]
    assert "value.txt" in after[archive.name]["error"]
