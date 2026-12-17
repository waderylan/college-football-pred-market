"""Check the local acquisition manifests before using downloaded archives."""

import json
from pathlib import Path


def check_sources(root: Path, inputs: dict) -> dict:
    checked, publisher = set(), set()
    unavailable = []

    def read(name):
        return json.loads((root / name).read_bytes())

    def check(name, digest, upstream=None, rows=None):
        entry = inputs.get(name)
        if not entry or not digest or entry["sha256"] != digest:
            raise ValueError(f"missing source or checksum mismatch: {name}")
        if upstream is not None:
            if digest != upstream:
                raise ValueError(f"publisher checksum mismatch: {name}")
            publisher.add(name)
        if rows is not None and entry.get("rows") != rows:
            raise ValueError(f"source row count mismatch: {name}")
        checked.add(name)

    for manifest in (
        "sportsdataverse/manifest.json",
        "sportsdataverse/betting_manifest.json",
        "ncaa/manifest.json",
        "rankings/manifest.json",
        "rankings/colley/manifest.json",
        "personnel/manifest.json",
        "availability/manifest.json",
        "markets/markets_manifest.json",
        "markets/winners/winner_history_manifest.json",
    ):
        data = read(manifest)
        files = data if isinstance(data, list) else data["files"]
        if not files:
            raise ValueError(f"empty acquisition manifest: {manifest}")
        for item in files:
            if item.get("status") == "unavailable":
                unavailable.append(item.get("path") or item["source_url"])
                continue
            path = (Path(manifest).parent / item["path"]).as_posix()
            check(
                path,
                item.get("sha256") or item["csv_sha256"],
                item.get("upstream_sha256"),
                item.get("rows") if path.endswith(".parquet") else None,
            )

    supplement = read("rankings/supplement_manifest.json")
    for item in [
        supplement["ncaa"],
        supplement["fivethirtyeight"],
        *supplement["massey"]["files"],
    ]:
        check("rankings/" + item["path"], item["sha256"])
    check("rankings/massey-kaggle.zip", supplement["massey"]["archive_sha256"])
    check(
        "rankings/" + supplement["ncaa"]["derived_path"],
        supplement["ncaa"]["derived_sha256"],
    )
    for folder, items in (
        ("derived", read("personnel/derived/manifest.json")["artifacts"].values()),
        ("roster_2025_26", [read("personnel/roster_2025_26/manifest.json")]),
    ):
        for item in items:
            check(
                f"personnel/{folder}/" + item["path"], item["sha256"], rows=item["rows"]
            )
    for path in sorted(root.glob("extras/*.zip")):
        check(
            path.relative_to(root).as_posix(), read(path.with_suffix(".json"))["sha256"]
        )
    check("weather/isd-history.csv", read("weather/sources.json")["sha256"])
    for info in sorted(root.glob("weather/*/*.json")):
        meta = read(info)
        check(
            info.with_suffix(".parquet").relative_to(root).as_posix(),
            meta["parquet_sha256"],
            rows=meta["rows"],
        )

    # A second or unlisted partition can otherwise inject rows through a glob.
    for name in inputs:
        if (
            name.startswith(
                (
                    "sportsdataverse/",
                    "ncaa/",
                    "rankings/",
                    "weather/asos/",
                    "weather/mos/",
                )
            )
            and name.endswith(".parquet")
            and name not in checked
        ):
            raise ValueError(f"unlisted source partition: {name}")
    return {
        "publisher_sha256": len(publisher),
        "acquisition_sha256": len(checked - publisher),
        "inventory_only": len(inputs) - len(checked),
        "reported_unavailable": unavailable,
    }
