"""Clean weather observations and archived model forecasts without assigning games."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from satlab.core.contracts import ContractError

_UTC = pl.Datetime("us", "UTC")
_FIELDS = {
    "temperature_f": (-100, 140),
    "wind_speed_knots": (0, 150),
    "wind_direction_deg": (0, 360),
}
_ASOS = dict(zip(_FIELDS, ("tmpf", "sknt", "drct"), strict=True))
_MOS = dict(zip(_FIELDS, ("tmp", "wsp", "wdr"), strict=True))
_MOS_MISSING = dict(zip(_FIELDS, (999, 99, 990), strict=True))


def build_weather(root: Path, out: Path) -> dict:
    """Write separate UTC observation and forecast tables to an empty directory."""
    root, out = Path(root), Path(out)
    if not out.is_dir() or any(out.iterdir()):
        raise ContractError("weather_output_not_empty", "out")
    outputs = []
    try:
        with TemporaryDirectory(prefix="weather-", dir=out) as temporary:
            stage = Path(temporary)
            summaries = {}
            for source, name in (("asos", "observations"), ("mos", "forecasts")):
                summaries[name] = _build(root / "weather" / source, stage, source, name)
            for name in summaries:
                filename = f"{name}.parquet"
                destination = out / filename
                (stage / filename).rename(destination)
                outputs.append(destination)
        return summaries
    except (OSError, pl.exceptions.PolarsError) as exc:
        for path in outputs:
            path.unlink(missing_ok=True)
        raise ContractError("weather_storage", "out", 4) from exc


def _build(directory, stage, source, output):
    paths = sorted(directory.glob("*.parquet"))
    if not paths:
        raise ContractError("weather_no_partitions", source, 3)
    keys = (
        ["station", "observed_at"]
        if source == "asos"
        else ["station", "runtime", "forecast_at"]
    )
    time = keys[1]
    ranges = defaultdict(list)
    totals = Counter()
    partitions = []
    rows = 0
    for index, path in enumerate(paths):
        key = f"{source}/{path.name}"
        clean, counts = _clean(path, source, key)
        if clean.select(keys).is_duplicated().any():
            raise ContractError("duplicate_weather_key", key)
        _verify_ranges(clean, ranges, keys, key)
        local = stage / f"{source}-{index}.parquet"
        clean.write_parquet(local)
        partitions.append(local)
        bounds = clean.group_by("station").agg(
            pl.col(time).min().alias("start"), pl.col(time).max().alias("end")
        )
        for station, first, last in bounds.iter_rows():
            ranges[station].append((first, last, local))
        totals.update(counts)
        rows += clean.height
    pl.scan_parquet(partitions, glob=False).sink_parquet(stage / f"{output}.parquet")
    return {
        "rows": rows,
        "partitions": len(paths),
        "stations": len(ranges),
        **{
            kind: {name: totals[kind, name] for name in _FIELDS}
            for kind in ("invalid", "missing", "sentinels")
        },
    }


def _verify_ranges(frame, ranges, keys, key):
    time = keys[1]
    bounds = frame.group_by("station").agg(
        pl.col(time).min().alias("start"), pl.col(time).max().alias("end")
    )
    for station, first, last in bounds.iter_rows():
        for old_first, old_last, path in ranges[station]:
            if last < old_first or old_last < first:
                continue
            # An overlapping range can still hold disjoint exact keys.
            subset = pl.col("station") == station
            earlier = pl.scan_parquet(path, glob=False).filter(subset).select(keys)
            later = frame.lazy().filter(subset).select(keys)
            if earlier.join(later, on=keys, how="semi").limit(1).collect().height:
                raise ContractError("duplicate_weather_key", key)


def _clean(path, source, key):
    fields = _ASOS if source == "asos" else _MOS
    dates = (
        {"valid": "observed_at"}
        if source == "asos"
        else {"runtime": "runtime", "ftime": "forecast_at"}
    )
    names = ["station", *dates, *fields.values()]
    if source == "mos":
        names.append("model")
    schema = pl.read_parquet_schema(path)
    if set(names) - schema.keys():
        raise ContractError("weather_missing_columns", key)
    if schema["station"] != pl.String or any(
        not isinstance(schema[name], pl.Datetime) or schema[name].time_zone is None
        for name in dates
    ):
        raise ContractError("weather_invalid_key_type", key)
    frame = pl.read_parquet(path, columns=names)
    for name in ("station", *dates):
        if frame[name].null_count():
            raise ContractError("weather_null_key", f"{key}.{name}")
    if frame.select(pl.col("station").str.strip_chars().eq("").any()).item():
        raise ContractError("weather_invalid_station", key)
    if source == "mos":
        if not frame.select((pl.col("model") == "GFS").fill_null(False).all()).item():
            raise ContractError("weather_invalid_model", key)
        if frame.select((pl.col("ftime") <= pl.col("runtime")).any()).item():
            raise ContractError("weather_invalid_forecast_time", key)

    clean_columns = []
    checks = []
    for name, original in fields.items():
        raw = pl.col(original)
        value = raw.cast(pl.Float64, strict=False)
        low, high = _FIELDS[name]
        sentinel = (
            (value == _MOS_MISSING[name]).fill_null(False)
            if source == "mos"
            else pl.lit(False)
        )
        valid = (value.is_finite() & value.is_between(low, high) & ~sentinel).fill_null(
            False
        )
        clean_columns.append(pl.when(valid).then(value).otherwise(None).alias(name))
        checks.extend(
            [
                (raw.is_not_null() & ~valid).sum().alias(f"invalid:{name}"),
                raw.is_null().sum().alias(f"missing:{name}"),
                (raw.is_not_null() & sentinel).sum().alias(f"sentinels:{name}"),
            ]
        )
    counts = {
        tuple(name.split(":")): count
        for name, count in frame.select(checks).row(0, named=True).items()
    }
    result = frame.select(
        "station",
        *(["model"] if source == "mos" else []),
        *(
            pl.col(origin).dt.convert_time_zone("UTC").cast(_UTC).alias(target)
            for origin, target in dates.items()
        ),
        *clean_columns,
    )
    return result, counts
