from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from satlab.core.contracts import ContractError
from satlab.domains.cfb.weather import build_weather

START = datetime(2025, 9, 6, 12, tzinfo=UTC)


def _part(root, source, name, values):
    path = root / "weather" / source
    path.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(values).write_parquet(path / f"{name}.parquet")


def _asos(times, temperatures):
    return {
        "station": ["ABC"] * len(times),
        "valid": times,
        "tmpf": temperatures,
        "sknt": [0.0] * len(times),
        "drct": [360.0] * len(times),
    }


def _mos(runtime=START, valid=START + timedelta(hours=6), station="KABC", model="GFS"):
    return {
        "station": [station],
        "model": [model],
        "runtime": [runtime],
        "ftime": [valid],
        "tmp": ["999"],
        "wsp": ["99"],
        "wdr": ["990"],
    }


def test_weather_build_keeps_sources_separate_and_nulls_bad_readings(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    _part(
        tmp_path,
        "asos",
        "first",
        _asos([START, START + timedelta(hours=2)], ["215", "bad"]),
    )
    _part(tmp_path, "asos", "second", _asos([START + timedelta(hours=1)], ["65"]))
    _part(tmp_path, "mos", "one", _mos())
    summary = build_weather(tmp_path, out)
    observations = pl.read_parquet(out / "observations.parquet").sort("observed_at")
    forecasts = pl.read_parquet(out / "forecasts.parquet")
    assert observations["temperature_f"].to_list() == [None, 65.0, None]
    assert observations["wind_direction_deg"].to_list() == [360.0] * 3
    assert observations.schema["observed_at"] == pl.Datetime("us", "UTC")
    assert (
        forecasts.schema["runtime"]
        == forecasts.schema["forecast_at"]
        == pl.Datetime("us", "UTC")
    )
    assert forecasts.select(
        "temperature_f", "wind_speed_knots", "wind_direction_deg"
    ).row(0) == (None, None, None)
    assert "received_at" not in forecasts.columns
    assert summary["observations"]["invalid"]["temperature_f"] == 2
    assert summary["forecasts"]["sentinels"] == dict.fromkeys(
        ("temperature_f", "wind_speed_knots", "wind_direction_deg"), 1
    )


@pytest.mark.parametrize(
    ("defect", "code"),
    [
        ("duplicate", "duplicate_weather_key"),
        ("duplicate_partition", "duplicate_weather_key"),
        ("null_station", "weather_null_key"),
        ("wrong_model", "weather_invalid_model"),
        ("earlier_forecast", "weather_invalid_forecast_time"),
    ],
)
def test_weather_rejects_invalid_keys_without_publishing(tmp_path, defect, code):
    out = tmp_path / "out"
    out.mkdir()
    times = [START, START] if defect == "duplicate" else [START]
    _part(tmp_path, "asos", "first", _asos(times, [65] * len(times)))
    if defect == "duplicate_partition":
        _part(tmp_path, "asos", "second", _asos([START], [70]))
    mos = _mos(
        station=None if defect == "null_station" else "KABC",
        model="NAM" if defect == "wrong_model" else "GFS",
        valid=START if defect == "earlier_forecast" else START + timedelta(hours=6),
    )
    if defect == "null_station":
        mos["station"].append("KABC")
        for name in mos.keys() - {"station"}:
            mos[name].append(mos[name][0])
    _part(tmp_path, "mos", "one", mos)
    with pytest.raises(ContractError) as error:
        build_weather(tmp_path, out)
    assert error.value.code == code
    assert list(out.iterdir()) == []
