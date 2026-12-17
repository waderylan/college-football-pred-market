"""Build and verify local research tables from the archived downloads, offline."""

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from satlab.core import inventory, publication, store
from satlab.domains.cfb import archive, box, sources, weather
from satlab.markets import archive as markets

EVALUATION = (2007, 2010, 2013, 2016, 2019, 2022, 2025)
STRESS = 2020
TRAIN = (
    2004,
    2005,
    2006,
    2008,
    2009,
    2011,
    2012,
    2014,
    2015,
    2017,
    2018,
    2021,
    2023,
    2024,
)
KEY = ["season", "game_id"]


def folds(games: pl.DataFrame) -> pl.DataFrame:
    """Return candidate membership only. Fit-time availability is a separate filter."""
    expected = set(TRAIN) | set(EVALUATION) | {STRESS, 2026}
    if set(games["season"]) != expected:
        raise ValueError("missing or unexpected football seasons")
    if games["game_id"].null_count() or games["game_id"].n_unique() != games.height:
        raise ValueError("missing or duplicate game identity")
    time = pl.col("scheduled_utc")
    in_season = ((time.dt.year() == pl.col("season")) & (time.dt.month() >= 8)) | (
        (time.dt.year() == pl.col("season") + 1) & (time.dt.month() == 1)
    )
    if not games.select(in_season.fill_null(False).all()).item():
        raise ValueError("kickoff outside source season")
    parts = []
    for target in (*EVALUATION, STRESS):
        earlier = [s for s in TRAIN if s < target]
        role = "stress" if target == STRESS else "evaluation"
        part = games.filter(pl.col("season").is_in([*earlier, target])).select(
            pl.lit(target, pl.Int64).alias("evaluation_season"),
            *KEY,
            pl.when(pl.col("season") == target)
            .then(pl.lit(role))
            .otherwise(pl.lit("train"))
            .alias("role"),
            pl.col("season").is_in(earlier[-3:]).alias("recent_training_pool"),
        )
        parts.append(part)
    return pl.concat(parts).sort("evaluation_season", *KEY)


def spreads(lines: pl.DataFrame, games: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Retain numeric ESPN home spreads with no assumption of quote time."""
    if lines.n_unique(KEY) != lines.height or any(
        lines.select(KEY).null_count().row(0)
    ):
        raise ValueError("missing or duplicate betting key")
    home = pl.col("home_team_spread")
    valid = (
        (pl.col("odds_source") == "core_odds_api")
        & pl.col("game_spread_available")
        & home.is_finite()
        & (home.abs() == pl.col("game_spread").abs())
        & ((home == 0) | ((home < 0) == pl.col("home_favorite")))
    )
    data = lines.with_columns(valid.fill_null(False).alias("valid"))
    result = (
        data.filter("valid")
        .join(games.select(KEY), on=KEY, how="semi")
        .select(*KEY, "home_team_spread", "odds_source")
        .sort(*KEY)
    )
    return result, {
        "rows": result.height,
        "default": lines.filter(pl.col("odds_source") == "default").height,
        "missing_home_spread": lines["home_team_spread"].null_count(),
        "invalid_or_unavailable": lines.height - data["valid"].sum(),
        "outside_cohort": data["valid"].sum() - result.height,
        "timing": "Undated historical reference only. Totals omitted.",
    }


def _build(root: Path, out: Path, inputs: dict) -> dict:
    summary = {"sources": sources.check_sources(root, inputs)}
    for name, build in (
        ("football", archive.build_football),
        ("markets", markets.build_markets),
        ("weather", weather.build_weather),
    ):
        folder = out / name
        folder.mkdir()
        summary[name] = build(root, folder)
    games = pl.read_parquet(out / "football/games.parquet")
    (out / "box").mkdir()
    summary["box"] = box.build_box(root, out / "box", games)
    membership = folds(games)
    membership.write_parquet(out / "football/folds.parquet")
    summary["folds"] = (
        membership.group_by("evaluation_season", "role")
        .len()
        .sort("evaluation_season", "role")
        .to_dicts()
    )
    lines = pl.concat(
        [
            pl.read_parquet(p)
            for p in sorted(root.glob("sportsdataverse/espn_cfb_betting/*.parquet"))
        ],
        how="diagonal_relaxed",
    )
    clean, summary["espn_spreads"] = spreads(lines, games)
    clean.write_parquet(out / "markets/espn_undated_spreads.parquet")
    return summary


def recipe() -> dict:
    files = [
        Path(m.__file__)
        for m in (
            inventory,
            publication,
            store,
            archive,
            box,
            sources,
            markets,
            weather,
        )
    ]
    files.append(Path(__file__))
    return {
        "polars": pl.__version__,
        **{
            p.relative_to(Path(__file__).parents[2]).as_posix(): hashlib.sha256(
                p.read_text(encoding="utf8").encode()
            ).hexdigest()
            for p in files
        },
    }


def verified_tables(base: Path = Path(".local")) -> Path:
    return publication.verify(base / "data", base / "verified", recipe()) / "tables"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("--base", type=Path, default=Path(".local"))
    args = parser.parse_args()
    if args.action == "build":
        version = publication.publish(
            args.base / "data", args.base / "verified", recipe(), _build
        )
    else:
        version = verified_tables(args.base).parent
    data = json.loads((version / "manifest.json").read_bytes())
    print(version / "tables")
    print(
        f"{len(data['inputs'])} source files, {sum(v['bytes'] for v in data['inputs'].values())} bytes"
    )
    for name, meta in data["tables"].items():
        if "rows" in meta:
            print(name, meta["rows"])


if __name__ == "__main__":
    main()
