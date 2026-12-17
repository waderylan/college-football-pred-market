"""Read-only local queries over the verified football research archive."""

from datetime import datetime
from math import isfinite
from pathlib import Path

import numpy as np
import polars as pl

from satlab.core.contracts import ContractError
from satlab.domains.cfb import batch, possessions, replay

KEY = ["season", "game_id"]
_PARTICIPANTS = [*KEY, "home_id", "away_id"]
_PLAYER_KEY = [*KEY, "team_id", "athlete_id"]
_CATEGORY_LABELS = {
    "drive": possessions.DRIVE_CLASSES,
    "passer": {0: "other candidate", 1: "primary passer"},
}


def _path_filter(value, name, *, optional=False):
    if value is None and optional:
        return
    if type(value) is not int or not 0 < value < 2**63:
        raise ContractError("invalid_filter", name)


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, float):
        return value if isfinite(value) else None
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _read(path, key, *, predicate=None, columns=None):
    try:
        lazy = pl.scan_parquet(path)
        if predicate is not None:
            lazy = lazy.filter(predicate)
        return (lazy if columns is None else lazy.select(columns)).collect()
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise ContractError("explorer_read_failed", key, 4) from exc


def _numeric(frame, names):
    expressions = []
    for name in names:
        if not (frame.schema[name].is_numeric() or frame.schema[name] == pl.Boolean):
            raise ContractError("invalid_feature_dtype", name, 4)
        value = pl.col(name).cast(pl.Float64)
        expressions.append(pl.when(value.is_finite()).then(value).alias(name))
    return frame.with_columns(*expressions)


def _histogram(values, minimum, maximum):
    if minimum is None:
        return []
    if minimum == maximum:
        return [{"low": minimum, "high": maximum, "n": len(values)}]
    edges = sorted({minimum * (1 - t) + maximum * t for t in np.linspace(0, 1, 13)})
    counts, _ = np.histogram(values, bins=edges)
    return [
        {"low": float(edges[i]), "high": float(edges[i + 1]), "n": int(count)}
        for i, count in enumerate(counts)
    ]


class Explorer:
    """Browse keyed game facts and allowed numeric inputs without changing data."""

    def __init__(self, tables: Path, root: Path, output: Path):
        self._tables = Path(tables)
        self._root = Path(root)
        self._output = Path(output)
        self._names = {
            task: sorted(
                {column for _, columns in models.values() for column in columns}
            )
            for task, models in batch.variants().items()
        }
        self._games = self._load_games()
        self._indexed = {
            row["game_id"]: row for row in self._games.iter_rows(named=True)
        }
        if len(self._indexed) != self._games.height:
            raise ContractError("invalid_explorer_games", "duplicate game ID", 4)
        self._teams = self._team_lookup()

    def _load_games(self):
        folder = self._tables / "football"
        games = _read(
            folder / "games.parquet", "games", columns=[*_PARTICIPANTS, "scheduled_utc"]
        )
        labels = _read(
            folder / "labels.parquet",
            "labels",
            columns=[*KEY, "home_score", "away_score"],
        )
        coverage = _read(folder / "coverage.parquet", "coverage")
        if "ncaa_confirmed" not in coverage.columns:
            coverage = coverage.with_columns(pl.lit(False).alias("ncaa_confirmed"))
        schedule = _read(
            self._root / "sportsdataverse/espn_cfb_schedules/*.parquet",
            "schedule",
            columns=[*_PARTICIPANTS, "home_team", "away_team", "neutral_site"],
        )
        # The unified archive covers neutral-site bowls missing in early ESPN years.
        if (self._root / "rankings/cfb_schedules").is_dir():
            sites = _read(
                self._root / "rankings/cfb_schedules/*.parquet",
                "neutral",
                columns=[*_PARTICIPANTS, "neutral_site"],
            ).rename({"neutral_site": "_unified"})
            schedule = (
                schedule.join(sites, on=_PARTICIPANTS, how="left", validate="1:1")
                .with_columns(
                    pl.coalesce("_unified", "neutral_site").alias("neutral_site")
                )
                .drop("_unified")
            )
        try:
            return (
                games.join(labels, on=KEY, how="left", validate="1:1")
                .join(schedule.unique(), on=_PARTICIPANTS, how="left", validate="1:1")
                .join(
                    coverage.select(*KEY, "play_rows", "drive_rows", "ncaa_confirmed"),
                    on=KEY,
                    how="left",
                    validate="1:1",
                )
                .with_columns(
                    pl.col("scheduled_utc").alias("kickoff"),
                    pl.coalesce("home_team", pl.col("home_id").cast(pl.String)).alias(
                        "home"
                    ),
                    pl.coalesce("away_team", pl.col("away_id").cast(pl.String)).alias(
                        "away"
                    ),
                    pl.col("neutral_site").fill_null(False).alias("neutral"),
                    pl.col("play_rows").fill_null(0).alias("plays"),
                    pl.col("drive_rows").fill_null(0).alias("drives"),
                    pl.col("ncaa_confirmed").fill_null(False),
                )
                .select(
                    "game_id",
                    "season",
                    "kickoff",
                    "home",
                    "away",
                    "home_id",
                    "away_id",
                    "home_score",
                    "away_score",
                    "neutral",
                    "plays",
                    "drives",
                    "ncaa_confirmed",
                )
                .sort("kickoff", "game_id")
            )
        except pl.exceptions.PolarsError as exc:
            raise ContractError("invalid_explorer_games", "games", 4) from exc

    def _team_lookup(self):
        rows = {}
        for game in self._games.iter_rows(named=True):
            rows[game["home_id"]] = game["home"]
            rows[game["away_id"]] = game["away"]
        return [
            {"id": key, "name": rows[key]}
            for key in sorted(rows, key=lambda key: (rows[key].casefold(), key))
        ]

    def _cohort(self, season, team):
        _path_filter(season, "season", optional=True)
        _path_filter(team, "team", optional=True)
        selected = self._games
        if season is not None:
            selected = selected.filter(pl.col("season") == season)
        if team is not None:
            selected = selected.filter(
                (pl.col("home_id") == team) | (pl.col("away_id") == team)
            )
        return selected

    def teams(self) -> list[dict]:
        return [row.copy() for row in self._teams]

    def games(self, season: int, team: int | None = None) -> list[dict]:
        _path_filter(season, "season")
        return _plain(self._cohort(season, team).to_dicts())

    def _game_features(self, predicate):
        path = self._output / "margin.parquet"
        if not path.is_file():
            return {}
        frame = _read(path, "margin", predicate=predicate)
        columns = [
            column for column in self._names["margin"] if column in frame.columns
        ]
        if frame.height > 1:
            raise ContractError("invalid_explorer_games", "margin", 4)
        return (
            _numeric(frame, columns).select(columns).row(0, named=True)
            if frame.height and columns
            else {}
        )

    def _player_names(self, players, season, predicate):
        path = (
            self._root
            / f"sportsdataverse/espn_cfb_player_box/player_box_{season}.parquet"
        )
        if players.is_empty() or not path.is_file():
            return players.with_columns(pl.lit(None, pl.String).alias("athlete_name"))
        public = _read(
            path,
            "athlete_names",
            predicate=predicate,
            columns=[*_PLAYER_KEY, "athlete_name"],
        )
        names = (
            public.with_columns(pl.col("athlete_name").str.strip_chars())
            .filter(
                pl.col("athlete_name").is_not_null() & (pl.col("athlete_name") != "")
            )
            .group_by(_PLAYER_KEY)
            .agg(
                pl.when(pl.col("athlete_name").n_unique() == 1)
                .then(pl.col("athlete_name").first())
                .otherwise(None)
                .alias("athlete_name")
            )
        )
        return players.join(names, on=_PLAYER_KEY, how="left", validate="m:1")

    def _predictions(self, season, game_id):
        results = []
        for path in sorted(
            (self._output / "predictions/margin" / str(season)).glob("*/*.parquet")
        ):
            selected = _read(
                path, "margin_predictions", predicate=pl.col("game_id") == game_id
            )
            if selected.height:
                row = selected.row(0, named=True)
                results.append(
                    {
                        "model": path.stem,
                        "pool": path.parent.name,
                        "predicted_margin": row["prediction"],
                        "win_probability": row["win_probability"],
                        "error": abs(row["target"] - row["prediction"]),
                    }
                )
        return results

    def record(self, game_id: int) -> dict:
        _path_filter(game_id, "game_id")
        record = self._indexed.get(game_id)
        if record is None:
            raise ContractError("unknown_game", str(game_id), 3)
        return record.copy()

    def plays(self, record, forecast=None, saved=()):
        result = replay.field(self._tables, self._root, record, self._output)
        result["forecast"] = forecast.describe(self._root, record) if forecast else None
        result["pregame"] = [
            {
                "model": p["model"],
                "pool": p["pool"],
                "name": p["model"],
                "saved_id": None,
                "home_win": p["win_probability"],
                "margin": p["predicted_margin"],
            }
            for p in self._predictions(record["season"], record["game_id"])
        ]
        for run in saved:
            if run["season"] != record["season"] or run["task"] != "margin":
                continue
            path = self._output / "zoo/custom" / run["saved_id"] / "custom.parquet"
            selected = replay.Forecast(path, run["name"], "margin").describe(
                self._root, record
            )
            if "home_win" in selected:
                result["pregame"].append(
                    {
                        **{k: run[k] for k in ("model", "name", "pool", "saved_id")},
                        "home_win": selected["home_win"],
                        "margin": selected["margin"],
                    }
                )
        return _plain(result)

    def game(self, game_id: int) -> dict:
        record = self.record(game_id)
        season = record["season"]
        predicate = (pl.col("game_id") == game_id) & (pl.col("season") == season)
        box = _read(
            self._tables / "box/team_box.parquet", "team_box", predicate=predicate
        )
        players = _read(
            self._tables / "box/player_box.parquet", "player_box", predicate=predicate
        )
        drives = _read(
            self._tables / "football/drives.parquet", "drives", predicate=predicate
        )
        return _plain(
            {
                "game": record,
                "predictions": self._predictions(season, game_id),
                "box": box.sort("team_id").to_dicts(),
                "players": self._player_names(players, season, predicate)
                .sort("team_id", "athlete_id", "category")
                .to_dicts(),
                "features": self._game_features(predicate),
                "drives": drives.sort("drive_id").to_dicts(),
            }
        )

    def _profile_input(self, task, feature, season, team):
        if not isinstance(task, str) or task not in self._names:
            raise ContractError("invalid_task", "task")
        if not isinstance(feature, str) or feature not in self._names[task]:
            raise ContractError("unknown_feature", "feature")
        cohort = self._cohort(season, team).select(KEY)
        path = self._output / f"{task}.parquet"
        if not path.is_file():
            raise ContractError("feature_data_unavailable", task, 3)
        try:
            lazy = pl.scan_parquet(path)
            schema = lazy.collect_schema()
            names = [name for name in self._names[task] if name in schema]
            if feature not in names:
                raise ContractError("feature_data_unavailable", feature, 3)
            frame = (
                lazy.select(*KEY, "target", *names)
                .join(cohort.lazy(), on=KEY, how="semi")
                .collect()
            )
        except (OSError, pl.exceptions.PolarsError) as exc:
            raise ContractError("explorer_read_failed", task, 4) from exc
        return _numeric(frame, ["target", *names]), names

    def profile(
        self,
        task: str,
        feature: str,
        season: int | None = None,
        team: int | None = None,
    ) -> dict:
        frame, names = self._profile_input(task, feature, season, team)
        col = pl.col(feature)
        overview = frame.select(
            pl.len().alias("rows"),
            pl.col("game_id").n_unique().alias("games"),
            col.null_count().alias("missing"),
            col.mean().alias("mean"),
            col.min().alias("min"),
            col.max().alias("max"),
            col.std(ddof=0).alias("std"),
            col.median().alias("median"),
            col.quantile(0.05, interpolation="linear").alias("p05"),
            col.quantile(0.95, interpolation="linear").alias("p95"),
            (pl.lit(None) if task == "drive" else pl.corr(col, "target")).alias(
                "correlation"
            ),
        ).row(0, named=True)
        comparisons = frame.select(
            *[
                pl.struct(
                    pl.lit(name).alias("name"),
                    pl.col(name).null_count().alias("missing"),
                    pl.col(name).mean().alias("mean"),
                    pl.col(name).std(ddof=0).alias("std"),
                    (
                        pl.lit(None) if task == "drive" else pl.corr(name, "target")
                    ).alias("correlation"),
                ).alias(name)
                for name in names
            ]
        ).row(0)
        seasonal = (
            frame.group_by("season")
            .agg(
                pl.len().alias("n"),
                col.mean().alias("mean"),
                col.null_count().alias("missing"),
            )
            .sort("season")
            .to_dicts()
        )
        classes = _CATEGORY_LABELS.get(task)
        targets = []
        if classes is not None:
            for target, count in (
                frame.filter(pl.col("target").is_not_null())
                .group_by("target")
                .len()
                .sort("target")
                .iter_rows()
            ):
                if target not in classes:
                    raise ContractError("invalid_explorer_target", task, 4)
                targets.append({"label": classes[target], "n": count})
        return _plain(
            {
                **overview,
                "histogram": _histogram(
                    frame[feature].drop_nulls().to_numpy(),
                    overview["min"],
                    overview["max"],
                ),
                "by_season": seasonal,
                "features": list(comparisons),
                "target_counts": targets,
            }
        )
