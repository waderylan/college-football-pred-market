"""Compare frozen football forecasts with archived price marks on completed games."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

import polars as pl

from satlab.core import zoo, zoo_stats
from satlab.core.store import canonical_json
from satlab.domains.cfb import batch2, research
from satlab.domains.cfb.batch2_features import KEY, PLAY_KEY

SEASON = 2026
CHECKPOINTS = (45, 90, 135)
MARK_MINUTES = 30
MAX_MARK_AGE = 75
MAX_PLAY_AGE = 20
MAX_KICKOFF_DIFFERENCE = timedelta(minutes=30)
MODEL_ID = "batch2_state_mlp_2025"
BASELINE_ID = "batch2_prior_logistic_2025"


def team_name(value):
    normalized = unicodedata.normalize("NFKD", value or "").casefold()
    return re.sub(r"[^a-z0-9]", "", normalized)


def match_games(games, reference, teams):
    """Match both names and the scheduled time. Exclude ambiguous markets and games."""
    aliases = defaultdict(set)
    for row in teams.to_dicts():
        for field in (
            "display_name",
            "short_display_name",
            "school",
            "nickname",
            "location",
            "alt_name1",
            "alt_name2",
            "alt_name3",
        ):
            alias = team_name(row.get(field))
            if len(alias) >= 3:
                aliases[row["team_id"]].add(alias)

    index = defaultdict(list)
    for game in games.to_dicts():
        index[game["scheduled_utc"].date()].append(game)
    candidates, excluded = [], Counter()
    for group in reference.partition_by("market_id"):
        row = group.row(0, named=True)
        kickoff = row["provider_scheduled_game_start_utc"]
        if (
            group.height != 2
            or set(group["outcome_index"]) != {0, 1}
            or kickoff is None
        ):
            excluded["invalid_binary_market"] += 1
            continue
        if any(
            group[field].n_unique() != 1
            for field in (
                "provider_scheduled_game_start_utc",
                "condition_id",
                "event_slug",
            )
        ):
            excluded["conflicting_market_identity"] += 1
            continue
        rows = group.sort("outcome_index").to_dicts()
        first, second = [team_name(outcome["outcome"]) for outcome in rows]
        eligible = []
        for offset in (-1, 0, 1):
            for game in index[kickoff.date() + timedelta(days=offset)]:
                if abs(kickoff - game["scheduled_utc"]) > MAX_KICKOFF_DIFFERENCE:
                    continue
                home, away = aliases[game["home_id"]], aliases[game["away_id"]]
                orientations = [
                    first in home and second in away,
                    second in home and first in away,
                ]
                if sum(orientations) == 1:
                    eligible.append((game, 0 if orientations[0] else 1))
        if len(eligible) != 1:
            excluded["unmatched" if not eligible else "ambiguous_match"] += 1
            continue
        game, home_index = eligible[0]
        candidates.append(
            game
            | {
                "market_id": row["market_id"],
                "event_slug": row["event_slug"],
                "home_token": rows[home_index]["token_id"],
                "away_token": rows[1 - home_index]["token_id"],
                "market_start": kickoff,
            }
        )
    counts = Counter(row["game_id"] for row in candidates)
    excluded["duplicate_game_markets"] = sum(
        counts[row["game_id"]] != 1 for row in candidates
    )
    return [row for row in candidates if counts[row["game_id"]] == 1], dict(excluded)


def ordered_states(rows):
    """A backdated play cannot advance the prefix before its earlier play numbers."""
    return (
        rows.sort(PLAY_KEY)
        .with_columns(
            pl.col("play_at").cum_max().over(KEY).alias("prefix_at"),
            pl.col("play_at").is_null().cum_sum().over(KEY).alias("unknown_prefix"),
        )
        .filter(pl.col("unknown_prefix") == 0)
        .drop("unknown_prefix")
    )


def at_checkpoints(states, marks, window_start, window_end, lag_minutes):
    """Select only earlier usable points. A mark is a price sample, never a fill."""
    rows = []
    for minute in CHECKPOINTS:
        cutoff = window_start + timedelta(minutes=minute)
        if cutoff > window_end:
            continue
        play = next(
            (
                row
                for row in reversed(states)
                if row["prefix_at"] <= cutoff - timedelta(minutes=1)
            ),
            None,
        )
        mark = next(
            (
                row
                for row in reversed(marks)
                if window_start
                <= row["mark_at"]
                <= cutoff - timedelta(minutes=lag_minutes)
            ),
            None,
        )
        if not play or not mark:
            continue
        if cutoff - mark["mark_at"] > timedelta(minutes=MAX_MARK_AGE) or cutoff - play[
            "play_at"
        ] > timedelta(minutes=MAX_PLAY_AGE):
            continue
        rows.append(
            play | mark | {"checkpoint_minutes": minute, "checkpoint_at": cutoff}
        )
    return rows


def _price_pairs(matches, marks):
    mapping = pl.DataFrame(
        [
            {
                "market_id": match["market_id"],
                "token_id": match[side + "_token"],
                "side": side,
            }
            for match in matches
            for side in ("home", "away")
        ]
    )
    pairs = (
        marks.filter(pl.col("resolution_seconds") == MARK_MINUTES * 60)
        .join(mapping, on="token_id", validate="m:1")
        .group_by("market_id", "price_mark_at_utc")
        .agg(
            pl.col("price_mark").filter(pl.col("side") == "home").alias("home"),
            pl.col("price_mark").filter(pl.col("side") == "away").alias("away"),
        )
        .filter((pl.col("home").list.len() == 1) & (pl.col("away").list.len() == 1))
        .with_columns(pl.col("home", "away").list.first())
        .filter(
            pl.col("home").is_between(0.01, 0.99)
            & pl.col("away").is_between(0.01, 0.99)
            & (pl.col("home") + pl.col("away")).is_between(0.90, 1.10)
        )
        .select(
            "market_id",
            pl.col("price_mark_at_utc").alias("mark_at"),
            "home",
            "away",
            (pl.col("home") / (pl.col("home") + pl.col("away"))).alias("market"),
        )
        .sort("mark_at")
    )
    return {
        group["market_id"][0]: group.drop("market_id").to_dicts()
        for group in pairs.partition_by("market_id")
    }


def _score(rows):
    if not rows.height:
        return {"games": 0, "checkpoints": 0, "scores": {}}
    frames = []
    for name in ("market", "batch2", "logistic", "equal_blend"):
        prob = pl.col(name)
        target = pl.col("target")
        safe = prob.clip(1e-12, 1 - 1e-12)
        frames.append(
            rows.select(
                pl.lit(name).alias("model"),
                pl.col("game_id").cast(pl.String).alias("group_id"),
                "block",
                (-target * safe.log() - (1 - target) * (1 - safe).log()).alias(
                    "log_loss"
                ),
                ((prob - target) ** 2).alias("brier"),
            )
        )
    report = zoo_stats.loss_report(
        pl.concat(frames), primary="log_loss", baseline="market"
    )
    return {
        "games": rows["game_id"].n_unique(),
        "checkpoints": rows.height,
        "weeks": rows["block"].n_unique(),
        "median_mark_age_minutes": (rows["checkpoint_at"] - rows["mark_at"])
        .dt.total_seconds()
        .median()
        / 60,
        "scores": {
            name: {key: result[key] for key in ("metrics", "gain", "ci")}
            for name, result in report.items()
        },
    }


def run(home):
    from satlab.domains.cfb.batch2_sequences import forecast

    tables = research.verified_tables(home)
    model_catalog = batch2.verify(home)
    root = home / "batch2"
    ref = pl.read_parquet(
        tables / "markets/polymarket_winner_market_reference.parquet"
    ).filter(pl.col("provider_scheduled_game_start_utc").dt.year() == SEASON)
    games = pl.read_parquet(tables / "football/games.parquet").filter(
        pl.col("season") == SEASON
    )
    teams = pl.read_parquet(
        home / f"data/sportsdataverse/espn_cfb_teams/cfb_teams_{SEASON}.parquet"
    )
    matches, unmatched = match_games(games, ref, teams)
    if not matches:
        raise ValueError("No market identities matched")
    paired = _price_pairs(
        matches,
        pl.read_parquet(tables / "markets/polymarket_winner_price_marks.parquet"),
    )

    plays = (
        pl.scan_parquet(tables / "football/plays.parquet")
        .filter(pl.col("season") == SEASON)
        .sort(PLAY_KEY)
        .select(
            *PLAY_KEY,
            pl.col("wallclock_raw")
            .str.to_datetime(time_zone="UTC", strict=False)
            .alias("play_at"),
        )
        .collect()
    )
    windows = plays.group_by(KEY).agg(
        pl.col("play_at").first().alias("first_play"),
        pl.col("play_at").last().alias("last_play"),
    )
    ids = [row["game_id"] for row in matches if row["market_id"] in paired]
    rows = (
        pl.scan_parquet(root / "presnap.parquet")
        .filter((pl.col("season") == SEASON) & pl.col("game_id").is_in(ids))
        .sort(PLAY_KEY)
        .collect()
    )
    if not rows.height:
        raise ValueError(
            "No matched games with both historical plays and 30 minute marks"
        )
    scores = {}
    model_pins = {}
    for name, model_id in (("batch2", MODEL_ID), ("logistic", BASELINE_ID)):
        registered = next(row for row in model_catalog["runs"] if row["id"] == model_id)
        if max(registered["train_seasons"]) >= SEASON:
            raise ValueError("Model training overlaps the backtest season")
        state = zoo.load(root / "zoo", model_id)
        scores[name] = pl.Series(forecast(state, rows)["probability"])
        model_pins[name] = {
            "id": model_id,
            "sha256": registered["sha256"],
            "training_seasons": registered["train_seasons"],
        }
    rows = ordered_states(
        rows.select(*PLAY_KEY, "target", "period", "remaining_seconds")
        .with_columns(**scores)
        .join(plays, on=PLAY_KEY, how="left", validate="1:1")
    )
    by_game = {
        part["game_id"][0]: part.to_dicts() for part in rows.partition_by("game_id")
    }
    by_window = {row["game_id"]: row for row in windows.to_dicts()}
    diagnostics = Counter()
    observations = {lag: [] for lag in (MARK_MINUTES, 0)}
    for match in matches:
        game, market = match["game_id"], match["market_id"]
        window = by_window.get(game, {})
        start, end = window.get("first_play"), window.get("last_play")
        if market not in paired:
            diagnostics["no_valid_two_sided_30_minute_mark"] += 1
            continue
        if (
            not start
            or not end
            or game not in by_game
            or not timedelta(minutes=-30)
            <= start - match["scheduled_utc"]
            <= timedelta(hours=1)
            or not timedelta(hours=2) <= end - start <= timedelta(hours=6)
        ):
            diagnostics["unusable_game_clock"] += 1
            continue
        diagnostics["games_with_usable_clock_and_marks"] += 1
        for lag, buffer in observations.items():
            for row in at_checkpoints(by_game[game], paired[market], start, end, lag):
                buffer.append(
                    row
                    | {
                        "market_lag_minutes": lag,
                        "event_slug": match["event_slug"],
                        "market_id": market,
                        "block": start.strftime("%G-W%V"),
                        "equal_blend": (row["batch2"] + row["market"]) / 2,
                    }
                )
    frames = {lag: pl.DataFrame(items) for lag, items in observations.items()}
    if frames[MARK_MINUTES].is_empty():
        raise ValueError(f"No usable reconstructed comparisons: {diagnostics}")
    primary = frames[MARK_MINUTES]
    shared = frames[0].join(
        primary.select("game_id", "checkpoint_minutes"),
        on=["game_id", "checkpoint_minutes"],
        how="semi",
    )
    outcome = {
        "season": SEASON,
        "provenance": "reconstructed",
        "snapshot": tables.parent.name,
        "models": model_pins,
        "checkpoints_minutes_after_first_play": list(CHECKPOINTS),
        "available_mark_resolution_minutes": MARK_MINUTES,
        "primary_mark_lag_minutes": MARK_MINUTES,
        "max_mark_age_minutes": MAX_MARK_AGE,
        "verified_archive_games": games.height,
        "market_candidates": ref["market_id"].n_unique(),
        "matched_games": len(matches),
        "market_match_exclusions": unmatched,
        "timing_coverage": dict(diagnostics),
        "primary": _score(primary),
        "zero_lag": _score(frames[0]),
        "zero_lag_same_games_and_checkpoints": _score(shared),
        "exploratory_marks_at_most_five_minutes_old": _score(
            frames[0].filter(
                pl.col("checkpoint_at") - pl.col("mark_at") <= pl.duration(minutes=5)
            )
        ),
        "by_checkpoint": {
            minute: _score(primary.filter(pl.col("checkpoint_minutes") == minute))
            for minute in map(int, CHECKPOINTS)
        },
        "execution": "unmeasured; the archive has no offer depth, receipt times, or executable bid/ask",
    }
    output = home / "batch2/market-backtest"
    output.mkdir(exist_ok=True)
    pl.concat(list(frames.values())).write_parquet(output / "comparisons.parquet")
    pl.DataFrame(matches).write_parquet(output / "matches.parquet")
    (output / "report.json").write_text(canonical_json(outcome) + "\n", encoding="utf8")
    return outcome


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path(".local"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(args.home), indent=2))


if __name__ == "__main__":
    main()
