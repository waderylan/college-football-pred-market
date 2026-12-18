"""Evaluate cross-team player history and learned identity embeddings on Batch 1 support."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from satlab.core import zoo, zoo_stats
from satlab.core.store import canonical_json
from satlab.domains.cfb import batch, cohorts, passers, research, scoring
from satlab.models import player_embedding, portable

KEY = ["season", "game_id", "team_id"]
BASE = passers.VARIANTS["replacement_catboost"][1]
CONTEXT = ["team_matchup_pass", "team_matchup_rush"]
CROSS = [
    "other_team_attempts",
    "other_team_games",
    "other_team_count",
    "other_team_yards_per_attempt",
    "other_team_completion",
    "other_team_days_since_attempt",
]
VARIANTS = {
    "r02_team_neural": (BASE + CONTEXT, ["team_id", "opponent_id"]),
    "r02_cross_history": (BASE + CONTEXT + CROSS, ["team_id", "opponent_id"]),
    "r02_player_embedding": (
        BASE + CONTEXT + CROSS,
        ["team_id", "opponent_id", "candidate_id"],
    ),
}


def _other_team(history, candidate, team, decision):
    prior = [(t, time, row) for t, time, row in history.get(candidate, ()) if t != team]
    yards = sum(row.yards for _, _, row in prior)
    yard_n = sum(row.yard_attempts for _, _, row in prior)
    completions = sum(row.completions for _, _, row in prior)
    completion_n = sum(row.completion_attempts for _, _, row in prior)
    latest = max((time for _, time, _ in prior), default=None)
    return {
        "other_team_attempts": float(sum(row.attempts for _, _, row in prior)),
        "other_team_games": float(len(prior)),
        "other_team_count": float(len({t for t, _, _ in prior})),
        "other_team_yards_per_attempt": (yards + 280.0) / (yard_n + 40),
        "other_team_completion": (completions + 24.8) / (completion_n + 40),
        "other_team_days_since_attempt": (decision - latest).total_seconds() / 86400
        if latest
        else 1500.0,
        "player_history_at": latest,
    }


def augment(tables, games, candidates, margin):
    """Replay global passing results without expanding the historical candidate set."""
    sides = passers._team_sides(games)
    archive = passers._read_passing(tables, sides)
    observations = []
    for season, game, kickoff, _, available, team in sides.iter_rows():
        for row in archive.get((season, game, team), ()):
            if row.candidate_id:
                observations.append((available, game, team, row))
    observations.sort(
        key=lambda item: (item[0], item[1], item[2], item[3].candidate_id)
    )
    context = pl.concat(
        [
            games.select(
                "game_id",
                pl.col(side + "_id").alias("team_id"),
                pl.col(other + "_id").alias("opponent_id"),
            ).join(
                margin.select(
                    "game_id",
                    pl.col(f"adjusted_pass_{side}").alias("team_matchup_pass"),
                    pl.col(f"adjusted_rush_{side}").alias("team_matchup_rush"),
                ),
                on="game_id",
                validate="1:1",
            )
            for side, other in [("home", "away"), ("away", "home")]
        ]
    )
    history = defaultdict(list)
    cursor = 0
    rows, cohort = [], []
    for group in candidates.sort("decision_at", *KEY, "candidate_id").partition_by(
        KEY, maintain_order=True
    ):
        season, game, team = group.select(KEY).row(0)
        decision = group["decision_at"][0]
        while cursor < len(observations) and observations[cursor][0] < decision:
            available, _, prior_team, row = observations[cursor]
            history[row.candidate_id].append((prior_team, available, row))
            cursor += 1
        actual = passers._primary(tuple(archive.get((season, game, team), ())))
        if actual is None:
            raise ValueError("unresolved primary in labeled candidate group")
        true_candidate = group.filter(pl.col("target") == 1)["candidate_id"].item()
        if true_candidate != (actual if actual in group["candidate_id"] else 0):
            raise ValueError("archive primary differs from saved Batch 1 target")
        cohort.append(
            dict(zip(KEY, (season, game, team), strict=True))
            | {
                "actual_prior_other_team": any(
                    t != team for t, _, _ in history.get(actual, ())
                ),
                "actual_in_candidate_set": true_candidate != 0,
            }
        )
        for candidate in group["candidate_id"]:
            rows.append(
                dict(zip(KEY, (season, game, team), strict=True))
                | {"candidate_id": candidate}
                | _other_team(history, candidate, team, decision)
            )
    features = pl.DataFrame(
        rows,
        schema={
            **dict.fromkeys([*KEY, "candidate_id"], pl.Int64),
            **dict.fromkeys(CROSS, pl.Float64),
            "player_history_at": pl.Datetime("us", "UTC"),
        },
    )
    frame = candidates.join(
        features, on=[*KEY, "candidate_id"], validate="1:1", maintain_order="left"
    ).join(context, on=["game_id", "team_id"], validate="m:1", maintain_order="left")
    if frame.filter(
        pl.col("player_history_at") >= pl.col("decision_at")
    ).height or not frame.select(candidates.columns).equals(candidates):
        raise ValueError("future player history or mismatched Batch 1 support")
    return frame, pl.DataFrame(cohort)


def _probabilities(state, frame):
    if state["algorithm"] != "player_embedding":
        return portable.predict(state, frame)
    weights = np.maximum(player_embedding.predict(state, frame), 1e-12)
    total = (
        frame.select(state["group_by"])
        .with_columns(pl.Series("_p", weights))
        .select(pl.col("_p").sum().over(state["group_by"]))
        .to_series()
        .to_numpy()
    )
    return weights / total


def _transfer_report(losses, saved, test, coverage):
    transfer = coverage.filter("actual_prior_other_team")
    joined = losses.join(
        coverage.drop("season"), on=["game_id", "team_id"], validate="1:1"
    )
    groups = joined.filter("actual_prior_other_team")
    covered = groups.filter("actual_in_candidate_set")
    result = {
        "labeled_team_games": losses.height,
        "unseen_primary_team_games": coverage.filter(
            ~pl.col("actual_in_candidate_set")
        ).height,
        "observed_cross_team_primary_games": transfer.height,
        "cross_team_primary_in_candidates": covered.height,
        "cross_team_primary_log_loss": groups["log_loss"].mean(),
        "cross_team_covered_log_loss": covered["log_loss"].mean(),
    }
    if groups.height:
        _, diagnostics, _ = scoring.score(
            "passer",
            test.join(transfer.select(KEY), on=KEY, how="semi"),
            saved.join(transfer.select(KEY), on=KEY, how="semi")[
                "prediction"
            ].to_numpy(),
            {},
        )
        result["cross_team_primary_ece"] = diagnostics["metrics"]["ece"]
    return result


def run(base, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    previous = base / "batch1"
    catalog1 = zoo.verify(previous / "zoo")
    tables = research.verified_tables(base)
    if catalog1["snapshot"] != tables.parent.name:
        raise ValueError("Batch 1 snapshot differs from verified archive")
    for task in ("passer", "margin"):
        if (
            zoo.checksum((previous / f"{task}.parquet").read_bytes())
            != catalog1["input_sha256"][task]
        ):
            raise ValueError("Batch 1 input checksum mismatch")
    games = cohorts.games(tables, base / "data")
    frame, coverage = augment(
        tables,
        games,
        pl.read_parquet(previous / "passer.parquet"),
        pl.read_parquet(previous / "margin.parquet"),
    )
    frame.write_parquet(output / "passer.parquet")
    coverage.write_parquet(output / "coverage.parquet")
    membership = pl.read_parquet(tables / "football/folds.parquet")
    runs, states = [], {}
    for year in sorted((*research.EVALUATION, research.STRESS)):
        cutoff = games.filter(pl.col("season") == year)["decision_at"].min()
        for pool in ("full", "recent"):
            train, test = cohorts.split(frame, membership, year, pool, cutoff)
            test = test.sort(*KEY, "candidate_id")
            blocks = test.select(
                "game_id", pl.col("decision_at").dt.strftime("%G-W%V").alias("block")
            ).unique()
            eval_coverage = coverage.filter(pl.col("season") == year)
            folder = output / "predictions" / "passer" / str(year) / pool
            folder.mkdir(parents=True)
            records, losses = [], []
            names = [*passers.VARIANTS, *VARIANTS]
            for name in names:
                control = name not in VARIANTS
                run_id = f"passer/{name}/{year}/{pool}"
                start = perf_counter()
                if control:
                    state = zoo.load(previous / "zoo", run_id)
                    old = next(r for r in catalog1["runs"] if r["id"] == run_id)
                    elapsed = old["seconds"]
                else:
                    numeric, categories = VARIANTS[name]
                    state = player_embedding.fit(
                        train, numeric, categories, seed=batch.SEED
                    )
                    elapsed = perf_counter() - start
                start = perf_counter()
                predicted = _probabilities(state, test)
                inference = perf_counter() - start
                per_row, diagnostics, saved = scoring.score(
                    "passer", test, predicted, state
                )
                if control:
                    expected = pl.read_parquet(
                        previous
                        / "predictions"
                        / "passer"
                        / str(year)
                        / pool
                        / f"{name}.parquet"
                    )
                    np.testing.assert_allclose(
                        saved["prediction"],
                        expected["prediction"],
                        rtol=1e-10,
                        atol=1e-10,
                    )
                saved.write_parquet(folder / f"{name}.parquet")
                losses.append(
                    per_row.drop("team_id")
                    .join(blocks, on="game_id", validate="m:1")
                    .with_columns(
                        pl.col("game_id").cast(pl.String).alias("group_id"),
                        pl.lit(name).alias("model"),
                    )
                    .drop("game_id")
                )
                records.append(
                    {
                        "id": run_id,
                        "task": "passer",
                        "model": name,
                        "algorithm": state["algorithm"],
                        "pool": pool,
                        "season": year,
                        "stress": year == research.STRESS,
                        "train_seasons": sorted(set(train["season"])),
                        "train_rows": train.height,
                        "train_games": train["game_id"].n_unique(),
                        "eval_rows": per_row.height,
                        "predictions": f"{name}.parquet",
                        "seed": batch.SEED,
                        "eval_games": test["game_id"].n_unique(),
                        "cutoff": cutoff.isoformat(),
                        "features": state["columns"],
                        "parameters": state["parameters"],
                        "seconds": round(elapsed, 6),
                        "inference_seconds": round(inference, 6),
                        "device": "cpu",
                        "calibration": diagnostics["calibration"],
                        "metrics": diagnostics["metrics"],
                        "coverage": _transfer_report(
                            per_row, saved, test, eval_coverage
                        ),
                    }
                )
                states[run_id] = state
            paired = zoo_stats.loss_report(
                pl.concat(losses, how="vertical_relaxed"),
                primary="log_loss",
                baseline="carry",
                seed=batch.SEED + year,
            )
            for record in records:
                report = paired[record["model"]]
                record["metrics"].update(report["metrics"])
                record.update(
                    gain=report["gain"], ci=report["ci"], draws=report["draws"]
                )
            runs.extend(records)
            print(
                year,
                pool,
                {r["model"]: round(r["metrics"]["log_loss"], 4) for r in records},
                flush=True,
            )
    summary = batch.summarize(runs)
    metadata = {
        "snapshot": catalog1["snapshot"],
        "input_sha256": {
            "passer": zoo.checksum((output / "passer.parquet").read_bytes())
        },
        "runs": runs,
        "summary": summary,
        "notes": [
            "Identical Batch 1 candidate support. ID 0 is the unseen primary bucket; new transfers cannot be identified until prior destination passing is observed.",
            "Cross-team passing aggregates mature strictly before each decision. Player and team/opponent vocabularies are fitted on earlier eligible training seasons only.",
            "Transfer subgroup uses actual primary player identity for diagnostic selection only; prior other-team appearances are not confirmed transfer reports.",
            "CPU torch training; portable NumPy inference. All architecture settings fixed across evaluation folds.",
        ],
    }
    (output / "catalog.json").write_text(canonical_json(metadata), encoding="utf8")
    (output / "states.json").write_text(canonical_json(states), encoding="utf8")
    # Verify the persisted fitted states reproduce each new model's probabilities.
    frozen = json.loads((output / "states.json").read_text(encoding="utf8"))
    for row in runs:
        if row["model"] not in VARIANTS:
            continue
        test = frame.filter(pl.col("season") == row["season"]).sort(
            *KEY, "candidate_id"
        )
        expected = pl.read_parquet(
            output
            / "predictions"
            / "passer"
            / str(row["season"])
            / row["pool"]
            / row["predictions"]
        )
        np.testing.assert_allclose(
            _probabilities(frozen[row["id"]], test),
            expected["prediction"],
            rtol=1e-10,
            atol=1e-10,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(".local"))
    parser.add_argument("--output", type=Path, default=Path(".local/batch2/players"))
    args = parser.parse_args()
    run(args.base, args.output)


if __name__ == "__main__":
    main()
