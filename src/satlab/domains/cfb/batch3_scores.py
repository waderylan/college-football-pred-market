"""One simulated score distribution that prices every contract on a game.

The archived spread sets the expected margin and a recalibrated Batch 1 points
estimate sets the expected regulation total. Quarter touchdowns and field goals
share a game pace factor; a game shock widens the margin. Regulation ties take an
overtime margin drawn from training games. A normal model with fitted spreads is
the control for every outcome family.
"""

from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm

from satlab.core import zoo_stats
from satlab.domains.cfb import research

KEY = ["season", "game_id"]
DRAWS = 4000
SEED = 7
ALT_SPREADS = (-14, -10, -7, -3, 3, 7, 10, 14)
ALT_TOTALS = (-14, -7, 0, 7, 14)
GRID = {
    "touchdown_share": (0.75, 0.85),
    "drives": (10.0, 12.0, 14.0),
    "pace_shape": (48.0, 200.0),
    "margin_shock": (0.0, 4.0, 8.0),
}


def quarter_scores(tables: Path) -> pl.DataFrame:
    """End-of-quarter regulation scores reconstructed from play start scores."""
    plays = (
        pl.scan_parquet(tables / "football/plays.parquet")
        .select(
            *KEY,
            "game_play_number",
            "period",
            "start_home_score",
            "start_away_score",
        )
        .filter(
            pl.col("period").is_between(1, 8) & pl.col("game_play_number").is_not_null()
        )
        .collect()
    )
    labels = pl.read_parquet(tables / "football/labels.parquet")
    first = (
        plays.sort(*KEY, "game_play_number")
        .group_by([*KEY, "period"])
        .agg(
            pl.col("start_home_score").first().alias("h"),
            pl.col("start_away_score").first().alias("a"),
        )
    )
    wide = labels
    for q in (1, 2, 3, 4):
        # The score after quarter q is the start score of the next quarter's first play.
        later = (
            first.filter(pl.col("period") > q)
            .sort("period")
            .group_by(KEY)
            .agg(pl.col("h").first().alias(f"h{q}"), pl.col("a").first().alias(f"a{q}"))
        )
        wide = wide.join(later, on=KEY, how="left")
    overtime = (
        first.filter(pl.col("period") >= 5)
        .select(KEY)
        .unique()
        .with_columns(overtime=pl.lit(True))
    )
    wide = wide.join(overtime, on=KEY, how="left").with_columns(
        pl.col("overtime").fill_null(False),
        pl.coalesce("h4", pl.col("home_score")).alias("h4"),
        pl.coalesce("a4", pl.col("away_score")).alias("a4"),
    )
    # Without overtime plays the final score is the regulation score.
    wide = wide.with_columns(
        h4=pl.when(pl.col("overtime")).then("h4").otherwise("home_score"),
        a4=pl.when(pl.col("overtime")).then("a4").otherwise("away_score"),
    )
    complete = pl.all_horizontal(
        pl.col(f"{s}{q}").is_not_null() for s in "ha" for q in (1, 2, 3, 4)
    )
    ordered = (
        pl.all_horizontal(
            (pl.col(f"{s}{q}") <= pl.col(f"{s}{q + 1}"))
            for s in "ha"
            for q in (1, 2, 3)
        )
        & (pl.col("h4") <= pl.col("home_score"))
        & (pl.col("a4") <= pl.col("away_score"))
    )
    tie_needs_overtime = (pl.col("h4") == pl.col("a4")) == pl.col("overtime")
    return wide.filter(complete & ordered & tie_needs_overtime)


def _frame(home, tables, lines):
    points = pl.read_parquet(
        home / "batch1/margin.parquet",
        columns=[*KEY, "bayes_home_points", "bayes_away_points"],
    )
    return (
        quarter_scores(tables)
        .join(lines.select(*KEY, "line_close", "week"), on=KEY)
        .join(points, on=KEY)
        .join(
            pl.read_parquet(tables / "football/games.parquet").select(
                *KEY, pl.col("scheduled_utc").dt.strftime("%G-W%V").alias("block")
            ),
            on=KEY,
        )
        .filter(
            pl.col("line_close").is_not_null()
            & pl.col("bayes_home_points").is_finite()
            & pl.col("bayes_away_points").is_finite()
        )
        .with_columns(
            margin=pl.col("home_score") - pl.col("away_score"),
            regulation_total=pl.col("h4") + pl.col("a4"),
            bayes_total=pl.col("bayes_home_points") + pl.col("bayes_away_points"),
            abs_line=pl.col("line_close").abs(),
        )
    )


def _total_fit(train):
    x = np.column_stack(
        [np.ones(train.height), train["bayes_total"], train["abs_line"]]
    )
    coef, *_ = np.linalg.lstsq(x, train["regulation_total"].to_numpy(), rcond=None)
    return coef.tolist()


def _total(frame, coef):
    return np.clip(
        coef[0]
        + coef[1] * frame["bayes_total"].to_numpy()
        + coef[2] * frame["abs_line"].to_numpy(),
        14,
        110,
    )


def simulate(line, total, fractions, overtime, parameters, *, draws=DRAWS, seed=SEED):
    """Drive-by-drive quarter scores with shape (games, draws, 4) per side.

    Each team gets about `drives` possessions, split across quarters like points
    and scaled by a shared pace factor. A drive ends in a touchdown, a field goal
    or nothing, so scores stay as lumpy and bounded as real games.
    """
    rng = np.random.default_rng(seed)
    games = line.size
    share = parameters["touchdown_share"]
    drives = parameters["drives"]
    pace = rng.gamma(
        parameters["pace_shape"], 1 / parameters["pace_shape"], (games, draws)
    )
    shock = (
        rng.normal(0, parameters["margin_shock"], (games, draws))
        if parameters["margin_shock"]
        else np.zeros((games, draws))
    )
    fractions = np.asarray(fractions)
    count = rng.poisson(drives * pace[:, :, None] * fractions[None, None, :])
    sides = {}
    for name, sign in (("home", 1), ("away", -1)):
        mean = np.maximum((total + sign * line)[:, None] + sign * shock, 1.0) / 2
        per_drive = (mean / drives)[:, :, None]
        touchdown = np.clip(share * per_drive / 7, 0, 0.9)
        field_goal = np.clip((1 - share) * per_drive / 3, 0, 0.95 - touchdown)
        tds = rng.binomial(count, touchdown)
        fgs = rng.binomial(count - tds, field_goal / np.maximum(1 - touchdown, 1e-9))
        sides[name] = 7 * tds + 3 * fgs
    regulation = sides["home"].sum(axis=2) - sides["away"].sum(axis=2)
    extra = rng.choice(overtime, size=(games, draws)) * rng.choice(
        (-1, 1), size=(games, draws)
    )
    final = np.where(regulation == 0, extra, regulation)
    return sides["home"], sides["away"], final


def _binary(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def outcomes(frame, line, total):
    """Binary outcome rows: (family, threshold source, observed 0/1, game index)."""
    rows = []
    margin = frame["margin"].to_numpy()
    reg_total = frame["regulation_total"].to_numpy()
    h = {q: frame[f"h{q}"].to_numpy() for q in (1, 2, 3, 4)}
    a = {q: frame[f"a{q}"].to_numpy() for q in (1, 2, 3, 4)}
    index = np.arange(frame.height)
    rows.append(("win", margin > 0, index, ("margin", 0.0, None)))
    for d in (0, *ALT_SPREADS):
        threshold = line + d
        keep = margin != threshold
        family = "cover" if d == 0 else "alt_spread"
        rows.append(
            (
                family,
                margin[keep] > threshold[keep],
                index[keep],
                ("margin", threshold, keep),
            )
        )
    for d in ALT_TOTALS:
        threshold = np.floor(total + d) + 0.5
        rows.append(
            ("alt_total", reg_total > threshold, index, ("total", threshold, None))
        )
    half_margin = h[2] - a[2]
    keep = half_margin != 0
    rows.append(
        ("half_winner", half_margin[keep] > 0, index[keep], ("half", 0.0, keep))
    )
    half_line = np.floor(line / 2) + 0.5
    rows.append(
        ("half_spread", half_margin > half_line, index, ("half", half_line, None))
    )
    for q in (1, 2, 3, 4):
        quarter = (h[q] - a[q]) - ((h[q - 1] - a[q - 1]) if q > 1 else 0)
        keep = quarter != 0
        rows.append(
            ("quarter_winner", quarter[keep] > 0, index[keep], (f"q{q}", 0.0, keep))
        )
    return rows


def _simulated_probability(home_q, away_q, final, target, threshold, keep):
    if target == "margin":
        values = final
    elif target == "total":
        values = home_q.sum(axis=2) + away_q.sum(axis=2)
    elif target == "half":
        values = home_q[:, :, :2].sum(axis=2) - away_q[:, :, :2].sum(axis=2)
    else:
        q = int(target[1]) - 1
        values = home_q[:, :, q] - away_q[:, :, q]
    t = np.broadcast_to(np.asarray(threshold, dtype=float), (values.shape[0],))[:, None]
    above = (values > t).mean(axis=1)
    equal = (values == t).mean(axis=1)
    if keep is not None:
        # Pushes and ties are removed from the observed rows, so condition them out.
        return (above / np.maximum(1 - equal, 1e-9))[keep]
    return above


def _normal_probability(line, total, fractions, sd, target, threshold, keep):
    if target == "margin":
        p = 1 - norm.cdf(threshold, loc=line, scale=sd["margin"])
    elif target == "total":
        p = 1 - norm.cdf(threshold, loc=total, scale=sd["total"])
    elif target == "half":
        share = fractions[0] + fractions[1]
        p = 1 - norm.cdf(
            threshold, loc=line * share, scale=sd["margin"] * np.sqrt(share)
        )
    else:
        share = fractions[int(target[1]) - 1]
        p = 1 - norm.cdf(
            threshold, loc=line * share, scale=sd["margin"] * np.sqrt(share)
        )
    p = np.broadcast_to(p, line.shape)
    return p[keep] if keep is not None else p


def _score_rows(frame, line, total, sim, normal):
    """Per-observation losses for the simulator and the normal control."""
    parts = []
    home_q, away_q, final = sim
    for family, observed, index, (target, threshold, keep) in outcomes(
        frame, line, total
    ):
        y = observed.astype(float)
        p_sim = _simulated_probability(home_q, away_q, final, target, threshold, keep)
        models = [("joint_simulator", p_sim)]
        if normal is not None:
            models.append(("normal", normal(target, threshold, keep)))
        for model, p in models:
            parts.append(
                pl.DataFrame(
                    {
                        "family": family,
                        "model": model,
                        "row": index,
                        "log_loss": _binary(y, p),
                        "probability": p,
                        "observed": y,
                    }
                )
            )
    return pl.concat(parts)


def _fit(train):
    regulation = (
        train.select(*(pl.col(f"h{q}") + pl.col(f"a{q}") for q in (1, 2, 3, 4)))
        .to_numpy()
        .astype(float)
    )
    per_quarter = np.diff(np.column_stack([np.zeros(train.height), regulation]), axis=1)
    fractions = (per_quarter.sum(axis=0) / per_quarter.sum()).tolist()
    overtime = train.filter(pl.col("overtime"))["margin"].abs().to_numpy()
    overtime = overtime[overtime > 0] if overtime.size else np.asarray([3, 7])
    coef = _total_fit(train)
    total = _total(train, coef)
    sd = {
        "margin": float(
            np.std(train["margin"].to_numpy() - train["line_close"].to_numpy())
        ),
        "total": float(np.std(train["regulation_total"].to_numpy() - total)),
    }
    # Tune the simulator on the latest training season only.
    tune = train.filter(pl.col("season") == train["season"].max())
    tune_line, tune_total = tune["line_close"].to_numpy(), _total(tune, coef)
    best = None
    for values in product(*GRID.values()):
        parameters = dict(zip(GRID, values, strict=True))
        sim = simulate(
            tune_line, tune_total, fractions, overtime, parameters, draws=800
        )
        losses = _score_rows(tune, tune_line, tune_total, sim, None)
        loss = (
            losses.filter(pl.col("model") == "joint_simulator")
            .group_by("family")
            .agg(pl.col("log_loss").mean())["log_loss"]
            .mean()
        )
        if best is None or loss < best[0]:
            best = (loss, parameters)
    return {
        "algorithm": "drive_score_simulator",
        "columns": ["line_close", "bayes_total", "abs_line"],
        "quarter_fractions": fractions,
        "overtime_margins": sorted(set(overtime.astype(int).tolist())),
        "overtime_weights": np.bincount(overtime.astype(int)).tolist(),
        "total_coefficients": coef,
        "normal_sd": sd,
        "parameters": best[1],
        "tuning_season": int(tune["season"][0]),
        "tuning_loss": float(best[0]),
    }, overtime


def run(home: Path, lines: pl.DataFrame, tables: Path):
    frame = _frame(home, tables, lines)
    runs, states, predictions = [], {}, {}
    for season in (*research.EVALUATION, research.STRESS):
        train = frame.filter(
            pl.col("season").is_in([s for s in research.TRAIN if s < season])
        )
        held = frame.filter(pl.col("season") == season)
        if train.is_empty() or held.is_empty():
            continue
        state, overtime = _fit(train)
        line = held["line_close"].to_numpy()
        total = _total(held, state["total_coefficients"])
        sim = simulate(
            line, total, state["quarter_fractions"], overtime, state["parameters"]
        )

        def normal(target, threshold, keep, line=line, total=total, state=state):
            return _normal_probability(
                line,
                total,
                state["quarter_fractions"],
                state["normal_sd"],
                target,
                threshold,
                keep,
            )

        scored = _score_rows(held, line, total, sim, normal)
        games = held.select(
            pl.int_range(pl.len()).alias("row"),
            pl.col("game_id").cast(pl.String).alias("group_id"),
            "block",
        )
        scored = scored.join(games, on="row", validate="m:1")
        families = {}
        for family in scored["family"].unique().sort().to_list():
            report = zoo_stats.loss_report(
                scored.filter(pl.col("family") == family).select(
                    "model", "group_id", "block", "log_loss"
                ),
                primary="log_loss",
                baseline="normal",
                seed=season,
            )
            families[family] = {
                key: report["joint_simulator"][key] for key in ("metrics", "gain", "ci")
            } | {"normal_log_loss": report["normal"]["metrics"]["log_loss"]}
        run_id = f"batch3_scores_{season}"
        runs.append(
            {
                "id": run_id,
                "task": "score_distribution",
                "model": "joint_simulator",
                "season": season,
                "stress": season == research.STRESS,
                "train_seasons": sorted(train["season"].unique().to_list()),
                "eval_games": held.height,
                "families": families,
                "parameters": state["parameters"],
            }
        )
        states[run_id] = state
        predictions[season] = scored.join(
            held.select(pl.int_range(pl.len()).alias("row"), *KEY), on="row"
        ).drop("row")
        print(
            season,
            {
                f: (round(v["metrics"]["log_loss"], 4), round(v["normal_log_loss"], 4))
                for f, v in families.items()
            },
            state["parameters"],
            flush=True,
        )
    return runs, states, predictions
