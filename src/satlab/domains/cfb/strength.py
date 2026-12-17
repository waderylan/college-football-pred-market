"""Fixed-rule temporal ratings for the Batch 1 margin comparisons."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from math import exp
from pathlib import Path

import numpy as np
import polars as pl

_BASE = ["home_field"]
_ELO = [*_BASE, "elo_margin"]
_ROLLING = [*_BASE, "rolling5_margin"]
_RAW = ["raw_pass_home", "raw_pass_away", "raw_rush_home", "raw_rush_away"]
_ADJ = [
    "adjusted_pass_home",
    "adjusted_pass_away",
    "adjusted_rush_home",
    "adjusted_rush_away",
]
_RAW_MATCHUP = ["raw_pass_rush_home", "raw_pass_rush_away"]
_ADJ_MATCHUP = ["adjusted_pass_rush_home", "adjusted_pass_rush_away"]
_LINEAR = [*_ELO, "rolling5_margin", *_RAW]
_BAYES = [*_BASE, "bayes_home_points", "bayes_away_points", "bayes_margin"]
_T01B = [*_BAYES, *_ADJ, *_ADJ_MATCHUP]
_T01B_RAW = [*_BAYES, *_RAW, *_RAW_MATCHUP]

VARIANTS = {
    "league_mean": ("mean", []),
    "elo": ("ridge", _ELO),
    "rolling5": ("ridge", _ROLLING),
    "linear": ("ridge", _LINEAR),
    "t01a": ("ridge", _BAYES),
    "t01b": ("ridge", _T01B),
    "t01b_raw": ("ridge", _T01B_RAW),
    "t01c": ("catboost", _T01B),
    "t01c_raw": ("catboost", _T01B_RAW),
    "t02": ("ridge", [*_T01B, "graph_margin", "matrix_factor_margin"]),
    "t02_graph": ("ridge", [*_T01B, "graph_margin"]),
}

_HOME_POINTS = 2.5
# Points, yards per pass and yards per rush. Fixed priors and observation noise.
_PRIOR = (24.0, 7.0, 4.0)
_PRIOR_VARIANCE = (25.0, 1.0, 0.5)
_NOISE = (100.0, 3.0, 2.0)


@dataclass
class _Rating:
    mean: float
    variance: float


def _ratings():
    return [_Rating(0.0, variance) for variance in _PRIOR_VARIANCE]


@dataclass
class _Team:
    offense: list[_Rating] = field(default_factory=_ratings)
    defense: list[_Rating] = field(default_factory=_ratings)
    raw_for: list[float] = field(default_factory=lambda: list(_PRIOR[1:]))
    raw_against: list[float] = field(default_factory=lambda: list(_PRIOR[1:]))
    margins: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    elo: float = 0.0
    last_game: datetime | None = None


def _posterior(attack, defense, value, channel):
    """One assumed-density Kalman update for a matchup's two latent strengths."""
    error = value - _PRIOR[channel] - attack.mean + defense.mean
    total_variance = _NOISE[channel] + attack.variance + defense.variance
    for state, sign in ((attack, 1), (defense, -1)):
        gain = state.variance / total_variance
        state.mean += sign * gain * error
        state.variance *= 1 - gain


def _advance(team, scheduled):
    if team.last_game is not None:
        days = max(0, (scheduled - team.last_game).days)
        # Each completed game admits process noise, with more reversion after long gaps.
        retain = exp(-days / 720)
        for ratings in (team.offense, team.defense):
            for rating, prior_variance in zip(ratings, _PRIOR_VARIANCE, strict=True):
                rating.mean *= retain
                rating.variance = min(
                    prior_variance,
                    rating.variance + prior_variance * (0.09 + 1 - retain),
                )
    team.last_game = (
        scheduled if team.last_game is None else max(team.last_game, scheduled)
    )


class _Network:
    """Regularized opponent graph and independent online rank-three margin factors."""

    def __init__(self):
        self.indices = {}
        self.edges = defaultdict(int)
        self.targets = []
        self.degrees = []
        self.graph = np.empty(0)
        self.factors = {}
        self.dirty = False

    def _index(self, team):
        if team not in self.indices:
            self.indices[team] = len(self.indices)
            self.targets.append(0.0)
            self.degrees.append(0)
            self.factors[team] = np.random.default_rng(team).normal(0.0, 0.2, (2, 3))
        return self.indices[team]

    def factor(self, home, away):
        if home not in self.factors or away not in self.factors:
            return 0.0
        first, second = self.factors[home], self.factors[away]
        return float(first[0] @ second[1] - second[0] @ first[1])

    def update(self, home, away, margin):
        h, a = self._index(home), self._index(away)
        self.edges[min(h, a), max(h, a)] += 1
        self.targets[h] += margin
        self.targets[a] -= margin
        self.degrees[h] += 1
        self.degrees[a] += 1
        self.dirty = True
        first, second = self.factors[home], self.factors[away]
        rate, penalty = 0.012, 0.035
        error = np.clip(margin - self.factor(home, away), -35.0, 35.0)
        first_push = error * np.stack((second[1], -second[0])) - penalty * first
        second_push = error * np.stack((-first[1], first[0])) - penalty * second
        first += rate * first_push
        second += rate * second_push

    def graph_margin(self, home, away):
        if self.dirty:
            # Solve the ridge-penalized graph Laplacian by warm-started weighted Jacobi.
            left, right = np.array(list(self.edges)).T
            weights = np.fromiter(self.edges.values(), dtype=np.float64)
            size = len(self.indices)
            targets = np.asarray(self.targets)
            normalizer = np.asarray(self.degrees) + 5.0
            scores = np.pad(self.graph, (0, size - len(self.graph)))
            for _ in range(40):
                neighbors = np.bincount(left, weights * scores[right], size)
                neighbors += np.bincount(right, weights * scores[left], size)
                updated = 0.3 * scores + 0.7 * (targets + neighbors) / normalizer
                if np.max(np.abs(updated - scores)) < 0.001:
                    scores = updated
                    break
                scores = updated
            self.graph = scores
            self.dirty = False
        home_strength = self.graph[self.indices[home]] if home in self.indices else 0.0
        away_strength = self.graph[self.indices[away]] if away in self.indices else 0.0
        return float(home_strength - away_strength)


def _update(game, teams, network, box):
    h, a = game["home_id"], game["away_id"]
    home, away = teams[h], teams[a]
    for team in (home, away):
        _advance(team, game["scheduled_utc"])
    home_field = 0.0 if game["neutral"] else _HOME_POINTS
    margin = game["home_score"] - game["away_score"]
    home.margins.append(margin)
    away.margins.append(-margin)
    expected = 1 / (1 + 10 ** (-(home.elo - away.elo + home_field * 20) / 400))
    actual = (1 + int(margin > 0) - int(margin < 0)) / 2
    elo_change = 24 * (actual - expected) * min(2.5, 1 + abs(margin) / 35)
    home.elo += elo_change
    away.elo -= elo_change
    network.update(h, a, margin - home_field)

    for team, opponent, points, team_id in (
        (home, away, game["home_score"] - home_field / 2, h),
        (away, home, game["away_score"] + home_field / 2, a),
    ):
        _posterior(team.offense[0], opponent.defense[0], points, 0)
        for channel, yards in enumerate(
            box.get((game["game_id"], team_id), ()), start=1
        ):
            if yards is None or not np.isfinite(yards) or not -3 <= yards <= 35:
                continue
            _posterior(team.offense[channel], opponent.defense[channel], yards, channel)
            team.raw_for[channel - 1] += 0.16 * (yards - team.raw_for[channel - 1])
            opponent.raw_against[channel - 1] += 0.16 * (
                yards - opponent.raw_against[channel - 1]
            )


def _forecast(game, teams, network):
    h, a = game["home_id"], game["away_id"]
    home, away = teams[h], teams[a]
    home_field = 0.0 if game["neutral"] else 1.0
    points_home = _PRIOR[0] + home.offense[0].mean - away.defense[0].mean
    points_away = _PRIOR[0] + away.offense[0].mean - home.defense[0].mean
    row = {
        "home_field": home_field,
        "elo_margin": (home.elo - away.elo) / 20,
        "rolling5_margin": (
            sum(home.margins) / max(1, len(home.margins))
            - sum(away.margins) / max(1, len(away.margins))
        ),
        "bayes_home_points": points_home,
        "bayes_away_points": points_away,
        "bayes_margin": points_home - points_away,
        "graph_margin": network.graph_margin(h, a),
        "matrix_factor_margin": network.factor(h, a),
    }
    # Use identical matchup construction for both efficiency controls.
    for suffix, team, opponent in (("home", home, away), ("away", away, home)):
        for index, name in enumerate(("pass", "rush"), start=1):
            row[f"raw_{name}_{suffix}"] = (
                team.raw_for[index - 1] + opponent.raw_against[index - 1]
            ) / 2
            row[f"adjusted_{name}_{suffix}"] = (
                _PRIOR[index] + team.offense[index].mean - opponent.defense[index].mean
            )
        for family in ("raw", "adjusted"):
            row[f"{family}_pass_rush_{suffix}"] = (
                row[f"{family}_pass_{suffix}"] - _PRIOR[1]
            ) * (row[f"{family}_rush_{suffix}"] - _PRIOR[2])
    return row


def build(tables: Path, games: pl.DataFrame) -> pl.DataFrame:
    """Replay usable results in strict publication order. Ratings use fixed rules across folds."""
    box_fields = ("yards_per_pass", "yards_per_rush_attempt")
    box = {
        (game, team): vals
        for game, team, *vals in pl.read_parquet(
            tables / "box/team_box.parquet", columns=["game_id", "team_id", *box_fields]
        ).iter_rows()
    }
    schema = {
        "game_id": pl.Int64,
        "history_at": pl.Datetime("us", "UTC"),
        **{column: pl.Float64 for _, cols in VARIANTS.values() for column in cols},
    }
    if games.is_empty():
        return pl.DataFrame(schema=schema)
    if games["game_id"].null_count() or games["game_id"].n_unique() != games.height:
        raise ValueError("game_id must identify a unique game")
    if games["decision_at"].null_count():
        raise ValueError("game decisions require timestamps")
    rows = games.sort("decision_at", "game_id").to_dicts()
    history = sorted(
        (
            game
            for game in rows
            if game["available_at"] is not None
            and game["home_score"] is not None
            and game["away_score"] is not None
        ),
        key=lambda game: (game["available_at"], game["scheduled_utc"], game["game_id"]),
    )
    teams = defaultdict(_Team)
    network = _Network()
    cursor = 0
    output = []
    last = None
    for game in rows:
        while (
            cursor < len(history)
            and history[cursor]["available_at"] < game["decision_at"]
        ):
            past = history[cursor]
            if past["available_at"] <= past["scheduled_utc"]:
                raise ValueError("game result availability must follow kickoff")
            _update(past, teams, network, box)
            last = past["available_at"]
            cursor += 1
        output.append(
            {
                "game_id": game["game_id"],
                "history_at": last,
                **_forecast(game, teams, network),
            }
        )
    return pl.DataFrame(output, schema=schema)
