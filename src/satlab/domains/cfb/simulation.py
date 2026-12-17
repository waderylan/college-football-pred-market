"""Regulation-only possession transitions and paired score simulations."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from math import ceil, isfinite, sqrt
from numbers import Integral, Real

import numpy as np

from satlab.core.contracts import ContractError
from satlab.core.metrics import crps
from satlab.domains.cfb.drives import DRIVE_OUTCOMES as OUTCOMES
from satlab.domains.cfb.drives import DRIVE_POINTS, Drive

_STANDARD_MARKS = {
    "touchdown": (7, 0, 25),
    "field_goal": (3, 0, 25),
    "empty": (0, 0, 25),
    "defensive_score": (0, 7, 25),
    "safety": (0, 2, 25),
    "expiration": (0, 0, 25),
}
_EXPIRATION = OUTCOMES.index("expiration")
_QUARTER = 900
_HALF = 1800
_GAME = 3600
_LIMIT = 200
_MIN_BIN = 3


@dataclass(frozen=True)
class GameState:
    home_id: str
    away_id: str
    possession_id: str | None = None
    field_position: int = 25
    remaining: int = _GAME
    home_score: int = 0
    away_score: int = 0
    second_half_receiver: str | None = None
    home_rating: float = 1500.0
    away_rating: float = 1500.0
    possessions: int = 0


@dataclass(frozen=True)
class DriveResult:
    outcome: str
    offense_points: int
    defense_points: int
    duration: int
    next_position: int


def _whole(value, lower, upper):
    return (
        isinstance(value, Integral)
        and not isinstance(value, bool)
        and lower <= value <= upper
    )


def _state(state):
    teams = (state.home_id, state.away_id)
    if (
        any(not isinstance(team, str) or not team.strip() for team in teams)
        or teams[0] == teams[1]
        or state.possession_id not in (*teams, None)
        or state.second_half_receiver not in (*teams, None)
        or not _whole(state.field_position, 1, 99)
        or not _whole(state.remaining, 0, _GAME)
        or not _whole(state.possessions, 0, _LIMIT)
        or not _whole(state.home_score, 0, 2**31 - 1)
        or not _whole(state.away_score, 0, 2**31 - 1)
        or any(
            isinstance(rating, bool)
            or not isinstance(rating, Real)
            or not isfinite(rating)
            for rating in (state.home_rating, state.away_rating)
        )
    ):
        raise ContractError("invalid_game_state", "simulation")
    return replace(
        state,
        possession_id=state.possession_id or state.home_id,
        second_half_receiver=state.second_half_receiver or state.away_id,
    )


def _period(remaining):
    return 4 - (remaining - 1) // _QUARTER


def _to_period_end(remaining):
    return (remaining - 1) % _QUARTER + 1


def _to_half_end(remaining):
    return (remaining - 1) % _HALF + 1


def _check_result(result):
    if not _whole(result.duration, 1, _GAME):
        raise ContractError("invalid_drive_duration", result.outcome)
    if (
        (result.offense_points, result.defense_points)
        not in DRIVE_POINTS.get(result.outcome, ())
        or not _whole(result.offense_points, 0, 8)
        or not _whole(result.defense_points, 0, 8)
        or not _whole(result.next_position, 1, 99)
    ):
        raise ContractError("invalid_drive_result", result.outcome)


def _advance(state, result):
    if not state.remaining:
        raise ContractError("regulation_complete", "simulation")
    if state.possessions >= _LIMIT:
        raise ContractError("possession_limit", "simulation", 3)

    to_half = _to_half_end(state.remaining)
    remaining = state.remaining - min(result.duration, to_half)
    home_on_offense = state.possession_id == state.home_id
    other_team = state.away_id if home_on_offense else state.home_id
    next_team = (
        state.possession_id
        if result.outcome in ("defensive_score", "expiration")
        else other_team
    )
    field_position = result.next_position
    offense_points = result.offense_points if result.duration <= to_half else 0
    defense_points = result.defense_points if result.duration <= to_half else 0
    if state.remaining > _HALF and remaining == _HALF:
        next_team = state.second_half_receiver
        field_position = 25
    return replace(
        state,
        remaining=remaining,
        possession_id=next_team if remaining else None,
        field_position=field_position,
        home_score=state.home_score
        + (offense_points if home_on_offense else defense_points),
        away_score=state.away_score
        + (defense_points if home_on_offense else offense_points),
        possessions=state.possessions + 1,
    )


def advance_possession(state: GameState, result: DriveResult) -> GameState:
    """Apply one completed possession, with halftime and regulation boundaries."""
    state = _state(state)
    _check_result(result)
    if (
        result.outcome == "expiration"
        and state.remaining
        and result.duration != _to_period_end(state.remaining)
    ):
        raise ContractError("invalid_expiration_duration", "simulation")
    return _advance(state, result)


def _field_bin(position):
    return position // 20


def _lead(home_on_offense, home_score, away_score):
    margin = home_score - away_score
    if not home_on_offense:
        margin = -margin
    return int(margin > 0) - int(margin < 0)


def _predictors(
    home_on_offense, home, away, position, home_score, away_score, period, remaining
):
    if home_on_offense:
        return home, away, position, home_score - away_score, period, remaining
    return away, home, position, away_score - home_score, period, remaining


def _smoothed(counts):
    total = len(OUTCOMES) + sum(counts)
    return np.asarray([(count + 1) / total for count in counts])


def _take(values, uniform):
    return values[int(uniform * len(values))]


@dataclass
class _TrainingPools:
    scores: dict
    league_scores: np.ndarray
    marks: dict
    league_marks: dict
    durations: dict
    outcome_durations: dict
    league_durations: list
    expiration_limit: int


@dataclass
class FittedSimulator:
    scoring: str
    pace: str
    fixed_per_team: int
    pools: _TrainingPools
    tree: object = None
    tree_classes: tuple[int, ...] = ()

    def _probabilities(self, states, fallbacks):
        if self.tree is not None:
            rows = np.asarray(
                [
                    _predictors(
                        s.possession_id == s.home_id,
                        s.home_rating,
                        s.away_rating,
                        s.field_position,
                        s.home_score,
                        s.away_score,
                        _period(s.remaining),
                        s.remaining,
                    )
                    for s in states
                ]
            )
            unique, inverse = np.unique(rows, axis=0, return_inverse=True)
            outputs = np.zeros((len(unique), len(OUTCOMES)))
            outputs[:, self.tree_classes] = self.tree.predict_proba(
                unique, thread_count=1
            )
            return outputs[inverse]

        if self.scoring == "catboost":
            fallbacks["scoring:single_class"] += len(states)
        result = []
        for state in states:
            values = self.pools.scores.get(_field_bin(state.field_position))
            if values is None:
                fallbacks["scoring:league"] += 1
                values = self.pools.league_scores
            result.append(values)
        return np.asarray(result)

    def _result(self, state, probabilities, uniforms, fixed_duration, fallbacks):
        outcome_draw, mark_draw, pace_draw = uniforms
        to_period = _to_period_end(state.remaining)
        allow_expiration = (
            fixed_duration == to_period
            if fixed_duration is not None
            else to_period <= self.pools.expiration_limit
        )
        if not allow_expiration:
            probabilities[_EXPIRATION] = 0
        if not probabilities.any():
            probabilities[:] = self.pools.league_scores
            probabilities[_EXPIRATION] = 0
            fallbacks["scoring:legal_league"] += 1
        running = np.cumsum(probabilities)
        category = int(
            np.searchsorted(running, outcome_draw * running[-1], side="right")
        )
        outcome = OUTCOMES[category]
        marks = self.pools.marks.get((_field_bin(state.field_position), outcome))
        if marks is None:
            marks = self.pools.league_marks.get(outcome)
            fallbacks["mark:league" if marks else "mark:default"] += 1
        offense, defense, position = _take(
            marks or [_STANDARD_MARKS[outcome]], mark_draw
        )
        if fixed_duration is not None:
            duration = fixed_duration
        elif outcome == "expiration":
            duration = to_period
        else:
            lead = _lead(
                state.possession_id == state.home_id, state.home_score, state.away_score
            )
            durations = self.pools.durations.get(
                (outcome, _period(state.remaining), lead)
            )
            if not durations:
                durations = self.pools.outcome_durations.get(outcome)
                fallbacks["duration:outcome" if durations else "duration:league"] += 1
            duration = _take(durations or self.pools.league_durations, pace_draw)
        return DriveResult(outcome, offense, defense, duration, position)

    def sample(self, state: GameState, *, draws=1000, seed=42, pace=None):
        initial = _state(state)
        pace = self.pace if pace is None else pace
        if pace not in ("fixed", "conditional"):
            raise ContractError("invalid_pace_model", str(pace))
        if not _whole(draws, 1, 50_000) or not _whole(seed, 0, 2**32 - 1):
            raise ContractError("invalid_simulation_draws", "draws/seed")
        generator = np.random.default_rng(seed)
        fallbacks = Counter()
        samples = []
        for start in range(0, draws, 512):
            count = min(512, draws - start)
            uniforms = generator.random((count, _LIMIT, 3))
            states = [initial] * count
            slots = [
                ceil(_to_half_end(initial.remaining) * self.fixed_per_team / _HALF)
            ] * count
            for step in range(_LIMIT):
                positions = [index for index, row in enumerate(states) if row.remaining]
                if not positions:
                    break
                probabilities = self._probabilities(
                    [states[i] for i in positions], fallbacks
                )
                for index, probability in zip(positions, probabilities, strict=True):
                    before = states[index]
                    duration = (
                        ceil(_to_half_end(before.remaining) / slots[index])
                        if pace == "fixed"
                        else None
                    )
                    result = self._result(
                        before, probability, uniforms[index, step], duration, fallbacks
                    )
                    after = _advance(before, result)
                    states[index] = after
                    if pace == "fixed":
                        crossed_half = (
                            before.remaining > _HALF and after.remaining == _HALF
                        )
                        slots[index] = (
                            self.fixed_per_team if crossed_half else slots[index] - 1
                        )
            for final in states:
                if final.remaining:
                    raise ContractError("possession_limit", "simulation", 3)
                samples.append(
                    {
                        "home_score": int(final.home_score),
                        "away_score": int(final.away_score),
                        "possessions": int(final.possessions),
                    }
                )
        return {"samples": samples, "fallbacks": dict(sorted(fallbacks.items()))}


def fit_simulator(
    drives: Iterable[Drive],
    *,
    scoring="empirical",
    pace="fixed",
    seed=42,
    ratings: Mapping[str, tuple[float, float]] | None = None,
) -> FittedSimulator:
    """Fit both pace controls on the same previously completed drive cohort."""
    if scoring not in ("empirical", "catboost") or pace not in ("fixed", "conditional"):
        raise ContractError("invalid_simulation_model", f"{scoring}/{pace}")
    if not _whole(seed, 0, 2**32 - 1):
        raise ContractError("invalid_simulation_seed", "seed")
    rows = sorted(
        drives, key=lambda drive: (drive.game_id, -drive.remaining, drive.drive_id)
    )
    if not rows:
        raise ContractError("empty_drive_history", "simulation", 3)
    ratings = {} if ratings is None else ratings
    games = set()
    counts = defaultdict(Counter)
    league = Counter()
    marks, league_marks = defaultdict(list), defaultdict(list)
    durations, outcome_durations = defaultdict(list), defaultdict(list)
    league_durations = []
    inputs, targets = [], []
    for drive in rows:
        games.add(drive.game_id)
        home_on_offense = drive.possession_id == drive.home_id
        points = (drive.home_points, drive.away_points)
        offense, defense = points if home_on_offense else points[::-1]
        mark = (offense, defense, drive.next_position)
        _check_result(DriveResult(drive.outcome, *mark[:2], drive.duration, mark[2]))
        outcome, field_bin = drive.outcome, _field_bin(drive.field_position)
        counts[field_bin][outcome] += 1
        league[outcome] += 1
        marks[field_bin, outcome].append(mark)
        league_marks[outcome].append(mark)
        lead = _lead(home_on_offense, drive.home_score, drive.away_score)
        durations[outcome, drive.period, lead].append(drive.duration)
        outcome_durations[outcome].append(drive.duration)
        league_durations.append(drive.duration)
        if scoring == "catboost":
            home, away = ratings.get(drive.game_id, (1500.0, 1500.0))
            inputs.append(
                _predictors(
                    home_on_offense,
                    home,
                    away,
                    drive.field_position,
                    drive.home_score,
                    drive.away_score,
                    drive.period,
                    drive.remaining,
                )
            )
            targets.append(outcome)
    pools = _TrainingPools(
        scores={
            field: _smoothed([counter[outcome] for outcome in OUTCOMES])
            for field, counter in counts.items()
            if sum(counter.values()) >= _MIN_BIN
        },
        league_scores=_smoothed([league[outcome] for outcome in OUTCOMES]),
        marks={key: values for key, values in marks.items() if len(values) >= _MIN_BIN},
        league_marks=dict(league_marks),
        durations=dict(durations),
        outcome_durations=dict(outcome_durations),
        league_durations=league_durations,
        expiration_limit=max(outcome_durations.get("expiration", [60])),
    )
    fixed = max(1, int(len(rows) / (2 * len(games)) + 0.5))
    result = FittedSimulator(scoring, pace, fixed, pools)
    if scoring == "catboost" and len(league) >= 2:
        from catboost import CatBoostClassifier, CatBoostError

        tree = CatBoostClassifier(
            iterations=50,
            depth=4,
            learning_rate=0.05,
            loss_function="MultiClass",
            thread_count=1,
            task_type="CPU",
            random_seed=int(seed),
            allow_writing_files=False,
            verbose=False,
        )
        try:
            tree.fit(inputs, targets)
        except CatBoostError as exc:
            raise ContractError("invalid_drive_fit", "catboost") from exc
        result.tree = tree
        result.tree_classes = tuple(OUTCOMES.index(label) for label in tree.classes_)
    return result


def _score_pair(pair):
    if isinstance(pair, Mapping):
        pair = pair.get("home_score"), pair.get("away_score")
    try:
        home, away = pair
    except (ValueError, TypeError) as exc:
        raise ContractError("invalid_score_pair", "regulation") from exc
    if not _whole(home, 0, 2**31 - 1) or not _whole(away, 0, 2**31 - 1):
        raise ContractError("invalid_score_pair", "regulation")
    return int(home), int(away)


def summarize_draws(samples, *, actual=None, period="regulation"):
    if period != "regulation":
        raise ContractError("incompatible_score_period", str(period))
    if (
        isinstance(actual, Mapping)
        and actual.get("period", "regulation") != "regulation"
    ):
        raise ContractError("incompatible_score_period", str(actual["period"]))
    pairs = [_score_pair(sample) for sample in samples]
    if not pairs:
        raise ContractError("empty_score_draws", "regulation", 3)
    home, away = zip(*pairs, strict=True)
    margins = [h - a for h, a in pairs]
    totals = [h + a for h, a in pairs]
    probabilities = {
        "home_probability": sum(value > 0 for value in margins) / len(pairs),
        "tie_probability": margins.count(0) / len(pairs),
        "away_probability": sum(value < 0 for value in margins) / len(pairs),
    }
    result = {
        **probabilities,
        "margins": margins,
        "totals": totals,
        "mcse": {
            key: sqrt(value * (1 - value) / len(pairs))
            for key, value in probabilities.items()
        },
    }
    if actual is not None:
        h, a = _score_pair(actual)
        result["crps"] = {
            "home": crps(h, home),
            "away": crps(a, away),
            "margin": crps(h - a, margins),
            "total": crps(h + a, totals),
        }
    return result
