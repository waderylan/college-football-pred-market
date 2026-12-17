from collections import deque
from statistics import mean

from satlab.core.features import FactInput, FeatureInputs, FeatureSpec, MissingValue
from satlab.core.news import news_feature
from satlab.domains.cfb.source import OUTCOME_SOURCE, SCHEDULE_SOURCE

_DECISION_FIELDS = {"group_id": str, "home_id": str, "away_id": str, "neutral": bool}
_OUTCOMES = FactInput(
    OUTCOME_SOURCE,
    {"home_id": str, "away_id": str, "home_score": int, "away_score": int},
    exclude_key_field="group_id",
    event_before_decision=True,
)
_SCHEDULE = FactInput(SCHEDULE_SOURCE, {"neutral": bool}, exclude_key_field="group_id")

_FORM_WINDOW = 5
_ELO_INITIAL = 1500.0
_ELO_HOME = 55.0
_ELO_K = 20.0
_ELO_SCALE = 400.0


def _chronological(outcomes):
    return sorted(outcomes, key=lambda outcome: (outcome.event_at, outcome.key))


def _form(decision, facts, upstream):
    home, away = decision["home_id"], decision["away_id"]
    margins = {team: deque(maxlen=_FORM_WINDOW) for team in (home, away)}
    for outcome in _chronological(facts["outcomes"]):
        result = outcome.payload
        margin = float(result["home_score"] - result["away_score"])
        if result["home_id"] in margins:
            margins[result["home_id"]].append(margin)
        if result["away_id"] in margins:
            margins[result["away_id"]].append(-margin)
    home_mean = mean(margins[home]) if margins[home] else None
    away_mean = mean(margins[away]) if margins[away] else None
    if home_mean is None and away_mean is None:
        diff = MissingValue("no_team_history")
    elif home_mean is None:
        diff = MissingValue("no_home_history")
    elif away_mean is None:
        diff = MissingValue("no_away_history")
    else:
        diff = home_mean - away_mean
    return {
        "mean_margin_home": MissingValue("no_home_history")
        if home_mean is None
        else home_mean,
        "mean_margin_away": MissingValue("no_away_history")
        if away_mean is None
        else away_mean,
        "form_diff": diff,
        "prior_count_home": len(margins[home]),
        "prior_count_away": len(margins[away]),
        "home_edge": int(not decision["neutral"]),
    }


def _probability(delta):
    return 1.0 / (1.0 + 10.0 ** (-delta / _ELO_SCALE))


def _elo(decision, facts, upstream):
    neutral_sites = {fact.key: fact.payload["neutral"] for fact in facts["schedule"]}
    ratings = {}
    for outcome in _chronological(facts["outcomes"]):
        if outcome.key not in neutral_sites:
            continue
        result = outcome.payload
        home, away = result["home_id"], result["away_id"]
        home_rating = ratings.get(home, _ELO_INITIAL)
        away_rating = ratings.get(away, _ELO_INITIAL)
        adjustment = 0.0 if neutral_sites[outcome.key] else _ELO_HOME
        margin = result["home_score"] - result["away_score"]
        actual = 0.5 if margin == 0 else float(margin > 0)
        change = _ELO_K * (
            actual - _probability(home_rating + adjustment - away_rating)
        )
        ratings[home] = home_rating + change
        ratings[away] = away_rating - change
    home = ratings.get(decision["home_id"], _ELO_INITIAL)
    away = ratings.get(decision["away_id"], _ELO_INITIAL)
    delta = home - away + (0.0 if decision["neutral"] else _ELO_HOME)
    return {
        "elo_home": home,
        "elo_away": away,
        "elo_delta": delta,
        "elo_probability": _probability(delta),
    }


FORM = FeatureSpec(
    name="form",
    version="1",
    inputs=FeatureInputs(_DECISION_FIELDS, {"outcomes": _OUTCOMES}),
    outputs={
        "mean_margin_home": float,
        "mean_margin_away": float,
        "form_diff": float,
        "prior_count_home": int,
        "prior_count_away": int,
        "home_edge": int,
    },
    compute=_form,
)
ELO = FeatureSpec(
    name="elo",
    version="1",
    inputs=FeatureInputs(
        _DECISION_FIELDS, {"outcomes": _OUTCOMES, "schedule": _SCHEDULE}
    ),
    outputs={
        "elo_home": float,
        "elo_away": float,
        "elo_delta": float,
        "elo_probability": float,
    },
    compute=_elo,
)
NEWS = news_feature("cfb.news", {"home": "home_id", "away": "away_id"})
FEATURE_SPECS = {spec.name: spec for spec in (FORM, ELO, NEWS)}
