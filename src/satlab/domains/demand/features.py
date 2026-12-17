"""Entity-specific sales lags using only visible pre-target observations."""

from statistics import mean

from satlab.core.features import FactInput, FeatureInputs, FeatureSpec, MissingValue
from satlab.domains.demand.source import SALES_SOURCE


def _history(decision, facts, upstream):
    target = decision["decision_at"].date()
    subject = decision["subject_id"]
    known = sorted(
        (fact.event_at.date().toordinal(), fact.payload["units"])
        for fact in facts["sales"]
        if fact.payload["subject_id"] == subject
    )
    previous = dict(known[-7:])
    lag = previous.get(target.toordinal() - 7)
    return {
        "lag_7": float(lag) if lag is not None else MissingValue("lag_day_unavailable"),
        "trailing_mean_7": mean(map(float, previous.values()))
        if previous
        else MissingValue("no_prior_sales"),
        "day_of_week": target.weekday(),
        "visible_days": len(previous),
    }


HISTORY = FeatureSpec(
    name="history",
    version="1",
    inputs=FeatureInputs(
        decision_fields={"subject_id": str},
        facts={
            "sales": FactInput(
                SALES_SOURCE,
                {"subject_id": str, "units": int},
                event_before_decision=True,
            ),
        },
    ),
    outputs={
        "lag_7": float,
        "trailing_mean_7": float,
        "day_of_week": int,
        "visible_days": int,
    },
    compute=_history,
)
FEATURE_SPECS = {HISTORY.name: HISTORY}
