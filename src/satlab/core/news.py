"""Optional, group-scoped headline features for any decision domain."""

import re
from datetime import timedelta
from functools import cache, lru_cache
from importlib.metadata import version
from statistics import fmean
from unicodedata import normalize

from satlab.core.features import FactInput, FeatureInputs, FeatureSpec, MissingValue


@cache
def _analyzer():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


@lru_cache(maxsize=8192)
def tone(headline: str) -> float:
    """English headline tone. No sentiment target or implied outcome direction."""
    return float(_analyzer().polarity_scores(headline)["compound"])


def fingerprint(headline: str) -> str:
    return " ".join(re.findall(r"\w+", normalize("NFKC", headline).casefold()))


def news_feature(
    source: str, subjects: dict[str, str], *, days: int = 7
) -> FeatureSpec:
    """Bind names to decision entity fields. The replay engine handles corrections and retractions."""
    if not subjects or type(days) is not int or days <= 0:
        raise ValueError("news requires subjects and a positive lookback")
    fields = tuple(sorted(subjects.items()))
    outputs = {}
    for label, _ in fields:
        outputs.update(
            {
                f"news_{label}_count": int,
                f"news_{label}_tone": float,
                f"news_{label}_age_hours": float,
            }
        )

    def compute(decision, facts, upstream):
        at = decision["decision_at"]
        start = at - timedelta(days=days)
        grouped = {decision[field]: {} for _, field in fields}
        for item in facts["articles"]:
            record = item.payload
            if record["group_id"] != decision["group_id"] or item.event_at < start:
                continue
            selected = grouped.get(record["subject_id"])
            if selected is None:
                continue
            headline = record["headline"]
            key = fingerprint(headline)
            # Count syndicated copies once. Later reposts cannot refresh the clock.
            candidate = (item.event_at, item.key, headline)
            if key and (key not in selected or candidate < selected[key]):
                selected[key] = candidate
        result = {}
        for label, field in fields:
            stories = grouped[decision[field]].values()
            missing = MissingValue("no_visible_news")
            result[f"news_{label}_count"] = len(stories)
            result[f"news_{label}_tone"] = (
                fmean(tone(h) for _, _, h in stories) if stories else missing
            )
            result[f"news_{label}_age_hours"] = (
                (at - max(time for time, _, _ in stories)).total_seconds() / 3600
                if stories
                else missing
            )
        return result

    return FeatureSpec(
        name="news",
        version=f"1-vader{version('vaderSentiment')}-{days}-{fields}",
        inputs=FeatureInputs(
            {"group_id": str, **dict.fromkeys(subjects.values(), str)},
            {
                "articles": FactInput(
                    source,
                    {"group_id": str, "subject_id": str, "headline": str},
                    event_before_decision=True,
                )
            },
        ),
        outputs=outputs,
        compute=compute,
    )
