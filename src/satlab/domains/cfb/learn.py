"""Saved scores and fitted coefficients the Learn tab teaches from."""

from pathlib import Path

from satlab.core import zoo

# One fitted state per lesson demo: the latest held-out season of each model.
DEMO_STATES = {
    "batch2": {"prior_logistic": "batch2_prior_logistic_2025"},
    "batch3": {
        "line_logistic": "batch3_in_game_line_logistic_2025",
        "joint_simulator": "batch3_scores_2025",
        "cover_bias": "batch3_cover_bias_2025",
    },
}
LARGE = {"cbm", "members", "base"}


def lessons(home: Path) -> dict:
    """Batch 2 and 3 catalogs plus small model states; missing batches are None."""
    result = {"batch2": None, "batch3": None, "states": {}}
    for family, picks in DEMO_STATES.items():
        folder = home / family / "zoo"
        if not (folder / "catalog.js").is_file():
            continue
        catalog = zoo.read_catalog(folder)
        # Lessons only need held-out scores, not per-situation breakdowns.
        result[family] = {
            key: catalog[key]
            for key in ("summary", "runs", "lines", "market_bias")
            if key in catalog and (family == "batch3" or key == "summary")
        }
        ids = {run["id"] for run in catalog["runs"]}
        for name, run_id in picks.items():
            if run_id in ids:
                state = zoo.load(folder, run_id)
                result["states"][name] = {
                    key: value for key, value in state.items() if key not in LARGE
                } | {"run": run_id}
    return result
