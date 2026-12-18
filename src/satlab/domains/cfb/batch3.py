"""Train, score and publish Batch 3: line-informed models and market bias."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from satlab.core import zoo
from satlab.domains.cfb import (
    batch3_bias,
    batch3_in_game,
    batch3_lines,
    batch3_scores,
    research,
)


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(runs):
    """Average each model's held-out scores across the non-stress seasons."""
    rows = {}
    for run in runs:
        if run["stress"]:
            continue
        if run["task"] == "score_distribution":
            for family, values in run["families"].items():
                for model, loss in (
                    ("joint_simulator", values["metrics"]["log_loss"]),
                    ("normal", values["normal_log_loss"]),
                ):
                    rows.setdefault((run["task"], family, model), []).append(loss)
        elif run["task"] == "cover_bias":
            rows.setdefault((run["task"], "cover", "cover_bias"), []).append(
                run["metrics"]["log_loss"]
            )
            rows.setdefault((run["task"], "cover", "constant"), []).append(
                run["constant_log_loss"]
            )
        else:
            rows.setdefault((run["task"], "win", run["model"]), []).append(
                run["metrics"]["log_loss"]
            )
    return [
        {
            "task": task,
            "outcome": outcome,
            "model": model,
            "log_loss": float(np.mean(values)),
            "seasons": len(values),
        }
        for (task, outcome, model), values in sorted(rows.items())
    ]


def publish(home: Path):
    root = home / "batch3"
    destination = root / "zoo"
    if destination.exists():
        raise FileExistsError(destination)
    tables = research.verified_tables(home)
    lines, coverage = batch3_lines.build(home, tables)
    runs, models = [], {}
    in_game_runs, states, in_game_predictions = batch3_in_game.run(home, lines, tables)
    score_runs, score_states, score_predictions = batch3_scores.run(home, lines, tables)
    bias_runs, bias_states, bias_predictions, bias_summary = batch3_bias.run(
        home, tables, lines
    )
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as directory:
        stage = Path(directory)
        predictions = stage / "predictions"
        predictions.mkdir()
        lines.write_parquet(stage / "lines.parquet")
        for name, frames in (
            ("in_game", in_game_predictions),
            ("scores", score_predictions),
            ("cover", bias_predictions),
        ):
            for season, frame in frames.items():
                frame.write_parquet(predictions / f"{name}_{season}.parquet")
        states |= score_states | bias_states
        for run in [*in_game_runs, *score_runs, *bias_runs]:
            # Control runs are Batch 2 predictions, so they have no new state.
            state = states.get(run["id"]) or {
                "algorithm": "batch2_control",
                "columns": [],
                "source": f"batch2_{run['model']}_{run['season']}",
            }
            models[run["id"]] = state
            runs.append(
                _plain(
                    run
                    | {"algorithm": state["algorithm"], "features": state["columns"]}
                )
            )
        zoo.publish(
            stage / "zoo",
            _plain(
                {
                    "family": "batch3",
                    "snapshot": tables.parent.name,
                    "runs": runs,
                    "summary": _summary(runs),
                    "lines": coverage | {"sha256": _checksum(stage / "lines.parquet")},
                    "market_bias": bias_summary,
                }
            ),
            _plain(models),
        )
        for path in sorted(stage.iterdir()):
            path.rename(root / path.name)
    return runs


def verify(home: Path):
    root = home / "batch3"
    catalog = zoo.verify(root / "zoo")
    if catalog["snapshot"] != research.verified_tables(home).parent.name:
        raise ValueError("Batch 3 archive version differs from the local dataset")
    if _checksum(root / "lines.parquet") != catalog["lines"]["sha256"]:
        raise ValueError("Batch 3 line checksum mismatch")
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["publish", "verify"])
    parser.add_argument("--home", type=Path, default=Path(".local"))
    args = parser.parse_args()
    if args.action == "publish":
        print(f"Published {len(publish(args.home))} Batch 3 runs.")
    else:
        print(f"Verified {len(verify(args.home)['runs'])} Batch 3 runs.")


if __name__ == "__main__":
    main()
