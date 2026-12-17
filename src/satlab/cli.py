import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

from satlab.core.contracts import ContractError, finite, unique_key, utc
from satlab.core.metrics import mae
from satlab.models.baselines import MeanRegressor


def baseline(path: Path, cutoff: datetime) -> dict:
    try:
        frame = pl.read_csv(path, infer_schema=False, glob=False)
    except OSError as exc:
        raise ContractError("read_failed", "path", 4) from exc
    except pl.exceptions.PolarsError as exc:
        raise ContractError("invalid_csv", "path") from exc
    fields = ["row_id", "decision_at", "label_available_at", "target"]
    if sorted(frame.columns) != sorted(fields):
        raise ContractError("invalid_schema", "header")
    seen = set()
    train, evaluation = {}, {}
    late = 0
    for raw_id, decision, available, value in frame.select(fields).iter_rows():
        key = unique_key(raw_id, seen, "row_id")
        when = utc(decision, key + ".decision_at")
        ready = utc(available, key + ".label_available_at")
        target = finite(value, key + ".target")
        if when >= cutoff:
            evaluation[key] = target
        elif ready < cutoff:
            train[key] = target
        else:
            late += 1
    if not train:
        raise ContractError("empty_training", "cutoff", 3)
    if not evaluation:
        raise ContractError("empty_evaluation", "cutoff", 3)
    train_ids, evaluation_ids = sorted(train), sorted(evaluation)
    model = MeanRegressor.fit([train[k] for k in train_ids])
    predictions = model.predict(evaluation_ids)
    return {
        "train_ids": train_ids,
        "evaluation_ids": evaluation_ids,
        "predictions": predictions,
        "mae": mae([evaluation[k] for k in evaluation_ids], list(predictions.values())),
        "mean": model.mean,
        "exclusions": {"late_label": late} if late else {},
    }


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ContractError("invalid_arguments", "arguments")


def main() -> int:
    parser = Parser(prog="satlab")
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("baseline")
    run.add_argument("path", type=Path)
    run.add_argument("--cutoff", required=True)
    try:
        args = parser.parse_args()
        result = baseline(args.path, utc(args.cutoff, "cutoff"))
    except ContractError as exc:
        print(json.dumps({"error": exc.code, "key": exc.key}))
        print(exc.code, exc.key, file=sys.stderr)
        return exc.status
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
