"""Train a portable regression bundle, or verify its exported predictions on CPU."""

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from satlab.core.artifacts import checksum, digest
from satlab.core.bundle import load_bundle
from satlab.core.contracts import ContractError
from satlab.core.device import resolve_device
from satlab.core.model import FeatureMatrix
from satlab.core.store import canonical_json
from satlab.models.mlp import load_model, train_mlp

VERSION = 1
TOLERANCE = 1e-5


def _matrix(rows, bundle, columns):
    return FeatureMatrix(
        tuple(columns),
        tuple(
            tuple(bundle["features"][row["row_id"]][name] for name in columns)
            for row in rows
        ),
    )


def _by_fold(rows):
    folds = defaultdict(list)
    for row in sorted(rows, key=lambda row: (row["fold_id"], row["row_id"])):
        folds[row["fold_id"]].append(row)
    return folds


def _verify_result(bundle, result: Path) -> dict:
    try:
        marker = result / "result.json"
        if result.is_symlink() or marker.is_symlink():
            raise ValueError("unexpected result link")
        metadata = json.loads(marker.read_text(encoding="utf-8"))
        evaluation = _by_fold(bundle["folds"]["evaluation"])
        if (
            metadata["version"] != VERSION
            or metadata["bundle_digest"] != digest(bundle["manifest"])
            or metadata["snapshot_id"] != bundle["manifest"]["snapshot_id"]
            or metadata["columns"] != sorted(bundle["manifest"]["feature_schema"])
            or set(metadata["folds"]) != evaluation.keys()
        ):
            raise ValueError("result identity")
        expected_files = {"result.json"}
        parity = 0.0
        total = 0
        for index, (fold_id, rows) in enumerate(evaluation.items()):
            record = metadata["folds"][fold_id]
            name = f"fold-{index:03}.npz"
            weights = result / name
            expected_files.add(name)
            if weights.is_symlink() or checksum(weights) != record["sha256"]:
                raise ValueError("portable weight checksum")
            expected = record["predictions"]
            if [row["row_id"] for row in expected] != [row["row_id"] for row in rows]:
                raise ValueError("prediction row IDs")
            portable = load_model(weights)
            if (
                portable.snapshot_id != metadata["snapshot_id"]
                or portable.epoch != record["epochs"]
            ):
                raise ValueError("portable weight lineage")
            actual = portable.predict(_matrix(rows, bundle, metadata["columns"]))
            target = np.asarray(
                [row["prediction"] for row in expected], dtype=np.float32
            )
            actual = np.asarray(actual, dtype=np.float32)
            if not np.allclose(actual, target, atol=TOLERANCE, rtol=TOLERANCE):
                raise ContractError("portable_prediction_mismatch", fold_id, 4)
            parity = max(parity, float(np.max(np.abs(actual - target), initial=0)))
            total += len(expected)
        if {child.name for child in result.iterdir()} != expected_files:
            raise ValueError("unexpected result files")
    except ContractError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise ContractError("invalid_portable_result", "result", 4) from exc
    return {"status": "verified", "predictions": total, "max_absolute_delta": parity}


def _train(bundle, args, stage):
    if bundle["config"]["metric"] != "mae":
        raise ContractError("unsupported_neural_task", bundle["config"]["task"])
    columns = sorted(bundle["manifest"]["feature_schema"])
    if not columns:
        raise ContractError("empty_features", "bundle", 3)
    policy = resolve_device(
        args.device,
        precision=args.precision,
        seed=bundle["config"]["seed"],
        batch_size=args.batch_size,
        memory_budget_bytes=None
        if args.memory_budget_mib is None
        else args.memory_budget_mib * 2**20,
    )
    train = _by_fold(bundle["folds"]["train"])
    evaluation = _by_fold(bundle["folds"]["evaluation"])
    checkpoint_root = args.checkpoint
    if args.resume and (
        checkpoint_root is None or not any(checkpoint_root.glob("fold-*.npz"))
    ):
        raise ContractError("checkpoint_missing", "checkpoint")
    if checkpoint_root is not None:
        checkpoint_root.mkdir(parents=True, exist_ok=True)
    fold_records = {}
    for index, (fold_id, test_rows) in enumerate(evaluation.items()):
        train_rows = train[fold_id]
        checkpoint = (
            checkpoint_root / f"fold-{index:03}.npz" if checkpoint_root else None
        )
        trained = train_mlp(
            _matrix(train_rows, bundle, columns),
            [row["target"] for row in train_rows],
            snapshot_id=bundle["manifest"]["snapshot_id"],
            policy=policy,
            epochs=args.epochs,
            checkpoint=checkpoint,
            resume=args.resume and checkpoint is not None and checkpoint.is_file(),
            stop_after=args.stop_after,
        )
        if trained.epoch < args.epochs:
            return {
                "status": "checkpointed",
                "fold_id": fold_id,
                "epoch": trained.epoch,
            }
        weights = stage / f"fold-{index:03}.npz"
        trained.model.save(weights)
        predictions = trained.predict_device(_matrix(test_rows, bundle, columns))
        fold_records[fold_id] = {
            "epochs": trained.epoch,
            "runtime": trained.runtime,
            "retries": trained.retries,
            "sha256": checksum(weights),
            "predictions": [
                {"row_id": row["row_id"], "prediction": float(prediction)}
                for row, prediction in zip(test_rows, predictions, strict=True)
            ],
        }
    manifest = {
        "version": VERSION,
        "bundle_digest": digest(bundle["manifest"]),
        "snapshot_id": bundle["manifest"]["snapshot_id"],
        "columns": columns,
        "folds": fold_records,
    }
    (stage / "result.json").write_text(canonical_json(manifest), encoding="utf-8")
    return _verify_result(bundle, stage)


def _publish(bundle, source, destination):
    with TemporaryDirectory(
        prefix="satlab-publish-", dir=destination.parent
    ) as temporary:
        staged = Path(temporary)
        shutil.copytree(source, staged, dirs_exist_ok=True)
        verified = _verify_result(bundle, staged)
        staged.rename(destination)
    return verified


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    parser.add_argument("--bundle", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--memory-budget-mib", type=int)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    try:
        bundle = load_bundle(args.bundle)
        if args.verify is not None:
            result = _verify_result(bundle, args.verify)
        else:
            if args.out.exists() or args.out.is_symlink():
                raise ContractError("output_exists", "out")
            if args.stop_after is not None and args.checkpoint is None:
                raise ContractError("checkpoint_required", "checkpoint")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(
                prefix="satlab-train-", dir=args.scratch or args.out.parent
            ) as temporary:
                stage = Path(temporary)
                result = _train(bundle, args, stage)
                if result["status"] == "verified":
                    if args.scratch is None:
                        stage.rename(args.out)
                    else:
                        result = _publish(bundle, stage, args.out)
                    result["status"] = "complete"
    except (ContractError, OSError) as exc:
        error = (
            exc
            if isinstance(exc, ContractError)
            else ContractError("result_storage", "out", 4)
        )
        print(canonical_json({"error": error.code, "key": error.key}))
        print(error.code, error.key, file=sys.stderr)
        return error.status
    print(canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
