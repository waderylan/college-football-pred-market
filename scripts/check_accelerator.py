"""Train, restart in a fresh process, and check the exported CPU forward pass."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from satlab.core.contracts import ContractError
from satlab.core.device import resolve_device
from satlab.core.model import FeatureMatrix
from satlab.core.store import canonical_json
from satlab.models.mlp import load_model, train_mlp

EPOCHS = 20
SNAPSHOT = "accelerator-linear-v1"
TOLERANCE = 1e-5


def _signal():
    # Held-out rows are generated independently from the same linear signal.
    x = np.random.default_rng(42).uniform(-1.0, 1.0, size=(640, 2))
    y = 2.5 * x[:, 0] - 1.5 * x[:, 1] + 0.25
    names = ("left", "right")
    return (
        FeatureMatrix(names, x[:512]),
        y[:512],
        FeatureMatrix(names, x[512:]),
        y[512:],
    )


def _resume(device, checkpoint, exported):
    train, y, test, _ = _signal()
    result = train_mlp(
        train,
        y,
        snapshot_id=SNAPSHOT,
        policy=resolve_device(device, batch_size=32),
        epochs=EPOCHS,
        checkpoint=checkpoint,
        resume=True,
    )
    result.model.save(exported)
    return {
        "epoch": result.epoch,
        "device_predictions": list(map(float, result.predict_device(test))),
        "runtime": result.runtime,
    }


def _check(device):
    train, y, test, actual = _signal()
    policy = resolve_device(device, batch_size=32)
    arguments = {"snapshot_id": SNAPSHOT, "policy": policy, "epochs": EPOCHS}
    reference = train_mlp(train, y, **arguments)
    known = np.asarray(reference.predict_device(test))
    with TemporaryDirectory(prefix="satlab-accelerator-") as temporary:
        folder = Path(temporary)
        checkpoint, exported = folder / "checkpoint.npz", folder / "weights.npz"
        interrupted = train_mlp(
            train,
            y,
            **arguments,
            checkpoint=checkpoint,
            stop_after=EPOCHS // 2,
        )
        if interrupted.epoch != EPOCHS // 2:
            raise ContractError("wrong_checkpoint_epoch", "checkpoint", 4)
        worker = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--device",
                device,
                "--resume-checkpoint",
                str(checkpoint),
                "--export",
                str(exported),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if worker.returncode != 0:
            print(worker.stderr, file=sys.stderr, end="")
            raise ContractError("accelerator_resume_failed", "checkpoint", 4)
        resumed = json.loads(worker.stdout)
        resumed_predictions = np.asarray(resumed["device_predictions"])
        portable = np.asarray(load_model(exported).predict(test))
    if resumed["epoch"] != EPOCHS or not np.allclose(
        known, resumed_predictions, atol=TOLERANCE, rtol=TOLERANCE
    ):
        raise ContractError("checkpoint_prediction_mismatch", "checkpoint", 4)
    if not np.allclose(portable, resumed_predictions, atol=TOLERANCE, rtol=TOLERANCE):
        raise ContractError("portable_prediction_mismatch", "cpu", 4)
    mae = float(np.mean(np.abs(portable - actual)))
    baseline = float(np.mean(np.abs(np.mean(y) - actual)))
    if not mae < 0.5 * baseline:
        raise ContractError("linear_signal_not_learned", "mae", 4)
    return {
        "status": "passed",
        "epoch": resumed["epoch"],
        "checkpoint_epoch": interrupted.epoch,
        "runtime": resumed["runtime"],
        "mae": mae,
        "baseline_mae": baseline,
        "max_resume_delta": float(np.max(np.abs(known - resumed_predictions))),
        "max_cpu_delta": float(np.max(np.abs(portable - resumed_predictions))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume-checkpoint", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--export", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.resume_checkpoint is not None:
            if args.export is None:
                raise ContractError("missing_export", "export")
            result = _resume(args.device, args.resume_checkpoint, args.export)
        else:
            result = _check(args.device)
    except ContractError as exc:
        print(canonical_json({"error": exc.code, "key": exc.key}))
        print(exc.code, exc.key, file=sys.stderr)
        return exc.status
    print(canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
