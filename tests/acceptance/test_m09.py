"""Portable execution, isolated replay and interrupted training."""

import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest

from satlab.core.contracts import ContractError
from satlab.core.device import resolve_device
from satlab.models.checkpoints import load_checkpoint, save_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def cli(home, *args, code=0):
    proc = subprocess.run(
        ["satlab", *args],
        env=dict(os.environ, SATLAB_HOME=str(home)),
        cwd=home.parent,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == code, (proc.stdout, proc.stderr)
    return json.loads(proc.stdout)


def test_device_policy_and_runner(tmp_path):
    from satlab.models.mlp import forward_numpy

    with pytest.raises(ContractError) as missing:
        resolve_device("cuda", probe=lambda: False)
    assert missing.value.code == "cuda_unavailable"
    policy = resolve_device("auto", probe=lambda: False)
    assert policy.device == "cpu" and policy.fallback_reason
    cpu = resolve_device("cpu")
    assert cpu.device == "cpu" and not cpu.fallback_reason
    # f(x) = 2 relu(x) - 3 relu(-x) + 1. A linear layer or hidden
    # bias on the wrong axis gives different values on the negative side.
    weights = [np.array([[1.0], [-1.0]]), np.array([[2.0, -3.0]])]
    biases = [np.zeros(2), np.ones(1)]
    inputs = np.array([[-2.0], [0.0], [4.0]])
    np.testing.assert_allclose(forward_numpy(inputs, weights, biases), [-5, 1, 9])
    result = cli(tmp_path / "lab", "demo", "demand", "--seed", "52")
    assert result["primary"]["ridge"] < result["primary"]["mean"]
    manifest = tmp_path / "lab" / "runs" / result["run_id"] / "manifest.json"
    assert json.loads(manifest.read_text())["environment"]["device"] == "cpu"


def keyed(rows):
    predictions = {
        (r["model_id"], r["fold_id"], r["row_id"]): r["prediction"] for r in rows
    }
    assert len(predictions) == len(rows) > 0
    return predictions


def test_bundle_roundtrip(tmp_path):
    inputs = tmp_path / "inputs"
    subprocess.run(
        [sys.executable, str(ROOT / "fixtures/cfb/generate.py"), "--out", str(inputs)],
        check=True,
    )
    home = tmp_path / "source store"

    def experiment():
        imported = cli(
            home,
            "cfb",
            "import",
            "--plays",
            inputs / "plays.parquet",
            "--schedule",
            inputs / "schedule.csv",
            "--outcomes",
            inputs / "outcomes.csv",
            "--aliases",
            inputs / "aliases.csv",
        )
        return cli(
            home,
            "run",
            ROOT / "configs/cfb_margin.yaml",
            "--snapshot",
            imported["snapshot_id"],
        )

    run = experiment()
    original = keyed(
        pl.read_parquet(
            home / "runs" / run["run_id"] / "predictions.parquet"
        ).to_dicts()
    )
    archive = tmp_path / "portable.zip"
    exported = cli(home, "bundle", "export", run["run_id"], "--out", archive)
    for name in ("schedule.csv", "outcomes.csv"):
        path = inputs / name
        path.write_text(path.read_text().replace("synthetic", "observed"))
    restricted = experiment()
    denied = tmp_path / "denied.zip"
    assert (
        cli(home, "bundle", "export", restricted["run_id"], "--out", denied, code=2)[
            "error"
        ]
        == "restricted_bundle"
    )
    assert not denied.exists()

    # A different process has only the archive, checkout and dependencies.
    home.rename(tmp_path / "offline")
    inputs.rename(tmp_path / "hidden")
    clean = tmp_path / "empty"
    actual = cli(clean, "bundle", "verify", archive)
    assert actual["bundle_id"] == exported["bundle_id"]
    assert actual["primary"] == pytest.approx(run["primary"], abs=1e-9, rel=0)
    assert keyed(actual["predictions"]) == pytest.approx(original, abs=1e-9, rel=0)
    corrupt = tmp_path / "changed.zip"
    with ZipFile(archive) as source, ZipFile(corrupt, "w") as target:
        assert set(source.namelist()) == {
            "config.json",
            "manifest.json",
            "features.parquet",
            "folds.parquet",
        }
        for name in source.namelist():
            payload = bytearray(source.read(name))
            if name == "features.parquet":
                payload[len(payload) // 2] ^= 1
            target.writestr(name, payload)
    assert (
        cli(clean, "bundle", "verify", corrupt, code=4)["error"]
        == "bundle_checksum_mismatch"
    )
    with ZipFile(archive, "a") as bundle:
        bundle.writestr("../escape.txt", b"not a valid entry")
    assert (
        cli(clean, "bundle", "verify", archive, code=4)["error"]
        == "unsafe_bundle_entry"
    )
    assert not (tmp_path / "escape.txt").exists()


# Use a deterministic CPU optimizer even in the default environment without
# torch. The optional integration gate exercises the same helpers with Adam.
RESUME = """
import sys
import numpy as np
from satlab.models.checkpoints import load_checkpoint
from pathlib import Path
cp = load_checkpoint(Path(sys.argv[1]),columns=("x","bias"),snapshot_id="a"*64)
with np.load(sys.argv[2],allow_pickle=False) as data:
    x,y=data["x"],data["y"]
    w=cp.arrays["weights"]
    for _ in range(cp.epoch, 12):
        w -= cp.metadata["learning_rate"] * (x.T @ (x @ w - y)) / len(x)
    np.save(sys.argv[3],x @ w,allow_pickle=False)
"""


def test_checkpoint_restart(tmp_path):
    x = np.column_stack((np.linspace(-1, 1, 31), np.ones(31)))
    y = 2 * x[:, 0] - 3
    learning_rate = 0.4
    weights = np.zeros(2)
    checkpoint = tmp_path / "resume.npz"
    keys = {"columns": ("x", "bias"), "snapshot_id": "a" * 64}
    for step in range(1, 13):
        weights -= learning_rate * x.T @ (x @ weights - y) / len(x)
        if step == 4:
            save_checkpoint(
                checkpoint,
                epoch=step,
                arrays={"weights": weights},
                metadata={"learning_rate": learning_rate},
                **keys,
            )
            early = x @ weights
    np.savez(tmp_path / "data.npz", x=x, y=y)
    subprocess.run(
        [
            sys.executable,
            "-c",
            RESUME,
            str(checkpoint),
            str(tmp_path / "data.npz"),
            str(tmp_path / "out.npy"),
        ],
        cwd=tmp_path,
        check=True,
    )
    after = np.load(tmp_path / "out.npy", allow_pickle=False)
    np.testing.assert_allclose(after, x @ weights, rtol=0, atol=1e-12)
    assert np.linalg.norm(after - y) < np.linalg.norm(early - y)
    for field, value, code in [
        ("columns", ("bias", "x"), "checkpoint_columns_mismatch"),
        ("snapshot_id", "b" * 64, "checkpoint_snapshot_mismatch"),
    ]:
        with pytest.raises(ContractError) as err:
            load_checkpoint(checkpoint, **{**keys, field: value})
        assert err.value.code == code
