"""Tabular FP32 neural regression with portable NumPy inference."""

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from logging import getLogger
from numbers import Real
from pathlib import Path
from time import perf_counter

import numpy as np

from satlab.core.contracts import ContractError
from satlab.core.device import DevicePolicy, runtime_metadata
from satlab.core.model import FeatureMatrix, Preprocessing, model_number
from satlab.models.checkpoints import load_checkpoint, save_checkpoint

__all__ = [
    "PortableMLP",
    "TrainingResult",
    "forward_numpy",
    "load_checkpoint",
    "load_model",
    "save_checkpoint",
    "train_mlp",
]

_WIDTHS = (32, 16, 1)
_RATE = 0.001
_MIN_BATCH = 16
_VERSION = 1
_ADAM_KEYS = ("step", "exp_avg", "exp_avg_sq")
_LOGGER = getLogger(__name__)


def forward_numpy(X, weights, biases) -> np.ndarray:
    """Evaluate output-by-input dense matrices with hidden ReLU activations."""
    values = np.asarray(X, dtype=np.float32)
    weights, biases = tuple(weights), tuple(biases)
    if values.ndim != 2 or not weights or len(weights) != len(biases):
        raise ContractError("invalid_mlp_shape", "network")
    with np.errstate(over="ignore", invalid="ignore"):
        for index, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
            weight = np.asarray(weight, dtype=np.float32)
            bias = np.asarray(bias, dtype=np.float32)
            if (
                weight.ndim != 2
                or weight.shape[1] != values.shape[1]
                or bias.shape != (weight.shape[0],)
            ):
                raise ContractError("invalid_mlp_shape", str(index))
            values = values @ weight.T + bias
            if index < len(weights) - 1:
                values = np.maximum(values, 0)
    if values.shape[1] != 1 or not np.isfinite(values).all():
        raise ContractError("invalid_mlp_prediction", "network")
    return values[:, 0]


@dataclass(frozen=True)
class PortableMLP:
    columns: tuple[str, ...]
    snapshot_id: str
    epoch: int
    preprocessing: Preprocessing
    weights: tuple[np.ndarray, ...]
    biases: tuple[np.ndarray, ...]

    def predict(self, X: FeatureMatrix) -> list[float]:
        if X.columns != self.columns:
            raise ContractError("feature_order_mismatch", "mlp")
        return forward_numpy(
            self.preprocessing.transform(X), self.weights, self.biases
        ).tolist()

    def save(self, path: Path) -> None:
        prep = self.preprocessing
        save_checkpoint(
            path,
            columns=self.columns,
            snapshot_id=self.snapshot_id,
            epoch=self.epoch,
            arrays={
                **{f"weight_{i}": array for i, array in enumerate(self.weights)},
                **{f"bias_{i}": array for i, array in enumerate(self.biases)},
                **_scaling_arrays(prep),
            },
            metadata={
                "kind": "portable_mlp",
                "version": _VERSION,
                "layers": len(self.weights),
                "indicator_columns": prep.indicator_columns,
            },
        )


def load_model(path: Path) -> PortableMLP:
    stored = load_checkpoint(path)
    metadata = stored.metadata
    try:
        if metadata["kind"] != "portable_mlp" or metadata["version"] != _VERSION:
            raise ValueError("unsupported portable model")
        layers = metadata["layers"]
        indicators = tuple(metadata["indicator_columns"])
        if (
            type(layers) is not int
            or layers < 1
            or indicators
            != tuple(name for name in stored.columns if name in indicators)
        ):
            raise ValueError("invalid portable model layout")
        arrays = stored.arrays
        weights = tuple(arrays[f"weight_{i}"] for i in range(layers))
        biases = tuple(arrays[f"bias_{i}"] for i in range(layers))
        medians, means, scales = (
            arrays[name] for name in ("medians", "means", "scales")
        )
        if any(
            value.shape != (len(stored.columns),) for value in (medians, means, scales)
        ):
            raise ValueError("invalid normalization")
        if np.any(scales <= 0):
            raise ValueError("invalid normalization scales")
        prep = Preprocessing(tuple(medians), tuple(means), tuple(scales), indicators)
        forward_numpy(
            np.zeros((0, len(stored.columns) + len(indicators))), weights, biases
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("invalid_portable_model", Path(path).name, 4) from exc
    return PortableMLP(
        stored.columns, stored.snapshot_id, stored.epoch, prep, weights, biases
    )


@dataclass(frozen=True)
class TrainingResult:
    model: PortableMLP
    epoch: int
    runtime: dict
    retries: tuple[dict, ...]
    _network: object = field(repr=False, compare=False)

    def predict_device(self, X: FeatureMatrix) -> list[float]:
        import torch

        if X.columns != self.model.columns:
            raise ContractError("feature_order_mismatch", "mlp")
        device = next(self._network.parameters()).device
        matrix = self.model.preprocessing.transform(X)
        with torch.inference_mode(), _fp32(torch):
            predictions = self._network(
                torch.as_tensor(matrix, dtype=torch.float32, device=device)
            )
            result = predictions.detach().cpu().numpy().reshape(-1)
        if not np.isfinite(result).all():
            raise ContractError("invalid_mlp_prediction", str(device))
        return result.tolist()


@contextmanager
def _fp32(torch):
    precision = torch.get_float32_matmul_precision()
    threads = torch.get_num_threads()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.set_num_threads(threads)


def _network(torch, inputs, seed, device):
    from torch import nn

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        network = nn.Sequential(
            nn.Linear(inputs, _WIDTHS[0]),
            nn.ReLU(),
            nn.Linear(_WIDTHS[0], _WIDTHS[1]),
            nn.ReLU(),
            nn.Linear(_WIDTHS[1], _WIDTHS[2]),
        )
    return network.to(device=device, dtype=torch.float32)


def _copy_state(network, optimizer, generator):
    arrays = {"shuffle_rng": generator.get_state().numpy().copy()}
    for index, parameter in enumerate(network.parameters()):
        arrays[f"parameter_{index}"] = parameter.detach().cpu().numpy().copy()
        state = optimizer.state.get(parameter, {})
        for key in _ADAM_KEYS:
            if key in state:
                arrays[f"adam_{index}_{key}"] = state[key].detach().cpu().numpy().copy()
    return arrays


def _restore(torch, network, optimizer, generator, arrays, epoch):
    expected = {"shuffle_rng"}
    optimizer.state.clear()
    with torch.no_grad():
        for index, parameter in enumerate(network.parameters()):
            key = f"parameter_{index}"
            expected.add(key)
            array = arrays[key]
            if array.shape != tuple(parameter.shape) or array.dtype != np.float32:
                raise ValueError("invalid parameter")
            parameter.copy_(torch.from_numpy(array))
            if epoch:
                state = {}
                for name in _ADAM_KEYS:
                    key = f"adam_{index}_{name}"
                    expected.add(key)
                    array = arrays[key]
                    shape = () if name == "step" else tuple(parameter.shape)
                    if array.shape != shape or array.dtype != np.float32:
                        raise ValueError("invalid Adam state")
                    state[name] = torch.from_numpy(array.copy()).to(
                        "cpu" if name == "step" else parameter.device
                    )
                optimizer.state[parameter] = state
        if set(arrays) != expected:
            raise ValueError("unexpected training state")
        generator.set_state(torch.from_numpy(arrays["shuffle_rng"].copy()))


def _training_id(X, targets):
    digest = sha256(X.numeric().astype("<f8", copy=False).tobytes())
    digest.update(np.asarray(targets, dtype="<f8").tobytes())
    return digest.hexdigest()


def _scaling_arrays(prep):
    return {
        name: np.asarray(getattr(prep, name), dtype=np.float64)
        for name in ("medians", "means", "scales")
    }


def _cpu_working_set(X, y, network, batch):
    parameters = sum(parameter.nbytes for parameter in network.parameters())
    stored = X.nbytes + y.nbytes + 5 * parameters
    # Include staged inputs, layer activations and their gradients.
    local = 2 * (X.shape[1] + sum(_WIDTHS)) * X.element_size() + 12
    return stored + min(batch, len(y)) * local


def _fit_epoch(torch, network, optimizer, generator, X, y, batch, device, budget):
    for indices in torch.randperm(len(y), generator=generator).split(batch):
        optimizer.zero_grad(set_to_none=True)
        prediction = network(X[indices].to(device)).reshape(-1)
        loss = torch.nn.functional.mse_loss(prediction, y[indices].to(device))
        if not loss.isfinite().item():
            raise ContractError("invalid_training_loss", "mlp")
        loss.backward()
        optimizer.step()
        if (
            budget is not None
            and device.type == "cuda"
            and torch.cuda.max_memory_allocated(device) > budget
        ):
            raise MemoryError("CUDA allocation exceeded the configured budget")


def _resume(
    torch, path, columns, snapshot, metadata, scaling, network, optimizer, generator
):
    state = load_checkpoint(path, columns=columns, snapshot_id=snapshot)
    stored = state.metadata
    if any(stored.get(key) != value for key, value in metadata.items()):
        raise ContractError("checkpoint_training_mismatch", Path(path).name, 4)
    try:
        batch, retries = stored["batch_size"], stored["retries"]
        if type(batch) is not int or not 1 <= batch <= metadata["initial_batch"]:
            raise ValueError("invalid restart batch size")
        if not isinstance(retries, list) or any(
            not isinstance(row, dict) for row in retries
        ):
            raise ValueError("invalid retry log")
        arrays = dict(state.arrays)
        if any(
            not np.array_equal(arrays.pop(name), array)
            for name, array in scaling.items()
        ):
            raise ValueError("invalid checkpoint normalization")
        _restore(torch, network, optimizer, generator, arrays, state.epoch)
    except (KeyError, RuntimeError, ValueError) as exc:
        raise ContractError("invalid_checkpoint", Path(path).name, 4) from exc
    return state.epoch, batch, retries


def _fit(torch, X, targets, prep, policy, snapshot_id, limit, checkpoint, resume):
    start = perf_counter()
    device = torch.device(policy.device)
    matrix = torch.as_tensor(prep.transform(X), dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    if not matrix.isfinite().all().item() or not y.isfinite().all().item():
        raise ContractError("invalid_fp32_training_data", "mlp")
    network = _network(torch, matrix.shape[1], policy.seed, device)
    actual_device = next(network.parameters()).device
    optimizer = torch.optim.Adam(network.parameters(), lr=_RATE, foreach=False)
    generator = torch.Generator(device="cpu").manual_seed(policy.seed)
    metadata = {
        "kind": "mlp_training",
        "version": _VERSION,
        "training_id": _training_id(X, targets),
        "seed": policy.seed,
        "precision": policy.precision,
        "device": actual_device.type,
        "initial_batch": policy.batch_size,
        "indicator_columns": list(prep.indicator_columns),
    }
    scaling = _scaling_arrays(prep)
    epoch, batch, retries = 0, policy.batch_size, []

    def persist(arrays):
        if checkpoint is not None:
            save_checkpoint(
                checkpoint,
                columns=X.columns,
                snapshot_id=snapshot_id,
                epoch=epoch,
                arrays={**arrays, **scaling},
                metadata={**metadata, "batch_size": batch, "retries": retries},
            )

    if resume:
        epoch, batch, retries = _resume(
            torch,
            checkpoint,
            X.columns,
            snapshot_id,
            metadata,
            scaling,
            network,
            optimizer,
            generator,
        )
    elif checkpoint is not None:
        persist(_copy_state(network, optimizer, generator))
    if epoch > limit:
        raise ContractError("checkpoint_epoch_ahead", "epochs")
    initial_epoch = epoch
    budget = policy.memory_budget_bytes
    cuda = actual_device.type == "cuda"
    observed_peak = 0
    while epoch < limit:
        previous = _copy_state(network, optimizer, generator)
        if cuda:
            torch.cuda.reset_peak_memory_stats(actual_device)
        usage = 0 if cuda else _cpu_working_set(matrix, y, network, batch)
        try:
            if budget is not None and usage > budget:
                raise MemoryError("Estimated CPU tensor working set exceeds the budget")
            _fit_epoch(
                torch,
                network,
                optimizer,
                generator,
                matrix,
                y,
                batch,
                actual_device,
                budget,
            )
        except (MemoryError, RuntimeError) as exc:
            if not isinstance(exc, (MemoryError, torch.OutOfMemoryError)) and (
                "DefaultCPUAllocator" not in str(exc)
                or "can't allocate memory" not in str(exc)
            ):
                raise
            if cuda:
                usage = torch.cuda.max_memory_allocated(actual_device)
            observed_peak = max(observed_peak, usage)
            smaller = max(_MIN_BATCH, batch // 2)
            if smaller >= batch:
                measure = (
                    "peak_allocated_bytes" if cuda else "estimated_working_set_bytes"
                )
                key = f"epoch={epoch + 1},batch_size={batch},{measure}={usage}"
                raise ContractError("training_out_of_memory", key, 3) from exc
            retries.append(
                {"epoch": epoch + 1, "from_batch": batch, "to_batch": smaller}
            )
            _LOGGER.warning(
                "MLP epoch %d retry with batch size %d (was %d)",
                epoch + 1,
                smaller,
                batch,
            )
            batch = smaller
        else:
            if cuda:
                usage = torch.cuda.max_memory_allocated(actual_device)
            observed_peak = max(observed_peak, usage)
            epoch += 1
            if checkpoint is not None:
                persist(_copy_state(network, optimizer, generator))
            continue
        optimizer.zero_grad(set_to_none=True)
        _restore(torch, network, optimizer, generator, previous, epoch)
        if cuda:
            torch.cuda.empty_cache()
        persist(previous)

    layers = [layer for layer in network if isinstance(layer, torch.nn.Linear)]
    weights = tuple(layer.weight.detach().cpu().numpy().copy() for layer in layers)
    biases = tuple(layer.bias.detach().cpu().numpy().copy() for layer in layers)
    result = PortableMLP(X.columns, snapshot_id, epoch, prep, weights, biases)
    runtime = runtime_metadata(
        policy,
        tensor_device=actual_device,
        elapsed_seconds=perf_counter() - start,
        rows=(epoch - initial_epoch) * len(targets),
        torch_module=torch,
    )
    runtime["final_batch_size"] = batch
    if cuda:
        runtime["peak_allocated_bytes"] = max(
            runtime["peak_allocated_bytes"], observed_peak
        )
    else:
        runtime["estimated_working_set_bytes"] = observed_peak
    return TrainingResult(result, epoch, runtime, tuple(retries), network)


def train_mlp(
    X: FeatureMatrix,
    y: Iterable[Real],
    *,
    snapshot_id: str,
    policy: DevicePolicy,
    epochs: int = 20,
    checkpoint: Path | None = None,
    resume: bool = False,
    stop_after: int | None = None,
) -> TrainingResult:
    """Fit FP32 layers; stop_after is an absolute completed epoch limit."""
    from satlab.models.estimators import fit_preprocessing

    if type(epochs) is not int or epochs < 1:
        raise ContractError("invalid_epochs", "epochs")
    if stop_after is not None and (
        type(stop_after) is not int or not 1 <= stop_after <= epochs
    ):
        raise ContractError("invalid_epochs", "stop_after")
    if resume and checkpoint is None:
        raise ContractError("missing_checkpoint", "checkpoint")
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise ContractError("invalid_snapshot_id", "snapshot_id")
    if policy.precision != "fp32":
        raise ContractError("invalid_precision", policy.precision)
    targets = [model_number(value, "target") for value in y]
    if len(targets) != len(X.rows):
        raise ContractError("target_length_mismatch", "mlp")
    if not targets or not X.columns:
        raise ContractError("empty_training", "mlp", 3)
    try:
        import torch
    except ImportError as exc:
        raise ContractError("torch_unavailable", "gpu_extra") from exc

    prep = fit_preprocessing(X)
    with _fp32(torch):
        return _fit(
            torch,
            X,
            targets,
            prep,
            policy,
            snapshot_id,
            stop_after or epochs,
            checkpoint,
            resume,
        )
