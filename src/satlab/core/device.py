"""Resolve hardware policy without requiring PyTorch on the ordinary CPU path."""

import platform
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version

from satlab.core.contracts import ContractError


@dataclass(frozen=True)
class DevicePolicy:
    requested: str
    device: str
    precision: str
    seed: int
    batch_size: int
    memory_budget_bytes: int | None = None
    fallback_reason: str | None = None


def resolve_device(
    requested: str = "auto",
    *,
    precision: str = "fp32",
    seed: int = 42,
    batch_size: int = 128,
    memory_budget_bytes: int | None = None,
    probe: Callable[[], bool] | None = None,
) -> DevicePolicy:
    if requested not in ("auto", "cpu", "cuda"):
        raise ContractError("invalid_device", "device")
    if precision != "fp32":
        raise ContractError("invalid_precision", "precision")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ContractError("invalid_seed", "seed")
    if type(batch_size) is not int or batch_size < 16:
        raise ContractError("invalid_batch_size", "batch_size")
    if memory_budget_bytes is not None and (
        type(memory_budget_bytes) is not int or memory_budget_bytes < 1
    ):
        raise ContractError("invalid_memory_budget", "memory_budget_bytes")

    device, fallback = requested, None
    if requested != "cpu":
        available, reason = _cuda_available(probe)
        if available:
            device = "cuda"
        elif requested == "cuda":
            raise ContractError("cuda_unavailable", "device")
        else:
            device, fallback = "cpu", reason
    return DevicePolicy(
        requested, device, precision, seed, batch_size, memory_budget_bytes, fallback
    )


def _cuda_available(probe: Callable[[], bool] | None) -> tuple[bool, str | None]:
    if probe is None:
        try:
            import torch
        except (ImportError, OSError):
            return False, "torch_unavailable"
        probe = torch.cuda.is_available
    try:
        available = probe()
    except (RuntimeError, OSError):
        return False, "cuda_probe_failed"
    return available, None if available else "cuda_unavailable"


def runtime_metadata(
    policy: DevicePolicy,
    *,
    tensor_device,
    elapsed_seconds: float,
    rows: int,
    torch_module,
) -> dict:
    cuda = tensor_device.type == "cuda"
    return {
        "requested_device": policy.requested,
        "device": str(tensor_device),
        "precision": policy.precision,
        "fallback_reason": policy.fallback_reason,
        "seed": policy.seed,
        "batch_size": policy.batch_size,
        "memory_budget_bytes": policy.memory_budget_bytes,
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "torch": str(torch_module.__version__),
        "cuda_runtime": torch_module.version.cuda if cuda else None,
        "gpu_name": torch_module.cuda.get_device_name(tensor_device) if cuda else None,
        "driver": _nvidia_driver() if cuda else None,
        "peak_allocated_bytes": torch_module.cuda.max_memory_allocated(tensor_device)
        if cuda
        else None,
        "elapsed_seconds": elapsed_seconds,
        "rows_per_second": rows / elapsed_seconds if elapsed_seconds > 0 else None,
    }


def _nvidia_driver() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    versions = sorted(set(result.stdout.split()))
    return ", ".join(versions) if versions else None
