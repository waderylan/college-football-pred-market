"""Atomic numeric checkpoints shared by training and portable model export."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from satlab.core.contracts import ContractError

_HEADER = "__header__"
_VERSION = 1
_NAME = re.compile(r"[A-Za-z0-9_]+", re.ASCII)


@dataclass(frozen=True)
class Checkpoint:
    columns: tuple[str, ...]
    snapshot_id: str
    epoch: int
    arrays: dict[str, np.ndarray]
    metadata: dict


def _schema(columns, snapshot_id, epoch, metadata):
    if (
        isinstance(columns, (str, bytes))
        or not isinstance(columns, Sequence)
        or any(not isinstance(column, str) or not column.strip() for column in columns)
        or len(set(columns)) != len(columns)
        or not isinstance(snapshot_id, str)
        or not snapshot_id.strip()
        or type(epoch) is not int
        or epoch < 0
        or not isinstance(metadata, dict)
    ):
        raise ValueError("invalid checkpoint schema")
    return tuple(columns)


def _numeric(arrays):
    result = {}
    for name, value in arrays.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name == _HEADER:
            raise ValueError("invalid checkpoint array name")
        array = np.asarray(value)
        if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
            raise ValueError("invalid checkpoint array")
        result[name] = array
    return result


def save_checkpoint(
    path: Path,
    *,
    columns: Sequence[str],
    snapshot_id: str,
    epoch: int,
    arrays: Mapping[str, np.ndarray],
    metadata: dict | None = None,
) -> None:
    """Write a single non-pickle NPZ file and publish it atomically."""
    path = Path(path)
    metadata = {} if metadata is None else metadata
    temporary = None
    try:
        names = _schema(columns, snapshot_id, epoch, metadata)
        data = _numeric(arrays)
        header = json.dumps(
            {
                "version": _VERSION,
                "columns": names,
                "snapshot_id": snapshot_id,
                "epoch": epoch,
                "metadata": metadata,
            },
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, **{_HEADER: np.frombuffer(header, dtype=np.uint8)}, **data)
        temporary.replace(path)
    except (OSError, TypeError, ValueError) as exc:
        raise ContractError("checkpoint_write_failed", path.name, 4) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(
    path: Path,
    *,
    columns: Sequence[str] | None = None,
    snapshot_id: str | None = None,
) -> Checkpoint:
    """Read and validate portable numeric state before applying it to a model."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as data:
            if len(set(data.files)) != len(data.files):
                raise ValueError("duplicate checkpoint arrays")
            header = data[_HEADER]
            if header.dtype != np.uint8 or header.ndim != 1:
                raise ValueError("invalid checkpoint header")
            schema = json.loads(header.tobytes())
            if type(schema["version"]) is not int or schema["version"] != _VERSION:
                raise ValueError("unsupported checkpoint version")
            names = _schema(
                schema["columns"],
                schema["snapshot_id"],
                schema["epoch"],
                schema["metadata"],
            )
            if columns is not None and names != tuple(columns):
                raise ContractError("checkpoint_columns_mismatch", path.name, 4)
            if snapshot_id is not None and schema["snapshot_id"] != snapshot_id:
                raise ContractError("checkpoint_snapshot_mismatch", path.name, 4)
            arrays = _numeric(
                {name: data[name] for name in data.files if name != _HEADER}
            )
            return Checkpoint(
                names,
                schema["snapshot_id"],
                schema["epoch"],
                arrays,
                schema["metadata"],
            )
    except ContractError:
        raise
    except (OSError, TypeError, ValueError, KeyError, BadZipFile) as exc:
        raise ContractError("invalid_checkpoint", path.name, 4) from exc
