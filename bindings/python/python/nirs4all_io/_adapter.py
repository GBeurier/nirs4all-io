# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Fill a ``SpectroDataset`` of nirs4all with the rows of a dataset, and decode the arrays of the wire.

The rules are those of the Rust module ``file_rows``. ``nirs4all`` is imported inside ``to_spectrodataset`` only, so
importing ``nirs4all_io`` never imports it.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from itertools import groupby
from typing import Any

import numpy as np
import pandas as pd

from ._assembled import require_assembled_dataset
from ._native import assembled_rows
from .rows import matrices_of


def _matrix(d: dict[str, Any]) -> np.ndarray:
    """Decode owner-selected little-endian numeric bytes, restoring missing cells."""
    dtype = {"float32": np.dtype("<f4"), "float64": np.dtype("<f8")}.get(d["dtype"])
    if dtype is None:
        raise ValueError("Unsupported assembled numeric dtype")
    array = np.frombuffer(bytes.fromhex(d["data_bytes_hex"]), dtype=dtype).copy()
    validity = d["validity"]
    if len(validity) != array.size or any(type(value) is not bool for value in validity):
        raise ValueError("Invalid assembled numeric validity")
    array[~np.asarray(validity, dtype=bool)] = np.nan
    return array.reshape(d["n_rows"], d["n_cols"])


def _string_labels(block: dict[str, Any]) -> np.ndarray:
    """Unframe the owner's U64-length-prefixed UTF-8 labels, without interpreting values."""
    if block["dtype"] != "string-label" or block["n_cols"] != 1:
        raise ValueError("Invalid assembled string-label block")
    data = bytes.fromhex(block["data_bytes_hex"])
    validity = block["validity"]
    if len(validity) != block["n_rows"] or any(type(value) is not bool for value in validity):
        raise ValueError("Invalid assembled string-label validity")
    values: list[Any] = []
    offset = 0
    for valid in validity:
        if offset + 8 > len(data):
            raise ValueError("Truncated assembled string-label length")
        length = int.from_bytes(data[offset:offset + 8], "little")
        offset += 8
        end = offset + length
        if end > len(data):
            raise ValueError("Truncated assembled string-label value")
        label = data[offset:end].decode("utf-8")
        values.append(label if valid else np.nan)
        offset = end
    if offset != len(data):
        raise ValueError("Trailing assembled string-label bytes")
    return np.asarray(values, dtype=object).reshape(block["n_rows"], 1)


def _decode_targets(y: dict[str, Any]) -> np.ndarray:
    """Decode each declared target kind; heterogeneous columns retain their types."""
    columns = []
    for column in y["columns"]:
        kind = column["kind"]
        if kind == "classification_string":
            columns.append(_string_labels(column["block"]))
        elif kind in {"numeric", "classification_integer"}:
            columns.append(_matrix(column["block"]))
        else:
            raise ValueError(f"Unsupported assembled target kind {kind!r}")
    if not columns:
        raise ValueError("Assembled target table requires columns")
    # Object storage prevents NumPy from converting numeric peers into text.
    if any(column.dtype == object for column in columns):
        result = np.empty((columns[0].shape[0], len(columns)), dtype=object)
        for index, column in enumerate(columns):
            result[:, index] = column[:, 0]
        return result
    table = np.concatenate(columns, axis=1)
    # Class numbers stay whole numbers: a model then predicts 7, not 7.0.
    whole = bool(np.all(np.isfinite(table) & (np.trunc(table) == table) & (np.abs(table) <= 2**53)))
    return table.astype(np.int64) if whole else table


def _one_or_list(values: list[Any]) -> Any:
    return values[0] if len(values) == 1 else values


def _target_table(columns: Sequence[Sequence[Any]]) -> np.ndarray:
    """The cells of each target as a table with one row for each sample. A missing cell is NaN."""
    kind: Any = object if any(isinstance(cell, str) for cells in columns for cell in cells) else None
    table = np.array([[np.nan if cell is None else cell for cell in cells] for cells in columns], dtype=kind)
    return table.T


def fill(dataset: Any, rows: Mapping[str, Any], matrices: Sequence[np.ndarray]) -> Any:
    """Give the rows of a dataset to an empty ``SpectroDataset``. Each row has its partition in ``rows``."""
    sources = rows["sources"]
    matrices = [pd.DataFrame(matrix) if source["counted"] else matrix for source, matrix in zip(sources, matrices, strict=True)]
    headers = _one_or_list([source["headers"] for source in sources])
    units = _one_or_list([source["unit"] for source in sources])
    if rows["sample_ids"] is not None:
        indexes = {"partition": rows["partitions"], "sample": rows["sample_ids"]}
        dataset.add_samples(_one_or_list(list(matrices)), indexes, wavelengths=headers, unit=units)
    else:
        start = 0
        for part, names in groupby(rows["partitions"]):
            stop = start + len(list(names))
            dataset.add_samples(_one_or_list([matrix[start:stop] for matrix in matrices]), {"partition": part}, wavelengths=headers, unit=units)
            start = stop
    for number, source in enumerate(sources):
        if source["signal"]:
            dataset.set_signal_type(source["signal"], src=number, forced=False)
    dataset.source_ids = [source["name"] for source in sources if source["name"] is not None]
    if rows["refuse_missing"]:
        dataset.refuse_missing_targets()
    if rows["targets"]:
        table = _target_table(rows["targets"])
        if rows["target_dtype"] == "float32":
            table = table.astype(np.float32)
        dataset.add_targets(pd.DataFrame(table) if rows["counted_targets"] else table)
        dataset.target_names = rows["target_names"]
    if rows["metadata"]:
        dataset.add_metadata(pd.DataFrame({name: pd.Series(cells, dtype="float64" if name == "__sample_weight__" else object) for name, cells in rows["metadata"].items()}))
    if identity := {role: column for role, column in rows["identity"].items() if column is not None}:
        dataset.set_identity_columns(**identity)
    if rows["independent_unit_ids"] is not None:
        dataset.set_independent_unit_ids(rows["independent_unit_ids"])
    if rows["folds"]:
        dataset.set_folds([tuple(fold) for fold in rows["folds"]])
    put_settings(dataset, rows)
    return dataset


def put_settings(dataset: Any, settings: Mapping[str, Any]) -> None:
    """Give a `SpectroDataset` its task, its repetition and its aggregate, where False refuses one of the last two."""
    if settings.get("task_type"):
        dataset.set_task_type(settings["task_type"], forced=True)
    if (repetition := settings.get("repetition")) is not None:
        dataset.set_repetition(repetition)
    aggregate = settings.get("aggregate")
    if aggregate is False:
        dataset.set_aggregate(False)
    elif aggregate:
        dataset.set_aggregate(aggregate.get("column"))
        dataset.set_aggregate_method(aggregate.get("method"))
        if (exclude := aggregate.get("exclude_outliers")) is not None:
            dataset.set_aggregate_exclude_outliers(exclude)


def to_spectrodataset(full: dict, *, spectro_dataset_cls: type | None = None) -> Any:
    """Build a SpectroDataset from the full-precision assembled dict.

    The columns are those of the training file. A partition with the same bands in another order or with more of
    them is read by their names, as new rows are, and a missing band is refused.
    """
    require_assembled_dataset(full)
    rows, values, messages = assembled_rows(full)
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=3)
    return fill_new(rows, matrices_of(rows, values), spectro_dataset_cls)


def fill_new(rows: dict[str, Any], matrices: Sequence[np.ndarray], spectro_dataset_cls: type | None = None) -> Any:
    """A new ``SpectroDataset``, or an object of another class with its methods, with these rows."""
    if spectro_dataset_cls is None:
        from nirs4all.data import SpectroDataset  # lazy: the only nirs4all touch-point

        spectro_dataset_cls = SpectroDataset
    return fill(spectro_dataset_cls(name=rows["name"]), rows, matrices)


__all__ = ["fill", "to_spectrodataset"]
