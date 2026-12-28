# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""The record of a dataset from what a user declared about its rows. The rules are in Rust; the matrices stay in NumPy.

The rows of a dataset are a mapping with the fields of the Rust type ``DatasetRows``: `name`, `sources`, `partitions`,
`sample_ids`, `targets`, `metadata`, `copies`, `folds`, `task_type`, `refuse_missing`, `identity`, `groups`,
`independent_unit_ids`, `repetition` and `aggregate`. An absent field declares nothing.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._native import check_paired, class_labels, dataset_record, header_unit, metadata_column, parent_of_rows, place_rows, prediction_names, row_names, sample_column, source_bands
from .multimodal import metadata_cells
from .targets import target_cells

__all__ = [
    "check_paired", "class_labels", "dataset_item", "header_unit", "matrices_of", "metadata_column", "metadata_columns", "parent_of_rows", "place_rows", "prediction_names", "row_names", "sample_column", "source_bands", "source_rows", "target_columns",
]


def source_rows(matrix: np.ndarray, *, name: str | None = None, headers: Sequence[str] | None = None, unit: str | None = None) -> dict[str, Any]:
    """What a dataset declares about one matrix of rows and columns."""
    return {"name": name, "shape": list(matrix.shape), "headers": None if headers is None else list(headers), "unit": unit}


def target_columns(values: Any) -> list[list[Any]]:
    """The cells of each target, from a list, an array or a table with one row for each sample."""
    table = target_cells(values)
    if any(isinstance(cell, float) and math.isinf(cell) for cell in table.ravel().tolist()):
        raise ValueError("Public dataset transport requires finite target values")
    columns: list[list[Any]] = table.T.tolist()
    return columns


def metadata_columns(columns: Mapping[Any, Any]) -> dict[str, list[Any]]:
    """The cells of each metadata column, from arrays, lists or a DataFrame."""
    read = {str(name): metadata_cells(list(cells)) for name, cells in columns.items()}
    for name, cells in read.items():
        if any(isinstance(cell, float) and math.isinf(cell) for cell in cells):
            raise ValueError(f"metadata column {name!r} accepts text, numbers, booleans or null; an empty text is null")
    return read


def matrices_of(rows: Mapping[str, Any], values: Sequence[bytes]) -> list[np.ndarray]:
    """The matrix of each source, which can only be read, from its bytes."""
    return [np.frombuffer(cells, dtype="<f8").reshape(source["shape"]) for source, cells in zip(rows["sources"], values, strict=True)]


def dataset_item(rows: Mapping[str, Any], matrices: Sequence[np.ndarray], *, targets_read: bool = False) -> dict[str, Any]:
    """The `dataset` of a run of Core, with its `folds`, `repetition`, `aggregate` and `operands` if it has some.

    Args:
        rows: What the user declared about the rows.
        matrices: One matrix for each source. The record holds them as they are, so they never become text.
        targets_read: The user already knows which cells of the targets are no numbers.
    """
    if infinite := sum(int(np.isinf(matrix).sum()) for matrix in matrices):
        raise ValueError(f"A source of the dataset has {infinite} infinite value(s). NaN is a missing value; replace the infinite ones")
    made = dataset_record(rows)
    for message in made["warnings"] if targets_read or made["target_warning"] is None else [made["target_warning"], *made["warnings"]]:
        warnings.warn(message, UserWarning, stacklevel=3)
    item: dict[str, Any] = made["item"]
    for source, matrix in zip(item["dataset"]["dataset"]["sources"], matrices, strict=True):
        source["array"]["values"] = matrix if made["rows"] is None else matrix[made["rows"]]
    if made["apart"]:
        spectra = matrices[0] if len(matrices) == 1 else np.concatenate(matrices, axis=1)
        for part, places in made["apart"].items():
            item["operands"]["domains"][part]["rows"] = {f"{part}:{number}": cells for number, cells in enumerate(spectra[places].tolist())}
    return item
