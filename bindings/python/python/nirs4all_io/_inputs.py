# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Bounded host-language inputs; numerical assembly remains in Rust."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ._native import array_config
from .multimodal import _metadata_cell
from .targets import exact_array, unmasked


def counted_columns(value: Any) -> bool:
    """A default DataFrame shows column numbers, even without explicit labels."""
    if not isinstance(value, pd.DataFrame):
        return False
    columns = value.columns
    return isinstance(columns, pd.RangeIndex) and columns.start == 0 and columns.step == 1


def column_names(value: Any) -> list[str] | None:
    """Names supplied by the user, including explicit integer labels."""
    if isinstance(value, pd.Series) and value.name is not None:
        return [str(value.name)]
    if isinstance(value, pd.DataFrame) and not counted_columns(value):
        return list(map(str, value.columns))
    return None


def check_features(frame: pd.DataFrame) -> None:
    """A feature column contains real numbers."""
    for name, column in frame.items():
        if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_complex_dtype(column):
            raise ValueError(f"X needs numbers in column {name!r}")


def as_matrix(value: Any) -> Any:
    """A rectangular list of numeric rows is one matrix. Leave lists of sources alone."""
    if isinstance(value, list) and value and isinstance(value[0], (list, tuple, np.ndarray)) and np.ndim(value[0]) == 1:
        try:
            table = np.asarray(value)
        except ValueError:
            return value
        if table.ndim == 2 and table.dtype.kind in "biuf":
            return table
    return value


def named_arrays(value: Any, *, package: bool = False) -> tuple[Any, dict[str, Any]]:
    """Expose the arrays and column labels of a tuple or mapping to IO."""
    split = None
    if isinstance(value, Mapping):
        x = as_matrix(value.get("X", value.get("x")))
        if "X" not in value and not isinstance(x, np.ndarray):
            return value, {}
        config = {{"Y": "y", "meta": "metadata"}.get(key, key): item for key, item in value.items() if key not in {"X", "x"}}
        if isinstance(x, (list, tuple)):
            x = [as_matrix(source) for source in x]
    else:
        items = value if isinstance(value, tuple) else (value,)
        if not items or not isinstance(x := as_matrix(items[0]), np.ndarray):
            return value, {}
        if len(items) > 3:
            raise ValueError("Array tuple must be (X,), (X, y), or (X, y, split)")
        config = {"y": items[1]} if len(items) > 1 else {}
        split = items[2] if len(items) > 2 else None
    if isinstance(x, pd.DataFrame):
        check_features(x)
    y = exact_array(config.pop("y", None))
    columns = config.pop("metadata", None)
    if columns is not None and not isinstance(columns, (Mapping, pd.DataFrame)):
        columns = pd.DataFrame(columns)
    # Series follow the positions of X. A DataFrame would join them by index.
    table = {} if columns is None else {str(key): pd.Series(unmasked(cells)).to_numpy() for key, cells in columns.items()}
    rows: dict[str, Any] = {}
    if (names := config.pop("target_names", None)) is not None:
        rows["target_names"] = list(map(str, names))
    groups = config.pop("groups", None)
    conflict = False
    if isinstance(groups, str):
        rows["groups"] = groups
    elif groups is not None:
        groups = np.asarray(unmasked(groups)).reshape(-1)
        conflict = "groups" in table and table["groups"].tolist() != groups.tolist()
        table["groups"], rows["groups"] = groups, "groups"
    if (ids := config.pop("sample_ids", None)) is not None:
        table["sample_ids"], rows["identity"] = np.asarray(unmasked(ids)).reshape(-1), {"sample_id": "sample_ids"}
    first = x[0] if isinstance(x, list) and x else x
    declared = array_config({
        "named": isinstance(value, Mapping), "package": package, "matrix": isinstance(x, np.ndarray),
        "keys": list(config), "shape": np.shape(first),
        "targets": None if y is None else np.shape(y), "target_headers": column_names(y),
        "split": None if split is None else np.asarray(split).tolist(),
        "metadata": {key: len(cells) for key, cells in table.items()} or None, "conflicting_groups": conflict,
    })
    if "target_headers" in declared:
        rows["target_headers"] = declared.pop("target_headers")
    arrays = {"<train_x>": x, "<train_y>": y}
    if table:
        arrays["<train_group>"] = pd.DataFrame(table)
    if "sources" in declared:
        restore_tables(declared, arrays)
    else:
        declared = {key: arrays.get(item, item) if isinstance(item, str) else item for key, item in declared.items()}
    return {**config, **declared}, rows


def _table(value: Any, name: str) -> dict[str, Any]:
    """Describe an array, a Series or a DataFrame as a native table. A column without a name has its position."""
    if isinstance(value, np.ndarray) and value.ndim not in (1, 2):
        raise ValueError(f"{name}: an array must have one or two dimensions, not {value.ndim}")
    frame = pd.DataFrame(unmasked(value))
    named = column_names(value) is not None
    table = {"shape": frame.shape, "name": name, "columns": list(map(str, frame.columns)), "named": named, "counted": counted_columns(value)}
    if frame.shape[1] and all(dtype.kind == "f" for dtype in frame.dtypes):
        dtype = "float32" if all(dtype.itemsize == 4 for dtype in frame.dtypes) else "float64"
        return {**table, "source_dtype": dtype, "float64": lambda: frame.to_numpy(dtype="<f8").tobytes()}
    return {**table, "rows": ([cell if isinstance(cell, str) else _metadata_cell(cell) for cell in row] for row in frame.itertuples(index=False, name=None))}


def name_tables(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replace the arrays and DataFrames of a configuration by names, and return them by name."""
    tables: dict[str, Any] = {}

    def named(value: Any, place: str) -> Any:
        # `train_x.1` is the second source of `train_x`.
        if place.rstrip(".0123456789").endswith(("_x", "_y", ".input")):
            value = as_matrix(value)
        if place.endswith("_y") and isinstance(value, list) and value and isinstance(value[0], (bool, float, int)):
            value = exact_array(value)
        if isinstance(value, (np.ndarray, pd.DataFrame, pd.Series)):
            tables[f"<{place}>"] = value
            return f"<{place}>"
        if isinstance(value, dict):
            return {key: named(item, f"{place}.{key}" if place else str(key)) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [named(item, f"{place}.{index}") for index, item in enumerate(value)]
        return value

    return named(config, ""), tables


def restore_tables(spec: dict[str, Any], values: dict[str, Any]) -> None:
    """Put the arrays and DataFrames of a configuration back where its specification names them."""
    for source in spec["sources"]:
        named = source["input"]
        source["input"] = [values.get(name, name) for name in named] if isinstance(named, list) else values.get(named, named)
