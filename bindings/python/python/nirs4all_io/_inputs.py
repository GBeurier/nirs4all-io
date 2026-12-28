# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Bounded host-language inputs; numerical assembly remains in Rust."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._native import canonical_keys, resolved_load_limits
from .multimodal import metadata_cells
from .targets import exact_array


def yaml_config(inp: Any, limits: Any = None) -> tuple[Any, Path | None, Any]:
    """Decode YAML 1.1 using PyYAML, then hand its neutral mapping to Rust.

    Defaults: 2 MiB config, depth 64 and 100k expanded nodes. Explicit host
    max_file_bytes may raise the config byte admission; assembly budgets still
    include the bytes/file consumed here. Aliases are bounded, never expanded
    unchecked by a dict conversion. No nirs4all import occurs.
    """
    if not isinstance(inp, (str, Path)) or Path(inp).suffix.lower() not in {".yml", ".yaml"}:
        return inp, None, limits
    import yaml

    path = Path(inp)
    if not path.is_file():
        raise ValueError("YAML config must be a regular file")
    policy = resolved_load_limits(limits)
    cap = min(policy["max_file_bytes"], policy["max_total_bytes"], policy["max_decoded_file_bytes"], policy["max_decoded_total_bytes"])
    if limits is None or isinstance(limits, dict) and "max_file_bytes" not in limits:
        cap = min(cap, 2 * 1024 * 1024)
    with path.open("rb") as stream:
        raw = stream.read(min(cap, path.stat().st_size) + 1)
    if len(raw) > cap:
        raise ValueError("YAML config exceeds file byte budget")
    depth = nodes = 0
    for event in yaml.parse(raw):
        nodes += 1
        if isinstance(event, (yaml.events.MappingStartEvent, yaml.events.SequenceStartEvent)):
            depth += 1
        elif isinstance(event, (yaml.events.MappingEndEvent, yaml.events.SequenceEndEvent)):
            depth -= 1
        if depth > 64 or nodes > 100_000:
            raise ValueError("YAML config exceeds depth/node budget")
    value = yaml.safe_load(raw)
    if not isinstance(value, dict):
        raise ValueError("YAML dataset config must be a mapping")
    visited = expanded_bytes = 0

    def plain(value: Any, ancestors: frozenset[int] = frozenset(), depth: int = 0) -> Any:
        nonlocal visited, expanded_bytes
        visited += 1
        if visited > 100_000 or depth > 64:
            raise ValueError("YAML config exceeds expanded node/depth budget")
        if isinstance(value, (dict, list)):
            if id(value) in ancestors:
                raise ValueError("Cyclic YAML aliases are not dataset configs")
            ancestors = ancestors | {id(value)}
        if isinstance(value, dict):
            for key in value:
                if isinstance(key, bool):
                    raise ValueError(f"Dataset config keys must be strings. YAML reads the words on, off, yes and no as true or false, here as {str(key).lower()}. Write the key in quotes, such as 'on'.")
                if not isinstance(key, str):
                    raise ValueError(f"Dataset config keys must be strings. Write the key {key} in quotes.")
            return {key: plain(item, ancestors, depth + 1) for key, item in value.items()}
        if isinstance(value, list):
            return [plain(item, ancestors, depth + 1) for item in value]
        if isinstance(value, str):
            expanded_bytes += len(value.encode("utf-8"))
            if expanded_bytes > cap:
                raise ValueError("YAML aliases exceed expanded byte budget")
            return value
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float) and math.isfinite(value):
            return value
        raise ValueError("YAML config must contain finite JSON-compatible values")

    value = plain(value)
    for key in ("max_total_bytes", "max_decoded_total_bytes"):
        policy[key] -= len(raw)
    policy["max_files"] -= 1
    if min(policy.values()) <= 0:
        raise ValueError("YAML config exhausted aggregate input budget")
    if not any(key == "name" and value[own] for own, key in zip(value, canonical_keys(list(value)), strict=True)):
        value["name"] = path.stem
    return value, path.resolve().parent, policy


def as_matrix(value: Any) -> Any:
    """A rectangular list of numeric rows is one matrix. Leave lists of sources alone."""
    if isinstance(value, list) and value and isinstance(value[0], list):
        try:
            table = np.asarray(value)
        except ValueError:
            return value
        if table.ndim == 2 and table.dtype.kind in "biuf":
            return table
    return value


def array_x(inp: Any) -> np.ndarray | None:
    """The matrix in X, (X, y), (X, y, split) or {"X": X, "y": y}."""
    if isinstance(inp, tuple) and inp:
        inp = inp[0]
    elif isinstance(inp, Mapping):
        inp = inp.get("X", inp.get("x"))
    x = as_matrix(inp)
    return x if isinstance(x, np.ndarray) else None


def named_arrays(config: Any) -> tuple[Any, dict[str, Any]]:
    """Arrays by name, with the keys of a configuration beside them, as a configuration and what it declares about its rows.

    The metadata, the groups and the names are one table, so that they stay beside their rows when the reading removes some.
    """
    if not isinstance(config, Mapping) or not ("X" in config or isinstance(as_matrix(config.get("x")), np.ndarray)):
        return config, {}
    config = {{"x": "X", "Y": "y", "meta": "metadata"}.get(key, key): value for key, value in config.items()}
    if "train_x" in config or "y" in config and "train_y" in config:
        raise ValueError("dataset must not mix X/y and train_x/train_y declarations")
    given = {name: config.pop(name, None) for name in ("X", "y", "metadata", "groups", "sample_ids", "target_names")}
    given["y"] = exact_array(given["y"])
    config |= {name: value for name, value in (("train_x", given["X"]), ("train_y", given["y"])) if value is not None}
    columns = {} if given["metadata"] is None else given["metadata"]
    columns = columns if isinstance(columns, (Mapping, pd.DataFrame)) else pd.DataFrame(columns)
    # The rows of a Series are those of X by their places: pandas would join them by its index.
    table = {str(name): pd.Series(cells).to_numpy() for name, cells in columns.items()}
    rows: dict[str, Any] = {}
    if given["target_names"] is not None:
        rows["target_names"] = [str(name) for name in given["target_names"]]
    if given["groups"] is not None:
        groups = np.asarray(given["groups"]).reshape(-1)
        if "groups" in table and table["groups"].tolist() != groups.tolist():
            raise ValueError("dataset declares two different 'groups': the key 'groups' and the metadata column 'groups'")
        table["groups"], rows["groups"] = groups, "groups"
    if given["sample_ids"] is not None:
        table["sample_ids"], rows["identity"] = np.asarray(given["sample_ids"]).reshape(-1), {"sample_id": "sample_ids"}
    if table:
        if "train_group" in config:
            raise ValueError("dataset must not mix groups/metadata and train_group declarations")
        count = len(given["X"][0] if isinstance(given["X"], list) and np.ndim(given["X"][0]) == 2 else given["X"])
        if wrong := [name for name, cells in table.items() if len(cells) != count]:
            raise ValueError(f"{wrong[0]!r} has {len(table[wrong[0]])} values for the {count} rows of X")
        config["train_group"] = pd.DataFrame(table)
    return config, rows


def array_payload(inp: Any, name: str | None, limits: Any) -> tuple[dict, list[dict]] | None:
    """Transport supported NumPy inputs as typed frames, without partitioning."""
    x = array_x(inp)
    if x is None:
        return None
    y = split = metadata = None
    if isinstance(inp, tuple):
        if len(inp) not in {1, 2, 3}:
            raise ValueError("Array tuple must be (X,), (X, y), or (X, y, split)")
        y = inp[1] if len(inp) > 1 else None
        split = inp[2] if len(inp) > 2 else None
    elif isinstance(inp, Mapping):
        y, metadata = inp.get("y", inp.get("Y")), inp.get("metadata", inp.get("meta"))
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("X must be a non-empty 2D array")
    policy = resolved_load_limits(limits)
    total_cells = total_bytes = 0
    frames: list[dict] = []
    sources: list[dict] = []

    def frame(array: Any, role: str, prefix: str) -> None:
        nonlocal total_cells, total_bytes
        names = [str(value) for value in array.columns] if hasattr(array, "columns") else None
        array = np.asarray(array)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.ndim != 2 or len(array) != len(x):
            raise ValueError(f"{role} must have the same number of rows as X")
        total_cells += array.size
        total_bytes += array.nbytes
        if array.dtype.kind in {"O", "U", "S"}:
            for value in array.flat:
                if isinstance(value, str):
                    encoded_size = len(value.encode("utf-8"))
                    if encoded_size > policy["max_field_bytes"]:
                        raise ValueError("Array text field exceeds byte budget")
                    total_bytes += encoded_size
        if (array.shape[0] > policy["max_rows"] or array.shape[1] > policy["max_columns"]
                or total_cells > policy["max_cells"] or total_bytes > policy["max_decoded_total_bytes"]):
            raise ValueError("Array input exceeds shape/byte budget")
        columns = names or [f"{prefix}{i}" for i in range(array.shape[1])]
        identity = f"array_{role}"
        frames.append({"name": identity, "columns": columns, "rows": array})
        source: dict[str, Any] = {"id": identity, "role": role, "input": identity}
        if role != "features":
            source["join"] = {"to": "array_features", "how": "1:1"}
        sources.append(source)

    frame(x, "features", "")
    if y is not None:
        frame(exact_array(y), "targets", "y")
    if metadata is not None:
        frame(metadata, "metadata", "")
    # Historical array inputs preserve missing values and row order; unlike
    # text parsing, there is no implicit NA-driven row or feature removal.
    spec: dict[str, Any] = {"name": name or "array_dataset", "sources": sources, "params": {"na": {"policy": "ignore"}}}
    if split is not None:
        split = np.asarray(split)
        partitions = ("train", "test", "val", "predict")
        if split.ndim != 1 or len(split) != len(x) or not np.isin(split, partitions).all():
            raise ValueError("split must contain one train/test/val/predict label per row")
        indices = {part: np.flatnonzero(split == part).tolist() for part in partitions}
        # Preserve the existing declaration when validation was not supplied.
        if indices["val"]:
            indices = {part: rows for part, rows in indices.items() if rows}
        else:
            del indices["val"]
        spec["partitions"] = {"by": "index", **indices}
    elif y is None:
        sources[0]["partition"] = "predict"
        for source in sources[1:]:
            source["partition"] = "predict"
    if len(frames) > policy["max_files"]:
        raise ValueError("Array input exceeds source count budget")
    # Admit all shapes/fields before duplicating any arrays into Python lists.
    for item in frames:
        rows = item["rows"].tolist()
        item["rows"] = [[None if isinstance(value, float) and math.isnan(value) else value for value in row] for row in rows]
    return spec, frames


def _cell(value: Any) -> Any:
    """Give a cell of a DataFrame a type that the native reader knows."""
    if value is None or value is pd.NaT or value is pd.NA or isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.generic) and not isinstance(value, np.datetime64):
        value = value.item()
    return value if isinstance(value, (bool, int, float, str)) else metadata_cells([value])[0]


def _table(value: Any, name: str) -> dict[str, Any]:
    """Describe an array, a Series or a DataFrame as a native table. A column without a name has its position."""
    if isinstance(value, np.ndarray) and value.ndim not in (1, 2):
        raise ValueError(f"{name}: an array must have one or two dimensions, not {value.ndim}")
    frame = pd.DataFrame(value)
    table = {"name": name, "columns": [str(column) for column in frame.columns]}
    if frame.shape[1] and all(dtype.kind == "f" for dtype in frame.dtypes):
        dtype = "float32" if all(dtype.itemsize == 4 for dtype in frame.dtypes) else "float64"
        return {**table, "source_dtype": dtype, "float64": frame.to_numpy(dtype="<f8").tobytes()}
    return {**table, "rows": [list(row) for row in zip(*([_cell(cell) for cell in frame.iloc[:, index]] for index in range(frame.shape[1])), strict=True)]}


def take_tables(config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replace the arrays and DataFrames of a configuration by names, and return them as native tables."""
    named, values = name_tables(config)
    return named, [_table(value, name) for name, value in values.items()]


def name_tables(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replace the arrays and DataFrames of a configuration by names, and return them by name."""
    tables: dict[str, Any] = {}

    def named(value: Any, place: str) -> Any:
        if place.endswith(("_x", "_y", ".input")):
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
