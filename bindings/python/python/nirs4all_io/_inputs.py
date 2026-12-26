# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Bounded host-language inputs; numerical assembly remains in Rust."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._native import resolved_load_limits
from .multimodal import metadata_cells

_ARRAY_FILES = (".npy", ".npz", ".mat")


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
    value.setdefault("name", path.stem)
    return value, path.resolve().parent, policy


def array_payload(inp: Any, name: str | None, limits: Any) -> tuple[dict, list[dict]] | None:
    """Transport supported NumPy inputs as typed frames, without partitioning."""
    if not (isinstance(inp, np.ndarray) or isinstance(inp, tuple) and inp and isinstance(inp[0], np.ndarray)
            or isinstance(inp, dict) and any(isinstance(inp.get(key), np.ndarray) for key in ("X", "x"))):
        return None
    x = y = split = metadata = None
    if isinstance(inp, np.ndarray):
        x = inp
    elif isinstance(inp, tuple):
        if len(inp) not in {1, 2, 3}:
            raise ValueError("Array tuple must be (X,), (X, y), or (X, y, split)")
        x = inp[0]
        y = inp[1] if len(inp) > 1 else None
        split = inp[2] if len(inp) > 2 else None
    else:
        x, y, metadata = inp.get("X", inp.get("x")), inp.get("y", inp.get("Y")), inp.get("metadata", inp.get("meta"))
    x = np.asarray(x)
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
        frame(y, "targets", "y")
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
        return {**table, "float64": frame.to_numpy(dtype="<f8").tobytes()}
    return {**table, "rows": [list(row) for row in zip(*([_cell(cell) for cell in frame.iloc[:, index]] for index in range(frame.shape[1])), strict=True)]}


def take_tables(config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replace the arrays and DataFrames of a configuration by names, and return them as native tables."""
    named, values = name_tables(config)
    return named, [_table(value, name) for name, value in values.items()]


def name_tables(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replace the arrays and DataFrames of a configuration by names, and return them by name."""
    tables: dict[str, Any] = {}

    def named(value: Any, place: str) -> Any:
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


def names_array_file(value: Any) -> bool:
    """Whether a configuration names a NumPy or MATLAB file."""
    if isinstance(value, dict):
        return any(names_array_file(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(names_array_file(item) for item in value)
    return isinstance(value, (str, Path)) and Path(value).suffix.lower() in _ARRAY_FILES


def _read_matlab_73(path: Path) -> dict[str, np.ndarray]:
    """Read the numeric arrays of a MATLAB 7.3 file, which is an HDF5 file that stores each array by columns."""
    try:
        import h5py
    except ImportError as error:
        raise ValueError(f"{path} is a MATLAB 7.3 file: install h5py to read it, or save it with the option '-v7'") from error
    with h5py.File(path) as file:
        return {name: value[()].T for name, value in file.items() if isinstance(value, h5py.Dataset) and value.dtype.kind in "biuf" and "MATLAB_empty" not in value.attrs}


def _read_array(path: Path, options: dict[str, Any]) -> np.ndarray:
    """Read one array with the reader of NumPy or SciPy."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False))
    option = "key" if suffix == ".npz" else "variable"
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
    else:
        from scipy.io import loadmat

        try:
            arrays = {name: value for name, value in loadmat(path).items() if not name.startswith("__")}
        except NotImplementedError:
            arrays = _read_matlab_73(path)
    chosen = options.get(option) or (next(iter(arrays)) if len(arrays) == 1 else None)
    if chosen not in arrays:
        reason = f"has no array {chosen!r}" if chosen else "holds several arrays"
        raise ValueError(f"{path} {reason}: {', '.join(arrays)}. Name the one to read with the loading parameter {option!r}")
    return np.asarray(arrays[chosen])


def array_files(spec: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    """Read the NumPy and MATLAB files of a specification as native tables. They have no names of columns.

    Each array of a file that several sources read is an input of its own.
    """
    tables: list[dict[str, Any]] = []
    for source in spec["sources"]:
        options = {**(spec.get("params") or {}).get("format", {}), **(source.get("params") or {}).get("format", {})}
        inputs = source["input"] if isinstance(source["input"], list) else [source["input"]]
        for place, name in enumerate(inputs):
            if names_array_file(name):
                array = _read_array(base_dir / name, options)
                if any(table["name"] == name for table in tables):
                    name = inputs[place] = f"{name}#{len(tables)}"
                tables.append(_table(array, name))
        source["input"] = inputs if isinstance(source["input"], list) else inputs[0]
    return tables


def keep_missing_cells(spec: dict[str, Any], tables: list[dict[str, Any]]) -> None:
    """Keep the missing cells of arrays and DataFrames, unless the configuration declares another policy."""
    names = {table["name"] for table in tables}
    if (spec.get("params") or {}).get("na", {}).get("policy", "auto") != "auto":
        return
    for source in spec["sources"]:
        inputs = source["input"] if isinstance(source["input"], list) else [source["input"]]
        params = source.get("params") or {}
        if names.intersection(inputs) and params.get("na", {}).get("policy", "auto") == "auto":
            source["params"] = {**params, "na": {**params.get("na", {}), "policy": "ignore"}}
