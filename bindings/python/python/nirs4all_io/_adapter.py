# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Lazy SpectroDataset adapter (EPIC 11.1 / 12.1).

Consumes the full-precision dict from the native ``assembled_full`` and rebuilds a
nirs4all ``SpectroDataset``. The build flow mirrors the Python MVP's
``materialize/spectrodataset.py`` (which mirrors ``DatasetConfigs._load_dataset``)
so the binding's output equals nirs4all's own ``DatasetConfigs`` (parity oracle,
``tests/test_parity.py``). ``nirs4all`` is imported lazily INSIDE
``to_spectrodataset`` — never at module import — so importing ``nirs4all_io``
never imports ``nirs4all`` (import-boundary test). numpy/pandas are not nirs4all.
"""
from __future__ import annotations

import re
import warnings
from typing import Any, TypeAlias

import numpy as np
import pandas as pd

from ._assembled import require_assembled_dataset
from ._native import partition_columns

_PARTITION_ORDER = ("train", "val", "test", "predict")
_WEIGHT_COL = "__sample_weight__"
# The names of the columns of a file, whether the file gives them, their declared unit, and the places of the removed ones.
_Bands: TypeAlias = tuple[list[str], bool, str | None, list[int]]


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


def _frame(meta: dict) -> pd.DataFrame:
    """Keep exact wire cells: never let pandas infer float, bool or text types."""
    if any(len(c["values"]) != meta["n_rows"] for c in meta["columns"]):
        raise ValueError("SpectroDataset metadata rows differ from sample rows")
    return pd.DataFrame({c["name"]: pd.Series(c["values"], dtype=object) for c in meta["columns"]}, index=range(meta["n_rows"]))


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


def _file_bands(full: dict[str, Any], part: str, source: int) -> _Bands:
    """The columns of a source in a file: their names, whether the file gives them, the declared unit, and the places of the removed ones."""
    block = full["blocks"][part]
    found = full.get("findings", {}).get(block["source_ids"][source], {})
    removed = dict(found.get("removed_columns", ()))
    left = iter([str(name) for name in block["feature_headers"][source]])
    names = [removed[place] if place in removed else next(left) for place in range(found.get("width", len(block["feature_headers"][source])))]
    # A file without a header has the names 0, 1, 2... A target that comes from the same file leaves a gap.
    others = {*names, *block["y_headers"], *(column["name"] for column in (block["metadata"] or {}).get("columns", ()))}
    counted = all(name.isdecimal() for name in names) and {str(place) for place in range(max(map(int, names), default=0))} <= others
    for axis in block["feature_axes"][source]:
        if not removed and (axis.get("coordinates") or {}).get("kind") == "numeric":  # The positions on the axis say more than the names.
            names = [repr(float(position)) for position in np.frombuffer(bytes.fromhex(axis["coordinates"]["data_bytes_hex"]), dtype="<f8")]
    # A first row that looks like a sample names no bands, unless the user declares that it does.
    sample = found.get("first_row_looks_like_a_sample")
    declared = any(axis.get("unit") is not None for axis in block["feature_axes"][source])
    named = (declared or not counted) and (sample is None or sample["declared"])
    return names, named, block["header_units"][source] if declared and named else None, sorted(removed)


def _align_partitions(full: dict[str, Any], order: list[str]) -> tuple[list[_Bands], dict[str, list[tuple[int, list[int]]]]]:
    """The columns of each source in the first partition, and where each partition has them."""
    blocks = full["blocks"]
    first = blocks[order[0]]
    ids = first["source_ids"]
    trained = [_file_bands(full, order[0], source) for source in range(len(ids))]
    aligned = {}
    for part in order:
        block = blocks[part]
        given = block["source_ids"]
        if len(given) != len(ids) or len(block["x"]) != len(ids):
            raise ValueError(f"The {part} data has {len(given)} sources and the {order[0]} data has {len(ids)}")
        if any(block["processings"]):
            raise ValueError(f"The {part} data has several processings of its spectra, and a SpectroDataset has one matrix for each source: load target='dataset_package'")
        if len(set(given)) < len(given) or set(given) != set(ids) and set(given) & set(ids):
            raise ValueError(f"The {part} data has the sources {given} and the {order[0]} data has {ids}. Give the same names, or names that have nothing in common.")
        slots = [given.index(name) for name in ids] if set(given) == set(ids) else range(len(ids))
        entries = []
        for source, slot in enumerate(slots):
            signals = {first["signal_types"][source], block["signal_types"][slot]} - {None}
            if len(signals) > 1:
                raise ValueError(f"The source {given[slot]!r} has another signal in the {part} data than in the {order[0]} data: {sorted(signals)}")
            if block["x"][slot]["n_rows"] != block["n_samples"]:
                raise ValueError(f"The source {given[slot]!r} has {block['x'][slot]['n_rows']} rows for {block['n_samples']} samples")
            columns, messages = partition_columns(trained[source], _file_bands(full, part, slot), given[slot])
            for message in messages:
                warnings.warn(message, UserWarning, stacklevel=4)
            entries.append((slot, columns))
        aligned[part] = entries
    return trained, aligned


def _pair_targets(blocks: dict[str, Any], order: list[str]) -> list[str]:
    """The partitions with targets. Targets with other names in another partition are paired by position."""
    labelled = [part for part in order if blocks[part]["y"] is not None]
    if "train" in order and labelled and labelled[0] != "train":
        raise ValueError(f"The {labelled[0]} data has targets and the training data has none. Give the targets of the training, or test data only.")
    for part in labelled[1:]:
        names, given = blocks[labelled[0]]["y_headers"], blocks[part]["y_headers"]
        if len(names) == len(given) and not set(names) & set(given) and not any(re.fullmatch(r"[-+\d.,e]+", name) for name in (*names, *given)):
            warnings.warn(f"The {part} data has the targets {given} and the {labelled[0]} data has {names}. They are paired by position.", UserWarning, stacklevel=3)
    return labelled


def _target_table(blocks: dict[str, Any], order: list[str]) -> np.ndarray | None:
    """The targets of the rows, up to the last partition that has some. A partition without targets before it has missing ones."""
    labelled = _pair_targets(blocks, order)
    if not labelled:
        return None
    headers = blocks[labelled[0]]["y_headers"]
    tables = []
    for part in order[:order.index(labelled[-1]) + 1]:
        block = blocks[part]
        if part not in labelled:
            tables.append(np.full((block["n_samples"], len(headers)), np.nan))
            continue
        columns, names = block["y"]["columns"], block["y_headers"]
        if [column["name"] for column in columns] != names or any(column["block"]["n_rows"] != block["n_samples"] or column["block"]["n_cols"] != 1 for column in columns):
            raise ValueError("SpectroDataset target shape differs from its header/row layout")
        table = _decode_targets(block["y"])
        if set(names) & set(headers):
            if set(names) != set(headers) or len(set(names)) != len(names):
                raise ValueError(f"The {part} data has the targets {names} and the {labelled[0]} data has {headers}")
            table = table[:, [names.index(name) for name in headers]]
        elif len(names) != len(headers):
            raise ValueError(f"The {part} data has the targets {names} and the {labelled[0]} data has {headers}")
        tables.append(table)
    if any(table.dtype == object for table in tables):  # A text of one partition does not make texts of the numbers.
        tables = [table.astype(object) for table in tables]
    return np.concatenate(tables)


def _metadata_table(blocks: dict[str, Any], order: list[str]) -> pd.DataFrame | None:
    frames: dict[str, pd.DataFrame] = {}
    columns: list[str] = []
    last = -1
    for index, part in enumerate(order):
        block = blocks[part]
        frame = _frame(block["metadata"]) if block["metadata"] is not None else pd.DataFrame(index=range(block["n_samples"]))
        if len(frame) != block["n_samples"]:
            raise ValueError("SpectroDataset metadata rows differ from sample rows")
        if block["weights"] is not None:
            if (block["weights"]["n_rows"], block["weights"]["n_cols"]) != (block["n_samples"], 1):
                raise ValueError("SpectroDataset weights rows or columns are unaligned")
            frame[_WEIGHT_COL] = _matrix(block["weights"]).reshape(-1)
        if len(frame.columns):
            last = index
            columns.extend(column for column in frame.columns if column not in columns)
            frames[part] = frame
    if last < 0:
        return None
    result = {}
    for column in columns:
        cells = [cell for part in order[:last + 1] for cell in (frames[part][column].tolist() if part in frames and column in frames[part] else [None] * blocks[part]["n_samples"])]
        if column == _WEIGHT_COL:
            result[column] = pd.Series([np.nan if pd.isna(cell) else cell for cell in cells], dtype="float64")
        else:
            result[column] = pd.Series(cells, dtype=object)
    return pd.DataFrame(result)


def to_spectrodataset(full: dict, *, spectro_dataset_cls: type | None = None) -> Any:
    """Build a SpectroDataset from the full-precision assembled dict.

    The columns are those of the training file. A partition with the same bands in another order or with more of
    them is read by their names, as new rows are, and a missing band is refused.
    """
    require_assembled_dataset(full)
    blocks = full["blocks"]
    order = [part for part in _PARTITION_ORDER if part in blocks and blocks[part]["x"]]
    trained, alignment = _align_partitions(full, order) if order else ([], {})
    targets = _target_table(blocks, order)
    metadata = _metadata_table(blocks, order)
    canonical = blocks[order[0]] if order else {}
    # Complete decoding before the SDK constructor is touched.
    prepared = {part: [_matrix(blocks[part]["x"][slot])[:, columns] for slot, columns in alignment[part]] for part in order}
    headers = [list(names) if named else None for names, (_, named, _, _) in zip(canonical.get("feature_headers", []), trained, strict=True)]
    if spectro_dataset_cls is None:
        from nirs4all.data import SpectroDataset  # lazy: the only nirs4all touch-point

        spectro_dataset_cls = SpectroDataset

    ds = spectro_dataset_cls(name=full["name"])
    for part in order:
        ds.add_samples(_one_or_list(prepared[part]), {"partition": part}, headers=_one_or_list(headers), header_unit=_one_or_list([unit for _, _, unit, _ in trained]))
    for source, signal in enumerate(canonical.get("signal_types", [])):
        if signal:
            ds.set_signal_type(signal, src=source, forced=False)
    ds.source_ids = list(canonical.get("source_ids", []))
    if targets is not None:
        ds.add_targets(targets)
    if metadata is not None:
        ds.add_metadata(metadata)

    provenance = (full.get("identity") or {}).get("provenance") or {}
    identity_columns = {role: provenance[role] for role in ("sample_id", "observation_id", "group_id", "repetition_id") if provenance.get(role) is not None}
    if identity_columns:
        ds.set_identity_columns(**identity_columns)
    if full["task_type"] and full["task_type"] != "auto":
        ds.set_task_type(full["task_type"], forced=True)
    if full["folds"]:
        ds.set_folds([tuple(f) for f in full["folds"]])
    if full["repetition"]:
        ds.set_repetition(full["repetition"])
    agg = full["aggregate"]
    if agg is not None:
        ds.set_aggregate(agg["by"] if agg["by"] else True)
        ds.set_aggregate_method(agg["method"])
        if agg["exclude_outliers"]:
            ds.set_aggregate_exclude_outliers(True, agg["outlier_threshold"])
    return ds


__all__ = ["to_spectrodataset"]
