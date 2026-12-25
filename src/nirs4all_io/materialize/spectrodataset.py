# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Adapt an :class:`AssembledDataset` to a nirs4all ``SpectroDataset`` (Epic 4.1b).

This is the **sole** nirs4all touch-point: the ``SpectroDataset`` class is
imported lazily here (never at module import â€” see the import-boundary test).
The build flow mirrors ``DatasetConfigs._load_dataset``: construct empty, then
per partition ``add_samples({"partition": p})`` -> ``add_targets`` (appends) ->
``add_metadata``, then ``set_signal_type/task_type/folds/repetition/aggregate``.

``spectro_dataset_cls`` can be injected (a recording double) so the adapter is
testable without nirs4all installed.

SpectroDataset stores float64: X and the named processings are the exact selected
values of the package. An explicit float32 request gives float32 values. Targets and
weights are NOT blindly cast: default targets keep their genuine raw values/dtypes
(regression float64, integer labels, strings through the explicit codebook) and the
SDK's own encoder owns any numeric view; the IO base target receipt stays the raw
semantic labels. An explicit target request obeys the owner integer cap and
exact-label rules. Missing cells stay NaN, never imputed.
"""

from __future__ import annotations

import struct
import warnings
from typing import Any

import numpy as np
import pandas as pd

from .assemble import AssembledDataset, PartitionBlock
from .numeric import ExactBlock, NumericContractError, NumericStorageOptions
from .package import _select_features, _target_matrix
from .package import _target_table as _package_target_table

_PARTITION_ORDER = ("train", "test", "val", "predict")
# Conventional metadata column name carrying per-sample training weights
# (`role: weights` columns). The SpectroDataset has no first-class weight slot,
# so we surface them as metadata; the user/pipeline can read them off as
# `dataset.metadata({...})[_WEIGHT_COL]` and pass to `sample_weight` at fit.
_WEIGHT_COL = "__sample_weight__"


def _decode_targets(y: np.ndarray, headers: list[str], categorical: dict) -> np.ndarray:
    """Restore categorical labels from the assembled wire's explicit codebooks."""
    if not categorical:
        return y
    restored = y.astype(object)
    for index, header in enumerate(headers):
        if header not in categorical:
            continue
        categories = categorical[header].get("categories")
        codes = y[:, index]
        observed = ~np.isnan(codes)
        present_codes = codes[observed]
        if (
            not isinstance(categories, list)
            or not all(isinstance(label, str) for label in categories)
            or not np.all(np.isfinite(present_codes))
            or not np.all(present_codes == np.floor(present_codes))
            or np.any(present_codes < 0)
            or np.any(present_codes >= len(categories))
        ):
            raise ValueError(f"Invalid categorical target codebook for {header!r}")
        restored[:, index] = np.nan
        restored[observed, index] = np.asarray(categories, dtype=object)[present_codes.astype(np.intp)]
    return restored


def _one_or_list(values: list[Any]) -> Any:
    return values[0] if len(values) == 1 else values


def to_spectrodataset(
    assembled: AssembledDataset,
    *,
    spectro_dataset_cls: type | None = None,
    features: Any = None,
    targets: Any = None,
    weights: Any = None,
) -> Any:
    """Materialize ``assembled`` into a SpectroDataset (lazy import unless injected)."""
    return project_spectrodataset(assembled, spectro_dataset_cls=spectro_dataset_cls, features=features, targets=targets, weights=weights)[0]


def _permutation(authority: list[Any], current: list[Any], label: str) -> list[int]:
    """Keep identical layouts; otherwise require an unambiguous identity map."""
    if authority == current:
        return list(range(len(authority)))
    if len(set(authority)) != len(authority) or len(set(current)) != len(current) or set(authority) != set(current):
        raise NumericContractError(f"SpectroDataset {label} layout differs or is ambiguous")
    return [current.index(key) for key in authority]


def _exact_layout(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple((key, _exact_layout(item)) for key, item in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_exact_layout(item) for item in value)
    if isinstance(value, (float, np.floating)):
        return ("float", struct.pack(">d", float(value)))
    return (type(value).__name__, value)


def _feature_identity(block: PartitionBlock, index: int) -> tuple[list[Any], list[Any]]:
    headers = block.feature_headers[index]
    width = block.X[index].shape[1]
    if len(headers) != width:
        raise NumericContractError("SpectroDataset feature header count differs from matrix width")
    axes = block.feature_axes[index] if block.feature_axes else []
    numeric = [axis["coordinates"] for axis in axes if isinstance(axis.get("coordinates"), (list, tuple)) and len(axis["coordinates"]) == width and all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) for v in axis["coordinates"])]
    keys = [tuple(struct.pack(">d", float(coordinates[column])) for coordinates in numeric) for column in range(width)] if numeric else list(headers)
    metadata: list[Any] = []
    for axis in axes:
        coordinates = axis.get("coordinates")
        description = _exact_layout({key: value for key, value in axis.items() if key != "coordinates"})
        if coordinates is None:
            metadata.append((description, None))
        elif len(coordinates) == width:
            values = [struct.pack(">d", float(v)) for v in coordinates] if all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) for v in coordinates) else [_exact_layout(v) for v in coordinates]
            metadata.append((description, values))
        else:
            raise NumericContractError("SpectroDataset feature axis length differs from matrix width")
    return keys, metadata


def _source_alignment(assembled: AssembledDataset, order: list[str]) -> dict[str, list[tuple[int, list[int]]]]:
    """Map declared source slots, then align each slot's scientific columns."""
    first = assembled.blocks[order[0]]
    count = len(first.X)
    ids = [assembled.blocks[part].source_ids for part in order]
    if any(len(assembled.blocks[part].X) != count for part in order):
        raise NumericContractError("SpectroDataset feature source count differs across partitions")
    # Old directly constructed, unnamed IR remains positional. Public assembled
    # inputs carry source IDs; partially identified blocks are never guessed.
    unnamed = all(not names for names in ids)
    if not unnamed and any(len(names) != count or len(set(names)) != count for names in ids):
        raise NumericContractError("SpectroDataset source identities are missing or duplicated")
    common = unnamed or all(set(names) == set(ids[0]) for names in ids)
    disjoint = all(not set(left) & set(right) for i, left in enumerate(ids) for right in ids[i + 1:])
    if not common and not disjoint:
        raise NumericContractError("SpectroDataset source identities partially overlap")
    aligned = {}
    for part in order:
        block = assembled.blocks[part]
        slots = list(range(count)) if unnamed or not common else [block.source_ids.index(name) for name in first.source_ids]
        entries = []
        for slot, index in enumerate(slots):
            authoritative, expected_axes = _feature_identity(first, slot)
            current, axes = _feature_identity(block, index)
            permutation = _permutation(authoritative, current, "feature")
            actual_axes = [(description, None if coordinates is None else [coordinates[c] for c in permutation]) for description, coordinates in axes]
            expected_procs = [name for name, _ in first.processings[slot]] if first.processings else []
            actual_procs = [name for name, _ in block.processings[index]] if block.processings else []
            if len(set(actual_procs)) != len(actual_procs) or set(actual_procs) != set(expected_procs):
                raise NumericContractError("SpectroDataset processing layout differs or is ambiguous")
            for field in ("header_units", "signal_types", "representation_ids"):
                left, right = getattr(first, field), getattr(block, field)
                if (left[slot] if left else None) != (right[index] if right else None):
                    raise NumericContractError(f"SpectroDataset {field} layout differs")
            if actual_axes != expected_axes:
                raise NumericContractError("SpectroDataset exact feature axes differ")
            if block.X[index].shape[0] != block.n_samples or any(matrix.shape != block.X[index].shape for _, matrix in (block.processings[index] if block.processings else [])):
                raise NumericContractError("SpectroDataset feature/processing rows or columns are unaligned")
            entries.append((index, permutation))
        aligned[part] = entries
    return aligned


def _target_table(assembled: AssembledDataset, order: list[str], options: NumericStorageOptions, receipt: dict[str, Any]) -> np.ndarray | None:
    labelled = [i for i, part in enumerate(order) if assembled.blocks[part].y is not None]
    if not labelled:
        return None
    headers = assembled.blocks[order[labelled[0]]].y_headers
    kinds: list[str | None] = [None] * len(headers)
    decoded: dict[str, np.ndarray] = {}
    for part in order:
        block = assembled.blocks[part]
        if block.y is None:
            continue
        y = block.y
        if y.shape != (block.n_samples, len(block.y_headers)):
            raise NumericContractError("SpectroDataset target shape differs from its header/row layout")
        permutation = _permutation(headers, block.y_headers, "target")
        if len(set(block.y_headers)) != len(block.y_headers) and block.y_categorical:
            raise NumericContractError("SpectroDataset categorical target headers are ambiguous")
        if options.targets is not None:
            table = _package_target_table(block, assembled.task_type, options)
            y = _target_matrix(table).astype(options.targets)
            receipt["targets"]["precision"] = [column.block.precision.to_dict() for column in table.columns]
        restored = _decode_targets(y, block.y_headers, block.y_categorical)
        for position, column in enumerate(permutation):
            if np.any(~pd.isna(restored[:, column])):
                kind = "categorical" if block.y_headers[column] in block.y_categorical else "numeric"
                if kinds[position] is not None and kinds[position] != kind:
                    raise NumericContractError(f"SpectroDataset target kind differs for {headers[position]!r}")
                kinds[position] = kind
        decoded[part] = restored[:, permutation]
    parts = [decoded.get(part, np.full((assembled.blocks[part].n_samples, len(headers)), np.nan)) for part in order[:labelled[-1] + 1]]
    receipt["targets"]["headers"] = list(headers)
    return np.concatenate(parts, axis=0)



def _metadata_tables(assembled: AssembledDataset, order: list[str], options: NumericStorageOptions) -> pd.DataFrame | None:
    """Build each metadata column once, preserving its cells across missing blocks."""
    frames: dict[str, pd.DataFrame] = {}
    columns: list[str] = []
    last = -1
    for index, part in enumerate(order):
        block = assembled.blocks[part]
        frame = block.metadata.copy() if block.metadata is not None else pd.DataFrame(index=range(block.n_samples))
        if len(frame) != block.n_samples:
            raise NumericContractError("SpectroDataset metadata rows differ from sample rows")
        if block.weights is not None:
            weights_block = block.weights
            if options.weights is not None:
                exact = ExactBlock.from_matrix(np.asarray(weights_block).reshape(-1, 1), source_dtype=block.weights_source_dtype, request=options.weights, consumer=None, feature=False)
                weights_block = exact.to_ir()[:, 0].astype(exact.dtype)
            frame[_WEIGHT_COL] = weights_block
        if len(frame.columns):
            last = index
            columns.extend(column for column in frame.columns if column not in columns)
            frames[part] = frame
    if last < 0:
        return None
    result = {}
    for column in columns:
        cells = [cell for part in order[:last + 1] for cell in (frames[part][column].tolist() if part in frames and column in frames[part] else [None] * assembled.blocks[part].n_samples)]
        dtype: Any = object
        if column == _WEIGHT_COL and any(assembled.blocks[part].weights is not None for part in order):
            dtype = options.weights or "float64"
        else:
            original_dtypes = [frame[column].dtype for frame in frames.values() if column in frame]
            if original_dtypes and all(pd.api.types.is_float_dtype(original) for original in original_dtypes) and all(pd.isna(cell) for cell in cells):
                dtype = "float64" if any(original.itemsize > 4 for original in original_dtypes) else "float32"
        if dtype is not object:
            cells = [np.nan if pd.isna(cell) else cell for cell in cells]
        result[column] = pd.Series(cells, dtype=dtype)
    return pd.DataFrame(result)


def project_spectrodataset(
    assembled: AssembledDataset,
    *,
    spectro_dataset_cls: type | None = None,
    features: Any = None,
    targets: Any = None,
    weights: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Build the SpectroDataset and the truthful projection receipt."""
    options = NumericStorageOptions(features, targets, weights)
    receipt: dict[str, Any] = {
        "features": [],
        "processings": [],
        "targets": {"policy": "raw-preserved" if options.targets is None else f"{options.targets}-requested"},
        "weights": {"policy": "raw-preserved" if options.weights is None else options.weights},
        "numerical_target_view": None,
        "numerical_target_view_declined": "the SDK-owned target encoder/dtype is not an IO claim; the base target receipt stays the raw semantic labels",
    }
    order = [p for p in _PARTITION_ORDER if p in assembled.blocks and assembled.blocks[p].X]
    alignment = _source_alignment(assembled, order) if order else {}
    y_table = _target_table(assembled, order, options, receipt)
    metadata_table = _metadata_tables(assembled, order, options)
    canonical = assembled.blocks[order[0]] if order else None
    if spectro_dataset_cls is None:
        from nirs4all.data import SpectroDataset  # lazy: the only nirs4all runtime touch-point

        spectro_dataset_cls = SpectroDataset

    ds = spectro_dataset_cls(name=assembled.name)
    first = True
    # Accumulate per-source variation arrays across partitions; once all
    # partitions are added (samples are flat across partitions in the
    # SpectroDataset), call add_features once per (source, processing_name).
    accumulated_processings: list[dict[str, list[np.ndarray]]] = []
    for part in order:
        block = assembled.blocks[part]
        if not block.X:
            continue
        projected_x: list[np.ndarray] = []
        projected_procs: list[list[tuple[str, np.ndarray]]] = []
        for slot, (src_idx, permutation) in enumerate(alignment[part]):
            exact, processings = _select_features(block, src_idx, options)
            projected_x.append(exact.to_ir().astype(exact.dtype)[:, permutation])
            receipt["features"].append({"partition": part, "source_id": block.source_ids[src_idx] if src_idx < len(block.source_ids) else None, "slot": slot, "precision": exact.precision.to_dict()})
            projected_list: list[tuple[str, np.ndarray]] = []
            stored = dict(processings)
            names = [name for name, _ in canonical.processings[slot]] if canonical is not None and canonical.processings else []
            for name in names:
                child = stored[name]
                projected_list.append((name, child.to_ir().astype(child.dtype)[:, permutation]))
                receipt["processings"].append({"partition": part, "name": name, "precision": child.precision.to_dict()})
            projected_procs.append(projected_list)
        ds.add_samples(
            _one_or_list(projected_x),
            {"partition": part},
            headers=_one_or_list(canonical.feature_headers if canonical is not None else block.feature_headers),
            header_unit=_one_or_list(canonical.header_units if canonical is not None else block.header_units),
        )
        if first:
            for src_idx, sig in enumerate(canonical.signal_types if canonical is not None else block.signal_types):
                if sig:
                    ds.set_signal_type(sig, src=src_idx, forced=False)
            accumulated_processings = [{} for _ in block.X]
        for src_idx, src_procs in enumerate(projected_procs):
            for name, arr in src_procs:
                accumulated_processings[src_idx].setdefault(name, []).append(arr)
        first = False

    if y_table is not None:
        ds.add_targets(y_table)
    if metadata_table is not None:
        ds.add_metadata(metadata_table)

    provenance = assembled.identity
    identity_columns = {
        role: provenance[role]
        for role in ("sample_id", "observation_id", "group_id", "repetition_id")
        if provenance.get(role) is not None
    }
    if identity_columns:
        setter = getattr(ds, "set_identity_columns", None)
        if callable(setter):
            setter(**identity_columns)
        elif "group_id" in identity_columns or (
            "sample_id" in identity_columns
            and "observation_id" in identity_columns
            and identity_columns["sample_id"] != identity_columns["observation_id"]
        ):
            raise ValueError(
                "SpectroDataset consumer requires a callable set_identity_columns to preserve declared groups or "
                "distinct specimen and observation identities. Upgrade the consumer or load target='dataset_package'."
            )
        else:
            warnings.warn(
                "SpectroDataset consumer does not support set_identity_columns; declared identity roles "
                "remain available in the IO dataset package, but only their metadata values were projected.",
                RuntimeWarning,
                stacklevel=2,
            )

    # Now that all partitions are added, attach the named preprocessing variants
    # as additional processings on each source (parallel to the raw features).
    # `add_features` is wrapped in a list so the inner `if not features:` check
    # in nirs4all's features.update_features stays well-defined for numpy input.
    for src_idx, procs in enumerate(accumulated_processings):
        for name, parts in procs.items():
            arr = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
            ds.add_features([arr], [name], source=src_idx)

    if assembled.task_type and assembled.task_type != "auto":
        ds.set_task_type(assembled.task_type, forced=True)
    if assembled.folds:
        ds.set_folds(assembled.folds)
    if assembled.repetition:
        ds.set_repetition(assembled.repetition)
    if assembled.aggregate is not None:
        ds.set_aggregate(assembled.aggregate.by if assembled.aggregate.by else True)
        ds.set_aggregate_method(assembled.aggregate.method.value)
        if assembled.aggregate.exclude_outliers:
            ds.set_aggregate_exclude_outliers(True, assembled.aggregate.outlier_threshold)
    return ds, receipt


__all__ = ["to_spectrodataset", "project_spectrodataset", "AssembledDataset", "PartitionBlock"]
