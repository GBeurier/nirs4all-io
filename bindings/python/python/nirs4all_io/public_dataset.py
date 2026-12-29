# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Public dataset transport with explicit observation origins and fixed folds."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from . import _native
from ._native import parent_of_rows
from .dataset_facade import load_dataset_document
from .multimodal import MultimodalDataset, TensorSource, _array_to_dict, _identities, joined_scans
from .ragged import RaggedSeriesSource


def _portable_storage(values: np.ndarray, label: str) -> None:
    if values.dtype.kind not in "biufUO" or (values.dtype.kind == "f" and values.dtype.itemsize > 8):
        raise ValueError(f"Public dataset has unsupported {label} dtype")
    largest = 0.0
    infinite = 0
    missing = False
    if values.dtype.kind == "f":
        infinite = int(np.isinf(values).sum())
        missing = bool(np.isnan(values).any())
    elif values.dtype.kind in "iu" and values.size:
        largest = max(abs(int(values.min())), abs(int(values.max())))
    elif values.dtype.kind == "O":
        for cell in values.flat:
            if isinstance(cell, (int, float, np.integer, np.floating)):
                number = float(cell)
                if number.is_integer():
                    largest = max(largest, abs(number))
                elif not np.isfinite(number):
                    infinite += 1
    _native.check_storage(label, largest, infinite, missing)


def _missing_cells(dataset: Any, missing: Any, other: Any) -> Any:
    """Write ``other`` for each cell ``missing`` in the float arrays of the sources."""
    def convert(cells: Any) -> Any:
        return [convert(cell) for cell in cells] if isinstance(cells, list) else other if cells == missing else cells

    if not isinstance(dataset, Mapping) or not isinstance(dataset.get("sources"), list):
        return dataset
    sources = []
    for source in dataset["sources"]:
        array = source.get("array") if isinstance(source, Mapping) and source.get("source_kind") != "ragged_series" else None
        if isinstance(array, Mapping) and array.get("dtype") in ("float32", "float64"):
            source = {**source, "array": {**array, "values": convert(array.get("values"))}}
        sources.append(source)
    return {**dataset, "sources": sources}


class Dataset:
    """IO-owned raw cohort; origins and folds are supplied, never generated.

    Repeated origin IDs cannot cross partitions, except ``train`` and ``val``, or folds. A fold label may be
    null for a row outside CV. Origins default to the explicit sample IDs.
    ``copy_of`` names the row that each row copies, or None. A copy only trains, with that row.
    """

    multimodal: MultimodalDataset
    origin_ids: tuple[str, ...]
    fold_ids: tuple[str | None, ...]
    copy_of: tuple[str | None, ...] | None
    numbered_rows: bool | list[str] = False
    """Whether nobody named the rows, so that `s0`, `s1` are their numbers, or the names that nobody gave."""
    declared_columns: Mapping[str, str] | None = None
    parent: Mapping[str, Any] | None = None
    """Where these rows of another dataset come from: its identity in `dataset`, and the place of each one in `rows`."""
    _whole: Dataset | None = None
    """The dataset without names that `take` chose these rows from. `to_dict` reads their `parent` in it."""

    def __init__(self, definition: Any, *, origin_ids: Sequence[str] | None = None,
                 fold_ids: Sequence[str | None] | None = None, copy_of: Sequence[str | None] | None = None) -> None:
        definition = load_dataset_document(definition)
        if isinstance(definition, Mapping) and definition.get("schema") == _native.MASKED_RAGGED_SCHEMA:
            raise ValueError("Masked ragged datasets require normalize_masked_ragged_dataset_json")
        if isinstance(definition, Mapping) and definition.get("schema") in _native.DATASET_SCHEMAS:
            if origin_ids is not None or fold_ids is not None or copy_of is not None:
                raise ValueError("Dataset options cannot override an envelope")
            parsed = type(self).from_dict(definition)
            self.multimodal, self.origin_ids, self.fold_ids, self.copy_of = parsed.multimodal, parsed.origin_ids, parsed.fold_ids, parsed.copy_of
            self.declared_columns = parsed.declared_columns
            self.schema_version, self.numbered_rows, self.parent = parsed.schema_version, parsed.numbered_rows, parsed.parent
            return
        self.multimodal = definition if isinstance(definition, MultimodalDataset) else MultimodalDataset.from_dict(definition)
        for source in self.multimodal.sources.values():
            if isinstance(source, RaggedSeriesSource):
                _portable_storage(source.stored_values(), "ragged source")
                if source.time_coordinates is not None:
                    _portable_storage(source.time_coordinates, "ragged time coordinates")
                continue
            _portable_storage(source.values if source.presence_mask.all() else source.values[source.presence_mask], "source")
        for label, values in (("target", self.multimodal.y), ("group", self.multimodal.groups)):
            if values is not None:
                _portable_storage(values[self.multimodal.target_mask] if label == "target" and self.multimodal.target_mask is not None else values, label)
        data = self.multimodal
        rows = {
            "sample_ids": data.sample_ids, "partitions": data.partitions.tolist(),
            "groups": None if data.groups is None else {"values": data.groups.tolist()},
            "independent_unit_ids": data.independent_unit_ids, "repetition_ids": data.repetition_ids,
            "ragged": any(isinstance(source, RaggedSeriesSource) for source in data.sources.values()),
            "masked": data.target_mask is not None and not bool(data.target_mask.all()),
        }
        if copy_of is not None and data.y is not None:
            rows["y"] = {"values": np.where(data.target_mask, data.y, None).tolist()}
            rows["target_mask"] = {"values": data.target_mask.tolist()}
        envelope = _native.dataset_envelope({
            "dataset": rows, "origin_ids": origin_ids, "fold_ids": fold_ids, "copy_of": copy_of,
        })
        self.schema_version = envelope["schema_version"]
        self.origin_ids = tuple(envelope["origin_ids"])
        self.fold_ids = tuple(envelope["fold_ids"])
        self.copy_of = None if "copy_of" not in envelope else tuple(envelope["copy_of"])

    @classmethod
    def from_sources(cls, sources: Mapping[str, Any], *, sample_ids: Sequence[str],
                     y: Any = None, representations: Mapping[str, str] | None = None,
                     axis_units: Mapping[str, Any] | None = None,
                     axis_coordinates: Mapping[str, Any] | None = None,
                     feature_names: Mapping[str, Any] | None = None,
                     origin_ids: Sequence[str] | None = None,
                     fold_ids: Sequence[str | None] | None = None,
                     copy_of: Sequence[str | None] | None = None, **options: Any) -> Dataset:
        """Construct named host arrays through existing IO tensor validation.

        Numeric matrices default to tabular_numeric (spectra/nir to signal_1d).
        Other ranks require an explicit representation declaration. TensorSource
        objects retain their own row IDs, axes, units and presence mask.
        """
        defaults = _native.source_defaults({"names": list(sources), "rows": len(sample_ids), "labelled": y is not None})
        built = {}
        for name, source in sources.items():
            if isinstance(source, (TensorSource, RaggedSeriesSource)):
                built[name] = source
                continue
            representation = (representations or {}).get(name, defaults["representations"][name])
            built[name] = TensorSource(source, sample_ids, representation_id=representation,
                                      axis_units=(axis_units or {}).get(name),
                                      axis_coordinates=(axis_coordinates or {}).get(name),
                                      feature_names=(feature_names or {}).get(name))
        if options.get("partitions") is None:
            options["partitions"] = defaults["partitions"]
        return cls(MultimodalDataset(built, sample_ids=sample_ids, y=y, **options),
                   origin_ids=origin_ids, fold_ids=fold_ids, copy_of=copy_of)

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return self.multimodal.sample_ids

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Dataset:
        if isinstance(value.get("dataset"), Mapping) and value["dataset"].get("repetitions") is not None:
            value = joined_scans(value)
        value = _native.normalize_dataset(value)
        result = cls.__new__(cls)
        result.multimodal = MultimodalDataset.from_dict(_missing_cells(value["dataset"], None, {"nonfinite": "nan"}))
        result.origin_ids = tuple(value["origin_ids"])
        result.fold_ids = tuple(value["fold_ids"])
        result.copy_of = None if "copy_of" not in value else tuple(value["copy_of"])
        result.declared_columns = value.get("declared_columns")
        result.schema_version, result.numbered_rows, result.parent = value["schema_version"], value.get("numbered_rows") or False, value.get("parent")
        return result

    def to_dict(self) -> dict[str, Any]:
        # A missing cell of a source is null in the record.
        raw = self.multimodal.to_dict()
        for source, tensor in zip(raw["sources"], self.multimodal.sources.values(), strict=True):
            if source.get("source_kind") == "ragged_series":
                continue
            if not np.all(tensor.presence_mask):  # What an absent row holds is no measurement.
                values = np.array(tensor.values, copy=True)
                values[~tensor.presence_mask] = _native.missing_cell(str(values.dtype), False)
                source["array"] = _array_to_dict(values)
            source["axis_units"] = {axis: unit for axis, unit in source["axis_units"].items() if unit is not None}
        # A v1 record keeps the stored label even when its mask excludes it.
        if self.schema_version == 2 and self.multimodal.target_mask is not None and not self.multimodal.target_mask.all():
            target = np.array(self.multimodal.y, copy=True)
            target[~self.multimodal.target_mask] = _native.missing_cell(str(target.dtype), True)
            raw["y"]["values"] = target.tolist()
        copies = {} if self.copy_of is None else {"copy_of": list(self.copy_of)}
        parent = self.parent if self._whole is None else parent_of_rows(self._whole.to_dict(), list(self.sample_ids))
        told = {name: mark for name, mark in (("numbered_rows", self.numbered_rows), ("declared_columns", self.declared_columns), ("parent", parent)) if mark}
        return {"schema": _native.DATASET_SCHEMAS[self.schema_version - 1], "schema_version": self.schema_version,
                "dataset": _missing_cells(raw, {"nonfinite": "nan"}, None), "origin_ids": list(self.origin_ids), "fold_ids": list(self.fold_ids), **copies, **told}

    def take(self, sample_ids: Sequence[str]) -> Dataset:
        ids = _identities(sample_ids, "selection sample_ids")
        positions = _native.selected_rows(self.sample_ids, ids)
        selected = self.multimodal._project(ids, positions)
        result = type(self)(selected, origin_ids=[self.origin_ids[index] for index in positions],
                            fold_ids=[self.fold_ids[index] for index in positions],
                            copy_of=None if self.copy_of is None else [self.copy_of[index] for index in positions])
        result.schema_version, result.numbered_rows = self.schema_version, self.numbered_rows
        result.declared_columns = self.declared_columns
        result._whole = self if self.numbered_rows else None  # A name that the user gave needs no place.
        return result

    def _projection(self, source_id: str, *, masked: bool = False) -> dict[str, Any]:
        arrays = _native.matrix_arrays(self.to_dict(), source_id, masked)
        return {**arrays, "origin_ids": list(self.origin_ids), "fold_ids": list(self.fold_ids)}

    def to_masked_matrix_regression(self, source_id: str) -> dict[str, Any]:
        return self._projection(source_id, masked=True)

    def to_matrix_regression(self, source_id: str) -> dict[str, Any]:
        return self._projection(source_id)


def dataset(value: Any, **kwargs: Any) -> Dataset:
    """Construct or validate the public dataset using the IO contract."""
    if isinstance(value, Dataset):
        if kwargs:
            raise ValueError("Dataset options cannot override an existing Dataset")
        return value
    if "sample_ids" in kwargs:
        value = load_dataset_document(value)
        if isinstance(value, Mapping) and value.get("schema") not in _native.DATASET_SCHEMAS:
            return Dataset.from_sources(value, **kwargs)
    return Dataset(value, **kwargs)
