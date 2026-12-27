# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Public dataset transport with explicit observation origins and fixed folds."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np

from ._native import parent_of_rows
from .dataset_facade import load_dataset_document, load_multimodal_definition, to_dense_regression, to_masked_matrix_regression, to_matrix_regression
from .multimodal import MultimodalDataset, TensorSource, joined_scans
from .ragged import RaggedSeriesSource


def _portable_storage(values: np.ndarray, label: str) -> None:
    if values.dtype.kind not in "biufUO" or (values.dtype.kind == "f" and values.dtype.itemsize > 8):
        raise ValueError(f"Public dataset has unsupported {label} dtype")
    if label == "source" and values.dtype.kind == "f":
        infinite = int(np.isinf(values).sum())
        if infinite:
            raise ValueError(f"A source of the dataset has {infinite} infinite value(s). NaN is a missing value; replace the infinite ones")
    elif values.dtype.kind == "f" and not np.isfinite(values).all():
        raise ValueError(f"Public dataset transport requires finite {label} values")
    rounded = f"The {label} values have integers above 2**53 - 1, which a number of 64 bits can round. Write names of classes, groups or samples as text"
    if values.dtype.kind in "iu" and np.any(np.abs(values.astype(object)) > 2**53 - 1):
        raise ValueError(rounded)
    if values.dtype.kind == "O":
        for cell in values.flat:
            if isinstance(cell, (float, np.floating)) and not np.isfinite(cell):
                raise ValueError(f"Public dataset transport requires finite {label} values")
            if isinstance(cell, (int, float, np.integer, np.floating)) and float(cell).is_integer() and abs(float(cell)) > 2**53 - 1:
                raise ValueError(rounded)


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
    parent: Mapping[str, Any] | None = None
    """Where these rows of another dataset come from: its identity in `dataset`, and the place of each one in `rows`."""
    _whole: Dataset | None = None
    """The dataset without names that `take` chose these rows from. `to_dict` reads their `parent` in it."""

    def __init__(self, definition: Any, *, origin_ids: Sequence[str] | None = None,
                 fold_ids: Sequence[str | None] | None = None, copy_of: Sequence[str | None] | None = None) -> None:
        definition = load_dataset_document(definition)
        if isinstance(definition, Mapping) and definition.get("schema") == "nirs4all.dataset.v3":
            raise ValueError("Masked ragged datasets require normalize_masked_ragged_dataset_json")
        if isinstance(definition, Mapping) and definition.get("schema") in ("nirs4all.dataset.v1", "nirs4all.dataset.v2"):
            if origin_ids is not None or fold_ids is not None or copy_of is not None:
                raise ValueError("Dataset options cannot override an envelope")
            parsed = type(self).from_dict(definition)
            self.multimodal, self.origin_ids, self.fold_ids, self.copy_of = parsed.multimodal, parsed.origin_ids, parsed.fold_ids, parsed.copy_of
            self.schema_version, self.numbered_rows, self.parent = parsed.schema_version, parsed.numbered_rows, parsed.parent
            return
        self.multimodal = load_multimodal_definition(definition)
        for source in self.multimodal.sources.values():
            if isinstance(source, RaggedSeriesSource):
                _portable_storage(source.values.values, "ragged source")
                if source.time_coordinates is not None:
                    _portable_storage(source.time_coordinates, "ragged time coordinates")
                continue
            _portable_storage(source.values[source.presence_mask], "source")
            for coordinates in (source.axis_coordinates or {}).values():
                for coordinate in coordinates:
                    if isinstance(coordinate, (int, float, np.integer, np.floating)) and float(coordinate).is_integer() and abs(float(coordinate)) > 2**53 - 1:
                        raise ValueError("Public axis coordinates must be exactly representable in JavaScript")
        self.schema_version = 2 if any(isinstance(source, RaggedSeriesSource) for source in self.multimodal.sources.values()) or (self.multimodal.target_mask is not None and not np.all(self.multimodal.target_mask)) else 1
        for label, values in (("target", self.multimodal.y), ("group", self.multimodal.groups)):
            if values is not None:
                _portable_storage(values[self.multimodal.target_mask] if label == "target" and self.multimodal.target_mask is not None else values, label)
        ids = self.multimodal.sample_ids
        self.copy_of = None if copy_of is None or all(row is None for row in copy_of) else tuple(copy_of)
        if self.copy_of is not None:
            if len(self.copy_of) != len(ids):
                raise ValueError("copy_of must contain one sample ID or None per sample")
            parts = dict(zip(ids, self.multimodal.partitions, strict=True))
            measured = {name for name, row in zip(ids, self.copy_of, strict=True) if row is None}
            for name, row in zip(ids, self.copy_of, strict=True):
                if row is not None and (row not in measured or parts[name] != "train" or parts[row] != "train"):
                    raise ValueError(f"'{name}' is a copy of '{row}': a copy can only train a model, with a row of the dataset that is not a copy")
            if origin_ids is None:
                origin_ids = [row or name for name, row in zip(ids, self.copy_of, strict=True)]
        self.origin_ids = tuple(ids if origin_ids is None else origin_ids)
        self.fold_ids = tuple([None] * len(ids) if fold_ids is None else fold_ids)
        if len(self.origin_ids) != len(ids) or any(not isinstance(x, str) or not x.strip() for x in self.origin_ids):
            raise ValueError("origin_ids must contain one nonempty string per sample")
        if len(self.fold_ids) != len(ids) or any(x is not None and (not isinstance(x, str) or not x.strip()) for x in self.fold_ids):
            raise ValueError("fold_ids must contain one nonempty string or null per sample")
        folds = dict(zip(ids, self.fold_ids, strict=True))
        for name, row in zip(ids, self.copy_of or (), strict=self.copy_of is not None):
            if row is not None and folds[name] != folds[row]:
                raise ValueError(f"'{name}' is a copy of '{row}' and has another fold: write the fold of the row")
        assignments: dict[str, tuple[str, str | None]] = {}
        for origin, partition, fold in zip(self.origin_ids, self.multimodal.partitions, self.fold_ids, strict=True):
            if partition != "train" and fold is not None:
                raise ValueError("Only training samples may declare CV fold_ids")
            membership = ("train" if partition == "val" else str(partition), fold)
            if origin in assignments and assignments[origin] != membership:
                raise ValueError("An origin cannot cross partitions or folds")
            assignments[origin] = membership
        for label, unit_values in (("group", self.multimodal.groups), ("independent unit", self.multimodal.independent_unit_ids)):
            if unit_values is None:
                continue
            units: dict[Any, str | None] = {}
            for unit, partition, fold in zip(unit_values, self.multimodal.partitions, self.fold_ids, strict=True):
                if label == "group" and partition != "train":
                    continue  # A group can also have rows outside the training data, which are in no fold.
                if unit in units and units[unit] != fold:
                    raise ValueError(f"A {label} cannot cross folds")
                units[unit] = fold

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
        declarations = {"spectra": "signal_1d", "nir": "signal_1d", "image": "rgb_image",
                        "series": "series_mv", "metadata": "tabular_mixed"}
        built = {}
        for name, source in sources.items():
            if isinstance(source, (TensorSource, RaggedSeriesSource)):
                built[name] = source
                continue
            representation = (representations or {}).get(name, declarations.get(name, "tabular_numeric"))
            built[name] = TensorSource(source, sample_ids, representation_id=representation,
                                      axis_units=(axis_units or {}).get(name),
                                      axis_coordinates=(axis_coordinates or {}).get(name),
                                      feature_names=(feature_names or {}).get(name))
        if y is None and options.get("partitions") is None:
            options["partitions"] = ["predict"] * len(sample_ids)
        return cls(MultimodalDataset(built, sample_ids=sample_ids, y=y, **options),
                   origin_ids=origin_ids, fold_ids=fold_ids, copy_of=copy_of)

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return self.multimodal.sample_ids

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Dataset:
        if set(value) - {"copy_of", "numbered_rows", "parent"} != {"schema", "schema_version", "dataset", "origin_ids", "fold_ids"}:
            raise ValueError("Dataset envelope has invalid fields")
        if type(value["schema_version"]) is not int or (value["schema"], value["schema_version"]) not in (("nirs4all.dataset.v1", 1), ("nirs4all.dataset.v2", 2)):
            raise ValueError("Unsupported public dataset schema")
        if not isinstance(value["origin_ids"], list) or not isinstance(value["fold_ids"], list):
            raise ValueError("origin_ids and fold_ids must be arrays")
        if value["dataset"].get("repetitions") is not None:
            value = joined_scans(value)
        if value["schema_version"] == 1 and any(source.get("source_kind") == "ragged_series" for source in value["dataset"]["sources"]):
            raise ValueError("Ragged sources require public dataset v2")
        raw = _missing_cells(deepcopy(value["dataset"]), None, {"nonfinite": "nan"})
        if value["schema_version"] == 2 and raw["y"] is not None and raw.get("target_mask") is not None:
            dtype = str(raw["y"]["dtype"])
            text = dtype.startswith("<U")
            blank = "" if text else 0

            def masked(values, masks):
                if isinstance(masks, list):
                    if not isinstance(values, list) or len(values) != len(masks):
                        raise ValueError("Target shape differs from mask")
                    return [masked(cell, observed) for cell, observed in zip(values, masks, strict=True)]
                if type(masks) is not bool:
                    raise ValueError("Boolean target mask required")
                if not masks:
                    named = isinstance(values, str) and (text or dtype == "object")
                    if values is not None and not named and (type(values) not in (int, float, bool) or not np.isfinite(values)):
                        raise ValueError("Masked target requires null or finite numeric storage")
                    return blank
                return values
            raw["y"]["values"] = masked(raw["y"]["values"], raw["target_mask"]["values"])
        result = cls(raw, origin_ids=value["origin_ids"], fold_ids=value["fold_ids"], copy_of=value.get("copy_of"))
        if value["schema_version"] == 1 and result.multimodal.y is not None:
            _portable_storage(result.multimodal.y, "target")
        result.schema_version, result.numbered_rows, result.parent = value["schema_version"], value.get("numbered_rows") or False, value.get("parent")
        return result

    def to_dict(self) -> dict[str, Any]:
        # A missing cell of a source is null in the record.
        raw = _missing_cells(self.multimodal.to_dict(), {"nonfinite": "nan"}, None)
        for source, tensor in zip(raw["sources"], self.multimodal.sources.values(), strict=True):
            if source.get("source_kind") == "ragged_series":
                continue
            if not np.all(tensor.presence_mask):  # What an absent row holds is no measurement.
                values = np.array(tensor.values, copy=True)
                values[~tensor.presence_mask] = "" if values.dtype.kind == "U" else 0
                source["array"]["values"] = values.tolist()
            source["axis_units"] = {axis: unit for axis, unit in source["axis_units"].items() if unit is not None}
        if self.schema_version == 2 and self.multimodal.y is not None:
            target = np.array(self.multimodal.y, copy=True)
            target[~self.multimodal.target_mask] = "" if target.dtype.kind == "U" else 0
            raw["y"]["values"] = target.tolist()
        copies = {} if self.copy_of is None else {"copy_of": list(self.copy_of)}
        parent = self.parent if self._whole is None else parent_of_rows(self._whole.to_dict(), list(self.sample_ids))
        told = {name: mark for name, mark in (("numbered_rows", self.numbered_rows), ("parent", parent)) if mark}
        return {"schema": f"nirs4all.dataset.v{self.schema_version}", "schema_version": self.schema_version,
                "dataset": raw, "origin_ids": list(self.origin_ids), "fold_ids": list(self.fold_ids), **copies, **told}

    def take(self, sample_ids: Sequence[str]) -> Dataset:
        positions = {sample: i for i, sample in enumerate(self.sample_ids)}
        selected = self.multimodal.take(sample_ids)
        result = type(self)(selected, origin_ids=[self.origin_ids[positions[s]] for s in sample_ids],
                            fold_ids=[self.fold_ids[positions[s]] for s in sample_ids],
                            copy_of=None if self.copy_of is None else [self.copy_of[positions[s]] for s in sample_ids])
        result.schema_version, result.numbered_rows = self.schema_version, self.numbered_rows
        result._whole = self if self.numbered_rows else None  # A name that the user gave needs no place.
        return result

    def _without_copies(self) -> None:
        if self.copy_of is not None:
            raise ValueError("These arrays cannot tell a copy from a measured row. Take the rows that are no copies first")

    def to_dense_regression(self, source_id: str) -> dict[str, Any]:
        self._without_copies()
        return {**to_dense_regression(self.multimodal, source_id=source_id), "origin_ids": list(self.origin_ids), "fold_ids": list(self.fold_ids)}

    def to_masked_matrix_regression(self, source_id: str) -> dict[str, Any]:
        self._without_copies()
        return {**to_masked_matrix_regression(self.multimodal, source_id=source_id), "origin_ids": list(self.origin_ids), "fold_ids": list(self.fold_ids)}

    def to_matrix_regression(self, source_id: str) -> dict[str, Any]:
        self._without_copies()
        return {**to_matrix_regression(self.multimodal, source_id=source_id), "origin_ids": list(self.origin_ids), "fold_ids": list(self.fold_ids)}


def dataset(value: Any, **kwargs: Any) -> Dataset:
    """Construct or validate the public dataset using the IO contract."""
    if isinstance(value, Dataset):
        if kwargs:
            raise ValueError("Dataset options cannot override an existing Dataset")
        return value
    value = load_dataset_document(value)
    if isinstance(value, Mapping) and value.get("schema") in ("nirs4all.dataset.v1", "nirs4all.dataset.v2"):
        if kwargs:
            raise ValueError("Dataset options cannot override a dataset envelope")
        return Dataset.from_dict(value)
    if isinstance(value, Mapping) and "sample_ids" in kwargs:
        return Dataset.from_sources(value, **kwargs)
    return Dataset(value, **kwargs)
