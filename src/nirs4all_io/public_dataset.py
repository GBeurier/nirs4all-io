# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Public dataset with explicit origins and fixed folds, and its written form ``nirs4all.dataset.v4``.

Null is a missing value in every numeric array of the written form, and a label that was not measured in ``y``.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from .dataset_facade import load_dataset_document, to_dense_regression
from .materialize.numeric import integers_to_f64, validate_label
from .multimodal import MultimodalDataset, TensorSource, _array_from_dict
from .ragged import RaggedSeriesSource

SCHEMA, SCHEMA_VERSION = "nirs4all.dataset.v4", 4
_EARLIER = ("nirs4all.dataset.v1", "nirs4all.dataset.v2", "nirs4all.dataset.v3")
# Notes beside the data. They are kept as they are, and are not in the content identity.
_ROW_NOTES = ("numbered_rows", "declared_columns", "parent")
_TARGET_NOTES = ("unnamed_targets", "counted_targets")

# The closed dtype vocabulary of the public record (the Rust owner's `cell_with_storage` table): no NumPy alias, endian
# spelling, float16, longdouble or other width is part of the public profile.
_PUBLIC_DTYPES = frozenset({"object", "bool", "float64", "float32", "int64", "uint64", "int32", "uint32", "int16", "uint16", "int8", "uint8"})
_PUBLIC_TEXT_DTYPE = re.compile(r"<U[0-9]+\Z")
_ARRAY = {"dtype", "shape", "values"}
_NAN = {"nonfinite": "nan"}  # how the record of a ``MultimodalDataset`` writes NaN


def _cells(values: Any) -> Iterator[Any]:
    """Each cell of nested lists, row after row."""
    if isinstance(values, list):
        for item in values:
            yield from _cells(item)
    else:
        yield values


def _map_cells(values: Any, change: Callable[[Any], Any]) -> Any:
    """The same nested lists with ``change`` applied to each cell."""
    return [_map_cells(item, change) for item in values] if isinstance(values, list) else change(values)


def _check_arrays(document: Any) -> None:
    """Refuse an array with a dtype outside the closed vocabulary or with a cell that is an object.

    It reads each array record (``dtype``, ``shape``, ``values``) of the document: sources, targets, groups, masks,
    partitions and the parts of a series.
    """
    if isinstance(document, Mapping):
        if set(document) == _ARRAY:
            dtype = document["dtype"]
            if not isinstance(dtype, str) or not (dtype in _PUBLIC_DTYPES or _PUBLIC_TEXT_DTYPE.fullmatch(dtype)):
                raise ValueError(f"Unsupported public dataset dtype {dtype!r}: the public record accepts only the closed dtype vocabulary")
            if any(isinstance(cell, Mapping) for cell in _cells(document["values"])):
                raise ValueError("Array cells must be numbers, texts, booleans or null; a missing value is null")
            return
        for item in document.values():
            _check_arrays(item)
    elif isinstance(document, list):
        for item in document:
            _check_arrays(item)


def _portable_storage(values: np.ndarray, label: str, *, missing: bool = False) -> None:
    """Refuse the values that the written form cannot hold. ``missing`` allows NaN."""
    if values.dtype.kind not in "biufUO" or (values.dtype.kind == "f" and values.dtype.itemsize > 8):
        raise ValueError(f"Public dataset has unsupported {label} dtype")
    refused = np.isinf if missing else lambda cells: ~np.isfinite(cells)
    if values.dtype.kind == "f" and refused(values).any():
        raise ValueError(f"Public dataset transport requires finite {label} values")
    if values.dtype.kind == "O":
        for cell in values.flat:
            if not isinstance(cell, (int, float, np.integer, np.floating)):
                continue
            if refused(float(cell)):
                raise ValueError(f"Public dataset transport requires finite {label} values")
            if float(cell).is_integer() and abs(float(cell)) > 2**53 - 1:
                raise ValueError("Public dataset integers must be exactly representable in JavaScript")


def _read_numbers(array: Any, label: str) -> Any:
    """The array record of a source with NaN for each null. Whole numbers with a null become ``float64``."""
    if not isinstance(array, Mapping) or set(array) != _ARRAY or np.dtype(array["dtype"]).kind not in "iuf":
        return array
    values = array["values"]
    if all(cell is not None for cell in _cells(values)):
        return array
    dtype = array["dtype"]
    if not dtype.startswith("float"):
        # The cells that are there must fit the declared type.
        _array_from_dict({**array, "values": _map_cells(values, lambda cell: 0 if cell is None else cell)}, label)
        dtype = "float64"
    return {**array, "dtype": dtype, "values": _map_cells(values, lambda cell: _NAN if cell is None else cell)}


def _read_target(y: Any, mask: Any) -> tuple[Any, Any]:
    """The array records of ``y`` and of its mask. A null label is not measured, whatever the mask."""
    if not isinstance(y, Mapping) or set(y) != _ARRAY:
        return y, mask
    values = y["values"]
    measured = _map_cells(values, lambda cell: cell is not None)
    if mask is None:
        mask = {"dtype": "bool", "shape": y["shape"], "values": measured}
    elif isinstance(mask, Mapping) and any(
        declared is True and not known for declared, known in zip(_cells(mask.get("values")), _cells(measured), strict=False)
    ):
        raise ValueError("target_mask marks a missing or non-finite label as observed (True)")
    empty = {"b": False, "U": "", "O": None}.get(np.dtype(y["dtype"]).kind, 0)
    return {**y, "values": _map_cells(values, lambda cell: empty if cell is None else cell)}, mask


def _read_cohort(raw: Any) -> MultimodalDataset:
    """Read the ``dataset`` object of a record. ``MultimodalDataset`` checks its fields, shapes and names."""
    if not isinstance(raw, Mapping):
        raise ValueError("multimodal dataset must be an object")
    if {"schema", "schema_version"} & set(raw):
        raise ValueError("multimodal dataset fields mismatch: the schema is written once, beside the dataset")
    _check_arrays(raw)
    record = {key: value for key, value in raw.items() if key not in _TARGET_NOTES}
    if isinstance(raw.get("sources"), list):
        record["sources"] = [
            {key: _read_numbers(value, f"source {source.get('name')!r}") if key == "array" else value for key, value in source.items() if key != "counted"}
            if isinstance(source, Mapping) else source
            for source in raw["sources"]
        ]
    if "y" in raw:
        record["y"], record["target_mask"] = _read_target(raw["y"], raw.get("target_mask"))
    return MultimodalDataset.from_dict({"schema": "nirs4all.multimodal-dataset", "schema_version": 1, **record})


def _measured(y: Any) -> np.ndarray:
    """True for each label of a host array that is neither None nor NaN."""
    cells = np.asarray(y, dtype=object)
    return np.array([cell is not None and cell == cell for cell in cells.flat], dtype=bool).reshape(cells.shape)


class Dataset:
    """IO-owned raw cohort; origins and folds are supplied, never generated.

    Repeated origin IDs cannot cross partitions, except ``train`` and ``val``, or folds. A fold label may be
    null for a row outside CV. Origins default to the explicit sample IDs, and the origin of a copy to the row
    that it copies. ``copy_of`` holds, for each row, the ID of the measured row that it copies, or null.
    """

    multimodal: MultimodalDataset
    origin_ids: tuple[str, ...]
    fold_ids: tuple[str | None, ...]
    copy_of: tuple[str | None, ...] | None
    notes: dict[str, Any]

    def __init__(self, definition: Any, *, origin_ids: Sequence[str] | None = None,
                 fold_ids: Sequence[str | None] | None = None, copy_of: Sequence[str | None] | None = None) -> None:
        definition = load_dataset_document(definition)
        if isinstance(definition, Mapping):
            if origin_ids is not None or fold_ids is not None or copy_of is not None:
                raise ValueError("Dataset options cannot override an envelope")
            self.__dict__.update(type(self).from_dict(definition).__dict__)
            return
        self.multimodal, self.notes = definition, {}
        for source in self.multimodal.sources.values():
            if isinstance(source, RaggedSeriesSource):
                _portable_storage(source.values.values, "source", missing=True)
                continue
            _portable_storage(source.values, "source", missing=True)
            for coordinates in (source.axis_coordinates or {}).values():
                for coordinate in coordinates:
                    if isinstance(coordinate, (int, float, np.integer, np.floating)) and float(coordinate).is_integer() and abs(float(coordinate)) > 2**53 - 1:
                        raise ValueError("Public axis coordinates must be exactly representable in JavaScript")
        y, groups = self.multimodal.y, self.multimodal.groups
        if y is not None:
            _portable_storage(y, "target", missing=True)
            if self.multimodal.task_type == "classification" and y.dtype == np.int64:
                for label in y.flat:
                    validate_label(int(label), "float64")
        if groups is not None:
            _portable_storage(groups, "group")
            if groups.dtype.kind in "iu":
                integers_to_f64(groups)  # an integer group F64 cannot hold (e.g. 2**53 + 1) refuses; exact 2**54 stays valid
        ids = self.multimodal.sample_ids
        if copy_of is not None and len(copy_of) != len(ids):
            raise ValueError("copy_of needs one sample ID or null for each sample")
        self.copy_of = None if copy_of is None or all(row is None for row in copy_of) else tuple(copy_of)
        if origin_ids is None:
            origin_ids = ids if self.copy_of is None else [copied or own for copied, own in zip(self.copy_of, ids, strict=True)]
        self.origin_ids = tuple(origin_ids)
        self.fold_ids = tuple([None] * len(ids) if fold_ids is None else fold_ids)
        if len(self.origin_ids) != len(ids) or any(not isinstance(x, str) or not x.strip() for x in self.origin_ids):
            raise ValueError("origin_ids must contain one nonempty string per sample")
        if len(self.fold_ids) != len(ids) or any(x is not None and (not isinstance(x, str) or not x.strip()) for x in self.fold_ids):
            raise ValueError("fold_ids must contain one nonempty string or null per sample")
        self._check_copies()
        assignments: dict[str, tuple[str, str | None]] = {}
        for origin, partition, fold in zip(self.origin_ids, self.multimodal.partitions, self.fold_ids, strict=True):
            if partition != "train" and fold is not None:
                raise ValueError("Only training samples may declare CV fold_ids")
            membership = ("train" if partition == "val" else str(partition), fold)
            if origin in assignments and assignments[origin] != membership:
                raise ValueError("An origin cannot cross partitions or folds")
            assignments[origin] = membership
        for label, unit_values in (("group", groups), ("independent unit", self.multimodal.independent_unit_ids)):
            if unit_values is None:
                continue
            units: dict[Any, str | None] = {}
            for unit, partition, fold in zip(unit_values, self.multimodal.partitions, self.fold_ids, strict=True):
                if label == "group" and partition != "train":
                    continue  # A group can also have rows outside the training data, which are in no fold.
                if unit in units and units[unit] != fold:
                    raise ValueError(f"A {label} cannot cross folds")
                units[unit] = fold

    def _check_copies(self) -> None:
        """A copy trains with the measured row that it copies, and has its origin, its fold and its target."""
        if self.copy_of is None:
            return
        ids, partitions = self.multimodal.sample_ids, self.multimodal.partitions
        places = {sample: row for row, sample in enumerate(ids)}
        labels = self.target_cells()
        for row, copied in enumerate(self.copy_of):
            if copied is None:
                continue
            if not isinstance(copied, str):
                raise ValueError("copy_of needs sample IDs or null")
            copy = f"`{ids[row]}` is a copy of `{copied}`"
            if copied not in places:
                raise ValueError(f"{copy}, which is not a sample of the dataset: a copy can only train a model with a measured row")
            place = places[copied]
            if self.copy_of[place] is not None:
                raise ValueError(f"{copy}, which is a copy too: a copy can only train a model with the row that was measured")
            for other in (row, place):
                if partitions[other] != "train":
                    raise ValueError(f"{copy}, and a copy can only train a model: `{ids[other]}` is in the partition `{partitions[other]}`")
            if self.origin_ids[row] != self.origin_ids[place]:
                raise ValueError(f"{copy} and has another origin")
            if self.fold_ids[row] != self.fold_ids[place]:
                raise ValueError(f"{copy} and has another fold: write the fold of the row")
            if labels is not None and labels[row] != labels[place]:
                raise ValueError(f"{copy} and has another target")

    def target_cells(self) -> list[list[Any]] | None:
        """The labels of each row, one for each target, with None for a label that was not measured."""
        y, mask = self.multimodal.y, self.multimodal.target_mask
        if y is None or mask is None:
            return None
        cells = y.astype(object)
        cells[~mask] = None
        return cells.reshape(len(cells), len(self.multimodal.target_names)).tolist()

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
        and RaggedSeriesSource objects retain their own row IDs, axes, units and
        presence mask. NaN is a missing value, and a label that was not measured.
        """
        declarations = {"spectra": "signal_1d", "nir": "signal_1d", "image": "rgb_image",
                        "series": "series_mv", "metadata": "tabular_mixed"}
        built: dict[str, TensorSource | RaggedSeriesSource] = {}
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
        if y is not None and options.get("target_mask") is None:
            options["target_mask"] = _measured(y)
        return cls(MultimodalDataset(built, sample_ids=sample_ids, y=y, **options),
                   origin_ids=origin_ids, fold_ids=fold_ids, copy_of=copy_of)

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return self.multimodal.sample_ids

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Dataset:
        """Read the written form ``nirs4all.dataset.v4``."""
        if value.get("schema") in _EARLIER:
            raise ValueError("This dataset was written by an earlier version of nirs4all: load the data again")
        if value.get("schema") != SCHEMA or type(value.get("schema_version")) is not int or value["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported public dataset schema")
        required = {"schema", "schema_version", "dataset", "origin_ids", "fold_ids"}
        if not required <= set(value) <= required | {"copy_of", *_ROW_NOTES}:
            raise ValueError("Dataset envelope has invalid fields")
        if not isinstance(value["origin_ids"], list) or not isinstance(value["fold_ids"], list):
            raise ValueError("origin_ids and fold_ids must be arrays")
        if not isinstance(value.get("copy_of"), (list, type(None))):
            raise ValueError("copy_of needs one sample ID or null for each sample")
        raw = value["dataset"]
        built = cls(_read_cohort(raw), origin_ids=value["origin_ids"], fold_ids=value["fold_ids"], copy_of=value.get("copy_of"))
        built.notes = {
            **{key: value[key] for key in _ROW_NOTES if key in value},
            **{key: raw[key] for key in _TARGET_NOTES if key in raw},
            "counted": {source["name"]: source["counted"] for source in raw["sources"] if "counted" in source},
        }
        return built

    def to_dict(self) -> dict[str, Any]:
        """Write the form ``nirs4all.dataset.v4``, with null for each value that is missing."""
        raw = self.multimodal.to_dict()
        for key in ("schema", "schema_version", "target_mask"):
            del raw[key]
        counted = self.notes.get("counted", {})
        for source in raw["sources"]:
            if "axis_units" in source:
                source["axis_units"] = {axis: unit for axis, unit in source["axis_units"].items() if unit is not None}
            source["array"]["values"] = _map_cells(source["array"]["values"], lambda cell: None if cell == _NAN else cell)
            if source["name"] in counted:
                source["counted"] = counted[source["name"]]
        labels = self.target_cells()
        if labels is not None:
            raw["y"]["values"] = labels if len(raw["y"]["shape"]) == 2 else [row[0] for row in labels]
        raw.update({key: self.notes[key] for key in _TARGET_NOTES if key in self.notes})
        return {"schema": SCHEMA, "schema_version": SCHEMA_VERSION,
                "dataset": raw, "origin_ids": list(self.origin_ids), "fold_ids": list(self.fold_ids),
                **({} if self.copy_of is None else {"copy_of": list(self.copy_of)}),
                **{key: self.notes[key] for key in _ROW_NOTES if key in self.notes}}

    def take(self, sample_ids: Sequence[str]) -> Dataset:
        """The rows with these IDs, in this order."""
        selected = self.multimodal.take(sample_ids)
        places = {sample: i for i, sample in enumerate(self.sample_ids)}
        rows = [places[sample] for sample in selected.sample_ids]
        taken = type(self)(selected, origin_ids=[self.origin_ids[row] for row in rows], fold_ids=[self.fold_ids[row] for row in rows],
                           copy_of=None if self.copy_of is None else [self.copy_of[row] for row in rows])
        taken.notes = dict(self.notes)
        if isinstance(self.notes.get("numbered_rows"), list):
            taken.notes["numbered_rows"] = [name for name in self.notes["numbered_rows"] if name in selected.sample_ids]
        if "parent" in self.notes:
            taken.notes["parent"] = {**self.notes["parent"], "rows": [self.notes["parent"]["rows"][row] for row in rows]}
        return taken

    def to_dense_regression(self, source_id: str) -> dict[str, Any]:
        return {**to_dense_regression(self.multimodal, source_id=source_id), "origin_ids": list(self.origin_ids), "fold_ids": list(self.fold_ids)}


def dataset(value: Any, **kwargs: Any) -> Dataset:
    """Construct or validate the public dataset using the IO contract."""
    if isinstance(value, Dataset):
        if kwargs:
            raise ValueError("Dataset options cannot override an existing Dataset")
        return value
    value = load_dataset_document(value)
    if isinstance(value, Mapping) and isinstance(value.get("schema"), str) and kwargs:
        raise ValueError("Dataset options cannot override a dataset envelope")
    if isinstance(value, Mapping) and "sample_ids" in kwargs:
        return Dataset.from_sources(value, **kwargs)
    return Dataset(value, **kwargs)
