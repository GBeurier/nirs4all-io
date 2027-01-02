# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""The content identity of a dataset, and the tagged JSON bytes of small records.

The identity ``nirs4all.io.dataset-content.v2`` is a SHA-256 of bytes: numbers are little-endian binary64, texts are
UTF-8 after their length. Minus zero is zero, and a missing number is one fixed NaN. The storage type of an array and
the order of the rows of a source in memory are not in it.

The tagged JSON tree serves source schemas and other small records. It encodes a number as big-endian binary64.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import struct
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from .strict_json import check_integer, decimal_float

if TYPE_CHECKING:
    from .multimodal import TensorSource
    from .public_dataset import Dataset
    from .ragged import RaggedSeriesSource

DATASET_CONTENT_PROFILE = "nirs4all.io.dataset-content.v2"
_TABLES = ("tabular_mixed", "sample_metadata", "text_raw")
_TASKS = {None: 0, "regression": 1, "classification": 2}
_PART = 1 << 20  # cells of a block that are converted at once
_NONE = b"\xff\xff\xff\xff"

_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


class ContentNotRepresentableError(ValueError):
    """The record is VALID but binary64 numbers cannot express its whole-dataset identity.

    Distinct from an invalid source (shape/cap/declaration errors): only an integer binary64 cannot hold exactly
    raises it, and a caller may then report the optional whole link as unavailable. It is never a license to
    compute an identity from a rounded stand-in.
    """


def metadata_number(value: Any) -> float:
    """Read the profile's explicit decimal numeric column, never hex or underscores.

    Text goes through the SAME checked decimal primitive as every numeric text conversion
    (``strict_json.decimal_float``): overflow and a nonzero mantissa that underflows to zero refuse, genuine zeros
    keep their sign. An integer token binary64 cannot hold exactly also refuses. Ordinary metadata / class string
    fields never reach this function: only the designated numeric column is converted.
    """
    if isinstance(value, str):
        value = value.strip(" \t\n\r\v\f")
        if not _DECIMAL.fullmatch(value):
            raise ValueError("Metadata numeric column requires finite decimal numbers")
        if re.fullmatch(r"[+-]?[0-9]+", value):
            # an integer token stays an integer until the exact-F64 gate: it is never rounded to the nearest float
            integer = check_integer(int(value))  # the shared integer domain [-2**63, 2**64 - 1]
            exact = float(integer)
            if int(exact) != integer:
                raise ValueError("Metadata numeric column integers must be exactly representable in binary64")
            return -0.0 if integer == 0 and value.startswith("-") else exact  # a true '-0' keeps its sign for the zero folding
        return decimal_float(value)  # raises NumberDomainError (a ValueError) on overflow / underflow
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Metadata numeric column requires finite decimal numbers")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Metadata numeric column requires finite decimal numbers")
    return number


def canonical_content_tree(value: Any) -> list[Any]:
    if value is None:
        return ["null"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Content numbers must be finite")
        if type(value) is int and int(number) != value:
            raise ContentNotRepresentableError("Content integers must be exactly representable in binary64")
        return ["number", struct.pack(">d", 0.0 if number == 0 else number).hex()]
    if isinstance(value, str):
        value.encode("utf-8")
        return ["string", value]
    if isinstance(value, list):
        return ["array", [canonical_content_tree(cell) for cell in value]]
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return ["object", [[key, canonical_content_tree(value[key])] for key in sorted(value)]]
    raise ValueError("Content must be a JSON value")


def canonical_content_bytes(value: Any) -> bytes:
    return json.dumps(canonical_content_tree(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _u64(number: int) -> bytes:
    return struct.pack("<Q", number)


def _text(text: str) -> bytes:
    data = text.encode("utf-8")
    return _u64(len(data)) + data


def _optional(value: bytes | None) -> bytes:
    return b"\0" if value is None else b"\1" + value


def _f64(part: np.ndarray) -> bytes:
    """The cells as little-endian binary64, with one zero and one NaN."""
    if part.dtype.kind in "iu" and part.dtype.itemsize == 8:
        for cell in part[(part > 2**53) | (part < 0) & (part < -(2**53))].tolist():
            _exact(cell)
    numbers = part.astype("<f8") + 0.0
    numbers[np.isnan(numbers)] = np.nan
    return numbers.tobytes()


def _exact(number: int) -> float:
    if int(float(number)) != number:
        raise ContentNotRepresentableError("Content integers must be exactly representable in binary64")
    return float(number)


def block_digest(rows: np.ndarray, present: np.ndarray | None = None) -> bytes:
    """The digest of numbers, row after row. The line of a row that is not ``present`` is zero."""
    width = math.prod(rows.shape[1:])
    content = hashlib.sha256(_text("nirs4all.numbers.1") + _u64(len(rows)) + _u64(width))
    step = max(1, _PART // max(1, width))
    for start in range(0, len(rows), step):
        part = rows[start:start + step]
        if present is not None and not present[start:start + step].all():
            part = part.copy()
            part[~present[start:start + step]] = 0
        content.update(_f64(part))
    return content.digest()


def _cell(value: Any) -> float | bool | str | None:
    """A cell as None, a number, true or false, or a text. NaN is None."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return _exact(value)
    if not isinstance(value, float) or math.isinf(value):
        raise ValueError("Content cells must be finite numbers, texts, booleans or null")
    return None if math.isnan(value) else value


def column_digest(cells: Iterable[Any]) -> bytes:
    """The digest of a column. Its kind comes from the cells that are not empty."""
    column = [_cell(cell) for cell in cells]
    kinds = {type(cell) for cell in column if cell is not None}
    if not kinds:
        kind, content = 0, b""
    elif kinds == {float}:
        kind, content = 1, _f64(np.array([math.nan if cell is None else cell for cell in column]))
    elif kinds == {bool}:
        kind, content = 2, bytes(255 if cell is None else int(cell) for cell in column)
    elif kinds == {str}:
        codes = {text: code for code, text in enumerate(dict.fromkeys(cell for cell in column if isinstance(cell, str)))}
        rows = (_NONE if cell is None else struct.pack("<I", codes[cell]) for cell in column)  # type: ignore[index]
        kind, content = 3, _u64(len(codes)) + b"".join(map(_text, codes)) + b"".join(rows)
    else:
        kind, content = 4, b"".join(map(_mixed, column))
    return hashlib.sha256(_text("nirs4all.column.1") + bytes([kind]) + _u64(len(column)) + content).digest()


def _mixed(cell: float | bool | str | None) -> bytes:
    if cell is None:
        return b"\0"
    if isinstance(cell, bool):
        return b"\2" + bytes([cell])
    return b"\3" + _text(cell) if isinstance(cell, str) else b"\1" + _f64(np.array([cell]))


def _series_content(source: RaggedSeriesSource, present: np.ndarray) -> bytes:
    """Offsets, points and times. A row without the source has no point."""
    lengths = np.where(present, source.lengths, 0)
    kept = np.repeat(present, source.lengths)
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype("<u8")
    times = source.time_coordinates
    return offsets.tobytes() + block_digest(source.values.values[kept]) + _optional(None if times is None else block_digest(times[kept].reshape(-1, 1)))


def source_digest(source: TensorSource | RaggedSeriesSource) -> bytes:
    """The digest of the values of a source, and of the rows that have it."""
    from .ragged import RaggedSeriesSource

    present = np.asarray(source.presence_mask)
    if isinstance(source, RaggedSeriesSource):
        kind, content = 2, _series_content(source, present)
    elif source.representation_id in _TABLES:
        cells = source.values.astype(object)
        cells[~present] = None
        kind, content = 3, _u64(cells.shape[1]) + b"".join(map(column_digest, cells.T))
    else:
        sizes = source.values.shape[1:]
        kind, content = 1, _u64(len(sizes)) + b"".join(map(_u64, sizes)) + block_digest(source.values, present)
    presence = _optional(None if present.all() else present.astype(np.uint8).tobytes())
    return hashlib.sha256(_text("nirs4all.source.1") + bytes([kind]) + presence + content).digest()


def numbers_digest(value: Dataset) -> bytes:
    """The digest of the sources and of the targets of a dataset."""
    sources = value.multimodal.sources.values()
    labels, count = value.target_cells(), len(value.multimodal.target_names)
    targets = None if labels is None else _u64(count) + b"".join(column_digest([row[target] for row in labels]) for target in range(count))
    return hashlib.sha256(_text("nirs4all.dataset-numbers.1") + _u64(len(sources)) + b"".join(map(source_digest, sources)) + _optional(targets)).digest()


def _source_header(name: str, source: TensorSource | RaggedSeriesSource) -> bytes:
    """Name, representation, axes after ``sample`` and feature names of a source."""
    from .ragged import RaggedSeriesSource

    axes = tuple(source.axes or ())[1:]
    units = source.axis_units or {}
    # The channel names of a series are its feature names, not coordinates.
    places = {} if isinstance(source, RaggedSeriesSource) else source.axis_coordinates or {}
    header = _text(name) + _text(source.representation_id) + _u64(len(axes))
    for axis in axes:
        unit = units.get(axis)
        header += _text(axis) + _optional(None if unit is None else _text(unit)) + _optional(column_digest(places[axis]) if axis in places else None)
    return header + _optional(_names(source.feature_names))


def _names(names: Iterable[str] | None) -> bytes | None:
    return None if names is None else _u64(len(tuple(names))) + b"".join(map(_text, names))


def dataset_content_bytes(record: Any) -> bytes:
    """The bytes whose SHA-256 is the identity of a dataset, or of its written form."""
    from .public_dataset import dataset

    value = dataset(record)
    cohort = value.multimodal
    columns = (
        cohort.sample_ids,
        None if value.origin_ids == cohort.sample_ids else value.origin_ids,
        cohort.partitions,
        None if all(fold is None for fold in value.fold_ids) else value.fold_ids,
        cohort.groups,
        cohort.independent_unit_ids,
        cohort.repetition_ids,
    )
    places = {sample: struct.pack("<I", row) for row, sample in enumerate(cohort.sample_ids)}
    copies = None if value.copy_of is None else b"".join(_NONE if row is None else places[row] for row in value.copy_of)
    metadata = sorted((cohort.metadata or {}).items(), key=lambda column: column[0].encode("utf-8"))
    return b"".join((
        _text("nirs4all.dataset.1"),
        numbers_digest(value),
        _text(cohort.name),
        *(_optional(None if column is None else column_digest(column)) for column in columns),
        _optional(copies),
        bytes([_TASKS[cohort.task_type]]),
        _optional(_names(cohort.target_names or None)),
        _u64(len(cohort.sources)),
        *(_source_header(name, source) for name, source in cohort.sources.items()),
        _u64(len(metadata)),
        *(_text(name) + column_digest(cells) for name, cells in metadata),
    ))


def labelled_dataset_content_bytes(value: Any) -> bytes:
    """The same bytes as :func:`dataset_content_bytes`."""
    return dataset_content_bytes(value)


def labelled_dataset_content_identity(value: Any) -> dict[str, str]:
    """The identity of a dataset with the name of its profile."""
    return {"profile": DATASET_CONTENT_PROFILE, "algorithm": "sha256", "fingerprint": hashlib.sha256(dataset_content_bytes(value)).hexdigest()}


def _flat(value: Any) -> Iterable[Any]:
    if isinstance(value, list):
        for cell in value:
            yield from _flat(cell)
    else:
        yield value


def dataset_content_record(record: Any) -> dict[str, Any]:
    """The logical record that ``producer_evidence`` hashes as tagged JSON, under its own profile name."""
    from .public_dataset import dataset

    value = dataset(record)
    raw = value.multimodal.to_dict()
    u07 = [source["name"] for source in raw["sources"]] == ["nir", "image", "series", "metadata"]
    for source in raw["sources"]:
        if "axis_units" in source:
            source["axis_units"] = {key: unit for key, unit in source["axis_units"].items() if unit is not None}
        if source["representation_id"] == "tabular_mixed":
            source["array"]["dtype"] = "object"
            if u07:
                for row in source["array"]["values"]:
                    row[0] = metadata_number(row[0])
    for field in ("partitions", "groups", "y"):
        array = raw.get(field)
        if array is not None and (re.fullmatch(r"<U[0-9]+", array["dtype"]) or array["dtype"] == "object" and all(isinstance(cell, str) for cell in _flat(array["values"]))):
            array["dtype"] = "string"
    return {"schema": "nirs4all.dataset.v1", "schema_version": 1, "dataset": raw, "origin_ids": list(value.origin_ids), "fold_ids": list(value.fold_ids)}


def canonical_source_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(dict(schema))
    descriptor = json.loads(value["identity"])
    descriptor["axis_units"] = {key: unit for key, unit in descriptor["axis_units"].items() if unit is not None}
    if value["representation_id"] == "tabular_mixed":
        value["dtype"] = descriptor["dtype"] = "object"
    value["identity"] = json.dumps(descriptor, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return value


def compatible_source_schemas(current: Mapping[str, Any], saved: Mapping[str, Any]) -> dict[str, Any]:
    if set(current) != set(saved):
        raise ValueError("Source schema names differ")
    for name in current:
        a, b = canonical_source_schema(current[name]), canonical_source_schema(saved[name])
        # Canonical content removes differences in integer/float spelling too.
        a["identity"], b["identity"] = json.loads(a["identity"]), json.loads(b["identity"])
        if canonical_content_bytes(a) != canonical_content_bytes(b):
            raise ValueError(f"Source {name} schema differs (shape, dtype, axes, units, coordinates or columns)")
    return copy.deepcopy(dict(saved))
