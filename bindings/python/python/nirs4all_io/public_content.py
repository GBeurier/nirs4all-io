# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Portable content and source schemas from IO."""
from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

from . import _native
from ._native import compatible_source_schemas, metadata_number

__all__ = [
    "canonical_content_bytes", "canonical_content_tree", "canonical_source_schema", "compatible_source_schemas",
    "dataset_content_bytes", "dataset_content_record", "metadata_number",
]


def _json_copy(value: Any, label: str) -> Any:
    """Validate JSON without silently stringifying keys or non-finite floats."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and isfinite(value):
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError(f"{label} must have string JSON keys")
        return {key: _json_copy(item, label) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_copy(item, label) for item in value]
    raise ValueError(f"{label} must contain only finite JSON values")


def canonical_source_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return IO's portable schema for the supplied mapping."""
    return _native.canonical_source_schema(dict(schema))


def canonical_content_tree(value: Any) -> list[Any]:
    """Pass strict JSON so Python infinities and NaNs cannot become null."""
    return _native.canonical_content_tree(_json_copy(value, "Content"))


def canonical_content_bytes(value: Any) -> bytes:
    """The portable bytes of a JSON value."""
    return _native.canonical_content_bytes(_json_copy(value, "Content"))


def dataset_content_record(record: Any) -> dict[str, Any]:
    """The logical values used for dataset and component identities."""
    from .public_dataset import dataset

    return _native.dataset_content_record(dataset(record).to_dict())


def dataset_content_bytes(record: Any) -> bytes:
    """The tagged bytes of the logical dataset values."""
    from .public_dataset import dataset

    return _native.dataset_content_bytes(dataset(record).to_dict())
