# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Small user-facing projections of IO's versioned multimodal dataset record.

These functions assemble and validate raw sources only. Learned encoders,
prediction and archive verification belong to Methods, DAG-ML and Core.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import _native
from .multimodal import MultimodalDataset


def _float_width(dtype: Any) -> int | None:
    """Resolve only NumPy float dtype metadata, without converting any cells."""
    try:
        declared = np.dtype(dtype)
    except (TypeError, ValueError):
        return None
    return declared.itemsize * 8 if declared.kind == "f" and declared.itemsize in (4, 8) else None


def _declared_float_cells(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """Copy nested lists, delegating declared finite numeric cells to the owner."""
    width = _float_width(record.get("dtype"))
    if width is None or not isinstance(record.get("values"), list):
        return record

    dtype = f"float{width}"

    def walk(cell: Any) -> Any:
        if isinstance(cell, list):
            return [walk(item) for item in cell]
        if type(cell) is int or (type(cell) is float and isfinite(cell)):
            return _native.declared_float_cell(cell, dtype)
        return cell

    return {**record, "values": walk(record["values"])}


def load_dataset_document(definition: Any) -> Any:
    """Read IO JSON/YAML input without discarding its outer public envelope."""
    if isinstance(definition, (Mapping, MultimodalDataset)):
        return definition
    if not isinstance(definition, (str, Path)):
        raise TypeError("dataset definition must be a MultimodalDataset, mapping, JSON/YAML text or path")
    source = str(definition)
    path = Path(source)
    is_path = isinstance(definition, Path)
    if not is_path and len(source) < 4096 and "\n" not in source and not source.lstrip().startswith(("{", "[")):
        try:
            is_path = path.is_file()
        except OSError:
            is_path = False
    if is_path:
        text = path.read_text(encoding="utf-8")
    else:
        text = source
    try:
        document = json.loads(text) if text.lstrip().startswith(("{", "[")) else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as error:
        raise ValueError("dataset definition must contain valid JSON or safe YAML") from error
    if not isinstance(document, Mapping):
        raise ValueError("dataset definition must contain an object")
    return document


def load_multimodal_definition(definition: Mapping[str, Any] | str | Path | MultimodalDataset) -> MultimodalDataset:
    """Load the same closed IO dataset declaration from a dict, JSON or YAML.

    A path is read as UTF-8; text is parsed directly. YAML uses ``safe_load``.
    The existing ``MultimodalDataset`` constructor owns all shape, identity and
    alignment checks. It never reads an original training workspace.
    """
    document = load_dataset_document(definition)
    if isinstance(document, MultimodalDataset):
        return document
    return MultimodalDataset.from_dict(document)


def to_dense_regression(
    definition: Mapping[str, Any] | str | Path | MultimodalDataset,
    *, source_id: str,
) -> dict[str, Any]:
    """Project one explicitly chosen numeric matrix for a dense workflow.

    A multimodal cohort is never silently flattened or fused. The workflow
    receives exactly ``X``, ``y`` and aligned ``sample_ids``.
    """
    return _native.matrix_arrays(_record(definition), source_id, True, False)


def _record(definition: Any) -> dict[str, Any]:
    from .public_dataset import Dataset

    return Dataset(load_multimodal_definition(definition)).to_dict()


def to_matrix_regression(definition: Mapping[str, Any] | str | Path | MultimodalDataset, *, source_id: str) -> dict[str, Any]:
    """Project complete numeric targets without silently discarding masks."""
    return _native.matrix_arrays(_record(definition), source_id, False, False)


def to_masked_matrix_regression(definition: Mapping[str, Any] | str | Path | MultimodalDataset, *, source_id: str) -> dict[str, Any]:
    """Project explicit observed masks and zero storage for missing targets."""
    return _native.matrix_arrays(_record(definition), source_id, False, True)


def to_u07_raw_sources(definition: Mapping[str, Any] | str | Path | MultimodalDataset) -> dict[str, Any]:
    """Return the raw four-source replay input and its source schemas."""
    return _native.u07_sources(_record(definition))
