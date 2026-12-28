# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Convert NumPy dtype declarations and Python paths for IO."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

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
    return _native.dataset_document(str(definition), isinstance(definition, Path))
