# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Portable content and source schemas from IO."""
from __future__ import annotations

from typing import Any

from . import _native

__all__ = [
    "dataset_content_bytes", "dataset_content_record",
]


def dataset_content_record(record: Any) -> dict[str, Any]:
    """The logical values used for dataset and component identities."""
    from .public_dataset import dataset

    return _native.dataset_content_record(dataset(record).to_dict())


def dataset_content_bytes(record: Any) -> bytes:
    """The tagged bytes of the logical dataset values."""
    from .public_dataset import dataset

    return _native.dataset_content_bytes(dataset(record).to_dict())
