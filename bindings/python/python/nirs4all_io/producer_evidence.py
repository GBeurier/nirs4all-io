# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Value-free identities of a validated public dataset at a host fit boundary.

The content hash uses the existing tagged dataset-content profile. Component
hashes use that same tagged encoding, with explicit namespaces. They are not
the IR schema/plan/relation hashes and cannot replace any of those identities.
"""
from __future__ import annotations

from typing import Any

from . import _native
from .public_dataset import dataset

CONTENT_PROFILE = _native.CONTENT_PROFILE


def dataset_identity_facts(value: Any) -> dict[str, Any]:
    """Return content-derived identities without raw features or targets."""
    return _native.dataset_identity_facts(dataset(value).to_dict())
