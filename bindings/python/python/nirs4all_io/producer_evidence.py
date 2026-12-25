# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Value-free identities of a validated public dataset at a host fit boundary.

The content hash uses the existing tagged dataset-content profile. Component
hashes use that same tagged encoding, with explicit namespaces. They are not
the IR schema/plan/relation hashes and cannot replace any of those identities.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

from .public_content import canonical_content_bytes, dataset_content_record

CONTENT_PROFILE = "nirs4all.io.dataset-content.v1"


def dataset_identity_facts(value: Any) -> dict[str, Any]:
    """Return content-derived identities without raw features or targets.

    Call once while the actual input is available, before executing a fit.
    Masks, units, axes, origins, groups, repetitions and declared partitions
    remain part of the content identity. Missing target values use IO's existing
    canonical masked storage; observed values are never imputed here.
    """
    record = dataset_content_record(value)
    raw = record["dataset"]
    target = {
        "namespace": "nirs4all.io.target-content.v1",
        "sample_ids": raw["sample_ids"],
        "target_names": raw["target_names"],
        "task_type": raw["task_type"],
        "y": raw["y"],
        "target_mask": raw["target_mask"],
    }
    manifest = {
        "namespace": "nirs4all.io.sample-manifest.v1",
        **{name: raw.get(name) for name in (
            "sample_ids", "groups", "partitions", "independent_unit_ids", "repetition_ids",
        )},
        **({"metadata": raw["metadata"]} if "metadata" in raw else {}),
        "origin_ids": record["origin_ids"],
        "fold_ids": record["fold_ids"],
    }
    widths = [source["array"]["shape"][1:] for source in raw["sources"]]
    # A scalar feature count is meaningful only for fixed dense matrices.
    n_features = sum(shape[0] for shape in widths) if all(len(shape) == 1 for shape in widths) and all(
        source.get("source_kind") != "ragged_series" for source in raw["sources"]
    ) else None
    return {
        "dataset_fingerprint": hashlib.sha256(canonical_content_bytes(record)).hexdigest(),
        "content_profile": CONTENT_PROFILE,
        "target_fingerprint": hashlib.sha256(canonical_content_bytes(target)).hexdigest(),
        "sample_manifest_fingerprint": hashlib.sha256(canonical_content_bytes(manifest)).hexdigest(),
        "n_samples": len(raw["sample_ids"]),
        "n_features": n_features,
        "task_type": raw["task_type"],
        "target_names": list(raw["target_names"]),
        "source_ids": [source["name"] for source in raw["sources"]],
        "partition_counts": dict(sorted(Counter(raw["partitions"]["values"]).items())),
    }
