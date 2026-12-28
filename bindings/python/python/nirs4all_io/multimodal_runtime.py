# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""IO-to-DAG-ML-Data bridge for a current, target-free raw multimodal cohort."""
from __future__ import annotations

from typing import Any

from . import _native
from .public_dataset import dataset


def multimodal_runtime_input(value: Any) -> dict[str, Any]:
    """Build independently identified raw values and native data relations.

    DAG-ML-Data validates descriptors and derives relation fingerprints. This
    adapter never receives a trained graph, artifact, request or trust manifest.
    Explicit input origins are metadata; they do not declare augmentation.
    Declared replay group IDs must be nonempty strings, as native identities,
    without host-specific numeric formatting. Generic IO groups may be numeric.
    """
    import dag_ml_data

    ds = dataset(value)
    cohort = ds.multimodal
    raw = _native.multimodal_runtime_input(ds.to_dict())
    source_ids = raw["source_ids"]
    records = raw.pop("coordinator_relations")["records"]
    replay = _native.replay_plan({
        "name": cohort.name, "sample_ids": cohort.sample_ids,
        "source_ids": source_ids, "descriptors": cohort.descriptors(),
    })
    rows = [{
        "observation_id": row["observation_id"], "sample_id": row["sample_id"],
        "source_id": row["source_id"], "target_id": row["target_id"], "group_id": row["group_id"],
        "origin_id": row["origin_sample_id"], "repetition_id": row["rep_id"],
        "augmented": row["is_augmented"], "excluded": False, "metadata": row["metadata"],
    } for row in records]
    envelope = dag_ml_data.build_coordinator_data_plan_envelope(replay["schema"], replay["plan"], {"rows": rows}).to_dict()
    by_id = {row["observation_id"]: row["metadata"] for row in records}
    for record in envelope["coordinator_relations"]["records"]:
        record["metadata"] = by_id[record["observation_id"]]
    return {**raw, "data_envelope": envelope}
