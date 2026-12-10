# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Verify producer identities with a masked target in the public binding."""

from copy import deepcopy

from nirs4all_io.producer_evidence import dataset_identity_facts
from nirs4all_io.public_dataset import Dataset


def _record():
    return Dataset.from_sources(
        {"nir": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]},
        sample_ids=["s1", "s2", "s3"], y=[7.0, 8.0, 9.0],
        groups=["g1", "g2", "g3"], task_type="regression",
        target_names=["protein"], partitions=["train", "train", "test"],
        axis_units={"nir": {"wavelength": "nm"}},
        axis_coordinates={"nir": {"wavelength": [900.0, 901.0]}},
    ).to_dict()


def test_mask_identity_uses_observed_targets_and_preserves_declared_partition():
    record = _record()
    record.update(schema="nirs4all.dataset.v2", schema_version=2)
    record["dataset"]["target_mask"]["values"][0] = False
    record["dataset"]["y"]["values"][0] = 0.0
    masked = dataset_identity_facts(record)
    changed_placeholder = deepcopy(record)
    changed_placeholder["dataset"]["y"]["values"][0] = 123.0
    assert dataset_identity_facts(changed_placeholder) == masked
    assert masked["dataset_fingerprint"] != dataset_identity_facts(_record())["dataset_fingerprint"]
    assert masked["partition_counts"] == {"test": 1, "train": 2}
    assert set(masked) == {
        "dataset_fingerprint", "content_profile", "target_fingerprint", "sample_manifest_fingerprint",
        "n_samples", "n_features", "task_type", "target_names", "source_ids", "partition_counts",
    }
