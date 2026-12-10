"""Scientific input mutations change owner content identity before execution."""
from copy import deepcopy

import pytest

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


@pytest.mark.parametrize("change", ["feature", "target", "sample_id", "group", "origin", "partition", "unit", "axis", "presence", "fold"])
def test_actual_scientific_input_mutations_change_content_identity(change):
    original = _record()
    changed = deepcopy(original)
    raw = changed["dataset"]
    if change == "feature":
        raw["sources"][0]["array"]["values"][0][0] += 0.25
    elif change == "target":
        raw["y"]["values"][0] += 0.25
    elif change == "sample_id":
        raw["sample_ids"][0] = "renamed"
        raw["sources"][0]["sample_ids"][0] = "renamed"
        changed["origin_ids"][0] = "renamed"
    elif change == "group":
        raw["groups"]["values"][0] = "g4"
    elif change == "origin":
        changed["origin_ids"][0] = "independent-origin"
    elif change == "partition":
        raw["partitions"]["values"][1] = "test"
    elif change == "unit":
        raw["sources"][0]["axis_units"]["wavelength"] = "um"
    elif change == "axis":
        raw["sources"][0]["axis_coordinates"]["wavelength"][1] = 902.0
    elif change == "presence":
        raw["sources"][0]["presence_mask"]["values"][0] = False
    else:
        changed["fold_ids"][0] = "fold-a"
    before, after = dataset_identity_facts(original), dataset_identity_facts(changed)
    assert before["dataset_fingerprint"] != after["dataset_fingerprint"]
    if change in {"target", "sample_id"}:
        assert before["target_fingerprint"] != after["target_fingerprint"]
    if change in {"sample_id", "group", "origin", "partition", "fold"}:
        assert before["sample_manifest_fingerprint"] != after["sample_manifest_fingerprint"]


def test_invalid_origin_and_group_alignment_is_rejected_by_io():
    record = _record()
    record["origin_ids"] = ["same", "s2", "same"]
    with pytest.raises(ValueError, match="origin"):
        dataset_identity_facts(record)
    record = _record()
    record["dataset"]["sources"][0]["sample_ids"][0] = "foreign"
    with pytest.raises(ValueError):
        dataset_identity_facts(record)


def test_component_identity_uses_whole_dataset_logical_string_normalization():
    """Object columns and wider Unicode storage represent the same task/cohort."""
    object_record = _record()
    object_record["dataset"]["task_type"] = "classification"
    object_record["dataset"]["y"] = {"dtype": "object", "shape": [3], "values": ["low", "high", "low"]}
    object_record["dataset"]["groups"]["dtype"] = "object"
    wide_record = deepcopy(object_record)
    for field in ("groups", "y", "partitions"):
        wide_record["dataset"][field]["dtype"] = "<U17"
    object_facts = dataset_identity_facts(object_record)
    wide_facts = dataset_identity_facts(wide_record)
    assert object_facts["dataset_fingerprint"] == wide_facts["dataset_fingerprint"]
    assert object_facts["target_fingerprint"] == wide_facts["target_fingerprint"]
    assert object_facts["sample_manifest_fingerprint"] == wide_facts["sample_manifest_fingerprint"]
    changed_label = deepcopy(wide_record)
    changed_label["dataset"]["y"]["values"][0] = "other"
    assert dataset_identity_facts(changed_label)["target_fingerprint"] != wide_facts["target_fingerprint"]
