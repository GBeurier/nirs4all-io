# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Identity roles bind the exact columns emitted by the IO materializer."""

import warnings
from pathlib import Path

import numpy as np
import pytest

import nirs4all_io as nio


class _Consumer:
    def __init__(self, name):
        self.samples = []
        self.metadata = None
        self.targets = None

    def add_samples(self, values, indexes, **kwargs):
        self.samples.append((indexes["partition"], values))

    def add_targets(self, targets):
        self.targets = targets if getattr(self, "targets", None) is None else np.concatenate([self.targets, targets])

    def add_metadata(self, metadata):
        self.metadata = metadata

    def set_task_type(self, *args, **kwargs):
        pass


class _IdentityConsumer(_Consumer):
    def __init__(self, name):
        super().__init__(name)
        self.calls = []

    def set_identity_columns(self, **columns):
        assert self.metadata is not None
        assert set(columns.values()) <= set(self.metadata)
        self.calls.append(columns)


@pytest.fixture
def declared_sources(tmp_path):
    spectra = tmp_path / "spectra.csv"
    spectra.write_text(
        "x;y;obs;sid;batch\n"
        "11;1.25;v-10;sv;left-v\n12;2.25;t-9;st;left-t\n"
        "13;3.25;h-1;sh;left-h\n14;4.25;v-2;sv;left-v\n",
        encoding="utf-8",
    )
    lab = tmp_path / "lab.csv"
    lab.write_text(
        "obs;batch;scan\nv-2;lot-v;2\nh-1;lot-h;1\nt-9;lot-t;1\nv-10;lot-v;1\n",
        encoding="utf-8",
    )
    return {
        "task_type": "regression",
        "sources": [
            {
                "id": "spectra", "role": "mixed", "input": str(spectra), "key": "obs",
                "columns": [
                    {"role": "features", "select": ["x"]},
                    {"role": "targets", "select": ["y"]},
                    {"role": "metadata", "select": ["obs", "sid", "batch"]},
                ],
            },
            {
                "id": "lab", "role": "metadata", "input": str(lab), "key": "obs",
                "join": {"to": "spectra", "on": "obs", "how": "1:1"},
            },
        ],
        "sample_index": {"by": "id", "key": "sid", "observation_id": "obs", "group_id": "batch__lab", "repetition_id": "scan"},
        "partitions": {"by": "index", "train": [1], "test": [2], "val": [0, 3]},
    }


def test_identity_hook_retains_roles_join_names_and_partition_order(declared_sources):
    package = nio.load(declared_sources, target="dataset_package")
    expected = {"sample_id": "sid", "observation_id": "obs", "group_id": "batch__lab", "repetition_id": "scan"}
    assert {role: package.identity[role] for role in expected} == expected

    projected = nio.load(package, target="spectrodataset", spectro_dataset_cls=_IdentityConsumer)

    assert projected.calls == [expected]
    assert [part for part, _ in projected.samples] == ["train", "test", "val"]
    assert projected.metadata.to_dict(orient="list") == {
        "obs": ["t-9", "h-1", "v-10", "v-2"],
        "sid": ["st", "sh", "sv", "sv"],
        "batch": ["left-t", "left-h", "left-v", "left-v"],
        "batch__lab": ["lot-t", "lot-h", "lot-v", "lot-v"],
        "scan": [1, 1, 1, 2],
    }
    np.testing.assert_array_equal(np.concatenate([x.ravel() for _, x in projected.samples]), [12, 13, 11, 14])
    np.testing.assert_array_equal(projected.targets.ravel(), [2.25, 3.25, 1.25, 4.25])


class _NonCallableIdentityConsumer(_Consumer):
    set_identity_columns = False


@pytest.mark.parametrize("required_role", ["group_id", "observation_id"])
@pytest.mark.parametrize("consumer", [_Consumer, _NonCallableIdentityConsumer])
def test_older_consumer_refuses_unbound_grouping_constraints(declared_sources, required_role, consumer):
    identity = {"by": "id", "key": "sid"}
    if required_role == "group_id":
        identity.update(key="obs", observation_id="obs", group_id="batch__lab")
    else:
        identity["observation_id"] = "obs"
    declared_sources["sample_index"] = identity

    package = nio.load(declared_sources, target="dataset_package")
    assert package.identity[required_role] == identity[required_role]
    with pytest.raises(ValueError, match="callable set_identity_columns"):
        nio.load(package, target="spectrodataset", spectro_dataset_cls=consumer)


@pytest.mark.parametrize("same_observation_column", [False, True])
def test_older_consumer_warns_once_and_preserves_unique_sample_metadata(declared_sources, same_observation_column):
    identity = {"by": "id", "key": "obs"}
    if same_observation_column:
        identity["observation_id"] = "obs"
    declared_sources["sample_index"] = identity
    with pytest.warns(RuntimeWarning, match="does not support set_identity_columns") as warnings_seen:
        projected = nio.load(declared_sources, target="spectrodataset", spectro_dataset_cls=_Consumer)
    assert len(warnings_seen) == 1
    assert projected.metadata["sid"].tolist() == ["st", "sh", "sv", "sv"]
    assert projected.metadata["obs"].tolist() == ["t-9", "h-1", "v-10", "v-2"]


@pytest.mark.parametrize("consumer", [_Consumer, _IdentityConsumer])
def test_unqualified_metadata_does_not_call_or_warn_about_identity(declared_sources, consumer):
    del declared_sources["sample_index"]
    with warnings.catch_warnings(record=True) as seen:
        projected = nio.load(declared_sources, target="spectrodataset", spectro_dataset_cls=consumer)
    assert not any("set_identity_columns" in str(item.message) for item in seen)
    assert not getattr(projected, "calls", [])
    assert projected.metadata["sid"].tolist() == ["st", "sh", "sv", "sv"]


def test_duplicate_projected_column_is_refused_before_the_setter(declared_sources):
    primary = declared_sources["sources"][0]
    spectra = Path(primary["input"])
    lines = spectra.read_text(encoding="utf-8").splitlines()
    spectra.write_text("\n".join([lines[0] + ";batch__lab", *(line + ";ambiguous" for line in lines[1:])]) + "\n", encoding="utf-8")
    primary["columns"][-1]["select"].append("batch__lab")

    with pytest.raises(ValueError, match="duplicate output column 'batch__lab'"):
        nio.load(declared_sources, target="spectrodataset", spectro_dataset_cls=_IdentityConsumer)


def test_the_consumer_receives_the_source_ids_in_the_order_of_its_blocks(tmp_path):
    sources = []
    for name, value in (("nir", 1), ("snp", 2)):
        path = tmp_path / f"{name}.csv"
        path.write_text(f"id;{name}1;{name}2\nb;{value};3\na;{value};4\n", encoding="utf-8")
        columns = [{"role": "features", "select": [f"{name}1", f"{name}2"]}]
        sources.append({"id": name, "role": "features", "input": str(path), "key": "id", "columns": columns})

    projected = nio.load({"sources": sources, "sample_index": {"by": "id", "key": "id"}}, target="spectrodataset", spectro_dataset_cls=_IdentityConsumer)

    assert projected.source_ids == ["nir", "snp"]
    assert [block[0, 0] for block in projected.samples[0][1]] == [1, 2]
