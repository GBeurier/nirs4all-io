# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Identity roles bind the exact columns emitted by the IO materializer."""

from pathlib import Path

import numpy as np
import pytest

import nirs4all_io as nio


class _IdentityConsumer:
    def __init__(self, name):
        self.calls = []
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
    assert [part for part, _ in projected.samples] == ["train", "val", "test"]
    assert projected.metadata.to_dict(orient="list") == {
        "obs": ["t-9", "v-10", "v-2", "h-1"],
        "sid": ["st", "sv", "sv", "sh"],
        "batch": ["left-t", "left-v", "left-v", "left-h"],
        "batch__lab": ["lot-t", "lot-v", "lot-v", "lot-h"],
        "scan": [1, 1, 2, 1],
    }
    np.testing.assert_array_equal(np.concatenate([x.ravel() for _, x in projected.samples]), [12, 11, 14, 13])
    np.testing.assert_array_equal(projected.targets.ravel(), [2.25, 1.25, 4.25, 3.25])


def test_metadata_without_a_declared_identity_does_not_call_the_hook(declared_sources):
    del declared_sources["sample_index"]
    projected = nio.load(declared_sources, target="spectrodataset", spectro_dataset_cls=_IdentityConsumer)
    assert not projected.calls
    assert projected.metadata["sid"].tolist() == ["st", "sv", "sv", "sh"]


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
