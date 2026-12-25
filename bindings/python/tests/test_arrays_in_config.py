# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Arrays and DataFrames where a configuration names files, and the alignment that a caller chooses."""

import numpy as np
import pandas as pd
import pytest

import nirs4all_io as nio

X = np.array([[1.5, 2.5], [3.5, np.nan], [5.5, 6.5]])


def _blocks(config, **options):
    return nio.load(config, target="dataset_package", **options).to_assembled().blocks


def test_arrays_and_files_are_read_together(tmp_path):
    (tmp_path / "Xtest.csv").write_text("1000;1002\n7.5;8.5\n")
    metadata = pd.DataFrame({"site": ["a", None, "b"], "year": [2024, 2025, 2026]})
    blocks = _blocks({
        "train_x": pd.DataFrame(X, columns=[1000, 1002]), "train_y": np.array([1, 2, 3]), "train_group": metadata,
        "test_x": str(tmp_path / "Xtest.csv"), "test_y": pd.Series([4], name="0"), "global_params": {"delimiter": ";"},
    })

    train, test = blocks["train"], blocks["test"]
    np.testing.assert_array_equal(train.X[0], X)
    assert train.feature_headers == test.feature_headers == [["1000", "1002"]]
    assert np.asarray(train.y).ravel().tolist() == [1, 2, 3] and np.asarray(test.y).ravel().tolist() == [4]
    assert train.metadata["site"].tolist() == ["a", None, "b"] and train.metadata["year"].tolist() == [2024, 2025, 2026]
    assert test.X[0].tolist() == [[7.5, 8.5]]


def test_several_arrays_are_several_sources_and_a_declared_policy_wins():
    config = {"train_x": [X, X[:, :1]], "train_y": np.arange(3.0)}
    assert [x.shape for x in _blocks(config)["train"].X] == [(3, 2), (3, 1)]
    kept = _blocks({**config, "global_params": {"na_policy": "remove_sample"}})["train"]
    assert [x.tolist() for x in kept.X] == [[[1.5, 2.5], [5.5, 6.5]], [[1.5], [5.5]]]
    with pytest.raises(ValueError, match="NA|missing"):
        _blocks({**config, "global_params": {"na_policy": "abort"}})


def test_the_specification_of_a_configuration_keeps_its_arrays():
    assert nio.canonical_keys({"Xcal": X, "colour": "red"}) == {"Xcal": "train_x", "colour": None}
    spec = nio.to_spec({"Xcal": [X, "b.csv"], "Ycal": pd.Series([1, 2, 3])})
    assert spec["sources"][0]["input"] is X and spec["sources"][1]["input"] == "b.csv"
    spec["sources"][1]["input"] = X[:, :1]
    assert [x.shape for x in _blocks(spec)["train"].X] == [(3, 2), (3, 1)]


def test_an_array_with_three_dimensions_is_refused():
    with pytest.raises(ValueError, match="one or two dimensions"):
        _blocks({"train_x": np.zeros((2, 2, 2))})


class _Dataset:
    def __init__(self, name):
        self.samples, self.targets = [], []

    def add_samples(self, x, selector, headers=None, header_unit=None):
        self.samples.append((selector["partition"], x.tolist(), headers))

    def add_targets(self, y):
        self.targets.append(y.ravel().tolist())

    def set_signal_type(self, *args, **options):
        pass

    def set_task_type(self, *args, **options):
        pass


def test_the_caller_aligns_the_partitions_and_the_training_classes_come_first():
    config = {
        "train_x": pd.DataFrame([[1.0, 2.0]], columns=["a", "b"]), "train_y": pd.DataFrame({"class": ["wheat"]}),
        "test_x": pd.DataFrame([[5.0, 4.0, 3.0]], columns=["c", "b", "a"]), "test_y": pd.DataFrame({"class": ["barley"]}),
    }
    with pytest.raises(ValueError, match="layout differs"):
        nio.load(config, target="spectrodataset", spectro_dataset_cls=_Dataset)

    def align(full, order):
        headers = {part: full["blocks"][part]["feature_headers"][0] for part in order}
        return {part: [(0, [names.index(name) for name in headers["train"]])] for part, names in headers.items()}

    dataset = nio.load(config, target="spectrodataset", spectro_dataset_cls=_Dataset, align=align)
    assert dataset.samples == [("train", [[1.0, 2.0]], ["a", "b"]), ("test", [[3.0, 4.0]], ["a", "b"])]
    assert dataset.targets == [["wheat"], ["barley"]]
    # A text among the numbers of one partition is for this caller to judge.
    config |= {"train_y": pd.DataFrame({"class": [1.5]}), "test_y": pd.DataFrame({"class": ["<LOD"]})}
    dataset = nio.load(config, target="spectrodataset", spectro_dataset_cls=_Dataset, align=align)
    assert dataset.targets == [[1.5], ["<LOD"]]
