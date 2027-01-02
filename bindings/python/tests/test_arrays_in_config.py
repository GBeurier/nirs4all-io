# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Arrays and DataFrames where a configuration names files, and the alignment that a caller chooses."""

import warnings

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

    def add_samples(self, x, selector, wavelengths=None, unit=None):
        self.samples.append((selector["partition"], x.tolist(), wavelengths))

    def add_targets(self, y):
        self.targets.append(y.ravel().tolist())

    def set_signal_type(self, *args, **options):
        pass

    def set_task_type(self, *args, **options):
        pass


def test_a_partition_gives_the_columns_of_the_training_and_the_training_classes_come_first():
    config = {
        "train_x": pd.DataFrame([[1.0, 2.0]], columns=["a", "b"]), "train_y": pd.DataFrame({"class": ["wheat"]}),
        "test_x": pd.DataFrame([[5.0, 4.0, 3.0]], columns=["c", "b", "a"]), "test_y": pd.DataFrame({"class": ["barley"]}),
    }
    with pytest.warns(UserWarning, match="left out"):
        dataset = nio.load(config, target="spectrodataset", spectro_dataset_cls=_Dataset)
    assert dataset.samples == [("train", [[1.0, 2.0]], ["a", "b"]), ("test", [[3.0, 4.0]], ["a", "b"])]
    assert dataset.targets == [["wheat", "barley"]]
    # The dataset judges a text among the numbers of one partition.
    config |= {"train_y": pd.DataFrame({"class": [1.5]}), "test_y": pd.DataFrame({"class": ["<LOD"]}), "test_x": config["train_x"]}
    assert nio.load(config, target="spectrodataset", spectro_dataset_cls=_Dataset).targets == [[1.5, "<LOD"]]
    with pytest.raises(ValueError, match="lacks 1 band"):
        nio.load({**config, "test_x": pd.DataFrame([[1.0]], columns=["a"])}, target="spectrodataset", spectro_dataset_cls=_Dataset)


def test_a_date_of_a_table_has_the_text_of_a_record() -> None:
    days = pd.DataFrame({"day": pd.to_datetime(["2024-01-31", None]), "time": pd.to_datetime(["2024-01-31 14:30", "2024-01-31 15:00"])})
    table = _blocks({"train_x": np.eye(2), "train_m": days})["train"].metadata
    assert table["day"].tolist() == ["2024-01-31", None]
    assert table["time"].tolist() == ["2024-01-31 14:30", "2024-01-31 15:00"]


def test_arrays_without_column_names_give_no_headers():
    data = pytest.importorskip("nirs4all.data")
    x = np.arange(12.0).reshape(4, 3)
    dataset = nio.load({"train_x": x, "train_y": x[:, 0], "test_x": x, "test_y": x[:, 0]}, target="spectrodataset")
    assert isinstance(dataset, data.SpectroDataset)
    assert dataset.headers(0) is None


def test_a_declared_unit_makes_wavelengths_of_whole_numbers(tmp_path):
    pytest.importorskip("nirs4all.data")
    (tmp_path / "x.csv").write_text("0;1;2\n0.1;0.2;0.3\n0.2;0.3;0.4\n")
    (tmp_path / "y.csv").write_text("y\n1\n2\n")
    files = {"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv")}
    plain = nio.load(files, target="spectrodataset")
    assert plain.headers(0) == ["0", "1", "2"] and plain.header_unit(0) is None
    declared = nio.load({**files, "global_params": {"header_unit": "nm"}}, target="spectrodataset")
    assert declared.bands(src=0).tolist() == [0.0, 1.0, 2.0]


def test_matrices_of_the_host_are_described_and_not_copied():
    x = np.arange(6.0, dtype=np.float32).reshape(3, 2)
    rows, (kept,) = nio.load_rows(matrices=[x], rows={"targets": [[1, 2, 3]]})
    assert kept is x and rows["name"] == "array_dataset" and rows["sources"][0]["shape"] == [3, 2]
    assert nio.dataset_item(rows, [x])["dataset"]["dataset"]["name"] == "array_dataset"
    for refused, message in (({"rows": {"sources": [{}, {}]}}, "2 sources need one matrix each, got 1"), ({"input": "x.csv"}, "write `input` or `matrices`"), ({"rows": {"colour": 1}}, "colour")):
        with pytest.raises(ValueError, match=message):
            nio.load_rows(matrices=[x], **refused)


@pytest.mark.parametrize("settings, sample, joined", [
    ({"repetition": "leaf"}, "leaf", "leaf"), ({"aggregate": "leaf"}, "leaf", "leaf"), ({"repetition": "leaf", "aggregate": False}, "leaf", None),
    ({"repetition": False, "aggregate": "leaf"}, None, "leaf"), ({"repetition": "plant", "aggregate": "leaf"}, "plant", "leaf"),
])
def test_a_repetition_and_an_aggregate_complete_each_other(settings, sample, joined):
    table = {"leaf": ["a", "a", "b"], "plant": ["p", "p", "p"]}
    config = {"train_x": X[:3], "train_y": np.arange(3.0), "train_group": pd.DataFrame(table)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        files = nio.dataset_item(*nio.load_rows(config, rows=settings))
        arrays = nio.dataset_item(*nio.load_rows(matrices=[X[:3]], rows={"targets": [[0.0, 1.0, 2.0]], "metadata": table, **settings}))
    assert len(caught) == (2 if settings == {"aggregate": "leaf"} else 0)
    for item in (files, arrays):
        assert (item.get("repetition"), item.get("aggregate", {}).get("column")) == (sample, joined)


@pytest.mark.parametrize("file", [False, True])
def test_target_precision_of_arrays_and_numpy_files(tmp_path, file):
    y = np.array([0.24206192069, 0.3, 0.4], dtype=np.float32)
    config = {"X": np.eye(3), "y": y}
    if file:
        np.save(tmp_path / "y.npy", y)
        config = {"train_x": np.eye(3), "train_y": str(tmp_path / "y.npy")}
    target = nio.dataset_item(*nio.load_rows(config))["dataset"]["dataset"]["y"]
    assert target["dtype"] == "float32"
    np.testing.assert_array_equal(target["values"], y)


@pytest.mark.parametrize("test_dtype", ["float32", "float64"])
def test_target_precision_of_parquet_partitions(tmp_path, test_dtype):
    pytest.importorskip("pyarrow")
    config = {}
    for part, dtype in (("train", "float32"), ("test", test_dtype)):
        path = tmp_path / f"{part}.parquet"
        y = pd.Series([1000.00001, 1000.25], dtype=dtype)
        y.to_frame("y").to_parquet(path, index=False)
        config[f"{part}_x"] = np.eye(2)
        config[f"{part}_y"] = str(path)
    target = nio.dataset_item(*nio.load_rows(config))["dataset"]["dataset"]["y"]
    assert target["dtype"] == test_dtype
    assert target["values"][2] == float(y[0])


def test_arrays_by_name_are_a_configuration():
    x, y = X[:3], np.arange(3.0)
    whole = {"X": x, "y": y, "groups": [1, 1, 2], "sample_ids": ["a", "b", "c"], "metadata": {"site": ["A", "A", "B"]}, "task_type": "regression"}
    described = nio.describe_rows(whole)
    for rows, (read,) in (nio.load_rows(whole), nio.load_rows(**described)):
        record = nio.dataset_item(rows, [read])["dataset"]["dataset"]
        assert record["sample_ids"] == ["a", "b", "c"] and record["groups"]["values"] == ["1", "1", "2"] and record["metadata"]["site"] == ["A", "A", "B"]
        np.testing.assert_array_equal(read, x)
    # The metadata as one mapping for each row, and a missing name.
    rows, _ = nio.load_rows({"X": x, "metadata": [{"site": "A"}, {"site": "B"}, {}]})
    assert rows["metadata"]["site"] == ["A", "B", None]
    for wrong, message in (({"groups": [1, 2]}, "'groups' has 2 values for the 3 rows of X"), ({"train_y": y}, "must not mix X/y"), ({"metadata": {"groups": [1, 2, 3]}}, "two different 'groups'")):
        with pytest.raises(ValueError, match=message):
            nio.load_rows({**whole, **wrong})
    for limits in ({"max_cells": 1}, {"max_rows": 1}, {"max_columns": 1}, {"max_decoded_total_bytes": 1}, {"max_files": 1}, {"max_field_bytes": 1}):
        with pytest.raises(ValueError, match="exceed"):
            nio.load_rows(whole, limits=limits)


def test_a_signal_has_one_name_in_a_specification():
    names = ("A", "%R", "km", "log(1/t)", "log_1_r", "preprocessed")
    assert [nio.normalize_signal_type(name) for name in names] == ["absorbance", "reflectance%", "kubelka-munk", "log(1/T)", "log(1/R)", "preprocessed"]
    with pytest.raises(ValueError, match="'volts' is not valid; expected one of 'auto', 'absorbance'"):
        nio.normalize_signal_type("volts")


@pytest.mark.parametrize("form", ["tuple", "mapping", "file"])
def test_text_targets_keep_leading_zeros(form, tmp_path):
    labels = np.array(["01", "02", "01"])
    path = tmp_path / "labels.npy"
    np.save(path, labels)
    data = {"tuple": (X, labels), "mapping": {"X": X, "y": labels}, "file": {"train_x": X, "train_y": str(path)}}[form]
    rows, _ = nio.load_rows(data)
    assert rows["targets"] == [labels.tolist()]


@pytest.mark.parametrize("data", [
    X.tolist(), (X.tolist(), [1, 2, 3]), {"X": X.tolist(), "y": [1, 2, 3]},
    {"train_x": X.tolist(), "train_y": [1, 2, 3]},
])
def test_numeric_lists_are_one_matrix(data):
    rows, matrices = nio.load_rows(data)
    if not isinstance(data, list):
        assert rows["targets"] == [[1, 2, 3]]
    np.testing.assert_equal(matrices, [X])


def test_tuple_and_configuration_keep_the_same_target_precision_and_values():
    y = np.array([0.24206192069, 0.3, 0.4], dtype=np.float32)
    for data in ((X, y), {"X": X, "y": y}, {"train_x": X, "train_y": y}):
        rows, matrices = nio.load_rows(data)
        target = nio.dataset_item(rows, matrices)["dataset"]["dataset"]["y"]
        assert target["dtype"] == "float32"
        np.testing.assert_array_equal(target["values"], y)
        np.testing.assert_array_equal(matrices[0], X)


def test_array_metadata_and_settings_reach_the_package():
    config = {"X": X, "y": np.arange(3.), "metadata": {"site": ["a", "b", "c"]},
              "global_params": {"na_policy": "remove_sample"}}
    train = _blocks(config)["train"]
    assert train.metadata["site"].tolist() == ["a", "c"]
    np.testing.assert_equal(train.X[0], X[[0, 2]])


@pytest.mark.parametrize("dtype", [float, int])
def test_cell_limit_counts_all_tables_including_floats(dtype):
    config = {"train_x": X, "test_x": np.ones((1, 2), dtype=dtype)}
    with pytest.raises(ValueError, match="limit"):
        nio.load_rows(config, limits={"max_cells": 7})
    nio.load_rows(config, limits={"max_cells": 8})


@pytest.mark.parametrize("limit,size", [("max_field_bytes", 8), ("max_record_bytes", 16), ("max_decoded_file_bytes", 48)])
def test_numeric_table_limits_apply_before_copy(limit, size):
    with pytest.raises(ValueError, match="limit"):
        nio.load_rows({"train_x": X}, limits={limit: size - 1})
    nio.load_rows({"train_x": X}, limits={limit: size})


def test_shape_limit_precedes_numpy_byte_conversion(monkeypatch):
    def unexpected_copy(*args, **kwargs):
        pytest.fail("the matrix was copied before checking the size")

    monkeypatch.setattr(pd.DataFrame, "to_numpy", unexpected_copy)
    with pytest.raises(ValueError, match="limit"):
        nio.load(X, limits={"max_cells": 1})


def test_package_keeps_unnamed_array_labels_and_declared_columns():
    y = np.arange(6.0).reshape(3, 2)
    assert nio.to_dataset_package((X, y)).to_assembled().blocks["train"].y_headers == ["y0", "y1"]
    table = pd.DataFrame(y, columns=["mass", "oil"])
    assert nio.to_dataset_package((X, table)).to_assembled().blocks["train"].y_headers == ["mass", "oil"]


def test_named_arrays_give_the_same_record_as_declared_buffers():
    y = np.array([0.24, 0.3, 0.4], dtype=np.float32)
    rows = {"targets": [y.tolist()], "target_dtype": y.dtype.name}
    expected = nio.dataset_item(*nio.load_rows(matrices=[X], rows=rows))
    for data in ({"X": X, "y": y}, {"train_x": X, "train_y": y}):
        np.testing.assert_equal(nio.dataset_item(*nio.load_rows(data)), expected)


def test_the_unit_of_the_titles_of_a_frame_is_that_of_a_file(tmp_path):
    pytest.importorskip("nirs4all.data")
    first, second = (pd.DataFrame(np.arange(8.0).reshape(4, 2), columns=names) for names in ([1100, 1120], [1300, 1310]))
    y = np.arange(4.0)
    for config in (
        {"X": first, "y": y}, {"X": [first, second], "y": y}, {"train_x": first, "train_y": y}, {"train_x": [first, second], "train_y": y},
        {"X": first, "y": y, "global_params": {"na_policy": "remove_sample"}},
    ):
        dataset = nio.load(config, target="spectrodataset")
        assert [(dataset.header_unit(source), dataset.headers(source)) for source in range(dataset.n_sources)] == [(None, ["1100", "1120"]), (None, ["1300", "1310"])][:dataset.n_sources]
    first.to_csv(tmp_path / "x.csv", sep=";", index=False)
    assert nio.load({"train_x": str(tmp_path / "x.csv")}, target="spectrodataset").header_unit(0) is None
    written = first.rename(columns=lambda band: f"{band} cm-1")
    assert nio.load({"X": written, "y": y}, target="spectrodataset").header_unit(0) == "cm-1"
    declared = nio.load({"X": first, "y": y, "global_params": {"header_unit": "cm-1"}}, target="spectrodataset")
    assert declared.header_unit(0) == "cm-1"
    dated = nio.load({"X": first.to_numpy(), "y": y, "metadata": pd.DataFrame({"2024": y})}, target="spectrodataset")
    assert dated.header_unit(0) is None


def test_sources_as_lists_of_rows():
    x, z = np.arange(8.0).reshape(4, 2), np.arange(12.0).reshape(4, 3)
    for lists, arrays in (({"X": [x.tolist(), z.tolist()]}, {"X": [x, z]}), ({"train_x": [x.tolist(), z.tolist()]}, {"train_x": [x, z]})):
        found, expected = (_blocks({**config, "y" if "X" in config else "train_y": x[:, 0]})["train"].X for config in (lists, arrays))
        for one, other in zip(found, expected, strict=True):
            np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int64"])
def test_whole_targets_keep_their_type(dtype):
    y = np.arange(4, dtype=dtype)
    assert nio.to_dataset_package((np.arange(8.0).reshape(4, 2), y)).to_assembled().blocks["train"].y.dtype == dtype
