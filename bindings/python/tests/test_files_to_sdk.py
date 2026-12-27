# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""What files and arrays become in the ``SpectroDataset`` of the SDK."""
import numpy as np
import pytest

import nirs4all_io as nio


@pytest.fixture
def load(tmp_path):
    """Write files, and load a configuration that names them."""
    data = pytest.importorskip("nirs4all.data", reason="The SDK is not installed")

    def read(files, config):
        for name, text in files.items():
            (tmp_path / name).write_text(text, encoding="utf-8")
        options = {"delimiter": ",", "na_policy": "ignore"}
        dataset = nio.load({"params" if "sources" in config else "global_params": options, **config}, target="spectrodataset", base_dir=tmp_path)
        assert isinstance(dataset, data.SpectroDataset)
        return dataset

    return read


def _targets(dataset, partition):
    return [np.asarray(dataset.y({"partition": partition, "y": view})).ravel().tolist() for view in ("raw", "numeric")]


@pytest.mark.parametrize("test, raw, numbers", [("1\n2\n", [1, 2], [0, 2]), ("NA\nNA\n", [None, None], [np.nan, np.nan])])
def test_a_class_is_the_same_as_a_number_and_as_a_text(load, test, raw, numbers):
    """The training file has a text, so its 1 is a text. The test file has numbers only, or nothing."""
    files = {"x.csv": "a\n1.5\n2.5\n", "train.csv": "class\nred\n1\n", "test.csv": "class\n" + test}
    dataset = load(files, {"train_x": "x.csv", "train_y": "train.csv", "test_x": "x.csv", "test_y": "test.csv"})
    assert _targets(dataset, "train") == [["red", "1"], [1, 0]]
    assert _targets(dataset, "test")[0] == raw
    np.testing.assert_array_equal(_targets(dataset, "test")[1], numbers)


def test_labels_keep_every_character(load):
    labels = ["a", "a ", "\ta", "\u00a0a", "\u00e9", "e\u0301"]
    dataset = load({"x.csv": "a\n" + "1.5\n" * 6, "y.csv": "class\n" + "\n".join(labels) + "\n"}, {"train_x": "x.csv", "train_y": "y.csv"})
    raw, numbers = _targets(dataset, "train")
    assert raw == labels and sorted(numbers) == [0, 1, 2, 3, 4, 5]


def test_class_numbers_above_the_integers_of_float32_stay_apart():
    pytest.importorskip("nirs4all.data", reason="The SDK is not installed")
    dataset = nio.load((np.ones((3, 1)), [16777217, 16777218, 16777217]), target="spectrodataset")
    assert _targets(dataset, "train") == [[16777217, 16777218, 16777217], [0, 1, 0]]


def test_the_files_of_a_list_are_paired_by_their_places(load):
    files = {"n1.csv": "1000,1100\n0.1,0.2\n", "m1.csv": "2000,2100\n0.5,0.6\n", "n2.csv": "1000,1100\n1.1,1.2\n", "m2.csv": "2000,2100\n1.5,1.6\n"}
    dataset = load(files, {"train_x": ["n1.csv", "m1.csv"], "test_x": ["n2.csv", "m2.csv"]})
    assert [x.tolist() for x in dataset.x({"partition": "test"}, concat_source=False)] == [[[1.1, 1.2]], [[1.5, 1.6]]]
    with pytest.raises(ValueError, match="lacks 2 band"):
        load({}, {"train_x": ["n1.csv", "m1.csv"], "test_x": ["m2.csv", "n2.csv"]})


def test_weights_and_metadata_of_one_file_stay_on_its_rows(load):
    files = {"train.csv": "x,y\n1.5,10.5\n2.5,11.5\n", "test.csv": "x,y,w,m\n3.5,12.5,0.25,a\n4.5,13.5,,b\n"}
    sources = [
        {"id": "test", "partition": "test", "input": "test.csv", "columns": {"features": ["x"], "targets": ["y"], "weights": ["w"], "metadata": ["m"]}},
        {"id": "train", "partition": "train", "input": "train.csv", "columns": {"features": ["x"], "targets": ["y"]}},
    ]
    dataset = load(files, {"sources": sources})
    assert dataset.x({}).ravel().tolist() == [1.5, 2.5, 3.5, 4.5]
    assert dataset.y({"y": "raw"}).ravel().tolist() == [10.5, 11.5, 12.5, 13.5]
    assert dataset.metadata()["m"].tolist() == [None, None, "a", "b"]
    np.testing.assert_array_equal(dataset.metadata()["__sample_weight__"], [np.nan, np.nan, 0.25, np.nan])


def test_a_variation_follows_its_rows_through_a_split(tmp_path):
    """A SpectroDataset refuses a variation, so it is read from the package."""
    (tmp_path / "x.csv").write_text("a,b,y\n0,1,0\n2,3,1\n4,5,2\n6,7,3\n")
    (tmp_path / "v.csv").write_text("a,b\n100,101\n102,103\n104,105\n106,107\n")
    source = {"id": "d", "input": "x.csv", "columns": {"features": ["a", "b"], "targets": ["y"]}, "variations": [{"name": "v", "input": "v.csv"}]}
    config = {"sources": [source], "partitions": {"by": "index", "train": [0, 3], "test": [1, 2]}, "params": {"delimiter": ","}}
    blocks = nio.load(config, target="dataset_package", base_dir=tmp_path).to_assembled().blocks
    for partition, rows in (("train", [0, 3]), ("test", [1, 2])):
        [(name, values)] = blocks[partition].processings[0]
        assert name == "v" and blocks[partition].y.ravel().tolist() == rows
        np.testing.assert_array_equal(values, blocks[partition].X[0] + 100)
        assert values[:, 0].tolist() == [100 + 2 * row for row in rows]
