# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""A declared task and the names of files never change the values or the partition of the data."""

import numpy as np
import pytest

import nirs4all_io as nio

SPECTRA = "1000;1100;1200\n1;2;3\n4;5;6\n7;8;10\n"


def _load(config):
    return nio.load(config, target="dataset_package").to_assembled()


@pytest.mark.parametrize("task", ["regression", "multiclass", "auto"])
@pytest.mark.parametrize("values", [[0, 1, 2], [101, 102, 103], [3, 1, 2]])
def test_whole_number_targets_are_not_renumbered(tmp_path, values, task):
    (tmp_path / "x.csv").write_text(SPECTRA)
    (tmp_path / "y.csv").write_text("quality\n" + "\n".join(map(str, values)) + "\n")

    data = _load({"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), "task_type": task})

    assert data.blocks["train"].y.ravel().tolist() == values


# Differences of 1e-8 are lost when a target goes through 32-bit numbers.
def test_targets_keep_every_digit(tmp_path):
    (tmp_path / "x.csv").write_text(SPECTRA)
    (tmp_path / "y.csv").write_text("protein;fat\n1.00000001;16777217\n1.00000002;0.1\n1.00000003;-3e-300\n")

    data = _load({"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), "task_type": "regression"})

    expected = np.array([[1.00000001, 16777217], [1.00000002, 0.1], [1.00000003, -3e-300]])
    np.testing.assert_array_equal(data.blocks["train"].y, expected)


def test_a_fractional_label_is_not_a_class(tmp_path):
    (tmp_path / "x.csv").write_text(SPECTRA)
    (tmp_path / "y.csv").write_text("quality\n1\n2.5\n3\n")

    with pytest.raises(ValueError, match="integer labels"):
        _load({"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), "task_type": "multiclass"})


# The folder is called "validation" and holds both partitions.
@pytest.mark.parametrize("parent", ["local_validation", "test_data", "train"])
@pytest.mark.parametrize("as_list", [False, True])
def test_the_name_of_a_folder_is_not_a_partition(tmp_path, parent, as_list):
    folder = tmp_path / parent
    folder.mkdir()
    (folder / "Xtrain.csv").write_text(SPECTRA)
    (folder / "Xtest.csv").write_text("1000;1100;1200\n20;21;23\n")

    data = _load([str(folder / "Xtrain.csv"), str(folder / "Xtest.csv")] if as_list else str(folder))

    assert data.blocks["train"].X[0].tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 10]]
    assert data.blocks["test"].X[0].tolist() == [[20, 21, 23]]


# "test", "val" or "cal" inside another word, or after it, is not a role.
@pytest.mark.parametrize("name", ["chemical_test.csv", "spectra_physical_test.csv", "local_val.csv", "scaled_val.csv", "renewal.csv"])
def test_a_file_without_a_role_is_named_and_not_guessed(tmp_path, name):
    (tmp_path / name).write_text(SPECTRA)

    with pytest.raises(ValueError, match=f"no dataset files recognized.*{name}"):
        _load(str(tmp_path))
