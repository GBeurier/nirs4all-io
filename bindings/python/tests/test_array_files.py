# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""A configuration can name NumPy and MATLAB files; alone or in a folder they are refused."""

import json

import numpy as np
import pytest

import nirs4all_io as nio

RNG = np.random.default_rng(11)
SPECTRA = RNG.normal(size=(4, 3))
OTHER = RNG.normal(size=(4, 2))
CONCENTRATION = RNG.normal(size=4)


def _block(source, partition):
    return nio.load(source, target="dataset_package").to_assembled().blocks[partition]


def _write_numpy(path):
    if path.suffix == ".npy":
        np.save(path, SPECTRA)
    elif path.stem == "packed":
        np.savez_compressed(path, X=SPECTRA, Y=OTHER)
    else:
        np.savez(path, X=SPECTRA, Y=OTHER)


@pytest.mark.parametrize("name", ["plain.npy", "plain.npz", "packed.npz", "both.mat"])
def test_a_configuration_names_an_array_file(tmp_path, name):
    path = tmp_path / name
    option = "variable" if path.suffix == ".mat" else "key"
    if path.suffix == ".mat":
        _write_matlab(path, X=SPECTRA, Y=OTHER)
    else:
        _write_numpy(path)
    np.save(tmp_path / "y.npy", CONCENTRATION)

    config = {"train_x": str(path), "train_y": str(tmp_path / "y.npy"), "train_x_params": {option: "X"}}
    block = _block(config, "train")
    np.testing.assert_array_equal(block.X[0], SPECTRA)
    np.testing.assert_array_equal(block.y.ravel(), CONCENTRATION)
    assert block.header_units == ["index"]
    if path.suffix != ".npy":
        with pytest.raises(ValueError, match=f"has no array 'absent': X, Y.*{option}"):
            nio.load({**config, "train_x_params": {option: "absent"}})
        with pytest.raises(ValueError, match="several arrays"):
            nio.load({"train_x": str(path)})


def test_an_array_file_is_relative_to_the_configuration_and_cannot_hide_a_missing_value(tmp_path):
    np.save(tmp_path / "X.npy", np.array([[1.0, np.nan], [2.0, 3.0]]))
    for name, text in (("d.yaml", "train_x: X.npy\n"), ("d.json", '{"train_x": "X.npy"}')):
        (tmp_path / name).write_text(text)
        with pytest.raises(ValueError, match="NA values detected"):
            nio.load(str(tmp_path / name))
        (tmp_path / name).write_text(text.replace("npy\n", "npy\nna_policy: ignore").replace('npy"', 'npy", "na_policy": "ignore"'))
        assert np.isnan(_block(str(tmp_path / name), "train").X[0][0, 1])


@pytest.mark.parametrize("name", ["plain.npy", "plain.npz"])
def test_a_numpy_file_alone_is_refused(tmp_path, name):
    _write_numpy(tmp_path / name)
    with pytest.raises(ValueError, match=f"{name}.*binary content.*supply its arrays"):
        nio.load(str(tmp_path / name))


def test_a_folder_of_numpy_files_is_not_a_dataset(tmp_path):
    np.save(tmp_path / "Xcal.npy", SPECTRA)

    with pytest.raises(ValueError, match="no dataset files recognized.*Xcal.npy"):
        nio.load(str(tmp_path))


@pytest.mark.parametrize(("key", "expected"), [("X", SPECTRA), ("Y", OTHER)])
def test_the_chosen_array_of_an_npz_file_keeps_its_values(tmp_path, key, expected):
    _write_numpy(tmp_path / "plain.npz")

    with np.load(tmp_path / "plain.npz") as arrays:
        block = _block({"X": arrays[key], "y": CONCENTRATION}, "train")

    np.testing.assert_array_equal(block.X[0], expected)
    np.testing.assert_array_equal(block.y.ravel(), CONCENTRATION)
    assert block.feature_headers == [[str(i) for i in range(expected.shape[1])]]
    assert block.header_units == ["index"]


# Five numbers are five samples or one spectrum: only a target has one reading.
def test_a_one_dimensional_array_is_a_target_and_never_spectra(tmp_path):
    np.save(tmp_path / "v.npy", np.arange(1.0, 6.0))
    values = np.load(tmp_path / "v.npy")

    for source in (values, {"X": values}, (values, values)):
        with pytest.raises(ValueError, match="X must be a non-empty 2D array"):
            nio.load(source)
    block = _block((values.reshape(-1, 1), values), "train")
    assert block.X[0].tolist() == block.y.tolist() == [[1], [2], [3], [4], [5]]


def _write_matlab(path, **variables):
    pytest.importorskip("scipy.io").savemat(path, variables)


def test_the_chosen_variable_of_a_matlab_file_keeps_its_values_and_gaps(tmp_path):
    spectra = SPECTRA.copy()
    spectra[1, 2] = np.nan
    _write_matlab(tmp_path / "both.mat", X=spectra, Y=OTHER, c=CONCENTRATION.reshape(-1, 1))
    variables = pytest.importorskip("scipy.io").loadmat(tmp_path / "both.mat")

    for name, expected in (("X", spectra), ("Y", OTHER)):
        block = _block({"X": variables[name], "y": variables["c"]}, "train")
        np.testing.assert_array_equal(block.X[0], expected)
        np.testing.assert_array_equal(block.y.ravel(), CONCENTRATION)


# SciPy writes a 1-D array as a MATLAB row: one row of four columns, not four samples.
def test_a_matlab_row_is_not_turned_into_samples(tmp_path):
    _write_matlab(tmp_path / "row.mat", c=CONCENTRATION)
    row = pytest.importorskip("scipy.io").loadmat(tmp_path / "row.mat")["c"]

    with pytest.raises(ValueError, match="targets must have the same number of rows as X"):
        nio.load((SPECTRA, row))
    block = _block((SPECTRA, row.T), "train")
    np.testing.assert_array_equal(block.y.ravel(), CONCENTRATION)


def test_the_arrays_of_a_matlab_73_file_are_read(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "both.mat"
    # MATLAB writes 512 bytes before the HDF5 file, stores a matrix by columns, and a text as numbers.
    with h5py.File(path, "w", userblock_size=512) as file:
        file["X"] = SPECTRA.T
        file["c"] = CONCENTRATION.reshape(1, -1)
        file.create_group("notes")
    head = b"MATLAB 7.3 MAT-file, Platform: GLNXA64".ljust(124) + b"\x00\x02IM"
    with open(path, "r+b") as file:
        file.write(head)
    (tmp_path / "d.json").write_text('{"train_x": "both.mat", "train_x_params": {"variable": "X"}, "train_y": "both.mat", "train_y_params": {"variable": "c"}}')

    block = _block(str(tmp_path / "d.json"), "train")

    np.testing.assert_array_equal(block.X[0], SPECTRA)
    np.testing.assert_array_equal(block.y.ravel(), CONCENTRATION)


def test_a_folder_in_a_configuration_file_is_beside_that_file(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "Xcal.csv").write_text("1000;1002\n1.5;2.5\n")
    for name, text in (("d.yaml", "folder: data\nname: wheat\n"), ("d.json", '{"folder": "data", "name": "wheat"}')):
        (tmp_path / name).write_text(text)
        spec = nio.to_spec(tmp_path / name, resolve=True)
        assert spec["sources"][0]["input"] == str((tmp_path / "data" / "Xcal.csv").resolve())
        data = nio.load(str(tmp_path / name), target="dataset_package").to_assembled()
        assert data.name == "wheat" and data.blocks["train"].X[0].tolist() == [[1.5, 2.5]]


def test_a_resolved_specification_loads_from_any_place(tmp_path):
    (tmp_path / "Xcal.csv").write_text("1000;1002\n1.5;2.5\n")
    (tmp_path / "d.json").write_text('{"train_x": "Xcal.csv"}')
    expected = str((tmp_path / "Xcal.csv").resolve())
    for source in (tmp_path, tmp_path / "d.json", tmp_path / "Xcal.csv"):
        assert nio.to_spec(source, resolve=True)["sources"][0]["input"] == expected
    assert nio.to_spec({"train_x": "Xcal.csv"}, resolve=True, base_dir=tmp_path)["sources"][0]["input"] == expected


def test_every_form_of_a_configuration_takes_its_files_from_the_given_folder(tmp_path, monkeypatch):
    for place, value in (("data", 1.5), ("elsewhere", 9.5)):
        (tmp_path / place).mkdir()
        (tmp_path / place / "x.csv").write_text(f"a\n{value}\n")
    monkeypatch.chdir(tmp_path / "elsewhere")
    keys = {"train_x": "x.csv", "train_y": np.array([3.5])}
    (tmp_path / "elsewhere/keys.json").write_text(json.dumps({"train_x": "x.csv"}))
    for config in (keys, {"train_x": "x.csv"}, {"sources": [{"id": "x", "role": "features", "input": "x.csv"}]}, tmp_path / "elsewhere/keys.json"):
        read = nio.load(config, target="dataset_package", base_dir=tmp_path / "data").to_assembled().blocks
        assert next(iter(read.values())).X[0].tolist() == [[1.5]]
        assert nio.load_rows(config, base_dir=tmp_path / "data")[1][0].tolist() == [[1.5]]
