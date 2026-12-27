# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""NumPy and MATLAB files: the numbers and texts of NumPy, SciPy and h5py, in a configuration, a folder or alone."""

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


def _matlab_73(path, **arrays):
    """A file as MATLAB writes it: 512 bytes, then HDF5 with each matrix by columns."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w", userblock_size=512) as file:
        for name, values in arrays.items():
            file.create_dataset(name, data=values.T, compression="gzip")
    with open(path, "r+b") as file:
        file.write(b"MATLAB 7.3 MAT-file, Platform: GLNXA64".ljust(124) + b"\x00\x02IM")


WHOLE = np.array([[2**53, -(2**53)], [-7, 2**60]])
EXTREMES = np.array([[5e-324, 1.7976931348623157e308], [-0.0, 0.1 + 0.2]])
REFERENCE_FILES = {
    "float64.npy": SPECTRA,
    "fortran.npy": np.asfortranarray(SPECTRA),
    "big_endian.npy": SPECTRA.astype(">f8"),
    "float32.npy": SPECTRA.astype(np.float32),
    "float16.npy": SPECTRA.astype(np.float16),
    "int64.npy": WHOLE,
    "int16_big_endian.npy": (100 * SPECTRA).astype(">i2"),
    "uint8.npy": np.arange(6, dtype=np.uint8).reshape(2, 3),
    "bool.npy": SPECTRA > 0,
    "vector.npy": CONCENTRATION,
    "extremes.npy": EXTREMES,
    "plain.npz": SPECTRA,
    "packed.npz": np.asfortranarray(SPECTRA.astype(np.float32)),
    "version_4.mat": SPECTRA,
    "version_5.mat": EXTREMES,
    "version_7.mat": WHOLE,
    "version_7.3.mat": SPECTRA,
}


@pytest.mark.parametrize("name", REFERENCE_FILES)
def test_the_numbers_are_those_of_numpy_scipy_and_h5py(tmp_path, name):
    values, path = REFERENCE_FILES[name], tmp_path / name
    chosen = {}
    if path.suffix == ".npy":
        np.save(path, values)
        expected = np.load(path)
    elif path.suffix == ".npz":
        {"plain.npz": np.savez, "packed.npz": np.savez_compressed}[name](path, X=values, other=OTHER)
        expected, chosen = np.load(path)["X"], {"key": "X"}
    elif name == "version_7.3.mat":
        _matlab_73(path, X=values, other=OTHER)
        with pytest.importorskip("h5py").File(path) as file:
            expected, chosen = file["X"][()].T, {"variable": "X"}
    else:
        io = pytest.importorskip("scipy.io")
        io.savemat(path, {"X": values, "other": OTHER}, format="4" if name == "version_4.mat" else "5", do_compression=name == "version_7.mat")
        expected, chosen = io.loadmat(path)["X"], {"variable": "X"}
    expected = expected.reshape(len(expected), -1).astype(np.float64)

    rows, (read,) = nio.load_rows({"train_x": str(path), "train_x_params": chosen})

    assert rows["partitions"] == ["train"] * len(expected)
    assert read.dtype == np.float64 and read.shape == expected.shape
    assert read.tobytes() == expected.tobytes()


NAMES = np.array(["low", "é€", " high", "low"])


def _matlab_73_names(path):
    """The characters and the cells of MATLAB 7.3: codes of UTF-16, and references to them."""
    h5py = pytest.importorskip("h5py")

    def characters(group, name, rows):
        codes = np.array([[ord(letter) for letter in row.ljust(max(map(len, rows)))] for row in rows], np.uint16)
        dataset = group.create_dataset(name, data=codes.T)
        dataset.attrs["MATLAB_class"] = np.bytes_("char")
        return dataset

    with h5py.File(path, "w", userblock_size=512) as file:
        characters(file, "rows", NAMES)
        cells = [characters(file.require_group("#refs#"), f"c{place}", [name]).ref for place, name in enumerate(NAMES)]
        file.create_dataset("cells", data=np.array([cells], h5py.ref_dtype), dtype=h5py.ref_dtype).attrs["MATLAB_class"] = np.bytes_("cell")
    with open(path, "r+b") as file:
        file.write(b"MATLAB 7.3 MAT-file, Platform: GLNXA64".ljust(124) + b"\x00\x02IM")


@pytest.mark.parametrize("name", ["U.npy", "S.npy", "big_endian.npy", "named.npz", "version_5.mat", "version_7.3.mat"])
def test_class_names_are_the_texts_of_numpy_scipy_and_h5py(tmp_path, name):
    path, options = tmp_path / name, [{}]
    if path.suffix == ".npy":
        np.save(path, {"U": NAMES, "S": np.char.encode(NAMES, "utf-8"), "big_endian": NAMES.astype(">U5")}[path.stem])
    elif path.suffix == ".npz":
        np.savez(path, X=SPECTRA, y=NAMES)
        options = [{"key": "y"}]
    else:
        options = [{"variable": "rows"}, {"variable": "cells"}]
        if name == "version_5.mat":
            _write_matlab(path, rows=NAMES, cells=NAMES.astype(object).reshape(-1, 1))
        else:
            _matlab_73_names(path)
    np.save(tmp_path / "X.npy", SPECTRA)

    for chosen in options:
        config = {"train_x": str(tmp_path / "X.npy"), "train_y": str(path), "train_y_params": chosen}
        assert _block(config, "train").y.ravel().tolist() == NAMES.tolist()


def test_a_matrix_alone_is_the_spectra_and_a_vector_alone_is_refused(tmp_path):
    _write_numpy(tmp_path / "plain.npy")
    np.save(tmp_path / "vector.npy", CONCENTRATION)
    _write_numpy(tmp_path / "plain.npz")

    block = next(iter(nio.load(str(tmp_path / "plain.npy"), target="dataset_package").to_assembled().blocks.values()))
    np.testing.assert_array_equal(block.X[0], SPECTRA)
    assert block.y is None or not np.size(block.y)
    assert nio.infer(str(tmp_path / "plain.npy")).to_dict()["resolved_spec"]["sources"][0]["role"] == "features"
    for name, reason in (("vector.npy", "one dimension.*train_y"), ("plain.npz", "several arrays: X, Y.*'key'")):
        with pytest.raises(ValueError, match=f"{name} .*{reason}"):
            nio.load(str(tmp_path / name))
        with pytest.raises(ValueError, match=f"{name} .*{reason}"):
            nio.infer(str(tmp_path / name))


def test_a_folder_and_a_list_can_hold_numpy_files(tmp_path):
    np.save(tmp_path / "Xcal.npy", SPECTRA)
    np.save(tmp_path / "Ycal.npy", CONCENTRATION)

    for source in (str(tmp_path), [str(tmp_path / "Xcal.npy"), str(tmp_path / "Ycal.npy")], {"folder": str(tmp_path)}):
        block = _block(source, "train")
        np.testing.assert_array_equal(block.X[0], SPECTRA)
        np.testing.assert_array_equal(block.y.ravel(), CONCENTRATION)


@pytest.mark.parametrize(
    ("name", "values", "reason"),
    [
        ("latin1.npy", np.array([[b"\xe8"], [b"\xe9"]]), "no UTF-8 text"),
        ("objects.npy", np.array([["a"], [1.0]], dtype=object), r"\|O is not read"),
        ("complex.npy", SPECTRA + 1j, "complex numbers"),
        ("above.npy", np.array([[2**53 + 1]]), "9007199254740993"),
        ("infinite.npy", np.array([[np.inf]]), "infinite"),
        ("cells.mat", np.array([["a", 1.0]], dtype=object), "cell array"),
    ],
)
def test_an_array_that_is_no_table_of_numbers_is_refused_with_its_name(tmp_path, name, values, reason):
    if name.endswith(".mat"):
        _write_matlab(tmp_path / name, X=values)
    else:
        np.save(tmp_path / name, values)
    with pytest.raises(ValueError, match=f"{name}.*{reason}"):
        nio.load({"train_x": str(tmp_path / name)})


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


def test_two_sources_read_the_arrays_of_one_matlab_73_file(tmp_path):
    _matlab_73(tmp_path / "both.mat", X=SPECTRA, c=CONCENTRATION.reshape(-1, 1))
    (tmp_path / "d.json").write_text('{"train_x": "both.mat", "train_x_params": {"variable": "X"}, "train_y": "both.mat", "train_y_params": {"variable": "c"}}')

    block = _block(str(tmp_path / "d.json"), "train")

    np.testing.assert_array_equal(block.X[0], SPECTRA)
    np.testing.assert_array_equal(block.y.ravel(), CONCENTRATION)


def test_a_folder_in_a_configuration_file_is_beside_that_file(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "Xcal.csv").write_text("1000;1002\n1.5;2.5\n")
    for name, text in (("d.yaml", "folder: data\nname: wheat\n"), ("d.json", '{"folder": "data", "name": "wheat"}')):
        (tmp_path / name).write_text(text)
        described = nio.describe_rows(tmp_path / name)
        assert described["input"]["sources"][0]["input"] == str(tmp_path / "data" / "Xcal.csv") and described["rows"] == {"name": "wheat"}
        data = nio.load(str(tmp_path / name), target="dataset_package").to_assembled()
        assert data.name == "wheat" and data.blocks["train"].X[0].tolist() == [[1.5, 2.5]]


def test_a_description_reads_the_same_dataset_from_any_folder(tmp_path, monkeypatch):
    (tmp_path / "Xcal.csv").write_text("1000;1002\n1.5;2.5\n")
    (tmp_path / "d.json").write_text('{"train_x": "Xcal.csv"}')
    monkeypatch.chdir(tmp_path)
    described = [nio.describe_rows(given) for given in (".", "d.json", "Xcal.csv", {"train_x": "Xcal.csv"}, {"train_x": np.array([[1.5, 2.5]])})]
    described.append(nio.describe_rows({"train_x": "Xcal.csv"}, base_dir="../" + tmp_path.name))
    monkeypatch.chdir("/")
    for one in described:
        rows, (x,) = nio.load_rows(**one)
        assert x.tolist() == [[1.5, 2.5]] and rows["name"] == one["rows"]["name"]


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
