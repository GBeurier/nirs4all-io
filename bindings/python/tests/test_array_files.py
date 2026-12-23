# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""NumPy and MATLAB files are never read as text; the arrays that the caller takes out of them load exactly."""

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


# No parameter makes IO look for an array, so a wrong name is not reported as such.
@pytest.mark.parametrize("params", [{}, {"key": "Y"}, {"key": "absent"}])
@pytest.mark.parametrize("name", ["plain.npy", "plain.npz", "packed.npz"])
def test_a_numpy_file_is_refused_by_name(tmp_path, name, params):
    path = tmp_path / name
    _write_numpy(path)

    for source in ({"train_x": str(path), "global_params": params}, str(path)):
        with pytest.raises(ValueError, match=f"{name}.*binary content.*supply its arrays"):
            nio.load(source)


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


@pytest.mark.parametrize("params", [{}, {"variable": "Y"}, {"variable": "absent"}])
def test_a_matlab_file_is_refused_by_name(tmp_path, params):
    path = tmp_path / "both.mat"
    _write_matlab(path, X=SPECTRA, Y=OTHER)

    for source in ({"train_x": str(path), "global_params": params}, str(path)):
        with pytest.raises(ValueError, match="both.mat.*binary content.*supply its arrays"):
            nio.load(source)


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
