# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Which rows the numbers and the names of partitions and folds stand for, as in ``numbered_rows.rs``."""

from __future__ import annotations

import numpy as np
import pytest

import nirs4all_io as nio
from nirs4all_io.infer.engine import _band_names
from nirs4all_io.spec import SpecError


def _load(folder, files, spec):
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return nio.load(spec, base_dir=folder, target="assembled")


def _spectra(names):
    return "sample_id;protein;1000;1100;1200\n" + "".join(f"{name};{row}.5;0.{row}1;0.{row}2;0.{row}3\n" for row, name in enumerate(names))


def _one_table(**more):
    columns = [{"role": "targets", "select": ["protein"]}, {"role": "metadata", "select": ["sample_id"]}, {"role": "features", "select": "rest"}]
    source = {"id": "x", "role": "mixed", "input": "x.csv", "params": {"delimiter": ";"}, "columns": columns}
    return {"sources": [source], "sample_index": {"by": "id", "key": "sample_id"}, **more}


@pytest.mark.parametrize("column", ["sample_id", "sample"])
def test_the_sample_names_of_a_fold_file_are_not_scan_names(tmp_path, column):
    text = "scan_id;sample_id;1000;1100;1200\n" + "".join(f"{scan};{(scan + 1) // 2};0.{scan};0.2;0.3\n" for scan in range(1, 7))
    spec = {
        "sources": [{"id": "x", "role": "mixed", "input": "x.csv", "params": {"delimiter": ";"}, "columns": [{"role": "metadata", "select": ["sample_id", "scan_id"]}, {"role": "features", "select": "rest"}]}],
        "sample_index": {"by": "id", "key": "sample_id", "observation_id": "scan_id"},
        "folds": {"file": "folds.csv"},
    }
    data = _load(tmp_path, {"x.csv": text, "folds.csv": f"{column},fold\n1,0\n2,1\n3,1\n"}, spec)
    assert data.folds[0] == ([2, 3, 4, 5], [0, 1])


@pytest.mark.parametrize("by", ["index", "index_file"])
def test_the_rows_of_a_partition_do_not_move_when_a_row_leaves(tmp_path, by):
    """The row 1 has a missing value and leaves the dataset: the other numbers keep their rows."""
    partitions = {"by": "index", "train": [0, 1, 2], "test": [3, 4]} if by == "index" else {"by": by, "train_file": "train.json", "test_file": "test.json"}
    files = {"x.csv": _spectra([f"r{row}" for row in range(6)]).replace("0.11;", "NA;"), "train.json": "[0, 1, 2]", "test.json": "[3, 4]"}
    spec = _one_table(partitions=partitions, params={"na": {"policy": "remove_sample"}}, folds={"inline": [{"train": [0], "val": [2]}]})
    data = _load(tmp_path, files, spec)
    assert list(data.blocks["train"].metadata["sample_id"]) == ["r0", "r2"]
    assert list(data.blocks["test"].metadata["sample_id"]) == ["r3", "r4"]
    assert data.folds == [([0], [1])]
    assert any(warning.startswith("partitions: 1 rows of the partitions are no longer in the dataset") for warning in data.warnings)


@pytest.mark.parametrize("header", ["train,val", "train,test", "a,b"])
def test_a_fold_file_needs_the_names_of_its_columns(tmp_path, header):
    files = {"x.csv": _spectra("abcd"), "folds.csv": f"{header}\n0,2\n1,3\n"}
    with pytest.raises(SpecError, match=header.replace(",", ", ")):
        _load(tmp_path, files, _one_table(folds={"file": "folds.csv"}))


def test_an_unmatched_row_has_no_variation(tmp_path):
    columns = [{"role": "metadata", "select": ["sample_id"]}, {"role": "features", "select": "rest"}]
    table = {"role": "mixed", "params": {"delimiter": ";"}, "columns": columns}
    spec = {"sources": [
        {"id": "x", "input": "x.csv", **table},
        {"id": "z", "input": "z.csv", **table, "variations": [{"name": "snv", "input": "snv.csv"}], "join": {"to": "x", "on": "sample_id", "how": "1:1", "coverage": "warn"}},
    ]}
    files = {"x.csv": "sample_id;1000;1100\ns0;0.1;0.2\ns1;0.3;0.4\ns2;0.5;0.6\n", "z.csv": "sample_id;a;b\ns1;1;2\ns2;3;4\n", "snv.csv": "a;b\n10;20\n30;40\n"}
    _, variation = _load(tmp_path, files, spec).blocks["train"].processings[1][0]
    np.testing.assert_array_equal(variation, [[np.nan, np.nan], [10, 20], [30, 40]])


@pytest.mark.parametrize("count", [4, 12])
def test_a_repeated_wavelength_is_a_band(count):
    bands = ["1000", "1000#1", *(str(1000 + 2 * band) for band in range(1, count))]
    assert _band_names([*bands, "protein"]) == set(bands)
