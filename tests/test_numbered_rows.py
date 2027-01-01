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


def test_a_lookup_of_one_partition_stays_in_it(tmp_path):
    """A test reference joined on a shared site must not give its targets to the training rows."""
    columns = [{"role": "features", "select": ["1000", "1010"]}, {"role": "metadata", "select": ["site"]}]
    spec = {"params": {"delimiter": ";"}, "sources": [
        *({"id": part, "role": "mixed", "partition": part, "input": f"{part}.csv", "columns": columns} for part in ("train", "test")),
        {"id": "ref", "kind": "lookup", "partition": "test", "input": "ref.csv", "columns": [{"role": "targets", "select": ["y"]}], "join": {"to": "test", "on": "site", "how": "m:1", "coverage": "complete"}},
    ]}
    files = {"train.csv": "site;1000;1010\nA;1;2\nB;3;4\n", "test.csv": "site;1000;1010\nA;5;6\nB;7;8\n", "ref.csv": "site;y\nA;90\nB;100\n"}
    data = _load(tmp_path, files, spec)
    assert data.blocks["train"].y is None
    assert data.blocks["test"].y.ravel().tolist() == [90, 100]


def test_the_name_of_a_sample_is_its_exact_number(tmp_path):
    """These two numbers are the same as 64-bit floats."""
    files = {"x.csv": _spectra(["9007199254740992", "7", "8", "9"]), "folds.csv": "sample_id,fold\n9007199254740992,0\n7,0\n8,1\n9,1\n"}
    spec = _one_table(folds={"file": "folds.csv"})
    assert _load(tmp_path, files, spec).folds[0][1] == [0, 1]
    files["folds.csv"] = files["folds.csv"].replace("992,", "993,")
    with pytest.raises(SpecError, match="names 1 of 4 samples"):
        _load(tmp_path, files, spec)


def test_a_declared_key_that_is_no_column_is_refused(tmp_path):
    """``y.csv`` has the same samples in another order."""
    spec = {"params": {"delimiter": ";"}, "sample_index": {"by": "id", "key": "id"}, "sources": [
        {"id": "x", "role": "features", "key": "id", "input": "x.csv"}, {"id": "y", "role": "targets", "key": "ID", "input": "y.csv"}]}
    with pytest.raises(SpecError, match="source 'y': the key 'ID' is not one of its columns"):
        _load(tmp_path, {"x.csv": "id;1000\nA;1\nB;2\n", "y.csv": "id;protein\nB;20\nA;10\n"}, spec)


@pytest.mark.parametrize(
    ("x", "y", "train", "folds"),
    [
        ("Z;5", "Z;0 A;10 A;11 B;20 C;30", [0, 10, 11], ([1], [2])),
        ("Z;NA", "Z;0 A;10 A;11 B;20 C;30", [10, 11], ([0], [1])),
        ("Z;5", "Z;1 Z;NA A;10 B;20 C;30", [1, 10], ([], [1])),  # the row that leaves is the only repeated one
    ],
)
def test_the_numbers_of_repeated_rows_do_not_move_when_a_row_leaves(tmp_path, x, y, train, folds):
    """Each spectrum can have several targets: the numbers are those of the joined rows, before one leaves."""
    spec = {"params": {"delimiter": ";", "na": {"policy": "remove_sample"}}, "partitions": {"by": "index", "train": [0, 1, 2], "test": [3]}, "folds": {"inline": [{"train": [1], "val": [2]}]}, "sources": [
        {"id": "x", "role": "mixed", "input": "x.csv", "key": "sid", "columns": [{"role": "features", "select": ["1000"]}]},
        {"id": "t", "role": "targets", "input": "y.csv", "columns": [{"role": "targets", "select": ["y"]}], "join": {"to": "x", "left_on": "sid", "right_on": "sid", "how": "1:m"}}]}
    data = _load(tmp_path, {"x.csv": f"sid;1000\n{x}\nA;1\nB;2\nC;3\n", "y.csv": "sid;y\n" + y.replace(" ", "\n") + "\n"}, spec)
    assert data.blocks["train"].y.ravel().tolist() == train
    assert data.blocks["test"].y.ravel().tolist() == [20]
    assert data.folds == [folds]


def test_a_repetition_column_beside_the_targets_is_metadata(tmp_path):
    """The column of ``repetition`` is a target only when the configuration names it as one."""
    files = {"x.csv": "1000;1010\n1;2\n3;4\n5;6\n", "y.csv": "plant;protein\n1;10\n1;11\n2;20\n"}
    block = _load(tmp_path, files, {"train_x": "x.csv", "train_y": "y.csv", "repetition": "plant", "params": {"delimiter": ";"}}).blocks["train"]
    assert list(block.y_headers) == ["protein"]
    assert "plant" in block.metadata.columns


def test_the_repetition_column_is_the_target_beside_sample_names_only(tmp_path):
    """A file of targets with the names of the samples and the column of ``repetition`` has one possible target."""
    files = {"x.csv": "1000;1010\n1;2\n3;4\n5;6\n", "y.csv": "sample_id;plant\n7;1\n8;1\n9;2\n"}
    block = _load(tmp_path, files, {"train_x": "x.csv", "train_y": "y.csv", "repetition": "plant", "params": {"delimiter": ";"}}).blocks["train"]
    assert list(block.y_headers) == ["plant"]
    assert {"sample_id", "plant"} <= set(block.metadata.columns)


@pytest.mark.parametrize(
    ("targets", "others", "expected"),
    [
        ("auto", "rest", "protein"),
        ("auto", ["1000", "1010"], "protein"),
        ([3, 4], "rest", "protein"),
        ({"auto": {"candidates": ["plant", "protein"]}}, "rest", "protein"),
        (-1, ["1000", "1010", "protein"], "plant"),
        (["plant"], ["1000", "1010", "protein"], "plant"),
        ({"auto": {"candidates": ["plant"]}}, ["1000", "1010", "protein"], "plant"),
    ],
)
def test_a_rule_that_selects_the_repetition_column_alone_keeps_it(tmp_path, targets, others, expected):
    """``auto`` leaves the column of ``repetition``, and a rule that selects it alone makes it the target."""
    columns = [{"role": "targets", "select": targets}, {"role": "features", "select": others}]
    spec = {"repetition": "plant", "params": {"delimiter": ";"}, "sources": [{"id": "t", "role": "mixed", "input": "t.csv", "key": "id", "columns": columns}]}
    block = _load(tmp_path, {"t.csv": "id;1000;1010;protein;plant\na;1;2;10;1\nb;3;4;11;1\nc;5;6;20;2\n"}, spec).blocks["train"]
    assert list(block.y_headers) == [expected]
    assert "plant" not in block.feature_headers[0]


def test_the_repetition_column_can_be_the_only_one_that_auto_metadata_finds(tmp_path):
    """Only the rules of targets leave the column of ``repetition``."""
    columns = [{"role": "targets", "select": ["protein"]}, {"role": "metadata", "select": "auto"}, {"role": "features", "select": "rest"}]
    spec = {"repetition": "plant", "params": {"delimiter": ";"}, "sources": [{"id": "t", "role": "mixed", "input": "t.csv", "key": "id", "columns": columns}]}
    block = _load(tmp_path, {"t.csv": "id;1000;1010;protein;plant\na;1;2;10;P1\nb;3;4;11;P1\n"}, spec).blocks["train"]
    assert "plant" in block.metadata.columns


def test_a_removed_key_is_refused(tmp_path):
    """A policy can remove the column of a key that has a missing cell."""
    sources = [{"id": "x", "role": "features", "key": "id", "input": "x.csv"}, {"id": "y", "role": "targets", "key": "id", "input": "y.csv"}]
    files = {"x.csv": "id;1000\nA;1\n;2\n", "y.csv": "id;protein\nB;20\nA;10\n"}
    with pytest.raises(SpecError, match="source 'x': the key 'id'"):
        _load(tmp_path, files, {"params": {"delimiter": ";", "na": {"policy": "remove_feature"}}, "sources": sources})
