# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""One table gives the same values in every file format; pandas gives the expected values."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import nirs4all_io as nio

SPECTRA = pd.DataFrame(np.random.default_rng(7).normal(size=(6, 4)), columns=["1000.5", "1001", "1002.25", "1003"])
FORMATS = ["csv", "csv.gz", "csv.zip", "parquet", "xlsx"]


def _write(frame, path, **options):
    if path.name.endswith("xlsx"):
        pytest.importorskip("openpyxl")
        frame.to_excel(path, index=False, **options)
    elif path.name.endswith("parquet"):
        pytest.importorskip("pyarrow")
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, sep=";", index=False, **options)
    return str(path)


def _blocks(config):
    return nio.load(config, target="dataset_package").to_assembled().blocks


def _expected(frame, path, **options):
    # openpyxl writes 16 digits, so the file itself gives the values of a workbook.
    return pd.read_excel(path, **options) if path.endswith("xlsx") else frame


@pytest.mark.parametrize("suffix", FORMATS)
def test_values_and_names_equal_the_written_table(tmp_path, suffix):
    path = _write(SPECTRA, tmp_path / f"X.{suffix}")

    block = _blocks({"train_x": path})["train"]

    np.testing.assert_array_equal(block.X[0], _expected(SPECTRA, path).to_numpy())
    assert block.feature_headers == [list(SPECTRA.columns)]


@pytest.mark.parametrize(
    ("options", "params"),
    [
        ({"sep": "\t"}, {"delimiter": "\t"}),
        ({"sep": ","}, {"delimiter": ","}),
        ({"sep": ";", "decimal": ","}, {"delimiter": ";", "decimal_separator": ","}),
    ],
)
def test_declared_separators_keep_every_digit(tmp_path, options, params):
    path = tmp_path / "X.csv"
    SPECTRA.to_csv(path, index=False, **options)

    block = _blocks({"train_x": str(path), "global_params": params})["train"]

    np.testing.assert_array_equal(block.X[0], SPECTRA.to_numpy())
    assert block.feature_headers == [list(SPECTRA.columns)]


def test_decimal_commas_of_text_headers_stay(tmp_path):
    path = tmp_path / "X.csv"
    path.write_text("1000,5;1100,5\n1,5;2,5\n3,5;4,5\n")
    params = {"decimal_separator": ",", "header_unit": "text"}

    block = _blocks({"train_x": str(path), "global_params": params})["train"]

    assert block.feature_headers == [["1000,5", "1100,5"]]
    assert block.X[0].tolist() == [[1.5, 2.5], [3.5, 4.5]]


@pytest.mark.parametrize("unit", ["nm", "cm-1"])
def test_decimal_commas_of_a_declared_axis_are_numbers(tmp_path, unit):
    path = tmp_path / "X.csv"
    path.write_text("1000,5;1100;band\n1,5;2,5;1\n3,5;4,5;2\n")
    params = {"decimal_separator": ",", "header_unit": unit}
    columns = [{"role": "features", "select": ["1000,5", "1100"]}, {"role": "ignore", "select": "rest"}]

    block = _blocks({"sources": [{"id": "x", "role": "mixed", "input": str(path), "params": params, "columns": columns}]})["train"]

    assert block.feature_headers == [["1000.5", "1100"]]
    assert block.X[0].tolist() == [[1.5, 2.5], [3.5, 4.5]]


@pytest.mark.parametrize(("suffix", "option"), [*(("parquet", option) for option in ({"usecols": ["1000.5"]}, {"skiprows": 1}, {"nrows": 2}, {"header": 1})), ("csv", {"header": 1}), ("xlsx", {"header": 1})])
@pytest.mark.parametrize("scope", ["beside", "format", "root"])
def test_an_option_of_a_table_is_refused_when_it_does_not_act(tmp_path, suffix, option, scope):
    path = str(_write(SPECTRA, tmp_path / f"X.{suffix}"))
    config = {"root": option, "beside": {"train_x_params": option}, "format": {"train_x_params": {"format": option}}}[scope]

    with pytest.raises(ValueError, match=rf"{next(iter(option))}.* support"):
        _blocks({"train_x": path, **config})


@pytest.mark.parametrize("params", [{"columns": ["1000.5"]}, {"format": {"columns": ["1000.5"]}}])
def test_the_columns_of_a_parquet_file_are_selected_beside_the_parameters_too(tmp_path, params):
    path = str(_write(SPECTRA, tmp_path / "X.parquet"))

    assert _blocks({"train_x": path, "train_x_params": params})["train"].feature_headers == [["1000.5"]]


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
@pytest.mark.parametrize(("flag", "rows"), [(0, 3), ("false", 3), ("No", 3), (1, 2), ("true", 2), ("yes", 2)])
def test_a_header_flag_is_not_read_as_its_opposite(tmp_path, suffix, flag, rows):
    frame = pd.DataFrame([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]])
    path = tmp_path / f"X.{suffix}"
    frame.to_csv(path, sep=";", header=False, index=False) if suffix == "csv" else frame.to_excel(path, header=False, index=False)

    block = _blocks({"train_x": str(path), "global_params": {"has_header": flag}})["train"]

    assert block.X[0].tolist() == frame.to_numpy()[3 - rows :].tolist()


def test_text_options_do_not_reach_a_parquet_file(tmp_path):
    path = _write(SPECTRA, tmp_path / "X.parquet")
    params = {"encoding": "utf-8", "delimiter": ";"}

    block = _blocks({"train_x": path, "global_params": params})["train"]

    np.testing.assert_array_equal(block.X[0], SPECTRA.to_numpy())


@pytest.mark.parametrize("suffix", FORMATS)
def test_missing_cells_follow_the_policy_in_every_format(tmp_path, suffix):
    frame = SPECTRA.copy()
    frame.iloc[2, 1] = frame.iloc[4, 3] = np.nan
    path = _write(frame, tmp_path / f"X.{suffix}")
    frame = _expected(frame, path)

    with pytest.raises(ValueError, match=r"column '1001' \(row: 2\)"):
        _blocks({"train_x": path})
    for policy, expected in (
        ("remove_sample", frame.dropna()),
        ("remove_feature", frame.dropna(axis=1)),
        ("ignore", frame),
    ):
        config = {"train_x": path, "global_params": {"na": {"policy": policy}}}
        block = _blocks(config)["train"]
        np.testing.assert_array_equal(block.X[0], expected.to_numpy())
        assert block.feature_headers == [list(expected.columns)]


@pytest.mark.parametrize("policy", ["auto", "abort", "remove_sample", "remove_feature", "replace", "ignore"])
def test_a_complete_table_is_unchanged_by_every_policy(tmp_path, policy):
    path = _write(SPECTRA, tmp_path / "X.csv")

    block = _blocks({"train_x": path, "global_params": {"na": {"policy": policy}}})["train"]

    np.testing.assert_array_equal(block.X[0], SPECTRA.to_numpy())
    assert block.feature_headers == [list(SPECTRA.columns)]


# In a file with one column, an empty cell is an empty line: it is still a sample.
@pytest.mark.parametrize("missing", ["NA", ""])
def test_a_missing_label_keeps_or_removes_its_own_spectrum(tmp_path, missing):
    labels = tmp_path / "Y.csv"
    labels.write_text(f"variety\nwheat\nbarley\n{missing}\nwheat\n")
    config = {"train_x": _write(SPECTRA.iloc[:4], tmp_path / "X.csv"), "train_y": str(labels)}

    with pytest.raises(ValueError, match=r"column 'variety' \(row: 2\)"):
        _blocks({**config, "global_params": {"na_policy": "abort"}})
    for policy, rows, names in (
        ("remove_sample", [0, 1, 3], ["wheat", "barley", "wheat"]),
        ("ignore", [0, 1, 2, 3], ["wheat", "barley", None, "wheat"]),
    ):
        block = _blocks({**config, "global_params": {"na_policy": policy}})["train"]
        np.testing.assert_array_equal(block.X[0], SPECTRA.iloc[rows].to_numpy())
        assert [None if pd.isna(name) else name for name in block.y.ravel()] == names
        assert block.y_categorical == {"variety": {"categories": ["wheat", "barley"]}}


@pytest.mark.parametrize("suffix", FORMATS)
@pytest.mark.parametrize("select", [["1000.5", "1002.25"], [0, 2]])
def test_selected_columns_equal_the_pandas_selection(tmp_path, suffix, select):
    columns = [{"role": "features", "select": select}, {"role": "ignore", "select": "rest"}]
    path = _write(SPECTRA, tmp_path / f"X.{suffix}")

    block = _blocks({"sources": [{"id": "x", "role": "mixed", "input": path, "columns": columns}]})["train"]

    expected = _expected(SPECTRA, path)[["1000.5", "1002.25"]]
    np.testing.assert_array_equal(block.X[0], expected.to_numpy())
    assert block.feature_headers == [["1000.5", "1002.25"]]


# The end of the name gives the format, in capitals too.
@pytest.mark.parametrize("suffix", ["CSV", "CSV.GZ", "XLSX", "PARQUET", "pq"])
def test_the_other_spellings_of_an_extension_are_read(tmp_path, suffix):
    path = tmp_path / f"X.{suffix}"
    if suffix.startswith("CSV"):
        SPECTRA.to_csv(path, sep=";", index=False, compression="gzip" if suffix.endswith("GZ") else None)
    elif suffix == "XLSX":
        SPECTRA.to_excel(path, index=False, engine=pytest.importorskip("openpyxl").__name__)
    else:
        SPECTRA.to_parquet(path, index=False, engine=pytest.importorskip("pyarrow").__name__)

    block = _blocks({"train_x": str(path)})["train"]

    np.testing.assert_allclose(block.X[0], SPECTRA, rtol=0 if suffix != "XLSX" else 1e-15)
    assert block.feature_headers == [list(SPECTRA.columns)]


@pytest.mark.parametrize("suffix", ["csv", "xlsx", "parquet"])
def test_an_absent_file_is_named(tmp_path, suffix):
    with pytest.raises(ValueError, match=rf"not found.*absent\.{suffix}"):
        _blocks({"train_x": str(tmp_path / f"absent.{suffix}")})


@pytest.mark.parametrize(
    ("names", "unit"),
    [
        (["780", "800", "850"], "nm"),
        (["4000", "5000", "6000"], "cm-1"),
        (["feature_A", "feature_B", "feature_C"], "text"),
        (["0", "1", "2"], "index"),
    ],
)
def test_a_declared_unit_keeps_the_written_names(tmp_path, names, unit):
    path = tmp_path / "X.csv"
    path.write_text(";".join(names) + "\n1.1;1.2;1.3\n2.1;2.2;2.3\n")

    block = _blocks({"train_x": str(path), "train_x_params": {"header_unit": unit}})["train"]

    assert block.header_units == [unit]
    assert block.feature_headers == [names]
    assert block.X[0].tolist() == [[1.1, 1.2, 1.3], [2.1, 2.2, 2.3]]


def test_columns_without_names_are_numbered(tmp_path):
    path = tmp_path / "X.csv"
    path.write_text("1.1;1.2;1.3\n2.1;2.2;2.3\n")

    block = _blocks({"train_x": str(path), "global_params": {"has_header": False, "header_unit": "none"}})["train"]

    assert block.header_units == ["none"]
    assert block.feature_headers == [["0", "1", "2"]]
    assert block.X[0].tolist() == [[1.1, 1.2, 1.3], [2.1, 2.2, 2.3]]


def test_each_source_and_partition_has_its_own_unit(tmp_path):
    texts = {"a": "1000;1100\n1;2\n3;4\n", "b": "780;850\n5;6\n7;8\n", "c": "10000;9090.909\n9;10\n", "d": "780;850\n11;12\n"}
    for name, text in texts.items():
        (tmp_path / f"{name}.csv").write_text(text)
    path = {name: str(tmp_path / f"{name}.csv") for name in texts}
    blocks = _blocks(
        {
            "train_x": [path["a"], path["b"]],
            "train_x_params": [{"header_unit": "cm-1"}, {"header_unit": "nm"}],
            "test_x": [path["c"], path["d"]],
            "test_x_params": [{"header_unit": "nm"}, {"header_unit": "nm"}],
        }
    )

    assert blocks["train"].header_units == ["cm-1", "nm"]
    assert blocks["test"].header_units == ["nm", "nm"]
    assert [x.tolist() for x in blocks["train"].X] == [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
    assert [x.tolist() for x in blocks["test"].X] == [[[9, 10]], [[11, 12]]]


@pytest.mark.parametrize("sheet", ["Second", 1])
@pytest.mark.parametrize("nested", [False, True])
def test_the_second_sheet_is_read_by_name_and_by_position(tmp_path, sheet, nested):
    pytest.importorskip("openpyxl")
    path = tmp_path / "X.xlsx"
    with pd.ExcelWriter(path) as book:
        pd.DataFrame({"a": [1.5, 2.5]}).to_excel(book, sheet_name="First", index=False)
        pd.DataFrame({"b": [3.5, 4.5]}).to_excel(book, sheet_name="Second", index=False)
    params = {"format": {"sheet_name": sheet}} if nested else {"sheet_name": sheet}

    block = _blocks({"train_x": str(path), "train_x_params": params})["train"]

    assert block.feature_headers == [["b"]]
    assert block.X[0].tolist() == [[3.5], [4.5]]


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_a_table_without_header_keeps_its_first_sample(tmp_path, suffix):
    path = _write(SPECTRA, tmp_path / f"X.{suffix}", header=False)

    block = _blocks({"train_x": path, "global_params": {"has_header": False}})["train"]

    expected = _expected(SPECTRA, path, header=None)
    np.testing.assert_array_equal(block.X[0], expected.to_numpy())


def test_a_text_and_a_number_target_keep_their_values_in_each_partition(tmp_path):
    train = pd.DataFrame({"species": ["wheat", "barley", "wheat"], "protein": [1.2, 2.5, 3.7]})
    test = pd.DataFrame({"species": ["barley", "rye"], "protein": [4.8, 0.1]})
    blocks = _blocks(
        {
            "train_x": _write(SPECTRA.iloc[:3], tmp_path / "a.csv"),
            "train_y": _write(train, tmp_path / "b.csv"),
            "test_x": _write(SPECTRA.iloc[3:5], tmp_path / "c.csv"),
            "test_y": _write(test, tmp_path / "d.csv"),
        }
    )

    # Each partition has its own class list: barley is class 1 in train and class 0 in test.
    for partition, expected in (("train", train), ("test", test)):
        block = blocks[partition]
        assert block.y_headers == ["species", "protein"]
        assert block.y.tolist() == expected.to_numpy(object).tolist()
        assert block.y_categorical == {"species": {"categories": list(expected["species"].unique())}}


def test_targets_and_metadata_stay_in_the_partition_that_has_them(tmp_path):
    blocks = _blocks(
        {
            "train_x": _write(SPECTRA.iloc[:4], tmp_path / "a.csv"),
            "train_y": _write(pd.DataFrame({"y": [1.5, 2.5, 3.5, 4.5]}), tmp_path / "b.csv"),
            "test_x": _write(SPECTRA.iloc[4:], tmp_path / "c.csv"),
            "test_group": _write(pd.DataFrame({"lot": ["p", "q"]}), tmp_path / "d.csv"),
        }
    )

    assert blocks["train"].y.ravel().tolist() == [1.5, 2.5, 3.5, 4.5]
    assert blocks["train"].metadata is None
    assert blocks["test"].y is None
    assert list(blocks["test"].metadata["lot"]) == ["p", "q"]
    np.testing.assert_array_equal(blocks["test"].X[0], SPECTRA.iloc[4:].to_numpy())


@pytest.mark.parametrize("role", ["train_y", "train_group"])
def test_a_shorter_target_or_metadata_file_is_refused(tmp_path, role):
    config = {
        "train_x": _write(SPECTRA, tmp_path / "X.csv"),
        role: _write(pd.DataFrame({"v": [1.5, 2.5]}), tmp_path / "v.csv"),
    }

    with pytest.raises(ValueError, match="not row-aligned"):
        _blocks(config)


@pytest.mark.parametrize("suffix", ["json", "txt", "csv"])
def test_fold_files_give_the_declared_rows(tmp_path, suffix):
    text = {
        "json": json.dumps([{"train": [1, 2], "val": [0]}, {"train": [0], "val": [1, 2]}]),
        "txt": "1,2\n0\n0\n1,2\n",
        "csv": "sample_id,fold\n0,0\n1,1\n2,1\n",
    }[suffix]
    folds = tmp_path / f"folds.{suffix}"
    folds.write_text(text)
    path = _write(SPECTRA.iloc[:3], tmp_path / "X.csv")

    package = nio.load({"train_x": path, "folds": {"file": str(folds)}}, target="dataset_package")

    pairs = [(list(train), list(held_out)) for train, held_out in package.to_assembled().folds]
    assert pairs == [([1, 2], [0]), ([0], [1, 2])]


def _zip(path, **members):
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in members.items():
            archive.writestr(name.replace("_", "."), text)
    return str(path)


def test_a_readme_of_an_archive_is_not_loaded_as_the_spectra(tmp_path):
    table = SPECTRA.to_csv(sep=";", index=False)
    other = (SPECTRA + 100).to_csv(sep=";", index=False)
    archive = _zip(tmp_path / "x.zip", README_txt=other, x_csv=table)
    np.testing.assert_allclose(_blocks({"train_x": archive})["train"].X[0], SPECTRA)


def test_the_keys_of_a_configuration_name_members_of_one_archive(tmp_path):
    archive = _zip(tmp_path / "data.zip", x_csv=SPECTRA.to_csv(sep=";", index=False), y_csv="y\n1\n2\n3\n4\n5\n6\n")
    config = {"train_x": archive, "train_x_params": {"member": "x.csv"}, "train_y": archive}
    block = _blocks({**config, "train_y_params": {"member": "y.csv"}})["train"]
    np.testing.assert_allclose(block.X[0], SPECTRA)
    assert np.asarray(block.y).ravel().tolist() == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError, match=r"holds 2 files that can be the data: 'x.csv', 'y.csv'; name the one to read"):
        _blocks(config)
