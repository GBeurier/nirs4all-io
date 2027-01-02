# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""The options that say which lines, cells, columns and rows of a file are the table."""

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from nirs4all_io.materialize.assemble import assemble
from nirs4all_io.materialize.loaders import read_table
from nirs4all_io.spec.dataset_spec import DatasetSpec, LoadingParams
from nirs4all_io.spec.enums import SpecError

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests/fixtures/text_option_cases.json"
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))
RUST_FIXTURES = ROOT / "crates/nirs4all-io/tests/fixtures"


def _params(**params):
    return LoadingParams.from_dict({"na": {"policy": "ignore"}, **params})


def _cells(df):
    return [[None if cell is None or isinstance(cell, float) and math.isnan(cell) else cell for cell in row] for row in df.astype(object).to_numpy().tolist()]


def _assemble(folder, input_name, **params):
    spec = {"sources": [{"id": "x", "role": "features", "input": input_name, "params": params}]}
    return assemble(DatasetSpec.from_dict(spec), folder)


def test_the_rust_tests_read_the_same_cases():
    assert FIXTURE.read_bytes() == (RUST_FIXTURES / FIXTURE.name).read_bytes()


@pytest.mark.parametrize("case", CASES["texts"], ids=lambda case: case["id"])
def test_text_cases(tmp_path, case):
    path = tmp_path / "table.csv"
    path.write_bytes(bytes(case["bytes"]) if "bytes" in case else case["text"].encode())
    if "error" in case:
        with pytest.raises(SpecError) as error:
            read_table(path, _params(**case["params"]))
        assert str(error.value) == case["error"]
        return
    table = read_table(path, _params(**case["params"]))
    assert table.headers == case["columns"]
    assert _cells(table.df) == case["cells"]
    assert table.warnings == case["warnings"]


def test_the_options_hold_for_the_proposed_delimiter_and_the_warnings_reach_the_dataset(tmp_path):
    (tmp_path / "x.csv").write_text("# a, b, c\nx;y\n1;2\n3;4;5\n6;7\n")
    data = _assemble(tmp_path, "x.csv", comment="#", on_bad_lines="warn")
    assert data.blocks["train"].X[0].tolist() == [[1, 2], [6, 7]]
    assert data.warnings == ["source 'x', table 'x.csv': 1 records with more than 2 fields are left out: 3"]


def test_worksheet_options(tmp_path):
    path = tmp_path / "table.xlsx"
    pd.DataFrame([["x", "y", "z"], ["nm", "%", "-"], [1, 2, 3], [4, 5, 6], ["Mean", None, None]]).to_excel(path, header=False, index=False)
    options = {"skiprows": [1], "skipfooter": 1}
    table = read_table(path, _params(**options, usecols="A,C"))
    assert (table.headers, _cells(table.df)) == (["x", "z"], [[1, 3], [4, 6]])
    table = read_table(path, _params(**options, usecols="B:C", has_header=True, names=["a", "b", "c"]))
    assert (table.headers, _cells(table.df)) == (["b", "c"], [[2, 3], [5, 6]])
    assert read_table(path, _params(**options, usecols="y")).headers == ["y"]  # the name of a column comes first
    with pytest.raises(SpecError, match="loading.format.comment is not supported"):
        read_table(path, _params(comment="#"))


@pytest.mark.parametrize("case", CASES["filters"], ids=lambda case: case["id"])
def test_filter_cases(tmp_path, case):
    pytest.importorskip("pyarrow")
    rows = CASES["table"]["rows"]
    path = tmp_path / "table.parquet"
    pd.DataFrame(rows, columns=CASES["table"]["columns"]).to_parquet(path)
    if "error" in case:
        with pytest.raises(SpecError) as error:
            read_table(path, _params(filters=case["filters"]))
        assert str(error.value).startswith(case["error"])
        return
    assert _cells(read_table(path, _params(filters=case["filters"])).df) == [rows[row] for row in case["kept"]]
    # A filter can read a column that is not kept.
    table = read_table(path, _params(filters=case["filters"], columns=["value"]))
    assert _cells(table.df) == [rows[row][2:] for row in case["kept"]]


def test_a_folder_of_partitions_is_one_table(tmp_path):
    pytest.importorskip("pyarrow")
    for place, value in [("site=B%20C/year=2024", 3.0), ("site=A/year=2023", 1.0), ("site=A/year=2024", 2.0), ("site=A/_tmp", 9.0)]:
        folder = tmp_path / "scans" / place
        folder.mkdir(parents=True)
        pd.DataFrame({"1000": [value], "1010": [value + 1]}).to_parquet(folder / "part-0.parquet")
    table = read_table(tmp_path / "scans", _params())
    assert table.headers == ["1000", "1010", "site", "year"]
    assert _cells(table.df) == [[1, 2, "A", 2023], [2, 3, "A", 2024], [3, 4, "B C", 2024]]
    data = _assemble(tmp_path, "scans", filters=[["year", "==", 2024]], columns=["1000"])
    assert data.blocks["train"].X[0].tolist() == [[2], [3]]
    pd.DataFrame({"900": [0.0]}).to_parquet(tmp_path / "scans" / "site=A" / "year=2024" / "part-1.parquet")
    with pytest.raises(SpecError, match="of Parquet files: .* has the columns"):
        read_table(tmp_path / "scans", _params())


def test_a_protected_archive_needs_its_password():
    def read(**params):
        return read_table(RUST_FIXTURES / "protected.zip", _params(delimiter=";", **params))

    assert _cells(read(password="secret").df) == [[1, 2], [3, 4]]
    with pytest.raises(SpecError, match="is protected: declare the loading parameter `password`"):
        read()
    with pytest.raises(SpecError, match="the `password` does not open") as error:
        read(password="wrong")
    assert "wrong" not in str(error.value)
