# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Missing cells of number and text columns arrive as None or as a false validity.

The complete token table and the inferred roles are tested in Rust (missing_token_case.rs); a missing number of the
spectra and of a target is in test_statistical_na_refusal.py and test_na_alignment.py.
"""
import pytest

import nirs4all_io as nio

ROW = 3


@pytest.mark.parametrize("token", ["NULL"])
def test_metadata_token_is_missing_and_the_column_stays_numeric(tmp_path, token):
    path = tmp_path / "data.csv"
    path.write_text("id,x1,batch,y\n" + "".join(f"s{row},{row},{token if row == ROW else row % 3 + 1},{10 + 1.5 * row}\n" for row in range(8)), encoding="utf-8")
    spec = {
        "sources": [{"id": "t", "input": str(path), "columns": {"features": ["x1"], "targets": "y", "metadata": ["id", "batch"]}}],
        "sample_index": {"by": "id", "key": "id"},
        "params": {"delimiter": ",", "na": {"policy": "ignore"}},
    }
    columns = nio.assembled_full(spec)["blocks"]["train"]["metadata"]["columns"]
    values = next(column["values"] for column in columns if column["name"] == "batch")
    assert values == [None if row == ROW else float(row % 3 + 1) for row in range(8)]


@pytest.mark.parametrize("token", ["NaN", "Nan"])
def test_text_column_keeps_its_labels_and_only_the_token_cell_is_missing(tmp_path, token):
    """Among other texts, `Nan` is a label, as in pandas."""
    path = tmp_path / "labels.csv"
    path.write_text(f"id,x1,site,y\ns0,1,north,low\ns1,2,{token},high\ns2,3,south,{token}\ns3,4,north,low\n", encoding="utf-8")
    spec = {
        "sources": [{"id": "t", "input": str(path), "columns": {"features": ["x1"], "targets": "y", "metadata": ["id", "site"]}}],
        "sample_index": {"by": "id", "key": "id"},
        "params": {"delimiter": ",", "na": {"policy": "ignore"}},
    }
    block = nio.assembled_full(spec)["blocks"]["train"]
    site = next(column["values"] for column in block["metadata"]["columns"] if column["name"] == "site")
    missing = token == "NaN"
    assert site == ["north", None if missing else token, "south", "north"]
    target = block["y"]["columns"][0]
    assert target["kind"] == "classification_string"
    assert target["block"]["validity"] == [True, True, not missing, True]
