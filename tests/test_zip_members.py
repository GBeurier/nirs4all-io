# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""A ZIP archive gives the member that is named, or the only file that can be the data."""

import io
import json
import tarfile
import zipfile
from pathlib import Path

import pandas as pd
import pytest

import nirs4all_io as nio
from nirs4all_io.materialize.assemble import assemble
from nirs4all_io.spec.enums import SpecError

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests/fixtures/zip_member_vectors.json"
CASES = json.loads(FIXTURE.read_text())["rows"]


def _archive(path, entries):
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in entries:
            archive.writestr(name, content)


def _assemble(base, *sources, **params):
    params = {"delimiter": ";", **params}
    spec = {"params": params, "sources": [{"id": f"s{i}", "role": "features", **source} for i, source in enumerate(sources)]}
    return assemble(nio.DatasetSpec.from_dict(spec), base).blocks["train"]


def test_the_rust_tests_read_the_same_cases():
    assert FIXTURE.read_bytes() == (ROOT / "crates/nirs4all-io/tests/fixtures/zip_member_vectors.json").read_bytes()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_member_vectors(tmp_path, case):
    path = tmp_path / "data.zip"
    _archive(path, case["entries"])
    if "error" in case:
        with pytest.raises(SpecError) as error:
            _assemble(tmp_path, {"input": "data.zip"}, **case["params"])
        assert str(error.value) == case["error"].replace("{zip}", str(path))
        return
    block = _assemble(tmp_path, {"input": "data.zip"}, **case["params"])
    assert block.feature_headers == [case["headers"]]
    assert block.X[0].ravel().tolist() == case["x"]


def test_two_sources_read_two_members_of_one_archive(tmp_path):
    _archive(tmp_path / "data.zip", [("a.csv", "a;b\n1;2\n3;4\n"), ("b.csv", "c\n5\n6\n")])
    block = _assemble(
        tmp_path,
        {"input": "data.zip", "params": {"member": "b.csv"}},
        {"input": "data.zip", "params": {"member": "a.csv"}},
    )
    assert block.feature_headers == [["c"], ["a", "b"]]


@pytest.mark.parametrize("name", ["x.parquet", "x.xlsx"])
def test_a_member_is_decoded_by_its_own_extension(tmp_path, name):
    pytest.importorskip("pyarrow" if name.endswith("parquet") else "openpyxl")
    buffer = io.BytesIO()
    frame = pd.DataFrame({"a": [1.5, 2.5], "b": [3.0, 4.0]})
    frame.to_parquet(buffer) if name.endswith("parquet") else frame.to_excel(buffer, index=False)
    _archive(tmp_path / "data.zip", [("readme.txt", "notes"), (name, buffer.getvalue())])
    block = _assemble(tmp_path, {"input": "data.zip"})
    assert block.feature_headers == [["a", "b"]]
    assert block.X[0].tolist() == frame.to_numpy().tolist()


@pytest.mark.parametrize("name", ["x.tar", "x.tar.gz", "x.tgz"])
def test_tar_archives_are_refused(tmp_path, name):
    with tarfile.open(tmp_path / name, "w:gz" if name.endswith("gz") else "w") as archive:
        entry = tarfile.TarInfo("x.csv")
        entry.size = 8
        archive.addfile(entry, io.BytesIO(b"a;b\n1;2\n"))
    with pytest.raises(SpecError, match="tar archives are not supported: extract the data file"):
        _assemble(tmp_path, {"input": name})
