# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""A configuration that names the same data in two ways is refused; the Rust tests read the same cases."""

import json
from pathlib import Path

import pytest

import nirs4all_io as nio
from nirs4all_io.spec import normalize_to_spec_dict
from nirs4all_io.spec.enums import SpecError

CASES = json.loads((Path(__file__).parent / "fixtures/config_conflict_vectors.json").read_text())["rows"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_conflict_vectors(case):
    if "error" not in case:
        nio.DatasetSpec.from_dict(normalize_to_spec_dict(case["config"]))
        return
    with pytest.raises(SpecError) as error:
        nio.DatasetSpec.from_dict(normalize_to_spec_dict(case["config"]))
    assert str(error.value) == case["error"]


@pytest.mark.parametrize("as_file", [False, True])
def test_a_load_refuses_the_conflict(tmp_path, as_file):
    config = {"sources": [{"id": "x", "role": "features", "input": "x.csv"}], "train_y": "y.csv"}
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(config))
    with pytest.raises(SpecError, match="names its data in two ways: 'sources' beside 'train_y'"):
        nio.load(str(path) if as_file else config, target="assembled")
