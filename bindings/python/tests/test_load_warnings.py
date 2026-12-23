# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""A message of the loader reaches the Python caller."""

from __future__ import annotations

import warnings

import pytest

import nirs4all_io as nio


def _spec(folder, targets):
    (folder / "X.csv").write_text("id;1100;1110\ns0;1;2\ns1;3;4\ns2;5;6\n", encoding="utf-8")
    (folder / "Y.csv").write_text("id;protein\n" + targets, encoding="utf-8")
    return {
        "params": {"delimiter": ";"},
        "sources": [
            {"id": "x", "role": "features", "input": str(folder / "X.csv"), "key": "id"},
            {
                "id": "y", "role": "targets", "input": str(folder / "Y.csv"), "key": "id",
                "join": {"to": "x", "on": "id", "how": "1:1", "coverage": "warn"},
            },
        ],
    }


def test_coverage_warn_warns(tmp_path):
    with pytest.warns(UserWarning, match="unmatched") as seen:
        nio.load(_spec(tmp_path, "s0;1.5\ns2;2.5\n"), target="dataset_package")
    assert len(seen) == 1


def test_a_complete_join_does_not_warn(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nio.load(_spec(tmp_path, "s0;1.5\ns1;2\ns2;2.5\n"), target="dataset_package")
