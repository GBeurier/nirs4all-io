# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Selecting some columns of a file: the others are ignored and never drive the NA policy.

One witness of the filters by position and by name; the complete cases are in Rust (target_subset_selection.rs).
"""
import numpy as np
import pytest
from nirs4all_io._adapter import _matrix

import nirs4all_io as nio


def _small(tmp_path, part, policy, **filters):
    """Six samples; ``b`` misses row 0, ``a`` and ``c`` miss rows 3 and 1, ``note`` rows 0, 2 and 4."""
    (tmp_path / "X.csv").write_text("1000;1100\n" + "".join(f"{i};{i + 10}\n" for i in range(6)))
    (tmp_path / "Y.csv").write_text("a;b;c\n1;;1\n2;2;\n3;3;3\n;4;4\n5;5;5\n6;6;6\n")
    (tmp_path / "M.csv").write_text("sid;site;note\ns0;u;\ns1;v;k\ns2;u;\ns3;v;k\ns4;u;\ns5;v;k\n")
    config = {
        f"{part}_x": str(tmp_path / "X.csv"), f"{part}_y": str(tmp_path / "Y.csv"), f"{part}_group": str(tmp_path / "M.csv"),
        f"{part}_group_filter": ["sid", "site"],
        "global_params": {"delimiter": ";", "has_header": True, "na": {"policy": policy}},
    }
    config.update({f"{part}_{key}": value for key, value in filters.items()})
    return nio.assembled_full(config)["blocks"][part]


def _metadata(block):
    return {column["name"]: column["values"] for column in block["metadata"]["columns"]}


def _targets(block):
    """Target names and values, with ``nan`` where the validity mask says missing."""
    columns = block["y"]["columns"]
    values = np.column_stack([np.where(column["block"]["validity"], _matrix(column["block"])[:, 0], np.nan) for column in columns])
    return [column["name"] for column in columns], values


def _rows(block):
    return _matrix(block["x"][0])[:, 0].tolist(), _targets(block)[1], _metadata(block)["sid"]


@pytest.mark.parametrize("part", ["train"])
def test_missing_values_in_ignored_columns_never_remove_a_sample_or_abort(tmp_path, part):
    # only b is selected: its single missing row goes, rows 1 and 3 (missing in the ignored a and c) stay
    x, y, sid = _rows(_small(tmp_path, part, "remove_sample", y_filter=[1]))
    assert x == [1, 2, 3, 4, 5] and sid == ["s1", "s2", "s3", "s4", "s5"]
    np.testing.assert_array_equal(y[:, 0], [2, 3, 4, 5, 6])
    # selecting a and c removes exactly their missing rows 1 and 3
    x, y, sid = _rows(_small(tmp_path, part, "remove_sample", y_filter=["a", "c"]))
    assert x == [0, 2, 4, 5] and sid == ["s0", "s2", "s4", "s5"]
    np.testing.assert_array_equal(y, [[1, 1], [3, 3], [5, 5], [6, 6]])
    # the default policy keeps a missing target and ignores unselected columns
    for policy in ("auto", "ignore"):
        block = _small(tmp_path, part, policy, y_filter=[1])
        assert _targets(block)[0] == ["b"] and list(_metadata(block)) == ["sid", "site"]
        x, y, _ = _rows(block)
        assert len(x) == 6 and np.isnan(y[0, 0])
    # abort refuses the selected target's own missing value only
    with pytest.raises(ValueError, match="column 'b'"):
        _small(tmp_path, part, "abort", y_filter=[1])
