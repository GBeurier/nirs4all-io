# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Python witnesses of rules tested in Rust (declared_split.rs, target_task.rs)."""
import numpy as np
import pytest
from nirs4all_io._adapter import _matrix

import nirs4all_io as nio


def test_a_split_is_applied_or_refused(tmp_path):
    (tmp_path / "X.csv").write_text("1000;1100\n1;2\n3;4\n5;6\n")
    x = str(tmp_path / "X.csv")
    split = {"by": "index", "train": [0, 2], "test": [1]}
    spec = {"params": {"delimiter": ";"}, "sources": [{"id": "x", "role": "features", "input": x}]}
    blocks = nio.assembled_full({**spec, "partitions": split})["blocks"]
    np.testing.assert_array_equal(_matrix(blocks["train"]["x"][0]), [[1, 2], [5, 6]])
    np.testing.assert_array_equal(_matrix(blocks["test"]["x"][0]), [[3, 4]])
    for refused in ({**spec, "partition": split}, {"train_x": x, "delimiter": ";", "partitions": split}):
        with pytest.raises(ValueError, match="partitions"):
            nio.assembled_full(refused)


def test_text_labels_are_proposed_as_classes(tmp_path):
    (tmp_path / "Xcal.csv").write_text("1000;1100\n1;2\n3;4\n5;6\n")
    (tmp_path / "Ycal.csv").write_text("variety\nTauro\nRenzo\nTauro\n")
    assert nio.infer(str(tmp_path))["task_type"]["value"] == "binary"
