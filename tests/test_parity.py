# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""The wheel and the reader of SDK 1.10.0 give the same dataset for the same files.

SDK 1.10.0 is the last one that reads files with its own code, so this compares two
independent readers. ``.github/workflows/parity-oracle.yml`` installs it beside the wheel."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd
import pytest

try:
    SDK = version("nirs4all")
except PackageNotFoundError:
    SDK = "none"
pytestmark = [pytest.mark.parity, pytest.mark.skipif(SDK != "1.10.0", reason=f"This compares the wheel with the reader of nirs4all 1.10.0, and the version here is: {SDK}")]


def _write(path, df):
    df.to_csv(path, sep=";", index=False)


def _classic_fixture(tmp_path, n_train=20, n_test=8, n_feat=10):
    wl = [str(1000 + i * 5) for i in range(n_feat)]
    rng = np.random.default_rng(0)
    files = {
        "Xcal.csv": pd.DataFrame(rng.random((n_train, n_feat)) * 2.0 + 0.3, columns=wl),
        "Ycal.csv": pd.DataFrame({"y": rng.random(n_train) * 50}),
        "Xval.csv": pd.DataFrame(rng.random((n_test, n_feat)) * 2.0 + 0.3, columns=wl),
        "Yval.csv": pd.DataFrame({"y": rng.random(n_test) * 50}),
    }
    for name, df in files.items():
        _write(tmp_path / name, df)
    return {
        "train_x": str(tmp_path / "Xcal.csv"),
        "train_y": str(tmp_path / "Ycal.csv"),
        "test_x": str(tmp_path / "Xval.csv"),
        "test_y": str(tmp_path / "Yval.csv"),
        "delimiter": ";",
        "has_header": True,
    }


def _compare_readers(cfg, partitions, expected_task):
    from nirs4all.data import DatasetConfigs

    import nirs4all_io as nio

    ref = DatasetConfigs(dict(cfg)).get_dataset_at(0)
    # Compare full-precision rows before the SDK 1.11-only SpectroDataset adapter.
    rows, (x,) = nio.load_rows(dict(cfg))
    (target,) = rows["targets"]
    y = np.asarray(target)
    labels = np.asarray(rows["partitions"])
    assert set(labels) == set(partitions)
    for part in partitions:
        sel = {"partition": part}
        mask = labels == part
        ref_x = ref.x(sel, layout="2d", concat_source=True)
        np.testing.assert_allclose(np.asarray(ref_x, dtype=float), x[mask], rtol=1e-5, err_msg=f"{part} X values differ")
        np.testing.assert_allclose(ref.y(sel).ravel().astype(float), y[mask], rtol=1e-5, err_msg=f"{part} y values differ")

    assert ref.headers(0) == rows["sources"][0]["headers"]
    assert ref.task_type.value == expected_task
    assert nio.detect_target_task(target)[0] == expected_task.removesuffix("_classification")


def test_parity_classic_regression(tmp_path):
    _compare_readers(_classic_fixture(tmp_path), ("train", "test"), "regression")


def test_parity_classification_task_detection(tmp_path):
    wl = [str(1000 + i * 5) for i in range(8)]
    rng = np.random.default_rng(1)
    _write(tmp_path / "Xcal.csv", pd.DataFrame(rng.random((30, 8)), columns=wl))
    _write(tmp_path / "Ycal.csv", pd.DataFrame({"y": rng.integers(0, 3, 30)}))  # 3 classes
    cfg = {"train_x": str(tmp_path / "Xcal.csv"), "train_y": str(tmp_path / "Ycal.csv"), "delimiter": ";", "has_header": True}
    _compare_readers(cfg, ("train",), "multiclass_classification")
