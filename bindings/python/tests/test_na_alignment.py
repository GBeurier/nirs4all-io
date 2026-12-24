"""A missing target of the Rust loader is None on the wire and NaN in the dataset.

The policies are tested in Rust (na_policies.rs).
"""
import numpy as np
from nirs4all_io._adapter import to_spectrodataset

import nirs4all_io as nio


class _TargetRecorder:
    def __init__(self, name):
        self.targets = []

    def add_samples(self, *args, **kwargs):
        pass

    def add_targets(self, y):
        self.targets.append(y)

    def set_signal_type(self, *args, **kwargs):
        pass


def test_missing_target_is_none_on_the_wire_and_nan_in_the_dataset(tmp_path):
    (tmp_path / "x.csv").write_text("w\n1\n2\n3\n")
    (tmp_path / "y.csv").write_text("y\n10\n\n30\n")
    full = nio.assembled_full({"params": {"na": {"policy": "ignore"}}, "sources": [
        {"id": "x", "role": "features", "input": str(tmp_path / "x.csv")},
        {"id": "y", "role": "targets", "input": str(tmp_path / "y.csv")},
    ]})
    column = full["blocks"]["train"]["y"]["columns"][0]
    assert column["kind"] == "numeric"
    assert column["block"]["validity"] == [True, False, True]
    ds = to_spectrodataset(full, spectro_dataset_cls=_TargetRecorder)
    np.testing.assert_array_equal(ds.targets[0][:, 0], [10.0, np.nan, 30.0])
