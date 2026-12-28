# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""`MultimodalDataset(..., repetitions=...)`: sources that measured a sample another number of times."""

import itertools
import pickle
import warnings

import numpy as np
import pytest

from nirs4all_io import MultimodalDataset, TensorSource
from nirs4all_io.public_dataset import Dataset

NAMES = ["a", "b", "c"]
MIR = np.arange(12.0).reshape(6, 2) ** 2
RAMAN = np.arange(24.0).reshape(8, 3) / 7
OF_MIR, OF_RAMAN = ["b", "a", "a", "b", "c", "c"], ["a", "a", "a", "b", "b", "b", "c", "c"]


def scans(repetitions, **more):
    return MultimodalDataset(
        {
            "mir": TensorSource(MIR, OF_MIR, representation_id="tabular_numeric", feature_names=["u", "v"]),
            "raman": TensorSource(RAMAN, OF_RAMAN, representation_id="tabular_numeric"),
        },
        sample_ids=NAMES, y=[1.0, 2.0, 3.0], partitions=["train", "train", "test"], repetitions=repetitions, **more,
    )


def of(values, owners, name):
    return values[np.array(owners) == name]


@pytest.mark.parametrize("join", ["mean", "median"])
def test_one_row_for_each_sample(join):
    data = scans({"join": join}, metadata={"site": ["x", "y", "z"]})
    assert data.sample_ids == ("a", "b", "c") and list(data.partitions) == ["train", "train", "test"]
    assert data.metadata["site"] == ("x", "y", "z")
    for source, values, owners in (("mir", MIR, OF_MIR), ("raman", RAMAN, OF_RAMAN)):
        expected = [getattr(np, join)(of(values, owners, name), axis=0) for name in NAMES]
        np.testing.assert_allclose(data.sources[source].values, expected, rtol=1e-15)
    assert data.sources["mir"].feature_names == ("u", "v")


def test_every_combination_belongs_to_its_sample():
    data = scans({"join": "combinations"})
    pairs = [(name, *pair) for name in NAMES for pair in itertools.product(of(MIR, OF_MIR, name), of(RAMAN, OF_RAMAN, name))]
    assert data.independent_unit_ids == tuple(pair[0] for pair in pairs) and len(set(data.sample_ids)) == len(pairs) == 16
    np.testing.assert_array_equal(data.sources["mir"].values, [pair[1] for pair in pairs])
    np.testing.assert_array_equal(data.sources["raman"].values, [pair[2] for pair in pairs])
    np.testing.assert_array_equal(np.ravel(data.y), [1 + NAMES.index(pair[0]) for pair in pairs])
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(data)).sources["mir"].values, data.sources["mir"].values)


def test_a_draw_tells_its_seed_and_gives_the_same_rows():
    how = {"join": "combinations", "limit": 2, "seed": 5}
    with pytest.warns(UserWarning, match="The seed is 5"):
        first, second = scans(how), scans(how)
    assert first.sample_ids == second.sample_ids and len(first) == 6


def test_columns_and_rows_show_what_is_absent():
    columns = scans({"join": "columns"})
    assert list(columns.sources) == ["mir_1", "mir_2", "raman_1", "raman_2", "raman_3"]
    np.testing.assert_array_equal(columns.sources["mir_1"].values, MIR[[1, 0, 4]])
    np.testing.assert_array_equal(columns.sources["raman_3"].presence_mask, [True, True, False])
    rows = scans({"join": "rows"})
    presence = {name: source.presence_mask for name, source in rows.sources.items()}
    assert len(rows) == 14 and (presence["mir"].sum(), presence["raman"].sum()) == (6, 8)
    assert not (presence["mir"] & presence["raman"]).any()


def test_a_source_that_repeats_a_sample_needs_a_way_to_join():
    with pytest.raises(ValueError, match="repetitions=.'join': 'mean'"):
        scans(None)
    with pytest.raises(ValueError, match="`join` is `mean`"):
        scans({"join": "sum"})
    # The dataset alone cannot keep the rows of a sample in one fold without their unit.
    with pytest.raises(ValueError, match="Remove `weight`"):
        scans({"join": "combinations", "weight": "row"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scans({"join": "combinations"})


def test_a_record_is_joined_and_keeps_the_sample_of_each_row():
    data = scans({"join": "mean"}).to_dict()
    tables = {"mir": (MIR, OF_MIR), "raman": (RAMAN, OF_RAMAN)}
    for source in data["sources"]:
        values, owners = tables[source["name"]]
        source |= {"sample_ids": owners, "array": {"dtype": "float64", "shape": list(values.shape), "values": values.tolist()}}
    data["repetitions"] = {"join": "combinations", "weight": "row"}
    record = {"schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": NAMES, "fold_ids": ["f", "g", None], "dataset": data}
    joined = Dataset(record)
    assert joined.multimodal.independent_unit_ids is None
    assert joined.origin_ids == tuple(name for name in joined.multimodal.metadata["sample"]) and joined.fold_ids[:6] == ("f",) * 6
    del data["repetitions"]["weight"]
    assert Dataset(record).multimodal.sample_ids == MultimodalDataset.from_dict(data).sample_ids == scans({"join": "combinations"}).sample_ids


def test_the_names_of_the_scans_give_their_order():
    source = TensorSource(MIR[:4], ["a", "a", "b", "b"], representation_id="tabular_numeric", repetition_ids=["r2", "r1", "r1", "r2"])
    assert pickle.loads(pickle.dumps(source)).repetition_ids == ("r2", "r1", "r1", "r2")
    data = MultimodalDataset({"mir": source}, sample_ids=["a", "b"], y=[1.0, 2.0], repetitions={"join": "columns"})
    assert list(data.sources) == ["mir_1", "mir_2"]
    np.testing.assert_array_equal(data.sources["mir_1"].values, MIR[[1, 2]])
