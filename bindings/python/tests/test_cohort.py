# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""The rows of a generated source keep the base cohort's annotations."""

import json

import numpy as np
import pytest

from nirs4all_io import DataProvider, Dataset, MultimodalDataset, TensorSource


def test_generated_source_keeps_specimens_repetitions_and_metadata():
    base = Dataset.from_sources(
        {"nir": [[1.], [2.]]}, sample_ids=["a", "b"], y=[1, 2],
        independent_unit_ids=["plant", "plant"], repetition_ids=["1", "2"],
        metadata={"site": ["x", "y"]},
    ).multimodal

    def generate(**kwargs):
        return {"sample_ids": ["b", "a"], "sources": {
            "sensor": TensorSource([[20], [10]], ["b", "a"], representation_id="signal_1d")}}

    provider = DataProvider(generate, provider_id="test", base=base, generate_view=generate)
    cohort = provider.materialize()
    assert cohort.sources["sensor"].values.tolist() == [[10], [20]]
    assert cohort.independent_unit_ids == base.independent_unit_ids
    assert cohort.repetition_ids == base.repetition_ids
    assert cohort.metadata == base.metadata
    view = provider.materialize_view(["b", "a"])
    assert view.repetition_ids == ("2", "1")
    assert view.metadata["site"] == ("y", "x")


def test_left_join_keeps_missing_measurement_and_absent_row_distinct():
    import json

    import numpy as np

    source = TensorSource([[np.nan]], ["a"], representation_id="signal_1d")
    table = TensorSource([["x", 1]], ["a"], representation_id="tabular_mixed")
    data = Dataset.from_sources({"nir": source, "metadata": table}, sample_ids=["a", "b"], source_alignment="left")
    record = json.loads(json.dumps(data.to_dict(), allow_nan=False))
    raw = record["dataset"]["sources"][0]
    assert raw["array"]["values"] == [[None], [0.0]]
    assert raw["presence_mask"]["values"] == [True, False]
    assert record["dataset"]["sources"][1]["array"]["values"] == [["x", 1], [None, None]]


def test_provider_and_sklearn_resume_in_the_selected_order():
    from nirs4all_io.provider_adapters import SklearnProviderAdapter

    ids = ["a", "b", "c", "d", "e"]
    cohort = Dataset.from_sources({"nir": [[i] for i in range(5)]}, sample_ids=ids, y=list(range(5))).multimodal
    provider = DataProvider(lambda **kwargs: cohort, provider_id="test")
    provider.materialize()
    options = dict(sample_ids=ids[::-1], start=1, drop_last=True)
    cursor = provider.batches(2, **options)
    assert next(cursor).sample_ids == ("d", "c")
    saved = cursor.state_dict()
    assert next(cursor).sample_ids == ("b", "a")
    cursor.load_state_dict(saved)
    assert [batch.sample_ids for batch in cursor] == [("b", "a")]
    adapter = SklearnProviderAdapter(provider, source="nir")
    assert [x.ravel().tolist() for x, _ in adapter.batches(2, **options)] == [[3, 2], [1, 0]]
    assert len(list(adapter.batches(2, drop_last=True))) == 2


def test_ragged_missing_point_in_an_absent_series():
    import numpy as np
    import pytest

    from nirs4all_io import RaggedSeriesSource

    data = np.array([[1.0], [np.nan]])
    source = RaggedSeriesSource(data, [0, 1, 2], ["a", "b"], presence_mask=[True, False])
    assert np.isnan(source.values[1][0, 0])
    with pytest.raises(ValueError, match="finite"):
        RaggedSeriesSource(data, [0, 1, 2], ["a", "b"])
    # The record of the dataset holds numbers only.
    assert source.stored_values().tolist() == [[1.0], [0.0]]
    cohort = MultimodalDataset({"series": source}, sample_ids=["a", "b"], y=[1.0, 2.0])
    assert Dataset(cohort).multimodal.sources["series"].presence_mask.tolist() == [True, False]


def test_cube_and_marker_alignment_roundtrip():
    ids = ("p1", "p2")
    cube = np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3)
    data = MultimodalDataset({
        "scene": TensorSource(cube, ids[::-1], representation_id="cube_hwb",
                              axis_coordinates={"band": [840, 810, 790]}, axis_units={"band": "nm"}),
        "calls": TensorSource(np.array([[0, 1], [1, 2]], dtype=np.int8), ids,
                              representation_id="variant_matrix", axis_coordinates={"variant": ["v1", "v2"]}),
        "dosage": TensorSource(np.array([[0.2], [1.5]], dtype=np.float32), ids, representation_id="dosage_matrix"),
    }, sample_ids=ids)
    restored = MultimodalDataset.from_dict(json.loads(json.dumps(data.to_dict())))
    np.testing.assert_array_equal(restored.sources["scene"].values, cube[::-1])
    assert restored.descriptors() == data.descriptors()
    assert [d["modality"] for d in restored.descriptors()] == ["hyperspectral", "genotype", "genotype"]
    with pytest.raises(ValueError):
        TensorSource(cube, ids, representation_id="cube_hwb", axis_coordinates={"band": [790, 840, 810]})


def test_text_preserves_variable_lengths_and_never_promotes_numbers():
    source = TensorSource(["sample text", "q"], ["a", "b"], representation_id="text_raw")
    data = MultimodalDataset({"notes": source}, sample_ids=["b", "a"])
    restored = MultimodalDataset.from_dict(data.to_dict())
    assert restored.sources["notes"].values.tolist() == ["q", "sample text"]
    assert restored.descriptors()[0]["native_representation"]["dtype"] == "string"
    with pytest.raises(ValueError):
        TensorSource(["item", 1], ["a", "b"], representation_id="text_raw")
    with pytest.raises(ValueError):
        TensorSource([[0.5]], ["a"], representation_id="variant_matrix")
