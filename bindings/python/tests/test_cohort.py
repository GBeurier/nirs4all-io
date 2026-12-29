# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""The rows of a generated source keep the base cohort's annotations."""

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
