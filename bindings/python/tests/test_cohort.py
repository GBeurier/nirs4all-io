# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""The rows of a generated source keep the base cohort's annotations."""

from nirs4all_io import DataProvider, Dataset, TensorSource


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
