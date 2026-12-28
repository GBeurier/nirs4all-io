# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""The published function accepts both a cohort and its envelope."""
from nirs4all_io import Dataset, RaggedSeriesSource
from nirs4all_io.producer_evidence import dataset_identity_facts


def test_packed_source_identity():
    source = RaggedSeriesSource([[1.], [2.]], [0, 2], ["a"])
    data = Dataset.from_sources({"scan": source}, sample_ids=["a"])
    facts = dataset_identity_facts(data)
    assert facts == dataset_identity_facts(data.to_dict())
    assert facts["n_features"] is None


def test_python_nonfinite_content_cannot_become_json_null():
    import pytest
    from nirs4all_io.public_content import canonical_content_bytes, canonical_content_tree

    for encode in (canonical_content_tree, canonical_content_bytes):
        with pytest.raises(ValueError):
            encode([float("nan")])
