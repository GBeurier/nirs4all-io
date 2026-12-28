"""One raw-content byte contract shared with Rust and JavaScript."""
import json
from copy import deepcopy
from pathlib import Path

from nirs4all_io.public_content import dataset_content_bytes
from nirs4all_io.public_dataset import dataset


def test_dataset_units_and_width_are_logical_and_roles_are_kept() -> None:
    ds = dataset({'spectra': [[1., 2.], [3., 4.]]}, y=[5., 6.], sample_ids=['a', 'b'],
                 partitions=['train', 'test'], origin_ids=['origin.a', 'origin.b'])
    a = ds.to_dict()
    b = deepcopy(a)
    b['dataset']['sources'][0]['axis_units']['wavelength'] = None
    b['dataset']['partitions']['dtype'] = '<U40'
    assert dataset_content_bytes(dataset(b).to_dict()) == dataset_content_bytes(a)
    projection = ds.to_dense_regression('spectra')
    assert projection['partitions'] == ['train', 'test']
    assert projection['origin_ids'] == ['origin.a', 'origin.b']
    assert projection['fold_ids'] == [None, None]


def test_runtime_envelope_preserves_string_ids() -> None:
    from nirs4all_io.multimodal_runtime import multimodal_runtime_input

    record = json.loads((Path(__file__).parent / "fixtures/runtime-u07-groups.json").read_text())
    result = multimodal_runtime_input(record)
    assert [row["group_id"] for row in result["data_envelope"]["coordinator_relations"]["records"]] == ["1.0", "1"]
