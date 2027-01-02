"""The content identity shared with Rust, R, JavaScript and Octave."""
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from dataset_fixtures import FOLDER, as_v4, digests, example, fixtures

from nirs4all_io import RaggedSeriesSource, public_content
from nirs4all_io.public_content import ContentNotRepresentableError, block_digest, column_digest, dataset_content_bytes, labelled_dataset_content_identity
from nirs4all_io.public_dataset import Dataset, dataset


def _identity(value: object) -> str:
    return labelled_dataset_content_identity(value)["fingerprint"]


def _targets(y: object, **options: object) -> str:
    return _identity(dataset({"nir": [[1.0], [2.0]]}, y=y, sample_ids=["a", "b"], **options))


def test_the_example_of_the_definition() -> None:
    assert block_digest(np.array([[1, -0.0], [np.nan, 2.5]])).hex() == "085c74d85dbf4d97131af080b86fd1fd7d3a31f7d99d1e8d4a9988dfb9389c3d"
    assert digests(example()) == {
        "sources": {"nir": "4c8457b38a14adb62180dba518b2cb954058e52db6dc9f7aa1ca5d36730a5516"},
        "numbers": "d5ac2a74ecf7de838275ac6f53af767d4afd7bc12efd9dd233847ecb36869fd7",
        "dataset": "a5af796615063909c7b57bc730c0458f5abc039bca9c94aaa443ea97370725ba",
    }
    assert labelled_dataset_content_identity(example())["profile"] == "nirs4all.io.dataset-content.v2"


@pytest.mark.parametrize("path", sorted(FOLDER.glob("*.json")), ids=lambda path: path.stem)
def test_shared_datasets_have_their_digests(path: Path) -> None:
    content = json.loads(path.read_text(encoding="utf-8"))
    for record in [content["record"], *content["same"]]:
        assert digests(record) == content["digests"]
        assert digests(Dataset.from_dict(json.loads(json.dumps(dataset(record).to_dict(), allow_nan=False)))) == content["digests"]


def test_the_shared_datasets_are_those_of_the_generator() -> None:
    assert {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in FOLDER.glob("*.json")} == json.loads(json.dumps(fixtures()))


def test_a_block_hashed_by_parts_has_the_same_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    values = np.arange(60.0).reshape(10, 3, 2)
    values[4, 1, 0] = np.nan
    present = np.arange(10) != 7
    whole = block_digest(values, present)
    monkeypatch.setattr(public_content, "_PART", 13)
    assert block_digest(values, present) == block_digest(np.asfortranarray(values), present) == whole
    assert np.isnan(values[4, 1, 0]) and values[7, 0, 0] == 42, "the array of the caller is not changed"


def test_each_kind_of_column_is_another_column() -> None:
    columns = [[None, None], [1, None], [True, None], ["1", None], [1, "1"], [None], [0, 1], [False, True], ["", None]]
    assert len({column_digest(column) for column in columns}) == len(columns)
    assert column_digest([1, -0.0, None]) == column_digest([1.0, 0, float("nan")]) == column_digest(np.float32([1, 0, np.nan]))
    for refused in (float("inf"), [1]):
        with pytest.raises(ValueError, match="finite numbers"):
            column_digest([refused])


def test_whole_numbers_are_never_rounded() -> None:
    assert column_digest([2**60]) == column_digest([2.0**60])
    for values in (np.array([[2**53 + 1]]), np.array([[-(2**53) - 1]]), np.array([[2**64 - 1]], dtype=np.uint64)):
        with pytest.raises(ContentNotRepresentableError):
            block_digest(values)
    with pytest.raises(ContentNotRepresentableError):
        column_digest([2**53 + 1])


def test_what_is_stored_under_an_absent_row_does_not_count() -> None:
    def weather(hidden: list[list[float]]) -> str:
        source = RaggedSeriesSource([[1.0], [2.0], *hidden], [0, 2, 2 + len(hidden)], ["a", "b"], presence_mask=[True, False])
        return _identity(dataset({"weather": source}, sample_ids=["a", "b"]))

    assert weather([]) == weather([[9.0], [8.0]])


def test_targets_follow_the_labels_that_were_measured() -> None:
    assert _targets([1.0, 2.0], target_mask=[True, False]) == _targets([1, None]) == _targets([[1.0], [float("nan")]])
    assert len({_targets([1, None]), _targets([1, 0]), _targets(["1", None]), _targets(None), _targets(None, target_names=["y"])}) == 5


def test_a_change_of_any_part_changes_the_identity() -> None:
    record = json.loads((FOLDER / "random-2.json").read_text(encoding="utf-8"))["record"]
    known = {_identity(record)}
    for field, value in (("name", "other"), ("task_type", None), ("target_names", ["other"])):
        changed = deepcopy(record)
        changed["dataset"][field] = value
        known.add(_identity(changed))
    for field, value in (("partitions", "val"), ("groups", "x")):
        changed = deepcopy(record)
        changed["dataset"][field]["values"][-1] = value
        known.add(_identity(changed))
    changed = deepcopy(record)
    del changed["copy_of"]
    known.add(_identity(changed))
    changed = deepcopy(record)
    changed["dataset"]["metadata"]["site"][0] = "elsewhere"
    known.add(_identity(changed))
    changed = deepcopy(record)
    changed["dataset"]["sources"].reverse()
    known.add(_identity(changed))
    assert len(known) == 9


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

    record = as_v4(json.loads((Path(__file__).parent / "fixtures/runtime-u07-groups.json").read_text(encoding="utf-8")))
    result = multimodal_runtime_input(record)
    assert [row["group_id"] for row in result["data_envelope"]["coordinator_relations"]["records"]] == ["1.0", "1"]
