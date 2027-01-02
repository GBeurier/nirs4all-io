"""Public dataset identity, folds and host-array construction contracts."""
import json
import pickle
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml
from dataset_fixtures import array, as_v4, example

from nirs4all_io import RaggedSeriesSource, matrix_dataset_package
from nirs4all_io.public_dataset import Dataset, dataset


def test_host_arrays_keep_values_identity_and_fold_origin() -> None:
    ds = dataset({'spectra': [[1., 2.], [3., 4.], [5., 6.]]}, y=[7., 8., 9.],
                 sample_ids=['a', 'b', 'c'], origin_ids=['plant', 'plant', 'other'],
                 fold_ids=['f0', 'f0', 'f1'])
    restored = Dataset.from_dict(ds.to_dict()).take(['c', 'a'])
    assert restored.sample_ids == ('c', 'a')
    assert restored.origin_ids == ('other', 'plant')
    assert restored.fold_ids == ('f1', 'f0')
    np.testing.assert_array_equal(restored.multimodal.sources['spectra'].values, [[5., 6.], [1., 2.]])


def test_origins_and_user_groups_cannot_cross_folds() -> None:
    with pytest.raises(ValueError, match='origin'):
        dataset({'spectra': [[1.], [2.]]}, y=[1., 2.], sample_ids=['a', 'b'], origin_ids=['same', 'same'], fold_ids=['0', '1'])
    with pytest.raises(ValueError, match='group'):
        dataset({'spectra': [[1.], [2.]]}, y=[1., 2.], sample_ids=['a', 'b'], groups=['same', 'same'], fold_ids=['0', '1'])


def test_a_group_with_test_rows_keeps_its_training_fold() -> None:
    values = {'y': [1., 2., 3.], 'sample_ids': ['a', 'b', 'c'], 'partitions': ['train', 'train', 'test'], 'fold_ids': ['0', '1', None]}
    ds = dataset({'spectra': [[1.], [2.], [3.]]}, groups=['same', 'other', 'same'], **values)
    assert ds.fold_ids == ('0', '1', None)
    with pytest.raises(ValueError, match='origin'):
        dataset({'spectra': [[1.], [2.], [3.]]}, origin_ids=['same', 'other', 'same'], **values)
    with pytest.raises(ValueError, match='independent unit|Independent unit'):
        dataset({'spectra': [[1.], [2.], [3.]]}, independent_unit_ids=['same', 'other', 'same'], repetition_ids=['1', '1', '2'], **values)


def test_envelope_refuses_unknowns_and_nonportable_storage() -> None:
    ds = dataset({'spectra': [[1.], [2.]]}, sample_ids=['a', 'b'])
    record = deepcopy(ds.to_dict())
    record['untrusted'] = True
    with pytest.raises(ValueError, match='fields'):
        Dataset.from_dict(record)
    with pytest.raises(ValueError, match='finite'):
        dataset({'spectra': [[float('inf')]]}, sample_ids=['a'])
    # the blanket cap on TYPED integers was wrong (generic numeric int64 is exact); the object-dtype cap stays
    assert dataset({'spectra': np.asarray([[2**60]], dtype='int64')}, sample_ids=['a']).sample_ids == ('a',)
    with pytest.raises(ValueError, match='JavaScript'):
        dataset({'spectra': np.asarray([[2**60]], dtype=object)}, sample_ids=['a'], representations={'spectra': 'tabular_mixed'})
    with pytest.raises(ValueError, match='coordinates.*JavaScript'):
        dataset({'spectra': [[1., 2.]]}, sample_ids=['a'],
                axis_coordinates={'spectra': {'wavelength': [2**53, 2**53 + 2]}})


def test_public_envelope_paths_and_json_yaml_keep_origin_and_folds(tmp_path: Path) -> None:
    record = dataset({'spectra': [[1.], [2.]]}, y=[4., 5.], sample_ids=['a', 'b'],
                     origin_ids=['origin-a', 'origin-b'], fold_ids=['0', '1']).to_dict()
    for name, text in [('dataset.json', json.dumps(record)), ('dataset.yaml', yaml.safe_dump(record))]:
        path = tmp_path / name
        path.write_text(text)
        loaders: tuple[Callable[..., Dataset], ...] = (dataset, Dataset)
        for value in [path, str(path), text]:
            for load in loaders:
                assert load(value).to_dict() == record


def _with_metadata(shared: dict, metadata: object) -> dict:
    record = as_v4(shared["record"])
    record["dataset"]["metadata"] = metadata
    return record


def test_metadata_columns_match_the_shared_record_and_package() -> None:
    shared = json.loads((Path(__file__).parent / "fixtures/dataset-metadata-v1.json").read_text(encoding="utf-8"))
    record = _with_metadata(shared, shared["metadata"])
    assert "metadata" not in dataset(as_v4(shared["record"])).to_dict()["dataset"]
    ds = dataset(record)
    assert ds.to_dict()["dataset"]["metadata"] == shared["metadata"]
    assert pickle.loads(pickle.dumps(ds.multimodal)).metadata == ds.multimodal.metadata
    assert ds.take(["d", "a"]).to_dict()["dataset"]["metadata"] == {"site": [None, "Site A"], "batch": ["2", "1"]}

    blocks = matrix_dataset_package(record, "spectra").to_assembled().blocks
    for partition, columns in shared["package_columns"].items():
        frame = blocks[partition].metadata
        assert frame is not None
        for name, cells in columns.items():
            assert [None if cell is None or cell != cell else cell for cell in frame[name]] == cells
        assert [name for name in frame if name in columns] == sorted(columns)


def test_metadata_numbers_and_booleans_keep_their_type() -> None:
    shared = json.loads((Path(__file__).parent / "fixtures/dataset-metadata-v1.json").read_text(encoding="utf-8"))
    cells = {"sample_id": [1, 2, 1, 2], "dose": [0.5, None, 2.0, 1e300], "dry": [True, False, None, True]}
    kept = dataset(_with_metadata(shared, cells)).to_dict()["dataset"]["metadata"]
    assert kept == cells
    assert [type(cell) for cell in kept["dry"]] == [bool, bool, type(None), bool]
    with pytest.raises(ValueError, match="an empty text is null"):
        dataset(_with_metadata(shared, {"dose": [float("nan"), 1.0, 2.0, 3.0]}))


def test_metadata_columns_refuse_what_the_owner_refuses() -> None:
    shared = json.loads((Path(__file__).parent / "fixtures/dataset-metadata-v1.json").read_text(encoding="utf-8"))
    for case in shared["refused"]:
        with pytest.raises(ValueError, match=case["message"]):
            dataset(_with_metadata(shared, case["metadata"]))


def _changed(**changes: object) -> dict:
    """The example with other fields in its `dataset`."""
    record = example()
    record["dataset"].update(changes)
    return record


@pytest.mark.parametrize("version", [1, 2, 3])
def test_earlier_versions_ask_to_load_the_data_again(version: int) -> None:
    record = {**example(), "schema": f"nirs4all.dataset.v{version}", "schema_version": version}
    with pytest.raises(ValueError, match="load the data again"):
        dataset(record)


def test_the_schema_is_written_once() -> None:
    assert not {"schema", "schema_version", "target_mask"} & set(dataset(example()).to_dict()["dataset"])
    with pytest.raises(ValueError, match="written once"):
        dataset(_changed(schema="nirs4all.multimodal-dataset", schema_version=1))
    with pytest.raises(ValueError, match="Unsupported public dataset schema"):
        dataset(example()["dataset"])


def test_null_is_a_missing_number_in_sources_series_and_targets() -> None:
    record = example()
    series = {
        "source_kind": "ragged_series", "name": "weather", "sample_ids": ["a", "b"], "representation_id": "series_mv", "axes": ["sample", "time", "variable"],
        "array": array("int16", [3, 1], [[4], [None], [6]]), "offsets": array("int64", [3], [0, 2, 3]),
        "time_coordinates": None, "channel_names": None, "time_unit": None, "presence_mask": array("bool", [2], [True, True]),
    }
    record["dataset"]["sources"].append(series)
    record["dataset"].update(y=array("int64", [2, 2], [[1, None], [None, 2]]), target_names=["p", "q"])
    ds = dataset(record)
    nir, weather = ds.multimodal.sources.values()
    assert np.isnan(nir.values).tolist() == [[False, False], [True, False]]
    assert isinstance(weather, RaggedSeriesSource)
    np.testing.assert_array_equal(weather.values.values, [[4.0], [np.nan], [6.0]])
    assert ds.multimodal.target_mask is not None and ds.multimodal.target_mask.tolist() == [[True, False], [False, True]]
    written = ds.to_dict()
    assert written["dataset"]["sources"][0]["array"]["values"] == [[1, 0], [None, 2.5]]
    assert written["dataset"]["sources"][1]["array"] == array("float64", [3, 1], [[4.0], [None], [6.0]])
    assert written["dataset"]["y"] == array("int64", [2, 2], [[1, None], [None, 2]])
    assert dataset(json.loads(json.dumps(written, allow_nan=False))).to_dict() == written


def test_null_cells_do_not_hide_a_wrong_cell() -> None:
    record = example()
    record["dataset"]["sources"][0]["array"] = array("int8", [2, 2], [[1, 300], [None, 2]])
    with pytest.raises(ValueError, match="outside dtype int8"):
        dataset(record)
    record["dataset"]["sources"][0]["array"] = array("float64", [2, 2], [[1, {"nonfinite": "nan"}], [None, 2]])
    with pytest.raises(ValueError, match="a missing value is null"):
        dataset(record)
    record["dataset"]["sources"][0]["array"] = array("bool", [2, 2], [[True, False], [None, True]])
    with pytest.raises(ValueError, match="booleans"):
        dataset(record)


def test_a_target_mask_only_withholds_labels() -> None:
    y = array("<U4", [2], ["low", None])
    withheld = dataset(_changed(y=y, task_type="classification", target_mask=array("bool", [2], [False, False])))
    assert withheld.to_dict()["dataset"]["y"]["values"] == [None, None]
    assert dataset(_changed(y=y, task_type="classification")).target_cells() == [["low"], [None]]
    with pytest.raises(ValueError, match="marks a missing or non-finite label as observed"):
        dataset(_changed(y=y, target_mask=array("bool", [2], [True, True])))


def test_host_labels_that_are_missing_were_not_measured() -> None:
    for y in ([1.0, float("nan")], [1, None], ["low", None]):
        assert dataset({"spectra": [[1.0], [float("nan")]]}, y=y, sample_ids=["a", "b"]).target_cells() == [[y[0]], [None]]


def test_notes_are_kept_beside_the_data() -> None:
    record = example()
    record.update(numbered_rows=["a", "b"], declared_columns={"sample_id": "site"}, parent={"dataset": "0" * 64, "rows": [4, "b"]})
    record["dataset"].update(unnamed_targets=True, counted_targets=True)
    record["dataset"]["sources"][0]["counted"] = True
    written = dataset(record).to_dict()
    assert {key: written[key] for key in ("numbered_rows", "declared_columns", "parent")} == {key: record[key] for key in ("numbered_rows", "declared_columns", "parent")}
    assert written["dataset"]["unnamed_targets"] and written["dataset"]["counted_targets"] and written["dataset"]["sources"][0]["counted"]
    part = dataset(record).take(["b"]).to_dict()
    assert part["numbered_rows"] == ["b"] and part["parent"]["rows"] == ["b"]


def _copied(**changes: object) -> Dataset:
    options = {"y": [5.0, 5.0, 6.0], "sample_ids": ["a", "b", "c"], "copy_of": [None, "a", None], "fold_ids": ["f0", "f0", "f1"], **changes}
    return dataset({"spectra": [[1.0], [2.0], [3.0]]}, **options)


def test_a_copy_trains_with_the_row_that_it_copies() -> None:
    ds = _copied()
    assert ds.origin_ids == ("a", "a", "c")
    assert dataset(ds.to_dict()).copy_of == (None, "a", None)
    assert "copy_of" not in _copied(copy_of=[None, None, None]).to_dict()


@pytest.mark.parametrize(("changes", "message"), [
    ({"copy_of": [None, "a"]}, "one sample ID or null for each sample"),
    ({"copy_of": [None, 1, None], "origin_ids": ["a", "a", "c"]}, "sample IDs or null"),
    ({"copy_of": [None, "x", None]}, "`b` is a copy of `x`, which is not a sample"),
    ({"copy_of": [None, "a", "b"], "origin_ids": ["a", "a", "a"]}, "`c` is a copy of `b`, which is a copy too"),
    ({"partitions": ["train", "test", "train"], "fold_ids": None}, "`b` is in the partition `test`"),
    ({"origin_ids": ["a", "b", "c"]}, "has another origin"),
    ({"fold_ids": ["f0", "f1", "f1"]}, "has another fold"),
    ({"y": [5.0, 6.0, 6.0]}, "has another target"),
])
def test_copies_refuse_what_the_owner_refuses(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _copied(**changes)
