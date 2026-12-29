"""Public dataset identity, folds and host-array construction contracts."""
import hashlib
import json
import pickle
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from nirs4all_io import matrix_dataset_package
from nirs4all_io.public_content import dataset_content_bytes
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
        dataset({'spectra': [[float('nan')]]}, sample_ids=['a'])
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
    record = deepcopy(shared["record"])
    record["dataset"]["metadata"] = metadata
    return record


def test_metadata_columns_match_the_shared_record_and_package() -> None:
    shared = json.loads((Path(__file__).parent / "fixtures/dataset-metadata-v1.json").read_text(encoding="utf-8"))
    record = _with_metadata(shared, shared["metadata"])
    for name, value in (("without", shared["record"]), ("with", record)):
        assert hashlib.sha256(dataset_content_bytes(value)).hexdigest() == shared["content_sha256"][name]
    assert "metadata" not in dataset(shared["record"]).to_dict()["dataset"]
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
