# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Python gives the cells of a target to the rules of the core, and the bands of an axis."""
import datetime

import numpy as np
import pytest

import nirs4all_io as nio


@pytest.mark.parametrize("cells, expected", [
    ([True, False], [1, 0]), (np.array([b"a", b"b"]), ["a", "b"]), (["a", "", "nan", None], ["a", None, None, None]),
    ([1, "a", 2.5], [1, "a", 2.5]),
])
def test_cells_are_numbers_text_or_none(cells, expected):
    table = nio.target_cells(np.asarray(cells, dtype=None if isinstance(cells, np.ndarray) or isinstance(cells[0], bool) else object))
    assert table.shape == (len(cells), 1) and table[:, 0].tolist() == expected


def test_numbers_and_missing_numbers_stay_an_array_of_numbers():
    table = nio.target_cells(np.array([1.5, None], dtype=object))
    assert table.dtype == float and np.isnan(table[1, 0])
    assert nio.target_cells(np.arange(6, dtype=np.float32).reshape(3, 2)).dtype == np.float32
    with pytest.raises(ValueError, match="3 dimensions"):
        nio.target_cells(np.zeros((2, 2, 2)))


@pytest.mark.parametrize("days", [np.array(["2024-01-31"], "M8[D]"), np.array(["2024-01-31T08"], "M8[us]"), np.array([datetime.datetime(2024, 1, 31, 8), None], dtype=object)])
def test_a_date_with_a_time_is_refused_as_a_target(days):
    with pytest.raises(ValueError, match=r"y\.astype\(str\)"):
        nio.target_cells(days)
    assert nio.target_cells(days.astype(str))[0, 0].startswith("2024-01-31")


@pytest.mark.parametrize("cells", [np.array([1 + 2j, 3]), np.array([1 + 2j, None], dtype=object)])
def test_complex_numbers_are_no_target(cells):
    with pytest.raises(ValueError, match="complex"):
        nio.target_cells(cells)


def test_a_date_names_a_class():
    days = [datetime.date(2024, 1, 31), None, datetime.date(2024, 1, 1)]
    assert nio.target_cells(np.array(days, dtype=object)).ravel().tolist() == ["2024-01-31", None, "2024-01-01"]


def test_labels_that_a_number_would_round_are_refused_and_stay_apart_as_text():
    labels = np.array([2**63 - 2, 2**63 - 1])
    with pytest.raises(ValueError, match="Write names of classes as text"):
        nio.target_cells(labels)
    assert nio.read_targets(labels.astype(str), task="binary")[0].ravel().tolist() == [0, 1]
    assert nio.target_cells([2**53, 1]).dtype == np.int64
    # float64 would join these two classes beside a missing cell.
    for cells in ([2**53, 2**53 + 1, None], [2**53, 2**53 + 1, np.nan], np.array([2**53, 2**53 + 1, None], dtype=object)):
        with pytest.raises(ValueError, match="integers above 2"):
            nio.target_cells(cells)
        with pytest.raises(ValueError, match="integers above 2|not exactly representable"):
            nio.load((np.ones((3, 1)), cells), target="dataset_package")
    assert nio.target_cells([2**53 + 1, "a"]).ravel().tolist() == ["9007199254740993", "a"]


def test_the_classes_of_a_multimodal_dataset_above_2_to_53_are_text():
    names = np.array([2**62 + 1, 2**62 + 2, 2**62 + 1])
    source = nio.TensorSource(np.ones((3, 2)), ["a", "b", "c"], representation_id="tabular_numeric")
    given = {"sample_ids": ["a", "b", "c"], "sources": {"x": source}, "task_type": "classification"}
    with pytest.raises(ValueError, match="target values have integers above .* as text"):
        nio.Dataset(nio.MultimodalDataset(**given, y=names))
    kept = nio.Dataset(nio.MultimodalDataset(**given, y=names.astype(str)))
    assert kept.multimodal.y.ravel().tolist() == [str(name) for name in names]


def test_the_training_gives_the_task_and_the_first_classes():
    numbers, task, warning = nio.read_targets(["c", "a", "b", None], trained=[0, 1])
    assert (task, warning) == ("binary", None)
    np.testing.assert_array_equal(numbers, [[1], [0], [2], [np.nan]])
    numbers, task, _ = nio.read_targets(np.array([[1.5, 2.5], [3.25, 4.0]]))
    assert task == "regression"
    np.testing.assert_array_equal(numbers, [[1.5, 2.5], [3.25, 4.0]])
    numbers, _, warning = nio.read_targets(["1.5", "<LOD"], task="regression")
    assert np.isnan(numbers[1, 0]) and "row 1: '<LOD'" in warning
    with pytest.raises(ValueError, match="abort"):
        nio.read_targets(["1.5", "<LOD"], task="regression", refuse_missing=True)


def test_bands_in_another_unit():
    assert nio.bands_in(["1000", "2000_nm"], "nm", "cm-1") == [10000.0, 5000.0]
    assert nio.band_positions(["fat"]) is None
    with pytest.raises(ValueError, match="declare `header_unit`"):
        nio.bands_in(["1000"], "text", "nm")


def test_numeric_columns_keep_infinity_distinct_from_nan():
    values = np.array([np.inf, np.nan, 1.0])
    numbers, _, _ = nio.read_targets(values, task="regression")
    np.testing.assert_equal(numbers.ravel(), values)
