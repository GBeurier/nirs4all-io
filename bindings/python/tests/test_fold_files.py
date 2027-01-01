"""Fold files and class names through the installed binding."""

import json

import numpy as np
import pytest

import nirs4all_io as nio

FOLDS = [([0, 1, 2], [3, 4]), ([3, 4], [0, 1, 2])]
RECORDS = [{"train": train, "val": validation} for train, validation in FOLDS]
YAML = "- train: [0, 1, 2]\n  val: [3, 4]\n- train: [3, 4]\n  test: [0, 1, 2]\n"


@pytest.mark.parametrize("name, text", [
    ("folds.csv", "fold_0,fold_1\n0,3\n1,4\n2,\n"),
    ("folds.json", json.dumps(RECORDS)),
    ("folds.txt", "0,1,2\n3,4\n3,4\n0,1,2\n"),
    ("folds.yaml", YAML),
    ("folds.yml", YAML),
])
def test_each_format_gives_the_same_folds(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    assert nio.parse_fold_file(path) == FOLDS
    assert nio.parse_fold_file(str(path), nio.fold_file_format(path)) == FOLDS


def test_a_file_can_name_its_samples(tmp_path):
    path = tmp_path / "folds.csv"
    path.write_text("sample_id,fold\nleaf 2,0\nleaf 1,1\n")
    assert nio.parse_fold_file(path) == [(["leaf 1"], ["leaf 2"]), (["leaf 2"], ["leaf 1"])]
    path.write_text("index,fold\n2,0\n1,1\n")
    assert nio.parse_fold_file(path) == [([1], [2]), ([2], [1])]


def test_refusals(tmp_path):
    with pytest.raises(FileNotFoundError):
        nio.parse_fold_file(tmp_path / "absent.csv")
    other = tmp_path / "folds.xyz"
    other.write_text("0\n1\n")
    assert nio.fold_file_format(other) is None
    with pytest.raises(ValueError, match="cannot infer fold-file format"):
        nio.parse_fold_file(other)
    decimal = tmp_path / "folds.yaml"
    decimal.write_text("- train: [0.5]\n  val: [1]\n")
    with pytest.raises(ValueError, match="must be integers"):
        nio.parse_fold_file(decimal)


@pytest.mark.parametrize("values, task", [
    (np.array(["Tauro", "Renzo", "Tauro"]), "binary"),
    (np.array(["Tauro", "Renzo", "Torino"]), "multiclass"),
    (np.array(["Tauro", None, "Renzo", np.nan, " "], dtype=object), "binary"),
    (np.array(["0", "1", "0"]), "binary"),
    (np.array([0.5, 1.5, None, 2.5], dtype=object), "regression"),
    (np.array([[0.0], [1.0], [np.nan]]), "binary"),
    (np.array([2**63 - 2, 2**63 - 1, 2**63 - 2]), "binary"),
    (np.arange(5, 106), "regression"),
])
def test_class_names_and_numbers(values, task):
    detected, confidence = nio.detect_target_task(values)
    assert detected == task
    assert confidence > 0


@pytest.mark.parametrize("values", [[], [np.nan, np.nan], np.array([None, ""], dtype=object)])
def test_targets_without_a_value_have_no_confidence(values):
    assert nio.detect_target_task(values) == ("regression", 0.0)


def test_yaml_folds_refuse_a_repeated_side(tmp_path):
    path = tmp_path / "folds.yaml"
    path.write_text("- train: [0]\n  train: [2]\n  val: [1]\n")
    with pytest.raises(ValueError, match="duplicate"):
        nio.parse_fold_file(path)
