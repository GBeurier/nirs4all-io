# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Values that reach the dataset for each way to write a configuration."""

import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import nirs4all_io as nio


@pytest.fixture
def files(tmp_path):
    texts = {
        "x": "1000;1100;1200\n1;2;3\n4;5;6\n7;8;9\n",
        "y": "y\n1.5\n2.5\n3.5\n",
        "m": "id\na\nb\nc\n",
        "xt": "1000;1100;1200\n10;11;12\n",
        "yt": "y\n4.5\n",
        "mt": "id\nd\n",
    }
    for name, text in texts.items():
        (tmp_path / f"{name}.csv").write_text(text)
    return {name: str(tmp_path / f"{name}.csv") for name in texts}


def _load(config):
    return nio.load(config, target="dataset_package").to_assembled()


def test_alias_keys_carry_the_same_data_and_parameters(files):
    data = _load(
        {
            "data_name": "alias_dataset",
            "ml_task": "regression",
            "cal_features": files["x"],
            "fit_targets": files["y"],
            "calibration_metadata": files["m"],
            "eval_spectra": files["xt"],
            "holdout_labels": files["yt"],
            "predict_meta": files["mt"],
            "cal_features_config": {"header_unit": "nm"},
            "global_loading_options": {"delimiter": ";"},
            "eval_settings": {"header_unit": "cm-1"},
            "aggregation_column": "id",
            "aggregation_strategy": "median",
            "repeat_column": "id",
        }
    )

    train, test = data.blocks["train"], data.blocks["test"]
    assert (data.name, data.task_type, data.repetition) == ("alias_dataset", "regression", "id")
    assert (data.aggregate["by"], data.aggregate["method"]) == ("id", "median")
    assert train.X[0].tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert train.y.ravel().tolist() == [1.5, 2.5, 3.5]
    assert list(train.metadata["id"]) == ["a", "b", "c"]
    assert test.X[0].tolist() == [[10, 11, 12]]
    assert test.y.ravel().tolist() == [4.5]
    assert list(test.metadata["id"]) == ["d"]
    assert (train.header_units, test.header_units) == (["nm"], ["cm-1"])


def test_a_key_and_its_alias_with_another_file_are_refused(files):
    with pytest.raises(ValueError, match="names its data in two ways: 'test_x' beside 'X_test'"):
        _load({"train_x": files["x"], "test_x": files["xt"], "X_test": files["x"]})


def test_data_named_in_two_ways_is_refused(files):
    source = {"id": "x", "role": "features", "input": files["x"]}
    with pytest.raises(ValueError, match="names its data in two ways: 'files' beside 'train_x'"):
        _load({"train_x": files["x"], "files": [files["xt"]]})
    with pytest.raises(ValueError, match="names its data in two ways: 'sources' beside 'test_x', 'train_y'"):
        _load({"sources": [source], "train_y": files["y"], "test_x": files["xt"]})


@pytest.mark.parametrize(
    ("levels", "unit"),
    [
        ({"header_unit": "nm"}, "nm"),
        ({"global_params": {"header_unit": "nm"}}, "nm"),
        ({"global_params": {"header_unit": "nm"}, "train_params": {"header_unit": "cm-1"}}, "cm-1"),
        (
            {
                "global_params": {"header_unit": "nm"},
                "train_params": {"header_unit": "cm-1"},
                "train_x_params": {"header_unit": "index"},
            },
            "index",
        ),
        ({"global_params": {"header_unit": "none"}}, "none"),
        ({"global_params": {"header_unit": "text"}}, "text"),
    ],
)
def test_the_most_specific_parameter_wins(files, levels, unit):
    block = _load({"train_x": files["x"], **levels}).blocks["train"]

    assert block.header_units == [unit]
    assert block.X[0].tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]


def test_parsing_parameters_of_one_partition_leave_the_other_alone(tmp_path, files):
    other = tmp_path / "comma.csv"
    other.write_text("1000\t1100\t1200\n1,5\t2,5\t3,5\n")
    data = _load(
        {
            "train_x": files["x"],
            "test_x": str(other),
            "global_params": {"delimiter": ";"},
            "test_x_params": {"delimiter": "\t", "decimal_separator": ","},
        }
    )

    assert data.blocks["train"].X[0].tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert data.blocks["test"].X[0].tolist() == [[1.5, 2.5, 3.5]]


@pytest.mark.parametrize("scope", ["global_params", "train_params"])
def test_a_declared_signal_type_keeps_targets_and_metadata(files, scope):
    config = {"train_x": files["x"], "train_y": files["y"], "train_group": files["m"]}
    block = _load({**config, scope: {"signal_type": "absorbance"}}).blocks["train"]

    assert block.signal_types == ["absorbance"]
    assert block.y.ravel().tolist() == [1.5, 2.5, 3.5]
    assert list(block.metadata["id"]) == ["a", "b", "c"]


def test_filters_split_one_file_into_spectra_and_target(files):
    path = files["x"]
    filtered = {
        "train_x": path,
        "train_x_filter": [0, 1],
        "train_y": path,
        "train_y_filter": [2],
    }
    for config in (filtered, {"train_x": path, "train_y_filter": [2]}):
        block = _load(config).blocks["train"]
        assert block.X[0].tolist() == [[1, 2], [4, 5], [7, 8]]
        assert block.y.ravel().tolist() == [3, 6, 9]


@pytest.mark.parametrize("suffix", ["json", "yaml", "yml"])
def test_a_configuration_file_gives_its_values_and_its_name(tmp_path, files, suffix):
    config = {
        "train_x": "x.csv",
        "train_y": "y.csv",
        "train_group": "m.csv",
        "task_type": "regression",
        "aggregate": "id",
    }
    text = json.dumps(config) if suffix == "json" else "".join(f"{key}: {value}\n" for key, value in config.items())
    path = tmp_path / f"wheat.{suffix}"
    path.write_text(text)

    data = _load(str(path))

    assert (data.name, data.task_type, data.aggregate["by"]) == ("wheat", "regression", "id")
    assert data.blocks["train"].X[0].tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert data.blocks["train"].y.ravel().tolist() == [1.5, 2.5, 3.5]


@pytest.mark.parametrize("exclude_outliers", [False, True])
@pytest.mark.parametrize("form", ["dict", "json", "yaml"])
def test_every_setting_of_the_dataset_is_kept(tmp_path, files, form, exclude_outliers):
    config = {
        "name": "wheat",
        "task_type": "regression",
        "train_x": files["x"],
        "train_y": files["y"],
        "train_group": files["m"],
        "repetition": "id",
        "aggregate": "id",
        "aggregate_method": "median",
        "aggregate_exclude_outliers": exclude_outliers,
        "signal_type": "absorbance",
        "folds": [{"train": [0, 2], "val": [1]}],
    }
    if form != "dict":
        path = tmp_path / f"other.{form}"
        path.write_text(json.dumps(config))
        config = str(path)

    data = _load(config)

    assert (data.name, data.task_type, data.repetition) == ("wheat", "regression", "id")
    assert (data.aggregate["by"], data.aggregate["method"]) == ("id", "median")
    assert data.aggregate["exclude_outliers"] is exclude_outliers
    assert data.blocks["train"].signal_types == ["absorbance"]
    assert [(list(train), list(held_out)) for train, held_out in data.folds] == [([0, 2], [1])]


def test_files_may_be_given_as_path_objects(files):
    paths = {name: Path(path) for name, path in files.items()}
    train = _load({"train_x": [paths["x"], paths["y"]], "train_y": paths["y"]}).blocks["train"]

    assert [x.tolist() for x in train.X] == [[[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1.5], [2.5], [3.5]]]
    assert train.y.ravel().tolist() == [1.5, 2.5, 3.5]


@pytest.mark.parametrize("position", [0, 1, 2])
def test_the_parameters_of_one_source_stay_with_it(files, position):
    params = [{}, {}, {}]
    params[position] = {"header_unit": "nm", "signal_type": "reflectance"}
    data = _load(
        {
            "train_x": [files["x"]] * 3,
            "test_x": [files["xt"]] * 3,
            "train_x_params": params,
            "test_x_params": params,
        }
    )

    for block in data.blocks.values():
        assert block.header_units == ["nm" if i == position else "text" for i in range(3)]
        assert block.signal_types == ["reflectance" if i == position else None for i in range(3)]


def test_the_parameters_of_every_scope_add_up(tmp_path):
    path = tmp_path / "bare.csv"
    path.write_text("1,5|2,5\n3,5|4,5\n")
    config = {
        "train_x": str(path),
        "global_params": {"delimiter": "|", "decimal_separator": "."},
        "train_params": {"decimal_separator": ","},
        "train_x_params": {"has_header": False},
    }

    # Without any one of the three scopes, the values are different.
    assert _load(config).blocks["train"].X[0].tolist() == [[1.5, 2.5], [3.5, 4.5]]


@pytest.mark.parametrize("form", ["dict", "json"])
@pytest.mark.parametrize(
    ("layout", "message"),
    [
        ({"files": []}, "must be a nonempty list"),
        ({"files": [{"partition": "train"}]}, "has no 'path'"),
        ({"variations": [{"name": "raw"}]}, "names no file"),
        ({"folder": "absent"}, "does not exist"),
        ({"sources": [{"name": "NIR", "train_x": "x.csv", "link_by": "id"}]}, "'link_by' is not applied"),
        ({"sources": [{}]}, "names no file"),
    ],
)
def test_a_short_form_that_is_incomplete_is_refused(tmp_path, files, layout, message, form):
    if form == "json":
        path = tmp_path / "layout.json"
        path.write_text(json.dumps(layout))
        layout = str(path)

    with pytest.raises(ValueError, match=message):
        _load(layout)


def test_a_written_name_wins_over_the_file_name(tmp_path, files):
    path = tmp_path / "file.json"
    path.write_text(json.dumps({"name": "wheat", "train_x": "x.csv"}))

    assert _load(str(path)).name == "wheat"


@pytest.mark.parametrize("as_yaml", [False, True])
@pytest.mark.parametrize("key", ["partition", "partitions"])
@pytest.mark.parametrize(
    "split",
    [
        {"train": [0, 2], "test": [1]},
        {"column": "set", "train_values": ["cal"], "test_values": ["val"]},
        {"test_size": 0.25, "random_state": 123},
    ],
)
def test_a_split_beside_training_files_is_refused(tmp_path, files, split, key, as_yaml):
    config = {"train_x": files["x"], "train_y": files["y"], key: split}
    if as_yaml:
        path = tmp_path / "dataset.yaml"
        path.write_text(json.dumps(config))
        config = str(path)

    with pytest.raises(ValueError, match="partition"):
        _load(config)


def test_compressed_files_of_a_folder_keep_their_partition(tmp_path):
    with gzip.open(tmp_path / "Xcal.csv.gz", "wt") as file:
        file.write("1000;1100\n1;2\n3;4\n")
    with zipfile.ZipFile(tmp_path / "Xval.csv.zip", "w") as archive:
        archive.writestr("X.csv", "1000;1100\n5;6\n")

    blocks = _load(str(tmp_path)).blocks

    assert blocks["train"].X[0].tolist() == [[1, 2], [3, 4]]
    assert blocks["test"].X[0].tolist() == [[5, 6]]


@pytest.mark.parametrize("header", ["CoffeeType", "class", "label", "target"])
def test_the_header_of_a_label_file_is_not_a_sample(tmp_path, header):
    (tmp_path / "Xcal.csv").write_text("1000;1100\n1;2\n3;4\n5;6\n7;8\n")
    (tmp_path / "Ycal.csv").write_text(f"{header}\nTauro\nTauro\nRenzo\nTorino\n")

    block = _load(str(tmp_path)).blocks["train"]

    assert block.y_headers == [header]
    assert block.y.ravel().tolist() == ["Tauro", "Tauro", "Renzo", "Torino"]


def test_a_single_file_is_a_training_table(files):
    blocks = _load(files["x"]).blocks

    assert list(blocks) == ["train"]
    assert blocks["train"].X[0].tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]


def test_missing_paths_and_empty_folders_are_named(tmp_path):
    (tmp_path / "empty").mkdir()
    for config, message in (
        (str(tmp_path / "absent"), "there is no file .*absent"),
        (str(tmp_path / "absent.json"), "there is no file .*absent.json"),
        (str(tmp_path / "absent.yaml"), "there is no file .*absent.yaml"),
        ({"train_x": str(tmp_path / "absent.csv")}, "not found.*absent.csv"),
        ({"test_x": str(tmp_path / "absent.csv")}, "not found.*absent.csv"),
        (str(tmp_path / "empty"), "no dataset files"),
    ):
        with pytest.raises(ValueError, match=message):
            _load(config)


def test_words_for_missing_values_can_be_metadata_categories(tmp_path, files):
    path = tmp_path / "words.csv"
    path.write_text("treatment;country\nNone;NA\nnull;DE\nx;FR\n")
    config = {
        "train_x": files["x"],
        "train_group": str(path),
        "train_group_params": {"keep_default_na": False, "na_values": []},
    }

    metadata = _load(config).blocks["train"].metadata

    assert list(metadata["treatment"]) == ["None", "null", "x"]
    assert list(metadata["country"]) == ["NA", "DE", "FR"]


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("empty.json", "", "invalid JSON"),
        ("null.json", "null", "must be a mapping"),
        ("list.json", '["a", "b"]', "must be a mapping"),
        ("syntax.json", '{\n "k": 1\n "m": 2\n}', "line 3"),
        ("empty.yaml", "", "must be a mapping"),
        ("null.yaml", "~", "must be a mapping"),
        ("list.yaml", "- a\n- b\n", "must be a mapping"),
        ("syntax.yaml", "k: v\n  bad: true", "line 2"),
    ],
)
def test_a_configuration_file_that_is_no_mapping_is_refused(tmp_path, name, text, message):
    path = tmp_path / name
    path.write_text(text)

    with pytest.raises(Exception, match=message):
        nio.load(str(path))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"task_type": "invalid"}, "task_type: 'invalid'"),
        ({"global_params": {"header_unit": "bad"}}, "header_unit: 'bad'"),
        ({"global_params": {"signal_type": "bad"}}, "signal_type: 'bad'"),
        ({"aggregate": "id", "aggregate_method": "bad"}, "aggregate.method: 'bad'"),
        (
            {"global_params": {"na": {"policy": "replace", "fill": {"method": "interpolate"}}}},
            "na.fill.method: 'interpolate' is not valid",
        ),
    ],
)
def test_an_unknown_value_is_refused_with_its_key(files, extra, message):
    with pytest.raises(ValueError, match=message):
        _load({"train_x": files["x"], **extra})


@pytest.mark.parametrize("config", [{}, {"task_type": "regression"}, {"sources": []}])
def test_a_configuration_without_data_is_refused(config):
    with pytest.raises(ValueError, match="at least one source"):
        _load(config)


def test_the_water_band_is_found_on_an_axis_in_wavenumbers(tmp_path):
    wavenumbers = np.linspace(4200, 11000, 341)
    in_band = np.abs(1e7 / wavenumbers - 1450) < 25
    scores = {}
    for name, inside in (("dip", 0.2), ("flat", 0.6), ("peak", 0.95)):
        spectra = np.where(in_band, inside, 0.6) + np.linspace(0, 0.001, 8)[:, None]
        folder = tmp_path / name
        folder.mkdir()
        frame = pd.DataFrame(spectra, columns=[f"{value:.4f}" for value in wavenumbers])
        frame.to_csv(folder / "Xcal.csv", sep=";", index=False)
        plan = nio.infer(str(folder))
        assert plan["axis"]["unit"] == "cm-1"
        scores[name] = plan.signal_type["score"]

    # Water lowers a reflectance and raises an absorbance.
    assert scores["dip"] > scores["flat"] > scores["peak"]


def test_yaml_rows_and_settings_match_native_reader(tmp_path, files):
    path = tmp_path / "wheat.yaml"
    path.write_text("name: 001\ntrain_x: x.csv\nglobal_params: {na_values: [12:30, 2024-01-02, no, -99]}\n")
    expected, values, _ = nio._native.load_rows({"input": str(path)})
    rows, matrices = nio.load_rows(path)
    assert rows == expected
    assert matrices[0].tobytes() == values[0]


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_config_base_and_limits_apply_together(tmp_path, suffix):
    base = tmp_path / "data"
    base.mkdir()
    x = base / "x.csv"
    x.write_text("1000;1100\n1;2\n3;4\n")
    path = tmp_path / f"wheat.{suffix}"
    path.write_text('{"train_x": "x.csv"}')
    total = path.stat().st_size + x.stat().st_size
    for load in (nio.load, nio.load_rows):
        load(path, base_dir=base, limits={"max_total_bytes": total})
        with pytest.raises(ValueError, match="limit"):
            load(path, base_dir=base, limits={"max_total_bytes": total - 1})


def test_dataset_documents_keep_the_same_envelope_in_text_and_files(tmp_path):
    from nirs4all_io.dataset_facade import load_dataset_document

    expected = {"dataset": {"name": "001", "on": "no"}}
    for suffix, text in [("json", json.dumps(expected)), ("yaml", "dataset: {name: 001, on: no}")]:
        path = tmp_path / f"document.{suffix}"
        path.write_text(text)
        for source in (text, path, str(path)):
            assert load_dataset_document(source) == expected
