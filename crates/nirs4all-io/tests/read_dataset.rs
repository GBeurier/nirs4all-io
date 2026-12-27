// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The dataset of a run from files, a folder, a configuration or arrays, by one request.
use std::path::Path;

use nirs4all_io::core::dataset_item::DatasetItem;
use nirs4all_io::read_dataset::{read_dataset, DatasetRequest};
use serde_json::{json, Value};

fn read(request: Value) -> Result<DatasetItem, String> {
    let request: DatasetRequest = serde_json::from_value(request).unwrap();
    read_dataset(request).map_err(|error| error.message)
}

fn data(item: &DatasetItem) -> &Value {
    &item.item["dataset"]["dataset"]
}

fn write(dir: &Path, files: &[(&str, &str)]) {
    for (name, text) in files {
        std::fs::write(dir.join(name), text).unwrap();
    }
}

const FILES: [(&str, &str); 4] = [
    ("Xcal.csv", "1000;1010\n0.1;0.2\n0.3;0.4\n0.5;0.6\n"),
    ("Ycal.csv", "protein\n1.5\n2.5\n3.5\n"),
    ("Xval.csv", "1000;1010\n0.7;0.8\n"),
    ("Yval.csv", "protein\n4.5\n"),
];

#[test]
fn a_folder_its_configuration_and_its_file_give_the_same_dataset() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &FILES);
    let config = json!({
        "train_x": "Xcal.csv", "train_y": "Ycal.csv", "test_x": "Xval.csv", "test_y": "Yval.csv",
        "global_params": {"delimiter": ";"},
    });
    write(
        dir.path(),
        &[
            ("corn.json", &config.to_string()),
            (
                "corn.yaml",
                "train_x: Xcal.csv\ntrain_y: Ycal.csv\ntest_x: Xval.csv\ntest_y: Yval.csv\nglobal_params: {delimiter: ';'}\n",
            ),
        ],
    );
    let rows = json!({"name": "corn"});
    let given = |input: Value| read(json!({"input": input, "rows": rows})).unwrap();
    let written = read(json!({"input": config, "base_dir": dir.path(), "rows": rows})).unwrap();
    let made = data(&written);
    assert_eq!(
        made["sources"][0]["array"]["values"],
        json!([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
    );
    assert_eq!(made["y"]["values"], json!([1.5, 2.5, 3.5, 4.5]));
    assert_eq!(
        made["partitions"]["values"],
        json!(["train", "train", "train", "test"])
    );
    for file in ["corn.json", "corn.yaml"] {
        assert_eq!(data(&given(json!(dir.path().join(file)))), made, "{file}");
    }
    let folder = tempfile::tempdir().unwrap();
    write(folder.path(), &FILES);
    let folder = given(json!(folder.path()));
    assert_eq!(data(&folder)["y"], made["y"]);
    // A file names its dataset.
    let named = read(json!({"input": dir.path().join("corn.yaml")})).unwrap();
    assert_eq!(data(&named)["name"], "corn");
}

#[test]
fn one_table_has_the_column_of_its_target() {
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        &[(
            "wheat.csv",
            "1100,1102,protein\n0.1,0.2,9.5\n0.3,0.4,10.5\n",
        )],
    );
    let request = json!({
        "input": dir.path().join("wheat.csv"), "target": "protein",
        "rows": {"task_type": "regression", "groups": ["a", "b"], "sample_ids": ["p", "q"]},
    });
    let made = read(request).unwrap();
    let made = data(&made);
    assert_eq!(made["name"], "wheat");
    assert_eq!(made["y"]["values"], json!([9.5, 10.5]));
    assert_eq!(made["sources"][0]["array"]["shape"], json!([2, 2]));
    assert_eq!(made["sample_ids"], json!(["p", "q"]));
    assert_eq!(made["groups"]["values"], json!(["a", "b"]));
}

#[test]
fn keys_without_effect_and_half_a_validation_are_said() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &FILES);
    let config = json!({"train_x": "Xcal.csv", "train_y": "Ycal.csv", "colour": "red", "_note": 1});
    let read_config = |config: Value| read(json!({"input": config, "base_dir": dir.path()}));
    let made = read_config(config.clone()).unwrap();
    assert!(made.warnings[0].contains("'colour'") && !made.warnings[0].contains("_note"));
    let mut half = config;
    half["val_x"] = json!("Xval.csv");
    let refused = read_config(half).unwrap_err();
    assert!(refused.contains("both val_x and val_y"), "{refused}");
}

#[test]
fn arrays_without_a_name_get_one() {
    let name = |rows: Value| {
        let made = read(json!({"matrices": [[[1, 2]]], "rows": rows})).unwrap();
        data(&made)["name"].clone()
    };
    assert_eq!(name(json!({})), "array_dataset");
    assert_eq!(name(json!({"name": ""})), "array_dataset");
    assert_eq!(name(json!({"name": "corn"})), "corn");
}

#[test]
fn a_request_has_files_or_arrays() {
    for (request, expected) in [
        (json!({}), "needs `input`"),
        (json!({"input": "none.csv"}), "there is no file `none.csv`"),
        (
            json!({"input": 3}),
            "is a path, a list of paths or a configuration",
        ),
        (
            json!({"input": "none.csv", "matrices": [[[1]]]}),
            "write `input` or `matrices`",
        ),
        (
            json!({"target": "y", "matrices": [[[1]]]}),
            "`rows.targets`",
        ),
        (
            json!({"input": {"train_x": "a.csv"}, "target": "y"}),
            "`target_column`",
        ),
    ] {
        let found = read(request).unwrap_err();
        assert!(found.contains(expected), "{found}");
    }
}
