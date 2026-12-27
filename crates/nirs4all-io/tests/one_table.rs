// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! One table with names, a target and spectra, as `id;moisture;1000;1010;1020`.
use std::path::Path;

use nirs4all_io::core::dataset_item::DatasetItem;
use nirs4all_io::read_dataset::{read_dataset, DatasetRequest};
use serde_json::{json, Value};

fn read(request: Value) -> Result<DatasetItem, String> {
    let request: DatasetRequest = serde_json::from_value(request).unwrap();
    read_dataset(request).map_err(|error| error.message)
}

/// Read one table with its target `moisture` and the other fields of the request.
fn table(text: &str, more: Value) -> Result<DatasetItem, String> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("wheat.csv"), text).unwrap();
    let mut request = json!({"input": dir.path().join("wheat.csv"), "target": "moisture"});
    let more = more.as_object().unwrap().clone();
    request.as_object_mut().unwrap().extend(more);
    read(request)
}

/// Read a configuration whose files are in one folder.
fn configured(files: &[(&str, &str)], mut config: Value) -> Result<DatasetItem, String> {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    config["delimiter"] = json!(";");
    read(json!({"input": config, "base_dir": dir.path()}))
}

fn data(item: &DatasetItem) -> &Value {
    &item.item["dataset"]["dataset"]
}

fn bands(item: &DatasetItem) -> &Value {
    &data(item)["sources"][0]["array"]["values"]
}

const TEXTS: &str = "id;moisture;1000;1010;1020\nS1;12.5;0.1;0.2;0.3\nS2;13.5;0.4;0.5;0.6\n";
const NUMBERS: &str = "id;moisture;1000;1010;1020\n1;12.5;0.1;0.2;0.3\n2;13.5;0.4;0.5;0.6\n";

#[test]
fn a_column_of_texts_is_metadata_and_a_warning_names_it() {
    let made = table(TEXTS, json!({})).unwrap();
    assert_eq!(bands(&made), &json!([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]));
    assert_eq!(data(&made)["y"]["values"], json!([12.5, 13.5]));
    assert_eq!(data(&made)["metadata"], json!({"id": ["S1", "S2"]}));
    let [warning] = &made.warnings[..] else {
        panic!("{:?}", made.warnings)
    };
    assert!(
        warning.contains("1 column(s) hold text, as 'S1'"),
        "{warning}"
    );
    assert!(warning.ends_with("not as spectra: 'id'"), "{warning}");
}

#[test]
fn dates_and_empty_cells_beside_texts_are_metadata() {
    let text = "day;plot;moisture;1000;1010\n2024-05-01;;12.5;0.1;0.2\n;a;13.5;0.4;0.5\n";
    let made = table(text, json!({})).unwrap();
    let expected = json!({"day": ["2024-05-01", null], "plot": [null, "a"]});
    assert_eq!(data(&made)["metadata"], expected);
    assert_eq!(bands(&made), &json!([[0.1, 0.2], [0.4, 0.5]]));
}

#[test]
fn a_band_without_values_is_missing_and_no_metadata() {
    let text = "id;moisture;1000;1010\nS1;12.5;0.1;\nS2;13.5;0.4;\n";
    let refused = table(text, json!({})).unwrap_err();
    assert!(refused.contains("na_policy"), "{refused}");
}

#[test]
fn the_advice_about_a_text_among_the_spectra_works() {
    // Numbers and texts in one column can be a wrong cell, so the user decides.
    let mixed = TEXTS.replace("S1;", "1;");
    let refused = table(&mixed, json!({})).unwrap_err();
    assert!(refused.contains("column 'id', row 2: 'S2'"), "{refused}");
    assert!(
        refused.contains("name it in 'metadata_columns'"),
        "{refused}"
    );
    assert!(
        refused.contains("in 'metadata' beside 'target'"),
        "{refused}"
    );
    let made = table(&mixed, json!({"metadata": "id"})).unwrap();
    assert_eq!(data(&made)["metadata"], json!({"id": ["1", "S2"]}));
    assert_eq!(bands(&made), &json!([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]));
    assert!(made.warnings.is_empty(), "{:?}", made.warnings);
    // Without a target, a text is refused as before, and the same key keeps it.
    let files = [("wheat.csv", TEXTS)];
    let config = json!({"train_x": "wheat.csv"});
    assert!(configured(&files, config)
        .unwrap_err()
        .contains("'metadata_columns'"));
    let config = json!({"train_x": "wheat.csv", "metadata_columns": ["id", "moisture"]});
    let made = configured(&files, config).unwrap();
    assert_eq!(bands(&made), &json!([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]));
}

#[test]
fn a_wrong_decimal_mark_does_not_make_metadata_of_the_spectra() {
    let text = "moisture;1000;1010\n12.5;0,1;0,2\n13.5;0,4;0,5\n";
    let config = json!({"train_x": "a.csv", "target_column": "moisture", "decimal_separator": "."});
    let refused = configured(&[("a.csv", text)], config).unwrap_err();
    assert!(
        refused.contains("text among the spectra: column '1000'"),
        "{refused}"
    );
}

#[test]
fn a_column_of_numbers_with_a_word_as_its_name_is_a_feature_with_a_warning() {
    let made = table(NUMBERS, json!({})).unwrap();
    assert_eq!(
        bands(&made),
        &json!([[1.0, 0.1, 0.2, 0.3], [2.0, 0.4, 0.5, 0.6]])
    );
    let [warning] = &made.warnings[..] else {
        panic!("{:?}", made.warnings)
    };
    assert!(
        warning.contains("1 column(s) of numbers have a word as their name"),
        "{warning}"
    );
    assert!(warning.contains("wavelengths: 'id';"), "{warning}");
    // The form that the warning names.
    let made = table(NUMBERS, json!({"metadata": ["id"]})).unwrap();
    assert_eq!(bands(&made), &json!([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]));
    assert_eq!(data(&made)["metadata"], json!({"id": [1, 2]}));
    assert!(made.warnings.is_empty(), "{:?}", made.warnings);
}

#[test]
fn words_are_usual_names_in_a_table_of_measurements() {
    let quiet = |text: &str| {
        let made = table(text, json!({})).unwrap();
        assert!(made.warnings.is_empty(), "{:?}", made.warnings);
    };
    quiet("moisture;fat;ash;1000\n12.5;1;2;3\n13.5;4;5;6\n");
    // Units and a wavelength that is there twice are no words.
    quiet("moisture;1000nm;1010nm;1020 nm\n12.5;1;2;3\n13.5;4;5;6\n");
    quiet("moisture;1000;1000;1010\n12.5;1;2;3\n13.5;4;5;6\n");
    // The user named the features.
    let config =
        json!({"train_x": "a.csv", "target_column": "moisture", "train_x_filter": [0, 2, 3, 4]});
    let made = configured(&[("a.csv", NUMBERS)], config).unwrap();
    assert!(made.warnings.is_empty(), "{:?}", made.warnings);
}

#[test]
fn the_files_of_the_partitions_share_the_rules_and_the_warnings() {
    let files = [("a.csv", TEXTS), ("b.csv", TEXTS)];
    // A configuration can write the word of a request.
    let config = json!({"train_x": "a.csv", "test_x": "b.csv", "target": "moisture"});
    let made = configured(&files, config.clone()).unwrap();
    assert_eq!(
        data(&made)["metadata"],
        json!({"id": ["S1", "S2", "S1", "S2"]})
    );
    let warnings = made
        .warnings
        .iter()
        .filter(|warning| warning.contains("hold text"));
    let warnings = warnings.collect::<Vec<_>>();
    assert!(
        warnings.len() == 1 && warnings[0].contains("b.csv"),
        "{warnings:?}"
    );
    // A test file can lack a column of metadata, and the training file cannot.
    let mut named = config;
    named["metadata_columns"] = json!("id");
    let without = "moisture;1000;1010;1020\n14.5;0.7;0.8;0.9\n";
    let made = configured(&[("a.csv", NUMBERS), ("b.csv", without)], named.clone()).unwrap();
    assert_eq!(data(&made)["metadata"], json!({"id": [1, 2, null]}));
    let refused = configured(&[("a.csv", without), ("b.csv", NUMBERS)], named).unwrap_err();
    assert!(refused.contains("column name 'id' not found"), "{refused}");
}

#[test]
fn a_column_of_metadata_is_never_a_feature_of_another_file() {
    let config = json!({"train_x": ["a.csv", "b.csv"], "target_column": "moisture", "metadata_columns": ["id"]});
    let made = configured(&[("a.csv", NUMBERS), ("b.csv", NUMBERS)], config).unwrap();
    let sources = data(&made)["sources"].as_array().unwrap();
    assert_eq!(sources.len(), 2);
    for source in sources {
        assert_eq!(source["array"]["shape"], json!([2, 3]));
    }
    assert_eq!(data(&made)["metadata"], json!({"id": [1, 2]}));
}

#[test]
fn metadata_columns_beside_other_forms() {
    let config = |more: Value| {
        let mut config = json!({"train_x": "Xcal.csv", "metadata_columns": "id"});
        config
            .as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        configured(&[("Xcal.csv", NUMBERS)], config)
    };
    let made = config(json!({"train_y_filter": [1]})).unwrap();
    assert_eq!(data(&made)["y"]["values"], json!([12.5, 13.5]));
    assert_eq!(bands(&made), &json!([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]));
    let made = config(json!({"train_x_filter": [2, 3]})).unwrap();
    assert_eq!(bands(&made), &json!([[0.1, 0.2], [0.4, 0.5]]));
    assert_eq!(data(&made)["metadata"], json!({"id": [1, 2]}));
    for (more, expected) in [
        (
            json!({"metadata_columns": [0]}),
            "is the name of a column or a list of names, got [0]",
        ),
        (json!({"target_column": "id"}), "both name 'id'; keep one"),
        (
            json!({"train_x": null, "folder": "."}),
            "'metadata_columns' is not read beside 'folder'",
        ),
        (
            json!({"train_x": null, "sources": [{"id": "a", "role": "features", "input": "Xcal.csv"}]}),
            "metadata_columns is not read beside sources",
        ),
    ] {
        let refused = config(more).unwrap_err();
        assert!(refused.contains(expected), "{refused}");
    }
}

#[test]
fn the_request_says_where_metadata_belongs() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| Path::new(dir.path()).join(name);
    std::fs::write(path("wheat.csv"), NUMBERS).unwrap();
    for (request, expected) in [
        (
            json!({"input": path("wheat.csv"), "metadata": "id"}),
            "beside `target`",
        ),
        (
            json!({"input": {"train_x": path("wheat.csv")}, "metadata": "id"}),
            "`metadata_columns`",
        ),
        (
            json!({"metadata": "id", "matrices": [[[1]]]}),
            "`rows.metadata`",
        ),
    ] {
        let refused = read(request).unwrap_err();
        assert!(refused.contains(expected), "{refused}");
    }
}
