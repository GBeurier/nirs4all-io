// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What the reader reports about a source beside its values.

use nirs4all_io::core::spec::{normalize_to_spec_dict, DatasetSpec};
use nirs4all_io::materialize::{assemble, AssembledDataset};
use serde_json::{json, Value};

fn load(files: &[(&str, &str)], config: Value) -> AssembledDataset {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    let spec = normalize_to_spec_dict(&config).unwrap();
    assemble(&DatasetSpec::from_value(&spec).unwrap(), dir.path()).unwrap()
}

#[test]
fn removed_columns_are_reported_with_their_place() {
    let data = load(
        &[("X.csv", "1000;1002;1004\n0.1;;0.3\n0.4;0.5;0.6\n")],
        json!({"train_x": "X.csv", "train_x_params": {"delimiter": ";", "na_policy": "remove_feature"}}),
    );
    assert_eq!(data.blocks["train"].feature_headers[0], ["1000", "1004"]);
    let found = json!({"removed_columns": [[1, "1002"]], "width": 3});
    assert_eq!(data.findings["train_x"], found);
    assert!(
        data.warnings.iter().any(|w| w.contains("removed 1 of 3")),
        "{:?}",
        data.warnings
    );
}

#[test]
fn text_among_the_spectra_is_reported() {
    let data = load(
        &[("X.csv", "id,1000,1002\nS0,0.1,0.2\nS1,0.4,0.5\n")],
        json!({"train_x": "X.csv", "train_x_params": {"delimiter": ","}}),
    );
    let cell = json!({"column": "id", "row": 0, "text": "S0"});
    assert_eq!(data.findings["train_x"]["text_in_features"], cell);
    let clean = load(
        &[("X.csv", "1000,1002\n0.1,0.2\n0.4,0.5\n")],
        json!({"train_x": "X.csv", "train_x_params": {"delimiter": ","}}),
    );
    assert!(clean.findings.is_empty() && clean.warnings.is_empty());
}

#[test]
fn a_sample_that_is_read_as_column_names_is_reported() {
    let spectra = "0.51,0.52,0.47\n0.41,0.42,0.47\n0.39,0.52,0.44\n";
    let load_with = |params: Value| {
        load(
            &[("X.csv", spectra), ("Y.csv", "11.2\n12.5\n10.9\n")],
            json!({"train_x": "X.csv", "train_y": "Y.csv", "global_params": params}),
        )
    };
    let lost = load_with(json!({"delimiter": ","}));
    assert_eq!(
        lost.findings["train_x"]["first_row_looks_like_a_sample"],
        json!({"declared": false})
    );
    let warning = &lost.warnings[0];
    assert!(
        warning.starts_with("X.csv, Y.csv: the first row"),
        "{warning}"
    );
    assert!(warning.contains("has_header: false"), "{warning}");
    let declared = load_with(json!({"delimiter": ",", "has_header": false}));
    assert_eq!(declared.blocks["train"].n_samples, 3);
    assert!(declared.findings.is_empty() && declared.warnings.is_empty());
}

#[test]
fn a_file_that_gives_features_and_targets_is_reported() {
    let table = &[("all.csv", "1000,1002,protein\n0.1,0.2,9\n0.4,0.5,8\n")];
    let params = json!({"delimiter": ","});
    let both = json!({"train_x": "all.csv", "train_y": "all.csv", "global_params": params});
    let data = load(table, both);
    assert!(
        data.warnings[0].starts_with("all.csv: 3 column(s) are features and targets at once"),
        "{:?}",
        data.warnings
    );
    let one = json!({"train_x": "all.csv", "target_column": "protein", "global_params": params});
    assert!(load(table, one).warnings.is_empty());
}
