// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! `train_x_params` as a list gives each file its own loading parameters.

use nirs4all_io::core::materialize::AssembledDataset;
use nirs4all_io::core::spec::{normalize_to_spec_dict, DatasetSpec};
use nirs4all_io::materialize::assemble;
use serde_json::{json, Value};

/// Load a dot-decimal file, a comma-decimal file and a file without a header.
fn load(config: Value) -> Result<AssembledDataset, String> {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in [
        ("dot.csv", "1000;1100\n1;2\n3;4\n5;6\n"),
        ("comma.csv", "a;b\n1,5;2,5\n3,5;4,5\n5,5;6,5\n"),
        ("bare.csv", "9;8\n7;6\n5;4\n"),
    ] {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    let spec = normalize_to_spec_dict(&config)
        .and_then(|spec| DatasetSpec::from_value(&spec))
        .map_err(|error| error.to_string())?;
    assemble(&spec, dir.path()).map_err(|error| error.to_string())
}

#[test]
fn each_file_is_read_with_its_own_parameters() {
    let data = load(json!({
        "train_x": ["dot.csv", "comma.csv", "bare.csv"],
        "train_params": {"delimiter": ";"},
        "train_x_params": [{}, {"decimal_separator": ","}, {"has_header": false}],
    }))
    .unwrap();
    let x = &data.blocks["train"].x;
    assert_eq!(x[0].data, [1., 2., 3., 4., 5., 6.]);
    assert_eq!(x[1].data, [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]);
    assert_eq!(x[2].data, [9., 8., 7., 6., 5., 4.]);
}

#[test]
fn one_mapping_is_used_for_every_file() {
    let data = load(json!({
        "train_x": ["dot.csv", "comma.csv"],
        "train_x_params": {"delimiter": ";", "decimal_separator": ","},
    }))
    .unwrap();
    assert_eq!(data.blocks["train"].x[1].data[0], 1.5);
}

#[test]
fn a_list_of_another_length_is_refused() {
    let error = load(json!({
        "train_x": ["dot.csv", "comma.csv"],
        "train_x_params": [{"delimiter": ";"}],
    }))
    .expect_err("comma.csv has no parameters");
    assert!(
        error.contains("one mapping for each feature file"),
        "{error}"
    );
}

/// R writes an empty `list()` as `[]`.
#[test]
fn empty_parameters_take_the_defaults() {
    for params in [json!([]), json!({})] {
        let source = json!({"id": "x", "role": "features", "input": "dot.csv",
            "partition": "train", "params": params});
        let data = load(json!({"sources": [source]})).unwrap();
        let x = &data.blocks["train"].x[0].data;
        assert_eq!(x, &[1., 2., 3., 4., 5., 6.], "{params}");
        let data = load(json!({"train_x": "dot.csv", "train_params": params,
            "train_x_params": params}))
        .unwrap();
        let x = &data.blocks["train"].x[0].data;
        assert_eq!(x, &[1., 2., 3., 4., 5., 6.], "{params}");
    }
    let error = load(
        json!({"sources": [{"id": "x", "role": "features", "input": "dot.csv",
        "partition": "train", "params": [{"delimiter": ";"}]}]}),
    )
    .expect_err("a source has one mapping");
    assert!(error.contains("params must be a mapping"), "{error}");
}
