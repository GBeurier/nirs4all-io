// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A declared split or missing-value policy is applied or refused.
//!
//! When it is ignored, held-out rows silently join the training rows.

use nirs4all_io::api::{load_assembled, Input};
use nirs4all_io::core::materialize::{
    assemble_in_memory, AssembledDataset, InMemorySource, SourcePayload,
};
use nirs4all_io::core::spec::DatasetSpec;
use serde_json::{json, Value};

fn load(config: Value) -> Result<AssembledDataset, String> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("X.csv"), "1000;1100\n1;2\n3;\n5;6\n7;8\n").unwrap();
    std::fs::write(dir.path().join("dataset.json"), config.to_string()).unwrap();
    let path = dir.path().join("dataset.json");
    load_assembled(&Input::Path(path.to_str().unwrap().into()), None, None)
        .map_err(|error| error.to_string())
}

fn spec() -> Value {
    json!({"params": {"delimiter": ";", "na": {"policy": "ignore"}},
           "sources": [{"id": "x", "role": "features", "input": "X.csv"}]})
}

fn legacy() -> Value {
    json!({"train_x": "X.csv", "global_params": {"delimiter": ";", "na": {"policy": "ignore"}}})
}

fn split() -> Value {
    json!({"by": "index", "train": [0, 1], "test": [2, 3]})
}

#[test]
fn rows_declared_as_test_never_train() {
    let mut valid = spec();
    valid["partitions"] = split();
    let data = load(valid).unwrap();
    assert_eq!(data.blocks["test"].x[0].data, [5., 6., 7., 8.]);
    assert_eq!(data.blocks["train"].n_samples, 2);

    // A file already assigned to training cannot be split as well.
    let mut both = spec();
    both["sources"][0]["partition"] = json!("train");
    let mut old_keys = legacy();
    for config in [&mut both, &mut old_keys] {
        config["partitions"] = split();
        let error = load(config.clone()).unwrap_err();
        assert!(error.contains("partitions"), "{error}");
    }
    // `partition` belongs to a source; the split of a dataset is `partitions`.
    for mut config in [spec(), legacy()] {
        for value in [split(), json!({"test_size": 0.25, "random_state": 1})] {
            config["partition"] = value;
            let error = load(config.clone()).unwrap_err();
            assert!(error.contains("'partitions'"), "{error}");
        }
    }
}

#[test]
fn a_label_that_no_partition_names_is_shown() {
    let dir = tempfile::tempdir().unwrap();
    let rows = "set;1000\ntrain;1\nother;2\n;3\nother;4\n";
    std::fs::write(dir.path().join("X.csv"), rows).unwrap();
    let source = json!({"id": "x", "role": "mixed", "input": dir.path().join("X.csv"), "params": {"delimiter": ";"},
        "columns": {"metadata": ["set"], "features": "1000"}});
    let partitions = json!({"by": "column", "column": "set", "train_values": ["train"], "unknown_policy": "error"});
    let spec = json!({"sources": [source], "partitions": partitions});
    let error = load_assembled(&Input::Spec(spec), None, None).unwrap_err();
    let expected = "partitions: unknown values in 'set': 'other', an empty cell";
    assert!(error.message.contains(expected), "{error}");
}

#[test]
fn every_source_belongs_to_a_partition_when_one_declares_it() {
    let mut config = spec();
    config["sources"] = json!([
        {"id": "x", "role": "features", "input": "X.csv", "partition": "train"},
        {"id": "y", "role": "targets", "input": "X.csv"}]);
    let error = load(config).unwrap_err();
    assert!(error.contains("'y' declares no partition"), "{error}");

    // X and y are complete without this metadata: a warning is enough.
    let mut config = spec();
    config["sources"] = json!([
        {"id": "x", "role": "features", "input": "X.csv", "partition": "train"},
        {"id": "m", "role": "metadata", "input": "X.csv"}]);
    let data = load(config).unwrap();
    assert_eq!(data.blocks["train"].n_samples, 4);
    assert!(data.warnings[0].contains("'m' declares no partition"));
}

#[test]
fn a_split_that_selects_no_row_changes_nothing() {
    for (key, value) in [
        ("partition", json!(null)),
        ("partitions", json!({})),
        ("partitions", json!({"by": "files"})),
    ] {
        let mut config = spec();
        config["sources"][0]["partition"] = json!("train");
        config[key] = value;
        assert_eq!(load(config).unwrap().blocks["train"].n_samples, 4, "{key}");
    }
}

#[test]
fn a_folder_with_validation_and_test_files_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    for name in ["Xcal.csv", "Xval.csv", "Xtest.csv"] {
        std::fs::write(dir.path().join(name), "1000;1100\n1;2\n3;4\n").unwrap();
    }
    let path = dir.path().to_str().unwrap().to_string();
    let error = load_assembled(&Input::Path(path), None, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("Xval.csv, Xtest.csv"), "{error}");
}

#[test]
fn the_in_memory_route_refuses_the_same_split() {
    let spec = DatasetSpec::from_value(&json!({
        "sources": [{"id": "x", "role": "features", "input": "x", "partition": "train"}],
        "partitions": split()}))
    .unwrap();
    let source = InMemorySource {
        name: "x".into(),
        payload: SourcePayload::Bytes(b"1000;1100\n1;2\n3;4\n5;6\n7;8\n".to_vec()),
    };
    let error = assemble_in_memory(&spec, &[source], &Default::default(), None).unwrap_err();
    assert!(error.to_string().contains("partitions cannot be applied"));
}

#[test]
fn the_short_policy_names_are_read() {
    let rows = |params: Value| {
        load(json!({"train_x": "X.csv", "delimiter": ";", "global_params": params}))
            .map(|data| data.blocks["train"].x[0].data.clone())
    };
    for removed in [
        json!({"na_policy": "remove_sample"}),
        json!({"na": "remove_sample"}),
    ] {
        assert_eq!(rows(removed).unwrap(), [1., 2., 5., 6., 7., 8.]);
    }
    let fill = |config: Value| json!({"na_policy": "replace", "na_fill_config": config});
    assert_eq!(
        rows(fill(json!({"method": "value", "fill_value": 9}))).unwrap(),
        [1., 2., 3., 9., 5., 6., 7., 8.]
    );
    // A value that IO does not apply is refused, with or without a missing cell.
    for (other, message) in [
        (fill(json!({"method": "mean"})), "'mean' is refused"),
        (
            json!({"na_policy": "drop"}),
            "na.policy: 'drop' is not valid",
        ),
    ] {
        assert!(rows(other).unwrap_err().contains(message));
    }
    let missing = rows(json!({})).unwrap_err();
    assert!(missing.starts_with("source 'train_x': NA values detected"));
}
