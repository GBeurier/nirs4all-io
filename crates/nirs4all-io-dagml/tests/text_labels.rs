// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Text classes when each partition has its own files.

use std::collections::HashMap;

use nirs4all_io_core::materialize::{
    assemble_in_memory, AssembledDataset, InMemorySource, SourcePayload,
};
use nirs4all_io_core::spec::DatasetSpec;
use nirs4all_io_dagml::{preflight_identity, to_dag_ml_data};
use serde_json::json;

fn load(test_labels: [&str; 2]) -> AssembledDataset {
    let source = |name: &str| {
        json!({"id": name, "input": name, "partition": name, "role": "mixed", "key": "id",
               "columns": {"metadata": "id", "targets": "label", "features": ["1000", "1100"]}})
    };
    let spec = DatasetSpec::from_value(&json!({
        "task_type": "binary", "params": {"delimiter": ";"},
        "sample_index": {"by": "id", "key": "id"},
        "sources": [source("train"), source("test")],
    }))
    .unwrap();
    let train = "id;1000;1100;label\ns1;1;2;wheat\ns2;3;4;barley\ns3;5;6;wheat\n";
    let [first, second] = test_labels;
    let test = format!("id;1000;1100;label\ns4;7;8;{first}\ns5;9;10;{second}\n");
    let files = [("train", train.to_string()), ("test", test)].map(|(name, text)| InMemorySource {
        name: name.into(),
        payload: SourcePayload::Bytes(text.into_bytes()),
    });
    assemble_in_memory(&spec, &files, &HashMap::new(), None).unwrap()
}

/// Class numbers follow the first appearance in each partition.
fn labels(data: &AssembledDataset, partition: &str) -> Vec<String> {
    let block = &data.blocks[partition];
    let classes = &block.y_categorical["label"]["categories"];
    let codes = &block.y.as_ref().unwrap().data;
    codes
        .iter()
        .map(|code| classes[*code as usize].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn a_test_file_may_meet_the_classes_in_another_order() {
    let data = load(["barley", "wheat"]);
    assert_eq!(labels(&data, "train"), ["wheat", "barley", "wheat"]);
    assert_eq!(labels(&data, "test"), ["barley", "wheat"]);
    preflight_identity(&data).unwrap();
    to_dag_ml_data(&data).unwrap();
}

#[test]
fn text_and_numeric_targets_are_not_mixed_between_partitions() {
    let error = preflight_identity(&load(["0", "1"])).unwrap_err();
    assert!(
        error.to_string().contains("target layout differs"),
        "{error}"
    );
}
