// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A configuration that names the same data in two ways is refused. The cases are
//! shared with the Python oracle (`tests/test_config_conflicts.py`).

use nirs4all_io_core::spec::{normalize_to_spec_dict, DatasetSpec};
use serde_json::Value;

#[test]
fn conflict_vectors_give_the_same_message_as_the_oracle() {
    let vectors: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/config_conflict_vectors.json"
    ))
    .unwrap();
    for case in vectors["rows"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let spec =
            normalize_to_spec_dict(&case["config"]).and_then(|spec| DatasetSpec::from_value(&spec));
        match case.get("error").and_then(Value::as_str) {
            Some(message) => assert_eq!(spec.unwrap_err().message, message, "{id}"),
            None => assert!(spec.is_ok(), "{id}: {spec:?}"),
        }
    }
}
