// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A declared format option is applied or refused, never ignored.

use std::io::Write;

use nirs4all_io::core::spec::{normalize_to_spec_dict, DatasetSpec};
use nirs4all_io::materialize::assemble;
use serde_json::{json, Value};

/// Assemble one text or ZIP source with the given `params.format`.
fn load(input: &str, format: Value) -> Result<Vec<String>, String> {
    load_params(input, json!({"delimiter": ";", "format": format}))
}

/// Assemble one text or ZIP source with the given `params`.
fn load_params(input: &str, params: Value) -> Result<Vec<String>, String> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("b.csv"), "c;d;e\n5;6;7\n8;9;10\n").unwrap();
    let mut archive =
        zip::ZipWriter::new(std::fs::File::create(dir.path().join("two.zip")).unwrap());
    for (name, text) in [
        ("a.csv", "a;b\n1;2\n3;4\n"),
        ("b.csv", "c;d;e\n5;6;7\n8;9;10\n"),
    ] {
        archive
            .start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        archive.write_all(text.as_bytes()).unwrap();
    }
    archive.finish().unwrap();
    let spec = normalize_to_spec_dict(&json!({
        "sources": [{"id": "x", "role": "features", "input": input, "params": params}],
    }));
    assemble(&DatasetSpec::from_value(&spec).unwrap(), dir.path())
        .map(|data| data.blocks["train"].feature_headers[0].clone())
        .map_err(|error| error.to_string())
}

#[test]
fn an_option_the_text_reader_does_not_apply_is_refused() {
    for (input, option, value) in [
        ("two.zip", "member", json!("b.csv")),
        ("b.csv", "usecols", json!(["d"])),
        ("b.csv", "usecols", json!([1, 0, 2])),
        ("b.csv", "columns", json!(["d"])),
        ("b.csv", "skiprows", json!(1)),
    ] {
        let error = load(input, json!({ option: value })).expect_err(option);
        assert!(error.contains(option), "{option}: {error}");
        assert!(error.contains("not supported"), "{option}: {error}");
    }
}

/// The SDK writes `member` beside the other parameters.
#[test]
fn a_member_named_beside_the_parameters_is_not_ignored() {
    for member in ["b.csv", "misspelt.csv"] {
        let error =
            load_params("two.zip", json!({"delimiter": ";", "member": member})).expect_err(member);
        assert!(error.contains(member), "{error}");
        assert!(error.contains("not supported"), "{error}");
    }
    let first = load_params("two.zip", json!({"delimiter": ";", "member": "a.csv"}));
    assert_eq!(first.unwrap(), ["a", "b"]);
}

#[test]
fn an_option_that_changes_nothing_is_accepted() {
    for format in [
        json!({"usecols": null, "member": null}),
        json!({"sheet_name": 0, "key": "X", "variable": "X"}),
        json!({"skiprows": 0}),
        json!({"usecols": ["c", "d", "e"]}),
        json!({"columns": [0, 1, 2]}),
        json!({"member": "b.csv"}),
    ] {
        assert_eq!(load("b.csv", format).unwrap(), ["c", "d", "e"]);
    }
    assert_eq!(
        load("two.zip", json!({"member": "a.csv"})).unwrap(),
        ["a", "b"]
    );
}
