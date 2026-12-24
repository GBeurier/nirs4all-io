// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A declared format option is applied or refused, never ignored.

use std::io::Write;

use nirs4all_io::core::spec::dataset_spec::LoadingParams;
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
    }))
    .unwrap();
    let spec = DatasetSpec::from_value(&spec).map_err(|error| error.to_string())?;
    assemble(&spec, dir.path())
        .map(|data| data.blocks["train"].feature_headers[0].clone())
        .map_err(|error| error.to_string())
}

#[test]
fn an_option_the_text_reader_does_not_apply_is_refused() {
    for (input, option, value) in [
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
fn a_member_named_beside_the_parameters_is_read() {
    let named = |member: &str| load_params("two.zip", json!({"delimiter": ";", "member": member}));
    assert_eq!(named("a.csv").unwrap(), ["a", "b"]);
    assert_eq!(named("b.csv").unwrap(), ["c", "d", "e"]);
    let error = named("misspelt.csv").unwrap_err();
    assert!(error.contains("has no member 'misspelt.csv'"), "{error}");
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

/// The options of a table act beside the parameters as they do in `format`.
#[test]
fn an_option_beside_the_parameters_is_never_left_out() {
    let beside = |input: &str, option: &str, value: &Value| {
        load_params(input, json!({"delimiter": ";", option: value}))
    };
    for (option, value) in [
        ("usecols", json!(["d"])),
        ("columns", json!(["d"])),
        ("skiprows", json!(1)),
        ("nrows", json!(1)),
        ("header", json!(1)),
        ("na_filter", json!(false)),
        ("delimitre", json!(",")),
    ] {
        let error = beside("b.csv", option, &value).expect_err(option);
        assert!(
            error.contains(option) && error.contains("support"),
            "{error}"
        );
        if !["na_filter", "delimitre"].contains(&option) {
            let error = load("b.csv", json!({ option: value })).expect_err(option);
            assert!(
                error.contains(option) && error.contains("support"),
                "{error}"
            );
        }
    }
    for (option, value) in [
        ("usecols", json!(["c", "d", "e"])),
        ("skiprows", json!(0)),
        ("nrows", json!(null)),
        ("header", json!(0)),
        ("na_filter", json!(true)),
        ("categorical_mode", json!("auto")),
        ("sheet_name", json!(0)),
    ] {
        let read = beside("b.csv", option, &value);
        assert_eq!(read.unwrap(), ["c", "d", "e"], "{option}");
    }
}

#[test]
fn the_header_flag_is_never_read_as_its_opposite() {
    let headers = |params: Value| {
        let mut params = params;
        params["delimiter"] = json!(";");
        load_params("b.csv", params)
    };
    for key in ["has_header", "header"] {
        for flag in [json!(true), json!("true"), json!("Yes"), json!("on")] {
            assert_eq!(headers(json!({ key: flag })).unwrap(), ["c", "d", "e"]);
        }
        for flag in [json!("maybe"), json!(2), json!(0.0), json!("0"), json!([])] {
            let error = headers(json!({ key: flag })).unwrap_err();
            assert!(error.contains(&format!("params.{key}")), "{error}");
        }
        for flag in [json!(false), json!("False"), json!("no"), json!("off")] {
            // The names of the columns are the first sample, which is not a number.
            let read = headers(json!({ key: flag }));
            assert_ne!(
                read,
                Ok(vec!["c".into(), "d".into(), "e".into()]),
                "{read:?}"
            );
        }
    }
    let declared = |params: Value| LoadingParams::from_value(Some(&params)).unwrap().has_header;
    assert_eq!(declared(json!({"header": null})), Some(false));
    assert_eq!(declared(json!({"format": {"header": null}})), Some(false));
    assert_eq!(declared(json!({"has_header": null})), None);
    let zero = LoadingParams::from_value(Some(&json!({"has_header": 0}))).unwrap();
    let one = LoadingParams::from_value(Some(&json!({"has_header": 1}))).unwrap();
    assert_eq!((zero.has_header, one.has_header), (Some(false), Some(true)));
}
