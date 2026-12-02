// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Assembled (load) goldens — Rust side. The facade reproduces the blessed
//! Python assembled summaries with the named V1-RUST-MIXED-SPECTRAL-HEADER
//! exception: infer → resolved_spec → assemble →
//! canonical structural summary. Validates the materialize/load path on the
//! deterministic contract corpus (mirrors `tests/test_assembled_goldens.py`).

use std::path::{Path, PathBuf};

use nirs4all_io::canonical_json;
use nirs4all_io::core::spec::validate_spec;
use nirs4all_io::infer::infer_path;
use nirs4all_io::materialize::assemble;
use nirs4all_io::materialize::ASSEMBLED_DATASET_VERSION;
use serde_json::Value;

#[path = "../../../tests/goldens/contract/rust_v1_exception.rs"]
mod rust_v1_exception;

fn contract_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root")
        .join("tests/goldens/contract")
}

fn read_v3_golden(path: PathBuf) -> String {
    let value: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("read golden"))
        .expect("assembled golden must be JSON");
    assert_eq!(
        value["assembled_schema_version"],
        Value::from(ASSEMBLED_DATASET_VERSION),
        "assembled golden is not the current assembled3 wire; re-bless it from the producers"
    );
    canonical_json(&value).expect("canonical golden")
}

#[test]
fn assembled_cases_match_goldens() {
    let dir = contract_dir();
    for case in ["single_combined", "train_test", "x_y_separate"] {
        let case_dir = dir.join("corpus").join(case);
        let plan = infer_path(&case_dir.to_string_lossy(), &Default::default()).expect("infer");
        let spec = plan.resolved_spec.expect("resolved_spec");
        validate_spec(&spec).expect("valid spec");
        let assembled = assemble(&spec, Path::new(".")).expect("assemble");
        let produced = canonical_json(&assembled.to_summary_value()).unwrap();
        let golden = read_v3_golden(dir.join(format!("{case}.assembled.canonical")));
        let golden = if case == "single_combined" {
            let corrected = read_v3_golden(dir.join(format!("{case}.assembled.rust-v1.canonical")));
            rust_v1_exception::assert_exception(
                &serde_json::from_str(&golden).unwrap(),
                &serde_json::from_str(&corrected).unwrap(),
                "assembled",
            );
            corrected
        } else {
            golden
        };
        assert_eq!(produced, golden, "assembled drift for {case}");
    }
}

#[test]
fn formats_vendor_nirs_control() {
    let bytes = include_bytes!("../../../tests/fixtures/formats_vendor_nirs.dx");
    let records = nirs4all_formats::open_bytes("spectrum.dx", bytes).unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].provenance.format, "jcamp-dx");
    let record = serde_json::to_value(&records[0]).unwrap();
    let signal = record["signals"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    assert_eq!(signal["axis"]["unit"], "nm");
    assert_eq!(
        signal["axis"]["values"],
        serde_json::json!([1000.0, 1010.0, 1020.0])
    );
    assert_eq!(signal["values"], serde_json::json!([0.125, 0.25, 0.75]));
    let spec = nirs4all_io::core::spec::DatasetSpec::from_value(&serde_json::json!({
        "name": "vendor",
        "sources": [{"id": "nirs", "role": "features", "input": "spectrum.dx"}]
    }))
    .unwrap();
    let source = nirs4all_io::core::materialize::InMemorySource {
        name: "spectrum.dx".into(),
        payload: nirs4all_io::core::materialize::SourcePayload::Records(vec![record]),
    };
    let assembled = nirs4all_io::core::materialize::assemble_in_memory(
        &spec,
        &[source],
        &Default::default(),
        None,
    )
    .unwrap();
    assert_eq!(assembled.blocks["train"].x[0].data, [0.125, 0.25, 0.75]);
}

#[test]
fn delimited_identity_lexemes_survive_native_load() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/delimited_identity_lexemes.json"
    ))
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    for (name, contents) in fixture["files"].as_object().unwrap() {
        std::fs::write(dir.path().join(name), contents.as_str().unwrap()).unwrap();
    }
    let spec = nirs4all_io::core::spec::DatasetSpec::from_value(&fixture["spec"]).unwrap();
    let result = assemble(&spec, dir.path()).unwrap();
    let full = result.to_full_value().unwrap();
    let metadata = full["blocks"]["train"]["metadata"]["columns"]
        .as_array()
        .unwrap();
    for (column, expected) in fixture["metadata"].as_object().unwrap() {
        let actual = metadata
            .iter()
            .find(|item| item["name"] == column.as_str())
            .unwrap();
        assert_eq!(&actual["values"], expected, "{column}");
    }
    let block = &result.blocks["train"];
    assert_eq!(block.x[0].data, [0.0, 1.0, 1.0, 2.0]);
    assert_eq!(block.y.as_ref().unwrap().data, [15.0, 20.0]);
}
