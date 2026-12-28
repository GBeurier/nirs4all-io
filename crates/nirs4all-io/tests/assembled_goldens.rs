// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Assembled (load) goldens — Rust side. The facade reproduces the blessed
//! Python assembled summaries with the named V1-RUST-MIXED-SPECTRAL-HEADER
//! exception: infer → resolved_spec → assemble →
//! canonical structural summary. Validates the materialize/load path on the
//! deterministic contract corpus (mirrors `tests/test_assembled_goldens.py`).

use std::path::{Path, PathBuf};

use nirs4all_io::canonical_json;
use nirs4all_io::core::infer::memory::{infer_decoded_records, DecodedRecordSet};
use nirs4all_io::core::materialize::{assemble_in_memory, InMemorySource, SourcePayload};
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
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/formats_vendor_nirs.dx");
    let records = nirs4all_formats::open_path(path).unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].provenance.format, "jcamp-dx");
    let record = serde_json::to_value(&records[0]).unwrap();
    assert!(record["metadata"]["jcamp"].is_object());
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
    let source = InMemorySource {
        name: "spectrum.dx".into(),
        payload: SourcePayload::Records(vec![record.clone()]),
    };
    let assembled = assemble_in_memory(
        &spec,
        std::slice::from_ref(&source),
        &Default::default(),
        None,
    )
    .unwrap();
    assert_jcamp_spectrum(&assembled);

    let structured_selector =
        nirs4all_io::core::spec::DatasetSpec::from_value(&serde_json::json!({
            "name": "vendor",
            "sources": [{"id": "nirs", "role": "mixed", "input": "spectrum.dx",
                "columns": {"metadata": ["jcamp"], "features": "rest"}}]
        }))
        .unwrap();
    let error =
        assemble_in_memory(&structured_selector, &[source], &Default::default(), None).unwrap_err();
    assert!(error.message.contains("jcamp"), "{error:?}");

    // A caller can add scalar sample labels and targets while keeping the
    // original structured Formats metadata beside them.
    let mut labelled_record = record;
    labelled_record["metadata"]["sample_id"] = serde_json::json!("001");
    labelled_record["metadata"]["batch"] = serde_json::json!("run-2");
    labelled_record["targets"]["protein"] = serde_json::json!(12.5);
    let mut colliding_record = labelled_record.clone();
    colliding_record["targets"]["1000"] = serde_json::json!(42.0);
    let colliding_set = DecodedRecordSet {
        source: "spectrum.dx".into(),
        format: Some("jcamp-dx".into()),
        records: vec![colliding_record],
    };
    let colliding_spec = infer_decoded_records(std::slice::from_ref(&colliding_set))
        .unwrap()
        .resolved_spec
        .unwrap();
    let error = assemble_in_memory(
        &colliding_spec,
        &[InMemorySource {
            name: colliding_set.source,
            payload: SourcePayload::Records(colliding_set.records),
        }],
        &Default::default(),
        None,
    )
    .unwrap_err();
    assert!(error.message.contains("ambiguous column name '1000'"));

    let record_set = DecodedRecordSet {
        source: "spectrum.dx".into(),
        format: Some("jcamp-dx".into()),
        records: vec![labelled_record],
    };
    let plan = infer_decoded_records(std::slice::from_ref(&record_set)).unwrap();
    assert_eq!(
        plan.columns[0]["record_roles"]["metadata"],
        serde_json::json!(["batch", "sample_id"])
    );
    let inferred = plan.resolved_spec.unwrap();
    let assembled = assemble_in_memory(
        &inferred,
        &[InMemorySource {
            name: record_set.source,
            payload: SourcePayload::Records(record_set.records),
        }],
        &Default::default(),
        None,
    )
    .unwrap();
    assert_jcamp_spectrum(&assembled);
    let block = &assembled.blocks["train"];
    assert_eq!(block.y.as_ref().unwrap().data, [12.5]);
    assert_eq!(block.y_headers, ["protein"]);
    let metadata = block.metadata.as_ref().unwrap();
    assert_eq!(metadata.str_column("sample_id"), ["001"]);
    assert_eq!(metadata.str_column("batch"), ["run-2"]);
    assert!(!metadata.has_column("jcamp"));
    assert_eq!(assembled.identity.sample_id.as_deref(), Some("sample_id"));
}

fn assert_jcamp_spectrum(assembled: &nirs4all_io::materialize::AssembledDataset) {
    let block = &assembled.blocks["train"];
    assert_eq!(block.n_samples, 1);
    assert_eq!(block.x[0].data, [0.125, 0.25, 0.75]);
    assert_eq!(block.feature_headers[0], ["1000", "1010", "1020"]);
    assert_eq!(block.header_units, ["nm"]);
    assert_eq!(
        block.feature_axes[0],
        [serde_json::json!({
            "name": "wavelength",
            "unit": "nm",
            "coordinates": [1000.0, 1010.0, 1020.0]
        })]
    );
}

#[test]
fn formats_vendor_jcamp_refuses_the_native_tabular_route() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let spec = nirs4all_io::core::spec::DatasetSpec::from_value(&serde_json::json!({
        "name": "vendor",
        "sources": [{"id": "nirs", "role": "features", "input": "formats_vendor_nirs.dx"}]
    }))
    .unwrap();
    assert_jcamp_spectrum(&assemble(&spec, &path).unwrap());
    let error = nirs4all_io::materialize::read_table(
        &path.join("formats_vendor_nirs.dx"),
        &Default::default(),
    )
    .unwrap_err();
    assert!(error.message.contains("JCAMP-DX spectrum"));
    assert!(error.message.contains("requires the decoded-record path"));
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
