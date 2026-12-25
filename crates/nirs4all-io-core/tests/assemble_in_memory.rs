// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! fs-free assemble parity (Phase C).
//!
//! Proves the in-memory assembly core agrees with the filesystem path:
//!
//! 1. `Bytes` payloads: the 3 contract corpus cases, inferred fs-free via
//!    `infer_named_bytes`, assembled via `assemble_in_memory`, must reproduce the
//!    blessed assembled goldens, with V1-RUST-MIXED-SPECTRAL-HEADER isolated.
//!    Those same expectations
//!    are what the facade's `assemble(spec, base_dir)` matches (the facade now
//!    delegates to `assemble_in_memory`), so this is the "two paths agree" guard.
//!
//! 2. `Records` payloads: a dataset built from pre-decoded nirs4all-formats
//!    records assembles to the *same* `to_summary_value()` as the equivalent CSV
//!    bytes, proving `records_to_frame` produces the same typed `Frame` as the
//!    proven CSV decoder.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use nirs4all_io_core::canonical_json;
use nirs4all_io_core::infer::memory::{
    describe_tables, infer_browser_dataset, infer_decoded_records, infer_named_bytes,
    DecodedRecordSet, DescribeOptions, NamedBytes,
};
use nirs4all_io_core::infer::InferOptions;
use nirs4all_io_core::materialize::{
    assemble_in_memory, AssembledDataset, Cell, Column, Frame, InMemorySource, SourcePayload,
    ASSEMBLED_DATASET_VERSION,
};
use nirs4all_io_core::spec::{validate_spec, DatasetSpec, SpecError};
use serde_json::{json, Value};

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

/// Read every file in a corpus case directory into named byte buffers
/// (basename-keyed, matching what the in-memory resolver re-matches against).
fn read_case_files(case_dir: &Path) -> Vec<NamedBytes> {
    let mut files: Vec<NamedBytes> = std::fs::read_dir(case_dir)
        .expect("read case dir")
        .filter_map(Result::ok)
        .filter(|e| e.path().is_file())
        .map(|e| NamedBytes {
            name: e.file_name().to_string_lossy().into_owned(),
            bytes: std::fs::read(e.path()).expect("read fixture"),
        })
        .collect();
    files.sort_by(|a, b| a.name.cmp(&b.name));
    files
}

fn to_sources(files: &[NamedBytes]) -> Vec<InMemorySource> {
    files
        .iter()
        .map(|f| InMemorySource {
            name: f.name.clone(),
            payload: SourcePayload::Bytes(f.bytes.clone()),
        })
        .collect()
}

#[test]
fn bytes_path_reproduces_assembled_goldens() {
    let dir = contract_dir();
    for case in ["single_combined", "train_test", "x_y_separate"] {
        let case_dir = dir.join("corpus").join(case);
        let files = read_case_files(&case_dir);

        // fs-free infer → resolved spec (the browser-native counterpart of the
        // facade's infer_path used by the assembled_goldens.rs reference test).
        let plan = infer_named_bytes(&files, &Default::default()).expect("infer_named_bytes");
        let spec = plan.resolved_spec.expect("resolved_spec");
        validate_spec(&spec).expect("valid spec");

        let sources = to_sources(&files);
        let assembled = assemble_in_memory(&spec, &sources, &HashMap::new(), None)
            .unwrap_or_else(|e| panic!("assemble_in_memory `{case}`: {}", e.message));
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
        assert_eq!(
            produced, golden,
            "in-memory assembled drift for `{case}` (Bytes path)"
        );
    }
}

#[test]
fn unnamed_headerless_inference_and_inspection_keep_twenty_rows() {
    let mut text = String::new();
    for row in 0..20 {
        text.push_str(&format!("0.{:07}", 465041 + row * 10000));
        for _ in 1..700 {
            text.push_str(";0.2");
        }
        text.push('\n');
    }
    for name in ["data.csv", "myspectra.csv"] {
        let files = vec![NamedBytes {
            name: name.into(),
            bytes: text.as_bytes().to_vec(),
        }];
        let auto = infer_browser_dataset(&files, &[], &Default::default()).unwrap();
        assert_eq!(auto.params[name]["header_ambiguous"], json!(true));
        assert_eq!(
            auto.resolved_spec.unwrap().to_value()["sources"][0]["params"]["has_header"],
            json!(true)
        );
        let auto_table = describe_tables(&files, &DescribeOptions::default()).remove(0);
        assert!(auto_table.header_ambiguous);
        assert_eq!(auto_table.n_rows, Some(19));
        let choices = InferOptions {
            params: json!({"has_header": true}),
            file_params: [(name.into(), json!({"has_header": false}))]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let plan = infer_browser_dataset(&files, &[], &choices).unwrap();
        assert_eq!(plan.params[name]["has_header"]["value"], json!(false));
        assert_eq!(
            plan.warnings
                .iter()
                .filter(|w| w.contains(name) && w.contains("has_header=false"))
                .count(),
            0
        );
        let spec = plan.resolved_spec.unwrap();
        assert_eq!(
            spec.to_value()["sources"][0]["params"]["has_header"],
            json!(false)
        );
        let data = assemble_in_memory(&spec, &to_sources(&files), &HashMap::new(), None).unwrap();
        let block = &data.blocks["train"];
        assert_eq!(block.source_ids, vec!["data"]);
        assert_eq!(block.n_samples, 20);
        assert_eq!(block.x[0].n_rows, 20);
        assert_eq!(block.x[0].n_cols, 699); // Existing last-numeric target policy.
        assert_eq!(block.x[0].data[0], 0.0465041);
        assert_eq!(block.x[0].data[19 * 699], 0.0655041);
        assert_eq!(block.y.as_ref().unwrap().n_rows, 20);
        assert_eq!(block.y.as_ref().unwrap().data, vec![0.2; 20]);
        assert!(data.identity.sample_id.is_none());

        let inspect_choices = DescribeOptions {
            params: [(name.into(), json!({"has_header": false}))]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let inspected = describe_tables(&files, &inspect_choices).remove(0);
        assert!(inspected.readable, "{:?}", inspected.refusal);
        assert_eq!(inspected.params["has_header"], json!(false));
        assert_eq!(inspected.n_rows, Some(20));
        assert_eq!(inspected.n_cols, Some(700));
        assert!(!inspected.header_ambiguous);
        assert!(inspected.warnings.is_empty());
        let options = DescribeOptions {
            params: [(name.into(), json!({"has_header": true}))]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let explicit = describe_tables(&files, &options).remove(0);
        assert!(explicit.readable, "{:?}", explicit.refusal);
        assert_eq!(explicit.n_rows, Some(19));
        assert!(explicit.warnings.is_empty());

        // User declarations are applied through the existing editable spec.
        for (global, local, expected) in [
            (true, None, 19),
            (true, Some(false), 20),
            (false, Some(true), 19),
        ] {
            let mut value = spec.to_value();
            value["params"]["has_header"] = json!(global);
            value["sources"][0]["params"]
                .as_object_mut()
                .unwrap()
                .remove("has_header");
            if let Some(local) = local {
                value["sources"][0]["params"]["has_header"] = json!(local);
            }
            value["sources"][0]["role"] = json!("features");
            value["sources"][0]
                .as_object_mut()
                .unwrap()
                .remove("columns");
            let explicit = DatasetSpec::from_value(&value).unwrap();
            let assembled =
                assemble_in_memory(&explicit, &to_sources(&files), &HashMap::new(), None).unwrap();
            assert_eq!(assembled.blocks["train"].n_samples, expected);
            assert!(!assembled
                .warnings
                .iter()
                .any(|w| w.contains("has_header=false")));
        }
    }
}

#[test]
fn unrecognized_index_header_is_warned_and_explicit_choice_wins() {
    let files = vec![NamedBytes {
        name: "data.csv".into(),
        bytes: b"1;2;3;4;5;6;7;8;9;10;11;12\n0.1;0.2;0.1;0.2;0.1;0.2;0.1;0.2;0.1;0.2;0.1;0.2\n0.2;0.1;0.2;0.1;0.2;0.1;0.2;0.1;0.2;0.1;0.2;0.1\n".to_vec(),
    }];
    let plan = infer_browser_dataset(&files, &[], &Default::default()).unwrap();
    assert!(plan
        .warnings
        .iter()
        .any(|w| w.contains("data.csv") && w.contains("Declare params.has_header=true")));
    let spec = plan.resolved_spec.unwrap();
    let data = assemble_in_memory(&spec, &to_sources(&files), &HashMap::new(), None).unwrap();
    assert_eq!(data.blocks["train"].n_samples, 2);
    assert_eq!(data.blocks["train"].x[0].data[0], 0.1);
    let options = DescribeOptions {
        params: [("data.csv".into(), json!({"has_header": true}))]
            .into_iter()
            .collect(),
        ..Default::default()
    };
    let description = describe_tables(&files, &options).remove(0);
    assert_eq!(description.n_rows, Some(2));
    assert!(description.warnings.is_empty());
}

#[test]
fn mixed_header_inference_preserves_six_observations_and_protein() {
    let files = vec![NamedBytes {
        name: "data.csv".into(),
        bytes: include_bytes!("../../../tests/goldens/contract/corpus/single_combined/data.csv")
            .to_vec(),
    }];
    let plan = infer_browser_dataset(&files, &[], &Default::default()).unwrap();
    assert_eq!(plan.params["data.csv"]["has_header"]["value"], json!(true));
    assert!(!plan.warnings.iter().any(|w| w.contains("has_header=false")));
    assert!(plan.axis.is_none());
    let spec = plan.resolved_spec.unwrap();
    assert_eq!(
        spec.to_value()["sources"][0]["params"]["has_header"],
        json!(true)
    );
    let data = assemble_in_memory(&spec, &to_sources(&files), &HashMap::new(), None).unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.n_samples, 6);
    assert_eq!(block.x[0].n_cols, 12);
    assert_eq!(
        block.feature_headers[0],
        (0..12)
            .map(|i| (1000 + i * 5).to_string())
            .collect::<Vec<_>>()
    );
    for row in block.x[0].data.as_chunks::<12>().0 {
        assert_eq!(
            row,
            &[0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3]
        );
    }
    assert_eq!(block.y_headers, vec!["protein"]);
    assert_eq!(
        block.y.as_ref().unwrap().data,
        vec![12.5, 8.3, 15.1, 9.7, 11.2, 13.8]
    );
    assert_eq!(block.header_units, vec!["nm"]);
    assert!(data.identity.sample_id.is_none());
}

#[test]
fn headerless_prediction_inference_keeps_all_twenty_rows() {
    // Same convention and first value as the Corn prediction reproduction.
    let mut text = String::new();
    for row in 0..20 {
        text.push_str(&format!("0.{:07}", 465041 + row * 10000));
        for _ in 1..700 {
            text.push_str(";0.2");
        }
        text.push('\n');
    }
    let files = vec![NamedBytes {
        name: "Xtest-no-header.csv".into(),
        bytes: text.into_bytes(),
    }];
    let choices = InferOptions {
        params: json!({"has_header": false}),
        ..Default::default()
    };
    let plan = infer_browser_dataset(&files, &[], &choices).expect("infer raw prediction bytes");
    assert_eq!(
        plan.params["Xtest-no-header.csv"]["has_header"]["value"],
        json!(false)
    );
    let spec = plan.resolved_spec.expect("resolved spec");
    assert_eq!(
        spec.to_value()["sources"][0]["params"]["has_header"],
        json!(false)
    );
    let sources = to_sources(&files);
    let assembled = assemble_in_memory(&spec, &sources, &HashMap::new(), None).unwrap();
    let block = &assembled.blocks["test"];
    assert_eq!(assembled.n_sources, 1);
    assert_eq!(block.source_ids, vec!["test_x"]);
    assert_eq!(block.n_samples, 20);
    assert_eq!(block.x[0].n_rows, 20);
    assert_eq!(block.x[0].n_cols, 700);
    assert_eq!(block.x[0].data.len(), 14000);
    assert_eq!(block.x[0].data[0], 0.0465041);
    assert_eq!(block.x[0].data[19 * 700], 0.0655041);
    assert_eq!(block.header_units, vec!["index"]);
    assert!(assembled.identity.sample_id.is_none());
    assert!(block.y.is_none());

    // An accepted spec remains editable: the caller's explicit header wins.
    let mut explicit = spec.to_value();
    explicit["sources"][0]["params"]["has_header"] = json!(true);
    let explicit = DatasetSpec::from_value(&explicit).unwrap();
    let assembled = assemble_in_memory(&explicit, &sources, &HashMap::new(), None).unwrap();
    assert_eq!(assembled.blocks["test"].n_samples, 19);
    assert_eq!(assembled.blocks["test"].x[0].data[0], 0.0475041);
}

#[test]
fn headerless_inferred_spec_retains_twenty_declared_sample_ids() {
    let mut text = String::new();
    for row in 0..20 {
        text.push_str(&format!("s{row:02};0.{:07};0.2\n", 465041 + row * 10000));
    }
    let files = vec![NamedBytes {
        name: "Xtest-no-header.csv".into(),
        bytes: text.into_bytes(),
    }];
    let choices = InferOptions {
        params: json!({"has_header": false}),
        ..Default::default()
    };
    let plan = infer_browser_dataset(&files, &[], &choices).unwrap();
    let mut spec = plan.resolved_spec.unwrap().to_value();
    assert_eq!(spec["sources"][0]["params"]["has_header"], json!(false));
    // Headerless columns have positional names; identity is an explicit choice.
    spec["sample_index"] = json!({"by": "id", "key": "0"});
    spec["sources"][0]["key"] = json!("0");
    spec["sources"][0]["columns"] = json!([{"role": "features", "select": ["1", "2"]}]);
    let spec = DatasetSpec::from_value(&spec).unwrap();
    let assembled = assemble_in_memory(&spec, &to_sources(&files), &HashMap::new(), None).unwrap();
    let block = &assembled.blocks["test"];
    let ids = block.metadata.as_ref().unwrap().str_column("0");
    assert_eq!(assembled.identity.sample_id.as_deref(), Some("0"));
    assert_eq!(
        ids,
        (0..20).map(|row| format!("s{row:02}")).collect::<Vec<_>>()
    );
    assert_eq!(ids.len(), 20);
    assert_eq!(block.n_samples, 20);
    assert_eq!(block.x[0].n_rows, 20);
    assert_eq!(block.x[0].n_cols, 2);
    assert_eq!(block.x[0].data[0], 0.0465041);
}

#[test]
fn unresolved_delimiter_inference_still_refuses_assembly() {
    let files = vec![NamedBytes {
        name: "Xtest.csv".into(),
        bytes: b"id,y\n1,2\n3,4\n".to_vec(),
    }];
    let plan = infer_browser_dataset(&files, &[], &Default::default()).unwrap();
    assert!(plan.params["Xtest.csv"]["delimiter"]["value"].is_null());
    let spec = plan.resolved_spec.unwrap();
    assert!(spec.to_value()["sources"][0]["params"]["delimiter"].is_null());
    let error = assemble_in_memory(&spec, &to_sources(&files), &HashMap::new(), None).unwrap_err();
    assert!(error.message.contains("delimiter"), "{}", error.message);
}

/// `;`-CSV from `(header, column-of-strings)` pairs.
fn csv(columns: &[(&str, Vec<String>)]) -> String {
    let header = columns
        .iter()
        .map(|(n, _)| *n)
        .collect::<Vec<_>>()
        .join(";");
    let nrows = columns.first().map(|(_, v)| v.len()).unwrap_or(0);
    let mut out = String::from(&header);
    out.push('\n');
    for r in 0..nrows {
        let line = columns
            .iter()
            .map(|(_, v)| v[r].clone())
            .collect::<Vec<_>>()
            .join(";");
        out.push_str(&line);
        out.push('\n');
    }
    out
}

fn fnum(vals: &[f64]) -> Vec<String> {
    vals.iter().map(|v| format!("{v}")).collect()
}

fn strs(vals: &[&str]) -> Vec<String> {
    vals.iter().map(|s| s.to_string()).collect()
}

/// A wide synthetic spectral record: `width` signal values + `metadata`, plus an
/// optional `protein` target. Shaped like a decoded galactic `nir.spc`
/// (700 signal values, no/with targets, sample_id + extra metadata keys).
fn wide_record(width: usize, sample_id: &str, protein: Option<f64>, extra_meta: bool) -> Value {
    let values: Vec<f64> = (0..width).map(|i| i as f64 * 0.001).collect();
    let axis: Vec<f64> = (0..width).map(|i| 1000.0 + i as f64).collect();
    let mut record = json!({
        "signals": {"signal": {"values": values, "axis": {"values": axis, "unit": "nm"}}},
        "metadata": {"sample_id": sample_id, "row_index": 0},
    });
    if extra_meta {
        let meta = record["metadata"].as_object_mut().unwrap();
        meta.insert("galactic_spc".into(), json!(true));
        meta.insert("galactic_spc_log".into(), json!("decoded ok"));
        meta.insert("galactic_spc_subfile".into(), json!(0));
    }
    if let Some(p) = protein {
        record
            .as_object_mut()
            .unwrap()
            .insert("targets".into(), json!({"protein": p}));
    }
    record
}

/// Codex #3: a `nir.spc`-shaped feature-only records source — 700 signal values +
/// metadata {sample_id, galactic_spc*} and NO targets — inferred via
/// `infer_decoded_records` and assembled through `assemble_in_memory` must yield
/// features == signal width (no metadata/id leak into X) and a populated metadata
/// frame, with sample_id treated as identity (excluded from X, retained as
/// aligned metadata so downstream hosts never recreate it from row position).
#[test]
fn decoded_features_only_records_assemble_to_signal_width() {
    let width = 700;
    let sets = vec![DecodedRecordSet {
        source: "nir.spc".into(),
        format: Some("galactic-spc".into()),
        records: vec![
            wide_record(width, "s1", None, true),
            wide_record(width, "s2", None, true),
            wide_record(width, "s3", None, true),
        ],
    }];
    let plan = infer_decoded_records(&sets).expect("infer_decoded_records");
    let spec = plan.resolved_spec.expect("resolved_spec");
    validate_spec(&spec).expect("valid spec");
    // The inferred source carries explicit columns + identity key. It has
    // metadata (galactic_spc*) but no targets, so it is `mixed` (per-column roles
    // span features+metadata) yet produces no y.
    assert_eq!(spec.to_value()["sources"][0]["role"], json!("mixed"));
    assert_eq!(spec.to_value()["sources"][0]["key"], json!("sample_id"));

    let sources = vec![InMemorySource {
        name: "nir.spc".into(),
        payload: SourcePayload::Records(sets[0].records.clone()),
    }];
    let assembled =
        assemble_in_memory(&spec, &sources, &HashMap::new(), None).expect("assemble features-only");
    let block = &assembled.blocks["train"];
    assert_eq!(block.n_samples, 3);
    // X is exactly the 700 signal columns — no sample_id / galactic_spc* leak.
    assert_eq!(block.x.len(), 1, "single feature source");
    assert_eq!(block.x[0].n_cols, width, "X width == signal width");
    assert_eq!(block.feature_headers[0].len(), width);
    // The metadata frame carries ordinary metadata and the aligned identity.
    let meta_cols = block
        .metadata
        .as_ref()
        .map(|f| f.column_names())
        .unwrap_or_default();
    assert!(
        meta_cols.contains(&"galactic_spc".to_string()),
        "metadata frame carries galactic_spc, got {meta_cols:?}"
    );
    assert!(
        meta_cols.contains(&"sample_id".to_string()),
        "sample_id identity is retained as metadata: {meta_cols:?}"
    );
    // and sample_id never leaks into the feature axis.
    assert!(!block.feature_headers[0].contains(&"sample_id".to_string()));
    assert!(block.y.is_none(), "no targets => no y");
}

/// Codex #3 (mixed variant): the same wide records WITH a `protein` target must
/// assemble (the old code hit the "unassigned columns" error path), with X ==
/// signal width, y captured, metadata populated, sample_id as identity.
#[test]
fn decoded_mixed_records_assemble_with_targets_and_clean_x() {
    let width = 700;
    let sets = vec![DecodedRecordSet {
        source: "nir.spc".into(),
        format: Some("galactic-spc".into()),
        records: vec![
            wide_record(width, "s1", Some(12.5), true),
            wide_record(width, "s2", Some(8.3), true),
            wide_record(width, "s3", Some(15.1), true),
        ],
    }];
    let plan = infer_decoded_records(&sets).expect("infer_decoded_records");
    let spec = plan.resolved_spec.expect("resolved_spec");
    validate_spec(&spec).expect("valid spec");
    assert_eq!(spec.to_value()["sources"][0]["role"], json!("mixed"));

    let sources = vec![InMemorySource {
        name: "nir.spc".into(),
        payload: SourcePayload::Records(sets[0].records.clone()),
    }];
    let assembled =
        assemble_in_memory(&spec, &sources, &HashMap::new(), None).expect("assemble mixed");
    let block = &assembled.blocks["train"];
    assert_eq!(block.n_samples, 3);
    assert_eq!(block.x[0].n_cols, width, "X width == signal width");
    let y = block.y.as_ref().expect("targets => y present");
    assert_eq!((y.n_rows, y.n_cols), (3, 1));
    assert_eq!(block.y_headers, vec!["protein"]);
    let meta_cols = block
        .metadata
        .as_ref()
        .map(|f| f.column_names())
        .unwrap_or_default();
    assert!(meta_cols.contains(&"galactic_spc".to_string()));
    assert!(meta_cols.contains(&"sample_id".to_string()));
    assert!(!block.feature_headers[0].contains(&"protein".to_string()));
    assert!(!block.feature_headers[0].contains(&"sample_id".to_string()));
}

/// The features of a lookup table were joined, then left out of X.
#[test]
fn features_of_a_lookup_table_are_refused_and_spread_by_a_table() {
    let load = |kind: &str, role: &str| {
        let spec = DatasetSpec::from_value(&json!({
            "params": {"delimiter": ","},
            "sources": [
                {"id": "plots", "input": "plots.csv", "columns": [
                    {"role": "features", "select": ["x1"]},
                    {"role": "metadata", "select": ["plot", "env"]},
                ]},
                {"id": "env", "kind": kind, "role": role, "input": "env.csv",
                 "join": {"to": "plots", "on": "env", "how": "m:1"}},
            ],
            "partitions": {"by": "column", "column": "plot", "train_values": ["p1", "p2"], "test_values": ["p3"]},
        }))
        .unwrap();
        let sources = [
            ("plots.csv", "plot,env,x1\np1,B,1\np2,A,2\np3,B,3\n"),
            (
                "env.csv",
                "env,altitude,ph,clay,sand,silt,om\nA,100,6.5,1,2,3,4\nB,900,5.5,5,6,7,8\n",
            ),
        ]
        .map(|(name, text)| InMemorySource {
            name: name.into(),
            payload: SourcePayload::Bytes(text.into()),
        });
        assemble_in_memory(&spec, &sources, &HashMap::new(), None)
    };
    assert_eq!(
        load("lookup", "features").unwrap_err().message,
        "source 'env': a lookup table cannot supply features (number of columns: 6, first names: ['altitude', 'ph', 'clay', 'sand', 'silt']); write kind: 'table' to add them to X through the same join, or role: 'metadata' to keep them out of X"
    );
    let table = load("table", "features").unwrap();
    assert_eq!(
        table.blocks["train"].x[1].data,
        [900.0, 5.5, 5.0, 6.0, 7.0, 8.0, 100.0, 6.5, 1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        table.blocks["test"].x[1].data,
        [900.0, 5.5, 5.0, 6.0, 7.0, 8.0]
    );
    let metadata = load("lookup", "metadata").unwrap();
    assert_eq!(metadata.blocks["test"].x.len(), 1);
}

/// `id` is only a key; the join renames the second `batch` to `batch__lab`.
fn load_scans(options: Value) -> Result<AssembledDataset, SpecError> {
    let mut spec = json!({
        "params": {"delimiter": ","},
        "sources": [
            {"id": "scans", "input": "scans.csv", "key": "id", "columns": [
                {"role": "features", "select": ["w"]},
                {"role": "metadata", "select": ["batch"]},
                {"role": "targets", "select": ["y"]},
            ]},
            {"id": "lab", "role": "metadata", "input": "lab.csv", "key": "id",
             "join": {"to": "scans", "on": "id", "how": "1:1"}},
        ],
    });
    for (key, value) in options.as_object().unwrap() {
        spec[key] = value.clone();
    }
    let sources = [
        ("scans.csv", "id,batch,w,y\na,x,1,3\nb,y,2,4\n"),
        ("lab.csv", "id,batch,site\na,u,s\nb,v,t\n"),
    ]
    .map(|(name, text)| InMemorySource {
        name: name.into(),
        payload: SourcePayload::Bytes(text.into()),
    });
    assemble_in_memory(
        &DatasetSpec::from_value(&spec).unwrap(),
        &sources,
        &HashMap::new(),
        None,
    )
}

#[test]
fn an_identity_name_that_is_no_column_is_refused() {
    for name in ["group_id", "repetition_id"] {
        for column in ["batch", "id", "site", "batch__lab"] {
            load_scans(json!({"sample_index": {name: column}})).unwrap();
        }
        assert_eq!(
            load_scans(json!({"sample_index": {name: "bacth"}})).unwrap_err().message,
            format!("sample_index.{name}: 'bacth' is not a column of the data; metadata columns and targets: ['batch', 'batch__lab', 'site', 'y']")
        );
    }
    let known =
        load_scans(json!({"repetition": "reps", "sample_index": {"repetition_id": "reps"}}));
    assert_eq!(known.unwrap().warnings.len(), 1);
}

#[test]
fn an_aggregation_by_a_name_that_is_no_column_is_refused() {
    for column in [
        json!("batch"),
        json!("site"),
        json!("batch__lab"),
        json!("y"),
        json!(null),
        json!(true),
    ] {
        let loaded = load_scans(json!({"aggregate": {"by": column}})).unwrap();
        assert_eq!(loaded.aggregate.unwrap().by.as_deref(), column.as_str());
    }
    // `id` is only a key and `w` a feature: the loaded metadata have neither.
    for name in ["bacth", "id", "w"] {
        assert_eq!(
            load_scans(json!({"aggregate": {"by": name, "method": "mean"}})).unwrap_err().message,
            format!("aggregate.by: '{name}' is not a column of the data; metadata columns and targets: ['batch', 'batch__lab', 'site', 'y']{}", if name == "id" { "; 'id' is only a join key: to keep its values, set sample_index: {by: id, key: id}" } else { "" })
        );
    }
    let kept = json!({"aggregate": {"by": "id"}, "sample_index": {"by": "id", "key": "id"}});
    let kept = load_scans(kept).unwrap();
    assert!(kept.blocks["train"]
        .metadata
        .as_ref()
        .unwrap()
        .column("id")
        .is_some());
}

/// A file with several signals loads its spectrum, not the instrument background
/// that comes first in the alphabet; a named signal is obeyed or refused.
#[test]
fn decoded_records_load_the_spectrum_or_the_named_signal() {
    let signal = |value: f64, unit: &str| json!({"values": [value], "axis": {"values": [7500.5], "unit": unit}});
    let records = vec![
        json!({"signals": {
            "background": signal(9.0, "nm"),
            "reflectance": signal(0.4, "cm-1"),
            "transmittance": signal(0.7, "nm"),
        }}),
        // One signal for the whole file: these records have no reflectance values.
        json!({"signals": {"background": signal(8.0, "nm")}}),
        json!({"signals": {"background": signal(7.0, "nm"), "reflectance": {"values": []}}}),
    ];
    let load = |format: Value| {
        let spec = DatasetSpec::from_value(&json!({
            "sources": [{"id": "s", "role": "features", "input": "a.0"}],
            "params": {"na": {"policy": "ignore"}, "format": format},
        }))
        .unwrap();
        let source = InMemorySource {
            name: "raw/a.0".into(),
            payload: SourcePayload::Records(records.clone()),
        };
        assemble_in_memory(&spec, &[source], &HashMap::new(), None)
    };
    for format in [
        json!({}),
        json!({"signal": null}),
        json!({"signal": "reflectance"}),
    ] {
        let block = &load(format).unwrap().blocks["train"];
        assert_eq!(block.x[0].data[0], 0.4);
        assert!(block.x[0].data[1..].iter().all(|value| value.is_nan()));
        assert_eq!(block.header_units, ["cm-1"]);
        assert_eq!(block.feature_axes[0][0]["unit"], "cm-1");
    }
    let named = load(json!({"signal": "background"})).unwrap();
    assert_eq!(named.blocks["train"].x[0].data, [9.0, 8.0, 7.0]);
    assert_eq!(
        load(json!({"signal": "reflectence"})).unwrap_err().message,
        "loading.format.signal 'reflectence' is not in a.0; its signals: ['background', 'reflectance', 'transmittance']"
    );

    let set = DecodedRecordSet {
        source: "a.0".into(),
        format: None,
        records: records.clone(),
    };
    let plan = infer_decoded_records(&[set]).unwrap();
    assert_eq!(plan.axis.unwrap()["unit"], "cm-1");
}

/// Types and roles of the signals in 55 sample files of nirs4all-formats, with
/// the default that Formats gives. The WASM smoke test reads the same table.
#[test]
fn decoded_records_load_the_default_signal_of_formats() {
    let samples: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/default_signals.json")).unwrap();
    let samples = samples.as_object().unwrap();
    assert_eq!(samples.len(), 55);
    let spec = DatasetSpec::from_value(
        &json!({"sources": [{"id": "s", "role": "features", "input": "scan"}]}),
    )
    .unwrap();
    for (file, sample) in samples {
        // The value of each signal is its position, so X tells which one was loaded.
        let mut records = sample["records"].as_array().unwrap().clone();
        for record in &mut records {
            for (index, signal) in record["signals"]
                .as_object_mut()
                .unwrap()
                .values_mut()
                .enumerate()
            {
                signal["values"] = json!([index]);
            }
        }
        let expected = sample["expected"].as_str().unwrap();
        let expected = records[0]["signals"][expected]["values"][0].as_f64();
        let source = InMemorySource {
            name: "scan".into(),
            payload: SourcePayload::Records(records),
        };
        let loaded = assemble_in_memory(&spec, &[source], &HashMap::new(), None).unwrap();
        assert_eq!(
            Some(loaded.blocks["train"].x[0].data[0]),
            expected,
            "{file}"
        );
    }
}

/// One decoded record: an absorbance signal over `axis` (nm), a `protein`
/// target, a `site` metadata field.
fn record(values: [f64; 3], axis: &[f64; 3], protein: f64, site: &str) -> Value {
    json!({
        "signals": {"absorbance": {"values": values, "axis": {"values": axis, "unit": "nm"}}},
        "targets": {"protein": protein},
        "metadata": {"site": site},
    })
}

#[test]
fn records_path_matches_equivalent_csv() {
    // The SAME logical dataset two ways: a single mixed CSV source, and a single
    // mixed source backed by decoded records. One explicit spec drives both, so
    // any difference is `records_to_frame` vs the CSV decoder.
    let axis = [1000.0_f64, 1005.0, 1010.0];
    let feats = [
        [0.10_f64, 0.20, 0.30],
        [0.40, 0.50, 0.60],
        [0.70, 0.80, 0.90],
        [1.00, 1.10, 1.20],
    ];
    let proteins = [12.5_f64, 8.3, 15.1, 9.9];
    let sites = ["a", "b", "a", "b"];

    // header_unit is pinned to nm so the CSV path (whose header would default to
    // "text") matches the records path (whose axis carries the nm unit). The unit
    // difference is the one legitimate semantic gap between the two input forms.
    let spec = DatasetSpec::from_value(&json!({
        "name": "rec-parity",
        "sources": [{
            "id": "data",
            "role": "mixed",
            "input": "scan",
            "params": {"header_unit": "nm"},
            "columns": [
                {"role": "features", "select": ["1000", "1005", "1010"]},
                {"role": "targets", "select": ["protein"]},
                {"role": "metadata", "select": ["site"]},
            ],
        }],
    }))
    .expect("spec");
    validate_spec(&spec).expect("valid spec");

    // CSV bytes form.
    let csv_text = csv(&[
        (
            "1000",
            fnum(&feats.iter().map(|r| r[0]).collect::<Vec<_>>()),
        ),
        (
            "1005",
            fnum(&feats.iter().map(|r| r[1]).collect::<Vec<_>>()),
        ),
        (
            "1010",
            fnum(&feats.iter().map(|r| r[2]).collect::<Vec<_>>()),
        ),
        ("protein", fnum(&proteins)),
        ("site", strs(&sites)),
    ]);
    let csv_sources = vec![InMemorySource {
        name: "scan".into(),
        payload: SourcePayload::Bytes(csv_text.into_bytes()),
    }];
    let from_csv = assemble_in_memory(&spec, &csv_sources, &HashMap::new(), None)
        .expect("assemble from CSV bytes");

    // Records form.
    let records: Vec<Value> = (0..4)
        .map(|i| record(feats[i], &axis, proteins[i], sites[i]))
        .collect();
    let rec_sources = vec![InMemorySource {
        name: "scan".into(),
        payload: SourcePayload::Records(records),
    }];
    let from_records = assemble_in_memory(&spec, &rec_sources, &HashMap::new(), None)
        .expect("assemble from records");

    assert_eq!(
        canonical_json(&from_records.to_summary_value()).unwrap(),
        canonical_json(&from_csv.to_summary_value()).unwrap(),
        "records path diverged from the equivalent CSV path"
    );
}

#[test]
fn records_path_full_value_carries_x_y_metadata() {
    // A direct structural check on the records path independent of the CSV path:
    // header_unit from axis.unit (nm), feature headers from axis labels, y from
    // targets, metadata column present.
    let axis = [1000.0_f64, 1005.0, 1010.0];
    let spec = DatasetSpec::from_value(&json!({
        "name": "rec",
        "sources": [{
            "id": "data",
            "role": "mixed",
            "input": "scan",
            "columns": [
                {"role": "features", "select": ["1000", "1005", "1010"]},
                {"role": "targets", "select": ["protein"]},
                {"role": "metadata", "select": ["site"]},
            ],
        }],
    }))
    .expect("spec");
    let records = vec![
        record([0.1, 0.2, 0.3], &axis, 12.5, "a"),
        record([0.4, 0.5, 0.6], &axis, 8.3, "b"),
    ];
    let sources = vec![InMemorySource {
        name: "scan".into(),
        payload: SourcePayload::Records(records),
    }];
    let assembled =
        assemble_in_memory(&spec, &sources, &HashMap::new(), None).expect("assemble records");
    let block = &assembled.blocks["train"];
    assert_eq!(block.n_samples, 2);
    assert_eq!(block.feature_headers, vec![vec!["1000", "1005", "1010"]]);
    assert_eq!(block.header_units, vec!["nm"]);
    assert_eq!(block.y_headers, vec!["protein"]);
    let y = block.y.as_ref().expect("y");
    assert_eq!((y.n_rows, y.n_cols), (2, 1));
    assert_eq!(
        block
            .metadata
            .as_ref()
            .map(|f| f.column_names())
            .unwrap_or_default(),
        vec!["site"]
    );
}

#[test]
fn names_that_differ_only_by_spaces_give_a_warning() {
    let spec = DatasetSpec::from_value(&json!({
        "name": "spaces",
        "sources": [{"id": "nir", "role": "mixed", "input": "data.csv",
            "columns": {"targets": ["y"], "metadata": ["id", "lot"], "features": "auto"}}],
        "sample_index": {"by": "id", "key": "id", "group_id": "lot"},
    }))
    .unwrap();
    let text = "id;lot;1000;1010;y\nS1;A;0.1;0.2;1\nS2;A;0.2;0.3;2\nS1 ;B;0.1;0.2;1\n";
    let sources = vec![InMemorySource {
        name: "data.csv".into(),
        payload: SourcePayload::Bytes(text.into()),
    }];
    let assembled = assemble_in_memory(&spec, &sources, &HashMap::new(), None).unwrap();
    assert_eq!(assembled.warnings, ["column 'id': the names 'S1' and 'S1 ' differ only by spaces at the ends; they are two names, so correct the file if they are one"]);
}

#[test]
fn records_keep_every_point_of_a_repeated_wavelength() {
    // Two detectors of a field spectrometer measure at 1005 and at 1013.9.
    let spec = DatasetSpec::from_value(&json!({
        "name": "overlap",
        "sources": [{"id": "sig", "role": "features", "input": "a.sig"}],
    }))
    .unwrap();
    let axis = [1000.2, 1005.0, 1013.9, 1005.0, 1013.9, 1020.0];
    let values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let sources = vec![InMemorySource {
        name: "a.sig".into(),
        payload: SourcePayload::Records(vec![json!({
            "signals": {"reflectance": {"axis": {"values": axis, "unit": "nm"}, "values": values}},
        })]),
    }];
    let assembled = assemble_in_memory(&spec, &sources, &HashMap::new(), None).unwrap();
    let block = &assembled.blocks.values().next().unwrap();
    assert_eq!(block.x[0].data, values);
    assert_eq!(block.feature_axes[0][0]["coordinates"], json!(axis));
    let headers = ["1000.2", "1005", "1013.9", "1005", "1013.9", "1020"];
    assert_eq!(block.feature_headers, [headers]);
}

#[test]
fn row_aligned_multisource_duplicate_headers_remain_separate_blocks() {
    let spec = DatasetSpec::from_value(&json!({
        "name": "multi-reference",
        "sample_index": {"by": "id", "key": "sample_id"},
        "sources": [
            {
                "id": "X1",
                "role": "mixed",
                "input": "X1.csv",
                "key": "sample_id",
                "columns": [{"role": "features", "select": ["1100", "1102"]}],
            },
            {
                "id": "X2",
                "role": "mixed",
                "input": "X2.csv",
                "key": "sample_id",
                "columns": [{"role": "features", "select": ["1100", "1102"]}],
                "join": {"to": "X1", "how": "1:1"},
            },
        ],
    }))
    .expect("spec");
    validate_spec(&spec).expect("valid spec");

    let sources = vec![
        InMemorySource {
            name: "X1.csv".into(),
            payload: SourcePayload::Bytes(
                csv(&[
                    ("sample_id", strs(&["s1", "s2"])),
                    ("1100", fnum(&[0.1, 0.2])),
                    ("1102", fnum(&[0.3, 0.4])),
                ])
                .into_bytes(),
            ),
        },
        InMemorySource {
            name: "X2.csv".into(),
            payload: SourcePayload::Bytes(
                csv(&[
                    ("sample_id", strs(&["s1", "s2"])),
                    ("1100", fnum(&[1.1, 1.2])),
                    ("1102", fnum(&[1.3, 1.4])),
                ])
                .into_bytes(),
            ),
        },
    ];

    let assembled =
        assemble_in_memory(&spec, &sources, &HashMap::new(), None).expect("assemble multi-source");
    let block = &assembled.blocks["train"];
    assert_eq!(block.x.len(), 2);
    assert_eq!(
        block.feature_headers,
        vec![vec!["1100", "1102"], vec!["1100", "1102"]]
    );
    assert_eq!(block.x[0].data, vec![0.1, 0.3, 0.2, 0.4]);
    assert_eq!(block.x[1].data, vec![1.1, 1.3, 1.2, 1.4]);
}

#[test]
fn frame_payload_applies_source_na_policy_after_projection() {
    let spec = DatasetSpec::from_value(&json!({
        "name": "frame-na",
        "sources": [{
            "id": "x",
            "role": "features",
            "input": "scan.parquet",
            "params": {
                "na": {"policy": "replace", "fill": {"method": "value", "fill_value": 7.0}},
                "format": {"columns": ["1000", "1005"]},
            },
        }],
    }))
    .expect("spec");
    validate_spec(&spec).expect("valid spec");

    let frame = Frame::from_columns(
        vec![
            Column::from_cells("1000", vec![Cell::Float(1.0), Cell::Float(2.0)]),
            Column::from_cells("1005", vec![Cell::Float(f64::NAN), Cell::Float(3.0)]),
            Column::from_cells("unused", vec![Cell::Float(f64::NAN), Cell::Float(f64::NAN)]),
        ],
        "text",
    );
    let sources = vec![InMemorySource {
        name: "scan.parquet".into(),
        payload: SourcePayload::Frame(frame),
    }];

    let assembled = assemble_in_memory(&spec, &sources, &HashMap::new(), None)
        .expect("assemble frame payload with source NA policy");
    let block = &assembled.blocks["train"];

    assert_eq!(block.feature_headers, vec![vec!["1000", "1005"]]);
    assert_eq!(block.x[0].data, vec![1.0, 7.0, 2.0, 3.0]);
}

#[test]
fn folds_capture_observation_ids_before_partition_reorders_rows() {
    let spec = DatasetSpec::from_value(&json!({
        "name": "fold-identity",
        "sample_index": {
            "by": "id",
            "key": "sample_id",
            "observation_id": "observation_id",
            "repetition_id": "repetition_id",
            "group_id": "group_id",
        },
        "sources": [{
            "id": "data",
            "role": "mixed",
            "input": "data.csv",
            "columns": [
                {"role": "features", "select": ["sample_id", "observation_id", "repetition_id", "group_id", "1000"]},
                {"role": "targets", "select": ["target"]},
                {"role": "metadata", "select": ["set"]},
            ],
        }],
        "partitions": {"by": "column", "column": "set", "train_values": ["cal"], "test_values": ["val"]},
        "folds": {"inline": [{"train": [0], "val": [2]}]},
    }))
    .expect("spec");
    validate_spec(&spec).expect("valid spec");
    let sources = vec![InMemorySource {
        name: "data.csv".into(),
        payload: SourcePayload::Bytes(
            csv(&[
                ("sample_id", strs(&["S0", "S1", "S2"])),
                ("observation_id", strs(&["O0", "O1", "O2"])),
                ("repetition_id", strs(&["R0", "R1", "R2"])),
                ("group_id", strs(&["G0", "G1", "G2"])),
                ("set", strs(&["cal", "val", "cal"])),
                ("1000", fnum(&[1.0, 2.0, 3.0])),
                ("target", fnum(&[10.0, 20.0, 30.0])),
            ])
            .into_bytes(),
        ),
    }];

    let assembled = assemble_in_memory(&spec, &sources, &HashMap::new(), None)
        .expect("assemble identity folds");
    // Declared frame rows [0] / [2] are both train rows. Provenance is captured
    // before translating them to train-block positions [0] / [1].
    assert_eq!(assembled.folds, vec![(vec![0], vec![1])]);
    assert_eq!(
        assembled.fold_provenance[0].train_observation_ids,
        vec!["O0"]
    );
    assert_eq!(
        assembled.fold_provenance[0].validation_observation_ids,
        vec!["O2"]
    );
    for block in assembled.blocks.values() {
        assert_eq!(block.x[0].n_cols, 1, "identity fields cannot enter X");
        assert_eq!(block.y_headers, vec!["target"]);
        let metadata = block.metadata.as_ref().expect("identity metadata");
        for column in ["sample_id", "observation_id", "repetition_id", "group_id"] {
            assert!(
                metadata.has_column(column),
                "missing identity column {column}"
            );
        }
    }
}
