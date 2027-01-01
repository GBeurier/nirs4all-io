// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A file gives the same table to the inference, in a folder or in a browser, and to the loader.

use std::io::Write;
use std::path::Path;

use nirs4all_io::api::{load_assembled, Input};
use nirs4all_io::core::infer::memory::{infer_decoded_records, infer_named_bytes};
use nirs4all_io::core::infer::memory::{DecodedRecordSet, NamedBytes};
use nirs4all_io::core::infer::{DatasetPlan, InferOptions};
use nirs4all_io::core::materialize::loaders::{read_sheet, read_table_bytes};
use nirs4all_io::core::materialize::{assemble_in_memory, InMemorySource, SourcePayload};
use nirs4all_io::core::spec::dataset_spec::LoadingParams;
use nirs4all_io::core::spec::DatasetSpec;
use nirs4all_io::infer::infer_path;
use nirs4all_io::materialize::Cell;
use serde_json::{json, Value};

fn in_folder(path: &Path) -> DatasetPlan {
    infer_path(path.to_str().unwrap(), &InferOptions::default()).unwrap()
}

fn in_browser(path: &Path) -> DatasetPlan {
    let file = NamedBytes {
        name: path.file_name().unwrap().to_string_lossy().into_owned(),
        bytes: std::fs::read(path).unwrap(),
    };
    infer_named_bytes(&[file], &InferOptions::default()).unwrap()
}

fn spec(plan: &DatasetPlan) -> Value {
    plan.resolved_spec.as_ref().unwrap().to_value()
}

fn select(spec: &Value, role: &str) -> Value {
    let columns = spec["sources"][0]["columns"].as_array().unwrap();
    let column = columns.iter().find(|column| column["role"] == role);
    column.map_or(Value::Null, |column| column["select"].clone())
}

/// A wavelength that is twice in the header stays a band, in a short and in a long axis.
#[test]
fn a_repeated_wavelength_is_never_a_target() {
    for count in [4, 12] {
        let bands: Vec<usize> = (0..count).map(|band| 1000 + 2 * band).collect();
        let bands: Vec<String> = [1000].iter().chain(&bands).map(usize::to_string).collect();
        let mut text = format!("{};protein\n", bands.join(";"));
        for row in 0..6 {
            let cells = (0..bands.len()).map(|band| format!("0.{}", 11 + 7 * row + band));
            let cells = cells.collect::<Vec<_>>().join(";");
            text += &format!("{cells};{}.{}\n", 10 + row, 3 * row + 1);
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wheat.csv");
        std::fs::write(&path, text).unwrap();
        for plan in [in_folder(&path), in_browser(&path)] {
            let spec = spec(&plan);
            assert_eq!(select(&spec, "targets"), json!(["protein"]));
            let features = select(&spec, "features").as_array().unwrap().len();
            assert_eq!(features, bands.len());
        }
    }
}

/// The scans of a sample stay together: a name on several rows is not the name of an observation.
#[test]
fn a_repeated_name_is_the_name_of_a_sample() {
    for (names, repetition) in [
        (["a", "a", "b", "c"], Value::Null),
        (["a", "a", "b", "b"], json!("sample_id")),
    ] {
        let mut text = "sample_id;protein;1000;1100;1200\n".to_string();
        for (row, name) in names.iter().enumerate() {
            text += &format!("{name};1{row}.5;0.{row}1;0.{row}2;0.{row}3\n");
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wheat.csv");
        std::fs::write(&path, text).unwrap();
        for plan in [in_folder(&path), in_browser(&path)] {
            let spec = spec(&plan);
            assert_eq!(spec["sample_index"]["observation_id"], Value::Null);
            assert_eq!(spec["repetition"], repetition);
            let warned = plan
                .warnings
                .iter()
                .any(|one| one.contains("1 duplicate value"));
            assert_eq!(warned, repetition.is_null(), "{:?}", plan.warnings);
        }
    }
}

#[test]
fn each_usual_name_of_a_scan_is_recognised() {
    for name in [
        "repetition_id",
        "Replicate ID",
        "rep_id",
        "scan_id",
        "acquisition_id",
        "measurement-id",
    ] {
        let text = format!("sample_id;{name};1000;1100;1200\na;u1;0.1;0.2;0.3\nb;u2;0.2;0.3;0.4\n");
        let file = NamedBytes {
            name: "wheat.csv".into(),
            bytes: text.into_bytes(),
        };
        let plan = infer_named_bytes(&[file], &InferOptions::default()).unwrap();
        assert_eq!(spec(&plan)["sample_index"]["repetition_id"], json!(name));
    }
}

#[test]
fn a_compressed_table_gives_the_plan_of_the_table() {
    let text = "sample_id;protein;1000;1100;1200\na;10.5;0.1;0.2;0.3\nb;11.5;0.2;0.3;0.4\nc;12.25;0.3;0.5;0.4\n";
    let dir = tempfile::tempdir().unwrap();
    let (plain, packed) = (
        dir.path().join("wheat.csv"),
        dir.path().join("wheat.csv.gz"),
    );
    std::fs::write(&plain, text).unwrap();
    let file = std::fs::File::create(&packed).unwrap();
    let mut writer = flate2::write::GzEncoder::new(file, flate2::Compression::default());
    writer.write_all(text.as_bytes()).unwrap();
    writer.finish().unwrap();
    let (plain, packed) = (spec(&in_folder(&plain)), spec(&in_folder(&packed)));
    assert_eq!(
        packed["sources"][0]["columns"],
        plain["sources"][0]["columns"]
    );
    assert_eq!(
        packed["sources"][0]["params"],
        plain["sources"][0]["params"]
    );
    let data = load_assembled(&Input::Spec(packed), None, None).unwrap();
    assert_eq!(data.blocks["train"].x[0].n_cols, 3);
}

/// An export of a spreadsheet in Latin-1, as `protéine`.
#[test]
fn the_browser_reads_a_file_in_latin_1() {
    let text = "sample_id;protéine;1000;1100;1200\na;10.5;0.1;0.2;0.3\nb;11.5;0.2;0.3;0.4\nc;12.25;0.3;0.5;0.4\n";
    let bytes: Vec<u8> = text.chars().map(|letter| letter as u8).collect();
    let file = NamedBytes {
        name: "wheat.csv".into(),
        bytes: bytes.clone(),
    };
    let plan = infer_named_bytes(&[file], &InferOptions::default()).unwrap();
    assert_eq!(select(&spec(&plan), "targets"), json!(["protéine"]));
    let source = InMemorySource {
        name: "wheat.csv".into(),
        payload: SourcePayload::Bytes(bytes),
    };
    let spec = DatasetSpec::from_value(&spec(&plan)).unwrap();
    let data = assemble_in_memory(&spec, &[source], &Default::default(), None).unwrap();
    assert_eq!(data.blocks["train"].y_headers, ["protéine"]);
}

/// Records without `sample_id` can have `id`.
#[test]
fn decoded_records_keep_the_name_of_their_key_and_the_task_of_each_target() {
    let record = |name: &str, a: f64, b: f64| {
        json!({
            "signals": {"absorbance": {"values": [0.1, 0.2], "axis": {"values": [1000.0, 1005.0], "unit": "nm"}}},
            "metadata": {"id": name}, "targets": {"a": a, "b": b}
        })
    };
    let records = vec![
        record("s1", 0.0, 2.0),
        record("s2", 1.0, 3.0),
        record("s3", 0.0, 2.0),
        record("s4", 1.0, 3.0),
    ];
    let set = DecodedRecordSet {
        source: "scans.asd".into(),
        format: None,
        records: records.clone(),
    };
    let plan = infer_decoded_records(&[set]).unwrap();
    assert_eq!(plan.task_type.as_ref().unwrap().value, json!("binary"));
    let spec = plan.resolved_spec.unwrap();
    assert_eq!(spec.to_value()["sample_index"]["key"], json!("id"));
    let source = InMemorySource {
        name: "scans.asd".into(),
        payload: SourcePayload::Records(records),
    };
    let data = assemble_in_memory(&spec, &[source], &Default::default(), None).unwrap();
    assert_eq!(data.blocks["train"].n_samples, 4);
}

fn params(value: Value) -> LoadingParams {
    LoadingParams::from_value(Some(&value)).unwrap()
}

#[test]
fn a_declared_encoding_is_applied() {
    let text = "name;a\nŁódź;1\n".chars();
    let bytes: Vec<u8> = text
        .map(|letter| match letter {
            'Ł' => 0xA3,
            'ź' => 0x9F,
            other => other as u8,
        })
        .collect();
    let read = read_table_bytes(&bytes, &params(json!({"encoding": "cp1250"}))).unwrap();
    assert_eq!(read.str_column("name"), ["Łódź"]);
    let refused = read_table_bytes(&bytes, &params(json!({"encoding": "klingon"}))).unwrap_err();
    assert!(
        refused.message.contains("'klingon' is not known"),
        "{refused}"
    );
}

#[test]
fn a_delimiter_is_one_ascii_character() {
    for delimiter in ["§", "||", "\n"] {
        let text = format!("a{delimiter}b\n1{delimiter}2\n");
        let refused = read_table_bytes(text.as_bytes(), &params(json!({"delimiter": delimiter})));
        let refused = refused.unwrap_err().message;
        assert!(refused.contains("must be one ASCII character"), "{refused}");
    }
}

/// The header that the sheet does not have takes no place among the rows that `nrows` counts.
#[test]
fn nrows_counts_the_samples_of_a_sheet_without_a_header() {
    let rows = [
        [0.11, 0.12, 0.13],
        [0.21, 0.22, 0.23],
        [0.31, 0.32, 0.33],
        [0.41, 0.42, 0.43],
    ];
    let options = params(json!({"header_unit": "none", "nrows": 2}));
    let sheet = rows.map(|row| row.map(Cell::Float).to_vec()).to_vec();
    let read = read_sheet(&[("s".to_string(), sheet)], &options, None).unwrap();
    let lines = rows.map(|row| row.map(|cell| cell.to_string()).join(";"));
    let text = read_table_bytes(lines.join("\n").as_bytes(), &options).unwrap();
    assert_eq!((read.n_rows, text.n_rows), (2, 2));
}

/// The points of a variation are those of one axis.
#[test]
fn the_records_of_a_variation_have_one_axis() {
    let records = |axes: [[f64; 2]; 2]| {
        let record = |axis: [f64; 2]| {
            json!({"signals": {"absorbance": {
            "values": [0.1, 0.2], "axis": {"values": axis, "unit": "nm"}}}})
        };
        SourcePayload::Records(axes.map(record).to_vec())
    };
    let spec = json!({"sources": [{"id": "x", "role": "features", "input": "x.spc",
        "variations": [{"name": "snv", "input": "snv.spc"}]}]});
    let spec = DatasetSpec::from_value(&spec).unwrap();
    let read = |axes| {
        let same = [[1000.0, 1002.0]; 2];
        let sources = [("x.spc", records(same)), ("snv.spc", records(axes))];
        let sources = sources.map(|(name, payload)| InMemorySource {
            name: name.into(),
            payload,
        });
        assemble_in_memory(&spec, &sources, &Default::default(), None)
    };
    read([[1000.0, 1002.0]; 2]).unwrap();
    let refused = read([[1000.0, 1002.0], [1001.0, 1003.0]]).unwrap_err();
    assert!(
        refused.message.contains("axes differ across records"),
        "{refused}"
    );
}

/// The rows after the quote became one cell, and the samples left the dataset without a word.
#[test]
fn a_quote_that_nothing_closes_is_refused() {
    let read = |text: &str| {
        let params = LoadingParams {
            delimiter: Some(",".into()),
            ..Default::default()
        };
        read_table_bytes(text.as_bytes(), &params)
    };
    let error = read("a,b\n1,\"2\n3,4\n").unwrap_err().to_string();
    assert!(
        error.contains("line 2 of the table opens a quote"),
        "{error}"
    );
    for closed in [
        "a,b\n1,\"2\"\n3,4\n",
        "a,b\n1,2\n3,\"4\"",
        "a,b\n\"x\ny\",2\n3,4\n",
        "a,b\n5\" nail,2\n3,4\n",
    ] {
        assert_eq!(read(closed).unwrap().n_rows, 2, "{closed}");
    }
}
