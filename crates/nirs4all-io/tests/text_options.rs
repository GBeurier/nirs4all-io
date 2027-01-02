// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The options that say which lines, cells, columns and rows of a file are the table. The cases
//! are shared with the Python oracle (`tests/test_text_options.py`).

use std::path::Path;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, RecordBatch};
use nirs4all_io::core::materialize::filters::filtered_rows;
use nirs4all_io::core::materialize::frame::Column;
use nirs4all_io::core::spec::dataset_spec::LoadingParams;
use nirs4all_io::core::spec::DatasetSpec;
use nirs4all_io::materialize::{assemble, read_table, AssembledDataset, Cell, Frame};
use parquet::arrow::arrow_writer::ArrowWriter;
use serde_json::{json, Value};

fn cases() -> Value {
    serde_json::from_str(include_str!("fixtures/text_option_cases.json")).unwrap()
}

fn params(mut params: Value) -> LoadingParams {
    params["na"] = json!({"policy": "ignore"});
    LoadingParams::from_value(Some(&params)).unwrap()
}

fn cell(value: &Value) -> Cell {
    match value {
        Value::String(text) => Cell::Str(text.clone()),
        Value::Null => Cell::Na,
        number => Cell::Float(number.as_f64().unwrap()),
    }
}

/// The rows of a table, where each number is a float.
fn rows(frame: &Frame) -> Vec<Vec<Cell>> {
    let plain = |cell: &Cell| match cell {
        Cell::Int(number) => Cell::Float(*number as f64),
        Cell::Float(number) if number.is_nan() => Cell::Na,
        cell => cell.clone(),
    };
    (0..frame.n_rows)
        .map(|row| {
            let cells = frame.columns.iter();
            cells.map(|column| plain(&column.values[row])).collect()
        })
        .collect()
}

fn expected(rows: &Value) -> Vec<Vec<Cell>> {
    let row = |row: &Value| row.as_array().unwrap().iter().map(cell).collect();
    rows.as_array().unwrap().iter().map(row).collect()
}

fn load(folder: &Path, input: &str, params: Value) -> Result<AssembledDataset, String> {
    let source = json!({"id": "x", "role": "features", "input": input, "params": params});
    let spec = DatasetSpec::from_value(&json!({ "sources": [source] })).unwrap();
    assemble(&spec, folder).map_err(|error| error.message)
}

#[test]
fn text_cases_give_the_same_table_or_message_as_the_oracle() {
    let folder = tempfile::tempdir().unwrap();
    for case in cases()["texts"].as_array().unwrap() {
        let id = &case["id"];
        let content: Vec<u8> = match &case["bytes"] {
            Value::Null => case["text"].as_str().unwrap().into(),
            bytes => serde_json::from_value(bytes.clone()).unwrap(),
        };
        std::fs::write(folder.path().join("table.csv"), content).unwrap();
        let read = read_table(
            &folder.path().join("table.csv"),
            &params(case["params"].clone()),
        );
        if let Some(error) = case["error"].as_str() {
            let message = read.expect_err(&id.to_string()).message;
            assert!(message.contains(error), "{id}: {message}");
            continue;
        }
        let table = read.unwrap_or_else(|error| panic!("{id}: {error}"));
        assert_eq!(json!(table.column_names()), case["columns"], "{id}");
        assert_eq!(rows(&table), expected(&case["cells"]), "{id}");
    }
}

#[test]
fn the_warnings_reach_the_dataset_and_the_options_hold_for_the_proposed_delimiter() {
    let folder = tempfile::tempdir().unwrap();
    let text = "# a, b, c\nx;y\n1;2\n3;4;5\n6;7\n";
    std::fs::write(folder.path().join("x.csv"), text).unwrap();
    let options = json!({"comment": "#", "on_bad_lines": "warn"});
    let data = load(folder.path(), "x.csv", options).unwrap();
    assert_eq!(data.blocks["train"].x[0].data, [1.0, 2.0, 6.0, 7.0]);
    assert_eq!(
        data.warnings,
        ["source 'x', table 'x.csv': 1 records with more than 2 fields are left out: 3"]
    );
}

#[test]
fn filter_cases_keep_the_same_rows_as_the_oracle() {
    let cases = cases();
    let all = expected(&cases["table"]["rows"]);
    let names = cases["table"]["columns"].as_array().unwrap();
    let columns = names.iter().enumerate().map(|(place, name)| {
        let cells = all.iter().map(|row| row[place].clone()).collect();
        Column::from_cells(name.as_str().unwrap(), cells)
    });
    let table = Frame {
        columns: columns.collect(),
        n_rows: all.len(),
        header_unit: "text".into(),
        numbered: false,
        counted: false,
        joined: None,
    };
    for case in cases["filters"].as_array().unwrap() {
        let id = &case["id"];
        let read = filtered_rows(&table, &params(json!({"filters": case["filters"]})));
        if let Some(error) = case["error"].as_str() {
            let message = read.expect_err(&id.to_string()).message;
            assert!(message.starts_with(error), "{id}: {message}");
            continue;
        }
        let kept: Vec<usize> = serde_json::from_value(case["kept"].clone()).unwrap();
        let kept: Vec<_> = kept.into_iter().map(|row| all[row].clone()).collect();
        assert_eq!(rows(&read.unwrap().unwrap()), kept, "{id}");
    }
}

fn write_parquet(path: &Path, columns: &[(&str, f64)]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let columns = columns.iter().map(|(name, value)| {
        let values: ArrayRef = Arc::new(Float64Array::from(vec![*value]));
        (*name, values)
    });
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let file = std::fs::File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

#[test]
fn a_folder_of_partitions_is_one_table() {
    let folder = tempfile::tempdir().unwrap();
    let scans = folder.path().join("scans");
    for (place, value) in [
        ("site=B%20C/year=2024", 3.0),
        ("site=A/year=2023", 1.0),
        ("site=A/year=2024", 2.0),
        ("site=A/_tmp", 9.0),
    ] {
        let path = scans.join(place).join("part-0.parquet");
        write_parquet(&path, &[("1000", value), ("1010", value + 1.0)]);
    }
    let read = |params: Value| load(folder.path(), "scans", params);
    let spectra = |params: Value| {
        let data = read(params).unwrap();
        let block = &data.blocks["train"];
        (block.feature_headers[0].clone(), block.x[0].data.clone())
    };
    let (names, values) =
        spectra(json!({"filters": [["site", "!=", "B C"]], "columns": ["1000", "year"]}));
    assert_eq!(names, ["1000", "year"]);
    assert_eq!(values, [1.0, 2023.0, 2.0, 2024.0]);
    let (_, values) = spectra(json!({"filters": [["year", "==", 2024]], "columns": ["1000"]}));
    assert_eq!(values, [2.0, 3.0]);

    write_parquet(
        &scans.join("site=A/year=2024/part-1.parquet"),
        &[("900", 0.0)],
    );
    let error = read(json!({})).unwrap_err();
    assert!(error.contains("of Parquet files: "), "{error}");
    assert!(error.contains("has the columns"), "{error}");
}

#[test]
fn a_protected_archive_needs_its_password() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let read = |mut params: Value| {
        params["delimiter"] = json!(";");
        load(&fixtures, "protected.zip", params)
    };
    let data = read(json!({"password": "secret"})).unwrap();
    assert_eq!(data.blocks["train"].x[0].data, [1.0, 2.0, 3.0, 4.0]);
    let error = read(json!({})).unwrap_err();
    let advice = "is protected: declare the loading parameter `password`";
    assert!(error.contains(advice), "{error}");
    let error = read(json!({"password": "wrong"})).unwrap_err();
    assert!(error.contains("the `password` does not open"), "{error}");
    assert!(!error.contains("wrong"), "{error}");
}
