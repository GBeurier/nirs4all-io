// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A ZIP archive gives the member that is named, or the only file that can be
//! the data. The cases are shared with the Python oracle (`tests/test_zip_members.py`).

use std::io::Write;
use std::path::Path;

use nirs4all_io::core::spec::dataset_spec::LoadingParams;
use nirs4all_io::core::spec::DatasetSpec;
use nirs4all_io::materialize::{assemble, assemble_with_limits, read_table, LoadLimits};
use serde_json::{json, Value};

fn write_zip(path: &Path, entries: &[(&str, &[u8])]) {
    let mut archive = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    let options = zip::write::SimpleFileOptions::default();
    for (name, content) in entries {
        if name.ends_with('/') {
            archive.add_directory(*name, options).unwrap();
        } else {
            archive.start_file(*name, options).unwrap();
            archive.write_all(content).unwrap();
        }
    }
    archive.finish().unwrap();
}

fn features(params: &Value, sources: &[Value]) -> DatasetSpec {
    let sources: Vec<Value> = sources
        .iter()
        .enumerate()
        .map(|(index, source)| {
            let mut source = source.clone();
            source["id"] = json!(format!("s{index}"));
            source["role"] = json!("features");
            source
        })
        .collect();
    let mut params = params.clone();
    params["delimiter"] = json!(";");
    DatasetSpec::from_value(&json!({"params": params, "sources": sources})).unwrap()
}

#[test]
fn member_vectors_load_the_same_file_or_give_the_same_message_as_the_oracle() {
    let vectors: Value =
        serde_json::from_str(include_str!("fixtures/zip_member_vectors.json")).unwrap();
    for case in vectors["rows"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.zip");
        let entries: Vec<(&str, &[u8])> = case["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| {
                (
                    entry[0].as_str().unwrap(),
                    entry[1].as_str().unwrap().as_bytes(),
                )
            })
            .collect();
        write_zip(&path, &entries);
        let spec = features(&case["params"], &[json!({"input": "data.zip"})]);
        let loaded = assemble(&spec, dir.path());
        if let Some(message) = case.get("error").and_then(Value::as_str) {
            let expected = message.replace("{zip}", &path.to_string_lossy());
            assert_eq!(loaded.unwrap_err().message, expected, "{id}");
            continue;
        }
        let data = loaded.unwrap_or_else(|error| panic!("{id}: {error}"));
        let block = &data.blocks["train"];
        assert_eq!(json!(block.feature_headers[0]), case["headers"], "{id}");
        assert_eq!(json!(block.x[0].data), case["x"], "{id}");
    }
}

#[test]
fn two_sources_read_two_members_of_an_archive_that_is_read_once() {
    let dir = tempfile::tempdir().unwrap();
    write_zip(
        &dir.path().join("data.zip"),
        &[
            ("a.csv", b"a;b\n1;2\n3;4\n".as_slice()),
            ("b.csv", b"c\n5,5\n6,5\n".as_slice()),
        ],
    );
    let spec = features(
        &json!({}),
        &[
            json!({"input": "data.zip", "params": {"member": "b.csv", "decimal_separator": ","}}),
            json!({"input": "data.zip", "params": {"member": "a.csv"}}),
        ],
    );
    let limits = LoadLimits {
        max_files: 1,
        ..LoadLimits::default()
    };
    let data = assemble_with_limits(&spec, dir.path(), limits).unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.feature_headers, vec![vec!["c"], vec!["a", "b"]]);
    assert_eq!(block.x[0].data, vec![5.5, 6.5]);
    assert_eq!(block.x[1].data, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn a_workbook_member_is_read_as_the_workbook_itself() {
    let workbook = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spectra_refs.xlsx");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data.zip");
    let content = std::fs::read(&workbook).unwrap();
    write_zip(
        &path,
        &[
            ("readme.txt", b"notes".as_slice()),
            ("book.xlsx", content.as_slice()),
        ],
    );
    let params = LoadingParams::default();
    let expected = read_table(&workbook, &params).unwrap();
    let table = read_table(&path, &params).unwrap();
    assert_eq!(table.column_names(), expected.column_names());
    assert_eq!(table.n_rows, expected.n_rows);
}

#[test]
fn tar_archives_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut tar = b"x.csv".to_vec();
    tar.resize(512, 0);
    tar.extend(b"a;b\n1;2\n");
    let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    gzip.write_all(&tar).unwrap();
    let gzip = gzip.finish().unwrap();
    for (name, content) in [("x.tar", &tar), ("x.tar.gz", &gzip), ("x.tgz", &gzip)] {
        std::fs::write(dir.path().join(name), content).unwrap();
        let error = assemble(&features(&json!({}), &[json!({"input": name})]), dir.path())
            .unwrap_err()
            .message;
        assert!(
            error.contains("binary content is not a delimited table"),
            "{error}"
        );
    }
}
