// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Which rows the numbers and the names of partitions and folds stand for.

use nirs4all_io::core::materialize::AssembledDataset;
use nirs4all_io::core::spec::{normalize_to_spec_dict, DatasetSpec};
use nirs4all_io::materialize::assemble;
use nirs4all_io::read_dataset::{read_dataset, DatasetRequest};
use serde_json::{json, Value};

/// The files in one folder and a configuration that names them.
fn folder(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    dir
}

fn assembled(files: &[(&str, &str)], config: Value) -> Result<AssembledDataset, String> {
    let dir = folder(files);
    let spec = normalize_to_spec_dict(&config).and_then(|spec| DatasetSpec::from_value(&spec));
    assemble(&spec.unwrap(), dir.path()).map_err(|error| error.message)
}

fn record(files: &[(&str, &str)], config: Value) -> Result<Value, String> {
    let dir = folder(files);
    let request = json!({"input": config, "base_dir": dir.path()});
    let request: DatasetRequest = serde_json::from_value(request).unwrap();
    let read = read_dataset(request).map_err(|error| error.message)?;
    Ok(read.item)
}

/// A table of spectra with one row for each name.
fn spectra(names: &[&str]) -> String {
    let rows = names.iter().enumerate();
    let rows = rows.map(|(row, name)| format!("{name};{row}.5;0.{row}1;0.{row}2;0.{row}3\n"));
    format!(
        "sample_id;protein;1000;1100;1200\n{}",
        rows.collect::<String>()
    )
}

fn one_table(more: Value) -> Value {
    let mut config = json!({
        "sources": [{"id": "x", "role": "mixed", "input": "x.csv", "params": {"delimiter": ";"}, "columns": [
            {"role": "targets", "select": ["protein"]}, {"role": "metadata", "select": ["sample_id"]},
            {"role": "features", "select": "rest"}]}],
        "sample_index": {"by": "id", "key": "sample_id"}
    });
    let more = more.as_object().unwrap().clone();
    config.as_object_mut().unwrap().extend(more);
    config
}

/// The record names the rows that the file put in each fold, whatever the names look like.
#[test]
fn the_folds_of_a_file_keep_their_samples_in_the_record() {
    for names in [
        ["a", "b", "c", "d"],
        ["1", "2", "3", "4"],
        ["3", "0", "2", "1"],
    ] {
        let [a, b, c, d] = names;
        let folds = format!("sample_id,fold\n{a},0\n{b},0\n{c},1\n{d},1\n");
        let files = [("x.csv", &*spectra(&names)), ("folds.csv", &*folds)];
        let item = record(&files, one_table(json!({"folds": {"file": "folds.csv"}}))).unwrap();
        assert_eq!(item["folds"][0]["validation_sample_ids"], json!([a, b]));
        assert_eq!(item["folds"][0]["train_sample_ids"], json!([c, d]));
        assert_eq!(item["folds"][1]["validation_sample_ids"], json!([c, d]));
    }
}

/// The names of the training rows are numbers, and the test rows have the numbers of these rows.
#[test]
fn a_fold_never_takes_a_test_row_for_a_training_row() {
    let text = spectra(&["10", "11", "12", "13", "0", "1"]);
    let files = [("x.csv", &*text)];
    let more = json!({
        "partitions": {"by": "index", "train": [0, 1, 2, 3], "test": [4, 5]},
        "folds": {"inline": [{"train": [0, 1], "val": [2, 3]}]}
    });
    let item = record(&files, one_table(more)).unwrap();
    assert_eq!(item["folds"][0]["train_sample_ids"], json!(["10", "11"]));
    assert_eq!(
        item["folds"][0]["validation_sample_ids"],
        json!(["12", "13"])
    );
}

/// The column of the file names samples, and the specification also names scans.
#[test]
fn the_sample_names_of_a_fold_file_are_not_scan_names() {
    let scans = (1..=6).map(|scan| format!("{scan};{};0.{scan};0.2;0.3\n", (scan + 1) / 2));
    let text = format!(
        "scan_id;sample_id;1000;1100;1200\n{}",
        scans.collect::<String>()
    );
    for column in ["sample_id", "sample"] {
        let folds = format!("{column},fold\n1,0\n2,1\n3,1\n");
        let config = json!({
            "sources": [{"id": "x", "role": "mixed", "input": "x.csv", "params": {"delimiter": ";"}, "columns": [
                {"role": "metadata", "select": ["sample_id", "scan_id"]}, {"role": "features", "select": "rest"}]}],
            "sample_index": {"by": "id", "key": "sample_id", "observation_id": "scan_id"},
            "folds": {"file": "folds.csv"}
        });
        let data = assembled(&[("x.csv", &*text), ("folds.csv", &*folds)], config).unwrap();
        assert_eq!(data.folds[0], (vec![2, 3, 4, 5], vec![0, 1]));
    }
}

/// The row 1 has a missing value and leaves the dataset: the other numbers keep their rows.
#[test]
fn the_rows_of_a_partition_do_not_move_when_a_row_leaves() {
    let text = spectra(&["r0", "r1", "r2", "r3", "r4", "r5"]).replace("0.11;", "NA;");
    let lists = [("train", json!([0, 1, 2])), ("test", json!([3, 4]))];
    let mut inline = json!({"by": "index"});
    let mut files = json!({"by": "index_file"});
    for (part, rows) in &lists {
        inline[part] = rows.clone();
        files[format!("{part}_file")] = json!(format!("{part}.json"));
    }
    for partitions in [inline, files] {
        let config = one_table(json!({
            "partitions": partitions, "params": {"na": {"policy": "remove_sample"}},
            "folds": {"inline": [{"train": [0], "val": [2]}]}
        }));
        let sources = [
            ("x.csv", &*text),
            ("train.json", "[0, 1, 2]"),
            ("test.json", "[3, 4]"),
        ];
        let data = assembled(&sources, config).unwrap();
        let names = |part: &str| {
            let metadata = data.blocks[part].metadata.as_ref().unwrap();
            metadata.str_column("sample_id")
        };
        assert_eq!(names("train"), ["r0", "r2"]);
        assert_eq!(names("test"), ["r3", "r4"]);
        assert_eq!(data.folds, [(vec![0], vec![1])]);
        let lost = "partitions: 1 rows of the partitions are no longer in the dataset";
        assert!(
            data.warnings.iter().any(|one| one.starts_with(lost)),
            "{:?}",
            data.warnings
        );
    }
}

#[test]
fn a_fold_file_needs_the_names_of_its_columns() {
    let config = || one_table(json!({"folds": {"file": "folds.csv"}}));
    let text = spectra(&["a", "b", "c", "d"]);
    for header in ["train,val", "train,test", "a,b"] {
        let folds = format!("{header}\n0,2\n1,3\n");
        let files = [("x.csv", &*text), ("folds.csv", &*folds)];
        let error = assembled(&files, config()).unwrap_err();
        assert!(error.contains(&header.replace(',', ", ")), "{error}");
    }
    let files = [
        ("x.csv", &*text),
        ("folds.csv", "fold_0,fold_1\n0,2\n1,3\n"),
    ];
    let data = assembled(&files, config()).unwrap();
    assert_eq!(data.folds[0], (vec![0, 1], vec![2, 3]));
}

/// A row without a match in the second source has no spectrum there, and no variation of it.
#[test]
fn an_unmatched_row_has_no_variation() {
    let second = "sample_id;a;b\ns1;1;2\ns2;3;4\n";
    let config = json!({
        "sources": [
            {"id": "x", "role": "mixed", "input": "x.csv", "params": {"delimiter": ";"}, "columns": [
                {"role": "metadata", "select": ["sample_id"]}, {"role": "features", "select": "rest"}]},
            {"id": "z", "role": "mixed", "input": "z.csv", "params": {"delimiter": ";"}, "columns": [
                {"role": "metadata", "select": ["sample_id"]}, {"role": "features", "select": "rest"}],
             "variations": [{"name": "snv", "input": "snv.csv"}],
             "join": {"to": "x", "on": "sample_id", "how": "1:1", "coverage": "warn"}}
        ]
    });
    let files = [
        (
            "x.csv",
            "sample_id;1000;1100\ns0;0.1;0.2\ns1;0.3;0.4\ns2;0.5;0.6\n",
        ),
        ("z.csv", second),
        ("snv.csv", "a;b\n10;20\n30;40\n"),
    ];
    let data = assembled(&files, config).unwrap();
    let block = &data.blocks["train"];
    let (_, variation) = &block.processings[1][0];
    assert!(block.x[1].data[..2].iter().all(|cell| cell.is_nan()));
    assert!(variation.data[..2].iter().all(|cell| cell.is_nan()));
    assert_eq!(variation.validity, [false, false, true, true, true, true]);
    assert_eq!(variation.data[2..], [10.0, 20.0, 30.0, 40.0]);
}
