// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The typed dataset of a request: files, arrays and a written record of the same rows are one
//! dataset.
use std::path::Path;

use nirs4all_io::api::LoadLimits;
use nirs4all_io::core::dataset::{Built, CheckedDataset, NamesFrom, SignalType, Unnamed};
use nirs4all_io::read_dataset::{build_dataset, given_rows, read_rows, DatasetRequest};
use serde_json::{json, Value};

const FILES: [(&str, &str); 7] = [
    ("X.csv", "1000;1010\n0.1;0.2\n0.3;0.4\n0.5;0.6\n"),
    ("Y.csv", "protein\n1.5\n2.5\n3.5\n"),
    ("M.csv", "site;depth\nn;10\ns;20\nn;30\n"),
    ("Xt.csv", "1000;1010\n0.7;0.8\n"),
    ("Yt.csv", "protein\n4.5\n"),
    ("Mt.csv", "site;depth\ns;40\n"),
    ("X2.csv", "500\n1\n2\n3\n"),
];

fn request(request: Value) -> DatasetRequest {
    serde_json::from_value(request).unwrap()
}

fn build(given: Value) -> Result<Built, String> {
    build_dataset(request(given)).map_err(|error| error.message)
}

fn checked(given: Value) -> CheckedDataset {
    build(given).unwrap().dataset.check().unwrap()
}

/// A folder with the files, and with others in their place.
fn folder(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in FILES.iter().chain(files) {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    dir
}

/// The training and the test files, with other keys.
fn from_files(folder: &Path, more: &Value) -> Value {
    let mut config = json!({
        "train_x": "X.csv", "train_y": "Y.csv", "train_group": "M.csv",
        "test_x": "Xt.csv", "test_y": "Yt.csv", "test_group": "Mt.csv",
        "global_params": {"delimiter": ";", "header_unit": "nm"},
    });
    for (key, value) in more.as_object().unwrap() {
        config[key] = value.clone();
    }
    json!({"input": config, "base_dir": folder, "rows": {"name": "corn"}})
}

#[test]
fn files_arrays_and_a_written_record_give_one_dataset() {
    let folder = folder(&[]);
    let files = checked(from_files(folder.path(), &json!({})));
    let arrays = checked(json!({
        "matrices": [[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]],
        "rows": {
            "name": "corn", "sources": [{"headers": [1000, 1010], "unit": "nm"}],
            "partitions": ["train", "train", "train", "test"],
            "targets": [[1.5, 2.5, 3.5, 4.5]], "target_names": ["protein"],
            "metadata": {"site": ["n", "s", "n", "s"], "depth": [10, 20, 30, 40]},
        },
    }));
    assert_eq!(files.rows.unnamed, Unnamed::All);
    assert_eq!(files.record(), arrays.record());
    assert_eq!(files.identity(), arrays.identity());

    let path = folder.path().join("record.json");
    std::fs::write(&path, files.record().to_string()).unwrap();
    for input in [json!(path), files.record()] {
        let read = checked(json!({"input": input}));
        assert_eq!(read.identity(), files.identity());
        let refused = build(json!({"input": input, "rows": {"targets": [[1, 2, 3, 4]]}}));
        let told = "this file is the record of a dataset, which holds its targets";
        assert!(refused.unwrap_err().starts_with(told));
    }
}

/// The reader of typed columns and the one of JSON cells follow the same rules.
#[test]
fn the_rows_of_files_are_those_of_their_cells() {
    let scans = json!({
        "sources": [{"name": "A", "train_x": "A.csv"}, {"name": "B", "train_x": "B.csv"}],
        "shared_targets": {"path": "S.csv"}, "global_params": {"delimiter": ";"},
        "repetitions": {"sample": "sample_id", "repetition": "rep", "join": "mean"},
        "train_x": null, "train_y": null, "train_group": null,
        "test_x": null, "test_y": null, "test_group": null,
    });
    let of_scans = [
        ("A.csv", "sample_id;rep;1000\na;1;0.1\na;2;0.3\nb;1;0.5\n"),
        ("B.csv", "sample_id;rep;500\nb;1;5\na;1;1\na;2;2\n"),
        ("S.csv", "sample_id;protein\nb;20\na;10\n"),
    ];
    let none = json!({});
    let cases: [(&str, &[(&str, &str)], Value); 14] = [
        ("amounts", &[], none.clone()),
        (
            "classes",
            &[
                ("Y.csv", "kind\noat\nrye\noat\n"),
                ("Yt.csv", "kind\nrye\n"),
            ],
            none.clone(),
        ),
        (
            "whole numbers",
            &[("Y.csv", "kind\n1\n2\n1\n"), ("Yt.csv", "kind\n2\n")],
            json!({"task_type": "classification"}),
        ),
        (
            "numbers beside classes",
            &[
                ("Y.csv", "a;b\n1;oat\n2;rye\n3;oat\n"),
                ("Yt.csv", "b;a\noat;4.5\n"),
            ],
            none.clone(),
        ),
        (
            "a missing target",
            &[("Y.csv", "a;b\n1;5\n;6\n3;7\n"), ("Yt.csv", "a;b\n4;8\n")],
            none.clone(),
        ),
        (
            "no target in the test",
            &[],
            json!({"test_y": null, "test_group": null}),
        ),
        (
            "metadata of several kinds",
            &[
                (
                    "M.csv",
                    "site;depth;ripe\nn;1.5;true\n;20;false\nn;x;true\n",
                ),
                ("Mt.csv", "site;lot\ns;007\n"),
            ],
            none.clone(),
        ),
        (
            "bands in another order",
            &[("Xt.csv", "1010;1020;1000\n0.8;9;0.7\n")],
            none.clone(),
        ),
        (
            "a band that the test lacks",
            &[("Xt.csv", "1000;1020\n0.7;0.8\n")],
            none.clone(),
        ),
        (
            "a missing cell",
            &[("X.csv", "1000;1010\n0.1;\n0.3;0.4\n0.5;0.6\n")],
            none.clone(),
        ),
        (
            "a text among the spectra",
            &[("X.csv", "1000;1010\n0.1;x\n0.3;0.4\n0.5;0.6\n")],
            none.clone(),
        ),
        (
            "scans of one sample",
            &[],
            json!({"aggregate": "site", "test_x": null, "test_y": null, "test_group": null}),
        ),
        (
            "two sources",
            &[],
            json!({"train_x": ["X.csv", "X2.csv"], "test_x": null, "test_y": null, "test_group": null, "aggregate": "site"}),
        ),
        ("scans in their files", &of_scans, scans),
    ];
    for (case, files, config) in cases {
        let folder = folder(files);
        let mut given = from_files(folder.path(), &config);
        // A key that a case sets to null is absent.
        let input = given["input"].as_object_mut().unwrap();
        input.retain(|_, value| !value.is_null());
        let cells = read_rows(request(given.clone()), vec![], LoadLimits::default());
        let typed = given_rows(request(given), vec![], LoadLimits::default());
        let (cells, typed) = match (cells, typed) {
            (Ok(cells), Ok(typed)) => (cells.given().unwrap(), typed),
            (Err(cells), Err(typed)) => {
                assert_eq!(cells.message, typed.message, "{case}");
                continue;
            }
            (cells, typed) => panic!("{case}: {:?}, {:?}", cells.err(), typed.err()),
        };
        assert_eq!(cells.1, typed.1, "{case}");
        let (cells, typed) = match (cells.0.build(), typed.0.build()) {
            (Ok(cells), Ok(typed)) => (cells, typed),
            (cells, typed) => {
                assert_eq!(cells.err(), typed.err(), "{case}");
                continue;
            }
        };
        assert_eq!(cells.warnings, typed.warnings, "{case}");
        let [cells, typed] = [cells, typed].map(|built| built.dataset.check().unwrap());
        assert_eq!(cells.item(), typed.item(), "{case}");
        assert_eq!(cells.identity(), typed.identity(), "{case}");
    }
}

#[test]
fn a_text_among_the_spectra_is_refused() {
    let folder = folder(&[("X.csv", "1000;1010\n0.1;x\n0.3;0.4\n0.5;0.6\n")]);
    let refused = build(from_files(folder.path(), &json!({}))).unwrap_err();
    assert!(
        refused.contains("has text among the spectra: column '1010', row 1: 'x'."),
        "{refused}"
    );
}

#[test]
fn the_signal_of_a_request_is_that_of_every_source() {
    let signal = |name: &str| {
        let built = build(json!({"matrices": [[[1, 2]], [[3]]], "signal_type": name}));
        let sources = built.unwrap().dataset.sources.into_iter();
        sources.map(|source| source.signal).collect::<Vec<_>>()
    };
    assert_eq!(signal("absorbance"), [Some(SignalType::Absorbance); 2]);
    assert_eq!(signal("auto"), [None::<SignalType>; 2]);
    assert!(build(json!({"matrices": [[[1]]], "signal_type": "loud"})).is_err());
}

#[test]
fn a_request_has_files_or_arrays() {
    for (given, told) in [
        (json!({}), "needs `input`"),
        (json!({"input": "none.csv"}), "there is no file `none.csv`"),
        (
            json!({"input": "none.csv", "matrices": [[[1]]]}),
            "write `input` or `matrices`",
        ),
        (
            json!({"target": "y", "matrices": [[[1]]]}),
            "`rows.targets`",
        ),
        (
            json!({"metadata": "site", "matrices": [[[1]]]}),
            "`rows.metadata`",
        ),
    ] {
        let refused = build(given).unwrap_err();
        assert!(refused.contains(told), "{refused}");
    }
    let named = build(json!({"matrices": [[[1, 2]]], "rows": {"targets": [[5]]}})).unwrap();
    assert_eq!(named.dataset.name, "array_dataset");
    let target = named.dataset.target.unwrap();
    assert_eq!(target.names_from, NamesFrom::Nobody);
}
