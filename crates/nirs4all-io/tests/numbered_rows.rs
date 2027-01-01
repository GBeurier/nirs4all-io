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

/// A test reference joined on a shared site must not give its targets to the training rows.
#[test]
fn a_lookup_of_one_partition_stays_in_it() {
    let table = |id: &str| {
        json!({"id": id, "role": "mixed", "partition": id, "input": format!("{id}.csv"), "columns": [
            {"role": "features", "select": ["1000", "1010"]}, {"role": "metadata", "select": ["site"]}]})
    };
    let config = json!({"params": {"delimiter": ";"}, "sources": [table("train"), table("test"),
        {"id": "ref", "kind": "lookup", "partition": "test", "input": "ref.csv",
         "columns": [{"role": "targets", "select": ["y"]}],
         "join": {"to": "test", "on": "site", "how": "m:1", "coverage": "complete"}}]});
    let files = [
        ("train.csv", "site;1000;1010\nA;1;2\nB;3;4\n"),
        ("test.csv", "site;1000;1010\nA;5;6\nB;7;8\n"),
        ("ref.csv", "site;y\nA;90\nB;100\n"),
    ];
    let data = assembled(&files, config).unwrap();
    assert!(data.blocks["train"].y.is_none());
    assert_eq!(data.blocks["test"].y.as_ref().unwrap().data, [90.0, 100.0]);
}

/// These two numbers are the same as 64-bit floats.
#[test]
fn the_name_of_a_sample_is_its_exact_number() {
    let text = spectra(&["9007199254740992", "7", "8", "9"]);
    let folds = |name: &str| {
        let folds = format!("sample_id,fold\n{name},0\n7,0\n8,1\n9,1\n");
        let files = [("x.csv", &*text), ("folds.csv", &*folds)];
        assembled(&files, one_table(json!({"folds": {"file": "folds.csv"}})))
    };
    assert_eq!(folds("9007199254740992").unwrap().folds[0].1, [0, 1]);
    let refused = folds("9007199254740993").unwrap_err();
    assert!(refused.contains("names 1 of 4 samples"), "{refused}");
}

/// The partitions of the request put the rows in another order than the file.
#[test]
fn the_folds_of_a_file_keep_their_rows_under_declared_partitions() {
    let dir = folder(&[("x.csv", &spectra(&["a", "b", "c", "d", "e", "f"]))]);
    let read = |fold: Value, editable: bool| {
        let config = one_table(json!({"folds": {"inline": [fold]}}));
        let rows = json!({"partitions": {"train": [2, 3, 4, 5], "test": [0, 1]}});
        let request =
            json!({"input": config, "base_dir": dir.path(), "rows": rows, "editable": editable});
        read_dataset(serde_json::from_value(request).unwrap()).map_err(|error| error.message)
    };
    let item = read(json!({"train": [2, 3], "val": [4, 5]}), false)
        .unwrap()
        .item;
    assert_eq!(item["folds"][0]["train_sample_ids"], json!(["c", "d"]));
    assert_eq!(item["folds"][0]["validation_sample_ids"], json!(["e", "f"]));
    // An editable dataset has its rows in the order of the partitions too.
    let item = read(json!({"train": [2, 3], "val": [4, 5]}), true)
        .unwrap()
        .item;
    let view: Value = serde_json::from_str(item["view"].as_str().unwrap()).unwrap();
    let rows = &view["rows"];
    assert_eq!(rows["sample_ids"], json!(["c", "d", "e", "f", "a", "b"]));
    assert_eq!(rows["folds"], json!([[[0, 1], [2, 3]]]));
    let refused = read(json!({"train": [0, 2], "val": [3]}), false).unwrap_err();
    assert!(
        refused.contains("1 rows of the partition `test`"),
        "{refused}"
    );
}

/// `y.csv` has the same samples in another order.
#[test]
fn a_declared_key_that_is_no_column_is_refused() {
    let source = |id: &str, role: &str, key: &str| json!({"id": id, "role": role, "key": key, "input": format!("{id}.csv")});
    let config = json!({"params": {"delimiter": ";"}, "sample_index": {"by": "id", "key": "id"},
        "sources": [source("x", "features", "id"), source("y", "targets", "ID")]});
    let files = [
        ("x.csv", "id;1000\nA;1\nB;2\n"),
        ("y.csv", "id;protein\nB;20\nA;10\n"),
    ];
    let refused = assembled(&files, config).unwrap_err();
    assert!(
        refused.contains("source 'y': the key 'ID' is not one of its columns"),
        "{refused}"
    );
}

/// Each spectrum can have several targets: the numbers are those of the joined rows, before one leaves.
#[test]
fn the_numbers_of_repeated_rows_do_not_move_when_a_row_leaves() {
    let read = |x: &str, y: &str| {
        let config = json!({"params": {"delimiter": ";", "na": {"policy": "remove_sample"}}, "sources": [
            {"id": "x", "role": "mixed", "input": "x.csv", "key": "sid", "columns": [{"role": "features", "select": ["1000"]}]},
            {"id": "t", "role": "targets", "input": "y.csv", "columns": [{"role": "targets", "select": ["y"]}],
             "join": {"to": "x", "left_on": "sid", "right_on": "sid", "how": "1:m"}}],
            "partitions": {"by": "index", "train": [0, 1, 2], "test": [3]},
            "folds": {"inline": [{"train": [1], "val": [2]}]}});
        let data = assembled(&[("x.csv", x), ("y.csv", y)], config).unwrap();
        let y = |part: &str| data.blocks[part].y.as_ref().unwrap().data.clone();
        (y("train"), y("test"), data.folds)
    };
    let x = "sid;1000\nZ;5\nA;1\nB;2\nC;3\n";
    let y = "sid;y\nZ;0\nA;10\nA;11\nB;20\nC;30\n";
    assert_eq!(
        read(x, y),
        (vec![0., 10., 11.], vec![20.], vec![(vec![1], vec![2])])
    );
    let gone = (vec![10., 11.], vec![20.], vec![(vec![0], vec![1])]);
    assert_eq!(read(&x.replace("Z;5", "Z;NA"), y), gone);
    // The row that leaves is the only repeated one.
    let y = "sid;y\nZ;1\nZ;NA\nA;10\nB;20\nC;30\n";
    let (train, test, _) = read(x, y);
    assert_eq!((train, test), (vec![1., 10.], vec![20.]));
}

/// The column of `repetition` is a target only when the configuration names it as one.
#[test]
fn a_repetition_column_beside_the_targets_is_metadata() {
    let config = json!({"train_x": "x.csv", "train_y": "y.csv", "repetition": "plant", "params": {"delimiter": ";"}});
    let files = [
        ("x.csv", "1000;1010\n1;2\n3;4\n5;6\n"),
        ("y.csv", "plant;protein\n1;10\n1;11\n2;20\n"),
    ];
    let data = assembled(&files, config).unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.y_headers, ["protein"]);
    assert!(block.metadata.as_ref().unwrap().has_column("plant"));

    // It is the target of a file that has the names of the samples beside it only.
    let config = json!({"train_x": "x.csv", "train_y": "y.csv", "repetition": "plant", "params": {"delimiter": ";"}});
    let files = [files[0], ("y.csv", "sample_id;plant\n7;1\n8;1\n9;2\n")];
    let data = assembled(&files, config).unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.y_headers, ["plant"]);
    assert!(block.metadata.as_ref().unwrap().has_column("sample_id"));

    // A rule of one table: `auto` leaves the column, and a rule that selects it alone keeps it.
    let y = |targets: Value, others: Value| {
        let columns =
            json!([{"role": "targets", "select": targets}, {"role": "features", "select": others}]);
        let config = json!({"repetition": "plant", "params": {"delimiter": ";"},
            "sources": [{"id": "t", "role": "mixed", "input": "t.csv", "key": "id", "columns": columns}]});
        let table = "id;1000;1010;protein;plant\na;1;2;10;1\nb;3;4;11;1\nc;5;6;20;2\n";
        let block = assembled(&[("t.csv", table)], config)
            .unwrap()
            .blocks
            .swap_remove("train")
            .unwrap();
        assert!(!block.feature_headers[0].contains(&"plant".to_string()));
        block.y_headers
    };
    let bands = json!(["1000", "1010"]);
    assert_eq!(y(json!("auto"), json!("rest")), ["protein"]);
    assert_eq!(y(json!("auto"), bands), ["protein"]);
    assert_eq!(y(json!([3, 4]), json!("rest")), ["protein"]);
    let candidates = json!({"auto": {"candidates": ["plant", "protein"]}});
    assert_eq!(y(candidates, json!("rest")), ["protein"]);

    // The column can be the only one that `auto` metadata finds.
    let config = json!({"repetition": "plant", "params": {"delimiter": ";"}, "sources": [{"id": "t", "role": "mixed", "input": "t.csv", "key": "id", "columns": [
        {"role": "targets", "select": ["protein"]}, {"role": "metadata", "select": "auto"}, {"role": "features", "select": "rest"}]}]});
    let table = "id;1000;1010;protein;plant\na;1;2;10;P1\nb;3;4;11;P1\n";
    let data = assembled(&[("t.csv", table)], config).unwrap();
    assert!(data.blocks["train"]
        .metadata
        .as_ref()
        .unwrap()
        .has_column("plant"));
    for alone in [
        json!(-1),
        json!(["plant"]),
        json!({"auto": {"candidates": ["plant"]}}),
    ] {
        assert_eq!(y(alone, json!(["1000", "1010", "protein"])), ["plant"]);
    }
}

/// The record takes the names of the samples from the target.
#[test]
fn a_repetition_column_that_is_the_target_groups_the_rows() {
    let dir = tempfile::tempdir().unwrap();
    let put = |name: &str, text: &str| std::fs::write(dir.path().join(name), text).unwrap();
    put("x.csv", "1000;1010\n1;2\n3;4\n5;6\n");
    put("y.csv", "sample_id;plant\n7;1\n8;1\n9;2\n");
    put(
        "t.csv",
        "sample_id;1000;1010;plant\n7;1;2;P1\n8;3;4;P1\n9;5;6;P2\n",
    );
    let read = |input: Value| {
        let request = json!({"input": input, "base_dir": dir.path()});
        read_dataset(serde_json::from_value(request).unwrap())
            .unwrap()
            .item["dataset"]
            .clone()
    };
    let record = read(
        json!({"train_x": "x.csv", "train_y": "y.csv", "repetition": "plant", "params": {"delimiter": ";"}}),
    );
    assert_eq!(record["dataset"]["target_names"], json!(["plant"]));
    assert_eq!(record["dataset"]["y"]["values"], json!([1.0, 1.0, 2.0]));
    assert_eq!(record["origin_ids"], json!(["1", "1", "2"]));
    // The test data has the column in its metadata, and the training data in its targets.
    put("m.csv", "plant\n3\n3\n4\n");
    let record = read(
        json!({"train_x": "x.csv", "train_y": "y.csv", "test_x": "x.csv", "test_group": "m.csv", "repetition": "plant", "params": {"delimiter": ";"}}),
    );
    assert_eq!(record["origin_ids"], json!(["1", "1", "2", "3", "3", "4"]));
    // `01` is the same name in both, and a sample is in one partition only.
    put("y.csv", "sample_id;plant\n7;01\n8;01\n9;02\n");
    let files = json!({"train_x": "x.csv", "train_y": "y.csv", "repetition": "plant", "params": {"delimiter": ";"}});
    assert_eq!(read(files.clone())["origin_ids"], json!(["01", "01", "02"]));
    put("m.csv", "plant\n01\n3\n3\n");
    let mut shared = files;
    shared["test_x"] = json!("x.csv");
    shared["test_group"] = json!("m.csv");
    let record = read(shared);
    assert_eq!(
        record["origin_ids"],
        json!(["01", "01", "02", "01", "3", "3"])
    );
    let refused = nirs4all_io::core::public_dataset::normalize_dataset(&record).unwrap_err();
    assert!(
        refused.contains("An origin cannot cross partitions"),
        "{refused}"
    );
    // A missing cell makes decimal numbers of the others: `1.0` is still the plant `1`.
    put("y.csv", "sample_id;plant\n7;1\n8;\n9;2\n");
    put("m.csv", "plant\n1\nP3\nP3\n");
    let record = read(
        json!({"train_x": "x.csv", "train_y": "y.csv", "test_x": "x.csv", "test_group": "m.csv", "repetition": "plant", "params": {"delimiter": ";"}}),
    );
    assert_eq!(record["origin_ids"][0], record["origin_ids"][3]);
    nirs4all_io::core::public_dataset::normalize_dataset(&record).unwrap_err();
    let columns =
        json!([{"role": "targets", "select": ["plant"]}, {"role": "features", "select": "rest"}]);
    let record = read(json!({"repetition": "plant", "params": {"delimiter": ";"},
        "sources": [{"id": "t", "role": "mixed", "input": "t.csv", "key": "sample_id", "columns": columns}]}));
    assert_eq!(record["dataset"]["target_names"], json!(["plant"]));
    assert_eq!(record["origin_ids"], json!(["P1", "P1", "P2"]));
}

/// A policy can remove the column of a key that has a missing cell.
#[test]
fn a_removed_key_is_refused() {
    let source = |id: &str, role: &str| json!({"id": id, "role": role, "key": "id", "input": format!("{id}.csv")});
    let config = json!({"params": {"delimiter": ";", "na": {"policy": "remove_feature"}},
        "sources": [source("x", "features"), source("y", "targets")]});
    let files = [
        ("x.csv", "id;1000\nA;1\n;2\n"),
        ("y.csv", "id;protein\nB;20\nA;10\n"),
    ];
    let refused = assembled(&files, config).unwrap_err();
    assert!(refused.contains("source 'x': the key 'id'"), "{refused}");
}

/// `01` and `1` are two lots.
#[test]
fn the_names_of_a_repetition_column_stay_as_written() {
    let config = json!({"repetition": "lot", "sources": [{"id": "x", "role": "mixed", "input": "x.csv",
        "params": {"delimiter": ";"}, "columns": [{"role": "targets", "select": ["protein"]},
            {"role": "metadata", "select": ["lot"]}, {"role": "features", "select": "rest"}]}]});
    let text = "lot;1000;1010;protein\n01;1;2;3\n01;3;4;3\n1;5;6;4\n1;7;8;4\n";
    let item = record(&[("x.csv", text)], config).unwrap();
    assert_eq!(item["dataset"]["origin_ids"], json!(["01", "01", "1", "1"]));
}
