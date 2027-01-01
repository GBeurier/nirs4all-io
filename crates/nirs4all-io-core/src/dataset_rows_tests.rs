// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use serde_json::{json, Value};

use super::*;

/// The record of rows with one source of two columns.
fn read(rows: Value) -> Result<DatasetRecord> {
    let mut rows = rows;
    if rows["sources"].is_null() {
        let count = ["partitions", "targets"]
            .iter()
            .find_map(|name| match &rows[name] {
                Value::Array(cells) if name == &"targets" => {
                    cells.first()?.as_array().map(Vec::len)
                }
                Value::Array(names) => Some(names.len()),
                _ => None,
            });
        rows["sources"] = json!([{"shape": [count.unwrap_or(4), 2]}]);
    }
    let rows: DatasetRows = serde_json::from_value(rows).map_err(|error| error.to_string())?;
    rows.record()
}

fn item(rows: Value) -> Value {
    read(rows).expect("a record").item
}

fn refused(rows: Value) -> String {
    read(rows).expect_err("a refusal")
}

fn data(rows: Value) -> Value {
    item(rows)["dataset"]["dataset"].clone()
}

#[test]
fn each_row_needs_its_name_also_when_the_partitions_order_the_rows() {
    let rows = |names: Value| {
        json!({"partitions": {"train": [2, 0], "test": [1]}, "targets": [[1.0, 2.0, 3.0]],
               "sample_ids": names, "sources": [{"shape": [3, 2]}]})
    };
    let read = data(rows(json!(["a", "b", "c"])));
    assert_eq!(read["sample_ids"], json!(["c", "a", "b"]));
    for (names, expected) in [
        (
            json!(["a", "b"]),
            "3 samples need one sample id each, got 2",
        ),
        (
            json!(["a", "a", "b"]),
            "the sample id 'a' is on several rows",
        ),
        (json!([1, 2, "1"]), "the sample id '1' is on several rows"),
        (json!(["a", " ", "b"]), "1 of 3 rows have no sample id"),
        (json!(["a", "b", null]), "1 of 3 rows have no sample id"),
    ] {
        let found = refused(rows(names));
        assert!(found.contains(expected), "{found}");
    }
}

#[test]
fn rows_without_a_partition_train_and_have_their_numbers_as_names() {
    let item = item(json!({"name": "wheat", "targets": [[1.5, 2.5, 3.5]]}));
    let (record, data) = (&item["dataset"], &item["dataset"]["dataset"]);
    assert_eq!(
        (&record["schema"], &record["origin_ids"]),
        (&json!("nirs4all.dataset.v1"), &json!(["s0", "s1", "s2"]))
    );
    assert_eq!(
        (&data["name"], &data["sample_ids"]),
        (&json!("wheat"), &json!(["s0", "s1", "s2"]))
    );
    assert_eq!(
        data["partitions"]["values"],
        json!(["train", "train", "train"])
    );
    assert_eq!(
        data["y"],
        json!({"dtype": "float64", "shape": [3], "values": [1.5, 2.5, 3.5]})
    );
    assert_eq!(
        (
            &data["target_names"],
            &data["target_mask"]["values"],
            &data["task_type"]
        ),
        (&json!(["y"]), &json!([true, true, true]), &Value::Null)
    );
    assert_eq!(item.as_object().unwrap().len(), 1);
    crate::public_dataset::normalize_dataset(&filled(record)).expect("a record that Core reads");
}

/// A record with the numbers of the host in its sources.
fn filled(record: &Value) -> Value {
    let mut record = record.clone();
    for source in record["dataset"]["sources"].as_array_mut().unwrap() {
        let shape = source["array"]["shape"].clone();
        let row = vec![0.5; shape[1].as_u64().unwrap() as usize];
        source["array"]["values"] = json!(vec![row; shape[0].as_u64().unwrap() as usize]);
    }
    record
}

#[test]
fn the_rows_go_by_partition_in_the_order_of_the_partitions() {
    let read = read(json!({
        "partitions": {"test": [3, 1], "train": [0, 2]}, "targets": [[0.5, 1.5, 2.5, 3.5]], "metadata": {"lot": ["a", "b", "c", "d"]},
    }));
    let read = read.unwrap();
    let data = &read.item["dataset"]["dataset"];
    assert_eq!(read.rows, Some(vec![3, 1, 0, 2]));
    assert_eq!(
        data["partitions"]["values"],
        json!(["test", "test", "train", "train"])
    );
    assert_eq!(data["y"]["values"], json!([3.5, 1.5, 0.5, 2.5]));
    assert_eq!(data["metadata"]["lot"], json!(["d", "b", "a", "c"]));
    assert_eq!(data["sample_ids"], json!(["s0", "s1", "s2", "s3"]));
}

#[test]
fn a_train_alone_leaves_the_rows_after_its_last_one_for_the_test() {
    let given = |partitions: Value| {
        let partitions = serde_json::from_value(partitions).unwrap();
        partition_rows(&partitions, 6, true).map(|rows| json!(rows))
    };
    assert_eq!(
        given(json!({"train": 4})),
        Ok(json!({"train": [0, 1, 2, 3], "test": [4, 5]}))
    );
    assert_eq!(
        given(json!({"train": [0, 2]})),
        Ok(json!({"train": [0, 2], "test": [3, 4, 5]}))
    );
    assert_eq!(
        given(json!({"train": 2, "val": [2, 3]})),
        Ok(json!({"train": [0, 1], "val": [2, 3]}))
    );
    assert_eq!(
        given(json!({"test": 6})),
        Ok(json!({"test": [0, 1, 2, 3, 4, 5]}))
    );
    assert_eq!(given(json!({})), Ok(json!({"train": [0, 1, 2, 3, 4, 5]})));
    let refused = |partitions: Value| given(partitions).unwrap_err();
    assert!(refused(json!({"train": 7})).contains("Invalid partition size for 'train': 7"));
    assert!(refused(json!({"train": -1})).contains("Invalid partition size"));
    assert!(refused(json!({"train": [9]})).contains("has the row 9, and the last row is 5"));
    assert!(refused(json!({"train": [0, 1], "test": [1]})).contains("occurs more than once"));
    assert!(
        refused(json!({"train": 0, "val": [1]})).contains("validation partition requires nonempty")
    );
    let partitions = serde_json::from_value(json!({"train": 2, "val": [3]})).unwrap();
    assert!(partition_rows(&partitions, 6, false)
        .unwrap_err()
        .contains("with targets"));
}

#[test]
fn a_partition_with_another_name_is_apart() {
    let read = read(json!({
        "partitions": ["train", "other", "train", "other", "test"], "targets": [[0.5, 1.5, 2.5, 3.5, 4.5]], "metadata": {"lot": ["a", "b", "c", "d", "e"]},
        "folds": [[[0], [2]]],
    }));
    let read = read.unwrap();
    let data = &read.item["dataset"]["dataset"];
    assert_eq!(
        (read.rows, json!(read.apart)),
        (Some(vec![0, 2, 4]), json!({"other": [1, 3]}))
    );
    assert_eq!(read.item["row_numbers"], json!([0, 2, 4]));
    assert_eq!(
        read.item["operands"],
        json!({"domains": {"other": {"mode": "partition", "origins": {"other:0": "s1", "other:1": "s3"}}}})
    );
    assert_eq!(
        (&data["sample_ids"], &data["metadata"]["lot"]),
        (&json!(["s0", "s2", "s4"]), &json!(["a", "c", "e"]))
    );
    assert_eq!(data["y"]["values"], json!([0.5, 2.5, 4.5]));
    assert_eq!(
        read.item["folds"],
        json!([{"fold_id": "fold0", "train_sample_ids": ["s0"], "validation_sample_ids": ["s2"]}])
    );
}

#[test]
fn targets_without_a_task_are_measured_values_or_the_text_of_classes() {
    let y = |cells: Value| data(json!({"targets": [cells]}))["y"].clone();
    assert_eq!(
        y(json!([1, 2, 3])),
        json!({"dtype": "float64", "shape": [3], "values": [1.0, 2.0, 3.0]})
    );
    assert_eq!(
        y(json!(["b", "aa", "b"])),
        json!({"dtype": "<U2", "shape": [3], "values": ["b", "aa", "b"]})
    );
    let dtype = |cells: Value| {
        data(json!({"targets": [cells], "target_dtype": "float32"}))["y"]["dtype"].clone()
    };
    assert_eq!(
        (dtype(json!([1.5, null])), dtype(json!(["a", "b"]))),
        (json!("float32"), json!("<U1"))
    );
    let two = data(json!({"targets": [[1.5, 2.5], [3, 4]]}));
    assert_eq!(
        (&two["y"]["values"], &two["target_names"]),
        (&json!([[1.5, 3.0], [2.5, 4.0]]), &json!(["y0", "y1"]))
    );
    assert!(refused(json!({"targets": [[9007199254740993_i64, 1]]})).contains("beyond 2**53"));
}

#[test]
fn a_declared_task_reads_the_targets() {
    let y = |task: &str, cells: Value| {
        let data = data(json!({"targets": [cells], "task_type": task}));
        (data["y"]["values"].clone(), data["task_type"].clone())
    };
    assert_eq!(
        y("regression", json!(["1.5", "2"])),
        (json!([1.5, 2.0]), json!("regression"))
    );
    assert_eq!(
        y("binary", json!([0.0, 1.0])),
        (json!([0, 1]), json!("classification"))
    );
    assert_eq!(
        y("classification", json!([0.5, 1.0])).0,
        json!(["0.5", "1.0"])
    );
    assert_eq!(y("multiclass", json!(["9", "5"])).0, json!(["9", "5"]));
    assert!(
        refused(json!({"targets": [[1]], "task_type": "clustering"})).contains("Unknown task_type")
    );
    let read =
        read(json!({"targets": [["1.5", "<LOD", "2.5"]], "task_type": "regression"})).unwrap();
    assert!(read.target_warning.unwrap().contains("<LOD"));
    assert_eq!(
        read.item["dataset"]["dataset"]["target_mask"]["values"],
        json!([true, false, true])
    );
    let words = json!({"targets": [["1.5", "<LOD", "2.5"]], "task_type": "regression", "refuse_missing": true});
    assert!(refused(words).contains("<LOD"));
}

#[test]
fn a_missing_target_has_a_mask() {
    let item = item(json!({"targets": [[null, 2.5, null]]}));
    let data = &item["dataset"]["dataset"];
    assert_eq!(
        (&item["dataset"]["schema"], &data["schema_version"]),
        (&json!("nirs4all.dataset.v2"), &json!(1))
    );
    assert_eq!(
        (&data["y"]["values"], &data["target_mask"]["values"]),
        (&json!([0.0, 2.5, 0.0]), &json!([false, true, false]))
    );
    let short =
        self::data(json!({"partitions": ["train", "train", "test"], "targets": [["a", "b"]]}));
    assert_eq!(
        (&short["y"]["values"], &short["target_mask"]["values"]),
        (&json!(["a", "b", ""]), &json!([true, true, false]))
    );
    assert!(refused(json!({"targets": [[null, null]]})).contains("only NaN or empty values"));
}

#[test]
fn targets_and_metadata_are_paired_with_whole_partitions() {
    let refused = refused(json!({"partitions": ["train", "train", "test"], "targets": [[1.5]]}));
    assert!(
        refused.contains("The targets have 1 rows for 2 + 1 samples"),
        "{refused}"
    );
    let metadata = json!({"partitions": ["train", "train", "test"], "metadata": {"lot": ["a"]}});
    assert!(self::refused(metadata).contains("The metadata have 1 rows for 2 + 1 samples"));
    let short =
        data(json!({"partitions": ["train", "train", "test"], "metadata": {"lot": ["a", "b"]}}));
    assert_eq!(short["metadata"]["lot"], json!(["a", "b", null]));
}

#[test]
fn a_metadata_column_has_one_kind_of_cells() {
    let read = |cells: Value| json!(metadata_column(cells.as_array().unwrap()));
    assert_eq!(
        read(json!([1.0, null, 2.5, "P3"])),
        json!(["1", null, "2.5", "P3"])
    );
    let large = json!([1.0, 9_007_199_254_740_993_i64]);
    assert_eq!(read(large), json!(["1", "9007199254740993"]));
    assert_eq!(read(json!([1, 2, null])), json!([1, 2, null]));
    assert_eq!(read(json!([1, 2.5])), json!([1.0, 2.5]));
    assert_eq!(read(json!([true, null])), json!([true, null]));
    assert_eq!(read(json!([1, "u", true])), json!(["1", "u", "True"]));
    assert_eq!(
        read(json!(["nan", " ", "x", "NaN"])),
        json!([null, null, "x", null])
    );
}

#[test]
fn a_column_that_names_each_row_gives_the_names() {
    let names = |rows: Value| data(rows)["sample_ids"].clone();
    let parts = json!(["train", "train", "test"]);
    assert_eq!(
        names(json!({"partitions": parts, "metadata": {"sample_id": ["a", "b", "c"]}})),
        json!(["a", "b", "c"])
    );
    assert_eq!(
        names(json!({"partitions": parts, "metadata": {"sample_id": ["a", "a", "c"]}})),
        json!(["s0", "s1", "s2"])
    );
    let both = json!({"partitions": parts, "metadata": {"leaf": ["a", "a", "c"], "scan": [4, 5, 6]}, "identity": {"sample_id": "leaf", "observation_id": "scan"}});
    let item = item(both);
    assert_eq!(
        (
            &item["dataset"]["dataset"]["sample_ids"],
            &item["dataset"]["origin_ids"]
        ),
        (&json!(["4", "5", "6"]), &json!(["a", "a", "c"]))
    );
    assert_eq!(item["repetition"], "leaf");
    assert_eq!(
        names(
            json!({"partitions": parts, "sample_ids": ["x", "y", "z"], "metadata": {"sample_id": ["a", "b", "c"]}})
        ),
        json!(["x", "y", "z"])
    );
    assert_eq!(
        names(json!({"partitions": parts, "sample_ids": [0, 1, 2]})),
        json!(["0", "1", "2"])
    );
}

/// One row without a name leaves the others without theirs: the user reads why.
#[test]
fn a_missing_name_is_told() {
    let rows = |names: Value| json!({"partitions": ["train", "train", "test"], "metadata": {"sample_ids": names}, "identity": {"sample_id": "sample_ids"}});
    for names in [
        json!(["a", null, "c"]),
        json!(["a", "nan", "c"]),
        json!(["a", " ", "c"]),
    ] {
        let read = read(rows(names)).unwrap();
        assert_eq!(
            read.item["dataset"]["dataset"]["sample_ids"],
            json!(["s0", "s1", "s2"])
        );
        assert_eq!(read.warnings.len(), 1);
        assert!(
            read.warnings[0].starts_with("1 of 3 rows have no name in 'sample_ids'"),
            "{}",
            read.warnings[0]
        );
    }
    for names in [json!(["a", "b", "c"]), json!([null, null, null])] {
        assert!(read(rows(names)).unwrap().warnings.is_empty());
    }
}

#[test]
fn a_sample_id_that_names_specimens_is_the_repetition() {
    let rows = |lots: Value| json!({"partitions": ["train", "train", "test"], "metadata": {"leaf": lots}, "identity": {"sample_id": "leaf"}});
    assert_eq!(item(rows(json!(["a", "a", "b"])))["repetition"], "leaf");
    let read = read(rows(json!(["a", "b", "a"]))).unwrap();
    assert!(read.item["repetition"].is_null());
    assert_eq!(read.warnings.len(), 1);
    assert!(read.warnings[0]
        .starts_with("1 name(s) of 'leaf' are in the training data and in the test"));
    // The rows of a partition without metadata are no scans of one specimen.
    let short = item(
        json!({"partitions": ["train", "test", "test"], "metadata": {"leaf": ["a"]}, "identity": {"sample_id": "leaf"}}),
    );
    assert!(short["repetition"].is_null());
}

#[test]
fn a_scan_without_its_sample_is_alone() {
    let item = item(
        json!({"targets": [[1.5, 2.5, 3.5]], "metadata": {"leaf": [1, null, 1]}, "repetition": "leaf"}),
    );
    assert_eq!(
        item["dataset"]["origin_ids"],
        json!(["1", "s1 without leaf", "1"])
    );
    let absent =
        refused(json!({"targets": [[1.5]], "metadata": {"leaf": [1]}, "repetition": "lot"}));
    assert!(
        absent.contains("no metadata column `lot`. Its columns: leaf"),
        "{absent}"
    );
    assert!(refused(json!({"targets": [[1.5]], "repetition": "lot"})).contains("Its columns: none"));
}

#[test]
fn rows_without_a_group_are_one_block_of_their_partition() {
    let rows = json!({
        "partitions": ["train", "train", "val", "test", "test"], "metadata": {"lot": ["a", null, "", null, "b"]}, "groups": "lot",
    });
    let read = read(rows).unwrap();
    let groups = &read.item["dataset"]["dataset"]["groups"]["values"];
    assert_eq!(
        groups,
        &json!([
            "a",
            "train rows without lot",
            "train rows without lot",
            "test rows without lot",
            "b"
        ])
    );
    assert_eq!(read.warnings.len(), 1);
    assert!(read.warnings[0].starts_with("2 of 3 training rows have no label in 'lot'"));
    // A `group_id` names the groups too, and only the training rows need a label.
    let held = json!({"partitions": ["train", "test"], "metadata": {"lot": [1, null]}, "identity": {"group_id": "lot"}});
    let read = self::read(held).unwrap();
    assert_eq!(
        read.item["dataset"]["dataset"]["groups"]["values"],
        json!(["1", "test rows without lot"])
    );
    assert!(read.warnings.is_empty());
}

#[test]
fn a_row_without_an_independent_unit_counts_alone() {
    let read = read(json!({"targets": [[1.5, 2.5, 3.5]], "metadata": {"plot": ["p", null, "p"]}, "independent_unit_ids": "plot"})).unwrap();
    let data = &read.item["dataset"]["dataset"];
    assert_eq!(
        data["independent_unit_ids"],
        json!(["p", "s1 without plot", "p"])
    );
    assert_eq!(data["repetition_ids"], json!(["s0", "s1", "s2"]));
    assert_eq!(read.warnings.len(), 1);
    // A column that gives the units and the groups is told once.
    let both = json!({"targets": [[1.5, 2.5, 3.5]], "metadata": {"plot": ["p", null, "p"]}, "independent_unit_ids": "plot", "groups": "plot"});
    assert_eq!(self::read(both).unwrap().warnings, read.warnings);
}

#[test]
fn a_record_with_empty_groups_gets_the_same_labels() {
    let data = |groups: Value| {
        json!({
            "partitions": {"values": ["train", "val", "test"]}, "groups": {"dtype": "<U1", "shape": [3], "values": groups},
        })
    };
    let (groups, warning) = complete_groups(&data(json!(["a", "", null]))).expect("labels");
    assert!(warning
        .unwrap()
        .starts_with("1 of 2 training rows have no label in 'groups'"));
    assert_eq!(
        groups["values"],
        json!(["a", "train rows without groups", "test rows without groups"])
    );
    assert_eq!(complete_groups(&data(json!(["a", 1, "b"]))), None);
    assert_eq!(complete_groups(&json!({"groups": null})), None);

    let mut record = filled(
        &item(
            json!({"partitions": ["train", "train", "test"], "metadata": {"lot": ["a", "b", "c"]}, "groups": "lot"}),
        )["dataset"],
    );
    record["dataset"]["name"] = json!("d");
    record["dataset"]["groups"]["values"] = json!(["a", "", ""]);
    let read =
        crate::public_dataset::normalize_dataset(&record).expect("a record with empty groups");
    assert_eq!(
        read["dataset"]["groups"]["values"],
        json!(["a", "train rows without groups", "test rows without groups"])
    );
}

#[test]
fn a_copy_has_the_target_the_metadata_and_the_group_of_its_row() {
    let read = read(json!({
        "partitions": ["train", "train", "test", "train", "train"], "copies": [1, 0], "targets": [["a", "b", "c"]], "metadata": {"lot": ["l", "m", "n"]}, "groups": "lot",
    }));
    let read = read.unwrap();
    let (record, data) = (&read.item["dataset"], &read.item["dataset"]["dataset"]);
    assert_eq!(read.rows, None);
    assert_eq!(
        data["sample_ids"],
        json!(["s0", "s1", "s2", "s1:copy0", "s0:copy1"])
    );
    assert_eq!(
        (&record["copy_of"], &record["origin_ids"]),
        (
            &json!([null, null, null, "s1", "s0"]),
            &json!(["s0", "s1", "s2", "s1", "s0"])
        )
    );
    assert_eq!(
        (&data["y"]["values"], &data["groups"]["values"]),
        (
            &json!(["a", "b", "c", "b", "a"]),
            &json!(["l", "m", "n", "m", "l"])
        )
    );
    assert_eq!(
        data["partitions"]["values"],
        json!(["train", "train", "test", "train", "train"])
    );
    let clash = json!({"partitions": ["train", "train", "train"], "copies": [0], "sample_ids": ["a", "a:copy0", "b"]});
    assert!(refused(clash).contains("'a:copy0' is the one that a copy of a row gets"));
    assert!(
        refused(json!({"partitions": ["train", "train"], "copies": [5]}))
            .contains("copies the row 5")
    );
}

#[test]
fn the_columns_of_a_source_are_positions_in_a_unit_or_names() {
    let source = |headers: Value, unit: Value| {
        data(json!({"sources": [{"shape": [2, 2], "headers": headers, "unit": unit}]}))["sources"]
            [0]
        .clone()
    };
    let bands = source(json!(["1000", "1010.5"]), json!("nm"));
    assert_eq!(
        (&bands["name"], &bands["axis_units"]),
        (&json!("spectra"), &json!({"feature": "nm"}))
    );
    assert_eq!(
        (&bands["axis_coordinates"], &bands["feature_names"]),
        (&json!({"feature": [1000.0, 1010.5]}), &Value::Null)
    );
    let named = data(json!({"sources": [{"name": "nir", "shape": [2, 2]}]}));
    assert_eq!(named["sources"][0]["name"], "nir");
    let names = source(json!(["1000", "1010.5"]), Value::Null);
    assert_eq!(
        (&names["feature_names"], &names["axis_units"]),
        (&json!(["1000", "1010.5"]), &json!({}))
    );
    assert_eq!(
        source(json!(["a", "b"]), json!("nm"))["feature_names"],
        json!(["a", "b"])
    );
    for unclear in [json!(["a", "a"]), json!(["a", ""]), Value::Null] {
        assert_eq!(source(unclear, Value::Null)["feature_names"], Value::Null);
    }
    let several = |names: [Value; 2]| {
        let sources = names.map(|name| json!({"name": name, "shape": [2, 1]}));
        let data = data(json!({"sources": sources}));
        [
            data["sources"][0]["name"].clone(),
            data["sources"][1]["name"].clone(),
        ]
    };
    assert_eq!(
        several([json!("nir"), json!("markers")]),
        [json!("nir"), json!("markers")]
    );
    assert_eq!(
        several([json!("nir"), Value::Null]),
        [json!("source_0"), json!("source_1")]
    );
    assert!(
        refused(json!({"sources": [{"shape": [2, 1]}, {"shape": [3, 1]}]}))
            .contains("same number of rows, got [2, 3]")
    );
    assert!(refused(json!({"sources": []})).contains("add samples first"));
}

#[test]
fn folds_have_the_names_of_the_record() {
    let folds = |folds: Value, names: Value| {
        read(json!({"targets": [[1.5, 2.5, 3.5]], "sample_ids": names, "folds": folds}))
    };
    let read = folds(json!([[[0, 1], [2]], [[1], []], [[2], [0]]]), Value::Null).unwrap();
    assert_eq!(
        read.item["folds"],
        json!([
            {"fold_id": "fold0", "train_sample_ids": ["s0", "s1"], "validation_sample_ids": ["s2"]},
            {"fold_id": "fold1", "train_sample_ids": ["s2"], "validation_sample_ids": ["s0"]},
        ])
    );
    let left = "1 of 3 folds attached to the dataset have no validation rows and are left out.";
    assert!(
        read.warnings.iter().any(|warning| warning == left),
        "{:?}",
        read.warnings
    );
    let named = folds(json!([[["a"], ["b"]]]), json!(["a", "b", "c"])).unwrap();
    assert_eq!(
        named.item["folds"][0]["validation_sample_ids"],
        json!(["b"])
    );
    let empty = folds(json!([[[0, 1, 2], []]]), Value::Null).unwrap_err();
    assert!(
        empty.contains("None of the 1 folds attached to the dataset has validation rows"),
        "{empty}"
    );
    let lost = folds(json!([[[0], [77, 78]]]), Value::Null).unwrap_err();
    assert!(
        lost.contains(
            "The fold 0 attached to the dataset has 2 rows that the dataset does not have, as 77"
        ),
        "{lost}"
    );
}

#[test]
fn an_aggregate_joins_amounts_by_the_mean_and_classes_by_the_vote() {
    let method = |targets: Value, task: Value| {
        item(json!({"targets": [targets], "task_type": task, "metadata": {"lot": ["a", "b", "c", "d"]}, "aggregate": {"column": "lot"}}))["aggregate"]["method"].clone()
    };
    assert_eq!(method(json!([1.5, 2.5, 3.5, 4.5]), Value::Null), "mean");
    assert_eq!(method(json!(["a", "b", "a", "b"]), Value::Null), "vote");
    assert_eq!(
        method(json!([1.0, 0.0, 1.0, 0.0]), json!("regression")),
        "mean"
    );
    let given = item(
        json!({"targets": [[1.5]], "metadata": {"lot": ["a"]}, "aggregate": {"column": "lot", "method": "median", "exclude_outliers": true}}),
    );
    assert_eq!(
        given["aggregate"],
        json!({"column": "lot", "method": "median", "exclude_outliers": true})
    );
}

#[test]
fn only_an_aggregate_that_asks_for_something_needs_a_column() {
    let warnings = |aggregate: Value| {
        read(json!({"targets": [[1.5, 2.5]], "aggregate": aggregate}))
            .unwrap()
            .warnings
    };
    // A dataset in memory writes its settings, also those that nobody set.
    let unset = json!({"column": null, "method": null, "exclude_outliers": false});
    assert_eq!(warnings(unset), Vec::<String>::new());
    let asked = warnings(json!({"method": "median"}));
    assert!(asked[0].contains("names no column"), "{asked:?}");
}

#[test]
fn a_column_that_the_record_keeps_for_itself_is_left_out() {
    let read = read(
        json!({"targets": [[1.5, 2.5]], "metadata": {"partition": ["a", "b"], "lot": ["a", "b"]}}),
    )
    .unwrap();
    assert_eq!(
        read.item["dataset"]["dataset"]["metadata"],
        json!({"lot": ["a", "b"]})
    );
    assert!(read.warnings[0].contains("`partition` is left out"));
}

#[test]
fn decimal_class_labels_become_whole_numbers_or_text() {
    let written = |values: Value, mask: Value| {
        let shape = json!([values.as_array().unwrap().len()]);
        let mut record = json!({"dataset": {
            "task_type": "classification", "y": {"dtype": "float64", "shape": shape, "values": values}, "target_mask": {"values": mask},
        }});
        write_class_labels(&mut record).unwrap();
        record["dataset"]["y"].clone()
    };
    assert_eq!(
        written(json!([1.0, 0.0]), Value::Null),
        json!({"dtype": "int64", "shape": [2], "values": [1, 0]})
    );
    assert_eq!(
        written(json!([1.5, 0.0]), Value::Null)["values"],
        json!(["1.5", "0.0"])
    );
    assert_eq!(
        written(json!([7.5, 2.0]), json!([false, true]))["values"],
        json!([0, 2])
    );
    let mut other = json!({"dataset": {"task_type": "regression", "y": {"dtype": "float64", "shape": [1], "values": [1.0]}}});
    let known = other.clone();
    write_class_labels(&mut other).unwrap();
    assert_eq!(other, known);
}

#[test]
fn repeated_sample_id_names_the_specimen_unless_the_user_gave_names() {
    let mut rows = json!({"partitions": ["train", "train", "test"], "metadata": {"sample_id": ["L2", "L2", "L3"]}});
    let record = item(rows.clone());
    assert_eq!(record["repetition"], "sample_id");
    assert_eq!(record["dataset"]["origin_ids"], json!(["L2", "L2", "L3"]));
    rows["sample_ids"] = json!(["x", "y", "z"]);
    let explicit = read(rows).unwrap();
    assert!(explicit.item["repetition"].is_null());
    assert_eq!(
        explicit.item["dataset"]["origin_ids"],
        json!(["x", "y", "z"])
    );
    assert!(explicit
        .warnings
        .iter()
        .any(|message| message.contains("sample_id")));
}

#[test]
fn the_same_sample_id_in_two_partitions_warns_like_a_declared_identity() {
    let rows = json!({"partitions": ["train", "train", "test"], "metadata": {"sample_id": ["L2", "L1", "L2"]}});
    let shared = read(rows).unwrap();
    assert!(shared.item["repetition"].is_null());
    assert!(shared
        .warnings
        .iter()
        .any(|message| message.starts_with("1 name(s) of 'sample_id'")));
}

#[test]
fn measured_rows_have_the_names_of_the_record_without_copies() {
    let rows = json!({"partitions":["train","val","val","train"],"copies":[1],
        "sample_ids":["one","two","three","copy"],"sources":[{"shape":[4,2]}]});
    let (view, _) =
        crate::dataset_view::DatasetView::new(serde_json::from_value(rows).unwrap()).unwrap();
    let selected = view
        .ask("measured_rows", &json!({"selector":{"partition":"val"}}))
        .unwrap();
    assert_eq!(
        selected,
        json!({"position":[1,2],"sample_ids":["two","three"],"numbered_rows":false})
    );
}

#[test]
fn a_prediction_keeps_the_names_and_order_of_its_rows() {
    let names = |ids: Value, metadata: Value| {
        prediction_names(&json!({"rows":2,"sample_ids":ids,"metadata":metadata}))
    };
    assert!(names(json!(["a"]), Value::Null)
        .unwrap_err()
        .contains("1 names for 2 rows"));
    assert!(names(json!(["a", " "]), Value::Null)
        .unwrap_err()
        .contains("empty name"));
    let ids = json!(["a", "b"]);
    assert_eq!(
        names(Value::Null, json!({"sample_ids":ids})).unwrap()["sample_ids"],
        ids
    );
    assert!(names(ids.clone(), json!({"sample_ids":["b","a"]})).is_err());
    assert!(names(ids.clone(), json!({"sample_id":["b","a"]})).is_err());
    assert_eq!(
        names(ids.clone(), json!({"sample_id":["c","c"]})).unwrap()["sample_ids"],
        ids
    );
}

#[test]
fn the_held_out_rows_can_name_their_columns() {
    let rows = json!({"partitions":["train","val","val"],"sources":[{"shape":[3,2]}],
        "metadata":{"leaf":["a","b","c"],"plant":[1,2,2],"day":[3,4,5]}});
    let (view, _) =
        crate::dataset_view::DatasetView::new(serde_json::from_value(rows).unwrap()).unwrap();
    let selected = view
        .ask(
            "measured_rows",
            &json!({"selector":{"partition":"val"},
        "sample_id_column":"leaf","group_column":"plant","metadata_columns":["day"]}),
        )
        .unwrap();
    assert_eq!(selected["sample_ids"], json!(["b", "c"]));
    assert_eq!(selected["groups"], json!([2, 2]));
    assert_eq!(selected["metadata"], json!({"day":[4,5]}));
    assert_eq!(selected["numbered_rows"], false);
    assert_eq!(selected["original_ids"], json!(["s1", "s2"]));
}

#[test]
fn dataset_rows_refuse_unpaired_values_before_selecting_or_encoding_them() {
    for values in [json!([1, 2]), json!([1, 2, 3, 4])] {
        for options in [
            json!({"targets":[values]}),
            json!({"metadata":{"lot":values}}),
            json!({"metadata":{"__sample_weight__":values}}),
            json!({"groups":values}),
            json!({"sample_ids":values}),
            json!({"targets":[[1,2,3],values]}),
        ] {
            for parts in [json!(["train"]), json!({"train":[2,1,0]})] {
                let mut rows = options.clone();
                rows["sources"] = json!([{"shape":[3,1]}]);
                rows["partitions"] = parts;
                assert!(read(rows.clone()).is_err(), "{rows}");
            }
        }
    }
}

#[test]
fn row_mask_combines_the_conditions_in_row_order() {
    use crate::dataset_view::row_mask;
    let mut record = item(
        json!({"sample_ids":["a","b","c","d"], "metadata":{"site":[1,2,2,2]},
                                "partitions":["train","train","test","test"]}),
    )["dataset"]
        .take();
    record["copy_of"] = json!([null, null, null, "c"]);
    let selected = json!({"sample":["d","c","b"],"site":2,"partition":"test"});
    assert_eq!(
        row_mask(&record, &selected).unwrap(),
        [false, false, true, true]
    );
    assert!(row_mask(&record, &json!({"absent":1})).is_err());
}
