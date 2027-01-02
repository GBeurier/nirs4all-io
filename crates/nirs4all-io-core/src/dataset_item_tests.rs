// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use serde_json::{json, Value};

use super::*;

fn read(rows: Value, matrices: Value) -> Result<DatasetItem> {
    let Value::Object(rows) = rows else {
        panic!("an object of fields")
    };
    dataset_item(declared_rows(
        rows,
        serde_json::from_value(matrices).unwrap(),
    )?)
}

fn data(rows: Value, matrices: Value) -> Value {
    read(rows, matrices).unwrap().item["dataset"]["dataset"].take()
}

const X: [[f64; 2]; 3] = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];

#[test]
fn a_matrix_alone_is_a_dataset() {
    let made = data(json!({"name": "corn"}), json!([[[1.5, null], [3, 4]]]));
    let source = &made["sources"][0];
    assert_eq!(source["array"]["shape"], json!([2, 2]));
    assert_eq!(source["array"]["values"], json!([[1.5, null], [3.0, 4.0]]));
    assert_eq!(made["partitions"]["values"], json!(["train", "train"]));
    let test = data(json!({"partitions": ["test"]}), json!([X]));
    assert_eq!(
        test["partitions"]["values"],
        json!(["test", "test", "test"])
    );
}

#[test]
fn positions_are_numbers_and_groups_are_values_or_a_column() {
    let source = json!([{"headers": [1100, 1102.5], "unit": "nm"}]);
    let rows = json!({"sources": source, "groups": ["b", "a", "b"], "targets": [[1, 2, 3]], "target_names": ["protein"]});
    let made = data(rows, json!([X]));
    assert_eq!(
        made["sources"][0]["axis_coordinates"],
        json!({"feature": [1100.0, 1102.5]})
    );
    assert_eq!(made["groups"]["values"], json!(["b", "a", "b"]));
    assert_eq!(made["target_names"], json!(["protein"]));
    // Another name of the unit is read, and an unknown one is refused.
    let named = |unit: &str| json!({"sources": [{"headers": [4000, 3990], "unit": unit}]});
    let units = data(named("Wavenumber"), json!([X]))["sources"][0]["axis_units"].take();
    assert_eq!(units, json!({"feature": "cm-1"}));
    let refused = read(named("inch"), json!([X])).unwrap_err();
    assert!(refused.contains("unit: 'inch' is not valid"), "{refused}");
    let column = json!({"groups": "plot", "metadata": {"plot": ["b", "a", "b"]}});
    assert_eq!(data(column, json!([X]))["groups"], made["groups"]);

    // The groups follow the rows of a chosen partition, and a missing one is named.
    let rows = json!({"groups": [1, null, 3], "partitions": {"train": [2, 1], "test": [0]}});
    let made = read(rows, json!([X])).unwrap();
    let data = &made.item["dataset"]["dataset"];
    assert_eq!(
        data["groups"]["values"],
        json!(["3", "train rows without groups", "1"])
    );
    assert_eq!(
        data["sources"][0]["array"]["values"],
        json!([X[2], X[1], X[0]])
    );
    assert!(made.warnings[0].starts_with("1 of 2 training rows have no label in 'groups'"));
}

#[test]
fn a_fold_has_the_names_of_the_user_or_of_the_record() {
    let folds = |rows: Value| read(rows, json!([X])).unwrap().item["folds"].take();
    let named = json!([{"fold_id": "a", "train_sample_ids": ["s0", "s1"], "validation_sample_ids": ["s2"]}]);
    assert_eq!(folds(json!({"folds": named})), named);
    let numbers = json!({"folds": [[[0, 1], [2]]]});
    assert_eq!(folds(numbers)[0]["validation_sample_ids"], json!(["s2"]));
    let own = json!({"sample_ids": [10, 11, 12], "folds": [[[10], ["12"]]]});
    let expected =
        json!([{"fold_id": "fold0", "train_sample_ids": ["10"], "validation_sample_ids": ["12"]}]);
    assert_eq!(folds(own), expected);
    let lost = read(json!({"folds": [[["s0"], ["s9"]]]}), json!([X])).unwrap_err();
    assert!(lost.contains("as s9: write the names"), "{lost}");
}

#[test]
fn the_rows_of_another_partition_are_operands_of_a_transfer() {
    let rows = json!({"partitions": ["train", "slave", "train"]});
    let made = read(rows, json!([X, [[7], [8], [9]]])).unwrap().item;
    let domain = &made["operands"]["domains"]["slave"];
    assert_eq!(domain["mode"], "partition");
    assert_eq!(domain["rows"], json!({"slave:0": [3.0, 4.0, 8.0]}));
    assert_eq!(made["row_numbers"], json!([0, 2]));
    let sources = &made["dataset"]["dataset"]["sources"];
    assert_eq!(sources[0]["array"]["values"], json!([X[0], X[2]]));
    assert_eq!(sources[1]["array"]["values"], json!([[7.0], [9.0]]));
    assert_eq!(domain["origins"], json!({"slave:0": "s1"}));

    // A declared sample id names the sample of a single scan too. A row of the run has it first.
    for (samples, origin) in [
        (["a", "b", "b"], "s2"),
        (["b", "b", "b"], "s0"),
        (["a", "b", "c"], "b"),
    ] {
        let rows = json!({"partitions": ["train", "slave", "test"], "identity": {"sample_id": "plot"}, "metadata": {"plot": samples}});
        let made = read(rows, json!([X])).unwrap().item;
        assert_eq!(
            made["operands"]["domains"]["slave"]["origins"],
            json!({"slave:0": origin}),
            "{samples:?}"
        );
    }

    // With repeated scans, the reader of the domain knows the sample of each row.
    let rows = json!({"partitions": ["train", "slave", "train"], "repetition": "plot", "metadata": {"plot": ["a", "b", "b"]}});
    let made = read(rows, json!([X])).unwrap().item;
    let domain = &made["operands"]["domains"]["slave"];
    assert_eq!(domain["origins"], json!({"slave:0": "b"}));
    assert_eq!(made["dataset"]["origin_ids"], json!(["a", "b"]));
}

#[test]
fn what_a_user_declares_goes_over_the_rows_of_a_file() {
    let Value::Object(file) =
        json!({"name": "file", "targets": [[1, 2, 3]], "metadata": {"plot": ["a", "a", "b"]}})
    else {
        unreachable!()
    };
    let mut read = declared_rows(file, vec![X.map(|row| row.map(Some).to_vec()).to_vec()]).unwrap();
    let declare = |read: &mut FileRows, declared: Value| {
        declare_over(read, declared.as_object().unwrap().clone())
    };
    let more = json!({"task_type": "classification", "repetition": "plot", "metadata": {"site": ["x", "y", "z"]}});
    declare(&mut read, more).unwrap();
    let refused = declare(&mut read.clone(), json!({"sources": []})).unwrap_err();
    assert!(refused.contains("the files give the `sources`"));
    let made = dataset_item(read).unwrap().item;
    assert_eq!(made["repetition"], "plot");
    assert_eq!(made["dataset"]["origin_ids"], json!(["a", "a", "b"]));
    let data = &made["dataset"]["dataset"];
    assert_eq!(
        (&data["name"], &data["y"]["dtype"]),
        (&json!("file"), &json!("int64"))
    );
    assert_eq!(data["metadata"].as_object().unwrap().len(), 2);
}

#[test]
fn a_refusal_names_what_is_wrong() {
    for (rows, matrices, expected) in [
        (
            json!({}),
            json!([[[1, 2], [3]]]),
            "2 columns in its first row and 1 in the row 1",
        ),
        (json!({}), json!([[]]), "is empty"),
        (
            json!({"sources": [{}, {}]}),
            json!([X]),
            "2 sources need one matrix each, got 1",
        ),
        (
            json!({"sources": [{"headers": [1]}]}),
            json!([X]),
            "1 positions or names for 2 columns",
        ),
        (
            json!({"groups": ["a"]}),
            json!([X]),
            "`groups` has 1 values for 3 rows",
        ),
        (
            json!({"colour": "red"}),
            json!([X]),
            "unknown field `colour`",
        ),
        (
            json!({"targets": [[1, 2, 3]], "target_names": ["a", "b"]}),
            json!([X]),
            r#"1 targets need one name each, got ["a","b"]"#,
        ),
        (
            json!({"targets": [[1, 2, 3], [4, 5, 6]], "target_names": ["a", "a"]}),
            json!([X]),
            r#"2 targets need one name each, got ["a","a"]"#,
        ),
    ] {
        let found = read(rows, matrices).unwrap_err();
        assert!(found.contains(expected), "{found}");
    }
}

#[test]
fn measured_targets_keep_their_values_beside_classes() {
    let rows = json!({"targets": [[2.5, 1.25, 4.0], ["z", "a", null]]});
    let made = data(rows, json!([X]));
    assert_eq!(made["y"]["dtype"], "object");
    assert_eq!(
        made["y"]["values"],
        json!([[2.5, "z"], [1.25, "a"], [4.0, ""]])
    );
    let view = crate::dataset_view::DatasetView::new(
        serde_json::from_value(json!({
            "sources":[{"shape":[3,2]}],"targets":[[2.5,1.25,4.0],["z","a",null]]
        }))
        .unwrap(),
    )
    .unwrap()
    .0;
    assert_eq!(
        view.ask("y", &json!({})).unwrap(),
        json!([[2.5, 1.0], [1.25, 0.0], [4.0, null]])
    );
    assert_eq!(made["target_mask"]["values"][2], json!([true, false]));
}

#[test]
fn sample_names_need_exact_whole_numbers_or_text() {
    for id in [json!(2.5), json!(true), json!(9007199254740992.0)] {
        let rows = json!({"sample_ids": [id, 1, "two"]});
        assert!(read(rows, json!([X])).unwrap_err().contains("sample_ids"));
    }
    let rows = json!({"sample_ids": [9007199254740993_u64, 1.0, "two"]});
    assert_eq!(
        data(rows, json!([X]))["sample_ids"],
        json!(["9007199254740993", "1", "two"])
    );
}

#[test]
fn table_columns_and_explicit_names_describe_the_same_bands() {
    let source = |rows| data(rows, json!([X]))["sources"][0].take();
    let table = json!({"sources":[{"columns":["1200","1300"]}]});
    // Nobody said whether these numbers are nanometres or wavenumbers.
    assert_eq!(source(table.clone())["axis_units"], json!({}));
    let mut declared = table.clone();
    declared["unit"] = json!("nm");
    assert_eq!(source(declared), source(json!({"wavelengths":[1200,1300]})));
    let mut renamed = table.clone();
    renamed["feature_names"] = json!(["low", "high"]);
    assert_eq!(source(renamed)["feature_names"], json!(["low", "high"]));
    let mut both = table;
    both["feature_names"] = json!(["low", "high"]);
    both["wavelengths"] = json!([1200, 1300]);
    assert!(read(both, json!([X]))
        .unwrap_err()
        .contains("feature_names"));
    let rows = json!({"wavelengths":[[1200,1300],["fat","ash"]],"unit":["nm",null]});
    let sources = data(rows, json!([X, X]))["sources"].take();
    assert_eq!(sources[0]["axis_units"]["feature"], "nm");
    assert_eq!(sources[1]["feature_names"], json!(["fat", "ash"]));
}

#[test]
fn one_group_name_still_names_a_column() {
    let groups = |given| {
        data(
            json!({"metadata":{"lot":["A"]},"groups":given}),
            json!([[[1]]]),
        )["groups"]["values"]
            .take()
    };
    assert_eq!(groups(json!("lot")), json!(["A"]));
    assert_eq!(groups(json!(["lot"])), json!(["lot"]));
}

#[test]
fn current_names_must_cover_the_sources() {
    let rows = serde_json::from_value(json!({"sources":[{"shape":[3,2]}]})).unwrap();
    let mut view = crate::dataset_view::DatasetView::new(rows).unwrap().0;
    let more = json!({"shapes":[[1,2]], "current_names":["left","right"]});
    assert!(view
        .change("add_samples", more)
        .unwrap_err()
        .contains("one name"));
}

#[test]
fn added_metadata_can_name_numbered_rows_only() {
    let columns = json!({"sample_id": [3, 2, 1]});
    for (given, expected) in [
        (Value::Null, json!(["3", "2", "1"])),
        (json!(["a", "b", "c"]), json!(["a", "b", "c"])),
    ] {
        let rows = json!({"sample_ids":given, "sources":[{"shape":[3,2]}]});
        let mut view = crate::dataset_view::DatasetView::new(serde_json::from_value(rows).unwrap())
            .unwrap()
            .0;
        view.change("add_metadata", json!({"columns":columns}))
            .unwrap();
        let rows = view.declared();
        assert_eq!(json!(rows.sample_ids), expected);
        assert_eq!(json!(rows.origin_ids), expected);
        assert!(!rows.numbered_rows);
    }
}

#[test]
fn an_unnamed_row_does_not_repeat_an_integer_name() {
    let rows = serde_json::from_value(
        json!({"sources":[{"shape":[2,1]}],"sample_ids":[9007199254740993_u64,2]}),
    )
    .unwrap();
    let mut view = crate::dataset_view::DatasetView::new(rows).unwrap().0;
    let added = view
        .change("add_samples", json!({"shapes":[[1,1]]}))
        .unwrap();
    assert_eq!(added["sample"], json!(["s2"]));
}

#[test]
fn array_tables_follow_the_split_in_row_order() {
    let mut input = json!({"shape":[4,2], "keys":[], "metadata":{"site":4}});
    let prediction = array_config(&input).unwrap();
    assert_eq!(prediction["name"], ARRAY_NAME);
    assert_eq!(prediction["sources"][0]["partition"], "predict");
    assert_eq!(prediction["sources"][1]["partition"], "predict");
    assert_eq!(prediction["sources"][1]["join"]["to"], "array_features");
    input["targets"] = json!([4]);
    input["split"] = json!(["val", "train", "test", "train"]);
    let spec = array_config(&input).unwrap();
    assert_eq!(
        spec["partitions"],
        json!({"by":"index","train":[1,3],"test":[2],"val":[0]})
    );
    for split in [
        json!(["train"]),
        json!(["val", "train", "unknown", "train"]),
    ] {
        input["split"] = split;
        assert!(array_config(&input).is_err());
    }
    input["targets"] = json!([3]);
    assert!(array_config(&input).unwrap_err().contains("targets"));
}

#[test]
fn array_tables_check_metadata_lengths() {
    let mut input = json!({"shape":[2,2],"named":true,"keys":[],"metadata":{"leaf":2}});
    assert!(array_config(&input).is_ok());
    input["metadata"]["leaf"] = json!(1);
    assert!(array_config(&input).unwrap_err().contains("leaf"));
}

#[test]
fn array_tables_distinguish_explicit_row_numbers() {
    let names = json!(["s0", "s1", "s2"]);
    for rows in [json!({}), json!({"sample_ids":names})] {
        let given = rows.get("sample_ids").is_some();
        let dataset = read(rows, json!([X])).unwrap().item["dataset"].take();
        assert_eq!(dataset["dataset"]["sample_ids"], names);
        assert_eq!(dataset["numbered_rows"] == true, !given);
    }
}

#[test]
fn array_tables_number_unnamed_targets_in_packages() {
    let mut input = json!({"shape":[3,2], "targets":[3,2], "package":true, "keys":[]});
    assert_eq!(
        array_config(&input).unwrap()["target_headers"],
        json!(["y0", "y1"])
    );
    input["targets"] = json!([3]);
    assert_eq!(
        array_config(&input).unwrap()["target_headers"],
        json!(["y0"])
    );
}

#[test]
fn a_view_tells_the_training_rows_without_a_group() {
    let rows = json!({
        "sources": [{"shape": [4, 2]}], "partitions": ["train", "train", "train", "test"],
        "metadata": {"plot": ["a", null, null, null]}, "groups": "plot",
    });
    let view = |value: Value| {
        let rows = serde_json::from_value(value).unwrap();
        crate::dataset_view::DatasetView::new(rows).unwrap().0
    };
    let mut view = view(rows);
    let told = |view: &crate::dataset_view::DatasetView| {
        let made = view.declared().clone().record().unwrap();
        made.warnings
            .into_iter()
            .find(|text| text.contains("have no label in 'plot'"))
    };
    let text = told(&view).unwrap();
    assert!(text.starts_with("2 of 3 training rows"), "{text}");
    let groups = json!({"column": "plot", "values": ["a", "b", "b", null]});
    view.change("update_metadata", groups).unwrap();
    assert_eq!(told(&view), None);
}
