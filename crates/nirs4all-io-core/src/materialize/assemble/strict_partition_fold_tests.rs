// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::*;
use serde_json::json;

fn value(partitions: Value) -> Value {
    json!({"task_type":"regression","sample_index":{"by":"id","key":"row","observation_id":"row"},
        "sources":[{"id":"d","role":"mixed","input":"all.csv","columns":[{"role":"features","select":["x"]},
            {"role":"targets","select":["y"]},{"role":"metadata","select":["set","row"]}]}],"partitions":partitions})
}

fn source() -> InMemorySource {
    InMemorySource { name:"all.csv".into(), payload:SourcePayload::Bytes(b"x;y;set;row\n10.0;100.0;train;r0\n11.0;101.0;test;r1\n12.0;102.0;val;r2\n13.0;103.0;predict;r3\n14.0;104.0;train;r4\n15.0;105.0;test;r5\n16.0;106.0;val;r6\n17.0;107.0;predict;r7\n".to_vec()) }
}

fn fold_value(folds: Value) -> Value {
    let mut v = value(json!({"by":"index","train":[1,3,5],"test":[0,2],"val":[4,6],"predict":[7]}));
    v["folds"] = folds;
    v
}

#[test]
fn all_six_column_pairs_refuse_at_validate_and_wasm_shaped_assembly() {
    let names = [
        "train_values",
        "test_values",
        "val_values",
        "predict_values",
    ];
    for i in 0..names.len() {
        for j in i + 1..names.len() {
            let mut p = json!({"by":"column","column":"set"});
            p[names[i]] = json!(["Absent"]);
            p[names[j]] = json!(["ABSENT"]);
            let spec = DatasetSpec::from_value(&value(p)).unwrap();
            for error in [
                crate::spec::validate_spec(&spec).unwrap_err(),
                assemble_in_memory(&spec, &[source()], &HashMap::new(), None).unwrap_err(),
            ] {
                assert!(error.message.contains("'absent'"));
                assert!(error.message.contains(names[i]) && error.message.contains(names[j]));
            }
        }
    }
}

#[test]
fn column_matching_uses_original_scalar_normalization_without_trimming() {
    for (a, b, refused) in [
        (json!(1), json!("1"), true),
        (json!(true), json!("true"), true),
        (json!("TRAIN"), json!("train"), true),
        (json!(1), json!(1.0), false),
        (json!(" 1"), json!("1"), false),
    ] {
        let spec = DatasetSpec::from_value(&value(
            json!({"by":"column","column":"set","train_values":[a.clone(),a],"test_values":[b]}),
        ))
        .unwrap();
        assert_eq!(
            spec.partitions
                .as_ref()
                .unwrap()
                .validate_column_values()
                .is_err(),
            refused
        );
    }
}

#[test]
fn closed_keys_arrays_and_modes_refuse_before_ir_loss() {
    for key in ["validation", "valid", "cal", "tset", "unknown_polcy"] {
        let mut p = json!({"by":"index","train":[0]});
        p[key] = json!([1]);
        assert!(DatasetSpec::from_value(&value(p))
            .unwrap_err()
            .message
            .contains("unknown keys"));
    }
    for p in [
        json!({"by":"column","column":"set","train":[0]}),
        json!({"by":"index","column":"set"}),
        json!({"by":"index","val_values":["val"]}),
        json!({"by":"index_file","val":[0]}),
        json!({"by":"files","val_file":"v.txt"}),
        json!({"train":[0]}),
        json!({"unknown_policy":"train"}),
    ] {
        assert!(DatasetSpec::from_value(&value(p))
            .unwrap_err()
            .message
            .contains("not applicable"));
    }
    for key in [
        "train_values",
        "test_values",
        "val_values",
        "predict_values",
    ] {
        for bad in [Value::Null, json!("train"), json!(1), json!({})] {
            let mut p = json!({"by":"column","column":"set"});
            p[key] = bad;
            assert!(DatasetSpec::from_value(&value(p))
                .unwrap_err()
                .message
                .contains("must be an array"));
        }
    }
    for p in [
        json!({}),
        json!({"by":"index","train":[]}),
        json!({"by":"index","train":[],"test":[]}),
    ] {
        crate::spec::validate_spec(&DatasetSpec::from_value(&value(p)).unwrap()).unwrap();
    }
}

#[test]
fn nonprefix_folds_map_to_training_positions_after_identity_capture() {
    let spec = DatasetSpec::from_value(&fold_value(json!({"inline":[{"train":[3,1],"val":[5]}]})))
        .unwrap();
    let data = assemble_in_memory(&spec, &[source()], &HashMap::new(), None).unwrap();
    assert_eq!(data.folds, vec![(vec![1, 0], vec![2])]);
    assert_eq!(
        data.fold_provenance[0].train_observation_ids,
        vec!["r3", "r1"]
    );
    assert_eq!(
        data.fold_provenance[0].validation_observation_ids,
        vec!["r5"]
    );
    assert_eq!(data.blocks["train"].x[0].data, vec![11.0, 13.0, 15.0]);
    assert_eq!(
        data.blocks["train"].y.as_ref().unwrap().data,
        vec![101.0, 103.0, 105.0]
    );
}

#[test]
fn strict_inline_fold_domain_and_sides_refuse() {
    for bad in [
        json!(7),
        json!(0),
        json!(2),
        json!(99),
        json!(-1),
        json!(true),
        json!(1.0),
        json!("1"),
    ] {
        let spec =
            DatasetSpec::from_value(&fold_value(json!({"inline":[{"train":[1],"val":[bad]}]})))
                .unwrap();
        assert!(assemble_in_memory(&spec, &[source()], &HashMap::new(), None).is_err());
    }
    for fold in [
        json!({"train":[0,1],"val":[2]}),
        json!({"train":[1,1],"val":[5]}),
        json!({"train":[1],"val":[5,5]}),
        json!({"train":[1],"val":[1]}),
        json!({"train":1,"val":[5]}),
    ] {
        let spec = DatasetSpec::from_value(&fold_value(json!({"inline":[fold]}))).unwrap();
        assert!(assemble_in_memory(&spec, &[source()], &HashMap::new(), None).is_err());
    }
}

#[test]
fn all_file_forms_admit_training_rows_only_and_keep_declared_order() {
    for (fmt, text, expected) in [
        (
            "json",
            r#"[{"train":[3,1],"val":[5]}]"#,
            vec![(vec![1_i64, 0], vec![2])],
        ),
        ("txt", "3,1\n5\n", vec![(vec![1, 0], vec![2])]),
        (
            "csv",
            "fold_0,fold_1\n3,5\n1,\n",
            vec![(vec![1, 0], vec![2]), (vec![2], vec![0, 1])],
        ),
        (
            "csv",
            "index,fold\n3,0\n1,0\n5,1\n",
            vec![(vec![2], vec![1, 0]), (vec![0, 1], vec![2])],
        ),
    ] {
        let folds = super::super::folds::parse_fold_str(text, fmt).unwrap();
        let spec = DatasetSpec::from_value(&fold_value(json!({"file":"f","format":fmt}))).unwrap();
        let data = assemble_in_memory(&spec, &[source()], &HashMap::new(), Some(&folds)).unwrap();
        assert_eq!(data.folds, expected);
    }
    for (fmt, text) in [
        ("json", r#"[{"train":[1],"val":[7]}]"#),
        ("txt", "1\n7\n"),
        ("csv", "fold_0,fold_1\n1,7\n"),
        ("csv", "index,fold\n1,0\n7,1\n"),
    ] {
        let folds = super::super::folds::parse_fold_str(text, fmt).unwrap();
        let spec = DatasetSpec::from_value(&fold_value(json!({"file":"f","format":fmt}))).unwrap();
        assert!(
            assemble_in_memory(&spec, &[source()], &HashMap::new(), Some(&folds))
                .unwrap_err()
                .message
                .contains("training rows")
        );
    }
}

#[test]
fn column_folds_exclude_null_test_rows_and_keep_null_train_fitting() {
    let mut v = fold_value(json!({"column":"cv"}));
    v["sources"][0]["columns"][2]["select"] = json!(["set", "row", "cv"]);
    let spec = DatasetSpec::from_value(&v).unwrap();
    let text = "x;y;set;row;cv\n10.0;100.0;train;r0;\n11.0;101.0;test;r1;a\n12.0;102.0;val;r2;\n13.0;103.0;predict;r3;\n14.0;104.0;train;r4;\n15.0;105.0;test;r5;b\n16.0;106.0;val;r6;\n17.0;107.0;predict;r7;\n";
    let input = |text: &str| InMemorySource {
        name: "all.csv".into(),
        payload: SourcePayload::Bytes(text.as_bytes().to_vec()),
    };
    let data = assemble_in_memory(&spec, &[input(text)], &HashMap::new(), None).unwrap();
    assert_eq!(
        data.folds,
        vec![(vec![1, 2], vec![0]), (vec![0, 1], vec![2])]
    );
    assert_eq!(
        data.fold_provenance[0].train_observation_ids,
        vec!["r3", "r5"]
    );
    let leak = text.replace("12.0;102.0;val;r2;", "12.0;102.0;val;r2;leak");
    assert!(
        assemble_in_memory(&spec, &[input(&leak)], &HashMap::new(), None)
            .unwrap_err()
            .message
            .contains("only training rows")
    );
}

#[test]
fn per_source_namespace_empty_sides_and_missing_train_are_checked() {
    let mut v = fold_value(json!({"inline":[{"train":[0],"val":[2]}]}));
    v.as_object_mut().unwrap().remove("partitions");
    v["sources"][0]["partition"] = json!("train");
    let input = InMemorySource {
        name: "all.csv".into(),
        payload: SourcePayload::Bytes(
            b"x;y;set;row\n10.0;100.0;train;r0\n11.0;101.0;train;r1\n12.0;102.0;train;r2\n"
                .to_vec(),
        ),
    };
    let spec = DatasetSpec::from_value(&v).unwrap();
    let data =
        assemble_in_memory(&spec, std::slice::from_ref(&input), &HashMap::new(), None).unwrap();
    assert_eq!(data.folds, vec![(vec![0], vec![2])]);
    assert_eq!(
        data.fold_provenance[0].validation_observation_ids,
        vec!["r2"]
    );
    v["folds"]["inline"][0]["val"] = json!([4]);
    assert!(assemble_in_memory(
        &DatasetSpec::from_value(&v).unwrap(),
        std::slice::from_ref(&input),
        &HashMap::new(),
        None
    )
    .is_err());
    v["sources"][0]["partition"] = json!("test");
    v["folds"] = json!({"inline":[{"train":[],"val":[]}]});
    assert!(assemble_in_memory(
        &DatasetSpec::from_value(&v).unwrap(),
        &[input],
        &HashMap::new(),
        None
    )
    .unwrap_err()
    .message
    .contains("require a train block"));
    let spec =
        DatasetSpec::from_value(&fold_value(json!({"inline":[{"train":[],"val":[5]}]}))).unwrap();
    assert_eq!(
        assemble_in_memory(&spec, &[source()], &HashMap::new(), None)
            .unwrap()
            .folds,
        vec![(vec![], vec![2])]
    );
}

/// Six training samples with two scans of `s2`, in another order than the files of folds.
fn scans(x_of_third_row: &str, folds: Value) -> (DatasetSpec, InMemorySource) {
    let text = format!("sample_id;1000;1002;y\ns5;1;2;1\ns2;3;4;2\ns1;{x_of_third_row};6;3\ns2;7;8;4\n7;9;10;5\ns3;11;12;6\n");
    let source = InMemorySource {
        name: "all.csv".into(),
        payload: SourcePayload::Bytes(text.into_bytes()),
    };
    let spec = json!({"task_type":"regression","params":{"na":{"policy":"remove_sample"}},"folds":folds,
        "sources":[{"id":"d","role":"mixed","input":"all.csv","columns":[
            {"role":"metadata","select":["sample_id"]},{"role":"targets","select":["y"]},{"role":"features","select":"rest"}]}]});
    (DatasetSpec::from_value(&spec).unwrap(), source)
}

#[test]
fn a_fold_file_names_the_samples_and_not_their_rows() {
    let named = || scans("5", json!({"file":"f","format":"csv"}));
    let spec = named().0;
    let load = |text: &str| {
        let folds = super::super::folds::parse_fold_str(text, "csv").unwrap();
        assemble_in_memory(&spec, &[named().1], &HashMap::new(), Some(&folds))
    };
    let data = load("sample_id,fold\ns1,0\ns2,0\ns3,1\ns5,1\n7,1\n").unwrap();
    assert_eq!(
        data.folds,
        [
            (vec![5, 0, 4], vec![2, 1, 3]),
            (vec![2, 1, 3], vec![5, 0, 4])
        ]
    );
    // These are numbers of rows, and the dataset has names.
    let refused = load("sample_id,fold\n0,0\n1,0\n2,1\n").unwrap_err();
    assert!(
        refused.message.contains("names 3 of 3 samples")
            && refused.message.contains("name this column 'index'"),
        "{refused}"
    );
    let data = load("index,fold\n0,0\n1,0\n2,1\n").unwrap();
    assert_eq!(data.folds, [(vec![2], vec![0, 1]), (vec![0, 1], vec![2])]);
}

#[test]
fn a_removed_row_does_not_move_the_rows_of_the_folds() {
    let halves = json!({"inline":[{"train":[0,1,2],"val":[3,4,5]}]});
    let (spec, whole) = scans("5", halves);
    let data = assemble_in_memory(&spec, &[whole], &HashMap::new(), None).unwrap();
    assert_eq!(data.folds, [(vec![0, 1, 2], vec![3, 4, 5])]);
    assert!(data.warnings.is_empty(), "{:?}", data.warnings);
    // The row 2 leaves the dataset: the rows 3, 4 and 5 are then at 2, 3 and 4.
    let (spec, holed) = scans(
        "",
        serde_json::to_value(json!({"inline":[{"train":[0,1,2],"val":[3,4,5]}]})).unwrap(),
    );
    let data = assemble_in_memory(&spec, &[holed], &HashMap::new(), None).unwrap();
    assert_eq!(data.folds, [(vec![0, 1], vec![2, 3, 4])]);
    let y = &data.blocks["train"].y.as_ref().unwrap().data;
    assert_eq!(y, &[1.0, 2.0, 4.0, 5.0, 6.0]);
    let told = data.warnings.join(" ");
    assert!(
        told.contains("folds: 1 rows of the folds") && told.contains(": 2"),
        "{told}"
    );
    // The name of a sample that left is no wrong name.
    let (spec, holed) = scans("", json!({"file":"f","format":"csv"}));
    let names = super::super::folds::parse_fold_str("sample_id,fold\ns1,0\ns2,0\ns3,1\n", "csv");
    let names = names.unwrap();
    let data = assemble_in_memory(&spec, &[holed], &HashMap::new(), Some(&names)).unwrap();
    assert_eq!(data.folds, [(vec![4], vec![1, 2]), (vec![1, 2], vec![4])]);
    assert!(data.warnings.join(" ").contains("leave the folds: s1"));
}

#[test]
fn rows_with_a_label_that_no_partition_declares_are_counted() {
    let load = |partitions: Value| {
        let spec = DatasetSpec::from_value(&value(partitions)).unwrap();
        assemble_in_memory(&spec, &[source()], &HashMap::new(), None).unwrap()
    };
    let mut partitions =
        json!({"by":"column","column":"set","train_values":["train"],"test_values":["test"]});
    let data = load(partitions.clone());
    assert_eq!(data.blocks["train"].n_samples, 6);
    let told = data.warnings.join(" ");
    assert!(
        told.contains("4 of 8 rows")
            && told.contains("are training rows")
            && told.contains("'predict' (2), 'val' (2)"),
        "{told}"
    );
    // The training rows are the other ones when nothing names them.
    partitions.as_object_mut().unwrap().remove("train_values");
    assert!(load(partitions).warnings.is_empty());
}

#[test]
fn a_name_of_samples_is_no_target() {
    let load = |text: &str| {
        let spec = json!({"task_type":"regression","sources":[
            {"id":"x","role":"features","input":"x.csv"},{"id":"y","role":"targets","input":"y.csv"}]});
        let file = |name: &str, text: &str| InMemorySource {
            name: name.into(),
            payload: SourcePayload::Bytes(text.as_bytes().to_vec()),
        };
        let files = [
            file("x.csv", "1000;1002\n1;2\n3;4\n5;6\n"),
            file("y.csv", text),
        ];
        let spec = DatasetSpec::from_value(&spec).unwrap();
        assemble_in_memory(&spec, &files, &HashMap::new(), None).unwrap()
    };
    let data = load("sample_id;protein\n1;10.5\n2;11.5\n3;12.5\n");
    let block = &data.blocks["train"];
    assert_eq!(block.y_headers, ["protein"]);
    assert!(block.metadata.as_ref().unwrap().has_column("sample_id"));
    let told = data.warnings.join(" ");
    assert!(
        told.contains("[\"sample_id\"] names samples") && told.contains("[\"protein\"]"),
        "{told}"
    );
    // One column is the target whatever its name, and a name of samples has no decimals.
    assert_eq!(load("code\n1\n2\n3\n").blocks["train"].y_headers, ["code"]);
    let data = load("reference;protein\n1.5;10.5\n2.5;11.5\n3.5;12.5\n");
    assert_eq!(data.blocks["train"].y_headers, ["reference", "protein"]);
}
