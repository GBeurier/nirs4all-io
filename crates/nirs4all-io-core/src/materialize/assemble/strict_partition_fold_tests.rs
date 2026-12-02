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
            "sample_id,fold\n3,0\n1,0\n5,1\n",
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
        ("csv", "sample_id,fold\n1,0\n7,1\n"),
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
