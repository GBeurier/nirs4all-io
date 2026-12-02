// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::*;
use serde_json::json;

fn spec(partitions: Value) -> DatasetSpec {
    DatasetSpec::from_value(&json!({"task_type":"regression","sources":[{"id":"d","role":"mixed","input":"all.csv",
        "columns":[{"role":"features","select":["x"]},{"role":"targets","select":["y"]},{"role":"metadata","select":["set","row"]}]}],
        "partitions":partitions})).unwrap()
}

fn source(unknown: bool) -> InMemorySource {
    let mut text = "x;y;set;row\n10.0;100.0;train;r0\n11.0;101.0;test;r1\n12.0;102.0;val;r2\n13.0;103.0;predict;r3\n14.0;104.0;train;r4\n15.0;105.0;test;r5\n16.0;106.0;val;r6\n17.0;107.0;predict;r7\n".to_string();
    if unknown {
        text.push_str("18.0;108.0;other;r8\n");
    }
    InMemorySource {
        name: "all.csv".into(),
        payload: SourcePayload::Bytes(text.into_bytes()),
    }
}

fn column(policy: &str) -> Value {
    json!({"by":"column","column":"set","train_values":["TRAIN"],"test_values":["test"],"val_values":["VaL"],"predict_values":["predict"],"unknown_policy":policy})
}

#[test]
fn all_three_modes_preserve_eight_rows_values_and_order() {
    let lists: HashMap<String, Vec<i64>> = [
        ("train", vec![0, 4]),
        ("test", vec![1, 5]),
        ("val", vec![2, 6]),
        ("predict", vec![3, 7]),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v))
    .collect();
    for partitions in [
        column("error"),
        json!({"by":"index","train":[0,4],"test":[1,5],"val":[2,6],"predict":[3,7]}),
        json!({"by":"index_file","train_file":"train.json","test_file":"test.json","val_file":"val.json","predict_file":"predict.json"}),
    ] {
        let assembled =
            assemble_in_memory(&spec(partitions), &[source(false)], &lists, None).unwrap();
        assert_eq!(
            assembled
                .blocks
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec!["train", "test", "val", "predict"]
        );
        assert_eq!(
            assembled
                .blocks
                .values()
                .map(|b| b.n_samples)
                .sum::<usize>(),
            8
        );
        for (part, x, y, rows) in [
            (
                "train",
                vec![10.0, 14.0],
                vec![100.0, 104.0],
                vec!["r0", "r4"],
            ),
            (
                "test",
                vec![11.0, 15.0],
                vec![101.0, 105.0],
                vec!["r1", "r5"],
            ),
            (
                "val",
                vec![12.0, 16.0],
                vec![102.0, 106.0],
                vec!["r2", "r6"],
            ),
            (
                "predict",
                vec![13.0, 17.0],
                vec![103.0, 107.0],
                vec!["r3", "r7"],
            ),
        ] {
            let block = &assembled.blocks[part];
            assert_eq!(block.n_samples, 2);
            assert_eq!(block.x[0].data, x);
            assert_eq!(block.x[0].validity, vec![true, true]);
            assert_eq!(block.y.as_ref().unwrap().data, y);
            assert_eq!(block.y.as_ref().unwrap().validity, vec![true, true]);
            assert_eq!(block.metadata.as_ref().unwrap().str_column("row"), rows);
            assert_eq!(block.source_ids, vec!["d"]);
        }
    }
}

#[test]
fn validation_is_known_before_each_unknown_policy() {
    for policy in ["train", "test", "drop", "error"] {
        let value = spec(column(policy));
        let exact = assemble_in_memory(&value, &[source(false)], &HashMap::new(), None).unwrap();
        assert_eq!(
            exact
                .blocks
                .values()
                .map(|b| b.n_samples)
                .collect::<Vec<_>>(),
            vec![2, 2, 2, 2]
        );
        let extra = assemble_in_memory(&value, &[source(true)], &HashMap::new(), None);
        if policy == "error" {
            assert!(extra.unwrap_err().message.contains("unknown values"));
        } else {
            let extra = extra.unwrap();
            assert_eq!(
                extra.blocks["val"].y.as_ref().unwrap().data,
                vec![102.0, 106.0]
            );
            assert_eq!(
                extra.blocks.values().map(|b| b.n_samples).sum::<usize>(),
                if policy == "drop" { 8 } else { 9 }
            );
            if policy != "drop" {
                assert_eq!(extra.blocks[policy].n_samples, 3);
            }
        }
    }
}

#[test]
fn validation_only_and_missing_preloaded_file() {
    let lists = HashMap::from([("val".into(), vec![2, 6])]);
    for partitions in [
        json!({"by":"index","val":[2,6]}),
        json!({"by":"index_file","val_file":"val.json"}),
    ] {
        let assembled =
            assemble_in_memory(&spec(partitions), &[source(false)], &lists, None).unwrap();
        assert_eq!(
            assembled
                .blocks
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec!["val"]
        );
        assert_eq!(
            assembled.blocks["val"].y.as_ref().unwrap().data,
            vec![102.0, 106.0]
        );
    }
    let error = assemble_in_memory(
        &spec(json!({"by":"index_file","val_file":"val.json"})),
        &[source(false)],
        &HashMap::new(),
        None,
    )
    .unwrap_err();
    assert!(error
        .message
        .contains("'val' partition file content not supplied"));
}

#[test]
fn validation_refuses_only_its_new_overlap_and_uses_existing_index_checks() {
    for overlap in ["TRAIN", "TEST", "PREDICT"] {
        let mut partitions = column("error");
        partitions["val_values"] = json!([overlap]);
        let error = assemble_in_memory(&spec(partitions), &[source(false)], &HashMap::new(), None)
            .unwrap_err();
        assert!(error.message.contains("appears in both"));
    }
    for (bad, diagnostic) in [
        (json!([2, 2]), "duplicate"),
        (json!([8]), "out-of-range"),
        (json!([-1]), "out-of-range"),
        (json!(2), "must be a list"),
        (json!([0]), "disjoint"),
        (json!(["bad"]), "non-integer"),
    ] {
        let error = assemble_in_memory(
            &spec(json!({"by":"index","train":[0],"val":bad})),
            &[source(false)],
            &HashMap::new(),
            None,
        )
        .unwrap_err();
        assert!(error.message.contains(diagnostic), "{error:?}");
    }
}
