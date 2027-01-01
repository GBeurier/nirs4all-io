// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::*;
use serde_json::json;

fn spec(part: &str, values: Value, policy: &str) -> DatasetSpec {
    let mut partitions = json!({"by":"column","column":"set"});
    partitions[format!("{part}_values")] = values;
    if policy != "default" {
        partitions["unknown_policy"] = json!(policy);
    }
    DatasetSpec::from_value(
        &json!({"sources":[{"id":"d","input":"d.csv","role":"features"}],"partitions":partitions}),
    )
    .unwrap()
}

#[test]
fn missing_variants_never_match_any_list_and_follow_all_policies() {
    let frame = Frame::from_columns(
        vec![Column::from_cells(
            "set",
            vec![
                Cell::Str("NAN".into()),
                Cell::Na,
                Cell::Float(f64::NAN),
                Cell::Str("other".into()),
            ],
        )],
        "text",
    );
    // Keep both real missing variants, rather than testing their global spelling.
    assert!(matches!(frame.columns[0].values[1], Cell::Na));
    assert!(matches!(frame.columns[0].values[2], Cell::Float(v) if v.is_nan()));
    for part in ["train", "test", "val", "predict"] {
        for policy in ["default", "train", "test", "drop", "error"] {
            let spec = spec(part, json!(["nan"]), policy);
            let result = split_partition_mask(&frame, &spec, &[], &HashMap::new(), &mut vec![]);
            if policy == "error" {
                assert!(result.unwrap_err().message.contains("'set'"));
                continue;
            }
            let masks = result.unwrap();
            for output in ["train", "test", "val", "predict"] {
                let destination = if policy == "default" { "train" } else { policy };
                let mut expected = Vec::new();
                if output == part {
                    expected.push(0);
                }
                if output == destination {
                    expected.extend([1, 2, 3]);
                }
                let actual: Vec<usize> = masks
                    .get(output)
                    .into_iter()
                    .flatten()
                    .enumerate()
                    .filter_map(|(row, keep)| keep.then_some(row))
                    .collect();
                assert_eq!(actual, expected, "{part}/{policy}/{output}");
            }
        }
    }
}

#[test]
fn literal_none_empty_and_unicode_keys_are_observed_not_missing() {
    let frame = Frame::from_columns(
        vec![Column::from_cells(
            "set",
            vec![
                Cell::Str("None".into()),
                Cell::Str("".into()),
                Cell::Na,
                Cell::Float(f64::NAN),
                Cell::Str("ΣΑΣ".into()),
                Cell::Str("İ".into()),
                Cell::Str("ß".into()),
                Cell::Str("SS".into()),
            ],
        )],
        "text",
    );
    let masks = split_partition_mask(
        &frame,
        &spec(
            "test",
            json!(["none", "", "σας", "i\u{0307}", "ss"]),
            "default",
        ),
        &[],
        &HashMap::new(),
        &mut vec![],
    )
    .unwrap();
    assert_eq!(
        masks["test"],
        vec![true, true, false, false, true, true, false, true]
    );
    assert_eq!(
        masks["train"],
        vec![false, false, true, true, false, false, true, false]
    );
    for cells in [
        vec![Cell::Float(1.0), Cell::Float(f64::NAN)],
        vec![Cell::Int(1), Cell::Na],
    ] {
        let frame = Frame::from_columns(vec![Column::from_cells("set", cells)], "text");
        assert!(split_partition_mask(
            &frame,
            &spec("test", json!(["none"]), "drop"),
            &[],
            &HashMap::new(),
            &mut vec![]
        )
        .unwrap()
        .is_empty());
    }
}

#[test]
fn invalid_label_declarations_refuse_at_direct_mask_boundary() {
    let frame = Frame::from_columns(
        vec![Column::from_cells(
            "set",
            vec![Cell::Str("anything".into())],
        )],
        "text",
    );
    for part in ["train", "test", "val", "predict"] {
        for bad in [Value::Null, json!([]), json!({})] {
            let error = split_partition_mask(
                &frame,
                &spec(part, json!([bad]), "drop"),
                &[],
                &HashMap::new(),
                &mut vec![],
            )
            .unwrap_err();
            assert!(error.message.contains(&format!("{part}_values")));
        }
    }
}

#[test]
fn a_text_label_such_as_nan_in_capitals_is_no_missing_cell() {
    let text = b"x;y;set;row\n1;101;cal;r0\n2;102;NAN;r1\n3;103;;r2\n4;104;NA;r3\n5;105;none;r4\n6;106;val;r5\n7;107;\"nan\";r6\n";
    for policy in ["default", "train", "test", "drop", "error"] {
        let mut value = json!({
            "task_type":"regression",
            "sources":[{"id":"d","input":"d.csv","role":"mixed","params":{"delimiter":";","has_header":true},"columns":[{"role":"features","select":["x"]},{"role":"targets","select":["y"]},{"role":"metadata","select":["set","row"]}]}],
            "partitions":{"by":"column","column":"set","train_values":["cal"],"test_values":["nan","val"]}
        });
        if policy != "default" {
            value["partitions"]["unknown_policy"] = json!(policy);
        }
        let spec = DatasetSpec::from_value(&value).unwrap();
        let result = assemble_in_memory(
            &spec,
            &[InMemorySource {
                name: "d.csv".into(),
                payload: SourcePayload::Bytes(text.to_vec()),
            }],
            &HashMap::new(),
            None,
        );
        if policy == "error" {
            assert!(result.unwrap_err().message.contains("'set'"));
            continue;
        }
        let data = result.unwrap();
        // The empty cell, `NA` and quoted `"nan"` are missing. Among other texts, `NAN` and
        // `none` are labels, and labels match without regard to case.
        let expected_train = if matches!(policy, "default" | "train") {
            vec!["r0", "r2", "r3", "r4", "r6"]
        } else {
            vec!["r0"]
        };
        let expected_test = if policy == "test" {
            vec!["r1", "r2", "r3", "r4", "r5", "r6"]
        } else {
            vec!["r1", "r5"]
        };
        for (part, expected) in [("train", expected_train), ("test", expected_test)] {
            let block = &data.blocks[part];
            let rows = &block
                .metadata
                .as_ref()
                .unwrap()
                .column("row")
                .unwrap()
                .values;
            assert_eq!(
                rows.iter().map(Cell::to_str_scalar).collect::<Vec<_>>(),
                expected
            );
            let expected_y: Vec<f64> = expected
                .iter()
                .map(|row| 101.0 + row[1..].parse::<f64>().unwrap())
                .collect();
            assert_eq!(block.y.as_ref().unwrap().data, expected_y);
        }
    }
}
