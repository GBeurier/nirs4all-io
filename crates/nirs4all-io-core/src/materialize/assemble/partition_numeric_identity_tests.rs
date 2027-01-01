// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::*;
use serde_json::json;

fn matching_rows(column: Column, values: Value) -> Vec<usize> {
    let frame = Frame::from_columns(vec![column], "text");
    let spec = DatasetSpec::from_value(&json!({"sources":[{"id":"d","input":"d.csv","role":"features"}],"partitions":{"by":"column","column":"set","test_values":values,"unknown_policy":"drop"}})).unwrap();
    split_partition_mask(&frame, &spec, &[], &HashMap::new(), &mut vec![])
        .unwrap()
        .get("test")
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(|(row, keep)| keep.then_some(row))
        .collect()
}

fn floats(values: &[f64]) -> Column {
    Column::from_cells("set", values.iter().copied().map(Cell::Float).collect())
}

#[test]
fn numeric_aliases_missing_default_policy_and_no_missing_integers() {
    for value in [json!(1), json!("1"), json!(1.0), json!("1.0"), json!("1e0")] {
        assert_eq!(
            matching_rows(floats(&[1., 2., f64::NAN, 1., 2.]), json!([value])),
            vec![0, 3]
        );
    }
    let integers = Column::from_cells(
        "set",
        vec![Cell::Int(1), Cell::Int(2), Cell::Int(3), Cell::Int(1)],
    );
    assert_eq!(matching_rows(integers, json!([1.0])), vec![0, 3]);
    let frame = Frame::from_columns(vec![floats(&[1., 2., f64::NAN, 1., 2.])], "text");
    let spec = DatasetSpec::from_value(&json!({"sources":[{"id":"d","input":"d.csv","role":"features"}],"partitions":{"by":"column","column":"set","test_values":[2]}})).unwrap();
    let masks = split_partition_mask(&frame, &spec, &[], &HashMap::new(), &mut vec![]).unwrap();
    assert_eq!(masks["train"], vec![true, false, true, true, false]);
    assert_eq!(masks["test"], vec![false, true, false, false, true]);
    assert_eq!(
        matching_rows(floats(&[1., 1.5, 2., 1.]), json!(["1.50"])),
        vec![1]
    );
}

#[test]
fn signed_zero_exact_integers_unsigned_carriers_and_bool_are_distinct() {
    for (value, expected) in [
        (json!(0), vec![0, 2]),
        (json!(0.0), vec![0, 2]),
        (json!("0"), vec![0, 2]),
        (json!(-0.0), vec![1, 3]),
        (json!("-0"), vec![1, 3]),
        (json!("-0.0"), vec![1, 3]),
    ] {
        assert_eq!(
            matching_rows(floats(&[0., -0., 0., -0., 1.5]), json!([value])),
            expected
        );
    }
    let big = Column::from_cells(
        "set",
        vec![
            Cell::Int((1_i64 << 53) + 1),
            Cell::Int(1_i64 << 53),
            Cell::Int(5),
        ],
    );
    assert_eq!(matching_rows(big, json!([9007199254740992.0])), vec![1]);
    let mut unsigned = Column::from_cells(
        "set",
        vec![
            Cell::Str(u64::MAX.to_string()),
            Cell::Str("9007199254740993".into()),
            Cell::Na,
            Cell::Str("5".into()),
        ],
    );
    unsigned.numeric_text = vec![true, true, false, true];
    unsigned.source_dtype = Some("uint64".into());
    assert_eq!(matching_rows(unsigned, json!([u64::MAX])), vec![0]);
    let mut nullable = Column::from_cells(
        "set",
        vec![
            Cell::Str("9007199254740993".into()),
            Cell::Na,
            Cell::Str("7".into()),
            Cell::Str("7".into()),
        ],
    );
    nullable.numeric_text = vec![true, false, true, true];
    nullable.source_dtype = Some("int64".into());
    assert_eq!(matching_rows(nullable, json!([7.0])), vec![2, 3]);
    let boolean = Column::from_cells("set", vec![Cell::Bool(true), Cell::Bool(false), Cell::Na]);
    assert!(matching_rows(boolean, json!([1])).is_empty());
}

#[test]
fn text_tokens_and_per_cell_frame_authority_do_not_become_numeric() {
    let cells = ["1", "1.0", "001", "a", "1e999", " 1", "+1", "1,5"];
    for (value, expected) in [
        (json!(1), vec![0]),
        (json!(1.0), vec![1]),
        (json!("001"), vec![2]),
        (json!("1e999"), vec![4]),
        (json!(" 1"), vec![5]),
        (json!("+1"), vec![6]),
        (json!("1,5"), vec![7]),
    ] {
        let col = Column::from_cells(
            "set",
            cells
                .iter()
                .map(|value| Cell::Str((*value).into()))
                .collect(),
        );
        assert_eq!(matching_rows(col, json!([value])), expected);
    }
    let mixed = Column::from_cells(
        "set",
        vec![
            Cell::Int(1),
            Cell::Str("1".into()),
            Cell::Na,
            Cell::Float(1.),
            Cell::Str("1.0".into()),
        ],
    );
    assert_eq!(matching_rows(mixed, json!(["1e0"])), vec![0, 3]);
    for value in [
        json!("01"),
        json!("+1"),
        json!(".5"),
        json!(" 1"),
        json!("1 "),
        json!("1,5"),
        json!("1e999"),
        json!("1e-999"),
        json!(true),
    ] {
        assert!(matching_rows(floats(&[1., 2., f64::NAN, 1.]), json!([value])).is_empty());
    }
    assert_eq!(
        matching_rows(
            floats(&[1.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN]),
            json!(["inf"])
        ),
        vec![1]
    );
    assert_eq!(
        matching_rows(
            floats(&[1.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN]),
            json!(["-inf"])
        ),
        vec![2]
    );
    assert!(matching_rows(
        floats(&[1.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN]),
        json!(["none"])
    )
    .is_empty());
}

#[test]
fn float32_declaration_rounding_uses_owner_integer_and_float_storage() {
    for value in [
        json!(0.1),
        json!("0.1"),
        json!(0.10000000149011612),
        json!(0.10000000000001),
    ] {
        let mut col = floats(&[
            f64::from(0.1f32),
            f64::from(0.2f32),
            f64::NAN,
            f64::from(0.1f32),
        ]);
        col.source_dtype = Some("float32".into());
        assert_eq!(matching_rows(col, json!([value])), vec![0, 3]);
    }
    for value in [json!(1e100), json!(1e-100)] {
        let mut col = floats(&[0., f64::from(0.1f32)]);
        col.source_dtype = Some("float32".into());
        assert!(matching_rows(col, json!([value])).is_empty());
    }
    let mut col = floats(&[9_223_372_036_854_775_808., 9_223_373_136_366_403_584.]);
    col.source_dtype = Some("float32".into());
    assert_eq!(
        matching_rows(col, json!([9_223_372_586_610_589_697u64])),
        vec![1]
    );
    let mut col = floats(&[16_777_216., 16_777_218.]);
    col.source_dtype = Some("float32".into());
    assert_eq!(matching_rows(col, json!([16_777_217])), vec![0]);
}

#[test]
fn runtime_numeric_overlap_refuses_all_six_pairs_but_text_and_absence_pass() {
    for (left, right) in [
        ("train_values", "test_values"),
        ("train_values", "val_values"),
        ("train_values", "predict_values"),
        ("test_values", "val_values"),
        ("test_values", "predict_values"),
        ("val_values", "predict_values"),
    ] {
        let mut value = json!({"sources":[{"id":"d","input":"d.csv","role":"features"}],"partitions":{"by":"column","column":"set","unknown_policy":"drop"}});
        value["partitions"][left] = json!([1]);
        value["partitions"][right] = json!(["1.0"]);
        let spec = DatasetSpec::from_value(&value).unwrap();
        spec.partitions
            .as_ref()
            .unwrap()
            .validate_column_values()
            .unwrap();
        let numeric = Frame::from_columns(vec![floats(&[1., 2., f64::NAN])], "text");
        let error =
            split_partition_mask(&numeric, &spec, &[], &HashMap::new(), &mut vec![]).unwrap_err();
        assert!(
            error.message.contains("set")
                && error.message.contains(left)
                && error.message.contains(right)
        );
        let text = Frame::from_columns(
            vec![Column::from_cells(
                "set",
                vec![Cell::Str("1".into()), Cell::Str("1.0".into())],
            )],
            "text",
        );
        let masks = split_partition_mask(&text, &spec, &[], &HashMap::new(), &mut vec![]).unwrap();
        assert_eq!(masks.len(), 2);
        let absent = Frame::from_columns(vec![floats(&[2., 3., f64::NAN])], "text");
        assert!(
            split_partition_mask(&absent, &spec, &[], &HashMap::new(), &mut vec![])
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn float32_secondary_source_keyed_join_retains_owner_dtype() {
    for (keyed, role) in [
        (false, "ignore"),
        (true, "ignore"),
        (false, "metadata"),
        (true, "metadata"),
    ] {
        let left = Frame::from_columns(
            vec![
                Column::from_cells(
                    "x",
                    vec![
                        Cell::Float(1.),
                        Cell::Float(2.),
                        Cell::Float(3.),
                        Cell::Float(4.),
                    ],
                ),
                Column::from_cells(
                    "y",
                    vec![
                        Cell::Float(101.),
                        Cell::Float(102.),
                        Cell::Float(103.),
                        Cell::Float(104.),
                    ],
                ),
                Column::from_cells(
                    "sid",
                    ["s0", "s1", "s2", "s3"]
                        .iter()
                        .map(|s| Cell::Str((*s).into()))
                        .collect(),
                ),
                Column::from_cells(
                    "row",
                    ["r0", "r1", "r2", "r3"]
                        .iter()
                        .map(|s| Cell::Str((*s).into()))
                        .collect(),
                ),
            ],
            "text",
        );
        let mut col = floats(&[
            f64::from(0.1f32),
            f64::from(0.2f32),
            f64::NAN,
            f64::from(0.1f32),
        ]);
        col.source_dtype = Some("float32".into());
        let mut columns = vec![col];
        if keyed {
            columns.push(Column::from_cells(
                "sid",
                ["s0", "s1", "s2", "s3"]
                    .iter()
                    .map(|s| Cell::Str((*s).into()))
                    .collect(),
            ));
        }
        let mut right = Frame::from_columns(columns, "text");
        if keyed {
            for column in &mut right.columns {
                column.values.reverse();
                column.numeric_text.reverse();
            }
        }
        for value in [
            json!(0.1),
            json!("0.1"),
            json!(0.10000000149011612),
            json!(0.10000000000001),
        ] {
            let mut spec = json!({"task_type":"regression","sources":[{"id":"left","input":"left.parquet","role":"mixed","columns":[{"role":"features","select":["x"]},{"role":"targets","select":["y"]},{"role":"metadata","select":["sid","row"]}]},{"id":"labels","input":"labels.parquet","role":"mixed","params":{"na":{"policy":"ignore"}},"columns":[{"role":role,"select":["set"]}]}],"partitions":{"by":"column","column":"set","test_values":[value],"unknown_policy":"drop"}});
            if keyed {
                spec["sources"][0]["key"] = json!("sid");
                spec["sources"][1]["key"] = json!("sid");
                spec["sources"][1]["join"] = json!({"to":"left","on":"sid","how":"1:1"});
            }
            let data = assemble_in_memory(
                &DatasetSpec::from_value(&spec).unwrap(),
                &[
                    InMemorySource {
                        name: "left.parquet".into(),
                        payload: SourcePayload::Frame(left.clone()),
                    },
                    InMemorySource {
                        name: "labels.parquet".into(),
                        payload: SourcePayload::Frame(right.clone()),
                    },
                ],
                &HashMap::new(),
                None,
            )
            .unwrap();
            assert_eq!(
                data.blocks["test"].y.as_ref().unwrap().data,
                vec![101., 104.]
            );
            assert_eq!(
                data.blocks["test"]
                    .metadata
                    .as_ref()
                    .unwrap()
                    .column("row")
                    .unwrap()
                    .values
                    .iter()
                    .map(Cell::to_str_scalar)
                    .collect::<Vec<_>>(),
                vec!["r0", "r3"]
            );
        }
    }
}
