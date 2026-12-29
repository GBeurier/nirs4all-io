// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::*;
use crate::materialize::frame::{Cell, Column};
use serde_json::json;

#[test]
fn selected_typed_infinite_metadata_refuses_without_reclassifying_missing_or_text() {
    for role in ["metadata", "ignore"] {
        let spec = DatasetSpec::from_value(&json!({
            "params": {"na": {"policy": "ignore"}},
            "sources": [{"id": "t", "input": "d.parquet", "columns": [
                {"role": "features", "select": ["x"]},
                {"role": role, "select": ["m"]}
            ]}]
        }))
        .unwrap();
        for value in [f64::INFINITY, f64::NEG_INFINITY] {
            let frame = Frame::from_columns(
                vec![
                    Column::from_cells("x", vec![Cell::Float(1.5), Cell::Float(2.5)]),
                    Column::from_cells("m", vec![Cell::Float(value), Cell::Float(2.5)]),
                ],
                "text",
            );
            let result = assemble_in_memory(
                &spec,
                &[InMemorySource {
                    name: "d.parquet".into(),
                    payload: SourcePayload::Frame(frame),
                }],
                &HashMap::new(),
                None,
            );
            if role == "metadata" {
                assert_eq!(
                    result.unwrap_err().message,
                    "Observed numeric values must be finite"
                );
            } else {
                assert_eq!(result.unwrap().blocks["train"].n_samples, 2);
            }
        }
    }
    let spec = DatasetSpec::from_value(&json!({
        "params": {"na": {"policy": "ignore"}},
        "sources": [{"id": "t", "input": "d.parquet", "columns": [
            {"role": "features", "select": ["x"]},
            {"role": "metadata", "select": ["m"]}
        ]}]
    }))
    .unwrap();
    for (values, expected) in [
        (vec![Cell::Float(f64::NAN), Cell::Float(2.5)], Value::Null),
        (vec![Cell::Na, Cell::Float(2.5)], Value::Null),
        (
            vec![Cell::Str("inf".into()), Cell::Str("2.5".into())],
            json!("inf"),
        ),
    ] {
        let frame = Frame::from_columns(
            vec![
                Column::from_cells("x", vec![Cell::Float(1.5), Cell::Float(2.5)]),
                Column::from_cells("m", values),
            ],
            "text",
        );
        let assembled = assemble_in_memory(
            &spec,
            &[InMemorySource {
                name: "d.parquet".into(),
                payload: SourcePayload::Frame(frame),
            }],
            &HashMap::new(),
            None,
        )
        .unwrap();
        let metadata = assembled.blocks["train"].metadata.as_ref().unwrap();
        let column = metadata.column("m").unwrap();
        assert_eq!(
            super::super::frame::metadata_cell_value(column, 0, &column.values[0]),
            expected
        );
    }
}

#[test]
fn typed_infinite_metadata_is_checked_only_after_na_and_join_row_removal() {
    for policy in ["na", "join"] {
        let spec = if policy == "na" {
            json!({
                "params": {"na": {"policy": "remove_sample"}},
                "sources": [{"id": "a", "input": "a.parquet", "columns": [
                    {"role": "features", "select": ["x", "z"]},
                    {"role": "metadata", "select": ["m"]},
                    {"role": "ignore", "select": ["k"]}
                ]}]
            })
        } else {
            json!({
                "params": {"delimiter": ",", "na": {"policy": "ignore"}},
                "sources": [
                    {"id": "a", "input": "a.parquet", "columns": [
                        {"role": "features", "select": ["x"]},
                        {"role": "metadata", "select": ["m"]},
                        {"role": "ignore", "select": ["k", "z"]}
                    ]},
                    {"id": "s", "kind": "lookup", "input": "s.csv", "columns": [
                        {"role": "targets", "select": ["r"]}
                    ], "join": {"to": "a", "left_on": "k", "right_on": "k", "how": "m:1", "coverage": "drop"}}
                ]
            })
        };
        let spec = DatasetSpec::from_value(&spec).unwrap();
        let frame = Frame::from_columns(
            vec![
                Column::from_cells("k", vec![Cell::Str("Z".into()), Cell::Str("A".into())]),
                Column::from_cells("x", vec![Cell::Float(1.5), Cell::Float(2.5)]),
                Column::from_cells("z", vec![Cell::Na, Cell::Float(2.0)]),
                Column::from_cells("m", vec![Cell::Float(f64::INFINITY), Cell::Float(2.5)]),
            ],
            "text",
        );
        let assembled = assemble_in_memory(
            &spec,
            &[
                InMemorySource {
                    name: "a.parquet".into(),
                    payload: SourcePayload::Frame(frame),
                },
                InMemorySource {
                    name: "s.csv".into(),
                    payload: SourcePayload::Bytes(b"k,r\nA,0.5\n".to_vec()),
                },
            ],
            &HashMap::new(),
            None,
        )
        .unwrap();
        let block = &assembled.blocks["train"];
        assert_eq!(block.n_samples, 1, "{policy}");
        assert_eq!(
            block.metadata.as_ref().unwrap().column("m").unwrap().values,
            vec![Cell::Float(2.5)],
            "{policy}"
        );
        assert_eq!(block.x[0].data[0], 2.5, "{policy}");
    }
}

#[test]
fn sample_removal_aligns_all_sources_and_variations() {
    let spec = DatasetSpec::from_value(&json!({
        "params": {"na": {"policy": "remove_sample"}},
        "sources": [
            {"id": "x", "role": "features", "input": "x.csv", "variations": [{"name": "processed", "input": "v.csv"}]},
            {"id": "x2", "role": "features", "input": "x2.csv"},
            {"id": "y", "role": "targets", "input": "y.csv"},
            {"id": "m", "role": "metadata", "input": "m.csv"},
            {"id": "weights", "role": "weights", "input": "weights.csv"}
        ]
    })).unwrap();
    let sources: Vec<_> = [
        ("x", "w\n1\nNA\n3\n4\n5\n6\n"),
        ("x2", "z\n10\n20\n30\n40\n50\n60\n"),
        ("v", "w\n100\n200\nNA\n400\n500\n600\n"),
        ("y", "y\n1\n2\n3\n\n5\n6\n"),
        ("m", "label\na\nb\nc\nd\nNA\nf\n"),
        ("weights", "weight\n1\n2\n3\n4\n5\n6\n"),
    ]
    .into_iter()
    .map(|(name, text)| InMemorySource {
        name: format!("{name}.csv"),
        payload: SourcePayload::Bytes(text.as_bytes().to_vec()),
    })
    .collect();
    let assembled = assemble_in_memory(&spec, &sources, &HashMap::new(), None).unwrap();
    let block = &assembled.blocks["train"];
    assert_eq!(block.n_samples, 2);
    assert_eq!(block.x[0].data, vec![1.0, 6.0]);
    assert_eq!(block.x[1].data, vec![10.0, 60.0]);
    assert_eq!(block.y.as_ref().unwrap().data, vec![1.0, 6.0]);
    assert_eq!(block.processings[0][0].1.data, vec![100.0, 600.0]);
    assert_eq!(block.weights.as_ref().unwrap(), &vec![1.0, 6.0]);
    assert_eq!(
        block.metadata.as_ref().unwrap().str_column("label"),
        vec!["a", "f"]
    );
}

#[test]
fn metadata_keeps_missing_values_under_the_dataset_policy() {
    // nirs4all parity: metadata ignores the dataset NA policy unless it is remove_sample.
    let spec = DatasetSpec::from_value(&json!({
        "params": {"na": {"policy": "abort"}},
        "sources": [
            {"id": "x", "role": "features", "input": "x.csv"},
            {"id": "y", "role": "targets", "input": "y.csv"},
            {"id": "m", "role": "metadata", "input": "m.csv"}
        ]
    }))
    .unwrap();
    let sources: Vec<_> = [
        ("x", "w\n1\n2\n3\n"),
        ("y", "y\n1\n2\n3\n"),
        ("m", "location;site\n;s1\nfield;\n;s3\n"),
    ]
    .into_iter()
    .map(|(name, text)| InMemorySource {
        name: format!("{name}.csv"),
        payload: SourcePayload::Bytes(text.as_bytes().to_vec()),
    })
    .collect();
    let assembled = assemble_in_memory(&spec, &sources, &HashMap::new(), None).unwrap();
    assert_eq!(assembled.blocks["train"].n_samples, 3);
}

fn csv_sources(files: &[(&str, &str)]) -> Vec<InMemorySource> {
    files
        .iter()
        .map(|(name, text)| InMemorySource {
            name: format!("{name}.csv"),
            payload: SourcePayload::Bytes(text.as_bytes().to_vec()),
        })
        .collect()
}

fn assemble_xy(policy: &str, x: &str, y: &str) -> Result<AssembledDataset, SpecError> {
    let spec = DatasetSpec::from_value(&json!({
        "params": {"na": {"policy": policy}},
        "sources": [
            {"id": "x", "role": "features", "input": "x.csv"},
            {"id": "y", "role": "targets", "input": "y.csv"}
        ]
    }))
    .unwrap();
    assemble_in_memory(
        &spec,
        &csv_sources(&[("x", x), ("y", y)]),
        &HashMap::new(),
        None,
    )
}

fn assert_nan_eq(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{actual:?}");
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            a == e || (a.is_nan() && e.is_nan()),
            "{actual:?} != {expected:?}"
        );
    }
}

#[test]
fn missing_target_keeps_its_sample() {
    // Loading is lossless: a missing target is never imputed, dropped as a
    // column, made a class, or allowed to remove its sample.
    for policy in ["auto", "remove_feature", "replace"] {
        let assembled = assemble_xy(
            policy,
            "w;v\n1;10\n2;20\n3;30\n4;40\n",
            "y;c\n10;a\n\n30;NA\n40;b\n",
        )
        .unwrap();
        let block = &assembled.blocks["train"];
        assert_eq!(block.n_samples, 4, "{policy}");
        assert_eq!(block.y_headers, vec!["y", "c"], "{policy}");
        assert_eq!(
            block.x[0].data,
            vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0],
            "{policy}"
        );
        assert_nan_eq(
            &block.y.as_ref().unwrap().data,
            &[10.0, 0.0, f64::NAN, f64::NAN, 30.0, f64::NAN, 40.0, 1.0],
        );
        assert_eq!(block.y_categorical["c"], json!({"categories": ["a", "b"]}));
        assert!(assembled.warnings.is_empty(), "{policy}");
    }
}

#[test]
fn abort_refuses_and_ignore_keeps_a_missing_target() {
    let err = assemble_xy("abort", "w\n1\n2\n3\n", "y\n10\n\n30\n").unwrap_err();
    assert!(err.message.contains("First NA in column 'y' (row: 1)"));
    let assembled = assemble_xy("ignore", "w\n1\n2\n3\n", "y\n10\n\n30\n").unwrap();
    let y = &assembled.blocks["train"].y.as_ref().unwrap().data;
    assert_eq!((y[0], y[2]), (10.0, 30.0));
    assert!(y[1].is_nan());
    assert!(assembled.warnings.is_empty());
}

#[test]
fn remove_feature_only_drops_feature_columns() {
    let assembled = assemble_xy(
        "remove_feature",
        "w;v\n1;10\n2;NA\n3;30\n",
        "y\n10\n20\n30\n",
    )
    .unwrap();
    let block = &assembled.blocks["train"];
    assert_eq!(block.feature_headers, vec![vec!["w".to_string()]]);
    assert_eq!(block.y.as_ref().unwrap().data, vec![10.0, 20.0, 30.0]);
}

#[test]
fn a_declared_policy_treats_a_text_among_the_spectra_as_missing() {
    let y = "y\n10\n20\n30\n";
    let load = |policy| assemble_xy(policy, "id;v\na;1\nb;2\nc;3\n", y).unwrap();
    let block = &load("remove_feature").blocks["train"];
    assert_eq!(block.feature_headers, vec![vec!["v".to_string()]]);
    assert_eq!(block.x[0].data, vec![1.0, 2.0, 3.0]);
    assert_eq!(load("replace").blocks["train"].x[0].data[0], 0.0);
    assert_eq!(load("ignore").blocks["train"].feature_headers[0].len(), 2);
    let one = assemble_xy("remove_sample", "w;v\n1;4\nbad;5\n3;6\n", y).unwrap();
    assert_eq!(one.blocks["train"].x[0].data, vec![1.0, 4.0, 3.0, 6.0]);
}

#[test]
fn auto_still_aborts_on_a_missing_feature() {
    let err = assemble_xy("auto", "w\n1\nNA\n3\n", "y\n10\n20\n30\n").unwrap_err();
    assert!(err.message.contains("First NA in column 'w' (row: 1)"));
}

#[test]
fn feature_policy_never_reaches_a_target_in_the_same_table() {
    // One table holds X and y: a blank row is a missing target and missing
    // features; the features follow the policy, the target stays missing.
    let assemble = |policy: &str, data: &str| {
        let spec = DatasetSpec::from_value(&json!({
            "params": {"na": {"policy": policy}},
            "sources": [{
                "id": "d", "role": "mixed", "input": "data.csv",
                "columns": [{"select": "y", "role": "targets"}, {"select": "rest", "role": "features"}]
            }]
        }))
        .unwrap();
        let sources = csv_sources(&[("data", data)]);
        assemble_in_memory(&spec, &sources, &HashMap::new(), None)
    };
    let blank_row = "y;w;v\n10;1;5\n\n30;3;7\n";
    let assembled = assemble("replace", blank_row).unwrap();
    let block = &assembled.blocks["train"];
    assert_eq!(block.x[0].data, vec![1.0, 5.0, 0.0, 0.0, 3.0, 7.0]);
    assert_nan_eq(&block.y.as_ref().unwrap().data, &[10.0, f64::NAN, 30.0]);
    let assembled = assemble("remove_feature", "y;w;v\n10;1;5\n;2;\n30;3;7\n").unwrap();
    let block = &assembled.blocks["train"];
    assert_eq!(block.feature_headers, vec![vec!["w"]]);
    assert_nan_eq(&block.y.as_ref().unwrap().data, &[10.0, f64::NAN, 30.0]);
    let err = assemble("auto", blank_row).unwrap_err();
    assert!(err.message.contains("First NA in column 'w' (row: 1)"));
}

#[test]
fn scan_index_is_not_the_repetition_grouping_key() {
    let spec = |repetition: Value| {
        let mut spec = json!({
            "sample_index": {"by": "id", "key": "sample_id", "repetition_id": "rep"},
            "sources": [{"id": "x", "role": "mixed", "input": "x.csv", "columns": [
                {"select": ["sample_id", "rep"], "role": "metadata"},
                {"select": "rest", "role": "features"}
            ]}]
        });
        if !repetition.is_null() {
            spec["repetition"] = repetition;
        }
        DatasetSpec::from_value(&spec).unwrap()
    };
    let sources = csv_sources(&[("x", "sample_id;rep;w\ns1;1;0.1\ns1;2;0.2\ns2;1;0.3\n")]);
    let implicit = assemble_in_memory(&spec(Value::Null), &sources, &HashMap::new(), None).unwrap();
    assert_eq!(implicit.repetition, None);
    assert_eq!(implicit.identity.repetition_id.as_deref(), Some("rep"));
    assert!(implicit.blocks["train"]
        .metadata
        .as_ref()
        .unwrap()
        .has_column("rep"));
    let explicit =
        assemble_in_memory(&spec(json!("sample_id")), &sources, &HashMap::new(), None).unwrap();
    assert_eq!(explicit.repetition.as_deref(), Some("sample_id"));
}

#[test]
fn sample_removal_applies_after_key_alignment() {
    for target in ["id;y\nc;30\na;10\nb;NA\n", "id;y\nc;b\na;a\nb;NA\n"] {
        let spec = DatasetSpec::from_value(&json!({"sources": [
            {"id": "x", "role": "features", "key": "id", "input": "x.csv"},
            {"id": "y", "role": "targets", "key": "id", "input": "y.csv", "params": {"na": {"policy": "remove_sample"}}}
        ]})).unwrap();
        let sources = vec![
            InMemorySource {
                name: "x.csv".into(),
                payload: SourcePayload::Bytes(b"id;w\na;1\nb;2\nc;3\n".to_vec()),
            },
            InMemorySource {
                name: "y.csv".into(),
                payload: SourcePayload::Bytes(target.as_bytes().to_vec()),
            },
        ];
        let assembled = assemble_in_memory(&spec, &sources, &HashMap::new(), None).unwrap();
        let block = &assembled.blocks["train"];
        assert_eq!(block.x[0].data, vec![1.0, 3.0]);
        assert_eq!(block.y.as_ref().unwrap().n_rows, 2);
        assert!(block.y.as_ref().unwrap().data.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn categorical_mapping_is_categories_dict() {
    // string target auto-encoded -> mapping is {"categories": [...]} (Python IR shape).
    let col = Column::from_cells(
        "class",
        vec![
            Cell::Str("a".into()),
            Cell::Str("b".into()),
            Cell::Str("a".into()),
        ],
    );
    let (codes, mapping) = encode_categorical(&col, "auto").unwrap();
    assert_eq!(codes, vec![0.0, 1.0, 0.0]);
    assert_eq!(mapping, Some(json!({"categories": ["a", "b"]})));
}

#[test]
fn categorical_mapping_preserves_missing_observations() {
    let col = Column::from_cells(
        "class",
        vec![Cell::Str("a".into()), Cell::Na, Cell::Str("b".into())],
    );
    let (codes, mapping) = encode_categorical(&col, "auto").unwrap();
    assert_eq!(codes[0], 0.0);
    assert!(codes[1].is_nan());
    assert_eq!(codes[2], 1.0);
    assert_eq!(mapping, Some(json!({"categories": ["a", "b"]})));
}

#[test]
fn float_target_has_no_mapping() {
    let col = Column::from_cells("y", vec![Cell::Float(12.5), Cell::Float(8.3)]);
    let (vals, mapping) = encode_categorical(&col, "auto").unwrap();
    assert_eq!(vals, vec![12.5, 8.3]);
    assert_eq!(mapping, None);
}

#[test]
fn records_to_frame_projects_scalar_metadata_only() {
    // formats tags every decoded CSV row with metadata.row_index (0..n). It must
    // NOT survive into the assembled frame: the `auto` features selector takes
    // every unassigned numeric column, so a "0","1",… row_index column would be
    // coerced into a phantom feature, widening X by one and shifting the axis.
    let mk = |vals: [f64; 3], idx: i64| {
        json!({
            "signals": { "signal": {
                "axis": { "values": [400.0, 402.0, 404.0], "unit": "nm" },
                "values": vals,
            } },
            "metadata": {
                "row_index": idx,
                "sample_id": format!("s{idx}"),
                "jcamp": {"title": "Synthetic spectrum"},
                "warnings": ["example"]
            }
        })
    };
    let records = vec![mk([0.40, 0.41, 0.42], 0), mk([0.50, 0.51, 0.52], 1)];
    let frame = records_to_frame(&records, Some("signal"), None).unwrap();
    let names = frame.column_names();
    assert!(
        !names.iter().any(|c| c == "row_index"),
        "row_index must be dropped, got {names:?}"
    );
    // exactly the three signal-axis features + the real sample_id metadata key.
    assert_eq!(names, vec!["400", "402", "404", "sample_id"]);
    assert_eq!(frame.n_rows, 2);
}

#[test]
fn index_partition_coerces_and_rejects() {
    // Python int(): "2" and 3.0 coerce; "3.5" raises.
    let train = json!([0, 1, "2"]);
    let test = json!([3.0, 4]);
    let by = [("train", &train), ("test", &test)];
    let masks = mask_from_index_lists(&by, 5, "partitions").unwrap();
    assert_eq!(masks["train"], vec![true, true, true, false, false]);
    assert_eq!(masks["test"], vec![false, false, false, true, true]);

    let bad_v = json!(["3.5"]);
    let bad = [("train", &bad_v)];
    assert!(mask_from_index_lists(&bad, 5, "partitions").is_err());
}

#[test]
fn glob_match_basics() {
    assert!(glob_match("*.csv", "data.csv"));
    assert!(glob_match("X*.csv", "Xcal.csv"));
    assert!(!glob_match("X*.csv", "Ycal.csv"));
    assert!(glob_match("data?.csv", "data1.csv"));
    assert!(glob_match("f[0-9].csv", "f3.csv"));
    assert!(!glob_match("f[0-9].csv", "fa.csv"));
}

#[test]
fn scoped_globs_keep_the_directory_when_separators_differ() {
    let pattern = r"D:\lot[[]1[]]\spectra\Xc*.csv";
    assert!(glob_match(pattern, "D:/lot[1]/spectra/Xcal.csv"));
    assert!(glob_match("spectra/Xc*.csv", r"spectra\Xcal.csv"));
    assert!(!glob_match(pattern, "D:/lot[2]/spectra/Xcal.csv"));
    assert!(!glob_match(pattern, "D:/lot[1]/meta/Xcal.csv"));
    assert!(!glob_match("*.csv", "test/X.csv"));
    assert!(!glob_match("spectra/*.csv", "spectra/test/X.csv"));
    assert!(!glob_match("spectra?X.csv", "spectra/X.csv"));
    assert!(!glob_match("spectra[!a]X.csv", "spectra/X.csv"));
    assert!(glob_match("spectra/**/*.csv", "spectra/X.csv"));
    assert!(glob_match(r"spectra\**\*.csv", "spectra/a/b/X.csv"));
    assert!(!glob_match(
        "spectra/**/train/*.csv",
        "spectra/a/test/X.csv"
    ));
}

/// The columns of a variation are those of its parent, however their numbers are written.
#[test]
fn a_variation_follows_the_numbers_of_its_parent() {
    let spec = json!({"task_type": "regression", "params": {"delimiter": ";"}, "sources": [
        {"id": "x", "role": "features", "input": "x.csv", "variations": [{"name": "other", "input": "v.csv"}]},
    ]});
    let read = |header: &str| {
        let files = [
            ("x.csv", "1000;1100\n1;2\n3;4\n".to_string()),
            ("v.csv", format!("{header}\n20;10\n40;30\n")),
        ];
        let files = files.map(|(name, text)| InMemorySource {
            name: name.into(),
            payload: SourcePayload::Bytes(text.into_bytes()),
        });
        let spec = DatasetSpec::from_value(&spec).unwrap();
        let read = assemble_in_memory(&spec, &files, &Default::default(), None).unwrap();
        let block = read.blocks.values().next().unwrap();
        block.processings[0][0].1.data.clone()
    };
    for header in ["1100;1000", "1100.0;1000.0", "X1100;X1000"] {
        assert_eq!(read(header), [10., 20., 30., 40.], "{header}");
    }
    // Names of its own are read by position.
    assert_eq!(read("b;a"), [20., 10., 40., 30.]);
}
