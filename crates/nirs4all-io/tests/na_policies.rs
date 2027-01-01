// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Every missing-value policy, with results worked out by hand.

use nirs4all_io::core::materialize::AssembledDataset;
use nirs4all_io::core::spec::{normalize_to_spec_dict, DatasetSpec};
use nirs4all_io::materialize::assemble;
use serde_json::{json, Value};

/// Assemble a classic configuration over the given files.
fn load(files: &[(&str, &str)], config: Value) -> Result<AssembledDataset, String> {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    normalize_to_spec_dict(&config)
        .and_then(|spec| DatasetSpec::from_value(&spec))
        .and_then(|spec| assemble(&spec, dir.path()))
        .map_err(|error| error.to_string())
}

/// `f1` misses row 1 and `f2` misses row 2.
const X: &str = "f1;f2;f3\n1;10;100\n;20;200\n3;;300\n4;40;400\n5;50;500\n";

fn features(na: Value) -> Result<(Vec<String>, Vec<f64>), String> {
    load(
        &[("X.csv", X)],
        json!({"train_x": "X.csv", "global_params": {"delimiter": ";", "na": na}}),
    )
    .map(|data| {
        let block = &data.blocks["train"];
        (block.feature_headers[0].clone(), block.x[0].data.clone())
    })
}

#[track_caller]
fn assert_same(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{actual:?}");
    for (a, e) in actual.iter().zip(expected) {
        assert!(a == e || (a.is_nan() && e.is_nan()), "{actual:?}");
    }
}

#[test]
fn abort_names_the_first_missing_cell_and_is_the_default() {
    for na in [
        json!({"policy": "abort"}),
        json!({"policy": "auto"}),
        json!({}),
    ] {
        let error = features(na).unwrap_err();
        assert!(
            error.contains("NA values detected") && error.contains("'f1' (row: 1)"),
            "{error}"
        );
    }
}

#[test]
fn removal_and_ignore_keep_exactly_the_complete_part() {
    let (names, x) = features(json!({"policy": "remove_sample"})).unwrap();
    assert_eq!(names, ["f1", "f2", "f3"]);
    assert_eq!(x, [1., 10., 100., 4., 40., 400., 5., 50., 500.]);

    let (names, x) = features(json!({"policy": "remove_feature"})).unwrap();
    assert_eq!(names, ["f3"]);
    assert_eq!(x, [100., 200., 300., 400., 500.]);

    let nan = f64::NAN;
    let (_, x) = features(json!({"policy": "ignore"})).unwrap();
    assert_same(
        &x,
        &[
            1., 10., 100., nan, 20., 200., 3., nan, 300., 4., 40., 400., 5., 50., 500.,
        ],
    );
}

#[test]
fn a_replacement_uses_the_declared_value_or_a_neighbour_in_the_same_sample() {
    let nan = f64::NAN;
    // (fill, row 1, row 2). Row 1 has no value before its gap.
    for (fill, row1, row2) in [
        (json!({}), [0., 20., 200.], [3., 0., 300.]),
        (
            json!({"method": "value", "fill_value": -1.5}),
            [-1.5, 20., 200.],
            [3., -1.5, 300.],
        ),
        (
            json!({"method": "forward_fill"}),
            [nan, 20., 200.],
            [3., 3., 300.],
        ),
        (
            json!({"method": "backward_fill"}),
            [20., 20., 200.],
            [3., 300., 300.],
        ),
    ] {
        let (_, x) = features(json!({"policy": "replace", "fill": fill})).unwrap();
        assert_same(&x[3..6], &row1);
        assert_same(&x[6..9], &row2);
        assert_eq!(x[..3], [1., 10., 100.]);
    }
}

#[test]
fn complete_data_is_unchanged_by_every_policy() {
    for policy in [
        "auto",
        "abort",
        "remove_sample",
        "remove_feature",
        "replace",
        "ignore",
    ] {
        let data = load(
            &[("X.csv", "a;b\n1.5;2\n3;4.25\n")],
            json!({"train_x": "X.csv", "global_params": {"delimiter": ";", "na": {"policy": policy}}}),
        )
        .unwrap();
        assert_eq!(data.blocks["train"].x[0].data, [1.5, 2., 3., 4.25]);
        assert!(data.audits.is_empty(), "{policy}: {:?}", data.audits);
    }
}

/// The gaps are counted before the policy changes the table.
#[test]
fn missing_cells_are_counted_under_every_policy() {
    for (policy, removed) in [
        ("remove_sample", Some(2)),
        ("remove_feature", None),
        ("replace", None),
        ("ignore", None),
    ] {
        let data = load(
            &[("X.csv", X)],
            json!({"train_x": "X.csv", "global_params": {"delimiter": ";", "na": {"policy": policy}}}),
        )
        .unwrap();
        let report = &data.audits[0]["na"];
        for count in ["na_count", "na_samples", "na_features"] {
            assert_eq!(report[count], json!(2), "{policy}, {count}");
        }
        let rows = data
            .audits
            .iter()
            .find_map(|audit| audit["removed"].as_i64());
        assert_eq!(rows, removed, "{policy}");
    }
}

/// Only the test file has a gap: the training rows never change.
#[test]
fn a_gap_in_the_test_file_does_not_touch_the_training_data() {
    let test = |policy: &str| {
        load(
            &[
                ("Xtrain.csv", "a;b\n1;2\n3;4\n"),
                ("Ytrain.csv", "y\n1.5\n2.5\n"),
                ("Xtest.csv", "a;b\n5;\n7;8\n"),
                ("Ytest.csv", "y\n3.5\n4.5\n"),
            ],
            json!({"train_x": "Xtrain.csv", "train_y": "Ytrain.csv",
                   "test_x": "Xtest.csv", "test_y": "Ytest.csv",
                   "global_params": {"delimiter": ";", "na": {"policy": policy}}}),
        )
        .map(|data| {
            let values = |partition: &str| {
                let block = &data.blocks[partition];
                let y = block.y.as_ref().unwrap().data.clone();
                (block.x[0].data.clone(), y)
            };
            assert_eq!(values("train"), (vec![1., 2., 3., 4.], vec![1.5, 2.5]));
            values("test")
        })
    };
    for policy in ["auto", "abort"] {
        let error = test(policy).unwrap_err();
        assert!(error.contains("'b' (row: 0)"), "{policy}: {error}");
    }
    assert_eq!(test("remove_sample").unwrap(), (vec![7., 8.], vec![4.5]));
    let filled = (vec![5., 0., 7., 8.], vec![3.5, 4.5]);
    assert_eq!(test("replace").unwrap(), filled);
    let (x, y) = test("ignore").unwrap();
    assert_same(&x, &[5., f64::NAN, 7., 8.]);
    assert_eq!(y, [3.5, 4.5]);
}

#[test]
fn an_unknown_policy_is_refused() {
    for policy in ["unknown_policy", "remove", "drop", "keep", "fill_mean"] {
        let error = features(json!({ "policy": policy })).unwrap_err();
        assert!(
            error.contains("policy") && error.contains(policy),
            "{error}"
        );
    }
}

/// Two feature files, the targets and the metadata each miss another row.
#[test]
fn a_sample_missing_anywhere_is_removed_everywhere() {
    let data = load(
        &[
            ("X1.csv", "a;b\n0;1\n;3\n4;5\n6;7\n8;9\n10;11\n"),
            ("X2.csv", "c\n100\n101\nNA\n103\n104\n105\n"),
            ("Y.csv", "y\n0.1\n1.1\n2.1\nNA\n4.1\n5.1\n"),
            ("M.csv", "id\ns0\ns1\ns2\ns3\nNA\ns5\n"),
        ],
        json!({"train_x": ["X1.csv", "X2.csv"], "train_y": "Y.csv", "train_group": "M.csv",
               "global_params": {"delimiter": ";", "na": {"policy": "remove_sample"}}}),
    )
    .unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.n_samples, 2);
    assert_eq!(block.x[0].data, [0., 1., 10., 11.]);
    assert_eq!(block.x[1].data, [100., 105.]);
    assert_eq!(block.y.as_ref().unwrap().data, [0.1, 5.1]);
    let ids = &block.metadata.as_ref().unwrap().columns[0].values;
    assert_eq!(format!("{ids:?}"), r#"[Str("s0"), Str("s5")]"#);
}

#[test]
fn a_removal_never_hides_files_of_different_lengths() {
    let error = load(
        &[("X.csv", "a\n1\nNA\n3\n"), ("Y.csv", "y\n0.1\n1.1\n")],
        json!({"train_x": "X.csv", "train_y": "Y.csv",
               "global_params": {"delimiter": ";", "na": {"policy": "remove_sample"}}}),
    )
    .unwrap_err();
    assert!(error.contains("row"), "{error}");
}

/// A target is kept as missing unless the policy removes or refuses it.
#[test]
fn a_missing_target_is_never_filled_or_encoded_as_a_class() {
    let files = [
        ("X.csv", "a;b\n0;1\n2;3\n4;5\n6;7\n"),
        ("Y.csv", "y\n0.1\nNA\n2.1\n3.1\n"),
        ("C.csv", "class\nwheat\nNA\nbarley\nwheat\n"),
    ];
    let targets = |file: &str, policy: &str| {
        load(
            &files,
            json!({"train_x": "X.csv", "train_y": file,
                   "global_params": {"delimiter": ";", "na": {"policy": policy}}}),
        )
        .map(|data| {
            let block = &data.blocks["train"];
            let classes = block.y_categorical.values().next().cloned();
            (block.y.as_ref().unwrap().data.clone(), classes)
        })
    };
    for policy in ["auto", "ignore", "replace", "remove_feature"] {
        assert_same(
            &targets("Y.csv", policy).unwrap().0,
            &[0.1, f64::NAN, 2.1, 3.1],
        );
        // Classes are coded by first appearance.
        let (y, classes) = targets("C.csv", policy).unwrap();
        assert_same(&y, &[0., f64::NAN, 1., 0.]);
        assert_eq!(classes.unwrap()["categories"], json!(["wheat", "barley"]));
    }
    assert_eq!(
        targets("Y.csv", "remove_sample").unwrap().0,
        [0.1, 2.1, 3.1]
    );
    assert_eq!(targets("C.csv", "remove_sample").unwrap().0, [0., 1., 0.]);
    for file in ["Y.csv", "C.csv"] {
        assert!(targets(file, "abort").unwrap_err().contains("NA values"));
    }
}

/// The policy of the target source alone decides: the spectra of the other rows stay.
#[test]
fn a_policy_of_the_target_source_removes_its_samples_in_each_partition() {
    for partition in ["train", "test"] {
        for (targets, removed) in [
            // An empty line of a file with one column is a sample.
            ("y\n10\n\n30\n40\n", vec![10., 30., 40.]),
            // Classes are coded by first appearance.
            ("y\na\nNA\nb\na\n", vec![0., 1., 0.]),
            (
                "y;z\n10;100\n20;NA\n30;300\n40;400\n",
                vec![10., 100., 30., 300., 40., 400.],
            ),
        ] {
            let read = |policy: &str| {
                load(
                    &[("X.csv", "w\n1\n2\n3\n4\n"), ("Y.csv", targets)],
                    json!({"sources": [
                        {"id": "x", "role": "features", "input": "X.csv", "partition": partition},
                        {"id": "y", "role": "targets", "input": "Y.csv", "partition": partition,
                         "params": {"na": {"policy": policy}}}
                    ]}),
                )
                .unwrap()
            };
            let data = read("remove_sample");
            let block = &data.blocks[partition];
            assert_eq!(block.n_samples, 3, "{partition}/{targets}");
            assert_eq!(block.x[0].data, [1., 3., 4.], "{partition}/{targets}");
            assert_eq!(block.y.as_ref().unwrap().data, removed, "{partition}");

            let data = read("auto");
            let block = &data.blocks[partition];
            assert_eq!(block.x[0].data, [1., 2., 3., 4.], "{partition}/{targets}");
            assert_eq!(block.y.as_ref().unwrap().n_rows, 4, "{partition}/{targets}");
            assert!(data.warnings.is_empty(), "{:?}", data.warnings);
        }
    }
}

/// Row 1 of `b` holds a detection-limit note instead of a number.
const NOTE: &str = "a;b\n1;2\n3;<LOD\n5;6\n";

fn note(params: Value) -> Result<Vec<f64>, String> {
    let mut params = params;
    params["delimiter"] = json!(";");
    load(
        &[("X.csv", NOTE)],
        json!({"train_x": "X.csv", "global_params": params}),
    )
    .map(|data| data.blocks["train"].x[0].data.clone())
}

#[test]
fn a_declared_marker_follows_the_policy() {
    let with = |policy: &str| note(json!({"na": policy, "na_values": ["<LOD"]}));
    assert!(with("auto").unwrap_err().contains("'b' (row: 1)"));
    assert_eq!(with("remove_sample").unwrap(), [1., 2., 5., 6.]);
    assert_eq!(with("remove_feature").unwrap(), [1., 3., 5.]);
    assert_same(&with("ignore").unwrap(), &[1., 2., 3., f64::NAN, 5., 6.]);
}

#[test]
fn a_declared_number_marks_every_cell_of_equal_value() {
    let y = |markers: Value| {
        load(
            &[
                ("X.csv", "a\n1\n2\n3\n4\n"),
                ("Y.csv", "y\n1.5\n-999\n-999.0\n4\n"),
            ],
            json!({"train_x": "X.csv", "train_y": "Y.csv", "global_params":
                {"delimiter": ";", "na": "ignore", "na_values": markers}}),
        )
        .map(|data| data.blocks["train"].y.as_ref().unwrap().data.clone())
    };
    let nan = f64::NAN;
    assert_same(&y(json!(-999)).unwrap(), &[1.5, nan, nan, 4.]);
    assert_same(&y(json!(["-999", 4])).unwrap(), &[1.5, nan, nan, nan]);
    assert!(y(json!({"y": -999}))
        .unwrap_err()
        .contains("params.na_values"));
}

#[test]
fn the_built_in_words_can_be_kept_as_text() {
    // `NA` is a class here; the empty cell stays missing.
    let y = |keep: bool| {
        let data = load(
            &[("X.csv", "a\n1\n2\n3\n"), ("Y.csv", "y;z\nNA;1\nK;2\n;3\n")],
            json!({"train_x": "X.csv", "train_y": "Y.csv", "global_params":
                {"delimiter": ";", "na": "ignore", "keep_default_na": keep}}),
        )
        .unwrap();
        data.blocks["train"].y.as_ref().unwrap().data.clone()
    };
    let nan = f64::NAN;
    assert_same(&y(true), &[nan, 1., 0., 2., nan, 3.]);
    assert_same(&y(false), &[0., 1., 1., 2., nan, 3.]);
}

#[test]
fn text_classes_do_not_depend_on_the_sdk_option_categorical_mode() {
    // `preserve` in this SDK option means: keep the text. It must not blank it.
    let data = load(
        &[("X.csv", "a\n1\n2\n3\n"), ("Y.csv", "y\nred\nblue\nred\n")],
        json!({"train_x": "X.csv", "train_y": "Y.csv", "global_params":
            {"delimiter": ";", "categorical_mode": "preserve"}}),
    )
    .unwrap();
    let y = data.blocks["train"].y.as_ref().unwrap();
    assert_same(&y.data, &[0., 1., 0.]);
}

/// Only the user knows that `none` and `Na` are the classes of a target without another text.
#[test]
fn classes_named_like_missing_words_need_keep_default_na() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("x.csv"),
        "a;b;y\n1;2;none\n2;3;Na\n3;5;none\n4;4;Na\n",
    )
    .unwrap();
    let read = |keep: bool| {
        let config = json!({"params": {"delimiter": ";", "keep_default_na": keep}, "sources": [
            {"id": "x", "role": "mixed", "input": "x.csv", "columns": [
                {"role": "targets", "select": ["y"]}, {"role": "features", "select": "rest"}]}]});
        let request = json!({"input": config, "base_dir": dir.path()});
        nirs4all_io::read_dataset::read_dataset(serde_json::from_value(request).unwrap())
    };
    assert!(read(true).is_err());
    let item = read(false).unwrap().item;
    let y = &item["dataset"]["dataset"]["y"]["values"];
    assert_eq!(y, &json!(["none", "Na", "none", "Na"]));
}
