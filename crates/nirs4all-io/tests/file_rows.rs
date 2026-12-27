// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The rows of a dataset that is read from files: which bands, targets and metadata go together.

use nirs4all_io::api::{load_rows, Input, LoadLimits};
use nirs4all_io::core::file_rows::FileRows;
use serde_json::{json, Value};

/// Read a configuration whose files, separated by `;`, are in one folder.
fn read(files: &[(&str, &str)], config: Value) -> Result<FileRows, String> {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config;
    let path = |name: &str| json!(dir.path().join(name));
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).unwrap();
        let config = config.as_object_mut().unwrap();
        for value in config.values_mut() {
            match value {
                Value::Array(items) => {
                    items
                        .iter_mut()
                        .filter(|item| *item == name)
                        .for_each(|item| *item = path(name));
                }
                value if value == name => *value = path(name),
                _ => {}
            }
        }
    }
    if config["global_params"].is_null() {
        config["global_params"] = json!({"delimiter": ";"});
    }
    let read = load_rows(
        &Input::Spec(config),
        None,
        Some("d"),
        LoadLimits::default(),
        vec![],
    );
    read.map_err(|error| error.message)
}

fn train_and_test(train: &str, test: &str) -> Result<FileRows, String> {
    let files = [
        ("X.csv", train),
        ("y.csv", "protein\n1.5\n2.5\n"),
        ("Xt.csv", test),
    ];
    read(
        &files,
        json!({"train_x": "X.csv", "train_y": "y.csv", "test_x": "Xt.csv"}),
    )
}

const X: &str = "1000;1010\n0.1;0.2\n0.3;0.4\n";
const Y: &str = "protein\n1.5\n2.5\n";

#[test]
fn a_test_file_is_read_by_the_bands_of_the_training() {
    let read = train_and_test(X, "1010;1020;1000\n5.5;6.5;7.5\n").unwrap();
    assert_eq!(read.matrices, [vec![0.1, 0.2, 0.3, 0.4, 7.5, 5.5]]);
    assert_eq!(read.rows.sources[0].shape, (3, 2));
    assert_eq!(
        read.rows.sources[0].headers,
        Some(vec!["1000".into(), "1010".into()])
    );
    assert!(
        read.warnings.iter().any(|warning| warning.contains("1020")),
        "{:?}",
        read.warnings
    );
    let refused = train_and_test(X, "1000;1020\n5.5;6.5\n").unwrap_err();
    assert!(
        refused.contains("lacks 1 band(s) of the training data: 1010"),
        "{refused}"
    );
}

#[test]
fn the_record_of_files_has_their_partitions_and_no_target_for_new_rows() {
    let read = train_and_test(X, "1000;1010\n5.5;6.5\n").unwrap();
    assert_eq!(read.rows.sources[0].name, None);
    let item = read.rows.record().unwrap().item;
    let data = &item["dataset"]["dataset"];
    assert_eq!(
        (&data["name"], &data["sources"][0]["name"]),
        (&json!("d"), &json!("spectra"))
    );
    assert_eq!(
        data["partitions"]["values"],
        json!(["train", "train", "test"])
    );
    assert_eq!(data["target_mask"]["values"], json!([true, true, false]));
}

#[test]
fn targets_of_two_files_are_paired_by_their_names_or_their_places() {
    let files = |test: &'static str| {
        let files = [
            ("X.csv", X),
            ("y.csv", "fat;protein\n1;10\n2;20\n"),
            ("yt.csv", test),
        ];
        read(
            &files,
            json!({"train_x": "X.csv", "train_y": "y.csv", "test_x": "X.csv", "test_y": "yt.csv"}),
        )
    };
    let targets = |test| json!(files(test).unwrap().rows.targets);
    assert_eq!(
        targets("protein;fat\n30;3\n40;4\n"),
        json!([[1, 2, 3, 4], [10, 20, 30, 40]])
    );
    let other = files("lipids;nitrogen\n3;30\n4;40\n").unwrap();
    assert_eq!(
        json!(other.rows.targets),
        json!([[1, 2, 3, 4], [10, 20, 30, 40]])
    );
    assert!(other
        .warnings
        .iter()
        .any(|warning| warning.contains("They are paired by position")));
    let refused = files("protein;water\n30;3\n40;4\n").unwrap_err();
    assert!(
        refused.contains("has the targets ['protein', 'water'] and the train data has"),
        "{refused}"
    );
    // Beside a decimal number, no number names a class.
    assert_eq!(
        targets("fat;protein\n3;30.5\n4;40\n"),
        json!([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.5, 40.0]])
    );
}

#[test]
fn test_targets_need_training_targets() {
    let files = [("X.csv", X), ("y.csv", Y)];
    let refused = read(
        &files,
        json!({"train_x": "X.csv", "test_x": "X.csv", "test_y": "y.csv"}),
    )
    .unwrap_err();
    assert!(
        refused.contains("The test data has targets and the training data has none"),
        "{refused}"
    );
}

#[test]
fn metadata_columns_of_one_partition_are_empty_in_the_others() {
    let files = [
        ("X.csv", X),
        ("y.csv", Y),
        ("m.csv", "lot;site\n1;a\n2;b\n"),
        ("mt.csv", "lot;oven\n3;x\n4;y\n"),
    ];
    let config = json!({"train_x": "X.csv", "train_y": "y.csv", "train_group": "m.csv", "test_x": "X.csv", "test_y": "y.csv", "test_group": "mt.csv"});
    let rows = read(&files, config).unwrap().rows;
    assert_eq!(
        json!(rows.metadata),
        json!({"lot": [1, 2, 3, 4], "site": ["a", "b", null, null], "oven": [null, null, "x", "y"]})
    );
    // The last partitions can have none. The names stay whole numbers.
    let config = json!({"train_x": "X.csv", "train_y": "y.csv", "train_group": "m.csv", "test_x": "X.csv", "repetition": "lot"});
    let rows = read(&files, config).unwrap().rows;
    assert_eq!(rows.metadata["lot"], json!([1, 2]));
    let item = rows.record().unwrap().item;
    assert_eq!(
        item["dataset"]["origin_ids"],
        json!(["1", "2", "s2 without lot", "s3 without lot"])
    );
}

#[test]
fn text_among_the_spectra_is_refused_without_a_policy_that_reads_it() {
    let load = |policy: &str| {
        let params = json!({"delimiter": ";", "na_policy": policy});
        read(
            &[("X.csv", "id;1000\nS0;0.1\nS1;0.4\n")],
            json!({"train_x": "X.csv", "global_params": params}),
        )
    };
    let refused = load("auto").unwrap_err();
    assert!(
        refused
            .contains("has text among the spectra: column 'id', row 1: 'S0'. Remove this column"),
        "{refused}"
    );
    assert!(load("abort").is_err());
    assert!(load("ignore").unwrap().matrices[0][0].is_nan());
}

#[test]
fn the_policy_abort_refuses_a_text_among_measured_targets() {
    let load = |policy: &str| {
        let params = json!({"delimiter": ";", "na_policy": policy});
        let files = [("X.csv", X), ("y.csv", "protein\n1.5\n<LOD\n")];
        let config = json!({"train_x": "X.csv", "train_y": "y.csv", "global_params": params, "task_type": "regression"});
        read(&files, config).and_then(|read| read.rows.record())
    };
    assert!(load("ignore")
        .unwrap()
        .target_warning
        .unwrap()
        .contains("<LOD"));
    assert!(load("abort").unwrap_err().contains("<LOD"));
}

#[test]
fn a_source_keeps_the_name_that_the_user_gave() {
    let files = [("X.csv", X), ("m.csv", "a;b\n1;2\n3;4\n"), ("y.csv", Y)];
    let named = json!({"sources": [
        {"id": "nir", "role": "features", "input": "X.csv"}, {"id": "markers", "role": "features", "input": "m.csv"},
    ]});
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    let mut spec = named;
    for source in spec["sources"].as_array_mut().unwrap() {
        source["input"] = json!(dir.path().join(source["input"].as_str().unwrap()));
        source["params"] = json!({"delimiter": ";"});
    }
    let rows = load_rows(
        &Input::Spec(spec),
        None,
        None,
        LoadLimits::default(),
        vec![],
    )
    .unwrap()
    .rows;
    let names = rows
        .sources
        .iter()
        .map(|source| source.name.clone())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [Some("nir".to_string()), Some("markers".to_string())]
    );
    let keys = read(
        &files,
        json!({"train_x": ["X.csv", "m.csv"], "train_y": "y.csv"}),
    )
    .unwrap()
    .rows;
    assert!(keys.sources.iter().all(|source| source.name.is_none()));
}

#[test]
fn another_threshold_of_the_outliers_is_refused_and_not_lost() {
    let files = [("X.csv", X), ("y.csv", Y), ("m.csv", "leaf\na\nb\n")];
    let load = |exclude: bool, threshold: f64| {
        let aggregate =
            json!({"by": "leaf", "exclude_outliers": exclude, "outlier_threshold": threshold});
        read(
            &files,
            json!({"train_x": "X.csv", "train_y": "y.csv", "train_m": "m.csv", "aggregate": aggregate}),
        )
    };
    let aggregate = load(true, 0.95).unwrap().rows.aggregate.unwrap();
    let aggregate = aggregate.given().unwrap();
    assert!(aggregate.exclude_outliers && aggregate.column == "leaf");
    assert!(load(false, 0.5).is_ok());
    assert!(load(true, 0.5)
        .unwrap_err()
        .contains("outlier_threshold: 0.5 is not supported"));
}
