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

/// Each source of each partition is read by the bands that the training kept for it.
#[test]
fn the_bands_kept_in_the_training_are_kept_in_the_validation() {
    let table = |names: [&str; 5], lost: Option<usize>, order: [usize; 5]| {
        let line = |cell: &dyn Fn(usize) -> String| order.map(cell).join(";") + "\n";
        let mut text = line(&|band| names[band].to_string());
        for row in 0..6 {
            text += &line(&|band| match (row, lost == Some(band)) {
                (2, true) => String::new(),
                _ => format!("{row}.{band}"),
            });
        }
        text
    };
    let (first, second) = (
        ["1000", "1100", "1200", "1300", "1400"],
        ["2000", "2100", "2200", "2300", "2400"],
    );
    let (as_is, reversed) = ([0, 1, 2, 3, 4], [4, 3, 2, 1, 0]);
    let load = |lost: Option<usize>| {
        let files = [
            ("a.csv", table(first, None, as_is)),
            ("b.csv", table(second, Some(3), as_is)),
            ("av.csv", table(first, None, reversed)),
            ("bv.csv", table(second, lost, as_is)),
        ];
        let files = files.each_ref().map(|(name, text)| (*name, text.as_str()));
        let params = json!({"delimiter": ";", "na_policy": "remove_feature"});
        read(
            &files,
            json!({"train_x": ["a.csv", "b.csv"], "val_x": ["av.csv", "bv.csv"], "global_params": params}),
        )
    };
    let whole = load(None).unwrap();
    // The first validation row of each source is the row 0.0, 0.1 ... in the order of the training.
    assert_eq!(whole.matrices[0][30..35], [0.0, 0.1, 0.2, 0.3, 0.4]);
    assert_eq!(whole.matrices[1][24..28], [0.0, 0.1, 0.2, 0.4]);
    let refused = load(Some(1)).unwrap_err();
    assert!(
        refused.contains("`val_x_1`")
            && refused.contains("training data, because its na_policy removed them: 2100."),
        "{refused}"
    );
}

/// Counts of a detector can have the size of the band names above them.
#[test]
fn counts_near_the_band_names_do_not_hide_the_names() {
    let counts = [
        [903, 1440, 1210, 987, 1398],
        [1105, 921, 1333, 1481, 1002],
        [1290, 1177, 950, 1063, 1415],
    ];
    let table = |names: [&str; 5], order: [usize; 5]| {
        let mut text = order.map(|band| names[band]).join(";") + "\n";
        for row in counts {
            text += &(order.map(|band| row[band].to_string()).join(";") + "\n");
        }
        text
    };
    let bands = ["1000", "1100", "1200", "1300", "1400"];
    let load = |test: String| {
        let files = [("X.csv", table(bands, [0, 1, 2, 3, 4])), ("Xt.csv", test)];
        let files = files.each_ref().map(|(name, text)| (*name, text.as_str()));
        read(&files, json!({"train_x": "X.csv", "test_x": "Xt.csv"}))
    };
    let restored = load(table(bands, [4, 3, 2, 1, 0])).unwrap();
    assert_eq!(restored.rows.sources[0].shape, (6, 5));
    assert_eq!(restored.matrices[0][15..], restored.matrices[0][..15]);
    let shifted = ["1050", "1150", "1250", "1350", "1450"];
    let refused = load(table(shifted, [0, 1, 2, 3, 4])).unwrap_err();
    assert!(
        refused.contains("lacks 5 band(s) of the training data"),
        "{refused}"
    );
}

/// Files without a declared key are paired by their places. Names in other rows are said or refused.
#[test]
fn sample_names_in_other_rows_of_the_targets_are_never_silent() {
    let load = |title: &str, names: [&str; 3]| {
        let targets = names
            .iter()
            .zip(["1.5", "2.5", "3.5"])
            .map(|(name, y)| format!("{name};{y}\n"));
        let targets = format!("{title};protein\n") + &targets.collect::<String>();
        let files = [
            (
                "X.csv",
                "sample_id;1000;1010\ns1;0.1;0.2\ns2;0.3;0.4\ns3;0.5;0.6\n",
            ),
            ("y.csv", targets.as_str()),
        ];
        let params = json!({"delimiter": ";"});
        read(
            &files,
            json!({"train_x": "X.csv", "train_y": "y.csv", "metadata_columns": ["sample_id"], "target_column": "protein", "global_params": params}),
        )
    };
    assert!(load("sample_id", ["s3", "s1", "s2"]).is_err());
    let said = load("code", ["s1", "s3", "s2"]).unwrap().warnings;
    assert!(
        said.iter()
            .any(|text| text.contains("'code'") && text.contains("differ on 2 of 3 rows")),
        "{said:?}"
    );
    for (title, names) in [("code", ["s1", "s2", "s3"]), ("code", ["a", "a", "b"])] {
        let said = load(title, names).unwrap().warnings;
        assert!(
            said.iter().all(|text| !text.contains("differ on")),
            "{said:?}"
        );
    }
}

/// The titles of a table that do not fit its rows are refused with what to change.
#[test]
fn a_file_that_cannot_be_read_says_what_to_change() {
    let refused = |text: &str, params: Value| {
        read(
            &[("X.csv", text)],
            json!({"train_x": "X.csv", "global_params": params}),
        )
        .unwrap_err()
    };
    let extra = refused(
        "1000;1010\na;0.1;0.2\nb;0.3;0.4\n",
        json!({"delimiter": ";"}),
    );
    assert!(
        extra.contains("if each row begins with a name, give this column a title too"),
        "{extra}"
    );
    let comma = refused(
        "1000;1010\n0,15;0,25\n0,35;0,45\n",
        json!({"delimiter": ";", "decimal_separator": "."}),
    );
    assert!(comma.contains("declare decimal_separator: ','"), "{comma}");
}

/// The places of the columns of a matrix without names are no wavelengths.
#[test]
fn counted_columns_have_no_unit() {
    let load = |named: bool| {
        let params = json!({"delimiter": ";", "header_unit": "cm-1", "has_header": named});
        let names = if named { "4000;3990;3980\n" } else { "" };
        let text = format!("{names}0.1;0.2;0.3\n0.4;0.5;0.6\n");
        let read = read(
            &[("X.csv", text.as_str())],
            json!({"train_x": "X.csv", "global_params": params}),
        )
        .unwrap();
        let source = read.rows.sources[0].clone();
        let said = read
            .warnings
            .iter()
            .filter(|text| text.contains("header_unit 'cm-1' has no effect"))
            .count();
        (source.headers.is_some(), source.unit, said)
    };
    assert_eq!(load(false), (false, None, 1));
    assert_eq!(load(true), (true, Some("cm-1".into()), 0));
}
