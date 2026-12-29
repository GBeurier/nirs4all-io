// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The dataset of a run from files, a folder, a configuration or arrays, by one request.
use std::path::Path;

use nirs4all_io::api::LoadLimits;
use nirs4all_io::core::dataset_item::DatasetItem;
use nirs4all_io::read_dataset::{describe, read_dataset, read_rows, DatasetRequest};
use serde_json::{json, Map, Value};

fn read(request: Value) -> Result<DatasetItem, String> {
    let request: DatasetRequest = serde_json::from_value(request).unwrap();
    read_dataset(request).map_err(|error| error.message)
}

fn data(item: &DatasetItem) -> &Value {
    &item.item["dataset"]["dataset"]
}

fn write(dir: &Path, files: &[(&str, &str)]) {
    for (name, text) in files {
        std::fs::write(dir.join(name), text).unwrap();
    }
}

const FILES: [(&str, &str); 4] = [
    ("Xcal.csv", "1000;1010\n0.1;0.2\n0.3;0.4\n0.5;0.6\n"),
    ("Ycal.csv", "protein\n1.5\n2.5\n3.5\n"),
    ("Xval.csv", "1000;1010\n0.7;0.8\n"),
    ("Yval.csv", "protein\n4.5\n"),
];

#[test]
fn a_folder_its_configuration_and_its_file_give_the_same_dataset() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &FILES);
    let config = json!({
        "train_x": "Xcal.csv", "train_y": "Ycal.csv", "test_x": "Xval.csv", "test_y": "Yval.csv",
        "global_params": {"delimiter": ";"},
    });
    write(
        dir.path(),
        &[
            ("corn.json", &config.to_string()),
            (
                "corn.yaml",
                "train_x: Xcal.csv\ntrain_y: Ycal.csv\ntest_x: Xval.csv\ntest_y: Yval.csv\nglobal_params: {delimiter: ';'}\n",
            ),
        ],
    );
    let rows = json!({"name": "corn"});
    let given = |input: Value| read(json!({"input": input, "rows": rows})).unwrap();
    let written = read(json!({"input": config, "base_dir": dir.path(), "rows": rows})).unwrap();
    let made = data(&written);
    assert_eq!(
        made["sources"][0]["array"]["values"],
        json!([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
    );
    assert_eq!(made["y"]["values"], json!([1.5, 2.5, 3.5, 4.5]));
    assert_eq!(
        made["partitions"]["values"],
        json!(["train", "train", "train", "test"])
    );
    for file in ["corn.json", "corn.yaml"] {
        assert_eq!(data(&given(json!(dir.path().join(file)))), made, "{file}");
    }
    let folder = tempfile::tempdir().unwrap();
    write(folder.path(), &FILES);
    let folder = given(json!(folder.path()));
    assert_eq!(data(&folder)["y"], made["y"]);
    // A file names its dataset.
    let named = read(json!({"input": dir.path().join("corn.yaml")})).unwrap();
    assert_eq!(data(&named)["name"], "corn");
}

#[test]
fn one_table_has_the_column_of_its_target() {
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        &[(
            "wheat.csv",
            "1100,1102,protein\n0.1,0.2,9.5\n0.3,0.4,10.5\n",
        )],
    );
    let request = json!({
        "input": dir.path().join("wheat.csv"), "target": "protein",
        "rows": {"task_type": "regression", "groups": ["a", "b"], "sample_ids": ["p", "q"]},
    });
    let made = read(request).unwrap();
    let made = data(&made);
    assert_eq!(made["name"], "wheat");
    assert_eq!(made["y"]["values"], json!([9.5, 10.5]));
    assert_eq!(made["target_names"], json!(["protein"]));
    assert_eq!(made["sources"][0]["array"]["shape"], json!([2, 2]));
    assert_eq!(made["sample_ids"], json!(["p", "q"]));
    assert_eq!(made["groups"]["values"], json!(["a", "b"]));
}

#[test]
fn the_targets_of_a_file_keep_the_names_of_their_columns() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &[("X.csv", "1000;1010\n0.1;0.2\n0.3;0.4\n")]);
    for (header, expected) in [
        ("protein;moisture\n", json!(["protein", "moisture"])),
        ("protein;protein\n", json!(["protein", "protein.1"])),
        ("", json!(["y0", "y1"])),
        ("protein;\n", json!(["protein", "Unnamed: 1"])),
    ] {
        write(
            dir.path(),
            &[("Y.csv", &format!("{header}1.5;2.5\n3.5;4.5\n"))],
        );
        let mut config = json!({"train_x": "X.csv", "train_y": "Y.csv"});
        if header.is_empty() {
            config["train_y_params"] = json!({"has_header": false});
        }
        let made = read(json!({"input": config, "base_dir": dir.path()})).unwrap();
        assert_eq!(data(&made)["target_names"], expected);
    }
}

/// A recipe asks for a source by the name that the list gives.
#[test]
fn a_list_of_sources_or_variations_gives_their_names() {
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        &[
            ("nir.csv", "1000;1010\n0.1;0.2\n0.3;0.4\n"),
            ("nir_new.csv", "1000;1010\n0.5;0.6\n"),
            ("mir.csv", "500\n1\n2\n"),
            ("mir_new.csv", "500\n3\n"),
            ("y.csv", "protein\n7\n8\n"),
            ("m.csv", "site\nA\nB\n"),
        ],
    );
    let list = json!([
        {"name": "NIR", "train_x": "nir.csv", "test_x": "nir_new.csv"},
        {"name": "MIR", "files": ["mir.csv", {"path": "mir_new.csv", "partition": "test"}]},
    ]);
    for (config, name, sources) in [
        (
            json!({"sources": list}),
            "multisource_NIR",
            vec!["NIR", "MIR"],
        ),
        (
            json!({"sources": list, "name": "corn"}),
            "corn",
            vec!["NIR", "MIR"],
        ),
        (
            json!({"variations": list, "variation_mode": "concat"}),
            "variations_NIR",
            vec!["NIR", "MIR"],
        ),
        (
            json!({"variations": list, "variation_mode": "select", "variation_select": "MIR"}),
            "variations_NIR",
            vec!["MIR"],
        ),
    ] {
        let made = read(json!({"input": config, "base_dir": dir.path()})).unwrap();
        let made = data(&made);
        assert_eq!(made["name"], name);
        let read = made["sources"].as_array().unwrap().iter();
        let read = read.map(|source| (&source["name"], &source["array"]["values"]));
        let values = |name: &str| match name {
            "NIR" => json!([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
            _ => json!([[1.0], [2.0], [3.0]]),
        };
        let expected = sources.iter().map(|name| (json!(name), values(name)));
        let expected = expected.collect::<Vec<_>>();
        assert_eq!(
            read.map(|(name, x)| (name.clone(), x.clone()))
                .collect::<Vec<_>>(),
            expected
        );
    }
    // The shared targets and metadata are the paths of their files alone.
    let bare = json!({"sources": [{"name": "NIR", "train_x": "nir.csv"}], "targets": "y.csv", "metadata": "m.csv"});
    let made = read(json!({"input": bare, "base_dir": dir.path()})).unwrap();
    assert_eq!(data(&made)["y"]["values"], json!([7.0, 8.0]));
    assert_eq!(data(&made)["metadata"], json!({"site": ["A", "B"]}));
}

#[test]
fn keys_without_effect_and_half_a_validation_are_said() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &FILES);
    let config = json!({"train_x": "Xcal.csv", "train_y": "Ycal.csv", "colour": "red", "_note": 1});
    let read_config = |config: Value| read(json!({"input": config, "base_dir": dir.path()}));
    let made = read_config(config.clone()).unwrap();
    assert!(made.warnings[0].contains("'colour'") && !made.warnings[0].contains("_note"));
    let mut half = config;
    half["val_x"] = json!("Xval.csv");
    let refused = read_config(half).unwrap_err();
    assert!(refused.contains("both val_x and val_y"), "{refused}");
}

#[test]
fn arrays_without_a_name_get_one() {
    let name = |rows: Value| {
        let made = read(json!({"matrices": [[[1, 2]]], "rows": rows})).unwrap();
        data(&made)["name"].clone()
    };
    assert_eq!(name(json!({})), "array_dataset");
    for blank in [json!(""), json!(" "), json!(null)] {
        assert_eq!(name(json!({"name": blank})), "array_dataset");
    }
    assert_eq!(name(json!({"name": "corn"})), "corn");
}

#[test]
fn a_request_has_files_or_arrays() {
    for (request, expected) in [
        (json!({}), "needs `input`"),
        (
            json!({"input": "missing.yaml"}),
            "there is no file `missing.yaml`",
        ),
        (json!({"input": "none.csv"}), "there is no file `none.csv`"),
        (
            json!({"input": {"task_type": "regression"}}),
            "names no data: declare for example 'train_x'",
        ),
        (
            json!({"input": {"train_x": "x.csv", "fit_influence": "auto"}}),
            "use `repetitions`",
        ),
        (
            json!({"input": {"schema_version": 2, "sources": [{"id": "x", "role": "features", "input": "x.csv"}]}}),
            "schema_version 2 is not supported",
        ),
        (
            json!({"input": 3}),
            "is a path, a list of paths or a configuration",
        ),
        (
            json!({"input": "none.csv", "matrices": [[[1]]]}),
            "write `input` or `matrices`",
        ),
        (
            json!({"target": "y", "matrices": [[[1]]]}),
            "`rows.targets`",
        ),
        (
            json!({"input": {"train_x": "a.csv"}, "target": "y"}),
            "`target_column`",
        ),
    ] {
        let found = read(request).unwrap_err();
        assert!(found.contains(expected), "{found}");
    }
}

/// A folder `Corn 2024` with files, and configurations in `conf`.
fn corn(files: &[(&str, &str)]) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("Corn 2024");
    std::fs::create_dir_all(folder.join("conf")).unwrap();
    write(&folder, &FILES);
    write(&folder, files);
    (dir, folder)
}

#[test]
fn a_dataset_has_a_name_from_its_configuration_its_folder_or_its_first_file() {
    let own = r#"{"train_x": "../Xcal.csv"}"#;
    let scanned = r#"{"folder": "../../Corn 2024"}"#;
    let (_dir, folder) = corn(&[("conf/own.json", own), ("conf/scanned.json", scanned)]);
    let name = |request: Value| data(&read(request).unwrap())["name"].clone();
    let named = |config: Value| name(json!({"input": config, "base_dir": folder}));
    assert_eq!(named(json!({"train_x": "Xcal.csv"})), "Corn 2024_Xcal");
    assert_eq!(
        named(json!({"train_x": "conf/../Xcal.csv"})),
        "Corn 2024_Xcal"
    );
    let other = json!({"train_x": "Xcal.csv", "dataset_name": "Wheat"});
    assert_eq!(named(other.clone()), "Wheat");
    let request = json!({"input": other, "base_dir": folder, "rows": {"name": "rye"}});
    assert_eq!(name(request), "rye");
    assert_eq!(named(json!({"folder": folder})), "corn_2024");
    assert_eq!(name(json!({"input": folder})), "corn_2024");
    let files = json!([folder.join("Xcal.csv"), folder.join("Ycal.csv")]);
    assert_eq!(name(json!({"input": files})), "Corn 2024_Xcal");
    assert_eq!(name(json!({"input": folder.join("Xcal.csv")})), "Xcal");
    for file in ["own", "scanned"] {
        let path = folder.join(format!("conf/{file}.json"));
        assert_eq!(name(json!({"input": path})), file);
    }
}

#[test]
fn a_description_finds_its_files_from_any_folder_and_reads_none() {
    let (_dir, folder) = corn(&[]);
    // The tests run in the folder of the crate.
    let here = std::env::current_dir().unwrap();
    let up = "../".repeat(here.components().count() - 1);
    let relative = Path::new(&up).join(folder.strip_prefix("/").unwrap_or(&folder));
    for (input, base) in [
        (
            json!({"train_x": "Xcal.csv", "train_y": "Ycal.csv", "aggregate": false}),
            Some(&relative),
        ),
        (json!({"folder": "."}), Some(&relative)),
        (json!(relative), None),
    ] {
        let request = json!({"input": input, "base_dir": base, "rows": {"name": "corn"}});
        let request: DatasetRequest = serde_json::from_value(request).unwrap();
        let (described, _) = describe(request.clone(), &[]).unwrap();
        let spec = described.input.clone().unwrap();
        let file = spec["sources"][0]["input"].as_str().unwrap();
        assert!(Path::new(file).is_absolute(), "{file}");
        let (again, warnings) = describe(described.clone(), &[]).unwrap();
        assert_eq!(
            (again.input, again.rows),
            (described.input.clone(), described.rows.clone())
        );
        assert!(warnings.is_empty(), "{warnings:?}");
        let rows = |request| read_rows(request, vec![], LoadLimits::default()).unwrap();
        assert_eq!(rows(described), rows(request));
    }
    let none = json!({"input": {"train_x": "none.csv"}, "base_dir": folder});
    assert!(describe(serde_json::from_value(none).unwrap(), &[]).is_ok());
}

#[test]
fn a_pattern_finds_its_files_in_a_folder_with_brackets() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("lot[1]");
    std::fs::create_dir(&folder).unwrap();
    write(&folder, &FILES);
    let made = read(json!({"input": {"train_x": "Xc*.csv"}, "base_dir": folder})).unwrap();
    assert_eq!(data(&made)["sources"][0]["array"]["shape"], json!([3, 2]));
}

const SCANS: [(&str, &str); 4] = [
    ("X.csv", "1000;1010\n0.1;0.2\n0.3;0.4\n0.5;0.6\n0.7;0.8\n"),
    ("Y.csv", "protein\n1.5\n2.5\n3.5\n4.5\n"),
    ("C.csv", "kind\noat\noat\nrye\nrye\n"),
    ("M.csv", "sample;lot\na;p\na;p\nb;q\nb;q\n"),
];

/// The repetition of a run and its aggregate as column, method and exclusion of outliers.
fn settings(config: Value, rows: Value) -> Result<(DatasetItem, Value), String> {
    let (_dir, folder) = corn(&SCANS);
    let mut whole =
        json!({"train_x": "X.csv", "train_y": "Y.csv", "train_group": "M.csv", "delimiter": ";"});
    let config = config.as_object().unwrap().clone();
    whole.as_object_mut().unwrap().extend(config);
    let made = read(json!({"input": whole, "base_dir": folder, "rows": rows}))?;
    let how = &made.item["aggregate"];
    let how = json!([
        made.item["repetition"],
        how["column"],
        how["method"],
        how["exclude_outliers"]
    ]);
    Ok((made, how))
}

/// The same for the same rows from arrays.
fn of_arrays(settings: Map<String, Value>) -> Result<(DatasetItem, Value), String> {
    let mut rows = json!({
        "targets": [[1.5, 2.5, 3.5, 4.5]], "metadata": {"sample": ["a", "a", "b", "b"], "lot": ["p", "p", "q", "q"]},
    });
    rows.as_object_mut().unwrap().extend(settings);
    let made = read(
        json!({"matrices": [[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]], "rows": rows}),
    )?;
    let how = &made.item["aggregate"];
    let how = json!([
        made.item["repetition"],
        how["column"],
        how["method"],
        how["exclude_outliers"]
    ]);
    Ok((made, how))
}

/// YAML 1.2 reads `no` and `off` as texts.
#[test]
fn a_word_switches_a_setting_on_or_off() {
    for (word, on) in [
        ("no", false),
        ("Off", false),
        ("false", false),
        ("yes", true),
        ("ON", true),
    ] {
        for config in [
            json!({"aggregate": "sample", "aggregate_exclude_outliers": word}),
            json!({"aggregate": {"by": "sample", "exclude_outliers": word}}),
        ] {
            let (_, how) = settings(config.clone(), json!({})).unwrap();
            assert_eq!(how[3].as_bool().unwrap_or(false), on, "{config}");
        }
    }
    let config = json!({"aggregate": "sample", "aggregate_exclude_outliers": "never"});
    let error = settings(config, json!({})).unwrap_err();
    assert!(error.contains("is true or false, got 'never'"), "{error}");
}

/// The column of the independent units has the same name as beside arrays.
#[test]
fn a_configuration_names_its_independent_units() {
    let config = json!({"independent_unit_ids": "sample"});
    let (made, _) = settings(config, json!({})).unwrap();
    let units = &made.item["dataset"]["dataset"]["independent_unit_ids"];
    assert_eq!(*units, json!(["a", "a", "b", "b"]));
    assert!(
        made.warnings.iter().all(|told| !told.contains("no effect")),
        "{:?}",
        made.warnings
    );
}

/// Whether the rows of a request can have these settings of a configuration.
fn short_names(config: &Value) -> bool {
    let by = &config["aggregate"]["by"];
    let mut keys = config.as_object().unwrap().keys();
    by.is_null() && keys.all(|key| key == "repetition" || key == "aggregate")
}

#[test]
fn an_aggregate_alone_keeps_its_rows_together_with_a_warning() {
    let read = |given: Value| {
        let (files, _) = settings(json!({}), given.clone()).unwrap();
        let (arrays, _) = of_arrays(given.as_object().unwrap().clone()).unwrap();
        for part in ["repetition", "aggregate"] {
            assert_eq!(files.item[part], arrays.item[part], "{given}");
        }
        assert_eq!(
            files.item["dataset"]["origin_ids"],
            arrays.item["dataset"]["origin_ids"]
        );
        assert_eq!(files.warnings, arrays.warnings);
        (files.item["dataset"]["origin_ids"].clone(), files.warnings)
    };
    let (origins, warnings) = read(json!({"aggregate": "lot"}));
    assert_eq!(origins, json!(["p", "p", "q", "q"]));
    let [warning] = &warnings[..] else {
        panic!("{warnings:?}")
    };
    for part in [
        "`aggregate` names the column 'lot'",
        "the folds keep the rows",
        "write `repetition` as false",
    ] {
        assert!(warning.contains(part), "{warning}");
    }
    let alone = json!(["s0", "s1", "s2", "s3"]);
    for (settings, expected) in [
        (json!({"aggregate": "lot", "repetition": "lot"}), &origins),
        (json!({"aggregate": "lot", "repetition": false}), &alone),
        (json!({"aggregate": false, "repetition": "lot"}), &origins),
        (json!({"repetition": "lot"}), &origins),
        (json!({"repetition": false}), &alone),
    ] {
        assert_eq!(
            read(settings.clone()),
            (expected.clone(), vec![]),
            "{settings}"
        );
    }
    for target in [json!(true), json!("y"), json!({"column": "y"})] {
        let settings = json!({"aggregate": target}).as_object().unwrap().clone();
        let refused = of_arrays(settings).unwrap_err();
        assert!(
            refused.contains("the target does not name the samples"),
            "{refused}"
        );
    }
}

#[test]
fn a_request_replaces_the_settings_of_a_configuration_one_by_one() {
    let none = json!([null, null, null, null]);
    for (config, rows, expected) in [
        (json!({}), json!({}), none.clone()),
        (
            json!({"repetition": "sample"}),
            json!({}),
            json!(["sample", "sample", "mean", false]),
        ),
        (
            json!({"repeat_by": "sample"}),
            json!({}),
            json!(["sample", "sample", "mean", false]),
        ),
        (
            json!({"aggregate": "sample"}),
            json!({}),
            json!(["sample", "sample", "mean", false]),
        ),
        (
            json!({"aggregate_by": "lot"}),
            json!({}),
            json!(["lot", "lot", "mean", false]),
        ),
        (json!({"aggregate": false}), json!({}), none.clone()),
        (
            json!({"aggregate_method": "median"}),
            json!({}),
            none.clone(),
        ),
        // A false says that there is none, whatever the other one is.
        (
            json!({"aggregate": false, "repetition": "sample"}),
            json!({}),
            json!(["sample", null, null, null]),
        ),
        (
            json!({"aggregate": "lot", "repetition": false}),
            json!({}),
            json!([null, "lot", "mean", false]),
        ),
        (
            json!({"repetition": "sample"}),
            json!({"aggregate": false}),
            json!(["sample", null, null, null]),
        ),
        (
            json!({"repetition": "sample"}),
            json!({"aggregate": "lot"}),
            json!(["sample", "lot", "mean", false]),
        ),
        (
            json!({"aggregate": "lot"}),
            json!({"repetition": "sample"}),
            json!(["sample", "lot", "mean", false]),
        ),
        (
            json!({"aggregate": "lot"}),
            json!({"aggregate": "sample"}),
            json!(["sample", "sample", "mean", false]),
        ),
        (
            json!({"aggregate": "sample", "aggregate_exclude_outliers": true}),
            json!({"aggregate": {"exclude_outliers": false}}),
            json!(["sample", "sample", "mean", false]),
        ),
        (
            json!({"aggregate_method": "mean"}),
            json!({"repetition": "lot", "aggregate": {"method": "median"}}),
            json!(["lot", "lot", "median", false]),
        ),
        (
            json!({"aggregate": {"by": "sample", "method": "median", "exclude_outliers": true}}),
            json!({"aggregate": {"column": "lot"}}),
            json!(["lot", "lot", "median", true]),
        ),
        (
            json!({"aggregate": {"method": "vote"}}),
            json!({}),
            none.clone(),
        ),
    ] {
        let (_, found) = settings(config.clone(), rows.clone()).unwrap();
        assert_eq!(found, expected, "{config} {rows}");
        // The same settings beside arrays, where a request has all of them.
        if config == json!({}) || rows == json!({}) && short_names(&config) {
            let mut settings = config.as_object().unwrap().clone();
            settings.extend(rows.as_object().unwrap().clone());
            assert_eq!(
                of_arrays(settings.clone()).unwrap().1,
                expected,
                "{settings:?}"
            );
        }
    }
    // Classes vote, unless the user names another method.
    let classes =
        json!({"train_y": "C.csv", "aggregate": "sample", "task_type": "binary_classification"});
    let (made, how) = settings(classes.clone(), json!({})).unwrap();
    assert_eq!(
        (&how[2], &data(&made)["task_type"]),
        (&json!("vote"), &json!("classification"))
    );
    let (made, _) = settings(
        json!({"task_type": "multiclass"}),
        json!({"task_type": "regression"}),
    )
    .unwrap();
    assert_eq!(data(&made)["task_type"], "regression");
    let outliers =
        json!({"aggregate": {"by": "lot", "exclude_outliers": true, "outlier_threshold": 0.5}});
    for (config, rows, expected) in [
        (
            json!({"aggregate": true}),
            json!({}),
            "the target does not name the samples",
        ),
        (
            json!({"aggregate": {"by": "y"}}),
            json!({}),
            "the target does not name the samples",
        ),
        (
            outliers,
            json!({}),
            "outlier_threshold: 0.5 is not supported",
        ),
        (
            json!({"aggregate": "lot"}),
            json!({"aggregate": {"method": "avg"}}),
            "aggregate.method",
        ),
        (
            json!({"aggregate": "smaple"}),
            json!({}),
            "no metadata column `smaple`. Its columns: sample, lot",
        ),
    ] {
        let refused = settings(config, rows).unwrap_err();
        assert!(refused.contains(expected), "{refused}");
    }
}

#[test]
fn the_declared_samples_stay_together_beside_another_aggregation() {
    let (_dir, folder) = corn(&SCANS);
    let source = |file: &str, role: &str| json!({"id": role, "role": role, "input": file, "partition": "train", "params": {"delimiter": ";"}});
    let files = [
        source("X.csv", "features"),
        source("Y.csv", "targets"),
        source("M.csv", "metadata"),
    ];
    let index = json!({"by": "id", "key": "sample"});
    let spec = json!({"sources": files, "sample_index": index, "aggregate": {"by": "lot"}});
    let made = read(json!({"input": spec, "base_dir": folder})).unwrap();
    let item = &made.item;
    assert_eq!(
        (&item["repetition"], &item["aggregate"]["column"]),
        (&json!("sample"), &json!("lot"))
    );
    // Rows with the same name are scans of one sample, also beside a `false`.
    let rows = |settings: Value| {
        let names =
            json!({"identity": {"sample_id": "leaf"}, "metadata": {"leaf": ["a", "a", "b", "b"]}});
        let mut rows = names.as_object().unwrap().clone();
        rows.extend(settings.as_object().unwrap().clone());
        of_arrays(rows).unwrap()
    };
    for settings in [json!({}), json!({"repetition": false})] {
        let (made, _) = rows(settings.clone());
        assert_eq!(made.item["repetition"], "leaf", "{settings}");
        assert_eq!(
            made.item["dataset"]["origin_ids"],
            json!(["a", "a", "b", "b"])
        );
        let refused = settings["repetition"] == false;
        let told = made.warnings.iter().any(|text| {
            text.starts_with("`repetition` is false, but several rows have the same `leaf`")
        });
        assert_eq!(told, refused, "{:?}", made.warnings);
    }
    let (made, _) = rows(json!({"aggregate": {"method": "median"}}));
    assert!(made.item["aggregate"].is_null());
    assert!(
        made.warnings[0].contains("names no column"),
        "{:?}",
        made.warnings
    );
}

#[test]
fn a_group_by_is_an_aggregate_or_says_that_it_is_not_read() {
    for key in ["group_by", "groupby"] {
        let (made, how) = settings(json!({key: "lot"}), json!({})).unwrap();
        assert_eq!(how, json!(["lot", "lot", "mean", false]));
        let [warning, _] = &made.warnings[..] else {
            panic!("{:?}", made.warnings)
        };
        assert!(
            warning.contains(&format!("'{key}' is read as 'aggregate'")),
            "{warning}"
        );
        assert!(
            warning.contains("write `group_by` beside `split`"),
            "{warning}"
        );
    }
    let expected = [
        json!([null, null, null, null]),
        json!(["sample", "sample", "mean", false]),
    ];
    let configs = [
        json!({"group_by": ["lot", "sample"]}),
        json!({"aggregate": "sample", "group_by": "lot"}),
    ];
    for (config, expected) in configs.into_iter().zip(expected) {
        let (made, how) = settings(config, json!({})).unwrap();
        assert_eq!(how, expected);
        assert!(
            made.warnings[0].contains("'group_by' is not used"),
            "{:?}",
            made.warnings
        );
    }
    let empty = json!({"group_by": null, "repetition": "sample"});
    let (made, how) = settings(empty, json!({})).unwrap();
    assert_eq!(how, json!(["sample", "sample", "mean", false]));
    assert!(
        made.warnings.iter().all(|text| !text.contains("group_by")),
        "{:?}",
        made.warnings
    );
}

#[test]
fn several_sources_with_repetitions_say_how_they_are_paired() {
    let pair = json!({"train_x": ["X.csv", "X.csv"]});
    let (made, _) = settings(pair.clone(), json!({})).unwrap();
    assert!(made.warnings.is_empty(), "{:?}", made.warnings);
    let (made, _) = settings(pair, json!({"repetition": "sample"})).unwrap();
    assert!(
        made.warnings[0]
            .contains("all 2 sources of dataset 'Corn 2024_X'. The sources are paired by position"),
        "{:?}",
        made.warnings
    );
}

#[test]
fn sources_joined_by_a_name_are_not_paired_by_position() {
    let nir = "scan;lot;1000;protein\ns1;a;0.1;1.5\ns2;a;0.2;1.5\ns3;b;0.3;2.5\n";
    let (_dir, folder) = corn(&[
        ("nir.csv", nir),
        ("ash.csv", "scan;ash\ns3;3\ns1;1\ns2;2\n"),
    ]);
    let table = |id: &str, columns: Value| json!({"id": id, "role": "mixed", "input": format!("{id}.csv"), "params": {"delimiter": ";"}, "columns": columns});
    let nir = table(
        "nir",
        json!({"metadata": ["scan", "lot"], "targets": ["protein"], "features": "rest"}),
    );
    let mut ash = table("ash", json!({"metadata": ["scan"], "features": "rest"}));
    ash["join"] = json!({"to": "nir", "on": "scan", "how": "1:1"});
    let config = json!({"sources": [nir, ash], "repetition": "lot"});
    let made = read(json!({"input": config, "base_dir": folder})).unwrap();
    assert!(made.warnings.is_empty(), "{:?}", made.warnings);
    let values = &data(&made)["sources"][1]["array"]["values"];
    assert_eq!(values, &json!([[1.0], [2.0], [3.0]]));
}

#[test]
fn a_declared_signal_is_that_of_every_source() {
    let (_dir, folder) = corn(&SCANS);
    let config =
        json!({"train_x": ["X.csv", "X.csv"], "train_x_params": {"signal_type": "absorbance"}});
    let signals = |signal: Value| {
        let request = json!({"input": config, "base_dir": folder, "signal_type": signal});
        signals_of(request).unwrap()
    };
    let both = |signal: &str| vec![Some(signal.to_string()); 2];
    assert_eq!(signals(Value::Null), both("absorbance"));
    assert_eq!(signals(json!("auto")), both("absorbance"));
    assert_eq!(signals(json!("reflectance")), both("reflectance"));
    assert_eq!(signals(json!("%R")), both("reflectance%"));
    assert_eq!(signals(json!("log(1/t)")), both("log(1/T)"));
}

fn signals_of(request: Value) -> Result<Vec<Option<String>>, String> {
    let request = serde_json::from_value(request).unwrap();
    let read = read_rows(request, vec![], LoadLimits::default()).map_err(|error| error.message)?;
    Ok(read.rows.sources.into_iter().map(|s| s.signal).collect())
}

#[test]
fn an_unknown_signal_is_refused_with_the_list() {
    let (_dir, folder) = corn(&SCANS);
    let config =
        |signal: &str| json!({"train_x": "X.csv", "train_x_params": {"signal_type": signal}});
    let arrays = json!({"rows": {"sources": [{"shape": [2, 1], "signal": "absorbence"}]},
        "matrices": [[[1.0], [2.0]]]});
    let named = json!({"matrices": [[[1.0], [2.0]]], "signal_type": "absorbence"});
    for request in [
        json!({"input": config("absorbence"), "base_dir": folder}),
        json!({"input": config("A"), "base_dir": folder, "signal_type": "absorbence"}),
        arrays,
        named,
    ] {
        let error = signals_of(request).unwrap_err();
        assert!(
            error.contains(
                "signal_type: 'absorbence' is not valid; expected one of 'auto', 'absorbance'"
            ),
            "{error}"
        );
    }
    let request = json!({"input": config("km"), "base_dir": folder});
    assert_eq!(signals_of(request).unwrap(), [Some("kubelka-munk".into())]);
}

#[test]
fn yaml_keeps_text_and_reads_flags_and_row_counts_in_their_fields() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), &FILES);
    let path = dir.path().join("corn.yaml");
    let request = || DatasetRequest {
        input: Some(json!(path)),
        ..Default::default()
    };
    for (word, header) in [("yes", true), ("no", false), ("off", false)] {
        std::fs::write(&path, format!("name: 001\ntrain_x: Xcal.csv\nglobal_params: {{has_header: {word}, skiprows: 01, na_values: [12:30, 2024-01-02, no, -99]}}\n")).unwrap();
        let (found, _) = describe(request(), &[]).unwrap();
        assert_eq!(found.rows["name"], "001");
        let params = &found.input.unwrap()["params"];
        assert_eq!(
            params["na_values"],
            json!(["12:30", "2024-01-02", "no", "-99"])
        );
        assert_eq!(params["has_header"], header);
        assert_eq!(params["format"]["skiprows"], 1);
    }
    // `no` can be the column of the sample numbers. Without that column, the message names it.
    for word in ["No", "off"] {
        for setting in ["aggregate", "repetition"] {
            std::fs::write(&path, format!("train_x: Xcal.csv\n{setting}: {word}\n")).unwrap();
            let absent = read_rows(request(), vec![], LoadLimits::default()).unwrap();
            let absent = absent.rows.record().err().unwrap();
            let named = format!("no metadata column `{word}`");
            assert!(absent.contains(&named), "{absent}");
        }
        let config = format!("train_x: Xcal.csv\nrepetition: {word}\n");
        std::fs::write(dir.path().join("groups.csv"), format!("{word}\na\na\nb\n")).unwrap();
        std::fs::write(&path, format!("{config}train_group: groups.csv\n")).unwrap();
        let present = read_rows(request(), vec![], LoadLimits::default());
        assert_eq!(json!(present.unwrap().rows.repetition), word);
    }
    std::fs::write(&path, "train_x: a.csv\ntrain_x: Xcal.csv\n").unwrap();
    assert!(describe(request(), &[])
        .unwrap_err()
        .message
        .contains("duplicate"));
}

#[test]
fn yaml_limits_nesting_and_alias_expansion() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corn.yml");
    let mut aliases = "a: &a [ha]\n".to_string();
    for (prev, next) in ('a'..='i').zip('b'..='j') {
        aliases.push_str(&format!(
            "{next}: &{next} [{}]\n",
            format!("*{prev},").repeat(10)
        ));
    }
    let deep = format!("a: {}0{}", "[".repeat(150), "]".repeat(150));
    for (text, cause) in [
        (aliases, "repetition"),
        (deep, "recursion"),
        ("sources: &cycle [*cycle]".into(), "recursion"),
    ] {
        std::fs::write(&path, text).unwrap();
        let error = read(json!({"input":path})).unwrap_err();
        assert!(error.contains(cause), "{error}");
    }
}

#[test]
fn yaml_keys_and_tags() {
    use nirs4all_io::read_dataset::dataset_document;
    let config = dataset_document("join: {to: x, on: id}", false).unwrap();
    assert_eq!(config["join"]["on"], "id");
    for invalid in [
        "1: X.csv",
        "!!python/object/apply:os.system ['echo forbidden']",
        "join: {on: a, on: b}",
    ] {
        assert!(dataset_document(invalid, false).is_err(), "{invalid}");
    }
}

#[test]
fn file_columns_of_an_unnamed_training_partition() {
    let dir = tempfile::tempdir().unwrap();
    // Only the literal names 1 and 0 reverse the unnamed columns.
    for test in ["1;0\n2;1\n4;3\n", "01;00\n1;2\n3;4\n"] {
        write(
            dir.path(),
            &[
                ("train.csv", "1;2\n3;4\n"),
                ("test.csv", test),
                ("y.csv", "5.5;6.5\n7.5;8.5\n"),
                ("held.csv", "y1;y0\n6.5;5.5\n8.5;7.5\n"),
            ],
        );
        for mut params in [json!({}), json!({"header_unit":"index"})] {
            params["has_header"] = json!(false);
            let mut config = json!({
                "train_x":"train.csv", "test_x":"test.csv", "train_y":"y.csv", "test_y":"held.csv",
                "train_x_params":params, "train_y_params":{"has_header":false},
                "test_y_params":{"has_header":true}
            });
            params["has_header"] = json!(true);
            config["test_x_params"] = params;
            let made = read(json!({"input":config,"base_dir":dir.path()})).unwrap();
            assert_eq!(
                data(&made)["sources"][0]["array"]["values"],
                json!([[1., 2.], [3., 4.], [1., 2.], [3., 4.]])
            );
            assert_eq!(
                data(&made)["y"]["values"],
                json!([[5.5, 6.5], [7.5, 8.5], [5.5, 6.5], [7.5, 8.5]])
            );
        }
    }
}

#[test]
fn header_unit_none_keeps_the_first_sample_and_class() {
    let dir = tempfile::tempdir().unwrap();
    let x = "0.91;0.42;0.12;0.08\n0.61;0.52;0.39;0.24\n0.73;0.32;0.23;0.11\n0.82;0.44;0.31;0.16\n";
    let values = json!([
        [0.91, 0.42, 0.12, 0.08],
        [0.61, 0.52, 0.39, 0.24],
        [0.73, 0.32, 0.23, 0.11],
        [0.82, 0.44, 0.31, 0.16]
    ]);
    write(
        dir.path(),
        &[
            ("x.csv", x),
            ("y.csv", "0.5\n1.5\n2.5\n3.5\n"),
            ("classes.csv", "high\nlow\nhigh\nhigh\n"),
        ],
    );
    let read = |input: &Value| read(json!({"input":input,"base_dir":dir.path()})).unwrap();
    let mut input = json!({"train_x":"x.csv","global_params":{"header_unit":"none"}});
    assert_eq!(data(&read(&input))["sources"][0]["array"]["values"], values);
    input["train_y"] = json!("classes.csv");
    let classes = read(&input);
    assert_eq!(data(&classes)["sources"][0]["array"]["values"], values);
    assert_eq!(
        data(&classes)["y"]["values"],
        json!(["high", "low", "high", "high"])
    );
    let request = serde_json::from_value(json!({"input": input, "base_dir": dir.path()})).unwrap();
    let rows = read_rows(request, vec![], LoadLimits::default()).unwrap();
    let view = nirs4all_io::core::dataset_view::DatasetView::new(rows.rows)
        .unwrap()
        .0;
    let codes = view.ask("y", &json!({})).unwrap();
    assert_eq!(codes, json!([[0.], [1.], [0.], [0.]]));
    input["train_y"] = json!("y.csv");
    let measured = read(&input);
    assert_eq!(data(&measured)["sources"][0]["array"]["values"], values);
    assert_eq!(data(&measured)["y"]["values"], json!([0.5, 1.5, 2.5, 3.5]));
    input["global_params"]["has_header"] = json!(true);
    assert_eq!(
        data(&read(&input))["sources"][0]["array"]["values"],
        json!(&values.as_array().unwrap()[1..])
    );
    write(
        dir.path(),
        &[
            ("x.csv", &format!("1000;1010;1020;1030\n{x}")),
            ("y.csv", "protein\n0.5\n1.5\n2.5\n3.5\n"),
        ],
    );
    assert_eq!(data(&read(&input))["sources"][0]["array"]["values"], values);
    input["global_params"] = json!({"header_unit":"none"});
    assert_eq!(data(&read(&input))["sources"][0]["array"]["values"], values);
}

#[test]
fn header_unit_none_skips_evenly_spaced_bands_and_matching_headers() {
    let dir = tempfile::tempdir().unwrap();
    let input = json!({"train_x":"x.csv","train_y":"y.csv","train_m":"m.csv","global_params":{"header_unit":"none"}});
    let load = |input: &Value| read(json!({"input":input,"base_dir":dir.path()}));
    let y = (0..8).map(|i| i as f64 + 0.5).collect::<Vec<_>>();
    let targets = y.iter().map(|v| format!("{v}\n")).collect::<String>();
    let metadata = (0..8)
        .map(|i| format!("{};{}\n", 2 * i, 2 * i + 1))
        .collect::<String>();
    write(dir.path(), &[("m.csv", &format!("0;1\n{metadata}"))]);
    for (bands, scale) in [
        ("950.0;950.3;950.6;951.0", 1000.),
        ("3.86;7.72;11.57;15.43", 20.),
        ("1;2;3;4", 5.),
        ("1;2;3;4", 1.),
    ] {
        let rows = (0..8)
            .map(|i| [0.94, 0.61, 0.32, 0.09].map(|x| (x - i as f64 * 0.01) * scale))
            .collect::<Vec<_>>();
        let mut table = format!("{bands}\n");
        for [a, b, c, d] in &rows {
            table.push_str(&format!("{a};{b};{c};{d}\n"));
        }
        write(dir.path(), &[("x.csv", &table)]);
        for header in ["0", "protein"] {
            write(dir.path(), &[("y.csv", &format!("{header}\n{targets}"))]);
            let found = load(&input).unwrap();
            let raw = data(&found);
            assert_eq!(raw["sources"][0]["array"]["values"], json!(rows));
            assert_eq!(raw["y"]["values"], json!(y));
            let name = if bands.starts_with("1;") {
                "train_m__1"
            } else {
                "1"
            };
            assert_eq!(raw["metadata"][name], json!([1, 3, 5, 7, 9, 11, 13, 15]));
        }
    }
    write(dir.path(), &[("y.csv", &format!("{targets}8.5\n"))]);
    let input = json!({"train_x":"x.csv","train_y":"y.csv","global_params":{"header_unit":"none"}});
    let error = load(&input).unwrap_err();
    assert!(
        error.contains("'train_y' (9 rows) is not row-aligned with 'train_x' (8 rows)"),
        "{error}"
    );
}

#[test]
fn configuration_with_tables_in_memory() {
    let item = read(json!({
        "input":{"train_x":"<train_x>","train_y":"<train_y>","test_x":"<test_x>","test_y":"<test_y>"},
        "tables":[
            {"name":"<train_x>", "rows":[[1,2],[3,4]]},
            {"name":"<train_y>", "columns":["oil","ash"], "rows":[[1.25,101.25],[2.25,102.25]]},
            {"name":"<test_x>", "rows":[[5,6]]},
            {"name":"<test_y>", "columns":["ash","oil"], "rows":[[103.25,3.25]]}
        ]
    })).unwrap();
    assert_eq!(data(&item)["target_names"], json!(["oil", "ash"]));
    assert_eq!(data(&item)["y"]["values"][2], json!([3.25, 103.25]));
    assert_eq!(
        data(&item)["partitions"]["values"],
        json!(["train", "train", "test"])
    );
}

#[test]
fn memory_float_table_preserves_numbers_and_missing_cells() {
    use nirs4all_io::read_dataset::float_table;
    let read = |bytes: &[u8]| {
        float_table(
            "<train_x>".into(),
            &["a".into(), "b".into()],
            true,
            false,
            "float32",
            bytes,
        )
    };
    let bytes = |last: f64| {
        [-0.0, last]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect::<Vec<_>>()
    };
    assert!(read(&[0; 8]).is_err());
    assert!(read(&bytes(f64::INFINITY)).is_err());
    let source = read(&bytes(f64::NAN)).unwrap();
    let request = serde_json::from_value(json!({"input":{"train_x":"<train_x>"}})).unwrap();
    let result = read_rows(request, vec![source], LoadLimits::default()).unwrap();
    let matrix = &result.matrices[0];
    assert!(matrix[0].is_sign_negative());
    assert!(matrix[1].is_nan());
}

#[test]
fn explicit_files_must_exist_and_have_a_role() {
    let (_dir, folder) = corn(&[
        ("flods.csv", "fold_0,fold_1\n0,2\n"),
        ("Xtset.csv", FILES[2].1),
    ]);
    for file in ["flods.csv", "Xtset.csv", "missing.csv"] {
        let request = json!({"base_dir":folder,"input":["Xcal.csv","Ycal.csv",file]});
        let error = read(request).unwrap_err();
        assert!(error.contains(file), "{error}");
        if file != "missing.csv" {
            assert!(
                error.contains("folds.csv") && error.contains("configuration"),
                "{error}"
            );
        }
    }
    read(json!({"input":folder})).unwrap();
    write(&folder, &[("folds.csv", "fold_0,fold_1\n0,2\n1,\n")]);
    let valid =
        read(json!({"base_dir":folder,"input":["Xcal.csv","Ycal.csv","folds.csv"]})).unwrap();
    assert_eq!(
        valid.item["folds"][0]["validation_sample_ids"],
        json!(["s2"])
    );
}

#[test]
fn two_fold_files_name_both_in_the_error() {
    let folds = "fold_0,fold_1\n0,2\n1,\n";
    let (_dir, folder) = corn(&[("FoLDs.CsV", folds), ("folds.csv", folds)]);
    let files = json!(["Xcal.csv", "Ycal.csv", "FoLDs.CsV", "folds.csv"]);
    let error = read(json!({"base_dir":folder,"input":files})).unwrap_err();
    assert!(
        error.contains("FoLDs.CsV") && error.contains("folds.csv"),
        "{error}"
    );
}

#[test]
fn two_vendor_references_name_both_in_the_error() {
    let (_dir, folder) = corn(&[
        ("a.spc", ""),
        ("ref.csv", FILES[1].1),
        ("labels.csv", FILES[1].1),
    ]);
    let error = read(json!({"base_dir":folder,"input":["a.spc","ref.csv","labels.csv"],"conventions":["vendor-corpus"]})).unwrap_err();
    assert!(
        error.contains("ref.csv") && error.contains("labels.csv"),
        "{error}"
    );
}

#[test]
fn files_supplied_beside_a_list_need_no_role() {
    let files = [
        FILES[0],
        FILES[1],
        ("README.md", "notes"),
        ("flods.csv", "0,1"),
    ];
    let mut request = DatasetRequest {
        files: files
            .into_iter()
            .map(|(name, text)| (name.into(), text.as_bytes().to_vec()))
            .collect::<std::collections::HashMap<_, _>>()
            .into(),
        input: Some(json!(["Xcal.csv", "Ycal.csv"])),
        ..Default::default()
    };
    describe(request.clone(), &[]).unwrap();
    for file in ["flods.csv", "missing.csv"] {
        request.input = Some(json!(["Xcal.csv", "Ycal.csv", file]));
        let error = describe(request.clone(), &[]).unwrap_err();
        assert!(error.message.contains(file), "{error}");
    }
}

#[test]
fn reopened_scans_keep_their_labels_after_edits() {
    use nirs4all_io::core::dataset_view::DatasetView;
    let fresh = read(json!({
        "editable": true, "matrices": [[[0],[1],[2],[3],[4],[5],[6],[7]]],
        "rows": {
            "name": "fruit", "task_type": "regression",
            "metadata": {"fruit": ["a","b","c","d","a","b","c","d"]},
            "repetition": "fruit", "independent_unit_ids": "fruit",
            "groups": ["A","A","B","B","A","A","B","B"]
        }
    }))
    .unwrap();
    let reopened = read(json!({"editable":true,"input":fresh.item["dataset"]})).unwrap();
    let view = |item: &DatasetItem| -> DatasetView {
        serde_json::from_str(item.item["view"].as_str().unwrap()).unwrap()
    };
    let (mut original, mut saved) = (view(&fresh), view(&reopened));
    let record =
        |view: &DatasetView| view.declared().clone().record().unwrap().item["dataset"].clone();
    for (operation, options) in [
        (
            "add_metadata_column",
            json!({"column":"site","values":[1,1,1,1,1,1,1,1]}),
        ),
        (
            "add_targets",
            json!({"columns":[[10,20,30,40,10,20,30,40]]}),
        ),
        (
            "set_tag",
            json!({"name":"excluded","sample":["s2","s6"],"values":true}),
        ),
        ("add_samples", json!({"shapes":[[1,1]],"partition":"test"})),
        (
            "add_metadata",
            json!({"columns":{"fruit":["e"],"site":[2]}}),
        ),
        ("add_targets", json!({"columns":[[50]]})),
    ] {
        original.change(operation, options.clone()).unwrap();
        saved.change(operation, options).unwrap();
        assert_eq!(record(&original), record(&saved), "{operation}");
    }
    let selected = |view: &DatasetView, parts: Value| {
        let mut rows = view.declared().clone();
        rows.partitions = serde_json::from_value(parts).unwrap();
        rows.record().unwrap().item["dataset"].clone()
    };
    for parts in [
        json!({"train":[0,1,3,4,5,7],"test":[8]}),
        json!({"train":[7,6,5,4,3,2,1,0],"test":[8]}),
        json!({"train":[0,1,4,5],"unused":[2,3,6,7],"test":[8]}),
    ] {
        assert_eq!(selected(&original, parts.clone()), selected(&saved, parts));
    }
    let copy = json!({"shapes":[[1,1]],"selector":{"sample":"s0"}});
    original.change("augment_samples", copy.clone()).unwrap();
    saved.change("augment_samples", copy).unwrap();
    let copied = record(&original);
    assert_eq!(copied, record(&saved));
    let again = DatasetView::from_record(&copied).unwrap();
    assert_eq!(
        again.ask("rows", &json!({})).unwrap()["sample"],
        copied["dataset"]["sample_ids"]
    );
    assert_eq!(record(&again), copied);
}

#[test]
fn saved_labels_need_no_metadata_column() {
    use nirs4all_io::core::dataset_view::DatasetView;
    let mut record = read(json!({"matrices":[[[1],[2],[3],[4]]]})).unwrap().item["dataset"].take();
    record["origin_ids"] = json!(["a", "b", "a", "b"]);
    record["fold_ids"] = json!(["north", "south", "north", "south"]);
    record["dataset"]["independent_unit_ids"] = json!(["p", "q", "p", "q"]);
    record["dataset"]["repetition_ids"] = json!(["one", "one", "two", "two"]);
    let reopened = read(json!({"editable":true,"input":record})).unwrap();
    let mut view: DatasetView =
        serde_json::from_str(reopened.item["view"].as_str().unwrap()).unwrap();
    view.change(
        "set_tag",
        json!({"name":"mark","sample":"s0","values":true}),
    )
    .unwrap();
    let mut rows = view.declared().clone();
    rows.partitions = serde_json::from_value(json!({"train":[3,0,2],"test":[]})).unwrap();
    let made = rows.record().unwrap().item["dataset"].take();
    assert_eq!(made["origin_ids"], json!(["b", "a", "a"]));
    assert_eq!(made["fold_ids"], json!(["south", "north", "north"]));
    assert_eq!(
        made["dataset"]["independent_unit_ids"],
        json!(["q", "p", "p"])
    );
    assert_eq!(
        made["dataset"]["repetition_ids"],
        json!(["two", "one", "two"])
    );
}
