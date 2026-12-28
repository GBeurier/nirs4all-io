// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Short forms of a configuration: folders, lists of files, named sources,
//! variations, a validation partition and a target named by its column.

use std::path::Path;

use nirs4all_io::api::{load_assembled, Input};
use nirs4all_io::materialize::AssembledDataset;
use serde_json::{json, Value};

/// Two instruments, two partitions. Every number of a file starts with its digit.
const FILES: [(&str, &str); 9] = [
    ("Xcal.csv", "1000;1002\n1.1;1.2\n1.3;1.4\n"),
    ("Xval.csv", "1000;1002\n2.1;2.2\n"),
    ("Ycal.csv", "y;z\n11;12\n13;14\n"),
    ("Yval.csv", "y;z\n21;22\n"),
    ("Mcal.csv", "site\na\nb\n"),
    ("raman_train.csv", "500;600;700\n3.1;3.2;3.3\n3.4;3.5;3.6\n"),
    ("raman_test.csv", "500;600;700\n4.1;4.2;4.3\n"),
    ("both.csv", "y;1000;1002\n5;5.1;5.2\n6;6.1;6.2\n"),
    ("comma.csv", "500,600,700\n3.1,3.2,3.3\n3.4,3.5,3.6\n"),
];

fn folder() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in FILES {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    dir
}

/// Load a configuration whose texts `@name` are files of the folder.
fn load(dir: &Path, config: &Value) -> Result<AssembledDataset, String> {
    let at = format!("{}/", dir.to_string_lossy().replace('\\', "/"));
    let mut config: Value = serde_json::from_str(&config.to_string().replace('@', &at)).unwrap();
    config["delimiter"] = json!(";");
    load_assembled(&Input::Spec(config), None, None).map_err(|error| error.message)
}

fn spectra(data: &AssembledDataset, partition: &str) -> Vec<Vec<f64>> {
    let block = &data.blocks[partition];
    block.x.iter().map(|matrix| matrix.data.clone()).collect()
}

fn targets(data: &AssembledDataset, partition: &str) -> Vec<f64> {
    data.blocks[partition].y.as_ref().unwrap().data.clone()
}

#[test]
fn a_validation_partition_is_not_the_test_partition() {
    let dir = folder();
    let config = json!({
        "train_x": "@Xcal.csv", "train_y": "@Ycal.csv", "X_val": "@Xval.csv", "y_validation": "@Yval.csv",
        "test_x": "@both.csv", "test_y_filter": [0]
    });
    let data = load(dir.path(), &config).unwrap();
    assert_eq!(targets(&data, "val"), [21.0, 22.0]);
    assert_eq!(targets(&data, "test"), [5.0, 6.0]);
    assert_eq!(spectra(&data, "val"), [[2.1, 2.2]]);
}

#[test]
fn a_target_column_is_a_target_and_never_a_feature() {
    let dir = folder();
    let own = json!({"train_x": "@both.csv", "target_column": "y"});
    let data = load(dir.path(), &own).unwrap();
    assert_eq!(targets(&data, "train"), [5.0, 6.0]);
    assert_eq!(spectra(&data, "train"), [[5.1, 5.2, 6.1, 6.2]]);
    let beside = json!({"train_x": "@both.csv", "train_y": "@Ycal.csv", "global_params": {"target_column": "y"}});
    let data = load(dir.path(), &beside).unwrap();
    assert_eq!(targets(&data, "train"), [11.0, 13.0]);
    assert_eq!(spectra(&data, "train"), [[5.1, 5.2, 6.1, 6.2]]);
    let error = load(
        dir.path(),
        &json!({"train_x": "@both.csv", "target_column": "q"}),
    );
    assert!(error.unwrap_err().contains('q'));
    let twice = json!({"train_x": "@both.csv", "target_column": "y", "train_y_filter": [0]});
    assert!(load(dir.path(), &twice).unwrap_err().contains("keep one"));
    let both =
        json!({"global_params":{"target_column":"y"},"train_x":"@both.csv","train_y":"@both.csv"});
    let one = [5.1, 5.2, 6.1, 6.2];
    assert_eq!(spectra(&load(dir.path(), &both).unwrap(), "train"), [one]);
    let several =
        json!({"global_params":{"target_column":"y"},"train_x":["@both.csv","@both.csv"]});
    assert_eq!(
        spectra(&load(dir.path(), &several).unwrap(), "train"),
        [one, one]
    );

    // The target may be the second column of a separate file, or text between bands.
    let separate =
        json!({"train_x":"@Xcal.csv","train_y":"@Ycal.csv","global_params":{"target_column":"z"}});
    assert_eq!(
        targets(&load(dir.path(), &separate).unwrap(), "train"),
        [12., 14.]
    );
    std::fs::write(
        dir.path().join("labels.csv"),
        "1000;protein;1010\n1;high;2\n3;low;4\n5;high;6\n7;high;8\n",
    )
    .unwrap();
    let labelled = json!({"train_x":"@labels.csv","global_params":{"target_column":"protein"}});
    let classes = load(dir.path(), &labelled).unwrap();
    assert_eq!(
        spectra(&classes, "train"),
        [[1., 2., 3., 4., 5., 6., 7., 8.]]
    );
    // In file order, high = 0 and low = 1. Reversing the labels moves the low class to third.
    assert_eq!(targets(&classes, "train"), [0., 1., 0., 0.]);

    let missing = json!({"train_x":"@labels.csv","global_params":{"target_column":"fat"}});
    let error = load(dir.path(), &missing).unwrap_err();
    assert!(
        error.contains("column name 'fat' not found; available:") && error.contains("'protein'"),
        "{error}"
    );
    let conflict = json!({"train_x":"@labels.csv","global_params":{"target_column":"protein"},"train_y_filter":[0]});
    let error = load(dir.path(), &conflict).unwrap_err();
    assert!(error.contains("both name the target"), "{error}");
}

#[test]
fn a_folder_key_scans_the_folder_and_takes_the_other_keys() {
    let dir = folder();
    let config = json!({
        "folder": "@", "name": "wheat", "task_type": "multiclass_classification",
        "train_x_params": {"header_unit": "nm"}, "test_x_params": {"header_unit": "nm"}
    });
    let data = load(dir.path(), &config).unwrap();
    assert_eq!(
        (data.name.as_str(), data.task_type.as_str()),
        ("wheat", "multiclass")
    );
    assert_eq!(spectra(&data, "test"), [[2.1, 2.2]]);
    assert_eq!(data.blocks["train"].header_units, ["nm"]);
    let missing = load(dir.path(), &json!({"folder": "@absent"}));
    assert!(missing.unwrap_err().contains("does not exist"));
    let filter = load(dir.path(), &json!({"folder": "@", "train_y_filter": [0]}));
    assert!(filter.unwrap_err().contains("beside 'folder'"));
}

#[test]
fn lists_of_files_and_named_sources_are_sources_by_partition() {
    let dir = folder();
    let expected = |data: &AssembledDataset| {
        assert_eq!(
            spectra(data, "train"),
            [vec![1.1, 1.2, 1.3, 1.4], vec![3.1, 3.2, 3.3, 3.4, 3.5, 3.6]]
        );
        assert_eq!(spectra(data, "test"), [vec![2.1, 2.2], vec![4.1, 4.2, 4.3]]);
    };
    let files = json!({"files": [
        "@Xcal.csv", {"path": "@Xval.csv"}, {"path": "@comma.csv", "partition": "train", "params": {"delimiter": ","}},
        "@raman_test.csv"
    ]});
    expected(&load(dir.path(), &files).unwrap());
    let sources = json!({
        "sources": [
            {"name": "nir", "train_x": "@Xcal.csv", "test_x": "@Xval.csv", "params": {"signal_type": "reflectance"}},
            {"name": "raman", "files": ["@raman_train.csv", "@raman_test.csv"]}
        ],
        "targets": [{"path": "@Ycal.csv", "partition": "train"}, {"path": "@Yval.csv", "partition": "test"}],
        "metadata": {"path": "@Mcal.csv", "partition": "train"}
    });
    let data = load(dir.path(), &sources).unwrap();
    expected(&data);
    assert_eq!(targets(&data, "test"), [21.0, 22.0]);
    let types = &data.blocks["train"].signal_types;
    assert_eq!(types[0].as_deref(), Some("reflectance"));
    assert_eq!(types[1], None);
    assert!(data.blocks["train"].metadata.is_some());
    let mut variations = json!({"variations": sources["sources"], "variation_mode": "concat"});
    expected(&load(dir.path(), &variations).unwrap());
    variations["variation_mode"] = json!("select");
    variations["variation_select"] = json!(["raman"]);
    let raman = load(dir.path(), &variations).unwrap();
    assert_eq!(spectra(&raman, "test"), [[4.1, 4.2, 4.3]]);
}

#[test]
fn a_partition_is_the_declared_one_or_a_whole_word_of_the_file_name() {
    let dir = folder();
    let place = dir.path().join("local_validation");
    std::fs::create_dir(&place).unwrap();
    for (name, value) in [
        ("NIR_train.csv", 1),
        ("chemical_test.csv", 2),
        ("X_values.csv", 3),
        ("Xtrain.csv", 4),
    ] {
        std::fs::write(place.join(name), format!("1000;1002\n{value};{value}\n")).unwrap();
    }
    let at = |names: &[&str]| -> Value {
        let path = |name: &&str| json!(format!("@local_validation/{name}"));
        names.iter().map(path).collect()
    };
    let words = json!({"files": at(&["NIR_train.csv", "chemical_test.csv", "X_values.csv"])});
    let data = load(dir.path(), &words).unwrap();
    assert_eq!(spectra(&data, "train"), [[1.0, 1.0], [3.0, 3.0]]);
    assert_eq!(spectra(&data, "test"), [[2.0, 2.0]]);
    // The partition of the list wins over the names of the files.
    let declared = json!({"files": at(&["Xtrain.csv"]), "partition": "test"});
    let data = load(dir.path(), &declared).unwrap();
    assert_eq!(spectra(&data, "test"), [[4.0, 4.0]]);
    let train = data.blocks.get("train");
    assert!(train.is_none_or(|block| block.x.iter().all(|matrix| matrix.data.is_empty())));
}

#[test]
fn a_file_has_its_own_parameters_then_those_of_its_source_then_the_common_ones() {
    let dir = folder();
    let config = json!({
        "global_params": {"delimiter": ";", "header_unit": "cm-1"},
        "sources": [
            {"name": "a", "params": {"header_unit": "nm"}, "files": [{"path": "@comma.csv", "partition": "train", "params": {"delimiter": ","}}]},
            {"name": "b", "files": ["@raman_train.csv"]}
        ]
    });
    let data = load(dir.path(), &config).unwrap();
    let values = vec![3.1, 3.2, 3.3, 3.4, 3.5, 3.6];
    assert_eq!(spectra(&data, "train"), [values.clone(), values]);
    assert_eq!(data.blocks["train"].header_units, ["nm", "cm-1"]);
}

#[test]
fn columns_rows_and_joins_of_a_listed_file_are_refused() {
    let dir = folder();
    for (option, value) in [
        ("columns", json!({"features": [0]})),
        ("rows", json!([0])),
        ("link_by", json!("id")),
    ] {
        let mut file = json!({"path": "@Xcal.csv", "partition": "train"});
        file[option] = value;
        let mut configs = vec![json!({"files": [file]})];
        for form in ["sources", "variations"] {
            configs.push(json!({form: [{"name": "a", "files": [file]}]}));
        }
        for shared in ["targets", "metadata"].iter().filter(|_| option != "rows") {
            let mut shared_file = file.clone();
            shared_file["path"] = json!("@Ycal.csv");
            configs.push(
                json!({"sources": [{"name": "a", "train_x": "@Xcal.csv"}], *shared: shared_file}),
            );
        }
        for config in configs {
            let error = load(dir.path(), &config).unwrap_err();
            let message = format!("'{option}' is not applied to a list of files");
            assert!(error.contains(&message), "{config}: {error}");
        }
    }
}

#[test]
fn what_a_short_form_cannot_say_is_refused() {
    let dir = folder();
    let pair = json!([{"name": "a", "train_x": "@Xcal.csv"}, {"name": "b", "train_x": "@raman_train.csv"}]);
    let unselected =
        json!({"variations": pair, "variation_mode": "select", "variation_select": ["c"]});
    let twice = json!([{"name": "a", "train_x": "@Xcal.csv"}, {"name": "a", "train_x": "@raman_train.csv"}]);
    let joined = json!({"sources": [{"name": "a", "train_x": "@Xcal.csv", "link_by": "id"}]});
    let shared = json!({"train_x": "@Xcal.csv", "test_x": "@both.csv", "train_y": "@Ycal.csv", "test_y": "@Ycal.csv"});
    for (config, message) in [
        (json!({"variations": pair}), "makes one dataset of each"),
        (unselected, "variation_select must name"),
        (joined, "'link_by' is not applied"),
        (json!({"files": []}), "nonempty list"),
        (json!({"files": [{"partition": "train"}]}), "has no 'path'"),
        (json!({"files": ["@train_test.csv"]}), "several partitions"),
        (
            json!({"files": [{"path": "@Xcal.csv", "partition": {"column": "set"}}]}),
            "partition",
        ),
        (json!({"sources": [{"name": "a"}]}), "names no file"),
        (
            json!({"sources": twice}),
            "several entries with the name 'a'",
        ),
        (
            json!({"variations": twice, "variation_mode": "select", "variation_select": ["a"]}),
            "several entries with the name 'a'",
        ),
        (
            json!({"sources": [{"name": "a", "train_x": "@Xcal.csv", "files": ["@Xval.csv"]}]}),
            "'files' and 'train_x'",
        ),
        (
            json!({"sources": [{"name": "a", "train_x": "@Xcal.csv"}, {"name": "b", "test_x": "@Xval.csv"}]}),
            "sources[0] 'a' has 1 file(s) of 'train' and 0 of 'test'",
        ),
        (
            json!({"sources": [{"files": ["@Xcal.csv", "@raman_train.csv", "@Xval.csv"]}, {"files": ["@Xcal.csv", "@Xval.csv", "@raman_test.csv"]}]}),
            "sources[0] has 2 file(s) of 'train' and 1 of 'test'",
        ),
        (
            json!({"sources": pair, "train_x": "@Xcal.csv"}),
            "both name spectra",
        ),
        (
            json!({"folder": "@", "test_x": "@both.csv"}),
            "'test_x' is not read beside 'folder'",
        ),
        (shared, "same file"),
    ] {
        let error = load(dir.path(), &config).unwrap_err();
        assert!(error.contains(message), "{message}: {error}");
    }
}

#[test]
fn each_file_can_have_its_own_unit() {
    let dir = folder();
    let config = json!({
        "train_x": ["@Xcal.csv", "@raman_train.csv"],
        "train_x_params": {"header_unit": ["nm", "cm-1"], "signal_type": ["reflectance", "absorbance"]}
    });
    let data = load(dir.path(), &config).unwrap();
    assert_eq!(data.blocks["train"].header_units, ["nm", "cm-1"]);
}
