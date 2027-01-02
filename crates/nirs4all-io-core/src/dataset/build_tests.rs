// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use dag_ml_data_core::{Codes, Matrix};
use serde_json::{json, Value};

use super::*;
use crate::dataset_item::{declare_over_files, given_arrays};
use crate::dataset_rows::DatasetRows;

/// The dataset of rows with one source of two columns, where the first one is the number of the row.
fn read(mut rows: Value) -> Result<Built> {
    if rows["sources"].is_null() {
        let first = rows["targets"][0].as_array();
        let count = rows["partitions"].as_array().or(first).map_or(4, Vec::len);
        rows["sources"] = json!([{"shape": [count, 2]}]);
    }
    let rows: DatasetRows = serde_json::from_value(rows).map_err(|error| error.to_string())?;
    let numbers = rows.sources.iter().map(|source| {
        let (rows, columns) = source.shape;
        let cells = (0..rows).flat_map(|row| (0..columns).map(move |at| (row + 10 * at) as f64));
        Matrix::new(cells.collect(), rows).unwrap()
    });
    let numbers = numbers.collect();
    rows.build(numbers)
}

fn data(rows: Value) -> Dataset {
    read(rows).expect("a dataset").dataset
}

fn refused(rows: Value) -> String {
    read(rows).expect_err("a refusal")
}

fn arrays(rows: Value, matrices: Value) -> Result<Built> {
    let rows = rows.as_object().unwrap().clone();
    given_arrays(rows, serde_json::from_value(matrices).unwrap())?.build()
}

fn names(data: &Dataset) -> Value {
    let names = data.rows.names.iter();
    names.map(|name| json!(name.as_str())).collect()
}

fn cells(column: &Column) -> Value {
    column.cells().map(|cell| cell.json()).collect()
}

fn labels(codes: &Codes) -> Value {
    cells(&Column::Text(codes.clone()))
}

fn origins(data: &Dataset) -> Value {
    (0..data.len())
        .map(|row| json!(data.rows.origin(row)))
        .collect()
}

fn groups(data: &Dataset) -> Value {
    cells(data.rows.groups.as_ref().unwrap())
}

fn target(data: &Dataset, at: usize) -> Value {
    cells(&data.target.as_ref().unwrap().columns[at])
}

/// The lines of a source, for all its rows.
fn lines(source: &Source) -> Vec<Vec<f64>> {
    let rows = (0..source.rows() as u32).collect::<Vec<_>>();
    source.matrix(&rows).unwrap().to_rows()
}

#[test]
fn each_row_needs_its_name_also_when_the_partitions_order_the_rows() {
    let rows = |names: Value| {
        json!({"partitions": {"train": [2, 0], "test": [1]}, "targets": [[1.0, 2.0, 3.0]],
               "sample_ids": names, "sources": [{"shape": [3, 2]}]})
    };
    assert_eq!(
        names(&data(rows(json!(["a", "b", "c"])))),
        json!(["c", "a", "b"])
    );
    for (names, expected) in [
        (
            json!(["a", "b"]),
            "3 samples need one sample id each, got 2",
        ),
        (
            json!(["a", "a", "b"]),
            "the sample id 'a' is on several rows",
        ),
        (json!([1, 2, "1"]), "the sample id '1' is on several rows"),
        (json!(["a", " ", "b"]), "1 of 3 rows have no sample id"),
        (json!(["a", "b", null]), "1 of 3 rows have no sample id"),
    ] {
        let found = refused(rows(names));
        assert!(found.contains(expected), "{found}");
    }
}

#[test]
fn rows_without_a_partition_train_and_have_their_numbers_as_names() {
    let built = read(json!({"name": "wheat", "targets": [[1.5, 2.5, 3.5]]})).unwrap();
    let data = &built.dataset;
    assert_eq!(
        (&*data.name, names(data)),
        ("wheat", json!(["s0", "s1", "s2"]))
    );
    assert_eq!(data.rows.unnamed, Unnamed::All);
    assert!(data.rows.origins.is_none());
    assert_eq!(
        labels(&data.rows.partitions),
        json!(["train", "train", "train"])
    );
    assert_eq!(target(data, 0), json!([1.5, 2.5, 3.5]));
    let made = data.target.as_ref().unwrap();
    assert_eq!((&*made.names[0], made.names_from), ("y", NamesFrom::Nobody));
    assert_eq!((data.task, built.warnings.len()), (None, 0));
    built.dataset.check().expect("a dataset for a run");
}

#[test]
fn the_rows_go_by_partition_in_the_order_of_the_partitions() {
    let data = data(json!({
        "partitions": {"test": [3, 1], "train": [0, 2]}, "targets": [[0.5, 1.5, 2.5, 3.5]], "metadata": {"lot": ["a", "b", "c", "d"]},
    }));
    assert_eq!(data.sources[0].places, Places::At([3, 1, 0, 2].into()));
    assert_eq!(
        lines(&data.sources[0]),
        [[3.0, 13.0], [1.0, 11.0], [0.0, 10.0], [2.0, 12.0]]
    );
    assert_eq!(
        labels(&data.rows.partitions),
        json!(["test", "test", "train", "train"])
    );
    assert_eq!(target(&data, 0), json!([3.5, 1.5, 0.5, 2.5]));
    assert_eq!(cells(&data.metadata["lot"]), json!(["d", "b", "a", "c"]));
    assert_eq!(names(&data), json!(["s0", "s1", "s2", "s3"]));
}

#[test]
fn a_partition_with_another_name_is_apart() {
    let data = data(json!({
        "partitions": ["train", "other", "train", "other", "test"], "targets": [[0.5, 1.5, 2.5, 3.5, 4.5]], "metadata": {"lot": ["a", "b", "c", "d", "e"]},
        "folds": [[[0], [2]]],
    }));
    let other = &data.domains["other"];
    assert_eq!(other.mode, DomainMode::Partition);
    assert_eq!(*other.names, [Name::from("other:0"), "other:1".into()]);
    assert_eq!(labels(&other.origins), json!(["s1", "s3"]));
    assert_eq!(lines(&other.sources[0]), [[1.0, 11.0], [3.0, 13.0]]);
    assert_eq!(
        (names(&data), cells(&data.metadata["lot"])),
        (json!(["s0", "s2", "s4"]), json!(["a", "c", "e"]))
    );
    assert_eq!(target(&data, 0), json!([0.5, 2.5, 4.5]));
    assert_eq!(
        data.listed_folds,
        [ListedFold {
            id: "fold0".into(),
            train: [0].into(),
            validation: [1].into(),
            repetition: 0,
        }]
    );
}

/// A transfer method refuses the rows whose sample the run has too.
#[test]
fn a_row_apart_has_the_sample_that_the_run_knows() {
    for (samples, origin) in [
        (["a", "b", "b"], "s2"),
        (["b", "b", "b"], "s0"),
        (["a", "b", "c"], "b"),
    ] {
        let data = data(json!({
            "partitions": ["train", "slave", "test"], "identity": {"sample_id": "plot"}, "metadata": {"plot": samples},
        }));
        let origins = labels(&data.domains["slave"].origins);
        assert_eq!(origins, json!([origin]), "{samples:?}");
    }
    let data = data(json!({
        "partitions": ["train", "slave", "train"], "repetition": "plot", "metadata": {"plot": ["a", "b", "b"]},
    }));
    assert_eq!(labels(&data.domains["slave"].origins), json!(["b"]));
    assert_eq!(origins(&data), json!(["a", "b"]));
}

#[test]
fn targets_without_a_task_are_measured_values_or_the_text_of_classes() {
    let y = |cells: Value| target(&data(json!({"targets": [cells]})), 0);
    assert_eq!(y(json!([1, 2, 3])), json!([1.0, 2.0, 3.0]));
    assert_eq!(y(json!(["b", "aa", "b"])), json!(["b", "aa", "b"]));
    let narrow = data(json!({"targets": [[0.1, null]], "target_dtype": "float32"}));
    assert_eq!(target(&narrow, 0), json!([f64::from(0.1_f32), null]));
    let two = data(json!({"targets": [[1.5, 2.5], [3, 4]]}));
    assert_eq!(target(&two, 1), json!([3.0, 4.0]));
    assert_eq!(
        two.target.unwrap().names,
        [Name::from("y0"), Name::from("y1")]
    );
    assert!(refused(json!({"targets": [[9007199254740993_i64, 1]]})).contains("beyond 2**53"));
    // A measured target keeps its numbers beside classes.
    let both = data(json!({"targets": [[2.5, 1.25, 4.0], ["z", "a", null]]}));
    assert_eq!(target(&both, 0), json!([2.5, 1.25, 4.0]));
    assert_eq!(target(&both, 1), json!(["z", "a", null]));
}

#[test]
fn a_declared_task_reads_the_targets() {
    let y = |task: &str, cells: Value| {
        let data = data(json!({"targets": [cells], "task_type": task}));
        (target(&data, 0), data.task)
    };
    assert_eq!(
        y("regression", json!(["1.5", "2"])),
        (json!([1.5, 2.0]), Some(Task::Regression))
    );
    assert_eq!(
        y("binary", json!([0.0, 1.0])),
        (json!([0, 1]), Some(Task::Classification))
    );
    assert_eq!(
        y("classification", json!([0.5, 1.0])).0,
        json!(["0.5", "1.0"])
    );
    assert_eq!(y("multiclass", json!(["9", "5"])).0, json!(["9", "5"]));
    assert!(
        refused(json!({"targets": [[1]], "task_type": "clustering"})).contains("Unknown task_type")
    );
    let mut words = json!({"targets": [["1.5", "<LOD", "2.5"]], "task_type": "regression"});
    let built = read(words.clone()).unwrap();
    assert!(built.warnings[0].contains("<LOD"));
    assert_eq!(target(&built.dataset, 0), json!([1.5, null, 2.5]));
    words["refuse_missing"] = json!(true);
    assert!(refused(words).contains("<LOD"));
}

#[test]
fn a_target_that_nobody_measured_has_no_value() {
    let holes = data(json!({"targets": [[null, 2.5, null]]}));
    assert_eq!(target(&holes, 0), json!([null, 2.5, null]));
    let short = data(json!({"partitions": ["train", "train", "test"], "targets": [["a", "b"]]}));
    assert_eq!(target(&short, 0), json!(["a", "b", null]));
    assert!(refused(json!({"targets": [[null, null]]})).contains("only NaN or empty values"));
}

#[test]
fn targets_and_metadata_are_paired_with_whole_partitions() {
    let parts = json!(["train", "train", "test"]);
    let targets = refused(json!({"partitions": parts, "targets": [[1.5]]}));
    assert!(
        targets.contains("The targets have 1 rows for 2 + 1 samples"),
        "{targets}"
    );
    let metadata = refused(json!({"partitions": parts, "metadata": {"lot": ["a"]}}));
    assert!(metadata.contains("The metadata have 1 rows for 2 + 1 samples"));
    let short = data(json!({"partitions": parts, "metadata": {"lot": ["a", "b"]}}));
    assert_eq!(cells(&short.metadata["lot"]), json!(["a", "b", null]));
}

#[test]
fn a_column_that_names_each_row_gives_the_names() {
    let parts = json!(["train", "train", "test"]);
    let given = |rows: Value| names(&data(rows));
    assert_eq!(
        given(json!({"partitions": parts, "metadata": {"sample_id": ["a", "b", "c"]}})),
        json!(["a", "b", "c"])
    );
    assert_eq!(
        given(json!({"partitions": parts, "metadata": {"sample_id": ["a", "a", "c"]}})),
        json!(["s0", "s1", "s2"])
    );
    let both = data(
        json!({"partitions": parts, "metadata": {"leaf": ["a", "a", "c"], "scan": [4, 5, 6]}, "identity": {"sample_id": "leaf", "observation_id": "scan"}}),
    );
    assert_eq!(
        (names(&both), origins(&both)),
        (json!(["4", "5", "6"]), json!(["a", "a", "c"]))
    );
    assert_eq!(both.scans.repetition.as_deref(), Some("leaf"));
    assert_eq!(both.declared.observation_id.as_deref(), Some("scan"));
    assert_eq!(
        given(
            json!({"partitions": parts, "sample_ids": ["x", "y", "z"], "metadata": {"sample_id": ["a", "b", "c"]}})
        ),
        json!(["x", "y", "z"])
    );
    assert_eq!(
        given(json!({"partitions": parts, "sample_ids": [0, 1, 2]})),
        json!(["0", "1", "2"])
    );
}

#[test]
fn sample_names_need_exact_whole_numbers_or_text() {
    for id in [json!(2.5), json!(true), json!(9007199254740992.0)] {
        let rows = json!({"sample_ids": [id, 1, "two"], "targets": [[1, 2, 3]]});
        assert!(refused(rows).contains("sample_ids"));
    }
    let rows = json!({"sample_ids": [9007199254740993_u64, 1.0, "two"], "targets": [[1, 2, 3]]});
    assert_eq!(names(&data(rows)), json!(["9007199254740993", "1", "two"]));
}

/// One row without a name leaves the others without theirs: the user reads why.
#[test]
fn a_missing_name_is_told() {
    let rows = |names: Value| {
        let rows = json!({"partitions": ["train", "train", "test"], "metadata": {"sample_ids": names}, "identity": {"sample_id": "sample_ids"}});
        read(rows).unwrap()
    };
    for given in [
        json!(["a", null, "c"]),
        json!(["a", "nan", "c"]),
        json!(["a", " ", "c"]),
    ] {
        let built = rows(given);
        assert_eq!(names(&built.dataset), json!(["s0", "s1", "s2"]));
        let told = "1 of 3 rows have no name in 'sample_ids'";
        assert!(
            built.warnings.len() == 1 && built.warnings[0].starts_with(told),
            "{:?}",
            built.warnings
        );
    }
    for given in [json!(["a", "b", "c"]), json!([null, null, null])] {
        assert!(rows(given).warnings.is_empty());
    }
}

#[test]
fn a_sample_id_that_names_specimens_is_the_repetition() {
    let rows = |lots: Value| json!({"partitions": ["train", "train", "test"], "metadata": {"leaf": lots}, "identity": {"sample_id": "leaf"}});
    let scans = data(rows(json!(["a", "a", "b"])));
    assert_eq!(scans.scans.repetition.as_deref(), Some("leaf"));
    let built = read(rows(json!(["a", "b", "a"]))).unwrap();
    assert!(built.dataset.scans.repetition.is_none());
    let told = "1 name(s) of 'leaf' are in the training data and in the test";
    assert!(built.warnings.len() == 1 && built.warnings[0].starts_with(told));
    // The rows of a partition without metadata are no scans of one specimen.
    let short = data(
        json!({"partitions": ["train", "test", "test"], "metadata": {"leaf": ["a"]}, "identity": {"sample_id": "leaf"}}),
    );
    assert!(short.scans.repetition.is_none());
}

#[test]
fn repeated_sample_id_names_the_specimen_unless_the_user_gave_names() {
    let mut rows = json!({"partitions": ["train", "train", "test"], "metadata": {"sample_id": ["L2", "L2", "L3"]}});
    let scans = data(rows.clone());
    assert_eq!(scans.scans.repetition.as_deref(), Some("sample_id"));
    assert_eq!(origins(&scans), json!(["L2", "L2", "L3"]));
    rows["sample_ids"] = json!(["x", "y", "z"]);
    let built = read(rows).unwrap();
    assert!(built.dataset.scans.repetition.is_none());
    assert_eq!(origins(&built.dataset), json!(["x", "y", "z"]));
    let told = "The names in `sample_ids` take precedence";
    assert!(built.warnings.iter().any(|text| text.starts_with(told)));

    let shared = json!({"partitions": ["train", "train", "test"], "metadata": {"sample_id": ["L2", "L1", "L2"]}});
    let shared = read(shared).unwrap();
    assert!(shared.dataset.scans.repetition.is_none());
    let told = "1 name(s) of 'sample_id'";
    assert!(shared.warnings.iter().any(|text| text.starts_with(told)));
}

#[test]
fn a_scan_without_its_sample_is_alone() {
    let data = data(
        json!({"targets": [[1.5, 2.5, 3.5]], "metadata": {"leaf": [1, null, 1]}, "repetition": "leaf"}),
    );
    assert_eq!(origins(&data), json!(["1", "s1 without leaf", "1"]));
    let absent =
        refused(json!({"targets": [[1.5]], "metadata": {"leaf": [1]}, "repetition": "lot"}));
    assert!(
        absent.contains("no metadata column `lot`. Its columns: leaf"),
        "{absent}"
    );
    assert!(refused(json!({"targets": [[1.5]], "repetition": "lot"})).contains("Its columns: none"));
}

#[test]
fn rows_without_a_group_are_one_block_of_their_partition() {
    let built = read(json!({
        "partitions": ["train", "train", "val", "test", "test"], "metadata": {"lot": ["a", null, "", null, "b"]}, "groups": "lot",
    }));
    let built = built.unwrap();
    assert_eq!(
        groups(&built.dataset),
        json!([
            "a",
            "train rows without lot",
            "train rows without lot",
            "test rows without lot",
            "b"
        ])
    );
    let told = "2 of 3 training rows have no label in 'lot'";
    assert!(built.warnings.len() == 1 && built.warnings[0].starts_with(told));
    // A `group_id` names the groups too, and only the training rows need a label.
    let held = json!({"partitions": ["train", "test"], "metadata": {"lot": [1, null]}, "identity": {"group_id": "lot"}});
    let held = read(held).unwrap();
    assert_eq!(groups(&held.dataset), json!(["1", "test rows without lot"]));
    assert!(held.warnings.is_empty());
}

#[test]
fn the_groups_of_an_array_follow_the_rows_of_a_chosen_partition() {
    let x = json!([[[1, 2], [3, 4], [5, 6]]]);
    let rows = json!({"groups": [1, null, 3], "partitions": {"train": [2, 1], "test": [0]}});
    let built = arrays(rows, x.clone()).unwrap();
    assert_eq!(
        groups(&built.dataset),
        json!(["3", "train rows without groups", "1"])
    );
    assert_eq!(
        lines(&built.dataset.sources[0]),
        [[5.0, 6.0], [3.0, 4.0], [1.0, 2.0]]
    );
    assert!(built.warnings[0].starts_with("1 of 2 training rows have no label in 'groups'"));
    let column = json!({"groups": "plot", "metadata": {"plot": ["b", "a", "b"]}});
    let values = json!({"groups": ["b", "a", "b"]});
    for rows in [column, values] {
        let built = arrays(rows, x.clone()).unwrap();
        assert_eq!(groups(&built.dataset), json!(["b", "a", "b"]));
    }
}

#[test]
fn a_row_without_an_independent_unit_counts_alone() {
    let mut rows = json!({"targets": [[1.5, 2.5, 3.5]], "metadata": {"plot": ["p", null, "p"]}, "independent_unit_ids": "plot"});
    let built = read(rows.clone()).unwrap();
    let units = built.dataset.rows.units.as_ref().unwrap();
    assert_eq!(labels(units), json!(["p", "s1 without plot", "p"]));
    let scans = built.dataset.rows.repetitions.as_ref().unwrap();
    assert_eq!(labels(scans), json!(["s0", "s1", "s2"]));
    assert_eq!(built.warnings.len(), 1);
    // A column that gives the units and the groups is told once.
    rows["groups"] = json!("plot");
    assert_eq!(read(rows).unwrap().warnings, built.warnings);
}

#[test]
fn a_copy_has_the_target_the_metadata_and_the_group_of_its_row() {
    let data = data(json!({
        "partitions": ["train", "train", "test", "train", "train"], "copies": [1, 0], "targets": [["a", "b", "c"]], "metadata": {"lot": ["l", "m", "n"]}, "groups": "lot",
    }));
    assert_eq!(
        names(&data),
        json!(["s0", "s1", "s2", "s1:copy0", "s0:copy1"])
    );
    assert_eq!(origins(&data), json!(["s0", "s1", "s2", "s1", "s0"]));
    let copied = (0..5).map(|row| data.rows.copied(row)).collect::<Vec<_>>();
    assert_eq!(copied, [None, None, None, Some(1), Some(0)]);
    assert_eq!(target(&data, 0), json!(["a", "b", "c", "b", "a"]));
    assert_eq!(groups(&data), json!(["l", "m", "n", "m", "l"]));
    // The numbers of a copy are its own.
    assert_eq!(data.sources[0].line(3), Some(3));
    let clash = json!({"partitions": ["train", "train", "train"], "copies": [0], "sample_ids": ["a", "a:copy0", "b"]});
    assert!(refused(clash).contains("'a:copy0' is the one that a copy of a row gets"));
    let absent = json!({"partitions": ["train", "train"], "copies": [5]});
    assert!(refused(absent).contains("copies the row 5"));
}

#[test]
fn the_columns_of_a_source_are_positions_in_a_unit_or_names() {
    let source = |headers: Value, unit: Value| {
        let rows = json!({"sources": [{"shape": [2, 2], "headers": headers, "unit": unit}]});
        data(rows).sources.remove(0)
    };
    let features = |source: &Source| {
        let names = source.features.as_ref();
        names.map(|names| names.iter().map(ToString::to_string).collect::<Vec<_>>())
    };
    let named = |names: [&str; 2]| Some(names.map(str::to_owned).to_vec());
    let bands = source(json!(["1000", "1010.5"]), json!("nm"));
    let (unit, places) = bands.axes[0].positions().unwrap();
    assert_eq!((&**unit, &**places), ("nm", &[1000.0, 1010.5][..]));
    assert_eq!((&*bands.name, features(&bands)), ("spectra", None));
    let names = source(json!(["1000", "1010.5"]), Value::Null);
    assert_eq!(features(&names), named(["1000", "1010.5"]));
    assert!(names.axes[0].unit.is_none() && names.axes[0].places.is_none());
    let words = source(json!(["a", "b"]), json!("nm"));
    assert_eq!(features(&words), named(["a", "b"]));
    for unclear in [json!(["a", "a"]), json!(["a", ""]), Value::Null] {
        assert_eq!(features(&source(unclear, Value::Null)), None);
    }
    let several = |names: [Value; 2]| {
        let sources = names.map(|name| json!({"name": name, "shape": [2, 1]}));
        let data = data(json!({"sources": sources}));
        let names = data.sources.iter().map(|source| source.name.to_string());
        names.collect::<Vec<_>>()
    };
    assert_eq!(
        several([json!("nir"), json!("markers")]),
        ["nir", "markers"]
    );
    assert_eq!(
        several([json!("nir"), Value::Null]),
        ["source_0", "source_1"]
    );
    assert!(
        refused(json!({"sources": [{"shape": [2, 1]}, {"shape": [3, 1]}]}))
            .contains("same number of rows, got [2, 3]")
    );
    assert!(refused(json!({"sources": []})).contains("add samples first"));
}

#[test]
fn a_row_without_a_line_in_a_source_stays_absent() {
    let data = data(json!({
        "partitions": {"train": [2, 0], "test": [1]}, "sources": [{"name": "nir", "shape": [3, 2], "absent": [2], "signal": "absorbance"}],
    }));
    let source = &data.sources[0];
    assert_eq!(source.absent_rows(), [0]);
    assert_eq!((source.line(1), source.line(2)), (Some(0), Some(1)));
    assert_eq!(source.signal, Some(SignalType::Absorbance));
}

#[test]
fn folds_have_the_rows_of_the_dataset() {
    let folds = |folds: Value, names: Value| {
        read(json!({"targets": [[1.5, 2.5, 3.5]], "sample_ids": names, "folds": folds}))
    };
    let fold = |id: &str, train: &[u32], validation: &[u32]| ListedFold {
        id: id.into(),
        train: train.into(),
        validation: validation.into(),
        repetition: 0,
    };
    let built = folds(json!([[[0, 1], [2]], [[1], []], [[2], [0]]]), Value::Null).unwrap();
    assert_eq!(
        built.dataset.listed_folds,
        [fold("fold0", &[0, 1], &[2]), fold("fold1", &[2], &[0])]
    );
    let left = "1 of 3 folds attached to the dataset have no validation rows and are left out.";
    assert!(
        built.warnings.iter().any(|warning| warning == left),
        "{:?}",
        built.warnings
    );
    let named = folds(json!([[["a"], ["b"]]]), json!(["a", "b", "c"])).unwrap();
    assert_eq!(named.dataset.listed_folds, [fold("fold0", &[0], &[1])]);
    let numbers = folds(json!([[[10], ["12"]]]), json!([10, 11, 12])).unwrap();
    assert_eq!(numbers.dataset.listed_folds, [fold("fold0", &[0], &[2])]);
    let given = json!([{"fold_id": "a", "train_sample_ids": ["s0", "s1"], "validation_sample_ids": ["s2"]}]);
    let given = folds(given, Value::Null).unwrap();
    assert_eq!(given.dataset.listed_folds, [fold("a", &[0, 1], &[2])]);
    for (rows, told) in [
        (
            json!([[[0, 1, 2], []]]),
            "None of the 1 folds attached to the dataset has validation rows",
        ),
        (
            json!([[[0], [77, 78]]]),
            "The fold 0 attached to the dataset has 2 rows that the dataset does not have, as 77",
        ),
        (json!([[["s0"], ["s9"]]]), "as s9: write the names"),
    ] {
        let refused = folds(rows, Value::Null).unwrap_err();
        assert!(refused.contains(told), "{refused}");
    }
}

#[test]
fn an_aggregate_joins_amounts_by_the_mean_and_classes_by_the_vote() {
    let how = |targets: Value, task: Value, more: Value| {
        let mut how = json!({"column": "lot"});
        how.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        let rows = json!({"targets": [targets], "task_type": task, "metadata": {"lot": ["a", "b", "c", "d"]}, "aggregate": how});
        data(rows).scans.aggregate.unwrap()
    };
    let none = || json!({});
    let amounts = how(json!([1.5, 2.5, 3.5, 4.5]), Value::Null, none());
    assert_eq!(amounts.method, AggregateMethod::Mean);
    let classes = how(json!(["a", "b", "a", "b"]), Value::Null, none());
    assert_eq!(classes.method, AggregateMethod::Vote);
    let declared = how(json!([1.0, 0.0, 1.0, 0.0]), json!("regression"), none());
    assert_eq!(declared.method, AggregateMethod::Mean);
    let given = json!({"method": "median", "exclude_outliers": true});
    let given = how(json!([1.5, 2.5, 3.5, 4.5]), Value::Null, given);
    let expected = Aggregate {
        column: "lot".into(),
        method: AggregateMethod::Median,
        exclude_outliers: true,
    };
    assert_eq!(given, expected);

    let warnings = |aggregate: Value| {
        read(json!({"targets": [[1.5, 2.5]], "aggregate": aggregate}))
            .unwrap()
            .warnings
    };
    // A dataset in memory writes its settings, also those that nobody set.
    let unset = json!({"column": null, "method": null, "exclude_outliers": false});
    assert_eq!(warnings(unset), Vec::<String>::new());
    let asked = warnings(json!({"method": "median"}));
    assert!(asked[0].contains("names no column"), "{asked:?}");
}

#[test]
fn a_column_that_the_dataset_keeps_for_itself_is_left_out() {
    let rows =
        json!({"targets": [[1.5, 2.5]], "metadata": {"partition": ["a", "b"], "lot": ["a", "b"]}});
    let built = read(rows).unwrap();
    assert_eq!(built.dataset.metadata.keys().collect::<Vec<_>>(), ["lot"]);
    assert!(built.warnings[0].contains("`partition` is left out"));
}

#[test]
fn unpaired_values_are_refused() {
    for values in [json!([1, 2]), json!([1, 2, 3, 4])] {
        for options in [
            json!({"targets":[values]}),
            json!({"metadata":{"lot":values}}),
            json!({"metadata":{"__sample_weight__":values}}),
            json!({"groups":values}),
            json!({"sample_ids":values}),
            json!({"targets":[[1,2,3],values]}),
        ] {
            for parts in [json!(["train"]), json!({"train":[2,1,0]})] {
                let mut rows = options.clone();
                rows["sources"] = json!([{"shape":[3,1]}]);
                rows["partitions"] = parts;
                assert!(read(rows.clone()).is_err(), "{rows}");
            }
        }
    }
}

#[test]
fn a_matrix_alone_is_a_dataset() {
    let built = arrays(json!({}), json!([[[1.5, null], [3, 4]]])).unwrap();
    assert_eq!(built.dataset.name, "array_dataset");
    let source = &built.dataset.sources[0];
    assert_eq!(source.places, Places::Same);
    let lines = lines(source);
    assert!(lines[0][0] == 1.5 && lines[0][1].is_nan());
    let given = json!({"partitions": ["test"]});
    let test = arrays(given, json!([[[1], [2]]])).unwrap().dataset;
    assert_eq!(labels(&test.rows.partitions), json!(["test", "test"]));
}

#[test]
fn a_refusal_of_arrays_names_what_is_wrong() {
    let x = json!([[[1, 2], [3, 4], [5, 6]]]);
    for (rows, matrices, expected) in [
        (
            json!({}),
            json!([[[1, 2], [3]]]),
            "2 columns in its first row and 1 in the row 1",
        ),
        (json!({}), json!([[]]), "is empty"),
        (
            json!({"sources": [{}, {}]}),
            x.clone(),
            "2 sources need one matrix each, got 1",
        ),
        (
            json!({"sources": [{"headers": [1]}]}),
            x.clone(),
            "1 positions or names for 2 columns",
        ),
        (
            json!({"groups": ["a"]}),
            x.clone(),
            "`groups` has 1 values for 3 rows",
        ),
        (
            json!({"colour": "red"}),
            x.clone(),
            "unknown field `colour`",
        ),
        (
            json!({"targets": [[1, 2, 3]], "target_names": ["a", "b"]}),
            x.clone(),
            r#"1 targets need one name each, got ["a","b"]"#,
        ),
        (
            json!({"targets": [[1, 2, 3], [4, 5, 6]], "target_names": ["a", "a"]}),
            x,
            r#"2 targets need one name each, got ["a","a"]"#,
        ),
    ] {
        let found = arrays(rows, matrices).unwrap_err();
        assert!(found.contains(expected), "{found}");
    }
}

#[test]
fn what_a_user_declares_goes_over_the_rows_of_a_file() {
    let file = json!({"name": "file", "targets": [[1, 2, 3]], "metadata": {"plot": ["a", "a", "b"]}, "folds": [[[0], [1]]], "folds_by_row": true});
    let x = serde_json::from_value(json!([[[1], [2], [3]]])).unwrap();
    let mut rows = given_arrays(file.as_object().unwrap().clone(), x).unwrap();
    let refused = declare_over_files(
        &mut rows,
        json!({"sources": []}).as_object().unwrap().clone(),
    );
    assert!(refused
        .unwrap_err()
        .contains("the files give the `sources`"));
    let more = json!({"task_type": "classification", "repetition": "plot", "metadata": {"site": ["x", "y", "z"]}, "sample_ids": [2, 1, 0], "folds": [[[2], [0]]]});
    declare_over_files(&mut rows, more.as_object().unwrap().clone()).unwrap();
    let data = rows.build().unwrap().dataset;
    assert_eq!(data.scans.repetition.as_deref(), Some("plot"));
    assert_eq!(origins(&data), json!(["a", "a", "b"]));
    assert_eq!((&*data.name, target(&data, 0)), ("file", json!([1, 2, 3])));
    assert_eq!(data.metadata.keys().collect::<Vec<_>>(), ["plot", "site"]);
    // These folds have names, and those of the file had numbers.
    let fold = &data.listed_folds[0];
    assert_eq!((&*fold.train, &*fold.validation), (&[0][..], &[2][..]));
}

/// The numbers that a host lends are read where they are.
#[test]
fn the_numbers_are_not_copied() {
    let rows: DatasetRows = serde_json::from_value(
        json!({"sources": [{"shape": [3, 2]}], "partitions": {"train": [0, 1], "test": [2]}}),
    )
    .unwrap();
    let numbers = Matrix::new((0..6).map(f64::from).collect(), 3).unwrap();
    let start = numbers.values().as_ptr();
    let data = rows.build(vec![numbers]).unwrap().dataset;
    let read = data.sources[0].matrix(&[0, 1]).unwrap();
    assert_eq!(read.values().as_ptr(), start);
}
