// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! `rep_to_sources` and `rep_to_pp`: one row for each sample, with its scans side by side.
use serde_json::json;

use super::super::testing::{codes, rows, table, target};
use super::*;

/// The scans of samples with the names of `leaves`, one scan for each entry. The cell of the scan
/// `i` in column `j` is `10 i + j`. The samples whose names start with `t` are for the test.
fn scans(leaves: &[&str]) -> Dataset {
    let ids = (0..leaves.len()).map(|row| format!("scan-{row}"));
    let ids = ids.collect::<Vec<_>>();
    let ids = ids.iter().map(String::as_str).collect::<Vec<_>>();
    let parts = leaves.iter().map(|name| match name.starts_with('t') {
        true => "test",
        false => "train",
    });
    let mut data = rows(&ids, &parts.collect::<Vec<_>>());
    let cells = (0..leaves.len()).flat_map(|row| [10.0 * row as f64, 10.0 * row as f64 + 1.0]);
    let axis = Axis {
        unit: Some("nm".into()),
        places: Some(Column::of_numbers(vec![1100.0, 1200.0])),
        ..Axis::new("wavelength", 2)
    };
    data.sources = vec![Source {
        representation: Representation::Signal,
        axes: [axis].into(),
        ..table("nir", cells.collect(), 2)
    }];
    let y = leaves.iter().map(|name| name.len() as f64);
    data.target = target(vec![Column::of_numbers(y.collect::<Vec<_>>())]);
    data.target.as_mut().unwrap().names = vec!["protein".into()];
    data.task = Some(Task::Regression);
    data.metadata = IndexMap::from([
        ("leaf".to_string(), Column::Text(codes(leaves))),
        ("note".to_string(), Column::Text(codes(&ids))),
    ]);
    data
}

fn reshape(data: &Dataset, options: Value) -> Result<Reshaped> {
    let data = data.clone().check().unwrap();
    data.reshape_repetitions("rep_to_sources", &options, None)
}

fn refused(data: &Dataset, options: Value, text: &str) {
    let error = reshape(data, options).unwrap_err();
    assert!(error.contains(text), "{error}");
}

fn names(data: &Dataset) -> Vec<&str> {
    data.rows.names.iter().map(SampleName::as_str).collect()
}

fn texts(codes: &Option<Codes>) -> Vec<&str> {
    let codes = codes.as_ref().unwrap();
    let count = codes.rows().len();
    (0..count).filter_map(|row| codes.text(row)).collect()
}

fn sources(data: &Dataset) -> Vec<&str> {
    data.sources.iter().map(|source| &*source.name).collect()
}

/// The values of a scan for all the samples. A cell without a value is -1.
fn cells(data: &Dataset, scan: usize) -> Vec<Vec<f64>> {
    let rows = (0..data.len() as u32).collect::<Vec<_>>();
    let made = data.sources[scan].matrix(&rows).unwrap();
    let cell = |cell: &f64| if cell.is_nan() { -1.0 } else { *cell };
    made.iter()
        .map(|line| line.iter().map(cell).collect())
        .collect()
}

fn lines(lines: &[f64]) -> Vec<Vec<f64>> {
    let line = |line: &f64| match *line < 0.0 {
        true => vec![-1.0; 2],
        false => vec![*line, line + 1.0],
    };
    lines.iter().map(line).collect()
}

const EVEN: [&str; 6] = ["b", "aa", "b", "tt", "aa", "tt"];

#[test]
fn the_scans_of_a_sample_stand_side_by_side() {
    let mut data = scans(&EVEN);
    data.rows.unnamed = Unnamed::All;
    let made = reshape(&data, json!("leaf")).unwrap();
    assert_eq!((made.count, made.warnings), (2, Vec::<String>::new()));
    let made = made.dataset;
    assert_eq!(names(&made), ["b", "aa", "tt"]);
    assert!(made.rows.origins.is_none());
    assert_eq!(made.rows.unnamed, Unnamed::None);
    let targets = Column::of_numbers(vec![1.0, 2.0, 2.0]);
    assert_eq!(made.target.as_ref().unwrap().columns, [targets]);
    let parts = (0..3).map(|row| made.rows.partition(row));
    assert_eq!(parts.collect::<Vec<_>>(), ["train", "train", "test"]);
    let notes = Column::Text(codes(&["scan-0", "scan-1", "scan-3"]));
    assert_eq!(made.metadata["note"], notes);
    assert_eq!(sources(&made), ["rep_0", "rep_1"]);
    assert_eq!(cells(&made, 0), lines(&[0.0, 10.0, 30.0]));
    assert_eq!(cells(&made, 1), lines(&[20.0, 40.0, 50.0]));
    assert_eq!(
        made.sources[1].axes[0].places,
        data.sources[0].axes[0].places
    );
    // The scans read the numbers of the source, and no copy.
    let block = |source: &Source| match &source.values {
        Values::Numbers(parts) => parts.blocks()[0].values().as_ptr(),
        _ => panic!("numbers"),
    };
    for scan in &made.sources {
        assert_eq!(block(scan), block(&data.sources[0]));
    }

    let checked = data.clone().check().unwrap();
    let named = |step: &str, options: Value| {
        let made = checked.reshape_repetitions(step, &options, None).unwrap();
        let names = sources(&made.dataset).join(" ");
        assert!(names.starts_with(&first_scan_name(step, &options, 2).unwrap()));
        names
    };
    assert_eq!(named("rep_to_pp", json!("leaf")), "raw_rep0 raw_rep1");
    let template = json!({"column": "leaf", "pp_names": "{pp}_r{i}"});
    assert_eq!(named("rep_to_pp", template), "raw_r0 raw_r1");
    let list = json!({"column": "leaf", "source_names": ["top", "bottom"]});
    assert_eq!(named("rep_to_sources", list), "top bottom");

    // Two sources: every scan of the first one, then those of the second.
    let mut two = data.clone();
    two.sources.push(Source {
        name: "mir".into(),
        ..data.sources[0].clone()
    });
    let made = reshape(&two, json!("leaf")).unwrap();
    assert_eq!(
        sources(&made.dataset),
        ["nir_rep_0", "nir_rep_1", "mir_rep_0", "mir_rep_1"]
    );
}

#[test]
fn the_training_rows_give_the_number_of_scans() {
    // The test sample `t` has one scan, and `c` has three.
    let data = scans(&["a", "b", "a", "b", "c", "c", "c", "t"]);
    refused(&data, json!("leaf"), "samples have different numbers of repetitions: 2 for 2 sample(s), 3 for 1 sample(s); expected 2. Write `on_unequal`: `drop` or `truncate`");
    let options = |on_unequal: &str| json!({"column": "leaf", "on_unequal": on_unequal});
    // `pad` keeps every sample. The scans that `a`, `b` and `t` do not have are empty.
    let made = reshape(&data, options("pad")).unwrap();
    assert_eq!(made.count, 3);
    assert_eq!(names(&made.dataset), ["a", "b", "c", "t"]);
    assert_eq!(cells(&made.dataset, 1), lines(&[20.0, 30.0, 50.0, -1.0]));
    assert_eq!(cells(&made.dataset, 2), lines(&[-1.0, -1.0, 60.0, -1.0]));
    assert!(made.dataset.sources[2].absent_rows().is_empty());
    assert_eq!(made.warnings, ["`rep_to_sources`: `pad` leaves cells without a value for 3 sample(s) with fewer than 3 repetitions: a, b, t"]);
    let mut two = options("pad");
    two["expected_reps"] = json!(2);
    refused(&data, two, "`c` has 3 repetition(s); the model needs 2");
    // These values are refused before the counts are read.
    for (reps, text) in [(0, "`expected_reps` is 1 or more"), (-1, "integer `-1`")] {
        let options = json!({"column": "leaf", "expected_reps": reps});
        refused(&scans(&EVEN), options, text);
    }
    refused(
        &scans(&EVEN),
        options("trucnate"),
        "unknown variant `trucnate`",
    );
    refused(
        &data,
        options("truncate"),
        "`t` has 1 repetition(s); the model needs 2",
    );
    let made = reshape(&data, options("drop")).unwrap();
    assert_eq!(names(&made.dataset), ["a", "b"]);
    assert_eq!(made.warnings, ["`rep_to_sources`: `drop` left out 2 of 4 samples, 1 of them for training, which have another number of repetitions than 2: c, t"]);
    let tied = scans(&["a", "a", "b", "b", "b"]);
    refused(
        &tied,
        options("drop"),
        "as many samples have 2 repetitions as 3; write `expected_reps`",
    );
    let made = reshape(&tied, options("truncate")).unwrap();
    assert_eq!(made.count, 2);
    assert_eq!(
        made.warnings,
        ["`rep_to_sources`: `truncate` reads the first 2 repetitions; 1 sample(s) have more: b"]
    );
    let mut three = options("truncate");
    three["expected_reps"] = json!(3);
    refused(&tied, three, "`a` has 2 repetition(s); the model needs 3");
    assert_eq!(reshape(&scans(&EVEN), options("pad")).unwrap().count, 2);

    // New samples need the number of the model, whatever they have among them.
    let new = scans(&["t1", "t1", "t2", "t2", "t2"]).check().unwrap();
    let ask = |options: Value| new.reshape_repetitions("rep_to_sources", &options, Some(3));
    assert!(ask(json!("leaf"))
        .unwrap_err()
        .contains("`t1` has 2 repetition(s); the model needs 3"));
    assert_eq!(names(&ask(options("drop")).unwrap().dataset), ["t2"]);
    let padded = ask(options("pad")).unwrap().dataset;
    assert_eq!(cells(&padded, 2), lines(&[-1.0, 40.0]));
}

#[test]
fn a_sample_that_the_source_lacks_stays_absent() {
    let mut data = scans(&["a", "a", "b", "b", "b"]);
    data.sources[0].places = Places::of(vec![NONE, NONE, 2, 3, 4]);
    let options = json!({"column": "leaf", "on_unequal": "pad"});
    let made = reshape(&data, options).unwrap().dataset;
    for scan in &made.sources {
        assert_eq!(scan.absent_rows(), [0]);
    }
    assert_eq!(made.missing(2), 0);
}

#[test]
fn a_table_gets_empty_cells() {
    let mut data = scans(&["a", "b", "b"]);
    let soil = Column::Text(codes(&["clay", "sand", "loam"]));
    let axes = [Axis::new("column", 1)];
    let values = Values::Table([soil].into());
    data.sources = vec![Source::new("m", Representation::MixedTable, values, axes)];
    let options = json!({"column": "leaf", "on_unequal": "pad"});
    let made = reshape(&data, options).unwrap().dataset;
    assert_eq!((made.missing(0), made.missing(1)), (0, 1));
}

#[test]
fn a_sample_that_cannot_be_one_row_is_refused() {
    let data = scans(&EVEN);
    for (options, text) in [
        (
            json!("tree"),
            "the dataset has no metadata column `tree`; it has: leaf, note",
        ),
        (
            json!("protein"),
            "`protein` is the target; new samples do not have it",
        ),
        (json!("y"), "`y` is the target"),
        (json!(null), "give the metadata column of the sample"),
        (
            json!({"column": "leaf", "preserve_order": false}),
            "the scans keep the order of the rows",
        ),
        (
            json!({"column": "leaf", "pp_names": "{i}"}),
            "`pp_names` belongs to the other step",
        ),
        (
            json!({"column": "leaf", "source_names": ["a"]}),
            "1 names for 2 repetitions",
        ),
        (
            json!({"column": "leaf", "source_names": "scan"}),
            "need `{i}`",
        ),
        (json!({"column": "leaf", "fill": 0}), "unknown field `fill`"),
    ] {
        refused(&data, options, text);
    }
    let change = |change: &dyn Fn(&mut Dataset)| {
        let mut data = data.clone();
        change(&mut data);
        data
    };
    let lost = change(&|data| {
        let leaves = Column::Text(codes(&["b", "aa", "", "tt", "aa", "tt"]));
        data.metadata["leaf"] = leaves;
    });
    refused(
        &lost,
        json!("leaf"),
        "1 row(s) have no value in `leaf`: scan-2; each scan needs its sample",
    );
    let folds = change(&|data| data.rows.folds = Some(codes(&["f0", "f1", "f1", "", "f1", ""])));
    refused(
        &folds,
        json!("leaf"),
        "the scans of `b` have different folds (f0, f1); a sample stays on one side",
    );
    let sides = change(&|data| {
        data.rows.partitions = codes(&["train", "train", "test", "test", "train", "test"]);
    });
    refused(
        &sides,
        json!("leaf"),
        "the scans of `b` have different partitions (test, train)",
    );
    let listed = change(&|data| {
        data.listed_folds = vec![ListedFold {
            id: "f".into(),
            train: [0, 1].into(),
            validation: [2, 4].into(),
            repetition: 0,
        }];
    });
    refused(
        &listed,
        json!("leaf"),
        "the scans of `b` have different folds (train, validation)",
    );
    let origin = change(&|data| {
        let origins = codes(&["scan-0", "scan-0", "scan-2", "scan-3", "scan-4", "scan-5"]);
        data.rows.origins = Some(origins);
    });
    refused(
        &origin,
        json!("leaf"),
        "both have a scan of the origin `scan-0`",
    );
    let checked = json!({"column": "leaf", "aggregate_metadata": "validate"});
    refused(
        &data,
        checked,
        "different values in the metadata column `note`",
    );
    let dropped = json!({"column": "leaf", "aggregate_metadata": "drop"});
    let dropped = reshape(&data, dropped).unwrap().dataset;
    let leaves = Column::Text(codes(&["b", "aa", "tt"]));
    assert_eq!(
        dropped.metadata,
        IndexMap::from([("leaf".to_string(), leaves)])
    );
}

#[test]
fn a_listed_fold_keeps_its_samples() {
    let mut data = scans(&EVEN);
    data.listed_folds = vec![ListedFold {
        id: "f".into(),
        train: [1, 4].into(),
        validation: [0, 2].into(),
        repetition: 0,
    }];
    let made = reshape(&data, json!("leaf")).unwrap().dataset;
    let fold = &made.listed_folds[0];
    assert_eq!((&*fold.train, &*fold.validation), (&[1][..], &[0][..]));
}

#[test]
fn different_targets_are_said_and_a_larger_unit_stays() {
    let mut data = scans(&EVEN);
    let y = Column::of_numbers(vec![1.0, 2.0, 1.25, 2.0, 2.0, 2.0]);
    data.target.as_mut().unwrap().columns = vec![y];
    let made = reshape(&data, json!("leaf")).unwrap();
    assert_eq!(made.warnings, ["`rep_to_sources`: 1 of 3 samples have repetitions with different targets, up to 0.2500 apart; the target of the first is used"]);
    let first = made.dataset.target.as_ref().unwrap().columns[0].cell(0);
    assert_eq!(first, Cell::Number(1.0, false));

    // The units of the dataset name the samples when the step names no column.
    data.rows.units = Some(codes(&EVEN));
    data.rows.repetitions = Some(codes(&["1", "1", "2", "1", "2", "2"]));
    let made = reshape(&data, json!(null)).unwrap().dataset;
    assert!(made.rows.units.is_none());
    assert!(made.rows.repetitions.is_none());
    // Two samples of one plant.
    data.rows.units = Some(codes(&["p", "p", "p", "q", "p", "q"]));
    data.rows.repetitions = Some(codes(&["1", "2", "3", "1", "4", "2"]));
    let made = reshape(&data, json!("leaf")).unwrap().dataset;
    assert_eq!(texts(&made.rows.units), ["p", "p", "q"]);
    assert_eq!(texts(&made.rows.repetitions), ["b", "aa", "tt"]);
}

/// Numbers and booleans of the metadata are read as text, and a column of the user can be
/// named `sample_id`.
#[test]
fn metadata_cells_name_their_group() {
    let mut data = scans(&EVEN);
    let leaves = [
        (2.0, true),
        (1.0, false),
        (2.0, false),
        (7.0, true),
        (1.0, true),
        (7.0, true),
    ];
    let leaves = leaves.map(|(number, whole)| Cell::Number(number, whole));
    let leaves = Column::Mixed(leaves.into());
    data.metadata = IndexMap::from([("sample_id".to_string(), leaves)]);
    let made = reshape(&data, json!("sample_id")).unwrap().dataset;
    assert_eq!(names(&made), ["2", "1", "7"]);
}
