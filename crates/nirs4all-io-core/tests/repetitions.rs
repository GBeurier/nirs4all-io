//! `rep_to_sources` and `rep_to_pp`: one row for each sample, with its scans side by side.
use nirs4all_io_core::public_dataset::{masked_matrix_dataset_package, normalize_dataset};
use nirs4all_io_core::repetitions::{reshape_repetitions, Repetitions};
use serde_json::{json, Value};

/// The scans of samples with the names of `rows`, one scan for each entry. The cell of the scan
/// `i` in column `j` is `10 i + j`.
fn scans(rows: &[&str]) -> Value {
    let ids = (0..rows.len())
        .map(|i| format!("scan-{i}"))
        .collect::<Vec<_>>();
    let x = (0..rows.len()).map(|i| [10.0 * i as f64, 10.0 * i as f64 + 1.0]);
    let part = |name: &&str| {
        if name.starts_with('t') {
            "test"
        } else {
            "train"
        }
    };
    json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids,
        "fold_ids": vec![Value::Null; rows.len()],
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "scans",
            "sample_ids": ids,
            "sources": [{
                "name": "nir", "sample_ids": ids, "representation_id": "signal_1d",
                "axes": ["sample", "wavelength"], "feature_names": null,
                "axis_units": {"wavelength": "nm"}, "axis_coordinates": {"wavelength": [1100.0, 1200.0]},
                "array": {"dtype": "float64", "shape": [rows.len(), 2], "values": x.collect::<Vec<_>>()},
            }],
            "y": {"dtype": "float64", "shape": [rows.len()], "values": rows.iter().map(|name| name.len() as f64).collect::<Vec<_>>()},
            "groups": null,
            "partitions": {"dtype": "<U5", "shape": [rows.len()], "values": rows.iter().map(part).collect::<Vec<_>>()},
            "target_names": ["protein"], "task_type": "regression",
            "metadata": {"leaf": rows, "note": ids},
        },
    })
}

fn reshape(data: &Value, options: Value) -> Result<Repetitions, String> {
    reshape_repetitions(data, "rep_to_sources", &options, None)
}

fn refused(data: &Value, options: Value, text: &str) {
    let error = reshape(data, options).unwrap_err();
    assert!(error.contains(text), "{error}");
}

const EVEN: [&str; 6] = ["b", "aa", "b", "tt", "aa", "tt"];

#[test]
fn the_scans_of_a_sample_stand_side_by_side() {
    let mut data = scans(&EVEN);
    data["numbered_rows"] = json!(true);
    let made = reshape(&data, json!("leaf")).unwrap();
    assert_eq!((made.count, made.warnings), (2, Vec::<String>::new()));
    let record = normalize_dataset(&made.record).unwrap();
    let raw = &record["dataset"];
    assert_eq!(raw["sample_ids"], json!(["b", "aa", "tt"]));
    assert_eq!(record["origin_ids"], raw["sample_ids"]);
    assert!(record.get("numbered_rows").is_none());
    assert_eq!(raw["y"]["values"], json!([1.0, 2.0, 2.0]));
    assert_eq!(
        raw["partitions"]["values"],
        json!(["train", "train", "test"])
    );
    assert_eq!(
        raw["metadata"]["note"],
        json!(["scan-0", "scan-1", "scan-3"])
    );
    let [first, second] = raw["sources"].as_array().unwrap().as_slice() else {
        panic!("two scans");
    };
    assert_eq!(
        (&first["name"], &second["name"]),
        (&json!("rep_0"), &json!("rep_1"))
    );
    assert_eq!(
        first["array"]["values"],
        json!([[0.0, 1.0], [10.0, 11.0], [30.0, 31.0]])
    );
    assert_eq!(
        second["array"]["values"],
        json!([[20.0, 21.0], [40.0, 41.0], [50.0, 51.0]])
    );
    assert_eq!(
        second["axis_coordinates"],
        data["dataset"]["sources"][0]["axis_coordinates"]
    );

    let names = |step: &str, options: Value| {
        let made = reshape_repetitions(&data, step, &options, None).unwrap();
        let sources = made.record["dataset"]["sources"].clone();
        sources
            .as_array()
            .unwrap()
            .iter()
            .map(|source| source["name"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(names("rep_to_pp", json!("leaf")), ["raw_rep0", "raw_rep1"]);
    let template = json!({"column": "leaf", "pp_names": "{pp}_r{i}"});
    assert_eq!(names("rep_to_pp", template), ["raw_r0", "raw_r1"]);
    let list = json!({"column": "leaf", "source_names": ["top", "bottom"]});
    assert_eq!(names("rep_to_sources", list), ["top", "bottom"]);

    // Two sources: every scan of the first one, then those of the second.
    let mut two = data.clone();
    let mut other = two["dataset"]["sources"][0].clone();
    other["name"] = json!("mir");
    two["dataset"]["sources"]
        .as_array_mut()
        .unwrap()
        .push(other);
    let made = reshape(&two, json!("leaf")).unwrap();
    let sources = made.record["dataset"]["sources"].as_array().unwrap().iter();
    let sources = sources
        .map(|source| source["name"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        sources,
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
    let raw = &normalize_dataset(&made.record).unwrap()["dataset"];
    assert_eq!(raw["sample_ids"], json!(["a", "b", "c", "t"]));
    let cells = |scan: usize| raw["sources"][scan]["array"]["values"].clone();
    let none = json!([null, null]);
    assert_eq!(
        cells(1),
        json!([[20.0, 21.0], [30.0, 31.0], [50.0, 51.0], none])
    );
    assert_eq!(cells(2), json!([none, none, [60.0, 61.0], none]));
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
    assert_eq!(made.record["dataset"]["sample_ids"], json!(["a", "b"]));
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
    let new = scans(&["t1", "t1", "t2", "t2", "t2"]);
    let ask = |options: Value| reshape_repetitions(&new, "rep_to_sources", &options, Some(3));
    assert!(ask(json!("leaf"))
        .unwrap_err()
        .contains("`t1` has 2 repetition(s); the model needs 3"));
    assert_eq!(
        ask(options("drop")).unwrap().record["dataset"]["sample_ids"],
        json!(["t2"])
    );
    let padded = ask(options("pad")).unwrap().record;
    let third = &padded["dataset"]["sources"][2]["array"]["values"];
    assert_eq!(*third, json!([[null, null], [40.0, 41.0]]));
}

#[test]
fn a_sample_that_cannot_be_one_row_is_refused() {
    let data = scans(&EVEN);
    refused(
        &data,
        json!("tree"),
        "the dataset has no metadata column `tree`; it has: leaf, note",
    );
    refused(
        &data,
        json!("protein"),
        "`protein` is the target; new samples do not have it",
    );
    refused(&data, json!("y"), "`y` is the target");
    refused(&data, json!(null), "give the metadata column of the sample");
    refused(
        &data,
        json!({"column": "leaf", "preserve_order": false}),
        "the scans keep the order of the rows",
    );
    refused(
        &data,
        json!({"column": "leaf", "pp_names": "{i}"}),
        "`pp_names` belongs to the other step",
    );
    refused(
        &data,
        json!({"column": "leaf", "source_names": ["a"]}),
        "1 names for 2 repetitions",
    );
    refused(
        &data,
        json!({"column": "leaf", "source_names": "scan"}),
        "need `{i}`",
    );
    refused(
        &data,
        json!({"column": "leaf", "fill": 0}),
        "unknown field `fill`",
    );
    let change = |change: &dyn Fn(&mut Value)| {
        let mut data = data.clone();
        change(&mut data);
        data
    };
    let lost = change(&|data| data["dataset"]["metadata"]["leaf"][2] = Value::Null);
    refused(
        &lost,
        json!("leaf"),
        "1 row(s) have no value in `leaf`: scan-2; each scan needs its sample",
    );
    let folds = change(&|data| data["fold_ids"] = json!(["f0", "f1", "f1", null, "f1", null]));
    refused(
        &folds,
        json!("leaf"),
        "the scans of `b` have different folds (f0, f1); a sample stays on one side",
    );
    let sides = change(&|data| data["dataset"]["partitions"]["values"][2] = json!("test"));
    refused(
        &sides,
        json!("leaf"),
        "the scans of `b` have different partitions (test, train)",
    );
    let origin = change(&|data| data["origin_ids"][1] = json!("scan-0"));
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
    let dropped = reshape(&data, dropped).unwrap();
    assert_eq!(
        dropped.record["dataset"]["metadata"],
        json!({"leaf": ["b", "aa", "tt"]})
    );
}

#[test]
fn different_targets_are_said_and_a_larger_unit_stays() {
    let mut data = scans(&EVEN);
    data["dataset"]["y"]["values"][2] = json!(1.25);
    let made = reshape(&data, json!("leaf")).unwrap();
    assert_eq!(made.warnings, ["`rep_to_sources`: 1 of 3 samples have repetitions with different targets, up to 0.2500 apart; the target of the first is used"]);
    assert_eq!(made.record["dataset"]["y"]["values"][0], json!(1.0));

    // The relation of the record names the samples when the step names no column.
    data["dataset"]["independent_unit_ids"] = json!(EVEN);
    data["dataset"]["repetition_ids"] = json!(["1", "1", "2", "1", "2", "2"]);
    let made = reshape(&data, json!(null)).unwrap().record;
    assert!(made["dataset"].get("independent_unit_ids").is_none());
    assert!(made["dataset"].get("repetition_ids").is_none());
    // Two samples of one plant.
    data["dataset"]["independent_unit_ids"] = json!(["p", "p", "p", "q", "p", "q"]);
    data["dataset"]["repetition_ids"] = json!(["1", "2", "3", "1", "4", "2"]);
    let made = reshape(&data, json!("leaf")).unwrap().record;
    assert_eq!(
        made["dataset"]["independent_unit_ids"],
        json!(["p", "p", "q"])
    );
}

/// Numbers and booleans of the metadata are read as text, and a column of the user can be
/// named `sample_id`.
#[test]
fn metadata_cells_name_their_group() {
    let mut data = scans(&EVEN);
    data["dataset"]["metadata"] = json!({
        "sample_id": [2, 1.0, 2.0, 7, 1, 7],
        "dry": [true, false, true, null, false, null],
        "dose": [0.1, 1e300, 0.1, -0.0, 1e300, 12345678901234567_u64],
    });
    let (package, _) = masked_matrix_dataset_package(&data, "nir").unwrap();
    let frame = package.to_assembled().blocks["train"]
        .metadata
        .clone()
        .unwrap();
    let column = |name: &str| {
        let column = frame
            .columns
            .iter()
            .find(|column| column.name == name)
            .unwrap();
        column
            .values
            .iter()
            .map(|cell| cell.to_str_scalar())
            .collect::<Vec<_>>()
    };
    assert_eq!(column("sample_id"), ["2", "1", "2", "1"]);
    assert_eq!(
        column("io.sample_id"),
        ["scan-0", "scan-1", "scan-2", "scan-4"]
    );
    assert_eq!(column("dry"), ["true", "false", "true", "false"]);
    assert_eq!(column("dose")[..2], ["0.1".to_owned(), "1e+300".to_owned()]);
    let made = reshape(&data, json!("sample_id")).unwrap().record;
    assert_eq!(made["dataset"]["sample_ids"], json!(["2", "1", "7"]));
    data["dataset"]["metadata"] = json!({"dry": ["", null, null, null, null, null]});
    assert!(normalize_dataset(&data)
        .unwrap_err()
        .contains("an empty text is null"));
}
