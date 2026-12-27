// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Files with the scans of each instrument, joined by the name of the sample.

use nirs4all_io::api::{load_assembled, load_rows, Input, LoadLimits};
use nirs4all_io::core::dataset_rows::Partitions;
use nirs4all_io::core::file_rows::FileRows;
use serde_json::{json, Map, Value};

const FILES: [(&str, &str); 7] = [
    (
        "MIR.csv",
        "sample_id,rep,1000,1100\nS1,1,0.1,0.2\nS1,2,0.3,0.4\nS2,1,0.5,0.6\nS2,2,0.7,0.8\n",
    ),
    (
        "MIRt.csv",
        "sample_id,rep,1000,1100\nS3,1,0.9,1.0\nS3,2,1.1,1.2\n",
    ),
    (
        "RAMAN.csv",
        "sample_id,rep,500\nS2,3,6\nS2,1,4\nS2,2,5\nS1,1,1\nS1,2,2\nS1,3,9\n",
    ),
    ("RAMANt.csv", "sample_id,rep,500\nS3,1,7\nS3,2,8\nS3,3,12\n"),
    ("Y.csv", "sample_id,protein\nS3,30\nS1,10\nS2,20\nS9,90\n"),
    ("M.csv", "sample_id,site\nS1,n\nS2,s\nS3,n\n"),
    ("SHORT.csv", "sample_id,rep,500\nS1,2,2\nS1,3,9\nS2,1,4\n"),
];

/// A configuration in a folder with the files. `more` completes it or replaces its keys.
fn config(folder: &std::path::Path, more: Value) -> Value {
    for (name, text) in FILES {
        std::fs::write(folder.join(name), text).unwrap();
    }
    let path = |name: &str| json!(folder.join(name));
    let mut config = json!({
        "name": "scans",
        "global_params": {"delimiter": ","},
        "sources": [
            {"name": "MIR", "train_x": path("MIR.csv"), "test_x": path("MIRt.csv")},
            {"name": "RAMAN", "train_x": path("RAMAN.csv"), "test_x": path("RAMANt.csv")}
        ],
        "shared_targets": {"path": path("Y.csv")},
        "shared_metadata": {"path": path("M.csv")}
    });
    for (key, value) in more.as_object().cloned().unwrap_or_default() {
        config[key] = value;
    }
    config
}

fn load(config: Value) -> Result<FileRows, String> {
    let read = load_rows(
        &Input::Spec(config),
        None,
        None,
        LoadLimits::default(),
        vec![],
    );
    read.map_err(|error| error.message)
}

fn read(more: Value) -> Result<FileRows, String> {
    let folder = tempfile::tempdir().unwrap();
    load(config(folder.path(), more))
}

fn joined(join: &str) -> FileRows {
    read(json!({"repetitions": {"sample": "sample_id", "repetition": "rep", "join": join}}))
        .unwrap()
}

fn ids(read: &FileRows) -> Vec<&str> {
    let ids = read.rows.sample_ids.as_ref().unwrap().iter();
    ids.map(|id| id.as_str().unwrap()).collect()
}

fn names(read: &FileRows) -> Vec<&str> {
    let sources = read.rows.sources.iter();
    sources
        .map(|source| source.name.as_deref().unwrap())
        .collect()
}

#[test]
fn a_mean_of_the_scans_gives_one_row_to_each_sample() {
    let read = joined("mean");
    assert_eq!(ids(&read), ["S1", "S2", "S3"]);
    assert_eq!(
        read.rows.partitions,
        Partitions::Named(vec!["train".into(), "train".into(), "test".into()])
    );
    assert_eq!(read.rows.targets, [[json!(10), json!(20), json!(30)]]);
    assert_eq!(read.rows.metadata["site"], json!(["n", "s", "n"]));
    let near = |cells: &[f64], expected: &[f64]| {
        assert!(
            cells
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-12),
            "{cells:?}"
        );
    };
    near(&read.matrices[0], &[0.2, 0.3, 0.6, 0.7, 1.0, 1.1]);
    assert_eq!(read.matrices[1], [4.0, 5.0, 9.0]);
    assert_eq!(
        read.rows.sources[0].headers,
        Some(vec!["1000".into(), "1100".into()])
    );
    assert_eq!(joined("median").matrices[1], [2.0, 5.0, 8.0]);
}

#[test]
fn columns_and_combinations_follow_the_names_of_the_repetitions() {
    let columns = joined("columns");
    assert_eq!(
        names(&columns),
        ["MIR_1", "MIR_2", "RAMAN_1", "RAMAN_2", "RAMAN_3"]
    );
    assert_eq!(columns.matrices[2], [1.0, 4.0, 7.0]);
    assert_eq!(columns.matrices[4], [9.0, 6.0, 12.0]);

    let combinations = joined("combinations");
    assert_eq!(
        combinations.rows.independent_unit_ids.as_deref(),
        Some("sample")
    );
    assert_eq!(ids(&combinations).len(), 18);
    assert_eq!(
        ids(&combinations)[..4],
        [
            "S1:MIR_1+RAMAN_1",
            "S1:MIR_1+RAMAN_2",
            "S1:MIR_1+RAMAN_3",
            "S1:MIR_2+RAMAN_1"
        ]
    );
    assert_eq!(
        combinations.matrices[1][..7],
        [1.0, 2.0, 9.0, 1.0, 2.0, 9.0, 4.0]
    );
    assert_eq!(combinations.rows.targets[0][5], json!(10));
}

/// 27 rows have the same target, and the 4 targets of the samples are still numbers to predict.
#[test]
fn the_rows_of_a_sample_do_not_make_its_target_a_class() {
    let table = |samples: &[&str], header: &str, cells: usize| {
        let row = |sample: &&str| {
            (1..=cells)
                .map(|rep| format!("{sample},{rep},{rep}.5\n"))
                .collect::<String>()
        };
        format!(
            "sample_id,rep,{header}\n{}",
            samples.iter().map(row).collect::<String>()
        )
    };
    let folder = tempfile::tempdir().unwrap();
    let path = |name: &str| json!(folder.path().join(name));
    let write = |name: &str, text: String| std::fs::write(folder.path().join(name), text).unwrap();
    for name in ["A", "B", "C"] {
        write(name, table(&["S1", "S2", "S3", "S4"], "500", 3));
    }
    write(
        "Y.csv",
        "sample_id,water\nS1,0.12\nS2,0.35\nS3,0.41\n".into(),
    );
    let source = |name: &str| json!({"name": name, "train_x": path(name)});
    let read = load(json!({
        "sources": [source("A"), source("B"), source("C")], "shared_targets": path("Y.csv"),
        "global_params": {"delimiter": ","},
        "repetitions": {"sample": "sample_id", "repetition": "rep", "join": "combinations"}
    }));
    let read = read.unwrap();
    assert_eq!(ids(&read).len(), 108);
    assert_eq!(read.rows.task_type.as_deref(), Some("regression"));
    assert_eq!(read.rows.targets[0][107], Value::Null);
}

#[test]
fn rows_keep_the_source_that_made_each_scan() {
    let read = joined("rows");
    assert_eq!(
        ids(&read)[..6],
        [
            "S1:MIR_1",
            "S1:MIR_2",
            "S1:RAMAN_1",
            "S1:RAMAN_2",
            "S1:RAMAN_3",
            "S2:MIR_1"
        ]
    );
    assert_eq!(read.rows.sources[0].absent[..4], [2, 3, 4, 7]);
    assert_eq!(read.rows.sources[1].absent, [0, 1, 5, 6, 10, 11]);
}

/// The configuration of 1.10 gives the same rows as the short names.
#[test]
fn the_names_of_1_10_say_the_same() {
    let former = |plan: Value, influence: &str, strict: bool| {
        let mut more = json!({
            "experimental_relation_pipeline": true,
            "repetition_spec": {
                "sample_id": "sample_id", "link_by": "sample_id", "target_level": "physical_sample",
                "strict_cardinality": strict,
                "sources": {"MIR": {"rep_col": "rep", "expected": 2}, "RAMAN": {"rep_col": "rep", "expected": 3}}
            },
            "representations": [plan],
            "fit_influence": {"mode": influence}
        });
        more["reducers"] = json!([{"role": "score", "method": "mean"}]);
        read(more).unwrap()
    };
    for (name, join) in [
        ("per_source_aggregate", "mean"),
        ("per_source_observation", "rows"),
        ("cartesian_full", "combinations"),
        ("stack_fixed", "columns"),
        ("stack_padded_masked", "columns"),
    ] {
        let (old, new) = (former(json!({"name": name}), "auto", true), joined(join));
        assert_eq!(old.matrices, new.matrices, "{name}");
        assert_eq!(old.rows, new.rows, "{name}");
    }
    let drawn = former(
        json!({"name": "cartesian_mc", "max_combos_per_sample": 4, "random_state": 3}),
        "uniform_rows",
        false,
    );
    assert_eq!(ids(&drawn).len(), 12);
    assert_eq!(drawn.rows.independent_unit_ids, None);
    assert!(
        drawn
            .warnings
            .iter()
            .any(|warning| warning.contains("The seed is 3")),
        "{:?}",
        drawn.warnings
    );
}

/// A specification that was written by `to_spec` is read as the configuration that made it.
#[test]
fn the_specification_can_be_written_and_read_again() {
    let folder = tempfile::tempdir().unwrap();
    let how = json!({"repetitions": {"sample": "sample_id", "repetition": {"MIR": "rep", "RAMAN": "rep"}, "join": "rows"}});
    let config = config(folder.path(), how);
    let (spec, _) = nirs4all_io::api::to_spec(&Input::Spec(config.clone()), None, None).unwrap();
    let again = load(spec.to_value()).unwrap();
    assert_eq!(again.rows, load(config).unwrap().rows);
}

#[test]
fn a_refusal_names_the_file_or_the_key() {
    let how = json!({"sample": "sample_id", "repetition": "rep", "join": "mean"});
    let refused = |changes: Value| {
        let mut more = json!({"repetitions": how});
        for (key, value) in changes.as_object().unwrap_or(&Map::new()) {
            more[key] = value.clone();
        }
        read(more).unwrap_err()
    };
    let no_sample = refused(json!({"repetitions": {"join": "mean"}}));
    assert!(
        no_sample.contains("`sample` names the column"),
        "{no_sample}"
    );
    // `relations` of 1.10 without the columns that relate the files.
    let former = read(json!({"relations": {"a": "b"}})).unwrap_err();
    assert!(
        former.contains("`representations` lists the one way"),
        "{former}"
    );
    let folds = refused(json!({"folds": {"n_splits": 3}}));
    assert!(
        folds.contains("write the splitter in the recipe"),
        "{folds}"
    );

    let folder = tempfile::tempdir().unwrap();
    let path = |name: &str| json!(folder.path().join(name));
    let mut twice = config(folder.path(), json!({"repetitions": how}));
    twice["sources"][0]["test_x"] = path("MIR.csv");
    let twice = load(twice).unwrap_err();
    assert!(
        twice.contains("the sample 'S1' has scans in `train` and in `test`"),
        "{twice}"
    );
    let mut column = config(folder.path(), json!({"repetitions": how}));
    column["repetitions"]["repetition"] = json!("scan");
    let column = load(column).unwrap_err();
    assert!(column.contains("scan"), "{column}");
    let mut short = config(folder.path(), json!({"repetitions": how}));
    short["repetitions"]["complete"] = json!(true);
    short["sources"][1]["train_x"] = path("SHORT.csv");
    let short = load(short).unwrap_err();
    assert!(
        short.contains(
            "the sample 'S1' has 2 scan(s) in the source 'RAMAN', and the dataset expects 3"
        ),
        "{short}"
    );

    let whole = config(folder.path(), json!({"repetitions": how}));
    let assembled = load_assembled(&Input::Spec(whole), None, None);
    assert!(assembled
        .err()
        .unwrap()
        .message
        .contains("`load_rows` joins the scans"));
}
