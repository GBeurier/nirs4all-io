// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Files are joined by sample identity, never by row position.
//!
//! Each value names its sample: sample `sN` has spectrum `N0, N1`, marker
//! `N00` and target `N.5`. A row joined to the wrong sample is visible.

use nirs4all_io::api::{load_assembled, Input};
use nirs4all_io::core::materialize::{AssembledDataset, Cell};
use serde_json::{json, Value};

fn load(files: &[(&str, &str)], mut spec: Value) -> Result<AssembledDataset, String> {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    for source in spec["sources"].as_array_mut().unwrap() {
        source["input"] = json!(dir.path().join(source["input"].as_str().unwrap()));
    }
    load_assembled(&Input::Spec(spec), None, None).map_err(|error| error.to_string())
}

const NIR: &str = "id;1000;1100\ns3;30;31\ns1;10;11\ns2;20;21\n";

/// Spectra, markers and targets, all keyed by `id`.
fn study(markers: &str, targets: &str, join: Value) -> Result<AssembledDataset, String> {
    let joined = |coverage: Option<&Value>| {
        let mut value = json!({"to": "nir", "on": "id", "how": "1:1"});
        if let Some(coverage) = coverage {
            value["coverage"] = coverage.clone();
        }
        value
    };
    load(
        &[("nir.csv", NIR), ("m.csv", markers), ("y.csv", targets)],
        json!({
            "params": {"delimiter": ";", "na": {"policy": "ignore"}},
            "sample_index": {"by": "id", "key": "id"},
            "sources": [
                {"id": "nir", "role": "mixed", "input": "nir.csv", "key": "id",
                 "columns": {"metadata": "id", "features": "rest"}},
                {"id": "markers", "role": "features", "input": "m.csv", "key": "id",
                 "join": joined(None)},
                {"id": "y", "role": "targets", "input": "y.csv", "key": "id",
                 "join": joined(Some(&join))},
            ],
        }),
    )
}

fn ids(data: &AssembledDataset, partition: &str) -> Vec<String> {
    let metadata = data.blocks[partition].metadata.as_ref().unwrap();
    metadata
        .columns
        .iter()
        .find(|c| c.name == "id")
        .unwrap()
        .values
        .iter()
        .map(|cell| match cell {
            Cell::Str(id) => id.clone(),
            other => panic!("{other:?}"),
        })
        .collect()
}

#[test]
fn shuffled_files_follow_the_order_of_the_first_source() {
    let data = study(
        "id;gene\ns1;100\ns2;200\ns3;300\n",
        "id;protein\ns2;2.5\ns3;3.5\ns1;1.5\n",
        json!("complete"),
    )
    .unwrap();
    let block = &data.blocks["train"];
    assert_eq!(ids(&data, "train"), ["s3", "s1", "s2"]);
    assert_eq!(block.x[0].data, [30., 31., 10., 11., 20., 21.]);
    assert_eq!(block.x[1].data, [300., 100., 200.]);
    assert_eq!(block.y.as_ref().unwrap().data, [3.5, 1.5, 2.5]);
}

#[test]
fn a_sample_without_a_target_follows_the_declared_coverage() {
    let markers = "id;gene\ns1;100\ns2;200\ns3;300\n";
    let targets = "id;protein\ns3;3.5\ns2;2.5\n";
    for coverage in ["complete", "error"] {
        let error = study(markers, targets, json!(coverage)).unwrap_err();
        assert!(
            error.contains("in 'y'") && error.contains("'s1'"),
            "{error}"
        );
    }
    let data = study(markers, targets, json!("drop")).unwrap();
    assert_eq!(ids(&data, "train"), ["s3", "s2"]);
    assert_eq!(data.blocks["train"].x[0].data, [30., 31., 20., 21.]);
    assert_eq!(data.blocks["train"].x[1].data, [300., 200.]);
    assert_eq!(data.blocks["train"].y.as_ref().unwrap().data, [3.5, 2.5]);

    let data = study(markers, targets, json!("warn")).unwrap();
    assert_eq!(ids(&data, "train"), ["s3", "s1", "s2"]);
    let y = data.blocks["train"].y.as_ref().unwrap();
    assert_eq!((y.data[0], y.data[2]), (3.5, 2.5));
    assert!(y.data[1].is_nan() && !y.validity[1]);
}

#[test]
fn a_repeated_id_is_refused_when_rows_must_match_one_to_one() {
    let markers = "id;gene\ns1;100\ns2;200\ns3;300\n";
    let error = study(
        markers,
        "id;protein\ns1;1.5\ns2;2.5\ns3;3.5\ns2;9.5\n",
        json!("complete"),
    )
    .unwrap_err();
    assert!(error.contains("duplicate keys on right 'y'"), "{error}");
}

/// Two scans of `s1` receive the one target of `s1`, wherever its row is. The
/// repetition column stays available, also when it is the join key.
#[test]
fn repeated_scans_share_the_target_of_their_sample() {
    let scans = |repetition: &str| {
        load(
            &[
                (
                    "scans.csv",
                    "id;1000;1100\ns2;20;21\ns1;10;11\ns2;22;23\ns1;12;13\n",
                ),
                ("y.csv", "id;protein\ns1;1.5\ns2;2.5\n"),
            ],
            json!({
                "params": {"delimiter": ";"},
                "repetition": repetition,
                "sources": [
                    {"id": "scans", "role": "features", "input": "scans.csv", "key": "id"},
                    {"id": "y", "role": "targets", "input": "y.csv", "key": "id",
                     "join": {"to": "scans", "on": "id", "how": "m:1", "coverage": "complete"}},
                ],
            }),
        )
    };
    let data = scans("id").unwrap();
    let block = &data.blocks["train"];
    assert_eq!(ids(&data, "train"), ["s2", "s1", "s2", "s1"]);
    assert_eq!(block.x[0].data, [20., 21., 10., 11., 22., 23., 12., 13.]);
    assert_eq!(block.y.as_ref().unwrap().data, [2.5, 1.5, 2.5, 1.5]);
    assert_eq!(data.repetition.as_deref(), Some("id"));

    // A name that no file holds changes neither X nor y, and it is said.
    assert!(data.warnings.is_empty());
    let unknown = scans("sample").unwrap();
    assert_eq!(unknown.blocks["train"].x[0].data, block.x[0].data);
    assert!(unknown.warnings[0].contains("'sample'"));
}

/// Naming a repetition column does not take it away from its declared role.
#[test]
fn a_repetition_column_keeps_its_declared_role() {
    let data = load(
        &[("X.csv", "rep;1000\n1;10\n1;12\n2;20\n")],
        json!({
            "params": {"delimiter": ";"},
            "repetition": "rep",
            "sources": [{"id": "x", "role": "mixed", "input": "X.csv",
                         "columns": {"features": ["1000"], "targets": ["rep"]}}],
        }),
    )
    .unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.x[0].data, [10., 12., 20.]);
    assert_eq!(block.y.as_ref().unwrap().data, [1., 1., 2.]);
}

/// Neighbouring integers above 2^53 are one number in double precision.
#[test]
fn integers_and_decimals_keep_every_digit() {
    let data = load(
        &[(
            "all.csv",
            "id;a;b;protein\n9007199254740993;0.1;1e-300;2.5\n9007199254740992;0.30000000000000004;123456.789;-0.1\n",
        )],
        json!({
            "params": {"delimiter": ";"},
            "sources": [{"id": "t", "role": "mixed", "input": "all.csv",
                         "columns": {"metadata": "id", "targets": "protein", "features": ["a", "b"]}}],
        }),
    )
    .unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.x[0].data, [0.1, 1e-300, 0.1 + 0.2, 123456.789]);
    assert_eq!(block.y.as_ref().unwrap().data, [2.5, -0.1]);
    assert_eq!(
        format!("{:?}", block.metadata.as_ref().unwrap().columns[0].values),
        "[Int(9007199254740993), Int(9007199254740992)]"
    );
}

/// The declared split and folds are carried by row, with nothing drawn.
#[test]
fn a_declared_split_and_its_folds_keep_their_rows() {
    let data = load(
        &[(
            "all.csv",
            "id;set;fold;1000;protein\ns1;train;b;10;1.5\ns2;test;;20;2.5\ns3;train;a;30;3.5\ns4;train;b;40;4.5\n",
        )],
        json!({
            "params": {"delimiter": ";"},
            "sources": [{"id": "t", "role": "mixed", "input": "all.csv",
                         "columns": {"metadata": ["id", "set", "fold"], "targets": "protein", "features": "1000"}}],
            "partitions": {"by": "column", "column": "set", "train_values": ["train"], "test_values": ["test"]},
            "folds": {"column": "fold"},
        }),
    )
    .unwrap();
    assert_eq!(ids(&data, "train"), ["s1", "s3", "s4"]);
    assert_eq!(ids(&data, "test"), ["s2"]);
    assert_eq!(data.blocks["train"].x[0].data, [10., 30., 40.]);
    assert_eq!(data.blocks["test"].y.as_ref().unwrap().data, [2.5]);
    let mut folds: Vec<(Vec<i64>, Vec<i64>)> = data.folds.clone();
    folds.sort();
    assert_eq!(folds, [(vec![0, 2], vec![1]), (vec![1], vec![0, 2])]);
}
