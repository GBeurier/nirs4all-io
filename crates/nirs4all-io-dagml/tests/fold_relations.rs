// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Groups, independent units and origins together decide which rows stay on the
//! same side of a fold.
//!
//! s1 and s2 share a group, s2 and s3 an origin, s3 and s4 a unit; s5 is alone.
//! No single relation links s1 to s4, their union does.

use std::collections::BTreeSet;

use nirs4all_io_core::public_dataset::{dense_dataset_package, normalize_dataset};
use nirs4all_io_dagml::PackageProvider;
use serde_json::{json, Value};

const IDS: [&str; 5] = ["s1", "s2", "s3", "s4", "s5"];

fn record(partitions: [&str; 5], folds: [Option<&str>; 5]) -> Value {
    json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1,
        "origin_ids": ["leaf1", "leaf2", "leaf2", "leaf3", "leaf4"],
        "fold_ids": folds,
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "chain", "sample_ids": IDS,
            "sources": [{"name": "nir", "sample_ids": IDS, "representation_id": "tabular_numeric",
                "axes": ["sample", "feature"], "feature_names": null, "axis_units": {}, "axis_coordinates": {},
                "array": {"dtype": "float64", "shape": [5, 1], "values": [[1.0], [2.0], [3.0], [4.0], [5.0]]}}],
            "y": {"dtype": "float64", "shape": [5], "values": [1.0, 2.0, 3.0, 4.0, 5.0]},
            "groups": {"dtype": "<U2", "shape": [5], "values": ["g1", "g1", "g2", "g3", "g4"]},
            "independent_unit_ids": ["u1", "u2", "u3", "u3", "u4"],
            "repetition_ids": ["1", "1", "1", "2", "1"],
            "partitions": {"dtype": "<U10", "shape": [5], "values": partitions}
        }
    })
}

#[test]
fn a_fold_cannot_separate_rows_linked_by_any_relation() {
    let train = ["train"; 5];
    let base = [Some("a"), Some("a"), Some("a"), Some("a"), Some("b")];
    let package =
        dense_dataset_package(&normalize_dataset(&record(train, base)).unwrap(), "nir").unwrap();
    assert_eq!(
        package.folds,
        [(vec![4], vec![0, 1, 2, 3]), (vec![0, 1, 2, 3], vec![4])]
    );
    // Moving one or more linked rows always cuts one of the three relations.
    for moved in 1_u32..15 {
        let mut folds = base;
        for (row, fold) in folds.iter_mut().enumerate().take(4) {
            if moved & (1 << row) != 0 {
                *fold = Some("b");
            }
        }
        let error = normalize_dataset(&record(train, folds)).unwrap_err();
        assert!(
            error.contains("cannot cross partitions or folds"),
            "{error}"
        );
    }
}

#[test]
fn a_held_out_partition_cannot_separate_an_origin_or_a_unit_but_can_hold_a_known_group() {
    for held_out in ["test", "predict"] {
        // s1 shares only its group with s2.
        let known = [held_out, "train", "train", "train", "train"];
        normalize_dataset(&record(known, [None; 5])).unwrap();
        for row in 1..4 {
            let mut partitions = ["train"; 5];
            partitions[row] = held_out;
            let error = normalize_dataset(&record(partitions, [None; 5])).unwrap_err();
            assert!(
                error.contains("cannot cross partitions or folds"),
                "{error}"
            );
        }
        let alone = ["train", "train", "train", "train", held_out];
        normalize_dataset(&record(alone, [None; 5])).unwrap();
    }
}

#[test]
fn the_validation_rows_are_a_partition_of_the_record_and_can_share_an_origin_with_the_training() {
    let parts = ["train", "val", "train", "test", "val"];
    let mut raw = record(parts, [None; 5]);
    let error = normalize_dataset(&raw).unwrap_err();
    assert!(error.contains("cannot cross partitions"), "{error}");
    raw["dataset"]["partitions"]["values"][3] = json!("train");
    let package = dense_dataset_package(&raw, "nir").unwrap();
    let rows = package.partitions.iter();
    let rows = rows.map(|(name, part)| (name.as_str(), part.n_samples));
    assert_eq!(rows.collect::<Vec<_>>(), [("train", 3), ("val", 2)]);
    let error = normalize_dataset(&record(parts, [None, Some("a"), None, None, None]));
    assert!(error
        .unwrap_err()
        .contains("Only training samples can declare folds"));
}

#[test]
fn a_copy_is_an_augmented_row_of_the_row_that_it_copies() {
    let mut raw = record(["train"; 5], [None; 5]);
    raw["dataset"]["y"]["values"][1] = json!(3.0);
    raw["copy_of"] = json!([null, "s3", null, null, null]);
    let package = dense_dataset_package(&raw, "nir").unwrap();
    let provider = PackageProvider::from_package_source(&package, "nir").unwrap();
    let relations = provider.envelope().coordinator_relations.clone().unwrap();
    let rows = relations.records.iter().map(|row| {
        let origin = row.origin_sample_id.as_ref().map(ToString::to_string);
        (row.sample_id.to_string(), row.is_augmented, origin)
    });
    let row =
        |id: &str, copied: Option<&str>| (id.into(), copied.is_some(), copied.map(String::from));
    let expected = [
        ("s1", None),
        ("s2", Some("s3")),
        ("s3", None),
        ("s4", None),
        ("s5", None),
    ];
    assert_eq!(
        rows.collect::<Vec<_>>(),
        expected.map(|(id, copied)| row(id, copied))
    );
}

#[test]
fn the_three_relations_reach_dag_ml_and_their_union_is_the_block() {
    let mut raw = record(["train"; 5], [None; 5]);
    raw["dataset"]["metadata"] = json!({"site": ["n", "n", "s", "s", null]});
    let normalized = normalize_dataset(&raw).unwrap();
    let package = dense_dataset_package(&normalized, "nir").unwrap();
    let provider = PackageProvider::from_package_source(&package, "nir").unwrap();
    let relations = provider.envelope().coordinator_relations.clone().unwrap();
    let sites = relations.records.iter().map(|row| &row.metadata["site"]);
    assert_eq!(
        json!(sites.collect::<Vec<_>>()),
        raw["dataset"]["metadata"]["site"]
    );
    let rows: Vec<(String, Vec<String>)> = relations
        .records
        .iter()
        .map(|row| {
            let label = |key: &str| format!("{key}:{}", row.metadata[key].as_str().unwrap());
            (
                row.sample_id.to_string(),
                vec![
                    format!("group:{}", row.group_id.as_ref().unwrap()),
                    label("independent_unit_id"),
                    label("io.origin_id"),
                ],
            )
        })
        .collect();
    // Follow shared labels from s1 until nothing new is reached.
    let mut block = BTreeSet::from(["s1".to_owned()]);
    loop {
        let labels: BTreeSet<&String> = rows
            .iter()
            .filter(|(id, _)| block.contains(id))
            .flat_map(|(_, labels)| labels)
            .collect();
        let next: BTreeSet<String> = rows
            .iter()
            .filter(|(_, own)| own.iter().any(|label| labels.contains(label)))
            .map(|(id, _)| id.clone())
            .collect();
        if next == block {
            break;
        }
        block = next;
    }
    assert_eq!(block, IDS[..4].iter().map(|id| id.to_string()).collect());
}
