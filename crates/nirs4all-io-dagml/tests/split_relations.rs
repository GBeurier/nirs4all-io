// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Every declared relation that forbids separating samples reaches DAG-ML.

use dag_ml_data::SourceId;
use nirs4all_io_core::public_dataset::{dense_dataset_package, normalize_dataset};
use nirs4all_io_dagml::{PackageProvider, SourceProvider};
use serde_json::{json, Map, Value};

const ORIGINS: [&str; 4] = ["leaf1", "leaf1", "leaf2", "leaf2"];

fn dense(groups: Value, units: Option<Value>, origins: Value) -> Vec<Map<String, Value>> {
    let ids = json!(["s1", "s2", "s3", "s4"]);
    let mut dataset = json!({
        "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "relations", "sample_ids": ids,
        "sources": [{"name": "nir", "sample_ids": ids, "representation_id": "tabular_numeric",
            "axes": ["sample", "feature"], "feature_names": null, "axis_units": {}, "axis_coordinates": {},
            "array": {"dtype": "float64", "shape": [4, 1], "values": [[1.0], [2.0], [3.0], [4.0]]}}],
        "y": {"dtype": "float64", "shape": [4], "values": [1.0, 2.0, 3.0, 4.0]},
        "groups": groups,
        "partitions": {"dtype": "<U5", "shape": [4], "values": ["train", "train", "train", "train"]}
    });
    if let Some(units) = units {
        dataset["independent_unit_ids"] = units;
    }
    let record = normalize_dataset(&json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": origins,
        "fold_ids": [null, null, null, null], "dataset": dataset
    }))
    .unwrap();
    let package = dense_dataset_package(&record, "nir").unwrap();
    let provider = PackageProvider::from_package_source(&package, "nir").unwrap();
    let relations = provider.envelope().coordinator_relations.clone().unwrap();
    relations
        .records
        .iter()
        .map(|record| {
            let mut row = record.metadata.clone().into_iter().collect::<Map<_, _>>();
            row.insert("relation group".into(), json!(record.group_id));
            row
        })
        .collect()
}

fn labels<'a>(rows: &'a [Map<String, Value>], key: &str) -> Vec<Option<&'a str>> {
    rows.iter()
        .map(|row| row.get(key).and_then(Value::as_str))
        .collect()
}

#[test]
fn repeated_origins_travel_with_declared_groups_or_units() {
    let groups = json!({"dtype": "<U2", "shape": [4], "values": ["g1", "g2", "g3", "g4"]});
    let units = json!(["u1", "u2", "u3", "u4"]);
    let origins = ORIGINS.map(Some);
    for (groups, units, declared) in [
        (groups.clone(), None, "g1"),
        (Value::Null, Some(units.clone()), "u1"),
        (groups.clone(), Some(units.clone()), "g1"),
    ] {
        let rows = dense(groups, units, json!(ORIGINS));
        assert_eq!(labels(&rows, "io.origin_id"), origins);
        // The declared label is not replaced by the joined block.
        assert_eq!(labels(&rows, "relation group")[0], Some(declared));
    }
    // Nothing is added when origins are the group relation or do not repeat.
    let rows = dense(Value::Null, None, json!(ORIGINS));
    assert_eq!(labels(&rows, "relation group"), origins);
    assert_eq!(labels(&rows, "io.origin_id"), [None; 4]);
    let rows = dense(groups, Some(units), json!(["s1", "s2", "s3", "s4"]));
    assert_eq!(labels(&rows, "io.origin_id"), [None; 4]);
    // Nor when every origin stays inside one group.
    let whole = json!({"dtype": "<U2", "shape": [4], "values": ["g1", "g1", "g1", "g1"]});
    let rows = dense(whole, None, json!(ORIGINS));
    assert_eq!(labels(&rows, "io.origin_id"), [None; 4]);
}

#[test]
fn packed_series_carry_the_same_relation() {
    let ids = json!(["s1", "s2", "s3", "s4"]);
    let record = json!({
        "schema": "nirs4all.dataset.v2", "schema_version": 2, "origin_ids": ORIGINS,
        "fold_ids": [null, null, null, null],
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "relations", "sample_ids": ids,
            "sources": [{"name": "kinetics", "source_kind": "ragged_series", "sample_ids": ids,
                "representation_id": "series_mv", "axes": ["sample", "time", "variable"],
                "array": {"dtype": "float64", "shape": [4, 1], "values": [[1.0], [2.0], [3.0], [4.0]]},
                "offsets": {"dtype": "int64", "shape": [5], "values": [0, 1, 2, 3, 4]},
                "time_coordinates": null, "channel_names": ["a"], "time_unit": null,
                "presence_mask": {"dtype": "bool", "shape": [4], "values": [true, true, true, true]}}],
            "y": {"dtype": "float64", "shape": [4], "values": [1.0, 2.0, 3.0, 4.0]},
            "groups": {"dtype": "<U2", "shape": [4], "values": ["g1", "g2", "g3", "g4"]},
            "partitions": {"dtype": "<U5", "shape": [4], "values": ["train", "train", "train", "train"]}
        }
    });
    let provider =
        SourceProvider::from_packed_dataset_v2(&record, &SourceId::new("kinetics").unwrap())
            .unwrap();
    let relations = provider.envelope().coordinator_relations.clone().unwrap();
    for (row, origin) in relations.records.iter().zip(ORIGINS) {
        assert_eq!(row.metadata["io.origin_id"], origin);
    }
}
