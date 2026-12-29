// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Names and layouts that a configuration may use.

use nirs4all_io_core::spec::enums::{AggregateMethod, HeaderUnit, NaPolicy, SignalType, TaskType};
use nirs4all_io_core::spec::{normalize_to_spec_dict, validate_spec, DatasetSpec, SpecError};
use serde_json::{json, Value};

fn read(config: Value) -> Result<DatasetSpec, SpecError> {
    let spec = DatasetSpec::from_value(&normalize_to_spec_dict(&config)?)?;
    validate_spec(&spec)?;
    Ok(spec)
}

#[test]
fn false_declares_no_repetition() {
    let spec = read(json!({"train_x": "X.csv", "repetition": false})).unwrap();
    assert_eq!(spec, read(json!({"train_x": "X.csv"})).unwrap());
}

/// `aggregate` is a column name or a mapping, as beside `sources`.
#[test]
fn the_mapping_form_of_aggregate_is_read_beside_train_x() {
    let flat = json!({"train_x": "X.csv", "aggregate": "site", "aggregate_method": "median"});
    let mapping = json!({"train_x": "X.csv", "aggregate": {"by": "site", "method": "median"}});
    let spec = read(mapping).unwrap();
    assert_eq!(spec, read(flat).unwrap());
    let aggregate = spec.aggregate.unwrap();
    assert_eq!(aggregate.by.as_deref(), Some("site"));
    assert_eq!(aggregate.method, AggregateMethod::Median);
}

#[test]
fn names_are_read_in_any_case() {
    let spec = read(json!({
        "train_x": "X.csv",
        "task_type": "REGRESSION",
        "aggregate": "id",
        "aggregate_method": "MEDIAN",
        "global_params": {
            "header_unit": "NM",
            "signal_type": "Reflectance%",
            "na": {"policy": "Remove_Sample"},
        },
    }))
    .unwrap();
    assert_eq!(spec.task_type, TaskType::Regression);
    assert_eq!(spec.aggregate.unwrap().method, AggregateMethod::Median);
    assert_eq!(spec.params.header_unit, Some(HeaderUnit::Nm));
    assert_eq!(spec.params.signal_type, Some(SignalType::ReflectancePct));
    assert_eq!(spec.params.na.policy, NaPolicy::RemoveSample);
}

#[test]
fn the_missing_value_policies_are_a_closed_list() {
    assert_eq!(
        NaPolicy::VALUES,
        [
            "auto",
            "abort",
            "remove_sample",
            "remove_feature",
            "replace",
            "ignore"
        ]
    );
    // Names that the Python SDK used before.
    for name in [
        "remove",
        "drop",
        "keep",
        "fill_mean",
        "fill_median",
        "fill_zero",
    ] {
        let config = json!({"train_x": "X.csv", "global_params": {"na": {"policy": name}}});
        let error = read(config).unwrap_err().to_string();
        assert!(
            error.contains("na.policy") && error.contains(name),
            "{error}"
        );
    }
}

/// A configuration without a file gives an error and never an empty dataset. The
/// facade scans a `folder`; without files this crate cannot.
#[test]
fn a_configuration_without_a_file_is_refused() {
    for config in [
        json!({"folder": "data"}),
        json!({"task_type": "regression"}),
        json!({}),
    ] {
        let error = read(config.clone()).unwrap_err().to_string();
        assert!(error.contains("at least one source"), "{config}: {error}");
    }
    let error = read(json!({"sources": [{}]})).unwrap_err().to_string();
    assert!(error.contains("names no file"), "{error}");
}

#[test]
fn two_sources_cannot_have_one_name() {
    let source = |file: &str| json!({"id": "nir", "role": "features", "input": file});
    let error = read(json!({"sources": [source("a.csv"), source("b.csv")]}))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("duplicate source ids") && error.contains("nir"),
        "{error}"
    );
}

#[test]
fn source_params_need_a_mapping() {
    let source = json!({"id":"x","input":"a.csv","role":"features"});
    for value in [json!("header"), json!(1), json!(false)] {
        let mut own = source.clone();
        own["params"] = value.clone();
        for config in [
            json!({"sources":[own]}),
            json!({"sources":[source],"params":value}),
        ] {
            let error = read(config).unwrap_err();
            assert!(
                error.message.contains("params must be a mapping"),
                "{error}"
            );
        }
    }
}
