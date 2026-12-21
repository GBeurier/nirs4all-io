// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use nirs4all_io_core::rectangular_projection::{
    plan_rectangular_projection, RectangularProjection,
};
use serde_json::{json, Value};

const IDS: &str = "formats sample IDs must be unique non-empty strings";
const MATRIX: &str = "X must be a non-empty finite numeric matrix";
const AXIS: &str = "formats spectral axis must contain one finite coordinate per feature";
const AXIS_LABELS: &str = "formats axis kind, unit and signal type are required";
const NAME: &str = "target must name one numeric or categorical field";
const COMPLETE: &str = "requested formats target must be complete for every sample";
const FINITE: &str = "requested numeric formats target must be finite for every sample";
const TEXT: &str = "requested categorical formats target must be non-empty text for every sample";
const TYPE: &str = "requested formats target must be numeric or categorical text";
const PRESENT: &str = "requested target is not present for every formats sample";

fn projection() -> Value {
    json!({
        "matrix": {"rows": 2, "columns": 3, "finite": true},
        "sample_ids": ["sample-b", "sample-a"],
        "axis": {"coordinates": 3, "finite": true, "kind": null, "unit": "nm"},
        "signal_type": "absorbance",
        "target": null
    })
}

fn with(pointer: &str, value: Value) -> Value {
    let mut input = projection();
    *input.pointer_mut(pointer).expect("fixture field") = value;
    input
}

fn target(column: Value, metadata: Value) -> Value {
    with(
        "/target",
        json!({"name": "group", "column": column, "metadata": metadata}),
    )
}

fn plan(input: Value) -> Result<Value, String> {
    let projection: RectangularProjection = serde_json::from_value(input).expect("descriptor");
    plan_rectangular_projection(&projection)
        .map(|selection| serde_json::to_value(selection).unwrap())
        .map_err(|error| error.message)
}

fn refused(input: Value, message: &str) {
    assert_eq!(plan(input.clone()).unwrap_err(), message, "{input}");
}

#[test]
fn selects_each_target_source_and_resolves_the_axis_kind() {
    let labels = json!({"present": [true, true], "labels": ["meta-b", "meta-a"]});
    let numeric = json!({"type": "numeric", "length": 2, "complete": true, "finite": true});
    let categorical = json!({"type": "categorical", "labels": ["NA", " a "]});
    for (input, expected) in [
        (projection(), "none"),
        // A column wins over a metadata field with the same name.
        (target(numeric, labels.clone()), "numeric_column"),
        (target(categorical, labels.clone()), "categorical_column"),
        (target(json!(null), labels), "categorical_metadata"),
    ] {
        assert_eq!(
            plan(input).unwrap(),
            json!({"axis_kind": "unspecified", "target": expected})
        );
    }
    assert_eq!(
        plan(with("/axis/kind", json!("wavelength"))).unwrap()["axis_kind"],
        "wavelength"
    );
}

#[test]
fn refuses_bad_shapes_identity_and_axis() {
    for (pointer, value) in [
        ("/matrix/rows", json!(0)),
        ("/matrix/columns", json!(0)),
        ("/matrix/finite", json!(false)),
    ] {
        refused(with(pointer, value), MATRIX);
    }
    for ids in [
        json!([]),
        json!(["a"]),
        json!(["a", null]),
        json!(["a", " \t\r\n"]),
        json!(["a", "a"]),
    ] {
        refused(with("/sample_ids", ids), IDS);
    }
    refused(with("/axis/coordinates", json!(2)), AXIS);
    refused(with("/axis/finite", json!(false)), AXIS);
    for pointer in ["/axis/kind", "/axis/unit", "/signal_type"] {
        refused(with(pointer, json!("")), AXIS_LABELS);
    }
}

#[test]
fn blank_text_uses_the_r_trimws_set_without_normalizing_identity() {
    // U+00A0 is not in the trimws set, and surrounding spaces stay significant.
    for ids in [json!(["a", "\u{a0}"]), json!(["a", "a "])] {
        assert!(plan(with("/sample_ids", ids)).is_ok());
    }
}

#[test]
fn refuses_unusable_columns_without_falling_back_to_metadata() {
    fn numeric(length: usize, complete: bool, finite: bool) -> Value {
        json!({"type": "numeric", "length": length, "complete": complete, "finite": finite})
    }
    let categorical = |labels: Value| json!({"type": "categorical", "labels": labels});
    for (column, message) in [
        (numeric(1, true, true), COMPLETE),
        (numeric(2, false, false), COMPLETE),
        (numeric(2, true, false), FINITE),
        (categorical(json!(["a"])), COMPLETE),
        // Missing is reported before blank.
        (categorical(json!([" ", null])), COMPLETE),
        (categorical(json!(["a", " \t\r\n"])), TEXT),
        (
            json!({"type": "unsupported", "length": 2, "complete": false}),
            COMPLETE,
        ),
        (
            json!({"type": "unsupported", "length": 2, "complete": true}),
            TYPE,
        ),
    ] {
        let metadata = json!({"present": [true, true], "labels": ["b", "a"]});
        refused(target(column, metadata), message);
    }
}

#[test]
fn refuses_partial_or_non_text_metadata() {
    refused(target(json!(null), json!(null)), PRESENT);
    for (present, labels, message) in [
        (json!([true]), json!(["b"]), PRESENT),
        (json!([true, false]), json!(["b", null]), PRESENT),
        (json!([true, true]), json!(["b", null]), TEXT),
        (json!([true, true]), json!(["b", " "]), TEXT),
        (json!([true, true]), json!(["b"]), TEXT),
    ] {
        let metadata = json!({"present": present, "labels": labels});
        refused(target(json!(null), metadata), message);
    }
}

#[test]
fn refusals_keep_their_order() {
    let mut input = json!({
        "matrix": {"rows": 2, "columns": 3, "finite": false},
        "sample_ids": ["a", "a"],
        "axis": {"coordinates": 2, "finite": true, "kind": null, "unit": ""},
        "signal_type": "absorbance",
        "target": {"name": "", "column": null, "metadata": null}
    });
    for (message, pointer, repaired) in [
        (MATRIX, "/matrix/finite", json!(true)),
        (IDS, "/sample_ids", json!(["a", "b"])),
        (AXIS, "/axis/coordinates", json!(3)),
        (AXIS_LABELS, "/axis/unit", json!("nm")),
        (NAME, "/target/name", json!("group")),
        (PRESENT, "/target", json!(null)),
    ] {
        refused(input.clone(), message);
        *input.pointer_mut(pointer).unwrap() = repaired;
    }
    assert!(plan(input).is_ok());
}
