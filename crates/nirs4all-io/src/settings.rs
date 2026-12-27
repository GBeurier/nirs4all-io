// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The settings of a dataset that a request can replace: its task, its repetition and how the
//! predictions of its rows are joined.
//!
//! `aggregate` is a column, `true` for the rows with the same target, `false` for none, or an object
//! with `column`, `method` and `exclude_outliers`. `repetition` is a column, or `false` for none.
use nirs4all_io_core::pyfmt::py_truthy;
use nirs4all_io_core::spec::enums::{AggregateMethod, TaskType};
use nirs4all_io_core::spec::{DatasetSpec, SpecError};
use serde_json::{json, Map, Value};

/// The column that stands for the target.
const TARGET: &str = "y";

/// Take the settings that `config` declares, by their canonical names, out of its specification.
/// A column that joins predictions is also the repetition when the configuration names no other.
pub(crate) fn take_settings(
    config: &Map<String, Value>,
    spec: &mut DatasetSpec,
) -> Result<Map<String, Value>, SpecError> {
    let written = |key: &str| config.get(key).filter(|value| !value.is_null());
    let mut settings = Map::new();
    if spec.task_type != TaskType::Auto {
        settings.insert("task_type".into(), json!(spec.task_type.value()));
        spec.task_type = TaskType::Auto;
    }

    let block = spec.aggregate.take();
    if let Some(block) = &block {
        block.refuse_other_threshold()?;
    }
    let block = block.filter(|_| written("aggregate").is_some_and(Value::is_object));
    let mut how = Map::new();
    if let Some(block) = block {
        how.insert(
            "column".into(),
            json!(block.by.as_deref().unwrap_or(TARGET)),
        );
        how.insert("method".into(), json!(block.method.value()));
        how.insert("exclude_outliers".into(), json!(block.exclude_outliers));
    }
    if let Some(method) = written("aggregate_method") {
        how.insert("method".into(), method.clone());
    }
    if let Some(exclude) = written("aggregate_exclude_outliers") {
        how.insert("exclude_outliers".into(), json!(py_truthy(exclude)));
    }
    let column = written("aggregate").filter(|by| !by.is_object());
    let column = column.cloned().map(aggregate_fields);
    let aggregate = replaced(how.into(), column);
    if aggregate != json!({}) {
        settings.insert("aggregate".into(), aggregate);
    }

    let mut repetition = spec.repetition.take().map(Value::from);
    if repetition.is_none() {
        let named = written("aggregate").filter(|by| by.as_str().is_some_and(|by| by != TARGET));
        let none = written("repetition").filter(|value| **value == json!(false));
        repetition = none.or(named).cloned();
    }
    if let Some(repetition) = repetition {
        let scan = &mut spec.sample_index.repetition_id;
        if scan.as_deref() == repetition.as_str() {
            *scan = None;
        }
        settings.insert("repetition".into(), repetition);
    }
    Ok(settings)
}

/// Put what a request declares over the settings of its configuration, field by field for
/// `aggregate`.
pub(crate) fn declare_settings(settings: &mut Map<String, Value>, declared: Map<String, Value>) {
    for (key, value) in declared {
        let value = match key.as_str() {
            "aggregate" => {
                let before = settings.remove(&key).unwrap_or_default();
                replaced(before, Some(aggregate_fields(value)))
            }
            _ => value,
        };
        settings.insert(key, value);
    }
}

/// Complete the `repetition` and the `aggregate` of a declaration. The column of one is also that of
/// the other when the user names only one. `own` is the repetition that the dataset has without them.
///
/// # Errors
/// When no method has the declared name.
pub fn settle(declared: &mut Map<String, Value>, own: Option<&str>) -> Result<(), SpecError> {
    let repetition = declared.remove("repetition");
    let mut repetition = repetition.filter(|value| !value.is_null());
    let aggregate = declared.remove("aggregate").map(aggregate_fields);
    let mut how = match aggregate {
        Some(Value::Bool(_)) => None,
        Some(Value::Object(how)) => Some(how),
        _ => Some(Map::new()),
    };
    if let (Some(how), Some(Value::String(name))) = (&mut how, &repetition) {
        how.entry("column").or_insert(json!(name));
    }
    if let Some(how) = how.filter(|how| how.contains_key("column")) {
        if let Some(method) = how.get("method") {
            AggregateMethod::coerce(method, "aggregate.method")?;
        }
        if repetition.is_none() && own.is_none() && how["column"] != TARGET {
            repetition = Some(how["column"].clone());
        }
        declared.insert("aggregate".into(), how.into());
    }
    if let Some(repetition) = repetition.filter(|value| *value != json!(false)) {
        declared.insert("repetition".into(), repetition);
    }
    Ok(())
}

/// The fields of an `aggregate`, or `false` for none.
fn aggregate_fields(aggregate: Value) -> Value {
    match aggregate {
        Value::Bool(true) => json!({"column": TARGET}),
        Value::String(column) => json!({"column": column}),
        Value::Object(mut how) => {
            how.retain(|_, value| !value.is_null());
            how.into()
        }
        other => other,
    }
}

/// `before` with the fields of `over`. A method alone joins nothing after a `false`.
fn replaced(before: Value, over: Option<Value>) -> Value {
    match (before, over) {
        (before, None) => before,
        (Value::Object(mut before), Some(Value::Object(over))) => {
            before.extend(over);
            before.into()
        }
        (Value::Bool(false), Some(Value::Object(over))) if !over.contains_key("column") => {
            Value::Bool(false)
        }
        (_, Some(over)) => over,
    }
}
