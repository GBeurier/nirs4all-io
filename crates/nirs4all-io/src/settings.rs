// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The settings of a dataset that a request can replace: its task, its repetition and how the
//! predictions of its rows are joined.
//!
//! [`DatasetRows::settle`](nirs4all_io_core::dataset_rows::DatasetRows::settle) says how the last two
//! go together.
use nirs4all_io_core::pyfmt::switch;
use nirs4all_io_core::row_settings::declare_settings;
use nirs4all_io_core::spec::enums::TaskType;
use nirs4all_io_core::spec::{DatasetSpec, SpecError};
use serde_json::{json, Map, Value};

/// Take the settings that `config` declares, by their canonical names, out of its specification.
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
    let own = written("aggregate").filter(|by| by.is_object());
    let mut how = Map::new();
    if let (Some(block), Some(own)) = (block, own) {
        let column = match &own["by"] {
            by @ Value::Bool(_) => by.clone(),
            _ => json!(block.by),
        };
        how.insert("column".into(), column);
        how.insert("method".into(), json!(block.method.value()));
        how.insert("exclude_outliers".into(), json!(block.exclude_outliers));
    }
    if let Some(method) = written("aggregate_method") {
        how.insert("method".into(), method.clone());
    }
    if let Some(exclude) = written("aggregate_exclude_outliers") {
        let exclude = switch("aggregate_exclude_outliers", exclude).map_err(SpecError::new)?;
        how.insert("exclude_outliers".into(), json!(exclude));
    }
    let column = written("aggregate").filter(|by| !by.is_object());
    let how = (!how.is_empty()).then(|| Value::from(how));
    for aggregate in how.into_iter().chain(column.cloned()) {
        let aggregate = Map::from_iter([("aggregate".to_string(), aggregate)]);
        declare_settings(&mut settings, aggregate).map_err(SpecError::new)?;
    }

    let none = written("repetition").filter(|value| **value == json!(false));
    let repetition = spec.repetition.take().map(Value::from);
    if let Some(repetition) = repetition.or_else(|| none.cloned()) {
        let scan = &mut spec.sample_index.repetition_id;
        if scan.as_deref() == repetition.as_str() {
            *scan = None;
        }
        settings.insert("repetition".into(), repetition);
    }
    if let Some(units) = written("independent_unit_ids") {
        settings.insert("independent_unit_ids".into(), units.clone());
    }
    Ok(settings)
}
