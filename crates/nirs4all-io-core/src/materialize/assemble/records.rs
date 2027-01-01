// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Convert named row and spectral record payloads into tabular assembly inputs.
use std::collections::{BTreeSet, HashMap, HashSet};

use indexmap::IndexMap;
use nirs4all_formats_core::{default_signal_of, RecordOutline, SignalOutline, SignalType};
use serde::Deserialize;
use serde_json::Value;

use crate::pyfmt::{py_repr, py_truthy};
use crate::spec::dataset_spec::LoadingParams;
use crate::spec::SpecError;

use super::super::frame::{Cell, Column, Frame};
use super::super::loaders::TabularReadLimits;
use super::{basename, frame_with_params};

/// Admit the entire rectangular row shape before allocating cells or columns.
pub(super) fn rows_to_frame(
    rows: &[Value],
    params: &LoadingParams,
    limits: Option<TabularReadLimits>,
) -> Result<Frame, SpecError> {
    if let Some(limits) = limits {
        limits.check_shape(rows.len() as u64, 0)?;
    }
    if rows.is_empty() {
        return Err(SpecError::new("Rows requires at least one row"));
    }
    let mut columns: IndexMap<String, (bool, bool)> = IndexMap::new();
    for (index, row) in rows.iter().enumerate() {
        let row = row
            .as_object()
            .ok_or_else(|| SpecError::new(format!("Rows row {index} must be an object")))?;
        let mut record_bytes = 0_u64;
        for (name, value) in row {
            let context = || format!("Rows row {index}, column '{name}'");
            if name.is_empty() {
                return Err(SpecError::new(format!(
                    "{}: empty column names are not supported",
                    context()
                )));
            }
            let field_bytes = match value {
                Value::String(text) => text.len() as u64,
                Value::Null | Value::Bool(_) => 8,
                Value::Number(number) => {
                    if number.as_i64().is_none()
                        && (number.is_u64()
                            || number.as_f64().is_none_or(|number| !number.is_finite()))
                    {
                        return Err(SpecError::new(format!(
                            "{}: expected an i64 integer or finite float",
                            context()
                        )));
                    }
                    8
                }
                Value::Array(_) | Value::Object(_) => {
                    return Err(SpecError::new(format!(
                        "{}: nested cells are not supported",
                        context()
                    )));
                }
            };
            if let Some(limits) = limits {
                if name.len() as u64 > limits.max_field_bytes
                    || matches!(value, Value::String(_)) && field_bytes > limits.max_field_bytes
                {
                    return Err(SpecError::new(format!(
                        "{}: load limit exceeded: field bytes",
                        context()
                    )));
                }
                record_bytes = record_bytes
                    .checked_add(name.len() as u64)
                    .and_then(|bytes| bytes.checked_add(field_bytes))
                    .filter(|&bytes| bytes <= limits.max_record_bytes)
                    .ok_or_else(|| {
                        SpecError::new(format!("{}: load limit exceeded: record bytes", context()))
                    })?;
            }
            if !columns.contains_key(name) {
                if let Some(limits) = limits {
                    limits.check_shape(rows.len() as u64, columns.len() as u64 + 1)?;
                }
                columns.insert(name.clone(), (false, false));
            }
            let (boolean, numeric) = columns.get_mut(name).unwrap();
            *boolean |= value.is_boolean();
            *numeric |= value.is_number();
            if *boolean && *numeric {
                return Err(SpecError::new(format!(
                    "{}: bool and number cells cannot share a column",
                    context()
                )));
            }
        }
    }
    if columns.is_empty() {
        return Err(SpecError::new("Rows requires at least one column"));
    }
    let columns = columns
        .into_keys()
        .map(|name| {
            let cells = rows
                .iter()
                .map(|row| match row.get(&name) {
                    None | Some(Value::Null) => Cell::Na,
                    Some(Value::Bool(value)) => Cell::Bool(*value),
                    Some(Value::String(value)) => Cell::Str(value.clone()),
                    Some(Value::Number(value)) => match value.as_i64() {
                        Some(value) => Cell::Int(value),
                        None => Cell::Float(value.as_f64().unwrap()),
                    },
                    _ => unreachable!("Rows cells were admitted before allocation"),
                })
                .collect();
            Column::from_cells(&name, cells)
        })
        .collect();
    frame_with_params(
        &Frame {
            columns,
            n_rows: rows.len(),
            numbered: false,
            counted: false,
            joined: None,
            header_unit: "text".into(),
        },
        params,
    )
}

/// Build a typed [`Frame`] from pre-decoded nirs4all-formats records.
///
/// - `signals[].values` → numeric feature columns, named by the signal's axis
///   labels (header_unit derived from `axis.unit`: nm / cm-1 / index).
/// - `targets{k:v}` → numeric or categorical columns named `k` (left as raw
///   cells so the assembler's `encode_categorical` applies the same rules as the
///   CSV path).
/// - `metadata{sample_id, partition, id, ...}` → string/key columns, so the
///   existing partition (`PartitionBy::Column`) and identity/join logic runs
///   unchanged. Structured metadata and the Formats provenance counter
///   `row_index` remain in the original records.
pub(super) fn records_to_frame(
    records: &[Value],
    signal_name: Option<&str>,
    limits: Option<TabularReadLimits>,
) -> Result<Frame, SpecError> {
    if records.is_empty() {
        return Ok(Frame {
            columns: vec![],
            n_rows: 0,
            numbered: false,
            counted: false,
            joined: None,
            header_unit: header_unit_from_axis(""),
        });
    }
    let n = records.len();

    for (index, record) in records.iter().enumerate() {
        let record = record
            .as_object()
            .ok_or_else(|| SpecError::new(format!("decoded record {index} must be an object")))?;
        if !["signals", "targets", "metadata"]
            .iter()
            .any(|section| record.contains_key(*section))
        {
            return Err(SpecError::new(format!(
                "decoded record {index} has no Formats sections; use SourcePayload::Rows for plain row objects"
            )));
        }
        for section in ["signals", "targets", "metadata"] {
            if record
                .get(section)
                .is_some_and(|value| !value.is_null() && !value.is_object())
            {
                return Err(SpecError::new(format!(
                    "decoded record {index}: section '{section}' must be an object or null"
                )));
            }
        }
        if let Some(signals) = record.get("signals").and_then(Value::as_object) {
            let selected = signal_name
                .and_then(|name| signals.get_key_value(name))
                .or_else(|| signals.iter().next());
            if let Some((name, signal)) = selected {
                if signal.get("values").is_some_and(|value| !value.is_array()) {
                    return Err(SpecError::new(format!(
                        "decoded record {index}: selected signal '{name}' values must be an array"
                    )));
                }
            }
        }
    }

    // Determine the feature axis from the first record that carries a signal.
    let mut feature_headers: Vec<String> = Vec::new();
    let mut axis_unit = String::new();
    for record in records {
        let Some(signal) = record_signal(record, signal_name) else {
            continue;
        };
        let values = signal_values(signal);
        if values.is_empty() {
            continue;
        }
        feature_headers = axis_labels_from_values(&signal_axis_values(signal)?, values.len());
        axis_unit = signal
            .get("axis")
            .and_then(|axis| axis.get("unit"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        break;
    }
    let source_dtypes = records
        .iter()
        .filter_map(|record| {
            record_signal(record, signal_name)
                .map(|signal| signal["dtype"].as_str().map(str::to_owned))
        })
        .collect::<HashSet<_>>();
    if source_dtypes.len() > 1 {
        return Err(SpecError::new(
            "Decoded records have inconsistent source dtypes",
        ));
    }
    let source_dtype = source_dtypes.into_iter().next().flatten();
    let n_features = feature_headers.len();
    if let Some(limits) = limits {
        let extra_columns: HashSet<_> = records
            .iter()
            .flat_map(|record| {
                ["targets", "metadata"].into_iter().flat_map(move |key| {
                    record
                        .get(key)
                        .and_then(Value::as_object)
                        .into_iter()
                        .flat_map(move |values| {
                            values.iter().filter_map(move |(name, value)| {
                                (key != "metadata" || is_record_metadata_column(name, value))
                                    .then_some((key, name))
                            })
                        })
                })
            })
            .collect();
        limits.check_shape(n as u64, (n_features + extra_columns.len()) as u64)?;
    }

    // Feature columns (one per axis position): coerce each record's signal row.
    let mut feature_cells: Vec<Vec<Cell>> = vec![Vec::with_capacity(n); n_features];
    // Targets / metadata accumulate in first-appearance order across records.
    let mut target_order: Vec<String> = Vec::new();
    let mut target_cells: HashMap<String, Vec<Option<Value>>> = HashMap::new();
    let mut meta_order: Vec<String> = Vec::new();
    let mut meta_cells: HashMap<String, Vec<Option<String>>> = HashMap::new();

    for (row_idx, record) in records.iter().enumerate() {
        // features
        let row = record_signal(record, signal_name).and_then(|signal| signal["values"].as_array());
        let width = row.map_or(0, Vec::len);
        if width != 0 && width != n_features {
            return Err(SpecError::new(format!("decoded record {row_idx}: signal width {width} differs from axis width {n_features}")));
        }
        for (column, cells) in feature_cells.iter_mut().enumerate() {
            let value = row.and_then(|values| values.get(column));
            // Keep a retained integer scalar even when its declared destination
            // is F64; actual host-F64 scalars already become Cell::Float.
            cells.push(target_cell(value.cloned()));
        }
        // targets
        if let Some(targets) = record.get("targets").and_then(Value::as_object) {
            for key in targets.keys() {
                if !target_order.contains(key) {
                    target_order.push(key.clone());
                    target_cells.insert(key.clone(), Vec::new());
                }
            }
        }
        // metadata
        if let Some(metadata) = record.get("metadata").and_then(Value::as_object) {
            for (key, value) in metadata {
                if !is_record_metadata_column(key, value) {
                    continue;
                }
                if !meta_order.contains(key) {
                    meta_order.push(key.clone());
                    meta_cells.insert(key.clone(), Vec::new());
                }
            }
        }
    }
    let mut names = HashSet::new();
    if let Some(name) = feature_headers
        .iter()
        .chain(&target_order)
        .chain(&meta_order)
        .find(|name| !names.insert(name.as_str()))
    {
        return Err(SpecError::new(format!(
            "decoded records have an ambiguous column name '{name}'"
        )));
    }

    // Second pass: fill target/metadata per record (None for absent keys).
    for record in records {
        let targets = record.get("targets").and_then(Value::as_object);
        for key in &target_order {
            let v = targets.and_then(|m| m.get(key)).cloned();
            target_cells.get_mut(key).unwrap().push(v);
        }
        let metadata = record.get("metadata").and_then(Value::as_object);
        for key in &meta_order {
            let v = metadata.and_then(|m| m.get(key)).and_then(value_string);
            meta_cells.get_mut(key).unwrap().push(v);
        }
    }

    let mut columns: Vec<Column> = Vec::new();
    for (header, cells) in feature_headers.into_iter().zip(feature_cells) {
        columns.push(Column::from_cells(&header, cells).with_source_dtype(source_dtype.clone()));
    }
    for key in target_order {
        let raw = target_cells.remove(&key).unwrap();
        columns.push(Column::from_cells(
            &key,
            raw.into_iter().map(target_cell).collect(),
        ));
    }
    for key in meta_order {
        let raw = meta_cells.remove(&key).unwrap();
        columns.push(Column::from_cells(
            &key,
            raw.into_iter()
                .map(|o| match o {
                    Some(s) => Cell::Str(s),
                    None => Cell::Na,
                })
                .collect(),
        ));
    }
    Ok(Frame {
        columns,
        n_rows: n,
        numbered: false,
        counted: false,
        joined: None,
        header_unit: header_unit_from_axis(&axis_unit),
    })
}

pub(crate) fn is_record_metadata_column(name: &str, value: &Value) -> bool {
    name != "row_index" && !value.is_object() && !value.is_array()
}

/// Map a decoded record axis unit to a `Frame` header_unit string.
fn header_unit_from_axis(unit: &str) -> String {
    match unit {
        "nm" | "cm-1" => unit.to_string(),
        "" => "index".to_string(),
        other => other.to_string(),
    }
}

/// A target value cell: numbers stay numeric; numeric-looking strings stay
/// strings (the assembler's `encode_categorical` does the to_numeric coercion).
fn target_cell(v: Option<Value>) -> Cell {
    match v {
        None | Some(Value::Null) => Cell::Na,
        Some(Value::Bool(b)) => Cell::Bool(b),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                Cell::Int(i)
            } else if n
                .as_u64()
                .is_some_and(|i| !crate::materialize::numeric::integer_exact_f64(i128::from(i)))
            {
                Cell::Str(n.to_string())
            } else {
                Cell::Float(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        Some(Value::String(s)) => Cell::Str(s),
        Some(other) => Cell::Str(other.to_string()),
    }
}

fn value_string(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

/// The signal that all records of one file load: the requested one, or the
/// default of Formats among the signals that have values.
pub(crate) fn select_signal(
    records: &[Value],
    params: &LoadingParams,
    file: &str,
) -> Result<Option<String>, SpecError> {
    let names: BTreeSet<&str> = records
        .iter()
        .filter_map(|record| record["signals"].as_object())
        .flat_map(|signals| signals.keys().map(String::as_str))
        .collect();
    let requested = params.format.values.get("signal");
    if let Some(name) = requested.filter(|v| py_truthy(v) && !names.is_empty()) {
        if name.as_str().is_some_and(|name| names.contains(name)) {
            return Ok(name.as_str().map(str::to_owned));
        }
        return Err(SpecError::new(format!(
            "loading.format.signal {} is not in {}; its signals: {}",
            py_repr(name),
            basename(file),
            py_repr(&names.into_iter().collect())
        )));
    }
    let outlines: Vec<RecordOutline> = records.iter().filter_map(outline).collect();
    Ok(default_signal_of(&outlines).map(str::to_owned))
}

/// What the rule of Formats reads of a record. Records that a host builds itself
/// may leave out the types and roles that Formats always writes.
fn outline(record: &Value) -> Option<RecordOutline> {
    let signal_type = |value: &Value| {
        SignalType::deserialize(&value["signal_type"]).unwrap_or(SignalType::Unknown)
    };
    let signals = record["signals"].as_object()?.iter();
    Some(RecordOutline {
        signal_type: signal_type(record),
        signals: signals
            .filter(|(_, signal)| has_values(signal))
            .map(|(name, signal)| {
                let role = signal["role"].as_str().unwrap_or_default().to_owned();
                let signal_type = signal_type(signal);
                (name.clone(), SignalOutline { signal_type, role })
            })
            .collect(),
    })
}

/// The named signal of one record, if the record has values for it.
pub(crate) fn record_signal<'a>(record: &'a Value, name: Option<&str>) -> Option<&'a Value> {
    record["signals"].get(name?).filter(|s| has_values(s))
}

fn has_values(signal: &Value) -> bool {
    signal["values"].as_array().is_some_and(|v| !v.is_empty())
}

fn signal_values(signal: &Value) -> Vec<f64> {
    signal
        .get("values")
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .map(|v| v.as_f64().unwrap_or(f64::NAN))
                .collect()
        })
        .unwrap_or_default()
}

fn signal_axis_values(signal: &Value) -> Result<Vec<f64>, SpecError> {
    signal
        .get("axis")
        .and_then(|axis| axis.get("values"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|value| value.is_number())
        .map(|value| {
            crate::materialize::numeric::exact_json_number_f64(value).map_err(SpecError::new)
        })
        .collect()
}

/// Axis labels: one per signal value. If the axis has fewer/zero entries, fall
/// back to positional indices so the column count always matches the signal.
/// Two detectors may measure at 975.6: the second column is `975.6#1`.
fn axis_labels_from_values(axis: &[f64], n_values: usize) -> Vec<String> {
    if axis.len() != n_values {
        return (0..n_values).map(|i| i.to_string()).collect();
    }
    let mut seen: HashMap<String, usize> = HashMap::new();
    axis.iter()
        .map(|&value| {
            let label = axis_label(value);
            let repeats = seen.entry(label.clone()).or_default();
            *repeats += 1;
            match *repeats {
                1 => label,
                n => format!("{label}#{}", n - 1),
            }
        })
        .collect()
}

fn axis_label(value: f64) -> String {
    if value.is_finite() && (value.fract().abs() < 1e-9) {
        format!("{}", value as i64)
    } else {
        crate::pyfmt::py_round(value, 6).to_string()
    }
}
