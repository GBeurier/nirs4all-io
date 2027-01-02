// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! `filters`: the rows that are read of a table with its own types, in the form of pyarrow.

use std::cmp::Ordering;

use serde_json::Value;

use crate::pyfmt::{py_repr, py_repr_str};
use crate::spec::dataset_spec::LoadingParams;
use crate::spec::SpecError;

use super::frame::{Cell, Frame};

struct Condition<'a> {
    column: &'a str,
    operator: &'a str,
    value: &'a Value,
}

fn condition(entry: &Value) -> Option<Condition<'_>> {
    let [Value::String(column), Value::String(operator), value] = entry.as_array()?.as_slice()
    else {
        return None;
    };
    let several = match operator.as_str() {
        "in" | "not in" => true,
        "=" | "==" | "!=" | "<" | "<=" | ">" | ">=" => false,
        _ => return None,
    };
    (several == value.is_array() && !value.is_null()).then_some(Condition {
        column,
        operator,
        value,
    })
}

fn group(entries: &[Value]) -> Option<Vec<Condition<'_>>> {
    entries.iter().map(condition).collect()
}

/// The groups of conditions: a row is read when every condition of one group holds.
fn groups(params: &LoadingParams) -> Result<Vec<Vec<Condition<'_>>>, SpecError> {
    let value = params.format.values.get("filters").unwrap_or(&Value::Null);
    let entries = match value {
        Value::Null => return Ok(Vec::new()),
        Value::Array(entries) => entries.as_slice(),
        _ => &[],
    };
    let nested = entries.iter().all(|entry| entry[0].is_array());
    let groups: Option<Vec<_>> = match nested {
        true => entries
            .iter()
            .map(|entry| group(entry.as_array()?))
            .collect(),
        false => group(entries).map(|one| vec![one]),
    };
    groups.filter(|groups| !groups.is_empty()).ok_or_else(|| {
        SpecError::new(format!(
            "loading.format.filters must be a list of conditions such as ['site', '==', 'A'], \
             which all hold, or a list of such lists, of which one holds; the operators are =, ==, \
             !=, <, <=, >, >=, in and not in; got {}",
            py_repr(value)
        ))
    })
}

/// The columns that `filters` reads.
pub fn filter_columns(params: &LoadingParams) -> Result<Vec<String>, SpecError> {
    let groups = groups(params)?;
    let conditions = groups.iter().flatten();
    Ok(conditions.map(|one| one.column.to_string()).collect())
}

/// How a cell compares with a value. `None` is a missing cell, and the error another type.
fn order(cell: &Cell, value: &Value) -> Result<Option<Ordering>, ()> {
    match (cell, value) {
        (Cell::Na, _) => Ok(None),
        (Cell::Float(number), _) if number.is_nan() => Ok(None),
        (Cell::Float(number), Value::Number(value)) => {
            Ok(value.as_f64().and_then(|value| number.partial_cmp(&value)))
        }
        (Cell::Int(number), Value::Number(value)) => Ok(match value.as_i64() {
            Some(value) => Some(number.cmp(&value)),
            None => value
                .as_f64()
                .and_then(|value| (*number as f64).partial_cmp(&value)),
        }),
        (Cell::Str(text), Value::String(value)) => Ok(Some(text.cmp(value))),
        (Cell::Bool(flag), Value::Bool(value)) => Ok(Some(flag.cmp(value))),
        _ => Err(()),
    }
}

/// Whether the condition holds. As in pyarrow, a missing cell only meets `not in`.
fn holds(cell: &Cell, condition: &Condition<'_>) -> Result<bool, ()> {
    if let Value::Array(values) = condition.value {
        let mut found = false;
        for value in values {
            found |= order(cell, value)? == Some(Ordering::Equal);
        }
        return Ok(found == (condition.operator == "in"));
    }
    let Some(order) = order(cell, condition.value)? else {
        return Ok(false);
    };
    Ok(match condition.operator {
        "!=" => order.is_ne(),
        "<" => order.is_lt(),
        "<=" => order.is_le(),
        ">" => order.is_gt(),
        ">=" => order.is_ge(),
        _ => order.is_eq(),
    })
}

/// The rows of a table that `filters` keeps, or `None` without filters.
pub fn filtered_rows(frame: &Frame, params: &LoadingParams) -> Result<Option<Frame>, SpecError> {
    let groups = groups(params)?;
    if groups.is_empty() {
        return Ok(None);
    }
    let mut kept = vec![false; frame.n_rows];
    for group in &groups {
        let mut rows = vec![true; frame.n_rows];
        for condition in group {
            let column = frame.column(condition.column).ok_or_else(|| {
                SpecError::new(format!(
                    "loading.format.filters: {} is not a column of the table; available: {:?}",
                    py_repr_str(condition.column),
                    frame.column_names()
                ))
            })?;
            for (row, cell) in rows.iter_mut().zip(&column.values) {
                *row &= holds(cell, condition).map_err(|()| {
                    SpecError::new(format!(
                        "loading.format.filters compares the column {} with {}, which is of another type",
                        py_repr_str(condition.column),
                        py_repr(condition.value)
                    ))
                })?;
            }
        }
        for (kept, row) in kept.iter_mut().zip(rows) {
            *kept |= row;
        }
    }
    Ok(Some(frame.mask_rows(&kept)))
}
