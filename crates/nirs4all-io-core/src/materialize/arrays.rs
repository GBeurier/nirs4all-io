// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The table that a source reads from a NumPy or MATLAB file.
//!
//! `nirs4all-formats` decodes the file. Here a source chooses one of its arrays, with the
//! loading parameter `key` for a `.npz` file and `variable` for a `.mat` file.

use nirs4all_formats_core::{
    ArrayFile, ArrayFormat, ArrayNumbers, ArrayValues, FileArray, NumberKind,
};
use serde_json::Value;

use super::frame::{Cell, Column, Frame};
use super::loaders::TabularReadLimits;
use crate::spec::dataset_spec::LoadingParams;
use crate::spec::SpecError;

/// The array of the file `name` that `params` chooses, as a table whose columns are `0`, `1`...
/// An array of one dimension is one column. NaN and an empty text are missing cells.
/// MATLAB has no array of one dimension, and `[1 2 3]` is a row: when the source gives one value
/// for each sample (`by_sample`, all but the spectra), one row of a `.mat` file is one column.
///
/// # Errors
/// When the choice is missing or wrong, or when the array holds no table of numbers or texts.
pub fn array_table(
    file: &ArrayFile,
    name: &str,
    params: &LoadingParams,
    by_sample: bool,
    limits: Option<TabularReadLimits>,
) -> Result<Frame, SpecError> {
    let array = chosen_array(file, name, params)?;
    let label = if array.name.is_empty() {
        name.to_string()
    } else {
        format!("{name}: the array '{}'", array.name)
    };
    let values = array.values.as_ref().map_err(|reason| {
        SpecError::new(format!(
            "{label} cannot be read as a table: {reason}. Give it as numbers or texts, or in a text table"
        ))
    })?;
    let (rows, columns) = match array.shape[..] {
        [rows] => (rows, 1),
        [1, values] if by_sample && matches!(file.format, ArrayFormat::Mat) => (values, 1),
        [rows, columns] => (rows, columns),
        _ => {
            return Err(SpecError::new(format!(
                "{label}: an array must have one or two dimensions, not {}",
                array.shape.len()
            )))
        }
    };
    if let Some(limits) = limits {
        limits.check_shape(rows as u64, columns as u64)?;
    }
    if matches!(values, ArrayValues::Numbers(numbers) if numbers.values.iter().any(|value| value.is_infinite()))
    {
        return Err(SpecError::new(format!(
            "{label}: infinite array values cannot be represented by the dataset wire"
        )));
    }
    let column = |index: usize| {
        let cells = (0..rows).map(|row| cell(values, row * columns + index));
        let mut column = Column::from_array(&index.to_string(), cells.collect());
        if let ArrayValues::Numbers(numbers) = values {
            column.source_dtype = match (file.format, numbers.kind, numbers.item_size) {
                (ArrayFormat::Npy, NumberKind::Float, Some(4)) => Some("float32".into()),
                (ArrayFormat::Npy, NumberKind::Float, Some(8)) => Some("float64".into()),
                _ => None,
            };
        }
        column
    };
    let mut table = Frame::from_columns((0..columns).map(column).collect(), "index");
    table.numbered = true;
    table.n_rows = rows;
    Ok(table)
}

/// Whether the array that `params` chooses has one dimension: samples of one value, or one
/// spectrum. Only a configuration tells.
pub fn is_vector(file: &ArrayFile, name: &str, params: &LoadingParams) -> Result<bool, SpecError> {
    Ok(chosen_array(file, name, params)?.shape.len() == 1)
}

fn chosen_array<'a>(
    file: &'a ArrayFile,
    name: &str,
    params: &LoadingParams,
) -> Result<&'a FileArray, SpecError> {
    let option = match file.format {
        ArrayFormat::Npy => "",
        ArrayFormat::Npz => "key",
        ArrayFormat::Mat => "variable",
    };
    let named = match params.format.values.get(option) {
        None | Some(Value::Null) => None,
        Some(Value::String(chosen)) => Some(chosen.as_str()).filter(|chosen| !chosen.is_empty()),
        Some(_) => {
            return Err(SpecError::new(format!(
                "the loading parameter '{option}' must be the name of an array"
            )))
        }
    };
    let found = match named {
        Some(chosen) => file.arrays.iter().find(|array| array.name == chosen),
        // One array that can be read beside others that cannot is the only choice.
        None => only(file.arrays.iter())
            .or_else(|| only(file.arrays.iter().filter(|array| array.values.is_ok()))),
    };
    found.ok_or_else(|| {
        if file.arrays.is_empty() {
            return SpecError::new(format!("{name} has no array"));
        }
        let names: Vec<&str> = file
            .arrays
            .iter()
            .map(|array| array.name.as_str())
            .collect();
        let reason = named.map_or("holds several arrays".to_string(), |chosen| {
            format!("has no array '{chosen}'")
        });
        SpecError::new(format!(
            "{name} {reason}: {}. Name the one to read with the loading parameter '{option}'",
            names.join(", ")
        ))
    })
}

fn only<'a>(mut arrays: impl Iterator<Item = &'a FileArray>) -> Option<&'a FileArray> {
    arrays.next().filter(|_| arrays.next().is_none())
}

fn cell(values: &ArrayValues, index: usize) -> Cell {
    match values {
        ArrayValues::Numbers(numbers) => number_cell(numbers, index),
        ArrayValues::Texts(texts) if texts[index].is_empty() => Cell::Na,
        ArrayValues::Texts(texts) => Cell::Str(texts[index].clone()),
    }
}

fn number_cell(numbers: &ArrayNumbers, index: usize) -> Cell {
    // The first whole number above the 64-bit integers.
    const ABOVE: f64 = 9_223_372_036_854_775_808.0;
    let value = numbers.values[index];
    match numbers.kind {
        NumberKind::Boolean => Cell::Bool(value != 0.0),
        NumberKind::Integer if value < ABOVE => Cell::Int(value as i64),
        _ if value.is_nan() => Cell::Na,
        _ => Cell::Float(value),
    }
}
