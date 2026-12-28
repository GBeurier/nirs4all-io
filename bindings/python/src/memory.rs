// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Python typed-array transport into the existing fs-free assembly owner.

use std::collections::HashMap;

use nirs4all_io_facade::core::materialize::{
    assemble_in_memory_with_storage_and_tabular_limits, Cell, Column, Frame, InMemorySource,
    SourcePayload,
};
use nirs4all_io_facade::core::spec::{validate_spec, DatasetSpec};
use nirs4all_io_facade::materialize::LoadLimits;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyString};
use pythonize::depythonize;
use serde_json::Value;

#[pyfunction]
#[pyo3(signature = (limits=None))]
pub fn resolved_load_limits(
    py: Python<'_>,
    limits: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let limits = super::parse_load_limits(limits)?;
    super::to_py(
        py,
        &serde_json::to_value(limits).map_err(|e| PyValueError::new_err(e.to_string()))?,
    )
}

#[pyfunction]
#[pyo3(signature = (spec, frames, *, limits=None, summary=false, storage=None))]
pub fn assemble_frames(
    py: Python<'_>,
    spec: &Bound<'_, PyAny>,
    frames: &Bound<'_, PyAny>,
    limits: Option<&Bound<'_, PyAny>>,
    summary: bool,
    storage: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let limits = super::parse_load_limits(limits)?;
    let options = super::parse_numeric_storage(storage)?;
    let spec: Value = depythonize(spec).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let spec = DatasetSpec::from_value(&spec).map_err(|e| PyValueError::new_err(e.message))?;
    validate_spec(&spec).map_err(|e| PyValueError::new_err(e.message))?;
    let sources = tables(frames, &limits)?;
    let assembled = assemble_in_memory_with_storage_and_tabular_limits(
        &spec,
        &sources,
        &HashMap::new(),
        None,
        Some(limits.tabular()),
        &options,
    )
    .map_err(|e| PyValueError::new_err(e.message))?;
    let value: Value = if summary {
        assembled.to_summary_value()
    } else {
        super::full_with_findings(&assembled)?
    };
    super::to_py(py, &value)
}

/// Read the tables of the host: `name`, `columns` and `rows` of cells, or `float64`
/// with the bytes of a table of numbers.
pub(crate) fn tables(
    frames: &Bound<'_, PyAny>,
    limits: &LoadLimits,
) -> PyResult<Vec<InMemorySource>> {
    // Admit Python-owned payload shapes and string bytes before depythonize
    // duplicates them into serde_json trees. Public Python adapters perform
    // the same admission before ndarray.tolist(), but this raw entry is safe
    // to call directly as well.
    if frames.len()? as u64 > limits.max_files {
        return Err(PyValueError::new_err("memory source count exceeds limit"));
    }
    let mut cells = 0_u64;
    let mut bytes = 0_u64;
    for frame in frames.try_iter()? {
        let frame = frame?;
        let columns = frame.get_item("columns")?.len()?;
        // Bytes hold the cells of a table of numbers, row by row.
        if let Ok(data) = frame.get_item("float64") {
            bytes = bytes.saturating_add(data.len()? as u64);
            if bytes > limits.max_decoded_total_bytes {
                return Err(PyValueError::new_err(
                    "memory payload exceeds aggregate byte limit",
                ));
            }
            continue;
        }
        let rows = frame.get_item("rows")?;
        limits
            .tabular()
            .check_shape(rows.len()? as u64, columns as u64)
            .map_err(|e| PyValueError::new_err(e.message))?;
        cells = cells
            .checked_add((rows.len()? as u64).saturating_mul(columns as u64))
            .ok_or_else(|| PyValueError::new_err("memory cell count overflow"))?;
        if cells > limits.max_cells {
            return Err(PyValueError::new_err("memory cells exceed aggregate limit"));
        }
        let start = bytes;
        for row in rows.try_iter()? {
            let row = row?;
            if row.len()? != columns {
                return Err(PyValueError::new_err("memory frame is not rectangular"));
            }
            let row_start = bytes;
            for cell in row.try_iter()? {
                let cell = cell?;
                if let Ok(value) = cell.cast::<PyFloat>() {
                    if value.value().is_infinite() {
                        return Err(PyValueError::new_err(
                            "infinite array values cannot be represented by the dataset wire",
                        ));
                    }
                }
                let size = if let Ok(text) = cell.cast::<PyString>() {
                    text.to_str()?.len() as u64
                } else {
                    8
                };
                if size > limits.max_field_bytes {
                    return Err(PyValueError::new_err("memory field exceeds byte limit"));
                }
                bytes = bytes
                    .checked_add(size)
                    .ok_or_else(|| PyValueError::new_err("memory byte count overflow"))?;
                if bytes > limits.max_decoded_total_bytes {
                    return Err(PyValueError::new_err(
                        "memory payload exceeds aggregate byte limit",
                    ));
                }
            }
            if bytes - row_start > limits.max_record_bytes {
                return Err(PyValueError::new_err("memory record exceeds byte limit"));
            }
        }
        if bytes - start > limits.max_decoded_file_bytes {
            return Err(PyValueError::new_err("memory source exceeds byte limit"));
        }
    }
    let mut sources = Vec::new();
    let mut total_cells = 0_u64;
    for frame in frames.try_iter()? {
        let frame = frame?;
        let numbered = frame.contains("named")? && !frame.get_item("named")?.extract::<bool>()?;
        let counted = frame.contains("counted")? && frame.get_item("counted")?.extract::<bool>()?;
        let table = |columns| Frame {
            numbered, counted,
            ..Frame::from_columns(columns, if numbered { "index" } else { "text" })
        };
        if let Ok(data) = frame.get_item("float64") {
            let name: String = frame.get_item("name")?.extract()?;
            let names: Vec<String> = frame.get_item("columns")?.extract()?;
            let dtype = frame.get_item("source_dtype")?.extract()?;
            let table = table(number_columns(data.extract()?, &names, dtype, limits)?);
            sources.push(InMemorySource {
                name,
                payload: SourcePayload::Frame(table),
            });
            continue;
        }
        let value: Value = depythonize(&frame).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let name = value["name"]
            .as_str()
            .ok_or_else(|| PyValueError::new_err("frame name required"))?;
        let names = value["columns"]
            .as_array()
            .ok_or_else(|| PyValueError::new_err("frame columns required"))?;
        let rows = value["rows"]
            .as_array()
            .ok_or_else(|| PyValueError::new_err("frame rows required"))?;
        limits
            .tabular()
            .check_shape(rows.len() as u64, names.len() as u64)
            .map_err(|e| PyValueError::new_err(e.message))?;
        total_cells = total_cells
            .checked_add((rows.len() as u64).saturating_mul(names.len() as u64))
            .ok_or_else(|| PyValueError::new_err("memory cell count overflow"))?;
        if total_cells > limits.max_cells {
            return Err(PyValueError::new_err("memory cells exceed aggregate limit"));
        }
        if rows
            .iter()
            .any(|row| row.as_array().is_none_or(|row| row.len() != names.len()))
        {
            return Err(PyValueError::new_err("memory frame is not rectangular"));
        }
        let mut columns = Vec::new();
        for (index, column) in names.iter().enumerate() {
            let column = column
                .as_str()
                .ok_or_else(|| PyValueError::new_err("column name must be text"))?;
            let cells: PyResult<Vec<Cell>> = rows
                .iter()
                .map(|row| match &row[index] {
                    Value::Null => Ok(Cell::Na),
                    Value::Bool(v) => Ok(Cell::Bool(*v)),
                    Value::String(v) => Ok(Cell::Str(v.clone())),
                    Value::Number(v) => {
                        if let Some(v) = v.as_i64() {
                            Ok(Cell::Int(v))
                        } else {
                            v.as_f64()
                                .map(Cell::Float)
                                .ok_or_else(|| PyValueError::new_err("invalid numeric cell"))
                        }
                    }
                    _ => Err(PyValueError::new_err("array cells must be scalar")),
                })
                .collect();
            columns.push(Column::from_array(column, cells?));
        }
        sources.push(InMemorySource {
            name: name.into(),
            payload: SourcePayload::Frame(table(columns)),
        });
    }
    Ok(sources)
}

/// A table from little-endian numbers, row by row. NaN is a missing cell.
fn number_columns(
    data: &[u8],
    names: &[String],
    dtype: String,
    limits: &LoadLimits,
) -> PyResult<Vec<Column>> {
    let width = names.len();
    if width == 0 || !data.len().is_multiple_of(8 * width) {
        return Err(PyValueError::new_err("memory frame is not rectangular"));
    }
    let rows = data.len() / (8 * width);
    limits
        .tabular()
        .check_shape(rows as u64, width as u64)
        .map_err(|e| PyValueError::new_err(e.message))?;
    let cell = |row: usize, column: usize| {
        let start = 8 * (row * width + column);
        let bytes: [u8; 8] = data[start..start + 8].try_into().expect("eight bytes");
        match f64::from_le_bytes(bytes) {
            value if value.is_nan() => Ok(Cell::Na),
            value if value.is_infinite() => Err(PyValueError::new_err(
                "infinite array values cannot be represented by the dataset wire",
            )),
            value => Ok(Cell::Float(value)),
        }
    };
    names
        .iter()
        .enumerate()
        .map(|(column, name)| {
            let cells: PyResult<Vec<Cell>> = (0..rows).map(|row| cell(row, column)).collect();
            Ok(Column::from_cells(name, cells?).with_source_dtype(Some(dtype.clone())))
        })
        .collect()
}
