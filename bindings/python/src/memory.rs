// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Transport host tables into the file and array reader.

use nirs4all_io_facade::core::dataset_item::check_infinite;
use nirs4all_io_facade::core::materialize::InMemorySource;
use nirs4all_io_facade::core::spec::SpecError;
use nirs4all_io_facade::materialize::LoadLimits;
use nirs4all_io_facade::read_dataset::{float_table, MemoryTable};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyString};

pub(crate) fn tables(
    frames: &Bound<'_, PyAny>,
    limits: &LoadLimits,
) -> PyResult<Vec<InMemorySource>> {
    let error = |e: SpecError| PyValueError::new_err(e.message);
    let shapes = frames
        .try_iter()?
        .map(|frame| frame?.get_item("shape")?.extract())
        .collect::<PyResult<Vec<(u64, u64)>>>()?;
    limits.check_table_shapes(&shapes).map_err(error)?;
    let mut total = 0u64;
    let mut sources = Vec::new();
    for (frame, (height, width)) in frames.try_iter()?.zip(shapes) {
        let frame = frame?;
        let name = frame.get_item("name")?.extract()?;
        let columns: Vec<String> = frame.get_item("columns")?.extract()?;
        let named: bool = frame.get_item("named")?.extract()?;
        let counted = frame.get_item("counted")?.extract()?;
        if let Ok(buffer) = frame.get_item("float64") {
            let record = width.saturating_mul(8);
            let bytes = height.saturating_mul(record);
            total = total.saturating_add(bytes);
            limits
                .check_table_bytes(8, record, bytes, total)
                .map_err(error)?;
            let data = buffer.call0()?;
            let dtype: String = frame.get_item("source_dtype")?.extract()?;
            sources.push(
                float_table(name, &columns, named, counted, &dtype, data.extract()?)
                    .map_err(error)?,
            );
        } else {
            let mut rows = Vec::new();
            let mut bytes = 0u64;
            for row in frame.get_item("rows")?.try_iter()? {
                let row = row?;
                let mut record = 0u64;
                let mut field = 0u64;
                let mut infinite = 0;
                for cell in row.try_iter()? {
                    let cell = cell?;
                    if cell
                        .cast::<PyFloat>()
                        .is_ok_and(|v| v.value().is_infinite())
                    {
                        infinite += 1;
                    }
                    let size = match cell.cast::<PyString>() {
                        Ok(text) => text.to_str()?.len() as u64,
                        Err(_) => 8,
                    };
                    field = field.max(size);
                    record = record.saturating_add(size);
                }
                check_infinite(infinite).map_err(PyValueError::new_err)?;
                bytes = bytes.saturating_add(record);
                total = total.saturating_add(record);
                limits
                    .check_table_bytes(field, record, bytes, total)
                    .map_err(error)?;
                rows.push(
                    pythonize::depythonize(&row)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                );
            }
            sources.push(
                MemoryTable {
                    name,
                    columns,
                    named: Some(named),
                    counted,
                    rows,
                }
                .into_source()
                .map_err(error)?,
            );
        }
    }
    Ok(sources)
}
