// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Native core of the pyo3 Python binding (EPIC 11.1). Compiled as
//! `nirs4all_io._native`; the user-facing `nirs4all_io` package
//! (`bindings/python/python/nirs4all_io`) wraps it and adds the lazy
//! SpectroDataset adapter.
//!
//! The JSON surface (`infer` / `to_spec` / `validate`) and the materialized
//! exports (`load_summary` = rounded structural summary, `assembled_full` =
//! full-precision arrays for the SpectroDataset adapter) return native Python
//! objects via `pythonize`. Nothing here imports `nirs4all`.

use nirs4all_io_facade::api::{
    load_assembled_with_limits, load_package_with_tables, Input, LoadLimits,
};
use nirs4all_io_facade::core::dataset_rows::DatasetRows;
use nirs4all_io_facade::core::file_rows::FileRows;
use nirs4all_io_facade::core::infer::detectors::TASK_THRESHOLD;
use nirs4all_io_facade::core::materialize::{
    AssembledDataset, DatasetPackage, NumericStorage, NumericStorageOptions,
};
use nirs4all_io_facade::core::spec::{validate_spec, DatasetSpec};
use nirs4all_io_facade::infer::{infer_path, infer_paths};
use nirs4all_io_facade::materialize;
use nirs4all_io_facade::read_dataset;
use pyo3::exceptions::{PyFileNotFoundError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyFloat, PyInt};
use pythonize::{depythonize, pythonize};
use serde_json::Value;
use std::path::PathBuf;

mod memory;

/// A view stays in Rust between reads. Only selected positions cross into NumPy.
#[pyclass(
    skip_from_py_object,
    module = "nirs4all_io._native",
    name = "DatasetView"
)]
#[derive(Clone, Default)]
struct PyDatasetView(nirs4all_io_facade::core::dataset_view::DatasetView);

fn arguments(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    depythonize(value).map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pymethods]
impl PyDatasetView {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    fn __getstate__(&self) -> PyResult<String> {
        serde_json::to_string(&self.0).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn __setstate__(&mut self, state: &str) -> PyResult<()> {
        self.0 = serde_json::from_str(state).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    fn declared(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(pythonize(py, self.0.declared())
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .unbind())
    }

    fn ask(&self, operation: &str, options: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let answer = self
            .0
            .ask(operation, &arguments(options)?)
            .map_err(PyValueError::new_err)?;
        to_py(options.py(), &answer)
    }

    fn change(&mut self, operation: &str, options: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let answer = self
            .0
            .change(operation, arguments(options)?)
            .map_err(PyValueError::new_err)?;
        to_py(options.py(), &answer)
    }

    fn indices<'py>(
        &self,
        kind: &str,
        options: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let rows = self
            .0
            .indices(kind, &arguments(options)?)
            .map_err(PyValueError::new_err)?;
        let width = std::mem::size_of::<usize>();
        PyBytes::new_with(options.py(), rows.len() * width, |bytes| {
            for (dest, row) in bytes.chunks_exact_mut(width).zip(rows) {
                dest.copy_from_slice(&row.to_ne_bytes());
            }
            Ok(())
        })
    }
}

/// Convert a Python argument into a facade [`Input`]: `str` → path, a sequence of
/// `str` → file list, a `dict`/mapping → spec.
fn to_input(obj: &Bound<'_, PyAny>, base: Option<PathBuf>) -> PyResult<Input> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok(match base {
            Some(base) => Input::PathBeside(s, base),
            None => Input::Path(s),
        });
    }
    if let Ok(paths) = obj.extract::<Vec<String>>() {
        return Ok(Input::Paths(paths));
    }
    let value: Value = depythonize(obj).map_err(|e| {
        PyTypeError::new_err(format!("input is not a path, file list, or spec dict: {e}"))
    })?;
    if value.is_object() {
        Ok(Input::Spec(value))
    } else {
        Err(PyTypeError::new_err(
            "input must be a path (str), file list (sequence of str), or spec (dict)",
        ))
    }
}

fn to_py(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    Ok(pythonize(py, value)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .unbind())
}

/// Detect task type through the existing IO owner, using its f64 contract.
#[pyfunction]
#[pyo3(signature = (y, threshold=TASK_THRESHOLD))]
fn detect_task_type(y: Vec<f64>, threshold: f64) -> (String, f64) {
    let (task_type, score) = nirs4all_io_facade::core::infer::detect_task_type(&y, threshold);
    (task_type.to_owned(), score)
}

/// Detect the task of a target column: `(number, text)` of each cell.
#[pyfunction]
fn detect_target_task(cells: Vec<(f64, Option<String>)>) -> (String, f64) {
    let (task_type, score) = nirs4all_io_facade::core::infer::detect_target_task(&cells);
    (task_type.to_owned(), score)
}

/// Format of a fold file by its extension, or None for another kind of file.
#[pyfunction]
fn fold_file_format(path: PathBuf) -> Option<&'static str> {
    materialize::fold_file_format(&path)
}

/// Read the `(train, validation)` row numbers of a CSV, JSON, YAML or TXT fold file, or the names
/// of the samples when the file has them.
#[pyfunction]
fn parse_fold_file(py: Python<'_>, path: PathBuf, format: &str) -> PyResult<Py<PyAny>> {
    if !path.exists() {
        return Err(PyFileNotFoundError::new_err(format!(
            "Fold file not found: {}",
            path.display()
        )));
    }
    let file = materialize::parse_fold_file(&path, format)
        .map_err(|e| PyValueError::new_err(e.message))?;
    let Some(samples) = &file.samples else {
        return Ok(file.folds.into_pyobject(py)?.into_any().unbind());
    };
    let named = |side: &[i64]| {
        let names = side
            .iter()
            .map(|place| samples.names[*place as usize].as_str());
        names.collect::<Vec<_>>()
    };
    let folds = file
        .folds
        .iter()
        .map(|(train, held)| (named(train), named(held)));
    let folds = folds.collect::<Vec<_>>();
    Ok(folds.into_pyobject(py)?.into_any().unbind())
}

/// Read a JSON or YAML dataset without changing the outer envelope.
#[pyfunction]
fn dataset_document(py: Python<'_>, source: &str, is_path: bool) -> PyResult<Py<PyAny>> {
    let value = read_dataset::dataset_document(source, is_path)
        .map_err(|error| PyValueError::new_err(error.message))?;
    to_py(py, &value)
}

/// Validate a declared float cell through the numeric owner before host casting.
#[pyfunction]
fn declared_float_cell(
    py: Python<'_>,
    cell: &Bound<'_, PyAny>,
    dtype: &str,
) -> PyResult<Py<PyAny>> {
    let storage = match dtype {
        "float32" => NumericStorage::Float32,
        "float64" => NumericStorage::Float64,
        _ => return Err(PyValueError::new_err("dtype must be float32 or float64")),
    };
    let value = if cell.is_exact_instance_of::<PyInt>() {
        if let Ok(integer) = cell.extract::<i64>() {
            Value::from(integer)
        } else if let Ok(integer) = cell.extract::<u64>() {
            Value::from(integer)
        } else {
            // Never retry an out-of-domain Python integer through f64.
            return Err(PyValueError::new_err(
                "Integer numeric value is outside the supported i64/u64 domain",
            ));
        }
    } else if cell.is_exact_instance_of::<PyFloat>() {
        let value = cell.extract::<f64>()?;
        serde_json::Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| PyValueError::new_err("Observed numeric values must be finite"))?
    } else {
        return Err(PyTypeError::new_err(
            "declared float cells must be exact builtin int or finite float values",
        ));
    };
    let normalized = storage
        .json_number(&value, Some(dtype))
        .map_err(PyValueError::new_err)?;
    if storage == NumericStorage::Float64 {
        // Validation must not turn an admitted original Python integer into a float.
        Ok(cell.clone().unbind())
    } else {
        Ok(PyFloat::new(py, normalized).into_any().unbind())
    }
}

/// Inspect a data input and return the scored DatasetPlan as a dict.
#[pyfunction]
#[pyo3(signature = (input, conventions=None, params=None, file_params=None))]
fn infer(
    py: Python<'_>,
    input: &Bound<'_, PyAny>,
    conventions: Option<Vec<String>>,
    params: Option<&Bound<'_, PyAny>>,
    file_params: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let options = nirs4all_io_facade::core::infer::InferOptions {
        conventions: conventions.unwrap_or_default(),
        params: match params {
            Some(value) => depythonize(value)
                .map_err(|e| PyValueError::new_err(format!("invalid params: {e}")))?,
            None => serde_json::json!({}),
        },
        file_params: match file_params {
            Some(value) => depythonize(value)
                .map_err(|e| PyValueError::new_err(format!("invalid file_params: {e}")))?,
            None => Default::default(),
        },
    };
    let plan = match to_input(input, None)? {
        Input::Path(p) | Input::PathBeside(p, _) => infer_path(&p, &options),
        Input::Paths(ps) => infer_paths(&ps, &options),
        Input::Spec(_) => {
            return Err(PyValueError::new_err(
                "infer needs a data input (path or file list), not a spec",
            ))
        }
    }
    .map_err(|e| PyValueError::new_err(e.message))?;
    to_py(py, &plan.to_value())
}

/// Normalize an input into a canonical DatasetSpec dict.
#[pyfunction]
#[pyo3(signature = (input, conventions=None, name=None, base_dir=None, tables=Vec::new()))]
fn to_spec(
    py: Python<'_>,
    input: &Bound<'_, PyAny>,
    conventions: Option<Vec<String>>,
    name: Option<String>,
    base_dir: Option<std::path::PathBuf>,
    tables: Vec<String>,
) -> PyResult<Py<PyAny>> {
    let value = read_dataset::portable_spec(
        &to_input(input, None)?,
        conventions.as_deref(),
        name.as_deref(),
        base_dir.as_deref(),
        &tables,
    )
    .map_err(|e| PyValueError::new_err(e.message))?;
    to_py(py, &value)
}

/// Validate a DatasetSpec (a dict or a JSON string); raises `ValueError` if invalid.
#[pyfunction]
fn validate(spec: &Bound<'_, PyAny>) -> PyResult<()> {
    let value: Value = if let Ok(s) = spec.extract::<String>() {
        nirs4all_io_facade::core::canonical_json::parse_json_value(&s)
            .map_err(|e| PyValueError::new_err(format!("invalid spec JSON: {e}")))?
    } else {
        depythonize(spec)
            .map_err(|e| PyTypeError::new_err(format!("spec must be a dict or JSON string: {e}")))?
    };
    let spec = DatasetSpec::from_value(&value).map_err(|e| PyValueError::new_err(e.message))?;
    validate_spec(&spec).map_err(|e| PyValueError::new_err(e.message))?;
    Ok(())
}

/// Materialize an input and return the rounded structural summary dict
/// (target="assembled").
#[pyfunction]
#[pyo3(signature = (input, conventions=None, name=None, *, limits=None, base_dir=None, tables=None))]
fn load_summary(
    py: Python<'_>,
    input: &Bound<'_, PyAny>,
    conventions: Option<Vec<String>>,
    name: Option<String>,
    limits: Option<&Bound<'_, PyAny>>,
    base_dir: Option<PathBuf>,
    tables: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Some(tables) = tables {
        let limits = parse_load_limits(limits)?;
        let package = load_package_with_tables(
            &to_input(input, base_dir)?,
            conventions.as_deref(),
            name.as_deref(),
            limits,
            &Default::default(),
            memory::tables(tables, &limits)?,
        )
        .map_err(|e| PyValueError::new_err(e.message))?;
        return to_py(py, &package.to_assembled().to_summary_value());
    }
    let assembled = load_assembled_with_limits(
        &to_input(input, base_dir)?,
        conventions.as_deref(),
        name.as_deref(),
        parse_load_limits(limits)?,
    )
    .map_err(|e| PyValueError::new_err(e.message))?;
    to_py(py, &assembled.to_summary_value())
}

/// Materialize an input and return the full-precision arrays dict consumed by the
/// Python SpectroDataset adapter (X/y/processing matrices, metadata, weights, folds).
#[pyfunction]
#[pyo3(signature = (input, conventions=None, name=None, *, limits=None, storage=None, tables=None, base_dir=None))]
fn assembled_full(
    py: Python<'_>,
    input: &Bound<'_, PyAny>,
    conventions: Option<Vec<String>>,
    name: Option<String>,
    limits: Option<&Bound<'_, PyAny>>,
    storage: Option<&Bound<'_, PyAny>>,
    tables: Option<&Bound<'_, PyAny>>,
    base_dir: Option<PathBuf>,
) -> PyResult<Py<PyAny>> {
    let options = parse_numeric_storage(storage)?;
    let limits = parse_load_limits(limits)?;
    let tables = match tables {
        Some(tables) => memory::tables(tables, &limits)?,
        None => vec![],
    };
    let package = load_package_with_tables(
        &to_input(input, base_dir)?,
        conventions.as_deref(),
        name.as_deref(),
        limits,
        &options,
        tables,
    )
    .map_err(|e| PyValueError::new_err(e.message))?;
    to_py(py, &full_with_findings(&package.to_assembled())?)
}

/// Read the files, the configuration or the tables of a request as the rows of a dataset. Returns
/// what they declare, the bytes of the matrix of each source as numbers of 64 bits, and warnings.
#[pyfunction]
#[pyo3(signature = (request, *, limits=None, tables=None))]
fn load_rows(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    limits: Option<&Bound<'_, PyAny>>,
    tables: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Py<PyAny>, Vec<Py<PyBytes>>, Vec<String>)> {
    let limits = parse_load_limits(limits)?;
    let tables = match tables {
        Some(tables) => memory::tables(tables, &limits)?,
        None => vec![],
    };
    let read = read_dataset::read_rows(dataset_request(request)?, tables, limits);
    file_rows(py, read.map_err(|e| PyValueError::new_err(e.message))?)
}

/// What a request names, without reading its data: the specification, the declared rows and
/// warnings. `tables` are the names of the tables of the host.
#[pyfunction]
fn describe_rows(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    tables: Vec<String>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Vec<String>)> {
    let described = read_dataset::describe(dataset_request(request)?, &tables);
    let (request, warnings) = described.map_err(|e| PyValueError::new_err(e.message))?;
    let input = request.input.unwrap_or_default();
    Ok((
        to_py(py, &input)?,
        to_py(py, &request.rows.into())?,
        warnings,
    ))
}

/// The complete rows that a host declares about its matrices, from their shapes.
#[pyfunction]
fn declared_rows(
    py: Python<'_>,
    rows: &Bound<'_, PyAny>,
    shapes: Vec<(usize, usize)>,
) -> PyResult<Py<PyAny>> {
    let rows = depythonize(rows).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let rows = nirs4all_io_facade::core::dataset_item::rows_of_shapes(rows, &shapes);
    let rows = serde_json::to_value(rows.map_err(PyValueError::new_err)?);
    to_py(py, &rows.map_err(|e| PyValueError::new_err(e.to_string()))?)
}

/// The settings of a dataset with those that a user declares over them.
#[pyfunction]
fn declare_settings(
    py: Python<'_>,
    settings: &Bound<'_, PyAny>,
    declared: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let read = |given: &Bound<'_, PyAny>| {
        depythonize(given).map_err(|error| PyValueError::new_err(error.to_string()))
    };
    let mut settings = read(settings)?;
    nirs4all_io_facade::core::row_settings::declare_settings(&mut settings, read(declared)?)
        .map_err(PyValueError::new_err)?;
    to_py(py, &settings.into())
}

/// The name of a signal in a specification, from any of its names. An unknown one is refused with the list.
#[pyfunction]
fn normalize_signal_type(name: &str) -> PyResult<&'static str> {
    nirs4all_io_facade::core::spec::enums::SignalType::coerce_str(name, "signal_type")
        .map(|signal| signal.value())
        .map_err(|e| PyValueError::new_err(e.message))
}

fn dataset_request(request: &Bound<'_, PyAny>) -> PyResult<read_dataset::DatasetRequest> {
    depythonize(request)
        .map_err(|error| PyValueError::new_err(format!("the request of a dataset: {error}")))
}

/// The rows of assembled values, as `load_rows` gives them.
#[pyfunction]
fn assembled_rows(
    py: Python<'_>,
    full: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Vec<Py<PyBytes>>, Vec<String>)> {
    let full: Value =
        depythonize(full).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let package = DatasetPackage::from_full_value(&full).map_err(PyValueError::new_err)?;
    let read = nirs4all_io_facade::core::file_rows::file_rows(&package);
    file_rows(py, read.map_err(PyValueError::new_err)?)
}

fn file_rows(
    py: Python<'_>,
    read: FileRows,
) -> PyResult<(Py<PyAny>, Vec<Py<PyBytes>>, Vec<String>)> {
    let rows =
        serde_json::to_value(&read.rows).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let bytes = |values: Vec<f64>| {
        PyBytes::new_with(py, 8 * values.len(), |bytes| {
            for (cell, value) in bytes.chunks_exact_mut(8).zip(&values) {
                cell.copy_from_slice(&value.to_le_bytes());
            }
            Ok(())
        })
    };
    let matrices = read.matrices.into_iter();
    let matrices = matrices.map(|values| bytes(values).map(Bound::unbind));
    Ok((
        to_py(py, &rows)?,
        matrices.collect::<PyResult<_>>()?,
        read.warnings,
    ))
}

/// The record of the rows of a dataset: `item`, `rows`, `apart`, `target_warning` and `warnings`.
#[pyfunction]
fn dataset_record(py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let rows: DatasetRows =
        depythonize(rows).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let record = rows.record().map_err(PyValueError::new_err)?;
    let record = serde_json::to_value(&record);
    to_py(
        py,
        &record.map_err(|e| PyValueError::new_err(e.to_string()))?,
    )
}

/// The rows of a dataset in the order of their partitions, each one with its partition, and the
/// rows of the matrices in that order, or None for all of them in their own.
#[pyfunction]
fn place_rows(
    py: Python<'_>,
    rows: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Option<Vec<usize>>)> {
    let mut rows: DatasetRows =
        depythonize(rows).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let order = rows.place().map_err(PyValueError::new_err)?;
    let rows = serde_json::to_value(&rows).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((to_py(py, &rows)?, order))
}

/// Names supplied by the caller and the estimator, in prediction order.
#[pyfunction]
fn prediction_names(py: Python<'_>, request: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let request: Value =
        depythonize(request).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let result = nirs4all_io_facade::core::dataset_rows::prediction_names(&request);
    to_py(py, &result.map_err(PyValueError::new_err)?["sample_ids"])
}

/// The member `parent` of a record with the rows of this one that have these names.
#[pyfunction]
fn parent_of_rows(
    py: Python<'_>,
    record: &Bound<'_, PyAny>,
    names: Vec<String>,
) -> PyResult<Py<PyAny>> {
    let record: Value =
        depythonize(record).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let parent = nirs4all_io_facade::core::public_dataset::parent_of_rows(&record, &names);
    to_py(py, &parent.map_err(PyValueError::new_err)?)
}

/// The `y` of a dataset: the labels of a classification as whole numbers or text. `data` has its
/// `task_type`, its `y` and its `target_mask`.
#[pyfunction]
fn class_labels(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let data: Value =
        depythonize(data).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let mut record = serde_json::json!({ "dataset": data });
    nirs4all_io_facade::core::dataset_rows::write_class_labels(&mut record)
        .map_err(PyValueError::new_err)?;
    to_py(py, &record["dataset"]["y"])
}

/// The one name of a unit of the headers, as `cm-1` for `wavenumber`.
#[pyfunction]
fn header_unit(name: &str) -> PyResult<&'static str> {
    let unit = nirs4all_io_facade::core::spec::enums::HeaderUnit::coerce_str(name, "header_unit");
    Ok(unit.map_err(|e| PyValueError::new_err(e.message))?.value())
}

/// The metadata column that names the sample of each row, as a run reads it.
#[pyfunction]
fn sample_column(rows: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    let rows: DatasetRows =
        depythonize(rows).map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(rows.sample_column().cloned())
}

/// The assembled values, with the `findings` of the reader if there are any.
fn full_with_findings(assembled: &AssembledDataset) -> PyResult<Value> {
    let mut full = assembled.to_full_value().map_err(PyValueError::new_err)?;
    if !assembled.findings.is_empty() {
        full["findings"] = serde_json::json!(assembled.findings);
    }
    Ok(full)
}

fn parse_numeric_storage(storage: Option<&Bound<'_, PyAny>>) -> PyResult<NumericStorageOptions> {
    Ok(storage
        .map(|storage| {
            depythonize(storage)
                .map_err(|e| PyValueError::new_err(format!("invalid numeric storage: {e}")))
        })
        .transpose()?
        .unwrap_or_default())
}

fn parse_load_limits(limits: Option<&Bound<'_, PyAny>>) -> PyResult<LoadLimits> {
    limits
        .map(|limits| {
            let value: Value = depythonize(limits)
                .map_err(|e| PyTypeError::new_err(format!("invalid load limits: {e}")))?;
            LoadLimits::from_value(&value).map_err(|e| PyValueError::new_err(e.message))
        })
        .unwrap_or_else(|| Ok(LoadLimits::default()))
}

/// Assemble Methods-produced feature projections through native IO contracts.
#[pyfunction]
fn projected_matrix_dataset(
    py: Python<'_>,
    record: &Bound<'_, PyAny>,
    projections: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let record: Value =
        depythonize(record).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let projections: Vec<Value> =
        depythonize(projections).map_err(|error| PyValueError::new_err(error.to_string()))?;
    let (record, provenance) =
        nirs4all_io_facade::core::public_dataset::projected_matrix_dataset(&record, &projections)
            .map_err(PyValueError::new_err)?;
    to_py(
        py,
        &serde_json::json!({"record":record,"provenance":provenance}),
    )
}

/// Read target columns, each one with its numbers or with its texts. Returns the task, the columns as numbers and a warning for the user.
#[pyfunction]
#[pyo3(signature = (columns, trained, task=None, refuse_missing=false))]
fn read_targets(
    columns: &Bound<'_, PyAny>,
    trained: Vec<usize>,
    task: Option<&str>,
    refuse_missing: bool,
) -> PyResult<(&'static str, Vec<Vec<f64>>, Option<String>)> {
    use nirs4all_io_facade::core::targets::TargetColumn;
    // JSON would turn both NaN and infinity into null.
    let mut typed = Vec::new();
    for column in columns.try_iter()? {
        let column = column?;
        typed.push(if let Ok(numbers) = column.extract::<Vec<f64>>() {
            TargetColumn::of_numbers(numbers)
        } else {
            let cells: Vec<Value> =
                depythonize(&column).map_err(|error| PyValueError::new_err(error.to_string()))?;
            TargetColumn::from_cells(&cells)
        });
    }
    let found =
        nirs4all_io_facade::core::targets::read_targets(&typed, &trained, task, refuse_missing)
            .map_err(PyValueError::new_err)?;
    Ok((found.task, found.columns, found.warning))
}

/// Whether a target with this text is a missing one.
#[pyfunction]
fn is_missing_target(text: &str) -> bool {
    nirs4all_io_facade::core::targets::is_missing_target(text)
}

/// The labels of an axis as numbers, or `None` when one is no number.
#[pyfunction]
fn band_positions(labels: Vec<String>) -> Option<Vec<f64>> {
    nirs4all_io_facade::core::bands::band_positions(&labels)
}

/// The labels of an axis in `unit` as numbers in `wanted`.
#[pyfunction]
fn bands_in(labels: Vec<String>, unit: &str, wanted: &str) -> PyResult<Vec<f64>> {
    nirs4all_io_facade::core::bands::bands_in(&labels, unit, wanted).map_err(PyValueError::new_err)
}

/// Join the scans of a dataset with `repetitions`, or of its record: the JSON, and what was drawn.
#[pyfunction]
fn joined_dataset_json(text: &str) -> PyResult<(String, Option<String>)> {
    let value = nirs4all_io_facade::core::canonical_json::parse_json_value(text)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let joined = if value.get("dataset").is_some() {
        nirs4all_io_facade::core::source_scans::joined_record(&value)
            .map(|joined| joined.unwrap_or((value, None)))
    } else {
        nirs4all_io_facade::core::source_scans::joined_dataset(value)
    };
    let (joined, drawn) = joined.map_err(PyValueError::new_err)?;
    let joined = serde_json::to_string(&joined);
    Ok((
        joined.map_err(|error| PyValueError::new_err(error.to_string()))?,
        drawn,
    ))
}

/// Normalize a version 3 masked packed series envelope as canonical JSON.
#[pyfunction]
fn normalize_masked_ragged_dataset_json(text: &str) -> PyResult<String> {
    let value = nirs4all_io_facade::core::canonical_json::parse_json_value(text)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let normalized =
        nirs4all_io_facade::core::public_dataset::normalize_masked_ragged_dataset(&value)
            .map_err(PyValueError::new_err)?;
    nirs4all_io_facade::canonical_json(&normalized)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

use nirs4all_io_facade::core::public_dataset as dataset;

#[pyfunction]
fn package_summary(full: &Bound<'_, PyAny>) -> PyResult<String> {
    Ok(DatasetPackage::from_full_value(&arguments(full)?)
        .map_err(PyValueError::new_err)?
        .to_canonical_summary())
}

#[pyfunction]
fn identities(values: &Bound<'_, PyAny>, label: &str, unique: bool) -> PyResult<Vec<String>> {
    dataset::strings(&arguments(values)?, unique).map_err(|why| {
        PyValueError::new_err(format!("{label} must contain valid sample IDs: {why}"))
    })
}

#[pyfunction]
fn selected_rows(source: Vec<String>, ids: Vec<String>) -> PyResult<Vec<usize>> {
    dataset::selected_rows(&source, &ids).map_err(PyValueError::new_err)
}

#[pyfunction]
fn tensor_descriptor(source: &Bound<'_, PyAny>, schema: bool) -> PyResult<Py<PyAny>> {
    to_py(
        source.py(),
        &dataset::tensor_descriptor(&arguments(source)?, schema).map_err(PyValueError::new_err)?,
    )
}

#[pyfunction]
fn ragged_batch(offsets: Vec<usize>, points: usize, times: Option<Vec<f64>>) -> PyResult<()> {
    dataset::check_offsets(&offsets, points).map_err(PyValueError::new_err)?;
    if let Some(times) = times {
        dataset::check_times(&offsets, &times).map_err(PyValueError::new_err)?;
    }
    Ok(())
}

#[pyfunction]
fn ragged_channels(
    offsets: Vec<usize>,
    presence: Vec<bool>,
    channels: usize,
    names: &Bound<'_, PyAny>,
    unit: &Bound<'_, PyAny>,
    nonfinite_points: Vec<usize>,
) -> PyResult<()> {
    let present = presence.into_iter().map(Value::Bool).collect::<Vec<_>>();
    dataset::ragged_channels(
        &offsets,
        &present,
        channels,
        &arguments(names)?,
        &arguments(unit)?,
        &nonfinite_points,
    )
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn missing_cell(py: Python<'_>, dtype: &str, target: bool) -> PyResult<Py<PyAny>> {
    to_py(py, &dataset::missing_cell(dtype, target))
}

#[pyfunction]
fn dataset_content_bytes(value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    dataset::dataset_content_bytes(&arguments(value)?).map_err(PyValueError::new_err)
}

#[pyfunction]
fn matrix_arrays(value: &Bound<'_, PyAny>, source_id: &str, masked: bool) -> PyResult<Py<PyAny>> {
    to_py(
        value.py(),
        &dataset::matrix_arrays(&arguments(value)?, source_id, false, masked)
            .map_err(PyValueError::new_err)?,
    )
}

use nirs4all_io_facade::core::{dataset_item, provider};

#[pyfunction]
fn provider_fingerprint(value: &Bound<'_, PyAny>) -> PyResult<String> {
    provider::provider_fingerprint(&arguments(value)?).map_err(PyValueError::new_err)
}
#[pyfunction]
fn view_schema(value: &Bound<'_, PyAny>) -> PyResult<String> {
    provider::view_schema(arguments(value)?).map_err(PyValueError::new_err)
}
#[pyfunction]
fn check_storage(
    label: &str,
    largest_integer: f64,
    infinite: usize,
    missing: bool,
) -> PyResult<()> {
    dataset::check_storage(label, largest_integer, infinite, missing).map_err(PyValueError::new_err)
}
#[pyfunction]
fn check_unmasked(sources: bool, targets: bool) -> PyResult<()> {
    provider::check_unmasked(sources, targets).map_err(PyValueError::new_err)
}
#[pyfunction]
fn check_infinite(count: usize) -> PyResult<()> {
    dataset_item::check_infinite(count).map_err(PyValueError::new_err)
}
#[pyfunction]
fn domain_names(part: &str, count: usize) -> Vec<String> {
    dataset_item::domain_names(part, count)
}

macro_rules! dataset_functions {
    ($($owner:ident::$name:ident),*) => {
        $(
        #[pyfunction]
        fn $name(value:&Bound<'_,PyAny>)->PyResult<Py<PyAny>>{
            to_py(value.py(), &$owner::$name(&arguments(value)?).map_err(PyValueError::new_err)?)
        }
        )*
        fn register_dataset_functions(m:&Bound<'_,PyModule>)->PyResult<()>{
            $(m.add_function(wrap_pyfunction!($name,m)?)?;)*
            Ok(())
        }
    };
}
dataset_functions!(
    dataset::tensor_layout,
    dataset::cohort_layout,
    dataset::dataset_envelope,
    dataset::normalize_dataset,
    dataset::dataset_content_record,
    dataset::dataset_identity_facts,
    dataset::multimodal_runtime_input,
    dataset::replay_plan,
    dataset_item::array_config,
    dataset::source_defaults,
    provider::provider_recipe,
    provider::provider_fields,
    provider::provider_checkpoint,
    provider::provider_view,
    provider::provider_evidence,
    provider::provider_batch,
    provider::batch_checkpoint
);

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDatasetView>()?;
    register_dataset_functions(m)?;
    m.add(
        "DATASET_SCHEMAS",
        dataset::PUBLIC_RECORD_CONTENT_TYPES
            .iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
    )?;
    m.add(
        "MASKED_RAGGED_SCHEMA",
        dataset::MASKED_RAGGED_DATASET_TYPE.0,
    )?;
    m.add("CONTENT_PROFILE", dataset::CONTENT_IDENTITY_PROFILES[1])?;
    m.add("TASK_THRESHOLD", TASK_THRESHOLD)?;
    m.add("MULTIMODAL_NAME", dataset::MULTIMODAL_NAME)?;
    m.add("DEFAULT_ALIGNMENT", dataset::DEFAULT_ALIGNMENT)?;
    m.add("DEFAULT_PRESENT", dataset::DEFAULT_PRESENT)?;
    m.add("SERIES_REPRESENTATION", dataset::SERIES_REPRESENTATION)?;
    m.add("MULTIMODAL_TYPE", dataset::MULTIMODAL_TYPE)?;
    m.add("MULTIMODAL_FIELDS", dataset::MULTIMODAL_FIELDS.to_vec())?;
    m.add("MULTIMODAL_OPTIONAL", dataset::MULTIMODAL_OPTIONAL.to_vec())?;
    m.add("DENSE_SOURCE_FIELDS", dataset::DENSE_SOURCE_FIELDS.to_vec())?;
    m.add(
        "RAGGED_SOURCE_FIELDS",
        dataset::RAGGED_SOURCE_FIELDS.to_vec(),
    )?;
    m.add("MIXED_TABLES", dataset::MIXED_TABLES.to_vec())?;
    m.add("SERIES_AXES", dataset::SERIES_AXES.to_vec())?;

    m.add_function(wrap_pyfunction!(provider_fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(view_schema, m)?)?;
    m.add_function(wrap_pyfunction!(check_storage, m)?)?;
    m.add_function(wrap_pyfunction!(check_unmasked, m)?)?;
    m.add_function(wrap_pyfunction!(check_infinite, m)?)?;
    m.add_function(wrap_pyfunction!(domain_names, m)?)?;

    m.add_function(wrap_pyfunction!(matrix_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(package_summary, m)?)?;
    m.add_function(wrap_pyfunction!(identities, m)?)?;
    m.add_function(wrap_pyfunction!(selected_rows, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_descriptor, m)?)?;
    m.add_function(wrap_pyfunction!(ragged_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ragged_channels, m)?)?;
    m.add_function(wrap_pyfunction!(missing_cell, m)?)?;
    m.add_function(wrap_pyfunction!(dataset_content_bytes, m)?)?;

    // The local Python candidate uses Cargo's X.Y.Z-dev.N and PEP 440's X.Y.Z.devN.
    m.add(
        "__version__",
        env!("CARGO_PKG_VERSION").replace("-dev.", ".dev"),
    )?;
    m.add_function(wrap_pyfunction!(detect_task_type, m)?)?;
    m.add_function(wrap_pyfunction!(detect_target_task, m)?)?;
    m.add_function(wrap_pyfunction!(fold_file_format, m)?)?;
    m.add_function(wrap_pyfunction!(parse_fold_file, m)?)?;
    m.add_function(wrap_pyfunction!(dataset_document, m)?)?;
    m.add_function(wrap_pyfunction!(declared_float_cell, m)?)?;
    m.add_function(wrap_pyfunction!(infer, m)?)?;
    m.add_function(wrap_pyfunction!(projected_matrix_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(read_targets, m)?)?;
    m.add_function(wrap_pyfunction!(is_missing_target, m)?)?;
    m.add_function(wrap_pyfunction!(band_positions, m)?)?;
    m.add_function(wrap_pyfunction!(bands_in, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_masked_ragged_dataset_json, m)?)?;
    m.add_function(wrap_pyfunction!(to_spec, m)?)?;
    m.add_function(wrap_pyfunction!(validate, m)?)?;
    m.add_function(wrap_pyfunction!(load_summary, m)?)?;
    m.add_function(wrap_pyfunction!(assembled_full, m)?)?;
    m.add_function(wrap_pyfunction!(load_rows, m)?)?;
    m.add_function(wrap_pyfunction!(describe_rows, m)?)?;
    m.add_function(wrap_pyfunction!(declared_rows, m)?)?;
    m.add_function(wrap_pyfunction!(declare_settings, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_signal_type, m)?)?;
    m.add_function(wrap_pyfunction!(joined_dataset_json, m)?)?;
    m.add_function(wrap_pyfunction!(assembled_rows, m)?)?;
    m.add_function(wrap_pyfunction!(dataset_record, m)?)?;
    m.add_function(wrap_pyfunction!(place_rows, m)?)?;
    m.add_function(wrap_pyfunction!(prediction_names, m)?)?;
    m.add_function(wrap_pyfunction!(parent_of_rows, m)?)?;
    m.add_function(wrap_pyfunction!(class_labels, m)?)?;
    m.add_function(wrap_pyfunction!(header_unit, m)?)?;
    m.add_function(wrap_pyfunction!(sample_column, m)?)?;
    m.add(
        "ASSEMBLED_DATASET_VERSION",
        materialize::ASSEMBLED_DATASET_VERSION,
    )?;
    Ok(())
}
