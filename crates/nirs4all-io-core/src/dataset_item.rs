// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The dataset of a run with its numbers, from the arrays of a host or from files.
//!
//! [`DatasetRows::record`] leaves the numbers to a host that keeps them as matrices. A host that
//! writes JSON gives them here, and gets the complete record.
use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::dataset::{GivenRows, Parts};
use crate::dataset_rows::DatasetRows;
use crate::file_rows::FileRows;
use crate::spec::enums::HeaderUnit;

type Result<T> = std::result::Result<T, String>;

/// One matrix as a host writes it: a list of rows, where null is a missing value.
pub type Matrix = Vec<Vec<Option<f64>>>;

/// The name of a dataset of arrays that its user does not name. A run refuses an empty one.
pub const ARRAY_NAME: &str = "array_dataset";

/// Declare the tables of a host in the same configuration as files. Bare arrays
/// carry no partition keys, so an unlabelled matrix is for prediction. A named
/// configuration can supply its own loading parameters beside the arrays.
pub fn array_config(input: &Value) -> Result<Value> {
    let keys = input["keys"]
        .as_array()
        .ok_or("Expected configuration keys")?;
    let has = |key: &str| keys.iter().any(|k| k == key);
    // A named input to the row reader is a training configuration. The package
    // shorthand for a single array also accepts X, y and metadata by name.
    let bare = input["named"] != true
        || input["package"] == true && input["matrix"] == true && keys.is_empty();
    let shape = &input["shape"];
    let rows = shape[0].as_u64().unwrap_or_default();
    let targets = &input["targets"];
    let metadata = &input["metadata"];
    if has("train_x") || (!targets.is_null() && has("train_y")) {
        return Err("dataset must not mix X/y and train_x/train_y declarations".into());
    }
    if !metadata.is_null() {
        if has("train_group") {
            return Err("dataset must not mix groups/metadata and train_group declarations".into());
        }
        if input["conflicting_groups"] == true {
            return Err("dataset declares two different 'groups': the key 'groups' and the metadata column 'groups'".into());
        }
        for (name, count) in metadata.as_object().ok_or("Expected metadata columns")? {
            if *count != rows {
                return Err(format!(
                    "'{name}' has {count} values for the {rows} rows of X"
                ));
            }
        }
    }
    let mut config = json!({"train_x":"<train_x>"});
    if !targets.is_null() {
        config["train_y"] = json!("<train_y>");
    }
    if !metadata.is_null() {
        config["train_group"] = json!("<train_group>");
    }
    if !bare {
        return Ok(config);
    }
    if rows == 0 || !shape.as_array().is_some_and(|s| s.len() == 2 && s[1] != 0) {
        return Err("X must be a non-empty 2D array".into());
    }
    if !targets.is_null() && (targets[0] != rows || targets.get(2).is_some()) {
        return Err("targets must have the same number of rows as X".into());
    }
    config["name"] = json!(ARRAY_NAME);
    config["train_x_names"] = json!(["array_features"]);
    let mut spec = crate::spec::normalize::legacy_to_spec_dict(config.as_object().unwrap());
    if input["package"] == true && !targets.is_null() && input["target_headers"].is_null() {
        let count = targets[1].as_u64().unwrap_or(1);
        spec["target_headers"] = (0..count).map(|i| json!(format!("y{i}"))).collect();
    }
    let split = &input["split"];
    for source in spec["sources"].as_array_mut().unwrap() {
        source["id"] = json!(format!("array_{}", source["role"].as_str().unwrap()));
        if !split.is_null() {
            source.as_object_mut().unwrap().remove("partition");
        } else if targets.is_null() {
            source["partition"] = json!("predict");
        }
    }
    if !split.is_null() {
        let error = "split must contain one train/test/val/predict label per row";
        let names = split
            .as_array()
            .filter(|s| s.len() as u64 == rows)
            .ok_or(error)?;
        let mut parts = json!({"by":"index","train":[],"test":[],"val":[],"predict":[]});
        for (i, name) in names.iter().enumerate() {
            parts
                .get_mut(name.as_str().ok_or(error)?)
                .and_then(Value::as_array_mut)
                .ok_or(error)?
                .push(json!(i));
        }
        if parts["val"].as_array().unwrap().is_empty() {
            parts.as_object_mut().unwrap().remove("val");
        } else {
            parts
                .as_object_mut()
                .unwrap()
                .retain(|_, v| !v.as_array().is_some_and(Vec::is_empty));
        }
        spec["partitions"] = parts;
    }
    Ok(spec)
}

/// The dataset of a run, and what its user must know.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DatasetItem {
    /// The `dataset` of a run, with `folds`, `repetition`, `aggregate`, `row_numbers` and
    /// `operands` beside it when the dataset has them.
    pub item: Value,
    pub warnings: Vec<String>,
}

/// The fields of [`DatasetRows`], by their names. The sources can be absent, and so can their shapes.
///
/// # Errors
/// When a field has another type, or when the matrices are not those of the sources.
pub fn declared_rows(rows: Map<String, Value>, matrices: Vec<Matrix>) -> Result<FileRows> {
    let shapes = matrices.iter().enumerate();
    let shapes = shapes.map(|(number, matrix)| shape(number, matrix));
    let rows = rows_of_shapes(rows, &shapes.collect::<Result<Vec<_>>>()?)?;
    let values = matrices.into_iter().map(|matrix| {
        let cells = matrix.into_iter().flatten();
        cells.map(|cell| cell.unwrap_or(f64::NAN)).collect()
    });
    Ok(FileRows {
        rows,
        matrices: values.collect(),
        warnings: vec![],
    })
}

/// The rows of some arrays, with typed columns. [`GivenRows::build`] then gives their dataset.
///
/// # Errors
/// Those of [`declared_rows`], and for a cell that no column holds.
pub fn given_arrays(rows: Map<String, Value>, matrices: Vec<Matrix>) -> Result<GivenRows> {
    let shapes = matrices.iter().enumerate();
    let shapes = shapes.map(|(number, matrix)| shape(number, matrix));
    let shapes = shapes.collect::<Result<Vec<_>>>()?;
    let rows = rows_of_shapes(rows, &shapes)?;
    let numbers = matrices.into_iter().zip(shapes);
    let numbers = numbers.map(|(matrix, (rows, columns))| {
        let mut cells = Vec::with_capacity(rows * columns);
        for row in matrix {
            cells.extend(row.into_iter().map(|cell| cell.unwrap_or(f64::NAN)));
        }
        dag_ml_data_core::Matrix::new(cells, rows).map(Parts::from)
    });
    rows.given(numbers.collect())
}

/// [`declared_rows`] for a host that keeps its matrices, from their numbers of rows and of columns.
///
/// # Errors
/// Those of [`declared_rows`].
pub fn rows_of_shapes(
    mut rows: Map<String, Value>,
    shapes: &[(usize, usize)],
) -> Result<DatasetRows> {
    let wavelengths = rows.remove("wavelengths").filter(|v| !v.is_null());
    let names = rows.remove("feature_names").filter(|v| !v.is_null());
    if wavelengths.is_some() && names.is_some() {
        return Err("Give `wavelengths` or `feature_names`.".into());
    }
    let unit = rows.remove("unit").unwrap_or_default();
    let headers = wavelengths.as_ref().or(names.as_ref());
    let per_source = |values: &Value| {
        if values
            .as_array()
            .is_some_and(|items| items.len() != shapes.len())
        {
            return Err(format!(
                "{} sources need one list of names or one unit each",
                shapes.len()
            ));
        }
        Ok(())
    };
    let nested = headers.is_some_and(|v| {
        v.get(0)
            .is_some_and(|first| first.is_array() || first.is_null())
    });
    if let Some(labels) = headers.filter(|_| nested) {
        per_source(labels)?;
    }
    per_source(&unit)?;
    let sources = rows.entry("sources").or_insert(Value::Null);
    if sources.is_null() {
        *sources = shapes.iter().map(|_| json!({})).collect();
    }
    let sources = sources.as_array_mut().ok_or("`sources` is a list")?;
    if sources.len() != shapes.len() {
        return Err(format!(
            "{} sources need one matrix each, got {}",
            sources.len(),
            shapes.len()
        ));
    }
    for (number, (source, shape)) in sources.iter_mut().zip(shapes).enumerate() {
        let source = source.as_object_mut();
        let source = source.ok_or("a source is an object with its `name` and its `headers`")?;
        let columns = source.remove("columns").filter(|v| !v.is_null());
        let given = headers.map(|values| if nested { &values[number] } else { values });
        let declared = unit.get(number).unwrap_or(&unit).clone();
        if let Some(labels) = given.filter(|v| !v.is_null()) {
            source.insert("headers".into(), labels.clone());
            // In a list of units, null marks a source whose columns have names.
            let usual = unit.is_null() && wavelengths.is_some();
            let written = || {
                let labels = labels.as_array()?.iter().map(crate::pyfmt::py_str_scalar);
                crate::bands::written_unit(&labels.collect::<Vec<_>>())
            };
            let unit = match declared {
                _ if usual => json!("nm"),
                Value::Null if unit.is_null() => json!(written()),
                unit => unit,
            };
            source.insert("unit".into(), unit);
        } else if let Some(columns) = columns {
            let labels: Vec<String> = columns
                .as_array()
                .ok_or("Give the column names as a list")?
                .iter()
                .map(crate::pyfmt::py_str_scalar)
                .collect();
            let unit = match declared {
                Value::Null => json!(crate::bands::written_unit(&labels)),
                unit => unit,
            };
            source.insert("unit".into(), unit);
            source.insert("headers".into(), json!(labels));
        }
        let headers = source.get("headers").and_then(Value::as_array);
        if let Some(headers) = headers.filter(|headers| headers.len() != shape.1) {
            return Err(format!(
                "the source {number} has {} positions or names for {} columns",
                headers.len(),
                shape.1
            ));
        }
        let unit = source.get_mut("unit").filter(|unit| !unit.is_null());
        if let Some(unit) = unit {
            let known = HeaderUnit::coerce(unit, "unit").map_err(|error| error.message)?;
            *unit = known.value().into();
        }
        source.insert("shape".into(), json!(shape));
    }
    if rows.get("name").is_some_and(Value::is_null) {
        rows.remove("name");
    }
    let mut rows = read_rows(rows)?;
    if rows.name.trim().is_empty() {
        rows.name = ARRAY_NAME.into();
    }
    Ok(rows)
}

fn read_rows(rows: Map<String, Value>) -> Result<DatasetRows> {
    let rows = serde_json::from_value(rows.into());
    rows.map_err(|error| format!("the declared rows: {error}"))
}

fn shape(number: usize, matrix: &Matrix) -> Result<(usize, usize)> {
    let columns = matrix.first().map_or(0, Vec::len);
    if columns == 0 {
        return Err(format!(
            "the matrix {number} is empty: a source needs a row and a column"
        ));
    }
    match matrix.iter().position(|row| row.len() != columns) {
        Some(row) => Err(format!(
            "the matrix {number} has {columns} columns in its first row and {} in the row {row}",
            matrix[row].len()
        )),
        None => Ok((matrix.len(), columns)),
    }
}

/// What a user declares over the rows of a file: each field of [`DatasetRows`] takes the place of that
/// of the file, and the columns of `metadata` join those of the file.
///
/// # Errors
/// When a field has another type, and for `sources`, which only the file has.
pub fn declare_over(read: &mut FileRows, declared: Map<String, Value>) -> Result<()> {
    if declared.is_empty() {
        return Ok(());
    }
    refuse_sources(&declared)?;
    let rows = serde_json::to_value(&read.rows).map_err(|error| error.to_string())?;
    let Value::Object(mut rows) = rows else {
        return Err("the rows of a file are an object".into());
    };
    if declared.contains_key("folds") {
        rows.remove("folds_by_row");
    }
    for (name, value) in declared {
        match (rows.get_mut(&name), value) {
            (Some(Value::Object(columns)), Value::Object(more)) if name == "metadata" => {
                columns.extend(more);
            }
            (_, value) => {
                rows.insert(name, value);
            }
        }
    }
    read.rows = read_rows(rows)?;
    Ok(())
}

fn refuse_sources(declared: &Map<String, Value>) -> Result<()> {
    let of_files = ["sources", "wavelengths", "feature_names", "unit"];
    match of_files.iter().any(|key| declared.contains_key(*key)) {
        true => Err(
            "the files give the `sources`: write the names and the units in the configuration"
                .into(),
        ),
        false => Ok(()),
    }
}

/// [`declare_over`] for typed columns.
///
/// # Errors
/// Those of [`declare_over`], and for a cell that no column holds.
pub fn declare_over_files(read: &mut GivenRows, declared: Map<String, Value>) -> Result<()> {
    refuse_sources(&declared)?;
    let keys = declared.keys().cloned().collect::<Vec<_>>();
    let mut rows = read_rows(declared)?;
    let tasked = keys.iter().any(|key| key == "task_type");
    if !tasked {
        // The task says how the targets are read.
        rows.task_type.clone_from(&read.task_type);
    }
    let new = rows.given(Vec::new())?;
    if keys.iter().any(|key| key == "folds") {
        read.folds_by_row = false;
    }
    // Each field that the user wrote takes the place of that of the files.
    macro_rules! replace {
        ($($field:ident),+) => {
            $(if keys.iter().any(|key| key == stringify!($field)) {
                read.$field = new.$field;
            })+
        };
    }
    replace!(
        name,
        partitions,
        sample_ids,
        numbered_rows,
        group_ids,
        origin_ids,
        unit_ids,
        repetition_ids,
        fold_ids,
        targets,
        target_dtype,
        target_names,
        counted_targets,
        copies,
        folds,
        folds_by_row,
        task_type,
        refuse_missing,
        identity,
        groups,
        independent_unit_ids,
        repetition,
        aggregate
    );
    read.metadata.extend(new.metadata);
    Ok(())
}

/// The dataset of a run from its rows and its matrices.
///
/// # Errors
/// Those of [`DatasetRows::record`], and an infinite value among the numbers.
pub fn dataset_item(read: FileRows) -> Result<DatasetItem> {
    let FileRows {
        rows,
        matrices,
        mut warnings,
    } = read;
    let cells = matrices.iter().flatten();
    let infinite = cells.filter(|cell| cell.is_infinite()).count();
    check_infinite(infinite)?;
    let widths = rows.sources.iter().map(|source| source.shape.1);
    let widths = widths.collect::<Vec<_>>();
    let made = rows.record()?;
    warnings.extend(made.target_warning);
    warnings.extend(made.warnings);
    let row = |source: usize, row: usize| {
        let width = widths[source];
        let cells = &matrices[source][row * width..(row + 1) * width];
        cells.iter().map(|cell| json!(cell)).collect::<Vec<_>>()
    };
    let mut item = made.item;
    let sources = item["dataset"]["dataset"]["sources"].as_array_mut();
    for (number, source) in sources.into_iter().flatten().enumerate() {
        let count = matrices[number].len() / widths[number];
        let values = match &made.rows {
            Some(rows) => rows.iter().map(|at| row(number, *at)).collect::<Value>(),
            None => (0..count).map(|at| row(number, at)).collect(),
        };
        source["array"]["values"] = values;
    }
    for (part, places) in &made.apart {
        let spectra = |place: &usize| {
            let sources = 0..widths.len();
            sources
                .flat_map(|source| row(source, *place))
                .collect::<Vec<_>>()
        };
        item["operands"]["domains"][part]["rows"] = domain_names(part, places.len())
            .into_iter()
            .zip(places.iter().map(spectra).map(Value::Array))
            .collect::<Map<_, _>>()
            .into();
    }
    Ok(DatasetItem { item, warnings })
}

/// Return the editable declarations beside the training record when the host asks for them.
pub fn editable_dataset(read: FileRows) -> Result<DatasetItem> {
    let rows = read.rows.clone();
    let mut made = dataset_item(read)?;
    let (view, order) = crate::dataset_view::DatasetView::new(rows)?;
    made.item["view"] = Value::String(json!(view).to_string());
    made.item["order"] = json!(order);
    Ok(made)
}

/// Keep missing spectra distinct from infinities when a host holds the arrays.
pub fn check_infinite(infinite: usize) -> Result<()> {
    if infinite > 0 {
        return Err(format!("A source of the dataset has {infinite} infinite value(s). A missing value is null; replace the infinite ones"));
    }
    Ok(())
}

/// Row names for one domain in the order selected by the dataset.
pub fn domain_names(part: &str, count: usize) -> Vec<String> {
    (0..count)
        .map(|number| format!("{part}:{number}"))
        .collect()
}

#[cfg(test)]
#[path = "dataset_item_tests.rs"]
mod tests;
