// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! One request that gives the dataset of a run, for every language: files, a folder, a
//! configuration, or the arrays of the host.
use std::path::{Path, PathBuf};

use nirs4all_io_core::dataset_item::{
    dataset_item, declare_over, declared_rows, DatasetItem, Matrix,
};
use nirs4all_io_core::spec::normalize::canonical_key;
use nirs4all_io_core::spec::{enums::Role, DatasetSpec, SpecError};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::api::{load_rows, to_spec, to_spec_beside, Input, LoadLimits};

type Result<T> = std::result::Result<T, SpecError>;

/// Notes for the reader of a configuration.
const NOTES: [&str; 4] = ["version", "id", "title", "tags"];

/// What a host asks for: `input`, or `matrices` with what `rows` says about them.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DatasetRequest {
    /// The path of a file, of a folder or of a configuration in JSON or YAML, a list of files, or
    /// a configuration.
    pub input: Option<Value>,
    /// The folder of the relative paths of a configuration. By default the working folder, or the
    /// folder of the file with the configuration.
    pub base_dir: Option<PathBuf>,
    /// The column of the target when `input` is one table.
    pub target: Option<String>,
    /// The columns of metadata of this table, a name or a list, beside `target`. They are never
    /// features.
    pub metadata: Option<Value>,
    /// The profiles of file names that scan a folder.
    pub conventions: Option<Vec<String>>,
    /// The fields of [`DatasetRows`](nirs4all_io_core::dataset_rows::DatasetRows). With `input`, they
    /// replace those of the files.
    pub rows: Map<String, Value>,
    /// One matrix for each source: its rows, where null is a missing value.
    pub matrices: Vec<Matrix>,
}

/// The dataset of a run from a request.
///
/// # Errors
/// When the files or the arrays give no dataset with paired rows.
pub fn read_dataset(request: DatasetRequest) -> Result<DatasetItem> {
    let error = |message: String| SpecError::new(message);
    let Some(input) = &request.input else {
        let only = "a file has one: write the values in `rows.targets`";
        if request.target.is_some() {
            return Err(error(format!(
                "`target` names the column of a target, and {only}"
            )));
        }
        if request.metadata.is_some() {
            return Err(error(
                "`metadata` names columns of a file: write the values in `rows.metadata`".into(),
            ));
        }
        if request.matrices.is_empty() {
            return Err(error(
                "a dataset needs `input`, the path of its files, or `matrices`".into(),
            ));
        }
        let rows = declared_rows(request.rows, request.matrices).map_err(error)?;
        return dataset_item(rows).map_err(error);
    };
    if !request.matrices.is_empty() {
        let detail =
            "write `input` or `matrices`: a dataset has its numbers from files or from arrays";
        return Err(error(detail.into()));
    }
    if let Some(record) = written_record(input, request.base_dir.as_deref())? {
        let columns = request.target.is_some() || request.metadata.is_some();
        let declared = columns || request.rows.keys().any(|key| key != "name");
        if declared {
            let detail = "this file is the record of a dataset, which holds its targets, its names and its metadata: change them there";
            return Err(error(detail.into()));
        }
        let (item, warnings) = (json!({"dataset": record}), vec![]);
        return Ok(DatasetItem { item, warnings });
    }
    let mut warnings = Vec::new();
    let (spec, declared_name) = specification(&request, input, &mut warnings)?;
    refuse_incomplete_validation(&spec)?;
    let name = request.rows.get("name").and_then(Value::as_str);
    let name = name.map(str::to_string).or(declared_name);
    // The user names these files, so no budget stops a large one.
    let limits = LoadLimits::unlimited();
    let input = Input::Spec(spec.to_value());
    let mut read = load_rows(&input, None, name.as_deref(), limits, vec![])?;
    read.warnings.splice(..0, warnings);
    declare_over(&mut read, request.rows).map_err(error)?;
    dataset_item(read).map_err(error)
}

/// The record that a file holds, `nirs4all.dataset.v1` or a later one.
fn written_record(input: &Value, base: Option<&Path>) -> Result<Option<Value>> {
    let Some(path) = input.as_str() else {
        return Ok(None);
    };
    let config = configuration(&base.unwrap_or(Path::new("")).join(path))?;
    Ok(config.filter(|config| {
        let schema = config["schema"].as_str();
        schema.is_some_and(|schema| schema.starts_with("nirs4all.dataset.v"))
    }))
}

/// The specification of an input with absolute paths, and the name of the dataset.
fn specification(
    request: &DatasetRequest,
    input: &Value,
    warnings: &mut Vec<String>,
) -> Result<(DatasetSpec, Option<String>)> {
    let conventions = request.conventions.as_deref();
    let given = request.base_dir.clone().unwrap_or_default();
    let stem = |path: &Path| Some(path.file_stem()?.to_string_lossy().into_owned());
    let (spec, base, name) = match input {
        Value::String(path) => {
            let path = given.join(path);
            if !path.exists() {
                return Err(SpecError::new(format!(
                    "there is no file `{}`",
                    path.display()
                )));
            }
            let base = path.parent().unwrap_or(Path::new("")).to_path_buf();
            if let Some(config) = configuration(&path)? {
                say_unknown_keys(&config, warnings);
                let base = request.base_dir.as_ref().map_or(base, |_| given);
                let spec = to_spec_beside(&config, &base, conventions, None)?;
                let name = spec.name.clone().filter(|name| !name.is_empty());
                (spec, base, name.or_else(|| stem(&path)))
            } else {
                let input = Input::Path(path.to_string_lossy().into_owned());
                let (spec, base) = to_spec(&input, conventions, None)?;
                match &request.target {
                    None => (spec, base, None),
                    Some(target) => {
                        // The reading of the file has found its delimiter and its decimal mark.
                        let params = spec.to_value()["sources"][0]["params"].take();
                        let config = json!({"train_x": path, "target_column": target, "metadata_columns": request.metadata, "train_x_params": params});
                        let spec = to_spec_beside(&config, &base, conventions, None)?;
                        (spec, base, stem(&path))
                    }
                }
            }
        }
        Value::Array(paths) => {
            let path = |path: &Value| {
                let path = path
                    .as_str()
                    .ok_or_else(|| SpecError::new("`input` lists the paths of files"))?;
                Ok(given.join(path).to_string_lossy().into_owned())
            };
            let input = Input::Paths(paths.iter().map(path).collect::<Result<_>>()?);
            let (spec, base) = to_spec(&input, conventions, None)?;
            (spec, base, None)
        }
        Value::Object(_) => {
            say_unknown_keys(input, warnings);
            let spec = to_spec_beside(input, &given, conventions, None)?;
            (spec, given, None)
        }
        _ => {
            return Err(SpecError::new(
                "`input` is a path, a list of paths or a configuration",
            ))
        }
    };
    let alone =
        matches!(input, Value::String(path) if configuration_suffix(Path::new(path)).is_none());
    if request.target.is_some() && !alone {
        let detail = "`target` names a column of one table: a configuration writes `target_column`";
        return Err(SpecError::new(detail));
    }
    if request.metadata.is_some() && (request.target.is_none() || !alone) {
        let detail = "`metadata` names columns of one table, beside `target`: a configuration writes `metadata_columns`";
        return Err(SpecError::new(detail));
    }
    let mut spec = spec.to_value();
    absolute_paths(&mut spec, &base);
    Ok((DatasetSpec::from_value(&spec)?, name))
}

fn configuration_suffix(path: &Path) -> Option<String> {
    let suffix = path.extension()?.to_str()?.to_ascii_lowercase();
    ["json", "yaml", "yml"]
        .contains(&suffix.as_str())
        .then_some(suffix)
}

/// The configuration that a file in JSON or YAML holds.
fn configuration(path: &Path) -> Result<Option<Value>> {
    let Some(suffix) = configuration_suffix(path).filter(|_| path.is_file()) else {
        return Ok(None);
    };
    let wrong = |error: &dyn std::fmt::Display| {
        SpecError::new(format!("the configuration `{}`: {error}", path.display()))
    };
    let text = std::fs::read_to_string(path).map_err(|error| wrong(&error))?;
    let config = match suffix.as_str() {
        "json" => nirs4all_io_core::canonical_json::parse_json_value(&text)
            .map_err(|error| wrong(&error))?,
        _ => yaml_serde::from_str(&text).map_err(|error| wrong(&error))?,
    };
    if !matches!(config, Value::Object(_)) {
        return Err(wrong(&"it has no keys, as `train_x`"));
    }
    Ok(Some(config))
}

/// Say which keys change nothing, and what `group_by` does here.
fn say_unknown_keys(config: &Value, warnings: &mut Vec<String>) {
    let written = config.as_object().into_iter().flatten();
    let written = written.filter(|(key, value)| !value.is_null() && !key.starts_with('_'));
    let written = written.map(|(key, _)| key.as_str());
    let written = written.filter(|key| !NOTES.contains(key));
    let mut unknown = Vec::new();
    for key in written {
        if key.to_lowercase().replace('_', "") == "groupby" {
            warnings.push(format!("The dataset key '{key}' is read as 'aggregate': the results also give the scores of the joined predictions of the rows with one value in this column. No spectrum is averaged. To keep groups together in the folds, write `group_by` beside `split` in the recipe."));
        } else if canonical_key(key).is_none() {
            unknown.push(format!("'{key}'"));
        }
    }
    if !unknown.is_empty() {
        warnings.push(format!("The dataset key(s) {} have no effect. Settings of a dataset are for example 'global_params', 'train_x_params', 'repetition', 'task_type' and 'signal_type'.", unknown.join(", ")));
    }
}

/// Put the folder before each relative path of a specification.
fn absolute_paths(spec: &mut Value, base: &Path) {
    let absolute = |path: &mut Value| {
        if let Some(text) = path.as_str().filter(|text| !text.contains("://")) {
            *path = base.join(text).to_string_lossy().into();
        }
    };
    let input = |holder: &mut Value| match &mut holder["input"] {
        Value::Array(paths) => paths.iter_mut().for_each(absolute),
        path => absolute(path),
    };
    for source in spec["sources"].as_array_mut().into_iter().flatten() {
        input(source);
        if let Some(variations) = source.get_mut("variations").and_then(Value::as_array_mut) {
            variations.iter_mut().for_each(input);
        }
    }
    let files = [
        ("partitions", "train_file"),
        ("partitions", "test_file"),
        ("partitions", "val_file"),
        ("partitions", "predict_file"),
        ("folds", "file"),
    ];
    for (holder, key) in files {
        let path = spec.get_mut(holder).and_then(|holder| holder.get_mut(key));
        path.into_iter().for_each(absolute);
    }
}

/// Validation spectra need targets, and validation targets spectra, beside training rows.
fn refuse_incomplete_validation(spec: &DatasetSpec) -> Result<()> {
    let has = |role: Role, partition: &str| {
        spec.sources.iter().any(|source| {
            let holds = source.role == role || source.columns.iter().any(|one| one.role == role);
            let part = source.partition.as_ref();
            holds && part.is_some_and(|part| part.value() == partition)
        })
    };
    let (spectra, targets) = (has(Role::Features, "val"), has(Role::Targets, "val"));
    if spectra != targets && (!spectra || has(Role::Features, "train")) {
        return Err(SpecError::new("A declared validation partition requires both val_x and val_y (or val_y_filter for embedded targets)"));
    }
    Ok(())
}
