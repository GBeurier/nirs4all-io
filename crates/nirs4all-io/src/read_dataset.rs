// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! One request that gives the dataset of a run, for every language: files, a folder, a
//! configuration, or the arrays of the host.
use std::path::{Component, Path, PathBuf};

use nirs4all_io_core::canonical_json::{parse_json_value, parse_yaml_value};
use nirs4all_io_core::dataset_item::{
    dataset_item, declare_over, declared_rows, DatasetItem, Matrix, ARRAY_NAME,
};
use nirs4all_io_core::file_rows::FileRows;
use nirs4all_io_core::materialize::{Cell, Column, Frame, InMemorySource, SourcePayload};
use nirs4all_io_core::pyfmt::{py_repr_str, py_str_scalar, py_truthy};
use nirs4all_io_core::row_settings::{declare_settings, Declared};
use nirs4all_io_core::spec::enums::{Role, SignalType};
use nirs4all_io_core::spec::normalize::{apply_key_aliases, canonical_key};
use nirs4all_io_core::spec::{validate_spec, DatasetSpec, SpecError};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::api::{self, to_spec, to_spec_beside, Input, LoadLimits};
use crate::materialize::assemble::{is_glob, scoped_pattern};
use crate::materialize::limits::ReadBudget;
use crate::settings::take_settings;

mod build;
pub use build::{build_dataset, given_rows};

type Result<T> = std::result::Result<T, SpecError>;

/// Notes for the reader of a configuration.
const NOTES: [&str; 4] = ["version", "id", "title", "tags"];

/// A table named by a configuration, with the column labels of the host.
#[derive(Debug, Clone, Deserialize)]
pub struct MemoryTable {
    pub name: String,
    #[serde(default)]
    pub columns: Vec<String>,
    pub named: Option<bool>,
    #[serde(default)]
    pub counted: bool,
    pub rows: Vec<Vec<Value>>,
}

impl MemoryTable {
    /// Build the same frame for every host.
    ///
    /// # Errors
    /// The table is not rectangular or a cell is not a scalar.
    pub fn into_source(self) -> Result<InMemorySource> {
        let numbered = !self.named.unwrap_or(!self.columns.is_empty());
        let names = if self.columns.is_empty() {
            (0..self.rows.first().map_or(0, Vec::len))
                .map(|i| i.to_string())
                .collect()
        } else {
            self.columns
        };
        let mut columns = vec![Vec::new(); names.len()];
        for row in self.rows {
            if row.len() != columns.len() {
                return Err(SpecError::new("memory frame is not rectangular"));
            }
            for (column, value) in columns.iter_mut().zip(row) {
                column.push(match value {
                    Value::Null => Cell::Na,
                    Value::Bool(v) => Cell::Bool(v),
                    Value::String(v) => Cell::Str(v),
                    Value::Number(v) => match v.as_i64() {
                        Some(i) => Cell::Int(i),
                        None => Cell::Float(
                            v.as_f64()
                                .ok_or_else(|| SpecError::new("invalid numeric cell"))?,
                        ),
                    },
                    _ => return Err(SpecError::new("array cells must be scalar")),
                });
            }
        }
        let columns = names
            .iter()
            .zip(columns)
            .map(|(name, cells)| Column::from_array(name, cells))
            .collect();
        Ok(table_source(self.name, columns, numbered, self.counted))
    }
}

/// Read the little-endian cells of a floating-point table, in row order.
/// NaN is a missing cell. The source precision is independent of the transport.
pub fn float_table(
    name: String,
    names: &[String],
    named: bool,
    counted: bool,
    dtype: &str,
    data: &[u8],
) -> Result<InMemorySource> {
    let width = names.len();
    if width == 0 || !data.len().is_multiple_of(width * 8) {
        return Err(SpecError::new("memory frame is not rectangular"));
    }
    let mut columns = Vec::with_capacity(width);
    for (index, label) in names.iter().enumerate() {
        let mut cells = Vec::with_capacity(data.len() / (width * 8));
        for bytes in data.as_chunks::<8>().0.iter().skip(index).step_by(width) {
            let value = f64::from_le_bytes(*bytes);
            if value.is_infinite() {
                return Err(SpecError::new(
                    "infinite array values cannot be represented by the dataset wire",
                ));
            }
            cells.push(if value.is_nan() {
                Cell::Na
            } else {
                Cell::Float(value)
            });
        }
        columns.push(Column::from_cells(label, cells).with_source_dtype(Some(dtype.to_owned())));
    }
    Ok(table_source(name, columns, !named, counted))
}

fn table_source(
    name: String,
    columns: Vec<Column>,
    numbered: bool,
    counted: bool,
) -> InMemorySource {
    let unit = if numbered { "index" } else { "text" };
    let table = Frame {
        numbered,
        counted,
        ..Frame::from_columns(columns, unit)
    };
    InMemorySource {
        name,
        payload: SourcePayload::Frame(table),
    }
}

/// What a host asks for: `input`, or `matrices` with what `rows` says about them.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DatasetRequest {
    /// The path of a file, of a folder or of a configuration in JSON or YAML, a list of files, or
    /// a configuration.
    pub input: Option<Value>,
    /// On a page the host supplies the bytes of each named file.
    #[serde(skip)]
    pub files: std::sync::Arc<std::collections::HashMap<PathBuf, Vec<u8>>>,
    /// Tables in memory whose names occur in `input`.
    pub tables: Vec<MemoryTable>,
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
    /// What every source measures, as `absorbance`, in place of what the files say. The names are
    /// those of [`SignalType`], and `auto` declares nothing.
    pub signal_type: Option<String>,
    /// The fields of [`DatasetRows`](nirs4all_io_core::dataset_rows::DatasetRows). With `input`, they
    /// replace those of the files. `repetition` and `aggregate` complete each other, and false refuses either.
    pub rows: Map<String, Value>,
    /// One matrix for each source: its rows, where null is a missing value.
    pub matrices: Vec<Matrix>,
    /// Also return the declarations for edits in memory.
    pub editable: bool,
}

impl DatasetRequest {
    fn budget(&self, limits: LoadLimits) -> Result<ReadBudget> {
        let mut budget = ReadBudget::new(limits)?;
        budget.supplied = self.files.clone();
        Ok(budget)
    }
}

/// The dataset of a run from a request.
/// Set `rows.name` when moving a dataset between a page and a program because the inferred name
/// includes the folder when available and is part of the training identity.
///
/// # Errors
/// When the files or the arrays give no dataset with paired rows.
pub fn read_dataset(mut request: DatasetRequest) -> Result<DatasetItem> {
    let error = |message: String| SpecError::new(message);
    if let Some(mut record) = record_of(&request)? {
        let mut item = json!({});
        if request.editable && request.input.as_ref().is_some_and(Value::is_object) {
            record = nirs4all_io_core::public_dataset::normalize_dataset(&record).map_err(error)?;
            let view =
                nirs4all_io_core::dataset_view::DatasetView::from_record(&record).map_err(error)?;
            item["view"] = json!(view).to_string().into();
        }
        item["dataset"] = record;
        return Ok(DatasetItem {
            item,
            warnings: vec![],
        });
    }
    // The user names these files, so no budget stops a large one.
    let make = if request.editable {
        nirs4all_io_core::dataset_item::editable_dataset
    } else {
        dataset_item
    };
    let tables = take_tables(&mut request)?;
    let read = read_rows(request, tables, LoadLimits::unlimited())?;
    make(read).map_err(error)
}

/// The record that the input of a request holds. A user declares nothing but a name over it.
fn record_of(request: &DatasetRequest) -> Result<Option<Value>> {
    let input = request
        .input
        .as_ref()
        .filter(|_| request.matrices.is_empty());
    let record = input.map(|input| written_record(input, request));
    let record = record.transpose()?.flatten();
    let columns = request.target.is_some() || request.metadata.is_some();
    let declared = columns || request.rows.keys().any(|key| key != "name");
    if record.is_some() && declared {
        return Err(SpecError::new("this file is the record of a dataset, which holds its targets, its names and its metadata: change them there"));
    }
    Ok(record)
}

fn take_tables(request: &mut DatasetRequest) -> Result<Vec<InMemorySource>> {
    let tables = std::mem::take(&mut request.tables).into_iter();
    tables.map(MemoryTable::into_source).collect()
}

/// Refuse the options of files beside the arrays of a request, and a request without arrays.
fn check_arrays(request: &DatasetRequest) -> Result<()> {
    let only = "a file has one: write the values in `rows.targets`";
    if request.target.is_some() {
        return Err(SpecError::new(format!(
            "`target` names the column of a target, and {only}"
        )));
    }
    if request.metadata.is_some() {
        return Err(SpecError::new(
            "`metadata` names columns of a file: write the values in `rows.metadata`",
        ));
    }
    if request.matrices.is_empty() {
        return Err(SpecError::new(
            "a dataset needs `input`, the path of its files, or `matrices`",
        ));
    }
    Ok(())
}

/// The number of feature sources that follow the order of their file.
fn count_by_position(input: &Value) -> usize {
    let sources = input["sources"].as_array().into_iter().flatten();
    let by_position = sources.filter(|source| {
        matches!(source["role"].as_str(), Some("features" | "mixed")) && source["join"].is_null()
    });
    by_position.count()
}

/// What the rows of a request declare, and the matrix of each source. An input with the name of one
/// of `tables`, which the host holds, reads this table and no file.
///
/// # Errors
/// When the files or the arrays give no dataset with paired rows.
pub fn read_rows(
    request: DatasetRequest,
    tables: Vec<InMemorySource>,
    limits: LoadLimits,
) -> Result<FileRows> {
    let error = |message: String| SpecError::new(message);
    let signal = declared_signal(&request)?;
    let mut read = if request.input.is_none() {
        check_arrays(&request)?;
        declared_rows(request.rows, request.matrices).map_err(error)?
    } else {
        let names = tables.iter().map(|table| table.name.clone());
        let mut budget = request.budget(limits)?;
        let (request, warnings) =
            describe_with_budget(request, &names.collect::<Vec<_>>(), &mut budget)?;
        let input = request.input.unwrap_or_default();
        let spec = DatasetSpec::from_value(&input)?;
        validate_spec(&spec)?;
        let mut read = api::read_rows(&spec, Path::new(""), &mut budget, tables)?;
        read.warnings.splice(..0, warnings);
        declare_over(&mut read, request.rows).map_err(error)?;
        let settled = read.rows.settle();
        read.warnings.extend(settled);
        if count_by_position(&input) > 1 {
            warn_about_paired_sources(&mut read);
        }
        read
    };
    for source in &mut read.rows.sources {
        if signal.is_some() {
            source.signal = signal.clone();
        } else if let Some(own) = &source.signal {
            source.signal = Some(signal_name(own)?);
        }
    }
    Ok(read)
}

/// The signal of every source that a request declares.
fn declared_signal(request: &DatasetRequest) -> Result<Option<String>> {
    let signal = request
        .signal_type
        .as_deref()
        .map(signal_name)
        .transpose()?;
    Ok(signal.filter(|signal| signal != SignalType::Auto.value()))
}

fn signal_name(name: &str) -> Result<String> {
    Ok(SignalType::coerce_str(name, "signal_type")?.value().into())
}

/// What a request with an `input` names, without reading its data: the same request with a
/// specification as its `input`, whose paths are absolute. Its `rows` have the name of the dataset and
/// the settings of the configuration, unless the request declares others. The second value has the
/// warnings. `tables` are the names of the tables that the host holds.
///
/// # Errors
/// When the input is no valid configuration.
pub fn describe(
    request: DatasetRequest,
    tables: &[String],
) -> Result<(DatasetRequest, Vec<String>)> {
    let mut budget = request.budget(LoadLimits::unlimited())?;
    describe_with_budget(request, tables, &mut budget)
}

fn describe_with_budget(
    request: DatasetRequest,
    tables: &[String],
    budget: &mut ReadBudget,
) -> Result<(DatasetRequest, Vec<String>)> {
    if !request.matrices.is_empty() {
        let detail =
            "write `input` or `matrices`: a dataset has its numbers from files or from arrays";
        return Err(SpecError::new(detail));
    }
    let signal_type = declared_signal(&request)?;
    let mut warnings = Vec::new();
    let mut found = specification(&request, &mut warnings, budget)?;
    if found.spec.sources.is_empty() {
        return Err(SpecError::new("The dataset configuration names no data: declare for example 'train_x', 'test_x', 'sources' or 'folder'"));
    }
    if found.spec.repetitions.is_none() {
        refuse_incomplete_validation(&found.spec)?;
    }
    let mut spec = found.spec.to_value();
    absolute_paths(&mut spec, &absolute(&found.base)?, tables);
    let name = found.name;
    let name = name.unwrap_or_else(|| name_of_files(&spec, tables));
    found.settings.insert("name".into(), name.into());
    let mut declared = request.rows;
    declared.retain(|key, value| key != "name" || value.as_str() != Some(""));
    declare_settings(&mut found.settings, declared).map_err(SpecError::new)?;
    spec["name"] = found.settings["name"].clone();
    // The reader keeps the names of this column as they are written: `01` is not `1`.
    if let Some(column) = found.settings.get("repetition").filter(|v| v.is_string()) {
        spec["repetition"] = column.clone();
    }
    let described = DatasetRequest {
        input: Some(spec),
        signal_type,
        rows: found.settings,
        ..Default::default()
    };
    Ok((described, warnings))
}

/// The record that a file holds, `nirs4all.dataset.v1` or a later one.
fn written_record(input: &Value, request: &DatasetRequest) -> Result<Option<Value>> {
    let base = request.base_dir.as_deref().unwrap_or(Path::new(""));
    let config = match input {
        Value::String(path) => configuration(
            &base.join(path),
            &mut request.budget(LoadLimits::unlimited())?,
        )?,
        Value::Object(_) if input.get("schema").is_some() => Some(input.clone()),
        _ => None,
    };
    Ok(config.filter(|config| {
        let schema = config["schema"].as_str();
        schema.is_some_and(|schema| schema.starts_with("nirs4all.dataset.v"))
    }))
}

/// What the input of a request names.
struct Named {
    spec: DatasetSpec,
    /// The folder of its relative paths.
    base: PathBuf,
    /// The settings of a configuration, which its specification no longer has.
    settings: Map<String, Value>,
    /// The name of the dataset. Without one, its files give it.
    name: Option<String>,
}

fn specification(
    request: &DatasetRequest,
    warnings: &mut Vec<String>,
    budget: &mut ReadBudget,
) -> Result<Named> {
    let input = request.input.as_ref().unwrap_or(&Value::Null);
    let conventions = request.conventions.as_deref();
    let discover = |input: &Input| {
        let mut budget = request.budget(LoadLimits::default())?;
        api::to_spec_with_budget(input, conventions, None, &mut budget)
    };
    let given = request.base_dir.clone().unwrap_or_default();
    let stem = |path: &Path| Some(path.file_stem()?.to_string_lossy().into_owned());
    let named = |(spec, base): (DatasetSpec, PathBuf), name: Option<String>| Named {
        spec,
        base,
        settings: Map::new(),
        name,
    };
    let found = match input {
        Value::String(written) => {
            let path = given.join(written);
            if let Some(config) = configuration(&path, budget)? {
                let folder = path.parent().unwrap_or(Path::new(""));
                let base = request.base_dir.as_deref().unwrap_or(folder);
                let mut found = configured(&config, base, conventions, warnings)?;
                found.name = found.name.or_else(|| stem(&path));
                found
            } else {
                let input = Input::Path(path.to_string_lossy().into_owned());
                let (spec, base) = discover(&input)?;
                match &request.target {
                    None if path.is_dir() => named((spec, base), Some(folder_name(written))),
                    None => named((spec, base), stem(&path)),
                    Some(target) => {
                        // The reading of the file has found its delimiter and its decimal mark.
                        let params = spec.to_value()["sources"][0]["params"].take();
                        let config = json!({"train_x": path.file_name().map(|name| name.to_string_lossy()), "target_column": target, "metadata_columns": request.metadata, "train_x_params": params});
                        let spec = to_spec_beside(&config, &base, conventions, None)?;
                        named((spec, base), stem(&path))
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
            named(discover(&input)?, None)
        }
        Value::Object(config) => {
            let mut found = configured(input, &given, conventions, warnings)?;
            let folder = apply_key_aliases(config);
            found.name = found
                .name
                .or_else(|| nirs4all_io_core::spec::name_of_list(&folder));
            let folder = folder
                .get("folder")
                .filter(|_| !folder.contains_key("sources"));
            let folder = folder.and_then(Value::as_str).map(folder_name);
            found.name = found.name.or(folder);
            found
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
    Ok(found)
}

/// The specification of a configuration in the folder `base`.
fn configured(
    config: &Value,
    base: &Path,
    conventions: Option<&[String]>,
    warnings: &mut Vec<String>,
) -> Result<Named> {
    let mut config = config.as_object().cloned().unwrap_or_default();
    say_unknown_keys(&config, warnings)?;
    read_group_by(&mut config, warnings);
    let base = absolute(base)?;
    let keys = apply_key_aliases(&config);
    let mut spec = to_spec_beside(&config.into(), &base, conventions, None)?;
    let settings = take_settings(&keys, &mut spec)?;
    let name = keys.get("name").filter(|name| !name.is_null());
    let name = name.map(py_str_scalar).filter(|name| !name.is_empty());
    Ok(Named {
        spec,
        base,
        settings,
        name,
    })
}

/// A folder from the root, so that its files are found from any other one.
pub(crate) fn absolute(folder: &Path) -> Result<PathBuf> {
    if cfg!(target_arch = "wasm32") {
        return Ok(crate::resolve::logical_path(folder));
    }
    let folder = match folder.as_os_str().is_empty() {
        true => Path::new("."),
        false => folder,
    };
    std::path::absolute(folder)
        .map_err(|error| SpecError::new(format!("the folder `{}`: {error}", folder.display())))
}

/// The name of a dataset from its folder, as the user writes it: `My Folder` is `my_folder`.
fn folder_name(folder: &str) -> String {
    let mut parts = Path::new(folder).components();
    let Some(last) = parts.rfind(|part| !matches!(part, Component::CurDir)) else {
        return "Unknown_dataset".into();
    };
    let last = last.as_os_str().to_string_lossy();
    let letter = |letter: char| {
        if letter.is_alphanumeric() {
            letter
        } else {
            '_'
        }
    };
    last.chars().map(letter).collect::<String>().to_lowercase()
}

/// The name of a dataset from its first file of spectra and the folder of this file.
fn name_of_files(spec: &Value, tables: &[String]) -> String {
    let sources = spec["sources"].as_array().into_iter().flatten();
    let spectra = sources.filter(|source| {
        ["features", "mixed"]
            .iter()
            .any(|role| source["role"] == *role)
    });
    let mut files = spectra.filter_map(|source| match &source["input"] {
        Value::Array(files) => files.first()?.as_str(),
        file => file.as_str(),
    });
    let Some(file) = files.find(|file| !tables.iter().any(|table| table == file)) else {
        return ARRAY_NAME.into();
    };
    let file = Path::new(file);
    let folder = file.parent().unwrap_or(Path::new(""));
    if folder.as_os_str().is_empty() {
        return file
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
    }
    // A folder that ends with `..` has its name on the disk only.
    let real = folder
        .file_name()
        .is_none()
        .then(|| folder.canonicalize().ok());
    let folder = real.flatten().unwrap_or_else(|| folder.to_path_buf());
    let text =
        |name: Option<&std::ffi::OsStr>| name.map(|name| name.to_string_lossy().into_owned());
    format!(
        "{}_{}",
        text(folder.file_name()).unwrap_or_default(),
        text(file.file_stem()).unwrap_or_default()
    )
}

pub(crate) fn configuration_suffix(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "json" => Some("json"),
        "yaml" | "yml" => Some("yaml"),
        _ => None,
    }
}

/// Read a dataset document from a path or from JSON or YAML text.
pub fn dataset_document(source: &str, is_path: bool) -> Result<Value> {
    let path = Path::new(source);
    let text = source.contains('\n')
        || source.trim_start().starts_with(['{', '['])
        || source.contains(": ");
    if is_path || !text && (configuration_suffix(path).is_some() || path.is_file()) {
        return read_document(path, &mut ReadBudget::new(LoadLimits::unlimited())?);
    }
    parse_document(source, None)
}

pub(crate) fn configuration(path: &Path, budget: &mut ReadBudget) -> Result<Option<Value>> {
    if configuration_suffix(path).is_none() || path.is_dir() {
        return Ok(None);
    }
    read_document(path, budget).map(Some)
}

fn read_document(path: &Path, budget: &mut ReadBudget) -> Result<Value> {
    if !budget.supplied.contains_key(path) && !path.is_file() {
        return Err(SpecError::new(format!(
            "there is no file `{}`",
            path.display()
        )));
    }
    let wrong = |error: &dyn std::fmt::Display| {
        SpecError::new(format!("the configuration `{}`: {error}", path.display()))
    };
    let text = String::from_utf8(budget.read(path)?).map_err(|error| wrong(&error))?;
    parse_document(&text, configuration_suffix(path)).map_err(|error| wrong(&error.message))
}

fn parse_document(text: &str, format: Option<&str>) -> Result<Value> {
    let json = match format {
        Some(kind) => kind == "json",
        None => text
            .trim_start()
            .strip_prefix('{')
            .is_some_and(|s| s.trim_start().starts_with(['"', '}'])),
    };
    let config = if json {
        parse_json_value(text).map_err(|error| SpecError::new(format!("invalid JSON: {error}")))?
    } else {
        parse_yaml_value(text).map_err(|error| SpecError::new(format!("invalid YAML: {error}")))?
    };
    if !config.is_object() {
        return Err(SpecError::new(
            "the dataset configuration must be a mapping",
        ));
    }
    Ok(config)
}

/// Say which keys change nothing.
fn say_unknown_keys(config: &Map<String, Value>, warnings: &mut Vec<String>) -> Result<()> {
    let written = config.iter();
    let written = written.filter(|(key, value)| !value.is_null() && !key.starts_with('_'));
    let written = written.map(|(key, _)| key.as_str());
    let unknown = written.filter(|key| !NOTES.contains(key) && canonical_key(key).is_none());
    let mut names = Vec::new();
    for key in unknown {
        if key == "weights" {
            return Err(SpecError::new(
                "Give weights in a metadata column and name it in fit_inputs",
            ));
        }
        if matches!(
            key,
            "feature_names"
                | "wavelengths"
                | "unit"
                | "sample_ids"
                | "target_names"
                | "groups"
                | "target_dtype"
                | "refuse_missing"
                | "identity"
                | "copies"
        ) {
            return Err(SpecError::new(format!("'{key}' belongs to a dataset of arrays. A configuration reads the bands and the row labels from its tables")));
        }
        names.push(format!("'{key}'"));
    }
    if !names.is_empty() {
        warnings.push(format!("The dataset key(s) {} have no effect. Settings of a dataset are for example 'global_params', 'train_x_params', 'repetition', 'task_type' and 'signal_type'.", names.join(", ")));
    }
    Ok(())
}

/// Say what `group_by` does here, because beside `split` the same word names the groups that the folds
/// keep whole. It is another name of `aggregate`, and is left out when it is no column or when
/// `aggregate` names another one.
fn read_group_by(config: &mut Map<String, Value>, warnings: &mut Vec<String>) {
    let is_group_by = |key: &str| key.to_lowercase().replace('_', "") == "groupby";
    let mut written = config.iter();
    let Some((key, column)) = written.find(|(key, column)| is_group_by(key) && py_truthy(column))
    else {
        return;
    };
    let others = config
        .iter()
        .filter(|(other, by)| *other != key && !by.is_null());
    let mut others = others.filter(|(other, _)| canonical_key(other) == Some("aggregate"));
    let read = column.is_string() && others.all(|(_, by)| by == column);
    let effect = if read {
        "is read as 'aggregate': the results also give the scores of the joined predictions of the rows with one value in this column. No spectrum is averaged"
    } else {
        "is not used: it is another name of 'aggregate', which takes one column"
    };
    warnings.push(format!("The dataset key '{key}' {effect}. To keep groups together in the folds, write `group_by` beside `split` in the recipe."));
    if !read {
        config.retain(|key, _| !is_group_by(key));
    }
}

/// Say how the rows of several sources are paired when a column describes them.
fn warn_about_paired_sources(read: &mut FileRows) {
    let rows = &read.rows;
    let how = rows.aggregate.as_ref().and_then(Declared::given);
    let column = how.map(|how| how.column.as_str());
    let warning = paired_sources(column, rows.sources.len(), &rows.name);
    read.warnings.extend(warning);
}

fn paired_sources(column: Option<&str>, sources: usize, name: &str) -> Option<String> {
    let column = column.filter(|_| sources > 1)?;
    Some(format!("{} describes the rows of all {sources} sources of dataset {}. The sources are paired by position: row i must be the same scan of the same sample in each source. The loader cannot check this.", py_repr_str(column), py_repr_str(name)))
}

/// A specification which can be read outside the folder of its configuration file.
/// Directory scans already name their files relative to the scanned folder.
pub fn portable_spec(
    input: &Input,
    conventions: Option<&[String]>,
    name: Option<&str>,
    base: Option<&Path>,
    tables: &[String],
) -> Result<Value> {
    let (spec, base) = match (input, base) {
        (Input::Spec(config), Some(base)) => (
            to_spec_beside(config, base, conventions, name)?,
            base.to_owned(),
        ),
        (Input::Path(file), _)
            if configuration_suffix(Path::new(file)).is_some() && !Path::new(file).is_dir() =>
        {
            to_spec(input, conventions, name)?
        }
        _ => return Ok(to_spec(input, conventions, name)?.0.to_value()),
    };
    let mut value = spec.to_value();
    absolute_paths(&mut value, &absolute(&base)?, tables);
    Ok(value)
}

/// Put the folder before each relative path of a specification, but not before the name of a table.
fn absolute_paths(spec: &mut Value, base: &Path, tables: &[String]) {
    let absolute = |path: &mut Value| {
        let file = |text: &&str| !text.contains("://") && !tables.iter().any(|table| table == text);
        if let Some(text) = path.as_str().filter(file) {
            let whole = base.join(text);
            *path = match is_glob(text) && !whole.exists() {
                true => scoped_pattern(text, base).into(),
                false => whole.to_string_lossy().into(),
            };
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
