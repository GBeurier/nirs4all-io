// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A configuration whose sources have their own table of scans, with the name of the sample in a
//! column. The files of its targets and of its metadata have one row for each sample.
//!
//! Its key `repetitions` says how the scans are joined: see [`crate::source_scans`].

use serde_json::{json, Map, Value};

use super::dataset_spec::SourceSpec;
use super::enums::SpecError;
use super::normalize::{apply_key_aliases, legacy_to_spec_dict, PARTITIONS};
use super::selectors::Selector;
use super::shorthand::entry_files;
use crate::pyfmt::py_repr;
use crate::source_scans::Repetitions;

type Result<T> = std::result::Result<T, SpecError>;

fn refuse<T>(reason: impl std::fmt::Display) -> Result<T> {
    Err(SpecError::new(format!("repetitions: {reason}")))
}

fn present<'a>(entry: &'a Value, key: &str) -> Option<&'a Value> {
    entry.get(key).filter(|value| !value.is_null())
}

/// The spec of a configuration with scans, or None for another configuration.
pub(super) fn expand(config: &Map<String, Value>) -> Result<Option<Value>> {
    let aliased = apply_key_aliases(config);
    if let Some(key) = [
        "repetition_spec",
        "relations",
        "representations",
        "experimental_relation_pipeline",
        "fit_influence",
    ]
    .into_iter()
    .find(|key| config.get(*key).is_some_and(|value| !value.is_null()))
    {
        return refuse(format!(
            "remove `{key}` and use `repetitions` to join scans"
        ));
    }
    let Some(mut how) = aliased
        .get("repetition")
        .and_then(Value::as_object)
        .cloned()
    else {
        return Ok(None);
    };
    let sources = aliased.get("sources").and_then(Value::as_array);
    let sources = sources.filter(|sources| !sources.is_empty());
    let Some(sources) = sources else {
        return refuse(
            "`sources` lists the sources, each with its `name` and its files `train_x`, `test_x`",
        );
    };
    if sources
        .iter()
        .any(|source| present(source, "input").is_some())
    {
        // A spec that this function wrote.
        return Ok(Some(Value::Object(config.clone())));
    }
    let Some(sample) = how.remove("sample") else {
        return refuse("`sample` names the column with the sample of each scan");
    };
    let sample = Columns::read(&sample, "sample")?;
    let repetition = how.remove("repetition").filter(|names| !names.is_null());
    let repetition = repetition
        .map(|names| Columns::read(&names, "repetition"))
        .transpose()?;
    let how = Value::Object(how);
    Repetitions::read(&how).map_err(SpecError::new)?;
    for (key, reason) in [
        ("folds", "the folds of a file count rows, and the scans of a sample stay together: write the splitter in the recipe"),
        ("aggregate", "the scores already count each sample once: remove it"),
        ("train_y", "write the file of the targets in `shared_targets`, with a column for the sample"),
        ("test_y", "write the file of the targets in `shared_targets`, with a column for the sample"),
        ("train_group", "write the file of the metadata in `shared_metadata`, with a column for the sample"),
        ("test_group", "write the file of the metadata in `shared_metadata`, with a column for the sample"),
        ("metadata_columns", "write the file of the metadata in `shared_metadata`, with a column for the sample"),
    ] {
        if aliased.get(key).is_some_and(|value| !value.is_null() && *value != Value::Bool(false)) {
            return refuse(format!("`{key}` is not read beside them: {reason}"));
        }
    }
    let mut made = Vec::new();
    let mut names = Vec::<String>::new();
    for (index, source) in sources.iter().enumerate() {
        let Some(name) = present(source, "name").and_then(Value::as_str) else {
            return refuse(format!("the source {index} has no `name`"));
        };
        if names.iter().any(|other| other == name) {
            return refuse(format!(
                "two sources have the name {}",
                py_repr(&json!(name))
            ));
        }
        names.push(name.to_string());
        let mut entry = source.clone();
        if let Some(entry) = entry.as_object_mut() {
            entry.remove("link_by");
        }
        let mut columns = vec![sample.of(name, source)?];
        columns.extend(
            repetition
                .as_ref()
                .map(|names| names.of(name, &Value::Null))
                .transpose()?,
        );
        for file in entry_files(&format!("sources[{index}]"), &entry)? {
            let id = format!("scans/{name}/{}", file.partition);
            if made.iter().any(|other: &Value| other["id"] == id) {
                return refuse(format!(
                    "the source {} has two files for `{}`: put its scans in one file",
                    py_repr(&json!(name)),
                    file.partition
                ));
            }
            if !PARTITIONS.contains(&file.partition) {
                return refuse(format!(
                    "the file {} needs its `partition`, one of {PARTITIONS:?}",
                    py_repr(&file.path)
                ));
            }
            made.push(json!({
                "id": id, "role": "mixed", "input": file.path, "partition": file.partition, "params": file.params,
                "columns": [{"role": "metadata", "select": columns}, {"role": "features", "select": "rest"}],
            }));
        }
    }
    for form in ["targets", "metadata"] {
        let files = match aliased.get(form) {
            None | Some(Value::Null) => continue,
            Some(Value::Array(files)) => files.clone(),
            Some(file) => vec![file.clone()],
        };
        for (index, file) in files.iter().enumerate() {
            let path = if file.is_object() {
                present(file, "path")
            } else {
                Some(file)
            };
            let Some(path) = path.filter(|path| path.is_string()) else {
                return refuse(format!(
                    "`{form}` needs the `path` of a file with one row for each sample"
                ));
            };
            let mut columns = vec![json!({"role": "metadata", "select": [sample.of(form, file)?]})];
            columns.extend(
                present(file, "columns")
                    .map(|chosen| json!({"role": "metadata", "select": chosen})),
            );
            let rest = if columns.len() > 1 {
                "ignore"
            } else {
                "metadata"
            };
            columns.push(json!({"role": rest, "select": "rest"}));
            made.push(json!({
                "id": format!("{form}/{index}"), "role": "mixed", "input": path, "partition": "train",
                "params": present(file, "params").cloned().unwrap_or(json!({})), "columns": columns,
            }));
        }
    }
    let mut rest = aliased.clone();
    for key in ["sources", "targets", "metadata", "repetition", "aggregate"] {
        rest.remove(key);
    }
    let mut spec = legacy_to_spec_dict(&rest);
    spec["sources"] = Value::Array(made);
    spec["repetitions"] = how;
    Ok(Some(spec))
}

/// The columns with the names of the samples or of the repetitions.
#[derive(Clone, Debug, PartialEq)]
enum Columns {
    /// The same one in every file.
    One(String),
    /// One for each source, or for the files of the `targets` and of the `metadata`.
    Each(Map<String, Value>),
}

impl Columns {
    fn read(value: &Value, what: &str) -> Result<Self> {
        match value {
            Value::String(name) => Ok(Self::One(name.clone())),
            Value::Object(names) if names.values().all(Value::is_string) => {
                Ok(Self::Each(names.clone()))
            }
            _ => refuse(format!(
                "`{what}` is the name of a column, or one name for each source"
            )),
        }
    }

    /// The column in the files of `source`. An entry of the configuration can name it itself.
    fn of(&self, source: &str, entry: &Value) -> Result<String> {
        if let Some(own) = present(entry, "link_by").and_then(Value::as_str) {
            return Ok(own.into());
        }
        match self {
            Self::One(name) => Ok(name.clone()),
            Self::Each(names) => match names.get(source).and_then(Value::as_str) {
                Some(name) => Ok(name.into()),
                None => refuse(format!(
                    "no column is named for {}",
                    py_repr(&json!(source))
                )),
            },
        }
    }
}

/// The owner of a source of such a spec: `scans` and the name of the source, or `targets` or `metadata`.
pub fn owner(id: &str) -> Option<(&str, &str)> {
    let (form, rest) = id.split_once('/')?;
    let name = rest.rsplit_once('/').map_or("", |(name, _)| name);
    ["scans", "targets", "metadata"]
        .contains(&form)
        .then_some((form, name))
}

/// The columns with the name of the sample and of the repetition in a source of such a spec.
pub fn name_columns(source: &SourceSpec) -> Vec<String> {
    match source.columns.first().map(|columns| &columns.select) {
        Some(Selector::Names(names)) => names.clone(),
        _ => Vec::new(),
    }
}
