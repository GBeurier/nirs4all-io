// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A configuration whose sources have their own table of scans, with the name of the sample in a
//! column. The files of its targets and of its metadata have one row for each sample.
//!
//! Its key `repetitions` says how the scans are joined: see [`crate::source_scans`]. The names of
//! nirs4all 1.10, `repetition_spec` and `representations`, are read as the same settings.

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
    let own = aliased.get("repetition").filter(|how| how.is_object());
    let config_of = |key: &str| config.get(key).filter(|how| !how.is_null());
    let nested = config_of("relations").and_then(|spec| present(spec, "repetition_spec"));
    let former = config_of("repetition_spec").or(nested);
    let former = former.or_else(|| config_of("relations").or(config_of("representations")));
    if own.is_none() && former.is_none() {
        if config_of("fit_influence").is_some() {
            return refuse("`fit_influence` says how the rows of a sample weigh, and this dataset joins no scans. Remove it");
        }
        return Ok(None);
    }
    let sources = aliased.get("sources").and_then(Value::as_array);
    let sources = sources.filter(|sources| !sources.is_empty());
    let Some(sources) = sources else {
        return refuse(
            "`sources` lists the sources, each with its `name` and its files `train_x`, `test_x`",
        );
    };
    if own.is_some()
        && sources
            .iter()
            .any(|source| present(source, "input").is_some())
    {
        // A spec that this function wrote.
        return Ok(Some(Value::Object(config.clone())));
    }
    let how = match (own, former) {
        (Some(_), Some(_)) => {
            return refuse("`repetitions` and `repetition_spec` say the same: keep one of them")
        }
        (Some(own), None) => own.clone(),
        (None, former) => of_1_10(former.unwrap_or(&Value::Null), config)?,
    };
    let mut how = how.as_object().cloned().unwrap_or_default();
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

/// The settings of `repetition_spec`, `representations` and `fit_influence` of nirs4all 1.10.
fn of_1_10(spec: &Value, config: &Map<String, Value>) -> Result<Value> {
    if present(spec, "target_level").is_some_and(|level| level != "physical_sample") {
        return refuse(
            "`target_level` is `physical_sample`: the targets have one row for each sample",
        );
    }
    let sample = present(spec, "link_by").or(present(spec, "sample_id"));
    let sample = sample.cloned().unwrap_or(json!("sample_id"));
    let (mut names, mut counts) = (Map::new(), Map::new());
    for (source, own) in spec["sources"].as_object().into_iter().flatten() {
        if let Some(column) = present(own, "rep_col") {
            names.insert(source.clone(), column.clone());
        }
        if let Some(count) = present(own, "expected") {
            counts.insert(source.clone(), count.clone());
        }
    }
    let plan = match config.get("representations") {
        Some(Value::Array(plans)) if plans.len() == 1 => plans[0].clone(),
        Some(plan @ (Value::Object(_) | Value::String(_))) => plan.clone(),
        _ => return refuse(
            "`representations` lists the one way to join the scans: write one dataset for each way",
        ),
    };
    let name = plan
        .as_str()
        .or(plan["name"].as_str())
        .or(plan["representation"].as_str());
    let limit = present(&plan, "max_combos_per_sample");
    let mut how = Map::new();
    let mut set = |key: &str, value: Value| how.insert(key.into(), value);
    match name.unwrap_or_default() {
        "per_source_aggregate" | "sample_aggregate" => {
            set("join", present(&plan, "method").cloned().unwrap_or(json!("mean")));
        }
        "per_source_observation" => {
            set("join", json!("rows"));
        }
        "stack_fixed" | "stack_padded_masked" => {
            set("join", json!("columns"));
        }
        "cartesian_full" => {
            set("join", json!("combinations"));
            if let Some(limit) = limit {
                set("limit", limit.clone());
                set("draw", json!(false));
            }
        }
        "cartesian_mc" => {
            set("join", json!("combinations"));
            set("limit", limit.cloned().unwrap_or(json!(1)));
            set("seed", present(&plan, "random_state").cloned().unwrap_or(json!(0)));
        }
        other => return refuse(format!("the representation `{other}` of nirs4all 1.10 has no other name here. Write `repetitions` with `join`: `mean`, `median`, `combinations`, `columns` or `rows`")),
    }
    set("sample", sample);
    if !names.is_empty() {
        set("repetition", Value::Object(names));
    }
    if !counts.is_empty() {
        set("counts", Value::Object(counts));
    }
    if name == Some("stack_fixed") || spec["strict_cardinality"] == true {
        set("complete", json!(true));
    }
    let mode = config.get("fit_influence");
    let mode = mode.and_then(|mode| mode.as_str().or(mode["mode"].as_str()));
    match mode {
        None | Some("auto" | "equal_sample_influence" | "backend_loss_weight") => {}
        Some("uniform_rows" | "scorer_only") => {
            if name.is_some_and(|name| name.starts_with("cartesian")) {
                set("weight", json!("row"));
            }
        }
        Some(other) => return refuse(format!("`fit_influence` {} has no other name here: write `equal_sample_influence` or `uniform_rows`", py_repr(&json!(other)))),
    }
    Ok(Value::Object(how))
}
