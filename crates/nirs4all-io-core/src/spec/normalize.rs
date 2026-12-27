// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Alias normalization + legacy-keys → DatasetSpec dict (ports `spec/normalize.py`).
//!
//! `apply_key_aliases` rewrites accepted synonyms onto canonical legacy keys
//! (first-wins alias map — trap #4); `legacy_to_spec_dict` wires those legacy
//! keys into a canonical spec shape; `normalize_to_spec_dict` chains them.
//!
//! The alias map's build order is load-bearing (first normalized spelling wins),
//! so the ordered `aliases_by_key` list mirrors the Python dict insertion order
//! exactly. The output dict order is NOT load-bearing (the IR reads by name and
//! canonical JSON sorts), so a plain `HashMap` backs the final lookup.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde_json::{Map, Value};

use super::enums::SpecError;

/// Partitions that have their own keys, such as `val_x`.
pub(super) const PARTITIONS: [&str; 3] = ["train", "val", "test"];
const TRAIN_PARTITIONS: &[&str] = &["train", "trn", "cal", "calibration", "fit"];
const VAL_PARTITIONS: &[&str] = &["val", "validation"];
const TEST_PARTITIONS: &[&str] = &["test", "tst", "eval", "holdout", "predict", "inference"];
const FEATURE_ROLES: &[&str] = &[
    "x", "feature", "features", "spectrum", "spectra", "signal", "signals",
];
const TARGET_ROLES: &[&str] = &[
    "y",
    "target",
    "targets",
    "label",
    "labels",
    "response",
    "responses",
];
const METADATA_ROLES: &[&str] = &[
    "group",
    "groups",
    "meta",
    "metadata",
    "m",
    "samplemeta",
    "samplemetadata",
];

/// Root-level loading-param keys accepted as a shorthand (folded into params).
const ROOT_PARAM_KEYS: &[&str] = &[
    "delimiter",
    "decimal_separator",
    "decimal",
    "has_header",
    "header",
    "header_unit",
    "na",
    "na_policy",
    "na_fill_config",
    "na_values",
    "keep_default_na",
    "na_filter",
    "categorical",
    "encoding",
    "signal_type",
    "usecols",
    "index_col",
    "skiprows",
    "nrows",
    "sheet_name",
    "member",
    "key",
    "variable",
];

/// The root keys that name one array of a file. They are for the features: the targets and the
/// metadata are other arrays. A sheet or a member can hold the columns of every role.
const ARRAY_KEYS: &[&str] = &["key", "variable"];

/// Root keys that name data. `sources` is a complete form of its own; the other
/// keys are read only without it.
const DATA_KEYS: &[&str] = &[
    "sources",
    "train_x",
    "val_x",
    "test_x",
    "train_y",
    "val_y",
    "test_y",
    "train_group",
    "val_group",
    "test_group",
    "files",
    "variations",
    "targets",
    "metadata",
];

/// The name of `target_column` in a request, which a configuration can write too.
const TARGET: &str = "target";
const TARGET_COLUMN: &str = "target_column";

/// Keys of the other forms, with the partition keys that name the same data.
const OTHER_FORMS: &[(&str, &[&str])] = &[
    ("files", &["train_x", "val_x", "test_x"]),
    ("variations", &["train_x", "val_x", "test_x"]),
    ("targets", &["train_y", "val_y", "test_y"]),
    ("metadata", &["train_group", "val_group", "test_group"]),
];

/// Keys that name data in a source of the Python SDK; `input` does it here.
const SDK_SOURCE_KEYS: &[&str] = &[
    "files",
    "train_x",
    "val_x",
    "test_x",
    "train_y",
    "val_y",
    "test_y",
    "train_group",
    "val_group",
    "test_group",
];

/// `normalize_key`: keep alphanumerics, lowercase (case/separator-insensitive).
pub fn normalize_key(key: &str) -> String {
    key.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn combine_partition_role(partitions: &[&str], roles: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for p in partitions {
        for r in roles {
            out.push(format!("{p}_{r}"));
            out.push(format!("{r}_{p}"));
            out.push(format!("{p}{r}"));
            out.push(format!("{r}{p}"));
        }
    }
    out
}

fn lits(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

/// Ordered `(canonical_key, aliases)` pairs in Python insertion order.
fn aliases_by_key() -> Vec<(&'static str, Vec<String>)> {
    let mut v: Vec<(&'static str, Vec<String>)> = vec![
        (
            "train_x",
            combine_partition_role(TRAIN_PARTITIONS, FEATURE_ROLES),
        ),
        (
            "val_x",
            combine_partition_role(VAL_PARTITIONS, FEATURE_ROLES),
        ),
        (
            "test_x",
            combine_partition_role(TEST_PARTITIONS, FEATURE_ROLES),
        ),
        (
            "train_y",
            combine_partition_role(TRAIN_PARTITIONS, TARGET_ROLES),
        ),
        (
            "val_y",
            combine_partition_role(VAL_PARTITIONS, TARGET_ROLES),
        ),
        (
            "test_y",
            combine_partition_role(TEST_PARTITIONS, TARGET_ROLES),
        ),
        (
            "train_group",
            combine_partition_role(TRAIN_PARTITIONS, METADATA_ROLES),
        ),
        (
            "val_group",
            combine_partition_role(VAL_PARTITIONS, METADATA_ROLES),
        ),
        (
            "test_group",
            combine_partition_role(TEST_PARTITIONS, METADATA_ROLES),
        ),
        ("name", lits(&["dataset_name", "data_name"])),
        (
            "description",
            lits(&["desc", "dataset_description", "data_description"]),
        ),
        (
            "task_type",
            lits(&[
                "task",
                "tasktype",
                "problem_type",
                "problemtype",
                "ml_task",
                "target_type",
            ]),
        ),
        (
            "folder",
            lits(&[
                "dir",
                "directory",
                "data_folder",
                "data_dir",
                "folder_path",
                "path",
            ]),
        ),
        (
            "global_params",
            lits(&[
                "global",
                "global_config",
                "global_settings",
                "global_options",
                "loading_params",
                "loader_params",
                "read_params",
                "io_params",
                "global_loading_params",
                "global_loading_options",
                "shared_params",
            ]),
        ),
        (
            "train_params",
            combine_partition_role(
                TRAIN_PARTITIONS,
                &["params", "param", "config", "settings", "options"],
            ),
        ),
        (
            "val_params",
            combine_partition_role(
                VAL_PARTITIONS,
                &["params", "param", "config", "settings", "options"],
            ),
        ),
        (
            "test_params",
            combine_partition_role(
                TEST_PARTITIONS,
                &["params", "param", "config", "settings", "options"],
            ),
        ),
        (
            "aggregate",
            lits(&[
                "aggregation",
                "aggregate_by",
                "aggregation_by",
                "group_by",
                "groupby",
                "aggregate_column",
                "aggregation_column",
            ]),
        ),
        (
            "aggregate_method",
            lits(&[
                "aggregation_method",
                "aggregate_mode",
                "aggregation_mode",
                "aggregate_strategy",
                "aggregation_strategy",
            ]),
        ),
        (
            "aggregate_exclude_outliers",
            lits(&[
                "exclude_outliers",
                "remove_outliers",
                "drop_outliers",
                "exclude_outliers_before_aggregation",
                "remove_outliers_before_aggregation",
                "aggregation_exclude_outliers",
            ]),
        ),
        (
            "repetition",
            lits(&[
                "repetitions",
                "repeat",
                "repeat_by",
                "repetition_column",
                "repeat_column",
                "sample_id_column",
                "sampleidcolumn",
                "group_column",
            ]),
        ),
        (
            "folds",
            lits(&[
                "fold",
                "cv",
                "cv_folds",
                "cross_validation",
                "cross_validation_folds",
                "splits",
                "cv_splits",
            ]),
        ),
        ("files", lits(&["file_list", "data_files", "input_files"])),
        (
            "sources",
            lits(&[
                "source_list",
                "sensor_sources",
                "input_sources",
                "feature_sources",
                "modalities",
            ]),
        ),
        (
            "targets",
            lits(&[
                "target_spec",
                "targets_spec",
                "shared_targets",
                "shared_target",
                "common_targets",
            ]),
        ),
        (
            "metadata",
            lits(&[
                "metadata_spec",
                "meta_spec",
                "shared_metadata",
                "shared_meta",
                "common_metadata",
            ]),
        ),
        (
            "variations",
            lits(&[
                "feature_variations",
                "data_variations",
                "preprocessing_variations",
            ]),
        ),
        (
            "variation_mode",
            lits(&["variation_strategy", "variation_type", "variation_method"]),
        ),
        (
            "variation_select",
            lits(&[
                "selected_variations",
                "variation_selection",
                "choose_variations",
                "chosen_variations",
            ]),
        ),
    ];

    // *_params and *_filter variants of the partitioned bases, in order.
    let bases = [
        "train_x",
        "val_x",
        "test_x",
        "train_y",
        "val_y",
        "test_y",
        "train_group",
        "val_group",
        "test_group",
    ];
    let suffixes: [(&str, &[&str]); 2] = [
        (
            "_params",
            &[
                "params", "param", "config", "configs", "settings", "options",
            ],
        ),
        (
            "_filter",
            &[
                "filter",
                "filters",
                "columns",
                "cols",
                "indices",
                "idx",
                "select",
                "selection",
            ],
        ),
    ];
    // Snapshot the base aliases computed above (by key) for the derivation.
    let base_aliases: HashMap<&str, Vec<String>> = v
        .iter()
        .filter(|(k, _)| bases.contains(k))
        .map(|(k, a)| (*k, a.clone()))
        .collect();
    for base_key in bases {
        let base = &base_aliases[base_key];
        for (suffix, terms) in &suffixes {
            let mut derived = Vec::new();
            for base_alias in base {
                for term in *terms {
                    derived.push(format!("{base_alias}_{term}"));
                    derived.push(format!("{base_alias}{term}"));
                    derived.push(format!("{term}_{base_alias}"));
                    derived.push(format!("{term}{base_alias}"));
                }
            }
            let key: &'static str = match (base_key, *suffix) {
                ("train_x", "_params") => "train_x_params",
                ("train_x", "_filter") => "train_x_filter",
                ("val_x", "_params") => "val_x_params",
                ("test_x", "_params") => "test_x_params",
                ("val_x", "_filter") => "val_x_filter",
                ("test_x", "_filter") => "test_x_filter",
                ("train_y", "_params") => "train_y_params",
                ("train_y", "_filter") => "train_y_filter",
                ("val_y", "_params") => "val_y_params",
                ("test_y", "_params") => "test_y_params",
                ("val_y", "_filter") => "val_y_filter",
                ("test_y", "_filter") => "test_y_filter",
                ("train_group", "_params") => "train_group_params",
                ("train_group", "_filter") => "train_group_filter",
                ("val_group", "_params") => "val_group_params",
                ("test_group", "_params") => "test_group_params",
                ("val_group", "_filter") => "val_group_filter",
                ("test_group", "_filter") => "test_group_filter",
                _ => unreachable!(),
            };
            v.push((key, derived));
        }
    }
    v
}

/// Normalized alias → canonical legacy key (first mapping wins). Cached.
pub fn alias_map() -> &'static HashMap<String, String> {
    static MAP: OnceLock<HashMap<String, String>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut mapping: HashMap<String, String> = HashMap::new();
        for (canonical, aliases) in aliases_by_key() {
            for alias in std::iter::once(canonical.to_string()).chain(aliases) {
                let norm = normalize_key(&alias);
                mapping.entry(norm).or_insert_with(|| canonical.to_string());
            }
        }
        mapping
    })
}

/// Rewrite accepted alias keys to canonical legacy keys (canonical wins, unless empty).
pub fn apply_key_aliases(config: &Map<String, Value>) -> Map<String, Value> {
    let amap = alias_map();
    let mut normalized = config.clone();
    for (key, value) in config.iter() {
        let Some(mapped) = amap.get(&normalize_key(key)) else {
            continue;
        };
        if key == mapped {
            continue;
        }
        if normalized
            .get(mapped)
            .is_none_or(|known| is_empty(known) && !is_empty(value))
        {
            normalized.insert(mapped.clone(), value.clone());
        }
        normalized.remove(key);
    }
    if let Some(column) = normalized.remove(TARGET) {
        normalized.entry(TARGET_COLUMN).or_insert(column);
    }
    if let Some(name) = normalized.get("task_type").and_then(Value::as_str) {
        if let Some(short) = name.strip_suffix("_classification") {
            normalized.insert("task_type".into(), Value::from(short));
        }
    }
    normalized
}

fn is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Object(entries) => entries.is_empty(),
        _ => false,
    }
}

/// Whether a root key names data. `targets` and `metadata` do so only with the
/// `path` of a file: they also hold names of targets and free notes. `sources` of
/// the Python SDK, without `input`, are left to the spec, which refuses them.
fn names_data(key: &str, value: &Value) -> bool {
    let names_file = |item: &Value| item.get("path").is_some_and(|path| !is_empty(path));
    let has_input = |item: &Value| item.get("input").is_some_and(|input| !is_empty(input));
    match (key, value) {
        ("sources", _) => value.as_array().is_some_and(|s| s.iter().any(has_input)),
        ("targets" | "metadata", Value::Array(items)) => items.iter().any(names_file),
        ("targets" | "metadata", _) => names_file(value),
        _ => !is_empty(value),
    }
}

/// The spelling and the value that are read for a canonical key.
fn read_entry<'a>(
    named: &HashMap<&'a str, Vec<(&'a str, &'a Value)>>,
    key: &str,
) -> Option<(&'a str, &'a Value)> {
    let entries = named.get(key)?;
    entries
        .iter()
        .find(|(spelling, _)| *spelling == key)
        .or(entries.first())
        .copied()
}

fn named_twice(owner: &str, key: &str, others: &[&str], note: &str) -> SpecError {
    let others: Vec<String> = others.iter().map(|other| format!("'{other}'")).collect();
    SpecError::new(format!(
        "{owner} names its data in two ways: '{key}' beside {}{note}; \
         keep one of them, because the other would be left out",
        others.join(", ")
    ))
}

/// Refuse a configuration that names the same data in two forms, or by a key and
/// its alias: only one of them is read. A key that adds to another one (parameters,
/// a filter, folds, names of targets beside spectra) is no second form. Targets in
/// a file are not read beside spectra, so they are refused too.
fn refuse_data_named_twice(config: &Map<String, Value>) -> Result<(), SpecError> {
    const OWNER: &str = "the configuration";
    let amap = alias_map();
    let mut named: HashMap<&str, Vec<(&str, &Value)>> = HashMap::new();
    for (key, value) in config {
        let canonical = amap
            .get(&normalize_key(key))
            .map_or(key.as_str(), String::as_str);
        if names_data(canonical, value) {
            named
                .entry(canonical)
                .or_default()
                .push((key.as_str(), value));
        }
    }
    let forms = std::iter::once(("sources", &DATA_KEYS[1..])).chain(OTHER_FORMS.iter().copied());
    for (key, others) in forms {
        let Some((spelling, _)) = read_entry(&named, key) else {
            continue;
        };
        let others: Vec<&str> = others
            .iter()
            .filter_map(|other| read_entry(&named, other))
            .map(|(other, _)| other)
            .collect();
        if !others.is_empty() {
            return Err(named_twice(OWNER, spelling, &others, ""));
        }
    }
    let spectra = PARTITIONS
        .iter()
        .find_map(|partition| read_entry(&named, &format!("{partition}_x")));
    if let (Some((targets, _)), Some((spectra, _))) = (read_entry(&named, "targets"), spectra) {
        return Err(SpecError::new(format!(
            "{OWNER} names a file in '{targets}', which is not read beside '{spectra}'; \
             name it in 'train_y', 'val_y' or 'test_y'"
        )));
    }
    for key in DATA_KEYS {
        let Some((spelling, value)) = read_entry(&named, key) else {
            continue;
        };
        let others: Vec<&str> = named[key]
            .iter()
            .filter(|(_, other)| *other != value)
            .map(|(other, _)| *other)
            .collect();
        if !others.is_empty() {
            let note = format!(", read as the same key '{key}'");
            return Err(named_twice(OWNER, spelling, &others, &note));
        }
    }
    let sources = read_entry(&named, "sources").and_then(|(_, value)| value.as_array());
    for (index, source) in sources.into_iter().flatten().enumerate() {
        let names = |key: &str| source.get(key).is_some_and(|value| !is_empty(value));
        let others: Vec<&str> = SDK_SOURCE_KEYS
            .iter()
            .copied()
            .filter(|key| names(key))
            .collect();
        if names("input") && !others.is_empty() {
            let owner = match source.get("id").and_then(Value::as_str) {
                Some(id) => format!("source '{id}'"),
                None => format!("source {index}"),
            };
            return Err(named_twice(&owner, "input", &others, ""));
        }
    }
    Ok(())
}

fn as_list(value: &Value) -> Vec<Value> {
    match value {
        Value::Array(a) => a.clone(),
        other => vec![other.clone()],
    }
}

fn merge_params(blocks: &[Option<&Value>]) -> Map<String, Value> {
    let mut merged = Map::new();
    for block in blocks.iter().flatten() {
        if let Value::Object(m) = block {
            for (k, v) in m {
                merged.insert(k.clone(), v.clone());
            }
        }
    }
    merged
}

/// The parameters of file `index` of `count`: the partition's, then the file's
/// own. `own` may be a list with one mapping for each file. Another list is kept
/// as it is, so that the spec refuses it.
fn source_params(
    shared: Option<&Value>,
    own: Option<&Value>,
    index: usize,
    count: usize,
) -> Option<Value> {
    let own = match own {
        Some(Value::Array(list)) if list.len() == count => list.get(index),
        other => other,
    };
    if let Some(list) = [shared, own]
        .into_iter()
        .flatten()
        .find(|v| v.as_array().is_some_and(|list| !list.is_empty()))
    {
        return Some(list.clone());
    }
    let mut merged = merge_params(&[shared, own]);
    for key in ["header_unit", "signal_type"] {
        // One value for each file.
        let values = merged.get(key).and_then(Value::as_array);
        if let Some(value) = values
            .filter(|v| v.len() == count)
            .map(|v| v[index].clone())
        {
            merged.insert(key.into(), value);
        }
    }
    (!merged.is_empty()).then_some(Value::Object(merged))
}

fn aggregate_block(config: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    let absent = |v: &Value| matches!(v, Value::Null | Value::Bool(false));
    match config.get("aggregate").filter(|v| !absent(v)) {
        Some(Value::Object(block)) => out.clone_from(block),
        Some(by) => {
            out.insert("by".into(), by.clone());
        }
        None => {}
    }
    if let Some(v) = config.get("aggregate_method").filter(|v| !v.is_null()) {
        out.insert("method".into(), v.clone());
    }
    if let Some(v) = config
        .get("aggregate_exclude_outliers")
        .filter(|v| !v.is_null())
    {
        out.insert(
            "exclude_outliers".into(),
            Value::Bool(crate::pyfmt::py_truthy(v)),
        );
    }
    out
}

/// Take `target_column` out of the parameters, where the spec would refuse it. It
/// becomes the key `<partition>_target` of each partition. The parameters of the
/// targets win over those of the spectra, of the partition and of all files.
fn take_target_columns(config: &mut Map<String, Value>) -> Result<(), SpecError> {
    let take = |config: &mut Map<String, Value>, key: &str| -> Option<Value> {
        let mut found = None;
        let blocks = match config.get_mut(key) {
            Some(Value::Array(list)) => list.iter_mut().collect(),
            Some(block) => vec![block],
            None => vec![],
        };
        for block in blocks {
            let column = block
                .as_object_mut()
                .and_then(|b| b.remove("target_column"));
            found = found.or(column.filter(|column| !column.is_null()));
        }
        found
    };
    let root = config.remove("target_column").filter(|v| !v.is_null());
    let shared = take(config, "global_params").or(root);
    for partition in PARTITIONS {
        let keys = ["y_params", "x_params", "params", "group_params"];
        let mut found = keys.map(|key| take(config, &format!("{partition}_{key}")));
        let column = found[..3]
            .iter_mut()
            .find_map(Option::take)
            .or(shared.clone());
        let Some(column) = column else { continue };
        if config
            .get(&format!("{partition}_y_filter"))
            .is_some_and(|v| !v.is_null())
        {
            return Err(SpecError::new(format!(
                "target_column and {partition}_y_filter both name the target; keep one of them"
            )));
        }
        let name = crate::pyfmt::py_str_scalar(&column);
        config.insert(format!("{partition}_target"), Value::from(name));
    }
    Ok(())
}

/// Read `metadata_columns`, a name or a list, as a list of names.
fn read_metadata_columns(config: &mut Map<String, Value>) -> Result<(), SpecError> {
    let Some(columns) = config.remove("metadata_columns").filter(|v| !v.is_null()) else {
        return Ok(());
    };
    let names = as_list(&columns);
    if names.iter().any(|name| !name.is_string()) {
        return Err(SpecError::new(format!(
            "metadata_columns is the name of a column or a list of names, got {}",
            crate::pyfmt::py_repr(&columns)
        )));
    }
    for partition in PARTITIONS {
        let target = config.get(&format!("{partition}_target"));
        if let Some(target) = target.filter(|target| names.contains(target)) {
            return Err(SpecError::new(format!(
                "target_column and metadata_columns both name {}; keep one of them",
                crate::pyfmt::py_repr(target)
            )));
        }
    }
    config.insert("metadata_columns".into(), Value::Array(names));
    Ok(())
}

/// Convert an alias-normalized legacy-keyed config into a DatasetSpec dict.
pub fn legacy_to_spec_dict(config: &Map<String, Value>) -> Value {
    let mut spec = Map::new();
    let present = |k: &str| config.get(k).filter(|v| !v.is_null());
    if let Some(v) = present("name") {
        spec.insert("name".into(), v.clone());
    }
    if let Some(v) = present("description") {
        spec.insert("description".into(), v.clone());
    }
    if let Some(v) = present("task_type") {
        spec.insert("task_type".into(), v.clone());
    }
    // Kept so that the spec refuses a split that these files cannot follow.
    for key in ["partition", "partitions"] {
        if let Some(v) = present(key) {
            spec.insert(key.into(), v.clone());
        }
    }
    // root-level params folded into global params; explicit global_params wins.
    let mut root_params = Map::new();
    for k in ROOT_PARAM_KEYS {
        if let Some(v) = config.get(*k) {
            root_params.insert((*k).to_string(), v.clone());
        }
    }
    let array = ARRAY_KEYS.iter().filter_map(|key| {
        let value = root_params.remove(*key)?;
        let global = config.get("global_params").and_then(|all| all.get(*key));
        global.is_none().then(|| ((*key).to_string(), value))
    });
    let array = Value::Object(array.collect());
    let mut merged_params = root_params;
    if let Some(Value::Object(gp)) = config.get("global_params") {
        for (k, v) in gp {
            merged_params.insert(k.clone(), v.clone());
        }
    }
    if !merged_params.is_empty() {
        spec.insert("params".into(), Value::Object(merged_params));
    }
    // `false` declares no repetition.
    if let Some(v) = present("repetition").filter(|v| **v != Value::Bool(false)) {
        spec.insert("repetition".into(), v.clone());
        let si = spec
            .entry("sample_index")
            .or_insert_with(|| Value::Object(Map::new()));
        si.as_object_mut()
            .unwrap()
            .insert("repetition_id".into(), v.clone());
    }
    let agg = aggregate_block(config);
    if !agg.is_empty() {
        spec.insert("aggregate".into(), Value::Object(agg));
    }

    let metadata = present("metadata_columns").map_or(vec![], as_list);
    // A selection that is empty when the file has none of these columns.
    let one_of = |names: &[Value]| {
        let names = names.iter().filter_map(Value::as_str).map(regex::escape);
        serde_json::json!({"regex": format!("^({})$", names.collect::<Vec<_>>().join("|"))})
    };
    let mut sources: Vec<Value> = Vec::new();
    let mut first_feature_id: HashMap<&str, String> = HashMap::new();
    for partition in PARTITIONS {
        let x_val = present(&format!("{partition}_x")).cloned();
        let x_filter = config
            .get(&format!("{partition}_x_filter"))
            .filter(|v| !v.is_null())
            .cloned();
        let shared_params = config.get(&format!("{partition}_params"));
        let shared_x_params = match shared_params {
            Some(Value::Array(_)) => shared_params.cloned(),
            shared => Some(Value::Object(merge_params(&[Some(&array), shared]))),
        };
        let x_params = config.get(&format!("{partition}_x_params"));
        let y_val = present(&format!("{partition}_y")).cloned();
        let y_filter = config
            .get(&format!("{partition}_y_filter"))
            .filter(|v| !v.is_null())
            .cloned();
        let g_val = present(&format!("{partition}_group")).cloned();
        let g_filter = config
            .get(&format!("{partition}_group_filter"))
            .filter(|v| !v.is_null())
            .cloned();

        let target = present(&format!("{partition}_target")).cloned();
        if let Some(x_val) = &x_val {
            let x_inputs = as_list(x_val);
            for (i, inp) in x_inputs.iter().enumerate() {
                let name = config.get(&format!("{partition}_x_names"));
                let sid = if let Some(name) = name.and_then(|names| names[i].as_str()) {
                    name.to_string()
                } else if x_inputs.len() == 1 {
                    format!("{partition}_x")
                } else {
                    format!("{partition}_x_{i}")
                };
                let mut src = Map::new();
                src.insert("id".into(), Value::from(sid.clone()));
                src.insert("role".into(), Value::from("features"));
                src.insert("input".into(), inp.clone());
                src.insert("partition".into(), Value::from(partition));
                if let Some(params) =
                    source_params(shared_x_params.as_ref(), x_params, i, x_inputs.len())
                {
                    src.insert("params".into(), params);
                }
                // The columns with a role of their own are never features.
                let mut cols = Vec::new();
                if y_val.is_none() && y_filter.is_some() {
                    cols.push(serde_json::json!({"role": "targets", "select": y_filter}));
                } else if let Some(target) = &target {
                    // The target is never a feature, whether or not this file has it.
                    cols.push(if i == 0 && y_val.is_none() {
                        serde_json::json!({"role": "targets", "select": [target]})
                    } else {
                        serde_json::json!({"role": "ignore", "select": one_of(&as_list(target))})
                    });
                    if i == 0 && x_filter.is_none() {
                        src.insert("text_is_metadata".into(), Value::Bool(true));
                    }
                }
                if !metadata.is_empty() {
                    // The first file must have them: a wrong name is then refused.
                    let select = match first_feature_id.is_empty() && i == 0 {
                        true => Value::from(metadata.clone()),
                        false => one_of(&metadata),
                    };
                    let role = if i == 0 { "metadata" } else { "ignore" };
                    cols.push(serde_json::json!({"role": role, "select": select}));
                }
                if !cols.is_empty() {
                    let features = x_filter.clone().unwrap_or(Value::from("rest"));
                    cols.push(serde_json::json!({"role": "features", "select": features}));
                    if x_filter.is_some() {
                        cols.push(serde_json::json!({"role": "ignore", "select": "rest"}));
                    }
                    src.insert("role".into(), Value::from("mixed"));
                    src.insert("strict_columns".into(), Value::Bool(false));
                    src.insert("columns".into(), Value::Array(cols));
                } else if let Some(xf) = &x_filter {
                    src.insert("role".into(), Value::from("mixed"));
                    src.insert(
                        "columns".into(),
                        serde_json::json!([
                            {"role": "features", "select": xf},
                            {"role": "ignore", "select": "rest"}
                        ]),
                    );
                }
                sources.push(Value::Object(src));
                if i == 0 {
                    first_feature_id.insert(partition, sid);
                }
            }
        }
        let anchor = first_feature_id.get(partition).cloned();
        if let Some(y_val) = &y_val {
            let mut ysrc = Map::new();
            ysrc.insert("id".into(), Value::from(format!("{partition}_y")));
            ysrc.insert("role".into(), Value::from("targets"));
            ysrc.insert("input".into(), y_val.clone());
            ysrc.insert("partition".into(), Value::from(partition));
            let y_params = config.get(&format!("{partition}_y_params"));
            if let Some(params) = source_params(shared_params, y_params, 0, 1) {
                ysrc.insert("params".into(), params);
            }
            let y_filter = y_filter.or(target.map(|target| serde_json::json!([target])));
            if let Some(yf) = &y_filter {
                ysrc.insert(
                    "columns".into(),
                    serde_json::json!([
                        {"role": "targets", "select": yf},
                        {"role": "ignore", "select": "rest"}
                    ]),
                );
                ysrc.insert("role".into(), Value::from("mixed"));
            }
            if let Some(a) = &anchor {
                ysrc.insert("join".into(), serde_json::json!({"to": a, "how": "1:1"}));
            }
            sources.push(Value::Object(ysrc));
        }
        if let Some(g_val) = &g_val {
            let mut gsrc = Map::new();
            gsrc.insert("id".into(), Value::from(format!("{partition}_m")));
            gsrc.insert("role".into(), Value::from("metadata"));
            gsrc.insert("input".into(), g_val.clone());
            gsrc.insert("partition".into(), Value::from(partition));
            let g_params = config.get(&format!("{partition}_group_params"));
            if let Some(params) = source_params(shared_params, g_params, 0, 1) {
                gsrc.insert("params".into(), params);
            }
            if let Some(gf) = &g_filter {
                gsrc.insert(
                    "columns".into(),
                    serde_json::json!([
                        {"role": "metadata", "select": gf},
                        {"role": "ignore", "select": "rest"}
                    ]),
                );
                gsrc.insert("role".into(), Value::from("mixed"));
            }
            if let Some(a) = &anchor {
                gsrc.insert("join".into(), serde_json::json!({"to": a, "how": "1:1"}));
            }
            sources.push(Value::Object(gsrc));
        }
    }
    if !sources.is_empty() {
        spec.insert("sources".into(), Value::Array(sources));
    }

    if let Some(folds) = present("folds") {
        let folds_spec = match folds {
            Value::String(s) => serde_json::json!({"file": s, "format": "auto"}),
            Value::Array(_) => serde_json::json!({"inline": folds}),
            Value::Object(_) => folds.clone(),
            _ => Value::Null,
        };
        if !folds_spec.is_null() {
            spec.insert("folds".into(), folds_spec);
        }
    }

    Value::Object(spec)
}

/// Complete the spec of a scanned folder with the other keys of the configuration.
/// A declared delimiter or decimal separator wins over the one that the scan proposes.
pub fn complete_folder_spec(
    spec: &mut Value,
    config: &Map<String, Value>,
) -> Result<(), SpecError> {
    let mut config = config.clone();
    if let Some(params) = config.remove("params") {
        config.entry("global_params").or_insert(params);
    }
    let columns = ["target_column", "metadata_columns"];
    let selects = |key: &&String| key.ends_with("_filter") || columns.contains(&key.as_str());
    let data = |key: &&String| DATA_KEYS.contains(&key.as_str());
    let refused = |key: &&String| (selects(key) || data(key)) && !is_empty(&config[*key]);
    if let Some(key) = config.keys().find(refused) {
        return Err(SpecError::new(format!(
            "'{key}' is not read beside 'folder'; name the files of the folder in 'train_x', \
             'train_y' and so on"
        )));
    }
    let declared = legacy_to_spec_dict(&config);
    let global = declared["params"].as_object().cloned().unwrap_or_default();
    for (key, value) in declared.as_object().into_iter().flatten() {
        spec[key] = value.clone();
    }
    for source in spec["sources"].as_array_mut().into_iter().flatten() {
        let role = match source["role"].as_str() {
            Some("features") => "x",
            Some("targets") => "y",
            _ => "group",
        };
        let partition = source["partition"].as_str().unwrap_or("train").to_string();
        let own = merge_params(&[
            config.get(&format!("{partition}_params")),
            config.get(&format!("{partition}_{role}_params")),
        ]);
        let mut params = source["params"].as_object().cloned().unwrap_or_default();
        params.retain(|key, _| !global.contains_key(key));
        params.extend(own);
        source["params"] = Value::Object(params);
    }
    Ok(())
}

/// Refuse the same file of targets or metadata for two partitions with other
/// spectra: both would read it from its first row.
fn refuse_one_file_for_two_partitions(config: &Map<String, Value>) -> Result<(), SpecError> {
    let file = |partition: &str, role: &str| {
        let value = config.get(&format!("{partition}_{role}"));
        value.filter(|value| value.is_string())
    };
    for (index, first) in PARTITIONS.iter().enumerate() {
        for second in &PARTITIONS[index + 1..] {
            let spectra = (file(first, "x"), file(second, "x"));
            let known = config.contains_key(&format!("{first}_x"))
                && config.contains_key(&format!("{second}_x"));
            for role in ["y", "group"] {
                let same = file(first, role).is_some() && file(first, role) == file(second, role);
                if same && known && (spectra.0.is_none() || spectra.0 != spectra.1) {
                    return Err(SpecError::new(format!(
                        "{first}_{role} and {second}_{role} are the same file, and both would read \
                         it from its first row; give one file for each partition"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// The one name of a root key of a configuration, or `None` for a key without effect.
pub fn canonical_key(key: &str) -> Option<&str> {
    const OTHERS: &[&str] = &[
        TARGET_COLUMN,
        "metadata_columns",
        "partition",
        "partitions",
        "sample_index",
        "conventions",
        "params",
        "validation",
        "schema_version",
        // The settings of nirs4all 1.10 that `repetitions` replaces.
        "repetition_spec",
        "relations",
        "representations",
        "fit_influence",
        "experimental_relation_pipeline",
    ];
    if key == TARGET {
        return Some(TARGET_COLUMN);
    }
    let known = ROOT_PARAM_KEYS.contains(&key) || OTHERS.contains(&key);
    let alias = alias_map().get(&normalize_key(key));
    alias.map(String::as_str).or(known.then_some(key))
}

/// Normalize any dict config to a canonical DatasetSpec dict. A config that names
/// the same data in two forms is refused.
pub fn normalize_to_spec_dict(config: &Value) -> Result<Value, SpecError> {
    let Value::Object(map) = config else {
        return Ok(config.clone());
    };
    refuse_data_named_twice(map)?;
    if let Some(spec) = super::scans::expand(map)? {
        return Ok(spec);
    }
    let mut aliased = apply_key_aliases(map);
    if super::shorthand::is_short_form(&aliased) {
        aliased = super::shorthand::expand(aliased)?;
    } else if aliased.contains_key("sources") {
        if aliased
            .get("metadata_columns")
            .is_some_and(|v| !is_empty(v))
        {
            return Err(SpecError::new(
                "metadata_columns is not read beside sources with an 'input'; write the 'columns' \
                 of the source, as {metadata: [plot], targets: [protein], features: rest}",
            ));
        }
        return Ok(Value::Object(aliased));
    }
    const LEGACY: &[&str] = &[
        "train_x",
        "val_x",
        "test_x",
        "train_y",
        "val_y",
        "test_y",
        "train_group",
        "val_group",
        "test_group",
        "folds",
    ];
    if LEGACY.iter().any(|k| aliased.contains_key(*k)) {
        take_target_columns(&mut aliased)?;
        read_metadata_columns(&mut aliased)?;
        refuse_one_file_for_two_partitions(&aliased)?;
        Ok(legacy_to_spec_dict(&aliased))
    } else {
        Ok(Value::Object(aliased))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalize_key_basic() {
        assert_eq!(normalize_key("X_train"), "xtrain");
        assert_eq!(normalize_key("train-x"), "trainx");
        assert_eq!(normalize_key("Cal_X"), "calx");
    }

    #[test]
    fn false_declares_no_aggregation() {
        let config = serde_json::json!({"train_x": "x.csv", "aggregate": false});
        let spec = normalize_to_spec_dict(&config).unwrap();
        assert!(spec.get("aggregate").is_none());
    }

    #[test]
    fn a_key_has_one_name_or_no_effect() {
        let names = ["Xcal", "repeat_by", "delimiter", "target", "colour"];
        let found = names.map(canonical_key);
        let expected = ["train_x", "repetition", "delimiter", "target_column"].map(Some);
        assert_eq!(found[..4], expected);
        assert_eq!(found[4], None);
    }

    #[test]
    fn alias_map_first_wins() {
        let m = alias_map();
        // canonical keys map to themselves
        assert_eq!(m.get("trainx").map(String::as_str), Some("train_x"));
        assert_eq!(m.get("xtrain").map(String::as_str), Some("train_x"));
        assert_eq!(m.get("ycal").map(String::as_str), Some("train_y"));
        assert_eq!(m.get("cv").map(String::as_str), Some("folds"));
    }

    #[test]
    fn an_empty_key_does_not_hide_its_alias() {
        for config in [
            json!({"test_x": null, "X_test": "xt.csv"}),
            json!({"Xtst": null, "Xtest": "xt.csv"}),
            json!({"test_x": "xt.csv", "X_test": null}),
        ] {
            let aliased = apply_key_aliases(config.as_object().unwrap());
            assert_eq!(Value::Object(aliased), json!({"test_x": "xt.csv"}));
        }
    }

    #[test]
    fn legacy_xy_to_sources() {
        let cfg = json!({"Xcal": "X.csv", "Ycal": "Y.csv"});
        let spec = normalize_to_spec_dict(&cfg).unwrap();
        let sources = spec["sources"].as_array().unwrap();
        assert_eq!(sources.len(), 2);
        assert_eq!(sources[0]["id"], "train_x");
        assert_eq!(sources[0]["role"], "features");
        assert_eq!(sources[1]["id"], "train_y");
        assert_eq!(sources[1]["join"], json!({"to": "train_x", "how": "1:1"}));
    }

    #[test]
    fn a_root_array_name_is_for_the_features() {
        let config = json!({
            "train_x": ["a.npz", "b.npz"], "train_y": "y.npz", "train_group": "m.npz",
            "test_x": "t.npz", "test_params": {"key": "new"},
            "key": "spectra", "variable": "cube", "sheet_name": "lab",
        });
        let params = |config: &Value| -> Vec<Value> {
            let spec = normalize_to_spec_dict(config).unwrap();
            let sources = spec["sources"].as_array().unwrap().iter();
            let all = sources.map(|source| {
                let global = &spec["params"];
                let of = |name| source["params"].get(name).or_else(|| global.get(name));
                json!([source["role"], of("key"), of("variable"), of("sheet_name")])
            });
            all.collect()
        };
        assert_eq!(
            params(&config),
            [
                json!(["features", "spectra", "cube", "lab"]),
                json!(["features", "spectra", "cube", "lab"]),
                json!(["targets", null, null, "lab"]),
                json!(["metadata", null, null, "lab"]),
                json!(["features", "new", "cube", "lab"]),
            ]
        );
        let shared = json!({
            "train_x": "a.npz", "train_y": "y.npz", "key": "spectra", "global_params": {"key": "one"},
        });
        let expected = ["features", "targets"].map(|role| json!([role, "one", null, null]));
        assert_eq!(params(&shared), expected);
    }

    #[test]
    fn passthrough_when_sources_present() {
        let cfg = json!({"sources": [{"id": "x", "role": "features", "input": "X.csv"}]});
        let spec = normalize_to_spec_dict(&cfg).unwrap();
        assert_eq!(spec, cfg);
    }

    #[test]
    fn legacy_target_and_metadata_params_preserve_partition_and_role_precedence() {
        use crate::materialize::loaders::effective_params;
        use crate::spec::DatasetSpec;
        let spec = normalize_to_spec_dict(&json!({
            "train_x":"x.csv","train_y":"y.csv","train_group":"m.csv",
            "test_x":"xt.csv","test_y":"yt.csv","test_group":"mt.csv",
            "global_params":{"delimiter":";","has_header":true,"encoding":"utf-8"},
            "train_params":{"has_header":false,"decimal_separator":","},
            "train_y_params":{"delimiter":"|"},
            "train_group_params":{"has_header":true},
            "test_y_params":{"has_header":false},
            "test_group_params":{"has_header":false}
        }))
        .unwrap();
        let typed = DatasetSpec::from_value(&spec).unwrap();
        for source in &typed.sources {
            let params = effective_params(&typed.params, &source.params);
            assert_eq!(params.encoding.as_deref(), Some("utf-8"));
            let expected_header = matches!(source.id.as_str(), "train_m" | "test_x");
            assert_eq!(params.has_header, Some(expected_header), "{}", source.id);
            assert_eq!(
                params.delimiter.as_deref(),
                Some(if source.id == "train_y" { "|" } else { ";" })
            );
            if source.id.starts_with("train") {
                assert_eq!(params.decimal_separator.as_deref(), Some(","));
            }
        }
    }
}
