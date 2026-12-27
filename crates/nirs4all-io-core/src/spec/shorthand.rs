// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Short forms of a configuration that list files: `files`, `variations`, and
//! `sources` that name files by partition instead of an `input`. They are rewritten
//! as `train_x`, `test_x` and so on, with shared `targets` and `metadata`.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use super::enums::SpecError;
use super::normalize::PARTITIONS;

const FORMS: [&str; 3] = ["sources", "variations", "files"];
/// Options of a file that need a join or a selection of rows.
const JOIN_OPTIONS: [&str; 3] = ["columns", "rows", "link_by"];

/// File-name words that name a partition. A validation file of a list is a test
/// file, as in a folder.
const TRAIN_WORDS: &str =
    "train cal calibration trn fit xcal xtrain ycal ytrain mcal mtrain calx trainx caly trainy";
const TEST_WORDS: &str =
    "test val validation tst holdout xtest xval ytest yval mtest mval testx valx testy valy";
const PREDICT_WORDS: &str = "predict unknown new inference";

/// Whether the configuration lists its files in a short form.
pub(super) fn is_short_form(config: &Map<String, Value>) -> bool {
    let input = |source: &Value| source.get("input").is_some();
    match config.get("sources") {
        Some(Value::Array(sources)) => !sources.is_empty() && !sources.iter().any(input),
        _ => ["variations", "files"]
            .iter()
            .any(|form| config.get(*form).is_some_and(|list| !list.is_null())),
    }
}

/// One feature file: its path, its partition and its parameters.
pub(super) struct FeatureFile {
    pub path: Value,
    pub partition: &'static str,
    pub params: Map<String, Value>,
}

fn partition_of_name(path: &str) -> Result<&'static str, SpecError> {
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let stem = name.split('.').next().unwrap_or(name).to_lowercase();
    let words: BTreeSet<&str> = stem.split(|c: char| !c.is_ascii_alphanumeric()).collect();
    let named = |list: &str| list.split(' ').any(|word| words.contains(word));
    let found: Vec<&str> = [
        ("train", TRAIN_WORDS),
        ("test", TEST_WORDS),
        ("predict", PREDICT_WORDS),
    ]
    .into_iter()
    .filter(|(_, list)| named(list))
    .map(|(partition, _)| partition)
    .collect();
    match found[..] {
        [] => Ok("train"),
        [partition] => Ok(partition),
        _ => Err(SpecError::new(format!(
            "the name of '{path}' gives several partitions: {found:?}; declare its `partition`"
        ))),
    }
}

fn declared_partition(owner: &str, value: &Value) -> Result<&'static str, SpecError> {
    let text = value.as_str().map(str::to_lowercase);
    PARTITIONS
        .iter()
        .copied()
        .find(|partition| Some(*partition) == text.as_deref())
        .ok_or_else(|| {
            SpecError::new(format!(
                "{owner}: partition {} is not one of {PARTITIONS:?}; `sources` with an `input` \
                 can take `partitions` of rows",
                crate::pyfmt::py_repr(value)
            ))
        })
}

fn present<'a>(entry: &'a Value, key: &str) -> Option<&'a Value> {
    entry.get(key).filter(|value| !value.is_null())
}

fn refuse_join_options(owner: &str, entry: &Value) -> Result<(), SpecError> {
    match JOIN_OPTIONS
        .iter()
        .find(|key| present(entry, key).is_some())
    {
        None => Ok(()),
        Some(key) => Err(SpecError::new(format!(
            "{owner}: '{key}' is not applied to a list of files; write `sources` with an \
             `input`, `columns` and a `join`"
        ))),
    }
}

fn params_of(entry: &Value) -> Map<String, Value> {
    let params = present(entry, "params").and_then(Value::as_object);
    params.cloned().unwrap_or_default()
}

/// The files of a list, with the parameters of its owner under their own.
fn listed_files(
    owner: &str,
    files: &Value,
    shared: &Map<String, Value>,
    default: Option<&Value>,
) -> Result<Vec<FeatureFile>, SpecError> {
    let list = files.as_array().filter(|list| !list.is_empty());
    let list = list.ok_or_else(|| SpecError::new(format!("{owner} must be a nonempty list")))?;
    list.iter()
        .enumerate()
        .map(|(index, file)| {
            let owner = format!("{owner}[{index}]");
            let path = if file.is_object() {
                present(file, "path")
            } else {
                Some(file)
            };
            let path = path.filter(|path| path.is_string());
            let path = path.ok_or_else(|| SpecError::new(format!("{owner} has no 'path'")))?;
            refuse_join_options(&owner, file)?;
            let partition = match present(file, "partition").or(default) {
                Some(declared) => declared_partition(&owner, declared)?,
                None => partition_of_name(path.as_str().unwrap_or_default())?,
            };
            let mut params = shared.clone();
            params.extend(params_of(file));
            Ok(FeatureFile {
                path: path.clone(),
                partition,
                params,
            })
        })
        .collect()
}

/// The files of one entry of `sources` or `variations`.
pub(super) fn entry_files(owner: &str, entry: &Value) -> Result<Vec<FeatureFile>, SpecError> {
    if !entry.is_object() {
        return Err(SpecError::new(format!("{owner} must be a mapping")));
    }
    refuse_join_options(owner, entry)?;
    let shared = params_of(entry);
    let mut out: Vec<FeatureFile> = Vec::new();
    for partition in PARTITIONS {
        if let Some(path) = present(entry, &format!("{partition}_x")) {
            out.push(FeatureFile {
                path: path.clone(),
                partition,
                params: shared.clone(),
            });
        }
    }
    if let Some(files) = present(entry, "files") {
        if let Some(file) = out.first() {
            return Err(SpecError::new(format!(
                "{owner} has 'files' and '{}_x'; keep one of them",
                file.partition
            )));
        }
        out.extend(listed_files(
            &format!("{owner}.files"),
            files,
            &shared,
            None,
        )?);
    }
    if out.is_empty() {
        return Err(SpecError::new(format!(
            "{owner} names no file: write 'train_x', 'test_x' or 'files'"
        )));
    }
    Ok(out)
}

/// Refuse a source without as many files in each partition of the list: the sources of two
/// partitions pair by their places, so another one would take its place.
fn refuse_unpaired(form: &str, entries: &[(Value, Vec<FeatureFile>)]) -> Result<(), SpecError> {
    let count = |files: &[FeatureFile], partition: &str| {
        files.iter().filter(|f| f.partition == partition).count()
    };
    let read = |partition: &&str| entries.iter().any(|(_, files)| count(files, partition) > 0);
    let read = PARTITIONS.into_iter().filter(read).collect::<Vec<_>>();
    for (index, (name, files)) in entries.iter().enumerate() {
        let counts = read
            .iter()
            .map(|partition| (count(files, partition), *partition));
        let (Some(least), Some(most)) = (counts.clone().min(), counts.max()) else {
            continue;
        };
        if least.0 < most.0 {
            let name = name
                .as_str()
                .map(|name| format!(" '{name}'"))
                .unwrap_or_default();
            return Err(SpecError::new(format!(
                "{form}[{index}]{name} has {} file(s) of '{}' and {} of '{}': a model reads the \
                 same sources in each partition, so give this one the same files in both",
                most.0, most.1, least.0, least.1
            )));
        }
    }
    Ok(())
}

/// Refuse two entries with one name: a name chooses a variation, and tells which source is which.
fn refuse_same_names(form: &str, list: &[Value]) -> Result<(), SpecError> {
    let mut seen = BTreeSet::new();
    let mut names = list.iter().filter_map(|entry| entry["name"].as_str());
    names
        .find(|name| !seen.insert(*name))
        .map_or(Ok(()), |name| {
            Err(SpecError::new(format!(
                "'{form}' has several entries with the name '{name}'; give each one its own"
            )))
        })
}

/// The name of a dataset without one, from the first name of its `sources` or `variations`.
pub fn name_of_list(config: &Map<String, Value>) -> Option<String> {
    let named = |form: &str, start: &str| {
        let first = config.get(form)?.as_array()?.first()?;
        Some(format!("{start}_{}", first["name"].as_str()?))
    };
    named("sources", "multisource").or_else(|| named("variations", "variations"))
}

/// The variations to read. Several of them are the sources of one dataset only
/// when `variation_mode` says so.
fn chosen_variations(config: &Map<String, Value>, list: &[Value]) -> Result<Vec<Value>, SpecError> {
    let mode = config.get("variation_mode").and_then(Value::as_str);
    let mode = mode.unwrap_or("separate").to_lowercase();
    let name = |entry: &Value, index: usize| match present(entry, "name") {
        Some(Value::String(name)) => name.clone(),
        _ => format!("variation_{index}"),
    };
    let names: Vec<String> = list.iter().enumerate().map(|(i, v)| name(v, i)).collect();
    match mode.as_str() {
        "concat" => Ok(list.to_vec()),
        "select" => {
            let chosen = match config.get("variation_select") {
                Some(Value::Array(chosen)) => chosen.clone(),
                Some(one @ Value::String(_)) => vec![one.clone()],
                _ => Vec::new(),
            };
            let unknown =
                |wanted: &&Value| !names.iter().any(|n| Some(n.as_str()) == wanted.as_str());
            if chosen.is_empty() || chosen.iter().any(|wanted| unknown(&wanted)) {
                return Err(SpecError::new(format!(
                    "variation_select must name one or more of the variations {names:?}"
                )));
            }
            let keep = |i: usize| chosen.iter().any(|c| c.as_str() == Some(names[i].as_str()));
            Ok((0..list.len())
                .filter(|i| keep(*i))
                .map(|i| list[i].clone())
                .collect())
        }
        "separate" | "compare" if list.len() == 1 => Ok(list.to_vec()),
        "separate" | "compare" => Err(SpecError::new(format!(
            "variation_mode '{mode}' makes one dataset of each of the {} variations; load one \
             configuration for each, or use 'concat' or 'select'",
            list.len()
        ))),
        _ => Err(SpecError::new(format!(
            "variation_mode '{mode}' is not one of separate, compare, concat, select"
        ))),
    }
}

/// Put shared `targets` or `metadata` under the keys of their partitions.
fn share(config: &mut Map<String, Value>, form: &str, role: &str) -> Result<(), SpecError> {
    let Some(shared) = config.remove(form).filter(|value| !value.is_null()) else {
        return Ok(());
    };
    let entries = match shared {
        Value::Array(entries) => entries,
        one => vec![one],
    };
    for entry in entries {
        let path = if entry.is_object() {
            present(&entry, "path")
        } else {
            Some(&entry)
        };
        let path = path.ok_or_else(|| SpecError::new(format!("{form} has no 'path'")))?;
        refuse_join_options(form, &entry)?;
        let read: Vec<&str> = match present(&entry, "partition") {
            Some(declared) => vec![declared_partition(form, declared)?],
            None => PARTITIONS
                .into_iter()
                .filter(|partition| config.contains_key(&format!("{partition}_x")))
                .collect(),
        };
        for partition in read {
            let key = format!("{partition}_{role}");
            if config.contains_key(&key) {
                return Err(SpecError::new(format!(
                    "{form} names several files for the partition '{partition}'"
                )));
            }
            config.insert(key.clone(), path.clone());
            let params = params_of(&entry);
            if !params.is_empty() {
                config.insert(format!("{key}_params"), Value::Object(params));
            }
        }
    }
    Ok(())
}

/// Rewrite the short form of `config` in the keys of its partitions.
pub(super) fn expand(mut config: Map<String, Value>) -> Result<Map<String, Value>, SpecError> {
    let form = FORMS
        .iter()
        .find(|form| config.get(**form).is_some_and(|list| !list.is_null()));
    let form = *form.expect("a short form");
    let value = config.remove(form).unwrap_or_default();
    config.retain(|_, value| !value.is_null());
    let spectra = |partition: &&str| config.contains_key(&format!("{partition}_x"));
    if let Some(partition) = PARTITIONS.into_iter().find(spectra) {
        return Err(SpecError::new(format!(
            "'{form}' and '{partition}_x' both name spectra; keep one of them"
        )));
    }
    let list = value.as_array().filter(|list| !list.is_empty());
    let list = list.ok_or_else(|| SpecError::new(format!("'{form}' must be a nonempty list")))?;
    let mut names = None;
    let files = if form == "files" {
        let default = config.remove("partition").filter(|value| !value.is_null());
        listed_files("files", &value, &Map::new(), default.as_ref())?
    } else {
        refuse_same_names(form, list)?;
        let entries = if form == "variations" {
            chosen_variations(&config, list)?
        } else {
            list.clone()
        };
        let entries = entries.into_iter().enumerate().map(|(index, mut entry)| {
            let own = entry_files(&format!("{form}[{index}]"), &entry)?;
            Ok((entry["name"].take(), own))
        });
        let entries = entries.collect::<Result<Vec<_>, SpecError>>()?;
        refuse_unpaired(form, &entries)?;
        // Each source keeps its name, which a recipe can ask for.
        let given: Option<Vec<&str>> = entries.iter().map(|(name, _)| name.as_str()).collect();
        let first = entries[0].1[0].partition;
        let one = |files: &Vec<FeatureFile>| {
            files.iter().filter(|file| file.partition == first).count() == 1
        };
        names = given
            .filter(|_| entries.iter().all(|(_, files)| one(files)))
            .map(Value::from);
        entries.into_iter().flat_map(|(_, files)| files).collect()
    };
    for partition in PARTITIONS {
        let own: Vec<&FeatureFile> = files.iter().filter(|f| f.partition == partition).collect();
        if own.is_empty() {
            continue;
        }
        let paths = own.iter().map(|file| file.path.clone()).collect();
        let params = own
            .iter()
            .map(|file| Value::Object(file.params.clone()))
            .collect();
        if let Some(names) = names
            .as_ref()
            .filter(|_| own[0].partition == files[0].partition)
        {
            config.insert(format!("{partition}_x_names"), names.clone());
        }
        config.insert(format!("{partition}_x"), Value::Array(paths));
        config.insert(format!("{partition}_x_params"), Value::Array(params));
    }
    if let Some(file) = files
        .iter()
        .find(|file| !PARTITIONS.contains(&file.partition))
    {
        return Err(SpecError::new(format!(
            "the name of {} says '{}'; declare its `partition` as one of {PARTITIONS:?}",
            crate::pyfmt::py_repr(&file.path),
            file.partition
        )));
    }
    share(&mut config, "targets", "y")?;
    share(&mut config, "metadata", "group")?;
    Ok(config)
}
