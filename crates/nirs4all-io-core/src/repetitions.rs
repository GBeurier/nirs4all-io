// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Repeated scans of a sample, side by side: one row for each sample, before any fold or fit.
use crate::public_dataset::{
    metadata_text, normalize_dataset, DatasetResult, DECLARED_COLUMNS, NUMBERED, PARENT,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The options of `rep_to_sources` and `rep_to_pp`. A text is the column alone.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Options {
    column: Option<String>,
    on_unequal: Unequal,
    expected_reps: Option<usize>,
    source_names: Option<Names>,
    pp_names: Option<Names>,
    preserve_order: Option<bool>,
    aggregate_metadata: Cells,
}

/// What happens to a sample that has another number of scans.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Unequal {
    #[default]
    Error,
    Drop,
    Truncate,
    /// Its missing scans have cells without a value.
    Pad,
}

/// The metadata of a sample whose scans have different cells.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Cells {
    #[default]
    First,
    Validate,
    Drop,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum Names {
    Template(String),
    List(Vec<String>),
}

/// The dataset with one row for each sample.
#[derive(Clone, Debug)]
pub struct Repetitions {
    pub record: Value,
    /// The number of scans of each sample.
    pub count: usize,
    pub warnings: Vec<String>,
}

/// Put the scans of each sample side by side. Each scan of a source becomes a source of its
/// own, so a step can still read it alone. `step` is `rep_to_sources` or `rep_to_pp`, which
/// differ by the names of the scans. The number of scans is `trained`, the one of a fitted
/// model, or comes from the training rows.
pub fn reshape_repetitions(
    value: &Value,
    step: &str,
    options: &Value,
    trained: Option<usize>,
) -> DatasetResult<Repetitions> {
    let refuse = |reason: String| format!("`{step}`: {reason}");
    let options = read(step, options).map_err(refuse)?;
    let mut record = normalize_dataset(value)?;
    if record.get("copy_of").is_some() {
        return Err(refuse("some rows of the dataset are copies of others, and a copy is no scan: make the copies after this step, with `sample_augmentation`".into()));
    }
    let mut warnings = Vec::new();
    let samples = Samples::of(&record, options.column.as_deref()).map_err(refuse)?;
    let (samples, count) = samples
        .even(&options, trained, &record, &mut warnings)
        .map_err(refuse)?;
    warnings.extend(samples.different_targets(&record));
    samples
        .gather(&mut record, count, step, &options)
        .map_err(refuse)?;
    let warnings = warnings.into_iter().map(refuse).collect();
    Ok(Repetitions {
        record,
        count,
        warnings,
    })
}

fn read(step: &str, options: &Value) -> Result<Options, String> {
    let options: Options = match options {
        Value::Null | Value::Bool(true) => Options::default(),
        Value::String(column) => Options {
            column: Some(column.clone()),
            ..Options::default()
        },
        options => Options::deserialize(options).map_err(|error| error.to_string())?,
    };
    if options.expected_reps == Some(0) {
        return Err("`expected_reps` is 1 or more".into());
    }
    if options.preserve_order == Some(false) {
        return Err("`preserve_order: false` gives no order; the scans keep the order of the rows. Remove it".into());
    }
    let other = match step {
        "rep_to_sources" if options.pp_names.is_some() => "pp_names",
        "rep_to_pp" if options.source_names.is_some() => "source_names",
        _ => return Ok(options),
    };
    Err(format!("`{other}` belongs to the other step"))
}

/// Cells of the same shape, all without a value.
fn empty(cells: &Value) -> Value {
    match cells {
        Value::Array(cells) => cells.iter().map(empty).collect(),
        _ => Value::Null,
    }
}

fn sample_names(rows: impl Iterator<Item = impl AsRef<str>>) -> String {
    let names = rows
        .map(|name| name.as_ref().to_owned())
        .collect::<Vec<_>>();
    let shown = names
        .iter()
        .take(10)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
    match names.len() {
        0..=10 => shown,
        more => format!("{shown} and {} more", more - 10),
    }
}

/// The rows of each sample, in the order of the dataset.
struct Samples(Vec<(String, Vec<usize>)>);

impl Samples {
    fn of(record: &Value, column: Option<&str>) -> Result<Self, String> {
        let raw = &record["dataset"];
        let texts = |cells: &Value| -> Vec<Option<String>> {
            cells
                .as_array()
                .into_iter()
                .flatten()
                .map(metadata_text)
                .collect()
        };
        let cells = match column {
            None => texts(raw.get("independent_unit_ids").ok_or(
                "nothing says which scans are of one sample; give the metadata column of the sample",
            )?),
            Some(column) => {
                let columns = raw["metadata"].as_object();
                let targets = raw["target_names"].as_array().into_iter().flatten();
                match columns.and_then(|columns| columns.get(column)) {
                    Some(cells) => texts(cells),
                    None if column == "y" || targets.into_iter().any(|name| name == column) => {
                        return Err(format!("`{column}` is the target; new samples do not have it. Give the column of the sample"));
                    }
                    None => {
                        let names = columns.into_iter().flat_map(|columns| columns.keys());
                        return Err(format!("the dataset has no metadata column `{column}`; it has: {}", sample_names(names)));
                    }
                }
            }
        };
        let ids = raw["sample_ids"].as_array().into_iter().flatten();
        let ids = ids
            .map(|id| id.as_str().unwrap_or_default())
            .collect::<Vec<_>>();
        let lost = cells.iter().zip(&ids).filter(|(cell, _)| cell.is_none());
        let lost = lost.map(|(_, id)| *id).collect::<Vec<_>>();
        if !lost.is_empty() {
            return Err(format!(
                "{} row(s) have no value in `{}`: {}; each scan needs its sample",
                lost.len(),
                column.unwrap_or("independent_unit_ids"),
                sample_names(lost.iter())
            ));
        }
        let mut place = BTreeMap::new();
        let mut samples = Self(Vec::new());
        for (row, name) in cells.into_iter().flatten().enumerate() {
            let at = *place.entry(name.clone()).or_insert(samples.0.len());
            if at == samples.0.len() {
                samples.0.push((name, Vec::new()));
            }
            samples.0[at].1.push(row);
        }
        samples.one_side(record)?;
        Ok(samples)
    }

    /// All scans of a sample are in one partition, fold, group and unit.
    fn one_side(&self, record: &Value) -> Result<(), String> {
        let raw = &record["dataset"];
        for (what, cells) in [
            ("partitions", &raw["partitions"]["values"]),
            ("folds", &record["fold_ids"]),
            ("groups", &raw["groups"]["values"]),
            ("independent units", &raw["independent_unit_ids"]),
        ] {
            let Some(cells) = cells.as_array() else {
                continue;
            };
            for (name, rows) in &self.0 {
                let found = rows
                    .iter()
                    .map(|row| metadata_text(&cells[*row]).unwrap_or("none".into()));
                let found = found.collect::<BTreeSet<_>>();
                if found.len() > 1 {
                    let found = sample_names(found.iter());
                    return Err(format!("the scans of `{name}` have different {what} ({found}); a sample stays on one side"));
                }
            }
        }
        Ok(())
    }

    /// The samples and scans that stay, with the same number of scans for each sample.
    fn even(
        mut self,
        options: &Options,
        trained: Option<usize>,
        record: &Value,
        warnings: &mut Vec<String>,
    ) -> Result<(Self, usize), String> {
        let partitions = &record["dataset"]["partitions"]["values"];
        let fitted = |rows: &[usize]| trained.is_none() && partitions[rows[0]] == "train";
        let mut counts = BTreeMap::<usize, usize>::new();
        for (_, rows) in &self.0 {
            if trained.is_some() || fitted(rows) {
                *counts.entry(rows.len()).or_default() += 1;
            }
        }
        let smallest = *counts
            .keys()
            .next()
            .ok_or("the dataset has no training row")?;
        let common = counts.iter().max_by_key(|(_, samples)| **samples);
        let (common, most) = common.map_or((smallest, 0), |(count, samples)| (*count, *samples));
        let count = match trained.or(options.expected_reps) {
            Some(count) => count,
            None if options.on_unequal == Unequal::Truncate => smallest,
            None if options.on_unequal == Unequal::Pad => *counts.keys().last().unwrap_or(&common),
            None => {
                let mut equal = counts.iter().filter(|(_, samples)| **samples == most);
                if let (Unequal::Drop, Some((a, _)), Some((b, _))) =
                    (options.on_unequal, equal.next(), equal.next())
                {
                    return Err(format!(
                        "as many samples have {a} repetitions as {b}; write `expected_reps`"
                    ));
                }
                common
            }
        };
        let other = |rows: &[usize]| match options.on_unequal {
            Unequal::Truncate => rows.len() < count,
            Unequal::Pad => rows.len() > count,
            _ => rows.len() != count,
        };
        let wrong = self.0.iter().filter(|(_, rows)| other(rows));
        let wrong = wrong.map(|(name, rows)| (name.clone(), rows.len(), fitted(rows)));
        let wrong = wrong.collect::<Vec<_>>();
        if let Some((name, scans, _)) = wrong.first() {
            match options.on_unequal {
                Unequal::Drop => {
                    let total = self.0.len();
                    self.0.retain(|(_, rows)| rows.len() == count);
                    if self.0.is_empty() {
                        return Err(format!("no sample has {count} repetitions"));
                    }
                    let lost = wrong.iter().filter(|(_, _, fitted)| *fitted).count();
                    let names = sample_names(wrong.iter().map(|(name, ..)| name));
                    let of = match lost {
                        0 => String::new(),
                        lost => format!(", {lost} of them for training"),
                    };
                    warnings.push(format!(
                        "`drop` left out {} of {total} samples{of}, which have another number of repetitions than {count}: {names}",
                        wrong.len()
                    ));
                }
                Unequal::Error if trained.is_none() && counts.len() > 1 => {
                    let found = counts
                        .iter()
                        .map(|(scans, samples)| format!("{scans} for {samples} sample(s)"));
                    let found = found.collect::<Vec<_>>().join(", ");
                    return Err(format!("samples have different numbers of repetitions: {found}; expected {count}. Write `on_unequal`: `drop` or `truncate`"));
                }
                _ => {
                    return Err(format!(
                        "`{name}` has {scans} repetition(s); the model needs {count}"
                    ))
                }
            }
        }
        let shorter = self.0.iter().filter(|(_, rows)| rows.len() < count);
        let shorter = shorter.map(|(name, _)| name).collect::<Vec<_>>();
        if !shorter.is_empty() {
            warnings.push(format!(
                "`pad` leaves cells without a value for {} sample(s) with fewer than {count} repetitions: {}",
                shorter.len(),
                sample_names(shorter.iter())
            ));
        }
        let longer = self.0.iter().filter(|(_, rows)| rows.len() > count);
        let longer = longer.map(|(name, _)| name).collect::<Vec<_>>();
        if !longer.is_empty() {
            warnings.push(format!(
                "`truncate` reads the first {count} repetitions; {} sample(s) have more: {}",
                longer.len(),
                sample_names(longer.iter())
            ));
        }
        for (_, rows) in &mut self.0 {
            rows.truncate(count);
        }
        Ok((self, count))
    }

    /// A sample has the target of its first scan.
    fn different_targets(&self, record: &Value) -> Option<String> {
        let targets = record["dataset"]["y"]["values"].as_array()?;
        let (mut samples, mut apart) = (0, None::<f64>);
        for (_, rows) in &self.0 {
            if rows.iter().all(|row| targets[*row] == targets[rows[0]]) {
                continue;
            }
            samples += 1;
            let width = targets[rows[0]].as_array().map_or(1, Vec::len);
            for column in 0..width {
                let cell = |row: &usize| match &targets[*row] {
                    Value::Array(cells) => cells[column].as_f64(),
                    cell => cell.as_f64(),
                };
                let cells = rows.iter().filter_map(cell).collect::<Vec<_>>();
                let ends = cells.iter().fold((f64::MAX, f64::MIN), |(low, high), v| {
                    (low.min(*v), high.max(*v))
                });
                if ends.1 > ends.0 {
                    apart = Some(apart.unwrap_or_default().max(ends.1 - ends.0));
                }
            }
        }
        let regression = record["dataset"]["task_type"] != "classification";
        let apart = apart.filter(|_| regression);
        let apart = apart.map_or(String::new(), |apart| format!(", up to {apart:.4} apart"));
        (samples > 0).then(|| format!("{samples} of {} samples have repetitions with different targets{apart}; the target of the first is used", self.0.len()))
    }

    fn gather(
        &self,
        record: &mut Value,
        count: usize,
        step: &str,
        options: &Options,
    ) -> Result<(), String> {
        let origins = self.origins(record)?;
        let first = |cells: &Value| -> Value {
            self.0
                .iter()
                .map(|(_, rows)| cells[rows[0]].clone())
                .collect()
        };
        record["origin_ids"] = json!(origins);
        record["fold_ids"] = first(&record["fold_ids"]);
        // Each sample has the name that its column gives.
        let fields = record.as_object_mut().unwrap();
        fields.retain(|key, _| !matches!(key.as_str(), NUMBERED | DECLARED_COLUMNS | PARENT));
        let raw = &mut record["dataset"];
        let ids = self.0.iter().map(|(name, _)| name).collect::<Vec<_>>();
        raw["sample_ids"] = json!(ids);
        for key in ["y", "target_mask", "groups", "partitions"] {
            if !raw[key].is_null() {
                raw[key]["values"] = first(&raw[key]["values"]);
                raw[key]["shape"][0] = json!(ids.len());
            }
        }
        let fields = raw.as_object_mut().ok_or("invalid dataset")?;
        fields.remove("repetition_ids");
        if let Some(units) = fields.remove("independent_unit_ids") {
            // A unit that is the sample itself says nothing more.
            let units = first(&units);
            let distinct = units.as_array().into_iter().flatten().map(Value::to_string);
            if distinct.collect::<BTreeSet<_>>().len() < ids.len() {
                fields.insert("independent_unit_ids".into(), units);
            }
        }
        if let Some(Value::Object(columns)) = fields.remove("metadata") {
            let columns = self.columns(columns, options.aggregate_metadata)?;
            if !columns.is_empty() {
                fields.insert("metadata".into(), Value::Object(columns));
            }
        }
        let sources = fields["sources"]
            .as_array()
            .ok_or("the dataset has no source")?;
        let mut scans = Vec::with_capacity(sources.len() * count);
        for source in sources {
            if source["source_kind"] == "ragged_series" {
                return Err(format!(
                    "the source {} has series of different lengths",
                    source["name"]
                ));
            }
            for scan in 0..count {
                let pick = |cells: &Value, absent: &dyn Fn(&Value) -> Value| -> Value {
                    let scan = |rows: &Vec<usize>| match rows.get(scan) {
                        Some(row) => cells[*row].clone(),
                        None => absent(&cells[rows[0]]),
                    };
                    self.0.iter().map(|(_, rows)| scan(rows)).collect()
                };
                let mut one = source.clone();
                let name = source["name"].as_str().filter(|_| sources.len() > 1);
                one["name"] = json!(scan_name(step, options, name, scan, count)?);
                one["sample_ids"] = json!(ids);
                one["array"]["values"] = pick(&source["array"]["values"], &empty);
                // An empty scan is a row of the source, which an imputer or a model can read.
                let present = &source["presence_mask"]["values"];
                one["presence_mask"]["values"] = pick(present, &|first| first.clone());
                for key in ["array", "presence_mask"] {
                    one[key]["shape"][0] = json!(ids.len());
                }
                scans.push(one);
            }
        }
        fields.insert("sources".into(), json!(scans));
        Ok(())
    }

    /// The origin that all scans of a sample share, or the sample itself.
    fn origins(&self, record: &Value) -> Result<Vec<String>, String> {
        let texts = |cells: &Value| -> Vec<String> {
            let cells = cells.as_array().into_iter().flatten();
            cells
                .map(|cell| cell.as_str().unwrap_or_default().to_owned())
                .collect()
        };
        let (cells, ids) = (
            texts(&record["origin_ids"]),
            texts(&record["dataset"]["sample_ids"]),
        );
        // The origins that no longer have a name, with the sample of their scans.
        let mut lost = BTreeMap::new();
        let mut origins = Vec::with_capacity(self.0.len());
        let clash = |origin: &str, a: &str, b: &str| {
            Err(format!("`{a}` and `{b}` both have a scan of the origin `{origin}`; give both samples one group"))
        };
        for (name, rows) in &self.0 {
            let shared = rows.iter().all(|row| cells[*row] == cells[rows[0]]);
            if shared && cells[rows[0]] != ids[rows[0]] {
                origins.push(cells[rows[0]].clone());
                continue;
            }
            origins.push(name.clone());
            for origin in rows.iter().map(|row| &cells[*row]) {
                if let Some(other) = lost.insert(origin, name).filter(|other| *other != name) {
                    return clash(origin, other, name);
                }
            }
        }
        for ((name, _), origin) in self.0.iter().zip(&origins) {
            if let Some(other) = lost
                .get(origin)
                .filter(|other| **other != name && origin != name)
            {
                return clash(origin, other, name);
            }
        }
        Ok(origins)
    }

    fn columns(
        &self,
        columns: serde_json::Map<String, Value>,
        cells: Cells,
    ) -> Result<serde_json::Map<String, Value>, String> {
        let mut kept = serde_json::Map::new();
        for (column, values) in columns {
            let differs = |(_, rows): &&(String, Vec<usize>)| {
                rows.iter().any(|row| values[*row] != values[rows[0]])
            };
            if cells != Cells::First {
                if let Some((name, _)) = self.0.iter().find(differs) {
                    if cells == Cells::Validate {
                        return Err(format!("the scans of `{name}` have different values in the metadata column `{column}`"));
                    }
                    continue;
                }
            }
            let first = self.0.iter().map(|(_, rows)| values[rows[0]].clone());
            kept.insert(column, first.collect());
        }
        Ok(kept)
    }
}

/// The name that `step` gives to the first of `count` scans of the only source of a dataset. With
/// several sources, the name of the source and `_` come before it.
///
/// # Errors
/// When the options do not belong to the step.
pub fn first_scan_name(step: &str, options: &Value, count: usize) -> DatasetResult<String> {
    scan_name(step, &read(step, options)?, None, 0, count)
}

fn scan_name(
    step: &str,
    options: &Options,
    source: Option<&str>,
    scan: usize,
    count: usize,
) -> Result<String, String> {
    let names = options.source_names.as_ref().or(options.pp_names.as_ref());
    let name = match names {
        Some(Names::List(names)) if names.len() == count => names[scan].clone(),
        Some(Names::List(names)) => {
            return Err(format!("{} names for {count} repetitions", names.len()));
        }
        Some(Names::Template(text)) if count > 1 && !text.contains("{i}") => {
            return Err(format!(
                "the names `{text}` need `{{i}}`, the number of the repetition"
            ));
        }
        Some(Names::Template(text)) => text
            .replace("{i}", &scan.to_string())
            .replace("{pp}", "raw"),
        None if step == "rep_to_pp" => format!("raw_rep{scan}"),
        None => format!("rep_{scan}"),
    };
    Ok(source.map_or(name.clone(), |source| format!("{source}_{name}")))
}
