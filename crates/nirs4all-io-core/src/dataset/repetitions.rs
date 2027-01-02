// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Repeated scans of a sample, side by side: one row for each sample, before any fold or fit.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use dag_ml_data_core::{Codes, Matrix, NONE};
use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::Value;

use super::check::CheckedDataset;
use super::source::{cells_at, quoted};
use super::types::*;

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

/// A dataset with one row for each sample.
#[derive(Clone, Debug)]
pub struct Reshaped {
    pub dataset: CheckedDataset,
    /// The number of scans of each sample.
    pub count: usize,
    pub warnings: Vec<String>,
}

impl CheckedDataset {
    /// Put the scans of each sample side by side. Each scan of a source becomes a source of its
    /// own, so a step can still read it alone. They all share the numbers of the source. `step` is
    /// `rep_to_sources` or `rep_to_pp`, which differ by the names of the scans. The number of scans
    /// is `trained`, the one of a fitted model, or comes from the training rows.
    ///
    /// # Errors
    /// When the options are wrong, when the scans of a sample are on two sides of a validation, and
    /// when the samples do not have the number of scans.
    pub fn reshape_repetitions(
        &self,
        step: &str,
        options: &Value,
        trained: Option<usize>,
    ) -> Result<Reshaped> {
        let refuse = |reason: String| format!("`{step}`: {reason}");
        let options = read(step, options).map_err(refuse)?;
        if self.rows.copies.is_some() {
            return Err(refuse("some rows of the dataset are copies of others, and a copy is no scan: make the copies after this step, with `sample_augmentation`".into()));
        }
        let mut warnings = Vec::new();
        let samples = Samples::of(self, options.column.as_deref()).map_err(refuse)?;
        let (samples, count) = samples
            .even(&options, trained, &self.rows, &mut warnings)
            .map_err(refuse)?;
        warnings.extend(samples.different_targets(self));
        let made = samples
            .gather(self, count, step, &options)
            .map_err(refuse)?;
        Ok(Reshaped {
            dataset: self.changed(made)?,
            count,
            warnings: warnings.into_iter().map(refuse).collect(),
        })
    }
}

fn read(step: &str, options: &Value) -> Result<Options> {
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

/// The first ten names, for a message.
fn shown<'a>(names: impl IntoIterator<Item = &'a str>) -> String {
    let names = names.into_iter().collect::<Vec<_>>();
    let first = names[..names.len().min(10)].join(", ");
    match names.len() {
        0..=10 => first,
        more => format!("{first} and {} more", more - 10),
    }
}

/// Whether two rows have the same cell.
fn same_cell(cells: &Column, one: usize, other: usize) -> bool {
    match cells {
        Column::Numbers(cells, _) => {
            cells[one] == cells[other] || cells[one].is_nan() && cells[other].is_nan()
        }
        Column::Bools(cells) => cells[one] == cells[other],
        Column::Text(cells) => cells.rows()[one] == cells.rows()[other],
        Column::Mixed(cells) => cells[one] == cells[other],
    }
}

/// A source with one line more, which has no value, and the place of this line.
fn with_empty_line(values: &Values) -> (Values, u32) {
    let last = values.len() as u32;
    let values = match values {
        Values::Numbers(parts) => {
            let empty = Matrix::new(vec![f64::NAN; parts.width()], 1);
            Values::Numbers(parts.with(empty.expect("one line has any width")))
        }
        Values::Table(columns) => {
            let lines = (0..last).chain([NONE]).collect::<Vec<_>>();
            Values::Table(
                columns
                    .iter()
                    .map(|cells| cells_at(cells, &lines))
                    .collect(),
            )
        }
        Values::Series(_) => unreachable!("a series is refused before"),
    };
    (values, last)
}

/// A sample and its rows, in the order of the dataset.
struct Sample {
    name: Name,
    rows: Vec<usize>,
}

impl Sample {
    fn first(&self) -> usize {
        self.rows[0]
    }
}

/// The samples in the order of their first row.
struct Samples(Vec<Sample>);

impl Samples {
    fn of(data: &Dataset, column: Option<&str>) -> Result<Self> {
        let cells = match column {
            None => data.rows.units.clone().ok_or(
                "nothing says which scans are of one sample; give the metadata column of the sample",
            )?,
            Some(column) => {
                let is_target = |name: &str| {
                    let mut names = data.target.iter().flat_map(|target| &target.names);
                    name == "y" || names.any(|target| **target == *name)
                };
                match data.metadata.get(column) {
                    Some(cells) => cells.texts(),
                    None if is_target(column) => {
                        return Err(format!("`{column}` is the target; new samples do not have it. Give the column of the sample"));
                    }
                    None => {
                        let names = shown(data.metadata.keys().map(String::as_str));
                        return Err(format!("the dataset has no metadata column `{column}`; it has: {names}"));
                    }
                }
            }
        };
        let rows = cells.rows().iter().enumerate();
        let lost = rows.clone().filter(|(_, code)| **code == NONE);
        let lost = lost.map(|(row, _)| data.rows.names[row].as_str());
        let lost = lost.collect::<Vec<_>>();
        if !lost.is_empty() {
            return Err(format!(
                "{} row(s) have no value in `{}`: {}; each scan needs its sample",
                lost.len(),
                column.unwrap_or("independent_unit_ids"),
                shown(lost.iter().copied())
            ));
        }
        let mut places = vec![None; cells.words().len()];
        let mut samples = Self(Vec::new());
        for (row, code) in rows {
            let place = *places[*code as usize].get_or_insert_with(|| {
                samples.0.push(Sample {
                    name: Arc::clone(&cells.words()[*code as usize]),
                    rows: Vec::new(),
                });
                samples.0.len() - 1
            });
            samples.0[place].rows.push(row);
        }
        samples.one_side(&data.rows)?;
        Ok(samples)
    }

    /// All scans of a sample are in one partition, fold, group and unit.
    fn one_side(&self, rows: &Rows) -> Result<()> {
        for (what, codes) in [
            ("partitions", Some(rows.partitions.clone())),
            ("folds", rows.folds.clone()),
            ("groups", rows.groups.as_ref().map(Column::texts)),
            ("independent units", rows.units.clone()),
        ] {
            let Some(codes) = codes else { continue };
            let code = |row: &usize| codes.rows()[*row];
            for sample in &self.0 {
                let first = code(&sample.first());
                if sample.rows.iter().all(|row| code(row) == first) {
                    continue;
                }
                let found = sample.rows.iter();
                let found = found.map(|row| codes.text(*row).unwrap_or("none"));
                let found = shown(found.collect::<BTreeSet<_>>());
                let name = &sample.name;
                return Err(format!("the scans of `{name}` have different {what} ({found}); a sample stays on one side"));
            }
        }
        Ok(())
    }

    /// The samples and scans that stay, with the same number of scans for each sample.
    fn even(
        mut self,
        options: &Options,
        trained: Option<usize>,
        rows: &Rows,
        warnings: &mut Vec<String>,
    ) -> Result<(Self, usize)> {
        let train = rows.partitions.word("train");
        let partitions = rows.partitions.rows();
        let fitted =
            |sample: &Sample| trained.is_none() && Some(partitions[sample.first()]) == train;
        let mut counts = BTreeMap::<usize, usize>::new();
        for sample in &self.0 {
            if trained.is_some() || fitted(sample) {
                *counts.entry(sample.rows.len()).or_default() += 1;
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
        let other = |sample: &&Sample| match options.on_unequal {
            Unequal::Truncate => sample.rows.len() < count,
            Unequal::Pad => sample.rows.len() > count,
            _ => sample.rows.len() != count,
        };
        let wrong = self.0.iter().filter(other).collect::<Vec<_>>();
        if let Some(first) = wrong.first() {
            match options.on_unequal {
                Unequal::Drop => {
                    if wrong.len() == self.0.len() {
                        return Err(format!("no sample has {count} repetitions"));
                    }
                    let of = match wrong.iter().filter(|sample| fitted(sample)).count() {
                        0 => String::new(),
                        lost => format!(", {lost} of them for training"),
                    };
                    warnings.push(format!(
                        "`drop` left out {} of {} samples{of}, which have another number of repetitions than {count}: {}",
                        wrong.len(),
                        self.0.len(),
                        shown(wrong.iter().map(|sample| &*sample.name))
                    ));
                    self.0.retain(|sample| sample.rows.len() == count);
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
                        "`{}` has {} repetition(s); the model needs {count}",
                        first.name,
                        first.rows.len()
                    ))
                }
            }
        }
        let with = |other: fn(&usize, &usize) -> bool| {
            let samples = self.0.iter();
            let samples = samples.filter(|sample| other(&sample.rows.len(), &count));
            samples.map(|sample| &*sample.name).collect::<Vec<_>>()
        };
        let shorter = with(usize::lt);
        if !shorter.is_empty() {
            warnings.push(format!(
                "`pad` leaves cells without a value for {} sample(s) with fewer than {count} repetitions: {}",
                shorter.len(),
                shown(shorter)
            ));
        }
        let longer = with(usize::gt);
        if !longer.is_empty() {
            warnings.push(format!(
                "`truncate` reads the first {count} repetitions; {} sample(s) have more: {}",
                longer.len(),
                shown(longer)
            ));
        }
        for sample in &mut self.0 {
            sample.rows.truncate(count);
        }
        Ok((self, count))
    }

    /// A sample has the target of its first scan.
    fn different_targets(&self, data: &Dataset) -> Option<String> {
        let columns = &data.target.as_ref()?.columns;
        let (mut samples, mut apart) = (0, 0.0_f64);
        for sample in &self.0 {
            let differs = |cells: &&Column| {
                let mut rows = sample.rows.iter();
                rows.any(|row| !same_cell(cells, *row, sample.first()))
            };
            let mut different = columns.iter().filter(differs).peekable();
            samples += usize::from(different.peek().is_some());
            for cells in different.filter_map(Column::numbers) {
                let known = sample.rows.iter().map(|row| cells[*row]);
                let known = known.filter(|cell| !cell.is_nan());
                let (low, high) = known.fold((f64::MAX, f64::MIN), |(low, high), cell| {
                    (low.min(cell), high.max(cell))
                });
                apart = apart.max(high - low);
            }
        }
        let regression = data.task != Some(Task::Classification);
        let apart = match regression && apart > 0.0 {
            true => format!(", up to {apart:.4} apart"),
            false => String::new(),
        };
        (samples > 0).then(|| format!("{samples} of {} samples have repetitions with different targets{apart}; the target of the first is used", self.0.len()))
    }

    /// The dataset with one row for each sample.
    fn gather(
        &self,
        data: &Dataset,
        count: usize,
        step: &str,
        options: &Options,
    ) -> Result<Dataset> {
        let firsts = self.0.iter().map(|sample| sample.first() as u32);
        let firsts = firsts.collect::<Vec<_>>();
        let first = |codes: &Codes| codes.at(&firsts);
        let origins = self.origins(&data.rows)?;
        // A unit that is the sample itself says nothing more.
        let units = data.rows.units.as_ref().map(first);
        let units =
            units.filter(|units| units.rows().iter().collect::<HashSet<_>>().len() < self.0.len());
        // The samples of one larger unit are told apart by their names.
        let own = self.0.iter().map(|sample| Some(&*sample.name));
        let repetitions = units.as_ref().map(|_| Codes::of(own));
        // Each sample has the name that its column gives.
        let names = sample_names(self.0.iter().map(|sample| &*sample.name))?;
        let rows = Rows {
            origins: Some(Codes::of(origins.into_iter().map(Some))),
            folds: data.rows.folds.as_ref().map(first),
            groups: data.rows.groups.as_ref().map(|cells| cells.at(&firsts)),
            units,
            repetitions,
            ..Rows::new(names, first(&data.rows.partitions))
        };
        let metadata = self.metadata(data, options.aggregate_metadata, &firsts)?;
        let (repetition, aggregate) = (&data.scans.repetition, &data.scans.aggregate);
        let stays = |column: &String| metadata.contains_key(column);
        let scans = Scans {
            repetition: repetition.clone().filter(stays),
            aggregate: aggregate.clone().filter(|how| stays(&how.column)),
        };
        let target = data.target.as_ref().map(|target| Target {
            columns: target
                .columns
                .iter()
                .map(|cells| cells.at(&firsts))
                .collect(),
            ..target.clone()
        });
        Ok(Dataset {
            name: data.name.clone(),
            rows,
            sources: self.sources(&data.sources, count, step, options)?,
            target,
            task: data.task,
            metadata,
            listed_folds: self.listed_folds(data)?,
            scans,
            declared: DeclaredColumns::default(),
            domains: data.domains.clone(),
            parent: None,
        })
    }

    /// Each scan of each source: other places in the same numbers.
    fn sources(
        &self,
        sources: &[Source],
        count: usize,
        step: &str,
        options: &Options,
    ) -> Result<Vec<Source>> {
        let pads = self.0.iter().any(|sample| sample.rows.len() < count);
        let mut scans = Vec::with_capacity(sources.len() * count);
        for source in sources {
            if source.is_series() {
                return Err(format!(
                    "the source {} has series of different lengths",
                    quoted(&source.name)
                ));
            }
            let (values, empty) = match pads {
                true => with_empty_line(&source.values),
                false => (source.values.clone(), NONE),
            };
            let line = |row: usize| source.line(row).map_or(NONE, |line| line as u32);
            for scan in 0..count {
                // An empty scan is a row of the source, which an imputer or a model can read.
                let place = |sample: &Sample| match sample.rows.get(scan) {
                    Some(row) => line(*row),
                    None if line(sample.first()) == NONE => NONE,
                    None => empty,
                };
                let name = Some(&*source.name).filter(|_| sources.len() > 1);
                scans.push(Source {
                    name: scan_name(step, options, name, scan, count)?.into(),
                    values: values.clone(),
                    places: Places::of(self.0.iter().map(place).collect()),
                    ..source.clone()
                });
            }
        }
        Ok(scans)
    }

    /// The listed folds by sample.
    fn listed_folds(&self, data: &Dataset) -> Result<Vec<ListedFold>> {
        let mut places = vec![NONE; data.len()];
        for (place, sample) in (0..).zip(&self.0) {
            sample.rows.iter().for_each(|row| places[*row] = place);
        }
        let samples = |rows: &[u32]| {
            let places = rows.iter().map(|row| places[*row as usize]);
            let mut seen = HashSet::new();
            let places = places.filter(|place| *place != NONE && seen.insert(*place));
            places.collect::<Arc<[u32]>>()
        };
        let fold = |fold: &ListedFold| {
            let (train, validation) = (samples(&fold.train), samples(&fold.validation));
            let trained = train.iter().collect::<HashSet<_>>();
            if let Some(both) = validation.iter().find(|place| trained.contains(place)) {
                let name = &self.0[*both as usize].name;
                return Err(format!("the scans of `{name}` have different folds (train, validation); a sample stays on one side"));
            }
            Ok(ListedFold {
                id: Arc::clone(&fold.id),
                train,
                validation,
                repetition: fold.repetition,
            })
        };
        data.listed_folds.iter().map(fold).collect()
    }

    /// The origin that all scans of a sample share, or the sample itself.
    fn origins<'a>(&'a self, rows: &'a Rows) -> Result<Vec<&'a str>> {
        let same = |one: usize, other: usize| match &rows.origins {
            Some(codes) => codes.rows()[one] == codes.rows()[other],
            None => one == other,
        };
        let clash = |origin: &str, one: &Sample, other: &Sample| {
            let (one, other) = (&one.name, &other.name);
            Err(format!("`{one}` and `{other}` both have a scan of the origin `{origin}`; give both samples one group"))
        };
        // The origins that no longer have a name, with the sample of their scans.
        let mut lost = HashMap::<&str, usize>::new();
        let mut origins = Vec::with_capacity(self.0.len());
        for (place, sample) in self.0.iter().enumerate() {
            let first = sample.first();
            let origin = rows.origin(first);
            let shared = sample.rows.iter().all(|row| same(*row, first));
            if shared && origin != rows.names[first].as_str() {
                origins.push(origin);
                continue;
            }
            origins.push(&*sample.name);
            for origin in sample.rows.iter().map(|row| rows.origin(*row)) {
                let before = lost.insert(origin, place);
                if let Some(other) = before.filter(|other| *other != place) {
                    return clash(origin, &self.0[other], sample);
                }
            }
        }
        for ((place, sample), origin) in self.0.iter().enumerate().zip(&origins) {
            let other = lost.get(origin).filter(|other| **other != place);
            if let Some(other) = other.filter(|_| **origin != *sample.name) {
                return clash(origin, &self.0[*other], sample);
            }
        }
        Ok(origins)
    }

    /// The metadata of the first scan of each sample.
    fn metadata(
        &self,
        data: &Dataset,
        rule: Cells,
        firsts: &[u32],
    ) -> Result<IndexMap<String, Column>> {
        let mut kept = IndexMap::new();
        for (column, cells) in &data.metadata {
            let differs = |sample: &&Sample| {
                let mut rows = sample.rows.iter();
                rows.any(|row| !same_cell(cells, *row, sample.first()))
            };
            let different = match rule {
                Cells::First => None,
                Cells::Validate | Cells::Drop => self.0.iter().find(differs),
            };
            match different {
                None => {
                    kept.insert(column.clone(), cells.at(firsts));
                }
                Some(sample) if rule == Cells::Validate => {
                    return Err(format!(
                        "the scans of `{}` have different values in the metadata column `{column}`",
                        sample.name
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(kept)
    }
}

/// The name that `step` gives to the first of `count` scans of the only source of a dataset. With
/// several sources, the name of the source and `_` come before it.
///
/// # Errors
/// When the options do not belong to the step.
pub fn first_scan_name(step: &str, options: &Value, count: usize) -> Result<String> {
    scan_name(step, &read(step, options)?, None, 0, count)
}

fn scan_name(
    step: &str,
    options: &Options,
    source: Option<&str>,
    scan: usize,
    count: usize,
) -> Result<String> {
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
    Ok(match source {
        Some(source) => format!("{source}_{name}"),
        None => name,
    })
}

#[cfg(test)]
#[path = "repetitions_tests.rs"]
mod tests;
