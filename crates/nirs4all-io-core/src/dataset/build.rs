// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The dataset of some given rows. This is the one place with the rules of the names of the samples,
//! of the partitions, of the groups and of the copies, for files, for arrays and for a frame.
use std::collections::{BTreeMap, HashMap};
use std::iter::repeat_n;

use dag_ml_data_core::{Codes, NONE};
use indexmap::IndexMap;

use super::given::*;
use super::given_labels::{block_labels, check_copy_names, shared_names};
use super::source::cells_at;
use super::types::*;
use crate::bands::band_positions;
use crate::dataset_rows::{
    check_pairs, partition_rows, unnamed_rows, unpaired_groups, UNNAMED_SOURCE,
};
use crate::dataset_view::copy_name;
use crate::public_dataset::{is_reserved, row_numbers};
use crate::row_settings::Declared;

/// The cells of the targets or of the metadata, as `name` says, with empty ones for the last
/// partitions that have none.
///
/// # Errors
/// When a partition has only some of its cells, or when there are more cells than rows.
pub(super) fn complete(cells: &Column, name: &str, partitions: &Codes) -> Result<Column> {
    let (given, rows) = (cells.len(), partitions.rows().len());
    if given == rows {
        return Ok(cells.clone());
    }
    let mut parts = IndexMap::<u32, (usize, usize)>::new();
    for (row, part) in partitions.rows().iter().enumerate() {
        let (rows, paired) = parts.entry(*part).or_default();
        *rows += 1;
        *paired += usize::from(row < given);
    }
    check_pairs(given, name, rows, &parts.into_values().collect::<Vec<_>>())?;
    let lines = (0..given as u32).chain(repeat_n(NONE, rows - given));
    Ok(cells_at(cells, &lines.collect::<Vec<_>>()))
}

/// The rows of the dataset among the given ones: the measured rows, then the copies.
struct Kept {
    /// Where the labels of each row are, when the copies have their own.
    own: Vec<u32>,
    /// The same, where a copy has the cells of the row that it copies.
    cells: Vec<u32>,
    /// The number of measured rows.
    measured: usize,
}

/// The source with these lines of its numbers. `lines` has the line of each row.
fn source(given: &GivenSource, name: Name, lines: Vec<u32>) -> Result<Source> {
    let about = &given.about;
    let width = about.shape.1;
    let headers = about.headers.as_deref().unwrap_or_default();
    let mut axis = Axis::new("feature", width);
    let unit = about.unit.as_deref();
    let unit = unit.filter(|unit| ["nm", "cm-1"].contains(unit));
    let positions = unit.and_then(|_| band_positions(headers));
    let positions = positions.filter(|positions| !positions.is_empty());
    let mut features = None;
    if let Some(positions) = positions {
        axis.unit = unit.map(Name::from);
        axis.places = Some(Column::of_numbers(positions));
    } else if !headers.is_empty() && headers.iter().all(|name| !name.is_empty()) {
        let mut seen = std::collections::HashSet::new();
        let distinct = headers.iter().all(|name| seen.insert(name));
        let names = headers.iter().map(|name| Name::from(&**name));
        features = distinct.then(|| names.collect());
    }
    let signal = about.signal.as_deref();
    let signal = signal.map(|name| SignalType::coerce_str(name, "signal_type"));
    let signal = signal.transpose().map_err(|error| error.message)?;
    let parts = given.numbers.clone().unwrap_or_else(|| Parts::new([]));
    let is = Representation::NumericTable;
    Ok(Source {
        places: lines_of(&about.absent, about.shape.0, lines),
        features,
        counted: about.counted && headers.is_empty(),
        signal: signal.filter(|signal| *signal != SignalType::Auto),
        ..Source::new(name, is, Values::Numbers(parts), [axis])
    })
}

/// The places of rows that have these lines, without the `absent` lines of the `count` ones.
fn lines_of(absent: &[usize], count: usize, mut lines: Vec<u32>) -> Places {
    if !absent.is_empty() {
        let mut lost = vec![false; count];
        for line in absent {
            if let Some(lost) = lost.get_mut(*line) {
                *lost = true;
            }
        }
        for line in &mut lines {
            if lost[*line as usize] {
                *line = NONE;
            }
        }
    }
    match Places::of(lines) {
        Places::Range(lines) if lines == (0..count as u32) => Places::Same,
        places => places,
    }
}

impl GivenRows {
    /// The number of rows of the sources, which all have the same.
    fn count(&self) -> Result<usize> {
        for source in &self.sources {
            let Some(numbers) = &source.numbers else {
                continue;
            };
            if (numbers.len(), numbers.width()) != source.about.shape {
                return Err("Array shape differs from values".into());
            }
        }
        let counts = self.sources.iter().map(|source| source.about.shape.0);
        let counts = counts.collect::<Vec<_>>();
        match counts.first() {
            None => Err("No features available: add samples first".into()),
            Some(first) if counts.iter().all(|count| count == first) => Ok(*first),
            _ => Err(format!(
                "All sources of X must have the same number of rows, got {counts:?}"
            )),
        }
    }

    /// Put the rows in the order of their partitions and name the partition of each one. Gives the
    /// row of the matrices of each row, or none when they are the same.
    pub(super) fn place(&mut self) -> Result<Option<Vec<u32>>> {
        let count = self.count()?;
        let measured = count
            .checked_sub(self.copies.len())
            .ok_or("The dataset has more copies than rows")?;
        for (number, row) in self.copies.iter().enumerate() {
            if *row as usize >= measured {
                return Err(format!("The copy {number} copies the row {row}, and the last row that is no copy is {}", measured.saturating_sub(1)));
            }
        }
        if let Some(GivenGroups::Rows(groups)) = &self.groups {
            if groups.len() != measured {
                return Err(unpaired_groups(groups.len(), measured));
            }
        }
        let mut labels = [
            &mut self.group_ids,
            &mut self.origin_ids,
            &mut self.unit_ids,
            &mut self.repetition_ids,
            &mut self.fold_ids,
        ];
        let mut sizes = labels
            .iter()
            .filter_map(|codes| Some(codes.as_ref()?.rows().len()));
        if let Some(size) = sizes.find(|size| *size != count) {
            return Err(format!(
                "The saved labels have {size} rows for {count} samples"
            ));
        }
        let chosen = match &mut self.partitions {
            GivenPartitions::Named(names) => {
                if names.rows().len() == 1 {
                    *names = names.at(&vec![0; count]);
                }
                if names.rows().len() != count {
                    return Err(format!(
                        "{count} samples need one partition each, got {}",
                        names.rows().len()
                    ));
                }
                return Ok(None);
            }
            GivenPartitions::Chosen(chosen) => {
                partition_rows(chosen, count, !self.targets.is_empty())?
            }
        };
        let rows = chosen.values().flatten().map(|row| *row as u32);
        let rows = rows.collect::<Vec<_>>();
        let parts = (0..).zip(chosen.values());
        let parts = parts.flat_map(|(part, rows)| repeat_n(part, rows.len()));
        let names = Codes::new(
            chosen.keys().map(String::as_str),
            parts.collect::<Vec<u32>>(),
        );
        self.partitions = GivenPartitions::Named(names.expect("each partition has its name"));

        let originals = rows.iter().take_while(|row| (**row as usize) < measured);
        let (originals, copies) = rows.split_at(originals.count());
        if !self.copies.is_empty() {
            let mut places = vec![NONE; measured];
            (0..)
                .zip(originals)
                .for_each(|(place, row)| places[*row as usize] = place);
            let copy = |row: &u32| {
                let number = (*row as usize).checked_sub(measured);
                let number = number.ok_or("Copies must follow the measured rows")?;
                let place = places[self.copies[number] as usize];
                let place = (place != NONE).then_some(place);
                place.ok_or("Select each copy with its original row")
            };
            let copies = copies.iter().map(copy);
            self.copies = copies.collect::<std::result::Result<_, &str>>()?;
        }
        for cells in &mut self.targets {
            if cells.len() != measured {
                return Err("X and y must have the same number of rows".into());
            }
            *cells = cells.at(originals);
        }
        for (name, cells) in &mut self.metadata {
            if cells.len() != measured {
                return Err(format!("the metadata column '{name}' must hold one value for each of the {measured} rows of X"));
            }
            *cells = cells.at(originals);
        }
        if let Some(names) = &mut self.sample_ids {
            if names.rows().len() != count {
                return Err(unnamed_rows(count, names.rows().len()));
            }
            *names = names.at(&rows);
        }
        if let Some(GivenGroups::Rows(groups)) = &mut self.groups {
            *groups = groups.at(originals);
        }
        for codes in labels.iter_mut().filter_map(|codes| codes.as_mut()) {
            *codes = codes.at(&rows);
        }
        Ok((!rows.iter().copied().eq(0..count as u32)).then_some(rows))
    }

    /// The labels of the rows: the saved ones, or those of a column, or else those of `groups`. The
    /// rows without a label are alone when `alone` gives the names of the rows.
    fn labels(
        &self,
        saved: Option<&Codes>,
        column: Option<&String>,
        partitions: &Codes,
        alone: Option<&Codes>,
        kept: &Kept,
    ) -> Result<(Codes, Option<String>)> {
        let cells = match (column, &self.groups) {
            (Some(name), _) if saved.is_some() => self.metadata.get(name).cloned(),
            (Some(name), _) => Some(self.column(name)?.clone()),
            (None, Some(GivenGroups::Rows(cells))) if alone.is_none() => Some(of_one_kind(cells)),
            _ => None,
        };
        let name = column.map_or("groups", String::as_str);
        let made = cells.map(|cells| block_labels(&cells, name, partitions, alone));
        let (made, warning) = made.unzip();
        let labels = match (saved, made) {
            (Some(saved), _) => saved.at(&kept.own),
            (None, Some(made)) => made.at(&kept.cells),
            (None, None) => return Err("Group shape mismatch".into()),
        };
        Ok((labels, warning.flatten()))
    }

    /// The dataset of these rows, with what its user must know.
    ///
    /// # Errors
    /// When the rows of the sources, of the targets and of the metadata cannot be paired, when a
    /// setting names a column that the metadata does not have, and the errors of
    /// [`partition_rows`] and [`read_targets`](crate::targets::read_targets).
    pub fn build(mut self) -> Result<Built> {
        let order = self.place()?;
        for cells in self.metadata.values_mut() {
            *cells = of_one_kind(cells);
        }
        let settled = self.settle();
        let refused = self.refused_repetition();
        let repetition = self.sample_column().cloned();
        let GivenPartitions::Named(partitions) = &self.partitions else {
            return Err("One partition for each row required".into());
        };
        let measured = partitions.rows().len() - self.copies.len();
        let partitions = partitions.at(&(0..measured as u32).collect::<Vec<_>>());
        let read = self.read_target(&partitions)?;
        for cells in self.metadata.values_mut() {
            *cells = complete(cells, "metadata", &partitions)?;
        }
        let given = self.row_names(measured)?;
        let numbered = self.numbered_rows || given.is_none();
        let ids = given.unwrap_or_else(|| Codes::of(row_numbers(measured).iter().map(Some)));

        let mut warnings = Vec::new();
        warnings.extend(read.as_ref().and_then(|read| read.warning.clone()));
        warnings.extend(settled.into_iter().chain(refused));
        warnings.extend(self.reserved_columns());
        warnings.extend(self.ignored_names());
        let named = self.sample_name_column().cloned();
        if repetition.is_none() {
            if let Some(name) = &named {
                warnings.extend(shared_names(self.column(name)?, name, &partitions));
            }
            if numbered {
                warnings.extend(self.rows_without_a_name());
            }
            if !matches!(self.repetition, Some(Declared::Refused)) {
                warnings.extend(self.undeclared_scans(&partitions));
            }
        }

        // A transfer method names the rows of another partition. No fold and no score has them.
        let trained = partitions.words().iter();
        let trained = trained.map(|part| matches!(&**part, "train" | "val" | "test" | "predict"));
        let trained = trained.collect::<Vec<_>>();
        let mut apart = BTreeMap::<u32, Vec<u32>>::new();
        let mut cells = Vec::with_capacity(measured + self.copies.len());
        for (row, part) in (0..).zip(partitions.rows()) {
            match trained[*part as usize] {
                true => cells.push(row),
                false => apart.entry(*part).or_default().push(row),
            }
        }
        let kept = cells.len();
        let copied = (0..self.copies.len()).map(|copy| (measured + copy) as u32);
        let own = cells.iter().copied().chain(copied).collect::<Vec<_>>();
        cells.extend(&self.copies);
        let kept = Kept {
            own,
            cells,
            measured: kept,
        };

        let origins = match (&self.origin_ids, &repetition) {
            (Some(saved), _) => saved.clone(),
            (None, Some(name)) => block_labels(self.column(name)?, name, &partitions, Some(&ids)).0,
            (None, None) => ids.clone(),
        };
        let units = self.independent_unit_ids.as_ref();
        let units = (self.unit_ids.is_some() || units.is_some()).then(|| {
            let saved = self.unit_ids.as_ref();
            self.labels(saved, units, &partitions, Some(&ids), &kept)
        });
        let groups = self.group_column();
        let declared = self.group_ids.is_some() || self.groups.is_some() || groups.is_some();
        let groups = declared.then(|| {
            let saved = self.group_ids.as_ref();
            self.labels(saved, groups, &partitions, None, &kept)
        });
        let (units, lost_units) = units.transpose()?.unzip();
        let (groups, lost_groups) = groups.transpose()?.unzip();
        let (lost_units, lost_groups) = (lost_units.flatten(), lost_groups.flatten());
        // One column can give the units and the groups.
        let told = lost_units == lost_groups;
        warnings.extend(lost_units);
        warnings.extend(lost_groups.filter(|_| !told));

        let names = self.names(&ids, &kept)?;
        let copies = self.copy_places(&ids, &names, &kept)?;
        let line = |row: u32| order.as_ref().map_or(row, |order| order[row as usize]);
        let lines = kept.own.iter().map(|row| line(*row)).collect::<Vec<_>>();
        let folds = self.listed_folds(&names, &lines, order.as_deref(), numbered)?;
        if folds.len() < self.folds.len() {
            warnings.push(format!(
                "{} of {} folds attached to the dataset have no validation rows and are left out.",
                self.folds.len() - folds.len(),
                self.folds.len()
            ));
        }

        let mut domains = IndexMap::new();
        if !apart.is_empty() {
            let samples = match (&repetition, &named) {
                (None, Some(name)) => Some(self.column(name)?.texts()),
                _ => None,
            };
            let sample = samples_apart(samples.as_ref(), &ids, &origins, &kept);
            let mut parts = apart.iter().collect::<Vec<_>>();
            parts.sort_by_key(|(part, _)| &partitions.words()[**part as usize]);
            for (part, rows) in parts {
                let part = &*partitions.words()[*part as usize];
                let names = (0..rows.len()).map(|number| format!("{part}:{number}").into());
                let domain = Domain {
                    mode: DomainMode::Partition,
                    names: names.collect(),
                    origins: Codes::of(rows.iter().map(|row| Some(sample(*row)))),
                    sources: self.typed_sources(rows.iter().map(|row| line(*row)))?,
                };
                domains.insert(part.to_owned(), domain);
            }
        }

        let mut rows = Rows::new(
            sample_names(names.iter().cloned())?,
            partitions.at(&kept.cells),
        );
        rows.unnamed = match numbered {
            true => Unnamed::All,
            false => Unnamed::None,
        };
        rows.origins = match &self.origin_ids {
            Some(_) => Some(origins.at(&kept.own)),
            None if repetition.is_none() && self.copies.is_empty() => None,
            None => Some(origins.at(&kept.cells)),
        };
        rows.folds = self.fold_ids.as_ref().map(|folds| folds.at(&kept.own));
        rows.groups = groups.map(Column::Text);
        rows.repetitions = match (&units, &self.repetition_ids) {
            (None, _) => None,
            (Some(_), Some(saved)) => Some(saved.at(&kept.own)),
            (Some(_), None) if self.independent_unit_ids.is_some() => {
                Some(Codes::of(names.iter().map(Some)))
            }
            (Some(_), None) => None,
        };
        rows.units = units;
        rows.copies = copies;
        let sources = self.typed_sources(lines.into_iter())?;
        let (task, name) = self.declared_task()?;
        let name = name.or(read.as_ref().map(|read| read.shown));
        let metadata = self.metadata.iter().filter(|(name, _)| !is_reserved(name));
        let metadata = metadata.map(|(name, cells)| (name.clone(), cells.at(&kept.cells)));
        let metadata = metadata.collect::<IndexMap<_, _>>();
        let known =
            |name: Option<&String>| name.filter(|name| metadata.contains_key(*name)).cloned();
        let declared = DeclaredColumns {
            repetition: known(self.repetition.as_ref().and_then(Declared::given)),
            sample_id: known(named.as_ref()),
            observation_id: known(self.identity.observation_id.as_ref()),
            groups: known(self.group_column()),
            independent_unit_ids: known(self.independent_unit_ids.as_ref()),
        };
        let target = read.map(|read| Target {
            columns: read
                .target
                .columns
                .iter()
                .map(|cells| cells.at(&kept.cells))
                .collect(),
            ..read.target
        });
        let dataset = Dataset {
            target,
            task,
            listed_folds: folds,
            scans: Scans {
                aggregate: self.typed_aggregate(name)?,
                repetition,
            },
            declared,
            metadata,
            domains,
            ..Dataset::new(self.name.as_str(), rows, sources)
        };
        Ok(Built { dataset, warnings })
    }

    /// How the predictions are joined: by the vote of classes and by the mean of amounts, unless the
    /// user says otherwise.
    fn typed_aggregate(&self, task: Option<&str>) -> Result<Option<Aggregate>> {
        let Some(how) = self.aggregate.as_ref().and_then(Declared::given) else {
            return Ok(None);
        };
        let usual = match task {
            None | Some("regression") => "mean",
            Some(_) => "vote",
        };
        let method = how.method.as_deref().unwrap_or(usual);
        let method = AggregateMethod::coerce_str(method, "aggregate.method");
        Ok(Some(Aggregate {
            column: how.column.clone(),
            method: method.map_err(|error| error.message)?,
            exclude_outliers: how.exclude_outliers,
        }))
    }

    /// The sources, for rows with these lines in their matrices.
    pub(super) fn typed_sources(&self, lines: impl Iterator<Item = u32>) -> Result<Vec<Source>> {
        let lines = lines.collect::<Vec<_>>();
        let named = self
            .sources
            .iter()
            .all(|source| source.about.name.is_some());
        let made = self.sources.iter().enumerate().map(|(number, given)| {
            let name = match &given.about.name {
                Some(name) if named => name.as_str().into(),
                _ if self.sources.len() == 1 => UNNAMED_SOURCE.into(),
                _ => format!("source_{number}").into(),
            };
            source(given, name, lines.clone())
        });
        made.collect()
    }

    /// The names of the rows of the dataset, copies included.
    fn names(&self, ids: &Codes, kept: &Kept) -> Result<Vec<String>> {
        let text = |codes: &Codes, row: u32| codes.text(row as usize).map(str::to_owned);
        let (own, _) = kept.cells.split_at(kept.measured);
        let names = own.iter().filter_map(|row| text(ids, *row));
        let mut names = names.collect::<Vec<_>>();
        for (number, row) in self.copies.iter().enumerate() {
            let name = match &self.sample_ids {
                Some(saved) if self.origin_ids.is_some() => {
                    text(saved, kept.own[kept.measured + number])
                }
                _ => text(ids, *row).map(|name| copy_name(&name, number)),
            };
            names.push(name.ok_or("sample_ids must be text or whole numbers")?);
        }
        check_copy_names(&names, kept.measured)?;
        Ok(names)
    }

    /// The row of the dataset that each row copies.
    fn copy_places(
        &self,
        ids: &Codes,
        names: &[String],
        kept: &Kept,
    ) -> Result<Option<std::sync::Arc<[u32]>>> {
        if self.copies.is_empty() {
            return Ok(None);
        }
        let mut places = vec![NONE; ids.rows().len()];
        let (own, copied) = kept.cells.split_at(kept.measured);
        (0..)
            .zip(own)
            .for_each(|(place, row)| places[*row as usize] = place);
        let mut copies = vec![NONE; kept.measured];
        for (name, row) in names[kept.measured..].iter().zip(copied) {
            let place = places[*row as usize];
            if place == NONE {
                let row = ids.text(*row as usize).unwrap_or_default();
                return Err(format!("`{name}` is a copy of `{row}`, which is not a sample of the dataset: a copy can only train a model with a measured row"));
            }
            copies.push(place);
        }
        Ok(Some(copies.into()))
    }
}

/// The sample of a row apart: a transfer method refuses those that the run has too. A declared sample
/// id names the sample of a single scan too, and the run can have it under the number of its row.
fn samples_apart<'a>(
    samples: Option<&'a Codes>,
    ids: &'a Codes,
    origins: &'a Codes,
    kept: &Kept,
) -> impl Fn(u32) -> &'a str {
    let mut first = HashMap::new();
    if let Some(samples) = samples {
        for row in &kept.cells[..kept.measured] {
            first.entry(samples.rows()[*row as usize]).or_insert(*row);
        }
    }
    move |row| {
        let sample = samples.map_or(NONE, |samples| samples.rows()[row as usize]);
        let found = match sample {
            NONE => origins.text(row as usize),
            sample => ids.text(*first.get(&sample).unwrap_or(&row) as usize),
        };
        found.or(ids.text(row as usize)).unwrap_or_default()
    }
}

#[cfg(test)]
#[path = "build_tests.rs"]
mod tests;
