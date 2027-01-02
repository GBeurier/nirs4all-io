// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The names, the samples, the units and the groups of the rows. They stay with their rows: a
//! metadata column only gives them to new rows, until the user corrects it or declares another one.
use std::collections::HashSet;

use dag_ml_data_core::{Codes, NONE};

use super::message::counts;
use super::{cells_of, DatasetView};
use crate::dataset::append::joined_codes;
use crate::dataset::given::{of_one_kind, GivenGroups};
use crate::dataset::given_labels::block_labels;
use crate::dataset::types::*;
use crate::dataset_view::copy_name;
use crate::public_dataset::row_numbers;

/// The text of each row.
pub(super) fn texts_of(codes: &Codes) -> Vec<Option<Name>> {
    let word = |code: &u32| codes.words().get(*code as usize).cloned();
    codes.rows().iter().map(word).collect()
}

/// The codes of the rows from `start` to `end`.
fn part(codes: &Codes, start: usize, end: usize) -> Codes {
    codes.at(&(start as u32..end as u32).collect::<Vec<_>>())
}

impl DatasetView {
    /// The name of each row for the host.
    pub(super) fn ids(&self) -> Column {
        match &self.rows.sample_ids {
            _ if self.positions_as_ids && self.rows.numbered_rows => counts(0..self.len()),
            Some(names) => Column::Text(names.clone()),
            None => counts([]),
        }
    }

    /// Name the rows that have no name: as in a metadata column, or else by their numbers.
    pub(super) fn name_rows(&mut self) -> Result<()> {
        let names = self.rows.row_names(self.originals())?;
        if self.rows.sample_ids.is_some() {
            return Ok(());
        }
        self.rows.identity.sample_id = self.rows.sample_name_column().cloned();
        self.rows.numbered_rows = names.is_none();
        let numbers = || Codes::of(row_numbers(self.originals()).iter().map(Some));
        let names = names.unwrap_or_else(numbers);
        let copies = self.rows.copies.iter().enumerate();
        let copies = copies.map(|(number, row)| {
            let row = names.text(*row as usize).unwrap_or_default();
            Some(copy_name(row, number))
        });
        let copies = Codes::of(copies);
        self.rows.sample_ids = Some(joined_codes(&names, &copies));
        Ok(())
    }

    /// The rows from `start` to `end` have new metadata: those that nobody named take the name that
    /// it gives.
    pub(super) fn name_added_rows(&mut self, start: usize, end: usize) -> Result<()> {
        if start == 0 && self.rows.numbered_rows {
            self.rows.sample_ids = None;
            return self.name_rows();
        }
        let identity = &self.rows.identity;
        let sample = identity.sample_id.as_ref();
        let sample = sample.filter(|_| !self.rows.numbered_rows);
        let column = identity.observation_id.as_ref().or(sample);
        let column = column.and_then(|name| self.rows.metadata.get(name));
        let (Some(column), Some(ids)) = (column, &self.rows.sample_ids) else {
            return Ok(());
        };
        let given = column.texts();
        let mut names = texts_of(ids);
        let mut repetitions = self.rows.repetition_ids.as_ref().map(texts_of);
        let known = names.iter().take(start).flatten().cloned();
        let mut known = known.collect::<HashSet<_>>();
        for row in start..end.min(names.len()) {
            let Some(name) = given.words().get(given.rows()[row] as usize) else {
                continue;
            };
            if known.insert(name.clone()) {
                names[row] = Some(name.clone());
                if let Some(repetitions) = &mut repetitions {
                    repetitions[row] = Some(name.clone());
                }
            }
        }
        self.rows.sample_ids = Some(Codes::of(names));
        self.rows.repetition_ids = repetitions.map(Codes::of);
        Ok(())
    }

    /// Label the measured rows from `start`, and every row for a declaration without labels yet.
    ///
    /// # Errors
    /// When the dataset has no longer a column that gives labels to these rows.
    pub(super) fn label(&mut self, start: usize) -> Result<()> {
        let rows = &self.rows;
        let sample = rows.sample_column();
        if sample.is_some_and(|name| !rows.metadata.contains_key(name)) {
            return Ok(());
        }
        let Some(ids) = rows.sample_ids.clone() else {
            return Ok(());
        };
        // The next scan can be the first repeat of a named sample.
        let named = rows.identity.sample_id.as_ref();
        let sample = sample.or(named.filter(|_| rows.origin_ids.is_some()));
        let origins = self.labels(rows.origin_ids.as_ref(), sample, start, Some(&ids))?;
        let column = rows.independent_unit_ids.as_ref();
        let units = (rows.unit_ids.is_some() || column.is_some())
            .then(|| self.labels(rows.unit_ids.as_ref(), column, start, Some(&ids)));
        let column = rows.group_column();
        let declared = rows.group_ids.is_some() || rows.groups.is_some() || column.is_some();
        let groups = declared.then(|| self.labels(rows.group_ids.as_ref(), column, start, None));
        let (units, groups) = (units.transpose()?, groups.transpose()?);

        let rows = &mut self.rows;
        rows.origin_ids = Some(origins);
        rows.unit_ids = units;
        rows.group_ids = groups;
        if rows.independent_unit_ids.is_some() {
            rows.repetition_ids.get_or_insert(ids);
        }
        Ok(())
    }

    /// The `saved` labels, with new ones for the measured rows from `start`. A copy has the label
    /// of its original. A row without a label is alone when `alone` gives the names of the rows, and
    /// otherwise in one block with those of its partition.
    fn labels(
        &self,
        saved: Option<&Codes>,
        column: Option<&String>,
        start: usize,
        alone: Option<&Codes>,
    ) -> Result<Codes> {
        let count = self.originals();
        let start = saved.map_or(0, |_| start.min(count));
        let mut labels = match saved {
            Some(saved) if start == count => saved.clone(),
            _ => {
                let cells = match (column, alone, &self.rows.groups) {
                    (Some(name), ..) => Some(self.rows.column(name)?.clone()),
                    (None, None, Some(GivenGroups::Rows(cells))) => Some(of_one_kind(cells)),
                    _ => None,
                };
                let made = match (cells, alone) {
                    (None, Some(names)) => names.clone(),
                    (cells, alone) => {
                        let cells = cells.unwrap_or_else(|| counts([]));
                        let cells = cells_of(&cells, &(0..count).collect::<Vec<_>>());
                        let name = column.map_or("groups", String::as_str);
                        block_labels(&cells, name, &self.measured_parts(), alone).0
                    }
                };
                let own = saved.map(|saved| part(saved, 0, start));
                let own = own.unwrap_or_else(|| Codes::of([None::<&str>; 0]));
                joined_codes(&own, &part(&made, start, count))
            }
        };
        let copies = &self.rows.copies[labels.rows().len() - count..];
        if !copies.is_empty() {
            labels = joined_codes(&labels, &labels.at(copies));
        }
        Ok(labels)
    }

    /// Leave the labels that this column gave: it has other cells now.
    pub(super) fn forget_labels(&mut self, column: &str) {
        let rows = &self.rows;
        let gives = |declared: Option<&String>| declared.is_some_and(|name| name == column);
        let origins = gives(rows.sample_column()) || gives(rows.identity.sample_id.as_ref());
        let units = gives(rows.independent_unit_ids.as_ref());
        let groups = gives(rows.group_column());
        let rows = &mut self.rows;
        for (lost, labels) in [
            (origins, &mut rows.origin_ids),
            (units, &mut rows.unit_ids),
            (groups, &mut rows.group_ids),
        ] {
            if lost {
                *labels = None;
            }
        }
    }

    /// The number of different samples among the first `count` rows.
    pub(super) fn samples_before(&self, count: usize) -> usize {
        let labels = self.rows.origin_ids.as_ref().map(Codes::rows);
        let labels = labels.unwrap_or_default().iter().take(count);
        labels
            .filter(|code| **code != NONE)
            .collect::<HashSet<_>>()
            .len()
    }
}

#[cfg(test)]
#[path = "labels_tests.rs"]
mod tests;
