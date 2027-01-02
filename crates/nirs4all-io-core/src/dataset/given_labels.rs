// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The names, the samples and the groups of given rows, and what the user must know of them.
use std::collections::HashSet;

use dag_ml_data_core::{Codes, NONE};

use super::given::GivenRows;
use super::types::*;
use crate::dataset_rows::{unlabelled_rows, unnamed_rows};
use crate::infer::identity::names_samples;
use crate::public_dataset::is_reserved;
use crate::pyfmt::py_repr_str;

/// The number of rows with each word.
fn count_words(codes: &Codes, rows: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut counts = vec![0; codes.words().len()];
    for row in rows {
        if let Some(count) = counts.get_mut(codes.rows()[row] as usize) {
            *count += 1;
        }
    }
    counts
}

/// The first row with the word of a row before it.
fn first_repeated(codes: &Codes) -> Option<usize> {
    let mut seen = vec![false; codes.words().len()];
    codes.rows().iter().position(|code| {
        let seen = seen.get_mut(*code as usize);
        seen.is_some_and(|seen| std::mem::replace(seen, true))
    })
}

/// The label of each row, and a warning for the training rows that have none.
///
/// Nobody knows the group of a row without a label. The rows of one partition without it are one
/// block, or each one is alone when `alone` gives the names of the rows.
pub(super) fn block_labels(
    cells: &Column,
    name: &str,
    partitions: &Codes,
    alone: Option<&Codes>,
) -> (Codes, Option<String>) {
    let labels = cells.texts();
    if !labels.rows().contains(&NONE) {
        return (labels, None);
    }
    // The validation rows and the training rows are one partition for the samples and the groups.
    let blocks = partitions.words().iter().map(|part| match &**part {
        "val" => format!("train rows without {name}"),
        part => format!("{part} rows without {name}"),
    });
    let blocks = blocks.collect::<Vec<_>>();
    let parts = partitions.rows();
    let label = |row: usize| match (labels.text(row), alone) {
        (Some(label), _) => label.to_owned(),
        (None, Some(names)) => {
            format!("{} without {name}", names.text(row).unwrap_or_default())
        }
        (None, None) => blocks[parts[row] as usize].clone(),
    };
    let filled = Codes::of((0..parts.len()).map(|row| Some(label(row))));
    let trains = partitions.words().iter();
    let trains = trains.map(|part| matches!(&**part, "train" | "val"));
    let trains = trains.collect::<Vec<_>>();
    let training = (0..parts.len()).filter(|row| trains[parts[*row] as usize]);
    let (named, unknown): (Vec<_>, Vec<_>) = training.partition(|row| labels.rows()[*row] != NONE);
    let warning = (!unknown.is_empty()).then(|| {
        unlabelled_rows(unknown.len(), named.len() + unknown.len(), name)
            + " The folds keep them together as one block, but can separate them from labelled rows of the same sample or group. Fill in the labels, or remove these rows."
    });
    (filled, warning)
}

/// A warning when a name of `column` is in the training rows and in other rows. Each row is a sample of
/// its own when no partition has a name twice, and the same name can still be in two partitions.
pub(super) fn shared_names(cells: &Column, column: &str, partitions: &Codes) -> Option<String> {
    let side = partitions.words().iter().map(|part| match &**part {
        "train" => Some(0),
        "val" | "test" | "predict" => Some(1),
        _ => None,
    });
    let side = side.collect::<Vec<_>>();
    let names = cells.texts();
    let mut sides = vec![[false; 2]; names.words().len()];
    for (name, part) in names.rows().iter().zip(partitions.rows()) {
        if let (Some(sides), Some(side)) = (sides.get_mut(*name as usize), side[*part as usize]) {
            sides[side] = true;
        }
    }
    let shared = sides.iter().filter(|sides| **sides == [true; 2]).count();
    (shared > 0).then(|| {
        format!(
            "{shared} name(s) of {} are in the training data and in the test or validation data. If they are the same samples, the scores are too good. If the numbers restart in each file, the scores are right.",
            py_repr_str(column)
        )
    })
}

impl GivenRows {
    /// The name of each measured row, or none when the user gave none.
    ///
    /// # Errors
    /// When the names are not one for each row, or when a row has none.
    pub(super) fn row_names(&self, measured: usize) -> Result<Option<Codes>> {
        let Some(own) = &self.sample_ids else {
            let sample_id = "sample_id".to_owned();
            let identity = [&self.identity.observation_id, &self.identity.sample_id];
            let columns = identity.into_iter().flatten().chain([&sample_id]);
            let names = columns.filter_map(|column| Some(self.metadata.get(column)?.texts()));
            let mut names = names.filter(|names| {
                names.rows().len() == measured
                    && !names.rows().contains(&NONE)
                    && first_repeated(names).is_none()
            });
            return Ok(names.next());
        };
        let count = measured + self.copies.len();
        if own.rows().len() != count {
            return Err(unnamed_rows(count, own.rows().len()));
        }
        let own = own.at(&(0..measured as u32).collect::<Vec<_>>());
        let blank = own.words().iter().map(|name| name.trim().is_empty());
        let blank = blank.collect::<Vec<_>>();
        let unnamed = |code: &&u32| blank.get(**code as usize).is_none_or(|blank| *blank);
        let unnamed = own.rows().iter().filter(unnamed).count();
        if unnamed > 0 {
            return Err(format!("{unnamed} of {measured} rows have no sample id: give one to each row, or leave `sample_ids` out"));
        }
        if let Some(name) = first_repeated(&own).and_then(|row| own.text(row)) {
            return Err(format!("the sample id {} is on several rows: each row needs its own. For several scans of one sample, name the metadata column of the samples in `repetition`", py_repr_str(name)));
        }
        Ok(Some(own))
    }

    /// What a user reads whose columns have a name that the dataset keeps for itself.
    pub(super) fn reserved_columns(&self) -> Vec<String> {
        let reserved = self.metadata.keys().filter(|name| is_reserved(name));
        reserved.map(|column| format!("The metadata column `{column}` is left out: the dataset record keeps this name for itself. Rename the column to read it.")).collect()
    }

    /// What a user reads who gives names in `sample_ids` and others in the column `sample_id`.
    pub(super) fn ignored_names(&self) -> Option<String> {
        let cells = self.metadata.get("sample_id")?.texts();
        let names = match self.identity.sample_id.as_deref() {
            Some("sample_ids") => self.metadata.get("sample_ids")?.texts(),
            None if !self.numbered_rows => self.sample_ids.clone()?,
            _ => return None,
        };
        let differs = (0..cells.rows().len()).any(|row| names.text(row) != cells.text(row));
        differs.then(|| {
            "The names in `sample_ids` take precedence over the metadata column `sample_id`.".into()
        })
    }

    /// What a user reads whose column of sample names misses some: every row then has a number.
    pub(super) fn rows_without_a_name(&self) -> Option<String> {
        let column = self.sample_name_column()?;
        let names = self.metadata.get(column)?.texts();
        let rows = names.rows().len();
        let missing = names.rows().iter().filter(|code| **code == NONE).count();
        let one_each = first_repeated(&names).is_none();
        (0 < missing && missing < rows && one_each).then(|| {
            format!(
                "{missing} of {rows} rows have no name in {} (an empty cell, or `nan`), so the rows have the numbers s0, s1, … and not the other names. Name each row to keep the names.",
                py_repr_str(column)
            )
        })
    }

    /// What a user reads whose training rows share names in a column such as `Sample_ID` or `ID`,
    /// when nothing says what these names are: the folds do not read the column.
    pub(super) fn undeclared_scans(&self, partitions: &Codes) -> Option<String> {
        let known = [self.group_column(), self.sample_name_column()];
        let train = partitions.word("train")?;
        let parts = partitions.rows();
        for (column, cells) in &self.metadata {
            if !names_samples(column) || known.contains(&Some(column)) {
                continue;
            }
            let training = (0..parts.len()).filter(|row| parts[*row] == train);
            let mut scans = count_words(&cells.texts(), training);
            scans.retain(|count| *count > 0);
            let repeated = scans.iter().filter(|count| **count > 1).count();
            if repeated > 0 && scans.len() > 1 {
                return Some(format!("{repeated} of {} names of the column {shown} are on several training rows, and nothing says what this column is: the folds can put rows of one name in the training part and in the validation part, and the score is then too good if they are scans of one sample. Write `repetition` with {shown} if they are, or as false if they are not.", scans.len(), shown = py_repr_str(column)));
            }
        }
        None
    }
}

/// Refuse a name of a copy that another row has.
pub(super) fn check_copy_names(names: &[String], measured: usize) -> Result<()> {
    let (own, copies) = names.split_at(measured);
    if copies.is_empty() {
        return Ok(());
    }
    let mut known = own.iter().collect::<HashSet<_>>();
    match copies.iter().find(|name| !known.insert(*name)) {
        Some(name) => Err(format!(
            "The sample name {} is the one that a copy of a row gets: write another one.",
            py_repr_str(name)
        )),
        None => Ok(()),
    }
}
