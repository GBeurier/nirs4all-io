// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The entry check of the rows: no sample, group or unit is on two sides of a validation. It reads
//! codes, so that a change of the rows can run it again.
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use dag_ml_data_core::{Codes, NONE};

use super::check::{check_whole, first_blank, first_rows};
use super::types::*;
use crate::dataset_rows::unlabelled_rows;

const LOST_GROUP: &str = "Group IDs must be non-empty strings or finite numbers";

/// Check the rows and their labels, and give the warnings. Labels that say nothing leave the rows,
/// and the rows without a group get one.
pub(super) fn check_rows(data: &mut Dataset) -> Result<Vec<String>> {
    check_labels(&data.rows)?;
    let mut warnings = Vec::new();
    warnings.extend(complete(&mut data.rows));
    let data = &*data;
    let sides = Sides::of(&data.rows);
    check_copies(data)?;
    sides.check_folds(&data.rows)?;
    check_listed_folds(data, &sides)?;
    check_repetitions(&data.rows)?;
    let parent = data.parent.as_ref();
    if parent.is_some_and(|parent| parent.rows.len() != data.len()) {
        return Err("The parent needs one place for each row".into());
    }
    warnings.extend(shared_groups(&data.rows));
    Ok(warnings)
}

/// Check that each label is there once for each row and can be a name.
fn check_labels(rows: &Rows) -> Result<()> {
    if let Some(name) = rows.names.repeated() {
        return Err(format!("Duplicate identities: '{name}'"));
    }
    let count = rows.len();
    let partitions = &rows.partitions;
    if partitions.rows().len() != count {
        return Err("Partition shape mismatch".into());
    }
    let known = ["train", "val", "test", "predict"];
    let mut words = used_words(partitions);
    if partitions.rows().contains(&NONE) || words.any(|word| !known.contains(&word)) {
        return Err("Invalid partition".into());
    }
    let folds = rows.folds.as_ref();
    let whole = |codes: &Codes| codes.rows().len() == count;
    if !rows.origins.as_ref().is_none_or(whole)
        || !folds.is_none_or(|folds| whole(folds) && first_blank(folds).is_none())
    {
        return Err("Origin/fold alignment mismatch".into());
    }
    if let Some(origins) = &rows.origins {
        check_words("origin id", origins)?;
    }
    if let Some(groups) = &rows.groups {
        check_groups(groups, count)?;
    }
    if rows.repetitions.is_some() && rows.units.is_none() {
        return Err("repetition_ids require independent_unit_ids".into());
    }
    for (label, codes) in [
        ("independent_unit_ids", &rows.units),
        ("repetition_ids", &rows.repetitions),
    ] {
        let Some(codes) = codes else { continue };
        if codes.rows().len() != count {
            return Err(format!("{label} shape mismatch"));
        }
        if codes.rows().contains(&NONE) {
            return Err(format!(
                "{label}: Nonempty string identities required, got null"
            ));
        }
        check_words("id", codes).map_err(|why| format!("{label}: {why}"))?;
    }
    if rows
        .copies
        .as_ref()
        .is_some_and(|copies| copies.len() != count)
    {
        return Err("copy_of needs one sample ID or null for each sample".into());
    }
    Ok(())
}

/// The words that a row has.
fn used_words(codes: &Codes) -> impl Iterator<Item = &str> {
    let words = codes.words().iter().zip(first_rows(codes));
    words.filter_map(|(word, row)| (row != NONE).then_some(&**word))
}

fn check_words(kind: &str, codes: &Codes) -> Result<()> {
    used_words(codes).try_for_each(|word| check_name(kind, word))
}

fn check_groups(groups: &Column, count: usize) -> Result<()> {
    if groups.len() != count {
        return Err("Group shape mismatch".into());
    }
    let named = match groups {
        Column::Numbers(cells, whole) => {
            check_whole("group", cells, *whole)?;
            !cells.iter().any(|cell| cell.is_infinite())
        }
        Column::Text(cells) => first_blank(cells).is_none(),
        Column::Mixed(cells) => cells.iter().all(|cell| match cell {
            Cell::None => true,
            Cell::Number(number, _) => number.is_finite(),
            Cell::Text(text) => !text.trim().is_empty(),
            Cell::Bool(_) => false,
        }),
        Column::Bools(_) => false,
    };
    if !named {
        return Err(LOST_GROUP.into());
    }
    match groups {
        Column::Text(cells) => check_words("group id", cells),
        _ => Ok(()),
    }
}

/// Take out the labels that say nothing, and name the sample and the group of every row. Gives the
/// warning for the training rows that had no group.
fn complete(rows: &mut Rows) -> Option<String> {
    let nowhere = |codes: &[u32]| codes.iter().all(|code| *code == NONE);
    if rows.copies.as_ref().is_some_and(|copies| nowhere(copies)) {
        rows.copies = None;
    }
    if rows
        .folds
        .as_ref()
        .is_some_and(|folds| nowhere(folds.rows()))
    {
        rows.folds = None;
    }
    if let Some(origins) = &rows.origins {
        let own = |row: usize| rows.origin(row) == rows.names[row].as_str();
        if (0..rows.len()).all(own) {
            rows.origins = None;
        } else if origins.rows().contains(&NONE) {
            let every = (0..rows.len()).map(|row| Some(rows.origin(row)));
            rows.origins = Some(Codes::of(every));
        }
    }
    let groups = rows.groups.as_ref()?;
    if (0..rows.len()).all(|row| groups.has(row)) {
        return None;
    }
    // Nobody knows the group of these rows, so those of one side stay together.
    let blocks = rows.partitions.words().iter().map(|part| match &**part {
        "val" => "train rows without groups".to_owned(),
        part => format!("{part} rows without groups"),
    });
    let blocks = blocks.collect::<Vec<_>>();
    let texts = groups.texts();
    let parts = rows.partitions.rows();
    let label = |row: usize| texts.text(row).unwrap_or(&blocks[parts[row] as usize]);
    let labels = Codes::of((0..rows.len()).map(|row| Some(label(row))));
    let trains = in_partition(rows, "train");
    let training = (0..rows.len()).filter(|row| trains(*row));
    let (named, unknown): (Vec<_>, Vec<_>) = training.partition(|row| groups.has(*row));
    let warning = (!unknown.is_empty()).then(|| {
        unlabelled_rows(unknown.len(), named.len() + unknown.len(), "groups")
            + " The folds keep them together as one block, but can separate them from labelled rows of the same sample or group. Fill in the labels, or remove these rows."
    });
    rows.groups = Some(Column::Text(labels));
    warning
}

/// Whether a row is in exactly this partition.
fn in_partition<'a>(rows: &'a Rows, name: &str) -> impl Fn(usize) -> bool + Copy + 'a {
    let code = rows.partitions.word(name);
    let parts = rows.partitions.rows();
    move |row| Some(parts[row]) == code
}

/// The group of each row, where a number has the text that JSON gives it.
pub(super) fn group_codes(groups: &Column) -> Codes {
    let Column::Numbers(cells, whole) = groups else {
        return groups.texts();
    };
    let (mut words, mut known) = (Vec::new(), HashMap::new());
    let codes = cells.iter().map(|cell| {
        // Minus zero is zero.
        let number = cell + 0.0;
        if number.is_nan() {
            return NONE;
        }
        *known.entry(number.to_bits()).or_insert_with(|| {
            words.push(Cell::Number(number, *whole).json().to_string());
            words.len() as u32 - 1
        })
    });
    let codes = codes.collect::<Arc<[u32]>>();
    Codes::new(words, codes).expect("each number has its own text")
}

/// Where each row is: with the training rows, in `test` or in `predict`, and in which fold.
struct Sides(Vec<(u8, u32)>);

impl Sides {
    fn of(rows: &Rows) -> Self {
        // The run decides what the validation rows are. It refuses a training part without the
        // other rows of a sample, so a sample can have rows in both here.
        let sides = rows.partitions.words().iter().map(|part| match &**part {
            "test" => 1,
            "predict" => 2,
            _ => 0,
        });
        let sides = sides.collect::<Vec<u8>>();
        let folds = rows.folds.as_ref().map(Codes::rows);
        let side = |(row, part): (usize, &u32)| {
            let fold = folds.map_or(NONE, |folds| folds[row]);
            (sides[*part as usize], fold)
        };
        Self(
            rows.partitions
                .rows()
                .iter()
                .enumerate()
                .map(side)
                .collect(),
        )
    }

    /// The first text with rows at two places.
    fn crossing<'a>(&self, codes: &'a Codes, read: impl Fn(usize) -> bool) -> Option<&'a str> {
        let mut places = vec![None; codes.words().len()];
        let mut rows = (0..self.0.len()).filter(|row| read(*row));
        let found = rows.find(|row| {
            let place = self.0[*row];
            let first = places.get_mut(codes.rows()[*row] as usize);
            first.is_some_and(|first| *first.get_or_insert(place) != place)
        });
        codes.text(found?)
    }

    /// Check the folds that the rows name, and that no sample, group or unit is at two places.
    fn check_folds(&self, rows: &Rows) -> Result<()> {
        let trains = in_partition(rows, "train");
        let has_fold = |row: &usize| self.0[*row].1 != NONE;
        if (0..rows.len()).any(|row| has_fold(&row) && !trains(row)) {
            return Err("Only training samples can declare folds".into());
        }
        let crossing = |codes: &Option<Codes>| {
            let codes = codes.as_ref()?;
            self.crossing(codes, |_| true).map(str::to_owned)
        };
        if crossing(&rows.origins).is_some() {
            return Err("An origin cannot cross partitions or folds".into());
        }
        // A group can also have rows outside the training data.
        let groups = rows.groups.as_ref().map(group_codes);
        if groups.is_some_and(|groups| self.crossing(&groups, trains).is_some()) {
            return Err("A group/independent unit cannot cross partitions or folds".into());
        }
        if let Some(unit) = crossing(&rows.units) {
            return Err(format!(
                "An independent unit cannot cross partitions or folds: '{unit}'"
            ));
        }
        let mut training = (0..rows.len()).filter(|row| trains(*row));
        if rows.folds.is_some() && !training.all(|row| has_fold(&row)) {
            return Err("Every training row must declare a fold when CV folds are supplied".into());
        }
        Ok(())
    }
}

/// A copy trains with the row that it copies and has its target. It is never validated or tested.
fn check_copies(data: &Dataset) -> Result<()> {
    let rows = &data.rows;
    let Some(copies) = &rows.copies else {
        return Ok(());
    };
    let fold = |row: usize| rows.folds.as_ref().map(|folds| folds.rows()[row]);
    for row in 0..rows.len() {
        let Some(place) = rows.copied(row) else {
            continue;
        };
        let id = &rows.names[row];
        if place >= rows.len() {
            return Err(format!("`{id}` is a copy of `{place}`, which is not a sample of the dataset: a copy can only train a model with a measured row"));
        }
        let what = format!("`{id}` is a copy of `{}`", rows.names[place]);
        if copies[place] != NONE {
            return Err(format!("{what}, which is a copy too: a copy can only train a model with the row that was measured"));
        }
        let mut both = [row, place].into_iter();
        if let Some(row) = both.find(|row| rows.partition(*row) != "train") {
            return Err(format!(
                "{what}, and a copy can only train a model: `{}` is in the partition `{}`",
                rows.names[row],
                rows.partition(row)
            ));
        }
        if rows.origin(row) != rows.origin(place) {
            return Err(format!("{what} and has another origin"));
        }
        if fold(row) != fold(place) {
            return Err(format!(
                "{what} and has another fold: write the fold of the row"
            ));
        }
        let mut targets = data.target.iter().flat_map(|target| &target.columns);
        if targets.any(|cells| cells.cell(row) != cells.cell(place)) {
            return Err(format!("{what} and has another target"));
        }
    }
    Ok(())
}

/// Check that the listed folds have training rows only, and that each one keeps the rows of a
/// sample and of a unit on one side.
fn check_listed_folds(data: &Dataset, sides: &Sides) -> Result<()> {
    let count = data.len();
    for (number, fold) in data.listed_folds.iter().enumerate() {
        let rows = || fold.train.iter().chain(&*fold.validation);
        let lost = rows().filter(|row| **row as usize >= count);
        let lost = lost.collect::<BTreeSet<_>>();
        if let Some(first) = lost.first() {
            return Err(format!("The fold {number} attached to the dataset has {} rows that the dataset does not have, as {first}: write the names of its samples, or their numbers when they have no names.", lost.len()));
        }
        let apart = rows().filter(|row| sides.0[**row as usize].0 != 0);
        let apart = apart.map(|row| &data.rows.names[*row as usize]);
        let apart = apart.collect::<BTreeSet<_>>();
        if let Some(first) = apart.first() {
            return Err(format!("The fold {number} attached to the dataset has {} rows of the partition `test` or `predict`, as {first}. A fold has training rows only.", apart.len()));
        }
        // A row without a declared sample is its own.
        let sample = |row: &u32| match &data.rows.origins {
            Some(origins) => origins.rows()[*row as usize],
            None => *row,
        };
        if separated(fold, count, sample).is_some() {
            return Err("An origin cannot cross partitions or folds".into());
        }
        let Some(units) = &data.rows.units else {
            continue;
        };
        if let Some(row) = separated(fold, count, |row| units.rows()[*row as usize]) {
            return Err(format!(
                "An independent unit cannot cross partitions or folds: '{}'",
                units.text(row).unwrap_or_default()
            ));
        }
    }
    Ok(())
}

/// The first validation row with the code of a training row of the fold.
fn separated(fold: &ListedFold, rows: usize, code: impl Fn(&u32) -> u32) -> Option<usize> {
    let mut codes = HashSet::with_capacity(rows);
    codes.extend(fold.train.iter().map(&code));
    let mut validation = fold.validation.iter();
    let row = validation.find(|row| codes.contains(&code(row)))?;
    Some(*row as usize)
}

/// A unit that was measured several times has a name for each time.
fn check_repetitions(rows: &Rows) -> Result<()> {
    let Some(units) = &rows.units else {
        return Ok(());
    };
    let repetitions = rows.repetitions.as_ref().map(Codes::rows);
    let mut measured = (0..rows.len()).filter(|row| rows.copied(*row).is_none());
    let mut seen = HashSet::with_capacity(rows.len());
    let time = |row: usize| repetitions.map_or(NONE, |names| names[row]);
    if !measured.all(|row| seen.insert((units.rows()[row], time(row)))) {
        return Err("Repeated units need distinct repetition_ids".into());
    }
    Ok(())
}

/// Warn about groups that have rows in the training and in the test partition.
fn shared_groups(rows: &Rows) -> Option<String> {
    let groups = group_codes(rows.groups.as_ref()?);
    let mut parts = vec![[false; 2]; groups.words().len()];
    let [trains, tests] = ["train", "test"].map(|name| in_partition(rows, name));
    for (row, group) in groups.rows().iter().enumerate() {
        let sides = &mut parts[*group as usize];
        sides[0] |= trains(row);
        sides[1] |= tests(row);
    }
    let shared = parts.iter().filter(|parts| **parts == [true; 2]).count();
    (shared > 0).then(|| format!("{shared} group(s) are in both the training and the test partition. The folds keep each group together, but the test score measures new samples of known groups, not new groups."))
}

#[cfg(test)]
#[path = "check_rows_tests.rs"]
mod tests;
