// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The rows of another dataset after those of a dataset. The blocks of numbers of both are shared.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use dag_ml_data_core::{Codes, Numbers, NONE};
use indexmap::IndexMap;

use super::check::CheckedDataset;
use super::source::cells_at;
use super::types::*;
use crate::dataset_rows::UNNAMED_SOURCE;

/// What an addition of rows did with their names.
#[derive(Clone, Debug)]
pub struct Appended {
    /// The places of the new rows.
    pub rows: Range<usize>,
    /// The other name of each row of the dataset that made room for a name of the new rows.
    pub moved: BTreeMap<String, String>,
}

impl CheckedDataset {
    /// Add the rows of another dataset, in `partition`. They have the sources of this one and take
    /// its bands and its targets. A row without a group or a unit is one by itself, and a metadata
    /// column that one side lacks is empty there. Rows that nobody named get the name of `label`
    /// before their number. When the user gave one of the new rows a name that is also a number of
    /// this dataset, the row of this number gets another one. The result has no parent.
    ///
    /// # Errors
    /// When a name is in both datasets, when the sources or the targets do not match, and those of
    /// [`Dataset::check`].
    pub fn append(
        &self,
        other: &Self,
        partition: &str,
        label: &str,
        warnings: &mut Vec<String>,
    ) -> Result<(Self, Appended)> {
        let both = joined(self, other, partition, label, warnings);
        let (data, moved) = both.map_err(|error| format!("`{label}`: {error}"))?;
        let appended = Appended {
            rows: self.len()..data.len(),
            moved,
        };
        Ok((self.changed(data)?, appended))
    }
}

fn joined(
    data: &Dataset,
    more: &Dataset,
    partition: &str,
    label: &str,
    warnings: &mut Vec<String>,
) -> Result<(Dataset, BTreeMap<String, String>)> {
    let (rows, moved) = joined_rows(&data.rows, &more.rows, partition, label)?;
    let joined = Dataset {
        rows,
        sources: joined_sources(&data.sources, &more.sources, warnings)?,
        target: joined_target(data, more, warnings)?,
        metadata: joined_metadata(data, more),
        parent: None,
        ..data.clone()
    };
    Ok((joined, moved))
}

fn joined_rows(
    data: &Rows,
    more: &Rows,
    partition: &str,
    label: &str,
) -> Result<(Rows, BTreeMap<String, String>)> {
    let own = data.names.iter().map(SampleName::as_str);
    let own = own.collect::<Vec<_>>();
    let all_numbered = more.unnamed == Unnamed::All;
    let numbers = more.names.iter().map(SampleName::as_str);
    let numbers = numbers.collect::<Vec<_>>();
    let new = match all_numbered {
        true => other_numbers(&numbers, label, &own.iter().copied().collect()),
        false => numbers.iter().map(|name| (*name).to_owned()).collect(),
    };
    let unnamed = match all_numbered {
        true => (0..more.len() as u32).collect(),
        false => more.unnamed_rows(),
    };

    // A sample that is known by the number of its row follows it.
    let followed = match all_numbered {
        true => more.unnamed_rows(),
        false => Vec::new(),
    };
    let followed = followed.iter().map(|row| *row as usize);
    let followed = followed.map(|row| (numbers[row].to_owned(), new[row].clone()));
    let followed = followed.collect::<BTreeMap<_, _>>();

    // A name that the user gave stays, and a number with the same text makes room for it.
    let of_user = |rows: &[u32], count: usize| {
        let mut named = vec![true; count];
        rows.iter().for_each(|row| named[*row as usize] = false);
        named
    };
    let own_unnamed = data.unnamed_rows();
    let named = [
        of_user(&own_unnamed, data.len()),
        of_user(&unnamed, more.len()),
    ];
    let places = data.places(new.iter().map(String::as_str));
    let mut clash = Vec::new();
    for (row, place) in places.into_iter().enumerate() {
        if place == NONE {
            continue;
        }
        if named[0][place as usize] || !named[1][row] {
            return Err(format!("the row `{}` is also in the dataset", new[row]));
        }
        clash.push(new[row].as_str());
    }
    let taken = own.iter().copied().chain(new.iter().map(String::as_str));
    let other = other_numbers(&clash, "dataset", &taken.collect());
    let moved = clash.iter().map(|name| (*name).to_owned()).zip(other);
    let moved = moved.collect::<BTreeMap<_, _>>();
    let own = own
        .iter()
        .map(|name| moved.get(*name).map_or(*name, String::as_str));
    let own = own.collect::<Vec<_>>();
    if more.copies.is_some() {
        return Err("it has copies of rows".into());
    }

    let new = new.iter().map(String::as_str).collect::<Vec<_>>();
    let origins = data.origins.is_some() || more.origins.is_some();
    let origins = origins.then(|| {
        let of =
            |rows: &Rows, names: &[&str], others: &BTreeMap<String, String>| match &rows.origins {
                Some(origins) => renamed(origins, others),
                None => Codes::of(names.iter().copied().map(Some)),
            };
        joined_codes(&of(data, &own, &moved), &of(more, &new, &followed))
    });
    let labels = |one: Option<Codes>, other: Option<Codes>| {
        let alone = |names: &[&str]| {
            let labels = names.iter().map(|name| Some(format!("sample {name}")));
            Codes::of(labels)
        };
        (one.is_some() || other.is_some()).then(|| {
            let one = one.unwrap_or_else(|| alone(&own));
            joined_codes(&one, &other.unwrap_or_else(|| alone(&new)))
        })
    };
    let folds = data.folds.is_some() || more.folds.is_some();
    let folds = folds.then(|| {
        let of = |rows: &Rows| {
            let none = || Codes::of(vec![None::<&str>; rows.len()]);
            rows.folds.clone().unwrap_or_else(none)
        };
        joined_codes(&of(data), &of(more))
    });
    let copies = data.copies.as_ref().map(|copies| {
        let measured = std::iter::repeat_n(NONE, more.len());
        copies.iter().copied().chain(measured).collect()
    });
    let unnamed = unnamed.iter().map(|row| data.len() as u32 + row);
    let unnamed = own_unnamed.iter().copied().chain(unnamed);
    let unnamed = unnamed.collect::<Arc<[u32]>>();
    let partitions = Codes::of(vec![Some(partition); more.len()]);
    let groups = |rows: &Rows| rows.groups.as_ref().map(Column::texts);
    let repetitions = data.repetitions.as_ref();
    let rows = Rows {
        names: sample_names(own.iter().chain(&new).copied())?,
        unnamed: match unnamed.is_empty() {
            true => Unnamed::None,
            false => Unnamed::Some(unnamed),
        },
        origins,
        partitions: joined_codes(&data.partitions, &partitions),
        folds,
        groups: labels(groups(data), groups(more)).map(Column::Text),
        units: labels(data.units.clone(), more.units.clone()),
        repetitions: labels(
            repetitions.map(|names| renamed(names, &moved)),
            more.repetitions.clone(),
        ),
        copies,
    };
    Ok((rows, moved))
}

/// The numbers of rows that nobody named with `label` before them, so that none is in `taken`.
fn other_numbers(numbers: &[&str], label: &str, taken: &HashSet<&str>) -> Vec<String> {
    let made = numbers.iter().map(|number| (*number).to_owned());
    let mut made = made.collect::<Vec<_>>();
    loop {
        for number in &mut made {
            *number = format!("{label}:{number}");
        }
        if !made.iter().any(|number| taken.contains(number.as_str())) {
            return made;
        }
    }
}

/// The codes where these texts have another one.
fn renamed(codes: &Codes, moved: &BTreeMap<String, String>) -> Codes {
    if moved.is_empty() {
        return codes.clone();
    }
    let words = codes.words().iter();
    let words = words.map(|word| moved.get(&**word).map_or(&**word, String::as_str));
    let words = words.collect::<Vec<_>>();
    let text = |code: &u32| words.get(*code as usize).copied();
    Codes::of(codes.rows().iter().map(text))
}

pub(super) fn joined_codes(one: &Codes, other: &Codes) -> Codes {
    let mut words = one.words().to_vec();
    let known = one.words().iter().map(|word| &**word).zip(0..);
    let known = known.collect::<HashMap<&str, u32>>();
    let codes = other.words().iter().map(|word| {
        let code = known.get(&**word).copied();
        code.unwrap_or_else(|| {
            words.push(Arc::clone(word));
            words.len() as u32 - 1
        })
    });
    let codes = codes.collect::<Vec<_>>();
    let more = other.rows().iter();
    let more = more.map(|code| codes.get(*code as usize).copied().unwrap_or(NONE));
    let rows = one.rows().iter().copied().chain(more);
    Codes::new(words, rows.collect::<Vec<_>>()).expect("a word of both is there once")
}

/// The cells of both columns. Columns of two kinds keep each cell as it is.
fn joined_cells(one: &Column, other: &Column) -> Column {
    match (one, other) {
        (Column::Numbers(one, whole), Column::Numbers(other, as_whole)) => {
            Column::Numbers(joined_numbers(one, other), *whole && *as_whole)
        }
        (Column::Bools(one), Column::Bools(other)) => {
            Column::Bools(one.iter().chain(other.iter()).copied().collect())
        }
        (Column::Text(one), Column::Text(other)) => Column::Text(joined_codes(one, other)),
        _ => Column::Mixed(one.cells().chain(other.cells()).collect()),
    }
}

fn joined_numbers(one: &Numbers, other: &Numbers) -> Numbers {
    [&**one, &**other].concat().into()
}

fn joined_metadata(data: &Dataset, more: &Dataset) -> IndexMap<String, Column> {
    let new = more.metadata.iter();
    let new = new.filter(|(name, _)| !data.metadata.contains_key(*name));
    let every = data.metadata.iter().chain(new);
    let column = |(name, kind): (&String, &Column)| {
        let cells = |data: &Dataset| match data.metadata.get(name) {
            Some(cells) => cells.clone(),
            None => cells_at(kind, &vec![NONE; data.len()]),
        };
        (name.clone(), joined_cells(&cells(data), &cells(more)))
    };
    every.map(column).collect()
}

/// The targets of both datasets, with the names of the first one.
fn joined_target(
    data: &Dataset,
    more: &Dataset,
    warnings: &mut Vec<String>,
) -> Result<Option<Target>> {
    let wanted = data.target_names();
    let (Some(own), Some(new)) = (&data.target, &more.target) else {
        wanted.places_in(&more.target_names(), warnings)?;
        return Ok(None);
    };
    let classes = data.task == Some(Task::Classification);
    let new = match classes && more.task.is_none() {
        true => new.with_class_labels()?,
        false => new.clone(),
    };
    let new = new.like(&wanted, warnings)?;
    let column = |(one, other): (&Column, &Column)| match (one, other) {
        // Measured values can come from a column of texts. The words among them are classes, whose
        // numbers would not be those of the training rows.
        (Column::Numbers(_, false), Column::Text(_)) if !classes => {
            let measured = other.measured();
            let mut rows = 0..other.len();
            let read = rows.all(|row| !measured[row].is_nan() || !other.has(row));
            read.then(|| joined_cells(one, &Column::of_numbers(measured)))
        }
        (Column::Text(_), Column::Text(_)) | (Column::Numbers(..), Column::Numbers(..)) => {
            Some(joined_cells(one, other))
        }
        _ => None,
    };
    let columns = own.columns.iter().zip(&new.columns).map(column);
    let columns = columns.collect::<Option<Vec<_>>>();
    Ok(Some(Target {
        columns: columns.ok_or("its target differs from that of the dataset")?,
        ..own.clone()
    }))
}

/// The sources of both datasets, found by their names, or by their order when nobody named those of
/// one side.
fn joined_sources(
    data: &[Source],
    more: &[Source],
    warnings: &mut Vec<String>,
) -> Result<Vec<Source>> {
    let names = |sources: &[Source]| {
        let names = sources.iter().map(|source| source.name.to_string());
        names.collect::<Vec<_>>()
    };
    let (first, second) = (names(data), names(more));
    let numbered = |names: &[String]| {
        let mut places = names.iter().enumerate();
        names == [UNNAMED_SOURCE] || places.all(|(i, name)| *name == format!("source_{i}"))
    };
    let order = first
        .iter()
        .map(|name| second.iter().position(|new| new == name));
    let order = order.collect::<Option<Vec<_>>>();
    if first.len() != second.len() || order.is_none() && !numbered(&first) && !numbered(&second) {
        return Err(format!("The sources {second:?} do not match {first:?}"));
    }
    let order = order.unwrap_or_else(|| (0..first.len()).collect());
    let pairs = data.iter().zip(order);
    pairs
        .map(|(own, at)| joined_source(own, &more[at], warnings))
        .collect()
}

fn joined_source(own: &Source, new: &Source, warnings: &mut Vec<String>) -> Result<Source> {
    let mut new = new.clone();
    warnings.extend(new.take_training_bands(&own.schema(), false)?);
    let sizes = |source: &Source| source.axes.iter().map(|axis| axis.size).collect::<Vec<_>>();
    let same = own.representation == new.representation && sizes(own) == sizes(&new);
    let values = same.then(|| joined_values(&own.values, &new.values));
    let values = values.flatten().ok_or_else(|| {
        format!(
            "the source `{}` has another shape than in the dataset",
            own.name
        )
    })?;
    let first = own.len() as u32;
    let lines = (0..own.rows()).map(|row| own.line(row).map_or(NONE, |line| line as u32));
    let more = (0..new.rows()).map(|row| new.line(row).map_or(NONE, |line| first + line as u32));
    Ok(Source {
        places: Places::of(lines.chain(more).collect()),
        values,
        ..own.clone()
    })
}

/// The lines of both, or none when they are of two kinds.
fn joined_values(one: &Values, other: &Values) -> Option<Values> {
    let parts = |one: &Parts, other: &Parts| {
        let blocks = one.blocks().iter().chain(other.blocks());
        Parts::new(blocks.cloned().collect::<Vec<_>>())
    };
    Some(match (one, other) {
        (Values::Numbers(one), Values::Numbers(other)) => Values::Numbers(parts(one, other)),
        (Values::Series(one), Values::Series(other)) => {
            let times = match (&one.times, &other.times) {
                (Some(one), Some(other)) => Some(joined_numbers(one, other)),
                (None, None) => None,
                _ => return None,
            };
            let start = one.points.len() as u64;
            let ends = other.offsets.iter().skip(1).map(|end| start + end);
            Values::Series(Series {
                points: parts(&one.points, &other.points),
                offsets: one.offsets.iter().copied().chain(ends).collect(),
                times,
            })
        }
        (Values::Table(one), Values::Table(other)) => {
            let columns = one.iter().zip(other.iter());
            Values::Table(
                columns
                    .map(|(one, other)| joined_cells(one, other))
                    .collect(),
            )
        }
        _ => return None,
    })
}

#[cfg(test)]
#[path = "append_tests.rs"]
mod tests;
