// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A dataset that a user still reads and edits, while the host keeps its numbers.
//!
//! A host asks questions ([`DatasetView::ask`]) and makes changes ([`DatasetView::change`]) by their
//! names. Neither reads a number of a source. [`DatasetView::dataset`] then gives the dataset of a
//! run.
use std::collections::HashMap;

use dag_ml_data_core::{Codes, NONE};
use indexmap::IndexMap;

use super::build::complete;
use super::given::{class_text, GivenFold, GivenGroups, GivenPartitions, GivenRows, GivenSource};
use super::given_target::as_read;
use super::source::cells_at;
use super::types::*;
use crate::dataset_rows::{RowAggregate, RowSource};
use crate::row_settings::Declared;
use crate::targets::{read_targets, ReadTargets};

mod ask;
mod columns;
mod declare;
mod labels;
mod message;
mod samples;
mod select;
mod signal;
mod state;

use message::nothing;

pub use message::Message;
pub use signal::{signal_request, signal_result};
pub use state::dataset_view;

/// The columns that every row has.
const INDEX: [&str; 4] = ["sample", "partition", "origin", "augmentation"];

/// The rows that a user gave so far, and the marks on them. The targets and the metadata can stop
/// before the last partitions. The marks (tags, augmentations) do not go to a run.
#[derive(Clone)]
pub struct DatasetView {
    /// The partitions are named, and no source has numbers.
    rows: GivenRows,
    /// One cell for each row, copies included.
    tags: IndexMap<String, Column>,
    /// What made each copy.
    augmentations: Vec<Name>,
    /// The sources whose signal the user declared.
    forced: Vec<bool>,
    /// The task that the targets show.
    detected: Option<&'static str>,
    /// The first row whose name can still come from new metadata.
    named: usize,
    /// The rows that nobody named have their positions for names, and not `s0`, `s1`.
    positions_as_ids: bool,
    /// The cells as the user gave them, for the metadata columns that had to change kind.
    original_cells: HashMap<String, Column>,
}

impl Default for DatasetView {
    fn default() -> Self {
        let none = Codes::of([None::<&str>; 0]);
        Self {
            rows: GivenRows {
                partitions: GivenPartitions::Named(none),
                ..GivenRows::default()
            },
            tags: IndexMap::new(),
            augmentations: Vec::new(),
            forced: Vec::new(),
            detected: None,
            named: 0,
            positions_as_ids: false,
            original_cells: HashMap::new(),
        }
    }
}

/// The cells at these rows, and none for the rows after the end of the column.
fn cells_of(column: &Column, rows: &[usize]) -> Column {
    let line = |row: &usize| match *row < column.len() {
        true => *row as u32,
        false => NONE,
    };
    cells_at(column, &rows.iter().map(line).collect::<Vec<_>>())
}

impl DatasetView {
    /// The view of these rows, in the order of their partitions. The second value has the row of
    /// the matrices of each row, or none when they are the same: the caller puts its matrices in
    /// that order. The numbers stay with the caller.
    ///
    /// # Errors
    /// When the rows of the sources, of the targets and of the metadata cannot be paired, and when
    /// the targets cannot be read.
    pub fn new(mut rows: GivenRows) -> Result<(Self, Option<Vec<u32>>)> {
        let order = rows.place()?;
        let sources = std::mem::take(&mut rows.sources);
        let metadata = std::mem::take(&mut rows.metadata);
        let mut view = Self {
            forced: vec![false; sources.len()],
            rows,
            ..Self::default()
        };
        let count = view.len();
        let sources = sources.into_iter().map(|source| {
            let mut about = source.about;
            if let (Some(order), false) = (&order, about.absent.is_empty()) {
                let mut absent = vec![false; about.shape.0];
                for row in about.absent.iter().filter(|row| **row < about.shape.0) {
                    absent[*row] = true;
                }
                let rows = order.iter().enumerate();
                let rows = rows.filter(|(_, line)| absent[**line as usize]);
                about.absent = rows.map(|(row, _)| row).collect();
            }
            about.shape.0 = count;
            let numbers = None;
            GivenSource { about, numbers }
        });
        view.rows.sources = sources.collect();
        for (name, cells) in metadata {
            view.set_column(name, cells);
        }
        view.name_rows()?;
        if !view.rows.numbered_rows {
            view.named = view.originals();
        }
        view.label(view.originals())?;
        view.detected = view.targets()?.map(|read| read.task);
        Ok((view, order))
    }

    /// The view of a finished dataset. Its rows keep their labels: a declared column only gives
    /// those of new rows.
    ///
    /// # Errors
    /// When a source is no table of numbers, and when a copy is before a measured row.
    pub fn open(data: &Dataset) -> Result<Self> {
        let rows = &data.rows;
        let measured = (0..rows.len()).take_while(|row| rows.copied(*row).is_none());
        let measured = measured.count() as u32;
        let copies = (measured as usize..rows.len()).map(|row| {
            let copied = rows
                .copied(row)
                .filter(|copied| *copied < measured as usize);
            copied.map(|copied| copied as u32)
        });
        let copies = copies.collect::<Option<Vec<_>>>();
        let own = (0..measured).collect::<Vec<_>>();
        let names = Codes::of(rows.names.iter().map(|name| Some(name.as_str())));
        let named =
            |rows: &[u32]| Column::of_texts(rows.iter().map(|row| names.text(*row as usize)));
        let folds = data.listed_folds.iter().map(|fold| GivenFold {
            id: Some(fold.id.to_string()),
            train: named(&fold.train),
            validation: named(&fold.validation),
            repetition: fold.repetition,
        });
        let folds = folds.collect();
        let task = data.task.map(|task| task.text().to_owned());
        let declared = &data.declared;
        let as_given = |column: &Option<String>| column.clone().map(Declared::As);
        let sources = data.sources.iter();
        let sources = sources.map(|source| given_source(source, rows.len()));
        let mut given = GivenRows {
            name: data.name.clone(),
            sources: sources.collect::<Result<_>>()?,
            partitions: GivenPartitions::Named(rows.partitions.clone()),
            numbered_rows: rows.unnamed == Unnamed::All,
            group_ids: rows.groups.as_ref().map(Column::texts),
            origin_ids: Some(match &rows.origins {
                Some(_) => Codes::of((0..rows.len()).map(|row| Some(rows.origin(row)))),
                None => names.clone(),
            }),
            sample_ids: Some(names),
            unit_ids: rows.units.clone(),
            repetition_ids: rows.repetitions.clone(),
            fold_ids: rows.folds.clone(),
            folds,
            copies: copies.ok_or("Copies must follow the measured rows")?,
            metadata: data
                .metadata
                .iter()
                .map(|(name, cells)| (name.clone(), cells.at(&own)))
                .collect(),
            groups: declared.groups.clone().map(GivenGroups::Column),
            independent_unit_ids: declared.independent_unit_ids.clone(),
            repetition: as_given(&declared.repetition),
            task_type: task,
            ..GivenRows::default()
        };
        given.identity.sample_id.clone_from(&declared.sample_id);
        given
            .identity
            .observation_id
            .clone_from(&declared.observation_id);
        if let Some(target) = &data.target {
            let columns = target.columns.iter().map(|cells| cells.at(&own));
            given.targets = columns.collect();
            let names = target.labels();
            given.target_names = names.names;
            given.counted_targets = names.counted;
        }
        let (mut view, _) = Self::new(given)?;
        let repetition = data.declared.repetition.as_ref();
        view.rows.aggregate = match &data.scans.aggregate {
            None => repetition.map(|_| Declared::Refused),
            Some(how) => {
                let usual = match view.rows.declared_task()?.1.or(view.detected) {
                    None | Some("regression") => AggregateMethod::Mean,
                    Some(_) => AggregateMethod::Vote,
                };
                let method = (how.method != usual).then(|| how.method.value().to_owned());
                // The joining of the declared samples follows them when they change.
                let follows = repetition == Some(&how.column);
                let written = RowAggregate {
                    column: match follows {
                        true => String::new(),
                        false => how.column.clone(),
                    },
                    method,
                    exclude_outliers: how.exclude_outliers,
                };
                (written != RowAggregate::default()).then(|| Declared::As(written))
            }
        };
        if data.scans.aggregate.is_some() && data.scans.repetition.is_none() {
            view.rows.repetition.get_or_insert(Declared::Refused);
        }
        Ok(view)
    }

    /// The dataset of these rows, with what its user must know. `numbers` has the matrix of each
    /// source, or nothing when the host still keeps them.
    ///
    /// # Errors
    /// Those of [`GivenRows::build`], and when the matrices are not those of the sources.
    pub fn dataset(&self, numbers: Vec<Parts>) -> Result<Built> {
        let mut rows = self.rows.clone();
        if !numbers.is_empty() {
            if numbers.len() != rows.sources.len() {
                return Err(format!(
                    "{} sources need one matrix each, got {}",
                    rows.sources.len(),
                    numbers.len()
                ));
            }
            for (source, numbers) in rows.sources.iter_mut().zip(numbers) {
                source.numbers = Some(numbers);
            }
        }
        rows.build()
    }

    /// What the user declared, without the marks.
    pub fn declared(&self) -> &GivenRows {
        &self.rows
    }

    /// Change the rows or what is declared about them. A refused change changes nothing.
    ///
    /// # Errors
    /// What is wrong, for the user.
    pub fn change(&mut self, operation: &str, options: &Message) -> Result<Message> {
        let mut next = self.clone();
        let answer = match operation {
            "add_samples" => next.add_samples(options, false)?,
            "augment_samples" => next.add_samples(options, true)?,
            "add_metadata" => next.add_metadata(options)?,
            "add_metadata_column" => next.add_metadata_column(options)?,
            "update_metadata" => next.update_metadata(options)?,
            "set_tag" => {
                next.set_tag(options)?;
                nothing()
            }
            "remove_tag" => {
                let name = options["name"].as_str().unwrap_or_default();
                let tag = next.tags.shift_remove(name);
                tag.ok_or_else(|| format!("Unknown tag '{name}'"))?;
                nothing()
            }
            "set_folds" => {
                next.set_folds(options)?;
                nothing()
            }
            "declare" => next.declare(options)?,
            "add_targets" => next.add_targets(options)?,
            _ => return Err(format!("Unknown dataset change '{operation}'")),
        };
        *self = next;
        Ok(answer)
    }

    /// The partition of each row, copies included.
    fn parts(&self) -> &Codes {
        match &self.rows.partitions {
            GivenPartitions::Named(parts) => parts,
            GivenPartitions::Chosen(_) => unreachable!("a view names the partition of each row"),
        }
    }

    /// The partition of each measured row.
    fn measured_parts(&self) -> Codes {
        let rows = (0..self.originals() as u32).collect::<Vec<_>>();
        self.parts().at(&rows)
    }

    fn len(&self) -> usize {
        self.parts().rows().len()
    }

    /// The number of measured rows. The copies follow them.
    fn originals(&self) -> usize {
        self.len() - self.rows.copies.len()
    }

    /// The measured row that this one is, or that it copies.
    fn original(&self, row: usize) -> usize {
        let copy = row.checked_sub(self.originals());
        copy.map_or(row, |copy| self.rows.copies[copy] as usize)
    }

    /// The number of rows that have targets.
    fn target_rows(&self) -> usize {
        self.rows.targets.first().map_or(0, Column::len)
    }

    /// The targets as numbers, where each class has its own one.
    fn targets(&self) -> Result<Option<ReadTargets>> {
        let (targets, given) = (&self.rows.targets, self.target_rows());
        if targets.iter().any(|cells| cells.len() != given) {
            return Err("Targets need the same number of rows".into());
        }
        if given == 0 {
            return Ok(None);
        }
        let parts = self.parts();
        let train = parts.word("train").unwrap_or(NONE);
        let trained = (0..given.min(self.originals())).filter(|row| parts.rows()[*row] == train);
        let (_, task) = self.rows.declared_task()?;
        let columns = targets.iter().map(as_read).collect::<Vec<_>>();
        let trained = trained.collect::<Vec<_>>();
        read_targets(&columns, &trained, task, self.rows.refuse_missing).map(Some)
    }

    /// Refuse `given` rows of `what` that cannot be paired with the samples: a partition has all
    /// its cells or none.
    fn check_paired(&self, given: usize, what: &str) -> Result<()> {
        let cells = message::repeated(&Cell::None, given);
        complete(&cells, what, &self.measured_parts()).map(drop)
    }

    /// What a user reads whose new targets or metadata, as `what` says, go to rows of a partition
    /// before the last one.
    fn earlier(&self, what: &str, before: usize, after: usize) -> Option<String> {
        let parts = &self.parts().rows()[..self.originals()];
        let (part, last) = (parts.get(before)?, parts.last()?);
        let first = parts.iter().position(|part| part == last)?;
        (before > 0 && part != last && after <= first).then(|| {
            let [part, last] = [part, last].map(|part| &self.parts().words()[*part as usize]);
            format!("The {} rows of {what} belong to the partition '{part}', which had samples without {what}, and not to '{last}', the last samples added. Add the rows of each partition in the order of the samples.", after - before)
        })
    }
}

/// What a view says of a source with `rows` rows: its columns, its signal and the rows that it does
/// not have.
fn given_source(source: &Source, rows: usize) -> Result<GivenSource> {
    let ([axis], Values::Numbers(_)) = (&*source.axes, &source.values) else {
        return Err(format!(
            "the source `{}` is no table of numbers: its rows cannot be edited",
            source.name
        ));
    };
    let positions = axis.places.as_ref().map(|places| {
        let places = places
            .cells()
            .map(|cell| class_text(&cell).unwrap_or_default());
        places.collect::<Vec<_>>()
    });
    let names = source.features.as_ref();
    let names = names.map(|names| names.iter().map(|name| name.to_string()).collect());
    let absent = match &source.places {
        Places::At(lines) => {
            let lines = lines.iter().enumerate();
            let absent = lines.filter(|(_, line)| **line == NONE);
            absent.map(|(row, _)| row).collect()
        }
        _ => Vec::new(),
    };
    Ok(GivenSource {
        about: RowSource {
            name: Some(source.name.to_string()),
            shape: (rows, axis.size),
            headers: positions.or(names),
            counted: source.counted,
            unit: axis.unit.as_ref().map(|unit| unit.to_string()),
            signal: source.signal.map(|signal| signal.value().to_owned()),
            absent,
        },
        numbers: None,
    })
}

#[cfg(test)]
#[path = "view_tests.rs"]
mod tests;
