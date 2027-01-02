// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The bytes of a view, for a host that keeps it as a value, and the questions over these bytes.
use std::borrow::Cow;

use dag_ml_data_core::frame::Frame;
use dag_ml_data_core::{Codes, NONE};
use serde_json::{json, Value};

use super::ask::without_rows;
use super::labels::texts_of;
use super::message::{counts, Message};
use super::DatasetView;
use crate::dataset::given::{GivenGroups, GivenPartitions, GivenRows, GivenSource};
use crate::dataset::types::*;
use crate::dataset_rows::{task_name, RowSource};

/// The file of a frame that has the bytes of a view.
const VIEW: &str = "view";

/// The numbers of the rows in a list.
fn numbers_of(cells: &Column) -> Result<Vec<usize>> {
    let number = |cell: Cell| match cell {
        Cell::Number(number, true) if number >= 0.0 => Ok(number as usize),
        _ => Err("The saved view has a row that is not a number".to_owned()),
    };
    cells.cells().map(number).collect()
}

impl Message {
    fn saved(&self, name: &str) -> Result<Column> {
        let cells = self.column(name);
        cells.ok_or_else(|| format!("The saved view has no list `{name}`"))
    }

    fn saved_texts(&self, name: &str) -> Result<Option<Codes>> {
        match self.columns.get(name) {
            None => Ok(None),
            Some(Column::Text(cells)) => Ok(Some(cells.clone())),
            Some(_) => Err(format!("The list `{name}` of the saved view has no texts")),
        }
    }

    /// The columns with these names, in the order of the names.
    fn saved_columns(&self, names: &str, prefix: &str) -> Result<Vec<(String, Column)>> {
        let names = self.read::<Vec<String>>(names)?.into_iter();
        let column = |name: String| {
            let cells = self.saved(&format!("{prefix}{name}"))?;
            Ok((name, cells))
        };
        names.map(column).collect()
    }
}

impl DatasetView {
    /// The bytes of the view, without a number of a source. [`DatasetView::read_from`] reads them.
    pub fn write(&self) -> Vec<u8> {
        let rows = &self.rows;
        let sources = rows.sources.iter().map(|source| &source.about);
        let message = Message::from(json!({
            "name": rows.name,
            "sources": sources.clone().map(without_rows).collect::<Vec<_>>(),
            "numbered_rows": rows.numbered_rows,
            "targets": rows.targets.len(),
            "target_dtype": rows.target_dtype,
            "target_names": rows.target_names,
            "counted_targets": rows.counted_targets,
            "metadata": rows.metadata.keys().collect::<Vec<_>>(),
            "folds": rows.folds.iter().map(|fold| &fold.id).collect::<Vec<_>>(),
            "folds_by_row": rows.folds_by_row,
            "task_type": rows.task_type,
            "refuse_missing": rows.refuse_missing,
            "identity": rows.identity,
            "groups_column": match &rows.groups {
                Some(GivenGroups::Column(name)) => Some(name),
                _ => None,
            },
            "independent_unit_ids": rows.independent_unit_ids,
            "repetition": rows.repetition,
            "aggregate": rows.aggregate,
            "tags": self.tags.keys().collect::<Vec<_>>(),
            "original_cells": self.original_cells.keys().collect::<Vec<_>>(),
            "forced": self.forced,
            "detected": self.detected,
            "named": self.named,
            "positions_as_ids": self.positions_as_ids,
        }));
        let mut message = self.with_folds(message);
        let mut add = |name: String, cells: Column| {
            message.columns.insert(name, cells);
        };
        add("row.partition".into(), Column::Text(self.parts().clone()));
        for (name, labels) in [
            ("row.name", &rows.sample_ids),
            ("row.group", &rows.group_ids),
            ("row.origin", &rows.origin_ids),
            ("row.unit", &rows.unit_ids),
            ("row.repetition", &rows.repetition_ids),
            ("row.fold", &rows.fold_ids),
        ] {
            if let Some(labels) = labels {
                add(name.into(), Column::Text(labels.clone()));
            }
        }
        let copies = rows.copies.iter().map(|row| *row as usize);
        add("copies".into(), counts(copies));
        let made = self.augmentations.iter().map(Some);
        add("augmentation".into(), Column::of_texts(made));
        if let Some(GivenGroups::Rows(groups)) = &rows.groups {
            add("groups".into(), groups.clone());
        }
        for (number, source) in sources.enumerate() {
            let absent = counts(source.absent.iter().copied());
            add(format!("absent.{number}"), absent);
        }
        for (number, cells) in rows.targets.iter().enumerate() {
            add(format!("target.{number}"), cells.clone());
        }
        for (name, cells) in &rows.metadata {
            add(format!("metadata.{name}"), cells.clone());
        }
        for (name, cells) in &self.tags {
            add(format!("tag.{name}"), cells.clone());
        }
        for (name, cells) in &self.original_cells {
            add(format!("original.{name}"), cells.clone());
        }
        message.write()
    }

    /// The view that [`DatasetView::write`] wrote. No bytes are an empty dataset.
    ///
    /// # Errors
    /// When these are not the bytes of a view.
    pub fn read_from(bytes: &[u8]) -> Result<Self> {
        if bytes.is_empty() {
            return Ok(Self::default());
        }
        let saved = Message::read_from(bytes)?;
        let partitions = saved.saved_texts("row.partition")?;
        let partitions = partitions.ok_or("These are not the bytes of a dataset view")?;
        let sources = saved.read::<Vec<RowSource>>("sources")?.into_iter();
        let sources = sources.enumerate().map(|(number, mut about)| {
            about.absent = numbers_of(&saved.saved(&format!("absent.{number}"))?)?;
            let numbers = None;
            Ok::<_, String>(GivenSource { about, numbers })
        });
        let targets = (0..saved.read::<usize>("targets")?)
            .map(|number| saved.saved(&format!("target.{number}")));
        let groups = match (saved["groups_column"].as_str(), saved.column("groups")) {
            (Some(name), _) => Some(GivenGroups::Column(name.to_owned())),
            (None, cells) => cells.map(GivenGroups::Rows),
        };
        let copies = numbers_of(&saved.saved("copies")?)?;
        let rows = GivenRows {
            name: saved.read("name")?,
            sources: sources.collect::<Result<_>>()?,
            sample_ids: saved.saved_texts("row.name")?,
            numbered_rows: saved.read("numbered_rows")?,
            group_ids: saved.saved_texts("row.group")?,
            origin_ids: saved.saved_texts("row.origin")?,
            unit_ids: saved.saved_texts("row.unit")?,
            repetition_ids: saved.saved_texts("row.repetition")?,
            fold_ids: saved.saved_texts("row.fold")?,
            targets: targets.collect::<Result<_>>()?,
            target_dtype: saved.read("target_dtype")?,
            target_names: saved.read("target_names")?,
            counted_targets: saved.read("counted_targets")?,
            metadata: saved
                .saved_columns("metadata", "metadata.")?
                .into_iter()
                .collect(),
            copies: copies.into_iter().map(|row| row as u32).collect(),
            folds: saved.folds()?,
            folds_by_row: saved.read("folds_by_row")?,
            task_type: saved.read("task_type")?,
            refuse_missing: saved.read("refuse_missing")?,
            identity: saved.read("identity")?,
            groups,
            independent_unit_ids: saved.read("independent_unit_ids")?,
            repetition: saved.read("repetition")?,
            aggregate: saved.read("aggregate")?,
            partitions: GivenPartitions::Named(partitions),
        };
        let made = saved.saved_texts("augmentation")?;
        let made = made.ok_or("The saved view has no list `augmentation`")?;
        let tags = saved.saved_columns("tags", "tag.")?;
        let original = saved.saved_columns("original_cells", "original.")?;
        let detected = saved["detected"].as_str().map(task_name);
        let view = Self {
            rows,
            tags: tags.into_iter().collect(),
            augmentations: texts_of(&made).into_iter().flatten().collect(),
            forced: saved.read("forced")?,
            detected: detected.transpose()?,
            named: saved.read("named")?,
            positions_as_ids: saved.read("positions_as_ids")?,
            original_cells: original.into_iter().collect(),
        };
        view.check_saved()?;
        Ok(view)
    }

    /// Refuse lists that do not have one cell for each row.
    fn check_saved(&self) -> Result<()> {
        let (rows, count) = (&self.rows, self.len());
        let copies = rows.copies.len();
        let measured = count.checked_sub(copies);
        let measured = measured.ok_or("The saved view has more copies than rows")?;
        let labels = [
            &rows.sample_ids,
            &rows.group_ids,
            &rows.origin_ids,
            &rows.unit_ids,
            &rows.repetition_ids,
            &rows.fold_ids,
        ];
        let mut labels = labels.into_iter().flatten();
        let paired = labels.all(|labels| labels.rows().len() == count)
            && self.tags.values().all(|tag| tag.len() == count)
            && rows.copies.iter().all(|row| (*row as usize) < measured)
            && self.augmentations.len() <= copies
            && self.forced.len() == rows.sources.len()
            && !self.parts().rows().contains(&NONE);
        match paired {
            true => Ok(()),
            false => Err("The lists of the saved view do not have the same rows".into()),
        }
    }
}

/// Answer a host that keeps the view as a value. The request is a frame with the bytes of the view
/// in the file `view`, and the record `{"ask": …, "options": …}` or `{"change": …, "options": …}`.
/// Its columns are the long lists of the options. The answer of a change has the new view in its
/// file `view`. With `"record": true`, it also has the `error` that a run would give now: some
/// edits, such as new rows that wait for their targets, are complete only after another one.
///
/// # Errors
/// Those of [`DatasetView::ask`] and [`DatasetView::change`], and when the request is not such a
/// frame.
pub fn dataset_view(request: &[u8]) -> Result<Vec<u8>> {
    let frame = Frame::read(request).map_err(|error| error.to_string())?;
    let saved = frame.files.iter().find(|(name, _)| name == VIEW);
    let (_, saved) = saved.ok_or("Give the dataset view")?;
    let mut view = DatasetView::read_from(saved)?;
    let Message { record, columns } = Message::of(frame)?;
    let options = Message {
        record: record["options"].clone(),
        columns,
    };
    if let Some(change) = record["change"].as_str() {
        let mut answer = view.change(change, &options)?;
        if record["record"] == true {
            if let Err(error) = view.dataset(Vec::new()) {
                answer.record["error"] = Value::String(error);
            }
        }
        let saved = view.write();
        let mut frame = answer.frame();
        frame.files.push((Cow::Borrowed(VIEW), Cow::Owned(saved)));
        return Ok(frame.write());
    }
    let question = record["ask"].as_str();
    let question = question.ok_or("Give a dataset question or change")?;
    let mut answer = view.ask(question, &options)?;
    if question == "summary" {
        let repetitions = view.ask("repetitions", &options)?;
        answer.record["repetitions"] = repetitions.record;
        for (name, cells) in repetitions.columns {
            answer.columns.insert(format!("repetitions.{name}"), cells);
        }
    }
    Ok(answer.write())
}
