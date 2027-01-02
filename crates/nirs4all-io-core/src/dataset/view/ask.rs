// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The questions of a host about the rows and the columns of its dataset.
use std::collections::{HashMap, HashSet};

use dag_ml_data_core::{Codes, NONE};
use serde_json::{json, Value};

use super::message::{counts, nothing, stored, Message};
use super::{cells_of, DatasetView, INDEX};
use crate::dataset::check::CheckedDataset;
use crate::dataset::given::{of_one_kind, row_names};
use crate::dataset::types::*;
use crate::dataset_rows::RowSource;
use crate::public_dataset::default_targets;
use crate::pyfmt::{nanmean, nanstd, py_repr_str};
use crate::row_settings::Declared;

/// The different cells of the first `rows` rows: numbers in their order, or texts in theirs, then
/// the cell without a value. Gives them with the place of the cell of each row.
fn classes(column: &Column, rows: usize) -> (Column, Vec<usize>) {
    let labels = column.texts();
    let codes = (0..rows).map(|row| labels.rows().get(row).copied().unwrap_or(NONE));
    let codes = codes.collect::<Vec<_>>();
    let mut first = HashMap::new();
    for (row, code) in codes.iter().enumerate().filter(|(_, code)| **code != NONE) {
        first.entry(*code).or_insert(row);
    }
    let mut known = first.into_iter().collect::<Vec<_>>();
    known.sort_by(|(one, a), (other, b)| match column.numbers() {
        Some(numbers) => numbers[*a].total_cmp(&numbers[*b]),
        None => labels.words()[*one as usize].cmp(&labels.words()[*other as usize]),
    });
    let places = known.iter().map(|(code, _)| *code).zip(0..);
    let places = places.collect::<HashMap<_, usize>>();
    let mut cells = known
        .iter()
        .map(|(_, row)| column.cell(*row))
        .collect::<Vec<_>>();
    let none = cells.len();
    if codes.contains(&NONE) {
        cells.push(Cell::None);
    }
    let place = |code: &u32| places.get(code).copied().unwrap_or(none);
    (stored(cells), codes.iter().map(place).collect())
}

impl DatasetView {
    /// Ask about the rows or the columns. No question reads a number of a source.
    ///
    /// # Errors
    /// What is wrong, for the user.
    pub fn ask(&self, operation: &str, options: &Message) -> Result<Message> {
        let name = options["name"].as_str().unwrap_or_default();
        let src = options.source()?;
        let selected = || self.positions(&options.selector(), true, true);
        let none = nothing();
        Ok(match operation {
            "places" => none.with("position", counts(self.indices(operation, options)?)),
            "measured_rows" => self.measured_rows(options)?,
            "rows" => {
                let rows = self.indices("x", options)?;
                let answer = none.with("position", counts(rows.iter().copied()));
                INDEX.into_iter().try_fold(answer, |answer, name| {
                    Ok::<_, String>(answer.with(name, self.index(name, &rows)?))
                })?
            }
            "source_name" => {
                let name = self.current_names(options)?.get(src);
                json!({ "name": name }).into()
            }
            "selector_cells" => self.selector_cells(name)?,
            "index_column" => none.with("values", self.index(name, &selected()?)?),
            "get_tag" => {
                let tag = self.tags.get(name);
                let tag = tag.ok_or_else(|| format!("Unknown tag '{name}'"))?;
                none.with("values", cells_of(tag, &selected()?))
            }
            "metadata" => {
                let rows = self.indices(operation, options)?;
                let columns = self.rows.metadata.iter();
                columns.fold(none, |answer, (name, cells)| {
                    answer.with(format!("metadata.{name}"), cells_of(cells, &rows))
                })
            }
            "metadata_numeric" => self.numeric(options)?,
            "y" => self.chosen_targets(options)?,
            "source" => {
                let source = self.source(src)?;
                let absent = counts(source.absent.iter().copied());
                Message::from(without_rows(source)).with("absent", absent)
            }
            "signal" => self.signal(src, options)?,
            "bands" => {
                let bands = self.bands(src, options["unit"].as_str())?;
                none.with("bands", Column::of_numbers(bands))
            }
            "summary" => self.summary()?,
            "repetitions" => self.repetitions()?,
            "copies" => {
                let copies = self.rows.copies.iter().map(|row| *row as usize);
                none.with("copies", counts(copies))
            }
            "check_row_counts" => {
                self.check_paired(self.target_rows(), "targets")?;
                self.check_paired(self.metadata_rows(), "metadata")?;
                none
            }
            _ => return Err(format!("Unknown dataset question '{operation}'")),
        })
    }

    pub(super) fn source(&self, number: usize) -> Result<&RowSource> {
        let source = self.rows.sources.get(number).map(|source| &source.about);
        source.ok_or_else(|| {
            format!(
                "The dataset has {} sources, and no source {number}",
                self.rows.sources.len()
            )
        })
    }

    fn index(&self, name: &str, rows: &[usize]) -> Result<Column> {
        let originals = || {
            rows.iter()
                .map(|row| self.original(*row))
                .collect::<Vec<_>>()
        };
        Ok(match name {
            "sample" => cells_of(&self.ids(), rows),
            "partition" => cells_of(&Column::Text(self.parts().clone()), rows),
            "origin" => cells_of(&self.ids(), &originals()),
            "augmentation" => Column::of_texts(rows.iter().map(|row| {
                let copy = row.checked_sub(self.originals());
                copy.and_then(|copy| self.augmentations.get(copy))
            })),
            _ => {
                return Err(format!(
                    "Unknown index column '{name}': read one of {INDEX:?}"
                ))
            }
        })
    }

    /// The cells of a tag or of the partitions. A host can keep dates and other typed metadata in
    /// its own table, so a metadata column has the rows with a value.
    fn selector_cells(&self, name: &str) -> Result<Message> {
        let answer = nothing();
        if name == "partition" {
            return Ok(answer.with("values", Column::Text(self.parts().clone())));
        }
        let (cells, tag) = self.selector_column(name)?;
        let present = (0..cells.len()).filter(|row| cells.has(*row));
        Ok(match tag {
            true => answer.with("values", cells_of(cells, &present.collect::<Vec<_>>())),
            false => answer.with("position", counts(present)),
        })
    }

    /// The targets of the chosen rows, as numbers or, with `raw`, as the user gave them.
    fn chosen_targets(&self, options: &Message) -> Result<Message> {
        let rows = self.indices("y", options)?;
        let raw = options["selector"]["y"] == "raw";
        let read = if raw { None } else { self.targets()? };
        let columns = match read {
            Some(read) => read.columns.into_iter().map(Column::of_numbers).collect(),
            None => self.rows.targets.clone(),
        };
        let answer = nothing();
        let columns = columns.iter().enumerate();
        Ok(columns.fold(answer, |answer, (number, cells)| {
            answer.with(format!("target.{number}"), cells_of(cells, &rows))
        }))
    }

    /// A metadata column as numbers. `classes` has the cell of each number that is a class. With
    /// `onehot`, the column `values.<number>` has 1 for the rows of this class, and 0 for the others.
    fn numeric(&self, options: &Message) -> Result<Message> {
        let name = options["column"].as_str();
        let name = name.ok_or("Give a metadata column")?;
        let method = options["method"].as_str().unwrap_or("label");
        if !matches!(method, "label" | "onehot") {
            return Err(format!("Unknown method: {method}. Use 'label' or 'onehot'"));
        }
        let column = self.metadata_column(name)?;
        let rows = self.indices("metadata", options)?;
        let numbers = column.numbers().is_some() || !(0..column.len()).any(|row| column.has(row));
        let answer = |method: &str| Message::from(json!({"how": {"method": method}}));
        if method == "label" && numbers {
            return Ok(answer("numeric").with("values", cells_of(column, &rows)));
        }
        let (classes, places) = classes(column, self.originals());
        let chosen = || rows.iter().map(|row| places[*row]);
        let count = classes.len();
        let answer = answer(method).with("classes", classes);
        if method == "label" {
            return Ok(answer.with("values", counts(chosen())));
        }
        Ok((0..count).fold(answer, |answer, class| {
            let cells = chosen().map(|place| usize::from(place == class));
            answer.with(format!("values.{class}"), counts(cells))
        }))
    }

    /// The rows to score, with the names that link them to the training set.
    fn measured_rows(&self, options: &Message) -> Result<Message> {
        let rows = self.positions(&options.selector(), false, false)?;
        let names = self.rows.sample_ids.clone();
        let names = names.unwrap_or_else(|| Codes::of([None::<&str>; 0]));
        let own = cells_of(&Column::Text(names), &rows);
        let column = |name: &str| Ok::<_, String>(cells_of(self.metadata_column(name)?, &rows));
        let given = match options["sample_id_column"].as_str() {
            _ if !options["sample_ids"].is_null() || options.columns.contains_key("sample_ids") => {
                options.column("sample_ids")
            }
            name => name.map(column).transpose()?,
        };
        let numbered = given.is_none() && self.rows.numbered_rows;
        let answer = Message::from(json!({ "numbered_rows": numbered }));
        let mut answer = answer.with("position", counts(rows.iter().copied()));
        answer = match given {
            Some(given) => answer.with("original_ids", own).with("sample_ids", given),
            None => answer.with("sample_ids", own),
        };
        if let Some(name) = options["group_column"].as_str() {
            answer = answer.with("groups", column(name)?);
        }
        for name in options["metadata_columns"].as_array().into_iter().flatten() {
            let name = name.as_str();
            let name = name.ok_or("give the name of each metadata column")?;
            answer = answer.with(format!("metadata.{name}"), column(name)?);
        }
        Ok(answer)
    }

    /// The rows of `data`, the dataset of this view, that the question `measured_rows` gives for
    /// these options, with their names, groups and metadata. The lists `groups` and
    /// `metadata.<name>` of the options take the place of those of the dataset.
    ///
    /// # Errors
    /// Those of the question and of [`Dataset::check`], and when `data` does not have a row.
    pub fn selected(&self, data: &CheckedDataset, options: &Message) -> Result<CheckedDataset> {
        let selected = self.measured_rows(options)?;
        let column = |name: &str| selected.columns.get(name);
        let own = column("original_ids").or(column("sample_ids"));
        let own = own.ok_or("The dataset has no rows")?.texts();
        let words = data.rows.places(own.words().iter().map(|word| &**word));
        let row = |code: &u32| words.get(*code as usize).copied().unwrap_or(NONE);
        let rows = own.rows().iter().map(row).collect::<Vec<_>>();
        if let Some(lost) = rows.iter().position(|row| *row == NONE) {
            let name = own.text(lost).unwrap_or_default();
            return Err(format!("The dataset has no sample {}", py_repr_str(name)));
        }
        let part = data.part(&rows)?;
        let mut made = Dataset::clone(&part);
        if column("original_ids").is_some() {
            let names = column("sample_ids").ok_or("The dataset has no rows")?;
            rename(&mut made.rows, &own, &row_names(names)?)?;
        }
        let groups = options
            .column("groups")
            .or_else(|| column("groups").cloned());
        if let Some(groups) = groups {
            made.rows.groups = Some(of_one_kind(&groups));
            made.declared.groups = None;
        }
        let given = options.under("metadata.");
        if !given.is_empty() || options["metadata_columns"].is_array() {
            let columns = match given.is_empty() {
                true => selected.under("metadata."),
                false => given,
            };
            let columns = columns.into_iter();
            made.metadata = columns
                .map(|(name, cells)| (name, of_one_kind(&cells)))
                .collect();
            leave_columns(&mut made);
        }
        part.changed(made)
    }

    /// The samples and their scans: `group` has the number of the sample of each measured row, and
    /// `key` the cell that names each sample.
    fn repetitions(&self) -> Result<Message> {
        let (mut groups, mut sizes, mut keys) = (Vec::new(), Vec::new(), Vec::new());
        if let (Some(name), Some(labels)) = (self.rows.sample_column(), &self.rows.origin_ids) {
            let cells = self.metadata_column(name)?;
            let mut numbers = HashMap::new();
            for (row, code) in labels.rows().iter().take(self.originals()).enumerate() {
                let group = *numbers.entry(*code).or_insert_with(|| {
                    let label = labels.text(row);
                    let cell = (row < cells.len()).then(|| cells.cell(row));
                    let cell = cell.filter(|cell| cell.text().as_deref() == label);
                    let own = || label.map_or(Cell::None, |label| Cell::Text(label.into()));
                    keys.push(cell.unwrap_or_else(own));
                    sizes.push(0_usize);
                    sizes.len() - 1
                });
                sizes[group] += 1;
                groups.push(group);
            }
        }
        let min = sizes.iter().min().copied().unwrap_or(0);
        let max = sizes.iter().max().copied().unwrap_or(0);
        let scans = sizes.iter().map(|size| *size as f64).collect::<Vec<_>>();
        let stats = json!({
            "n_groups": sizes.len(), "min": min, "max": max, "is_variable": min != max,
            "mean": nanmean(&scans).unwrap_or(0.0), "std": nanstd(&scans).unwrap_or(0.0),
        });
        Ok(Message::from(json!({ "stats": stats }))
            .with("group", counts(groups))
            .with("key", stored(keys)))
    }

    /// What the dataset has. `folds` has the name of each fold, or null, and the lists
    /// `fold.<number>.train` and `fold.<number>.validation` its rows. `fold_repetitions` has the
    /// number of its cross-validation.
    fn summary(&self) -> Result<Message> {
        let rows = &self.rows;
        let parts = self.parts();
        let mut partitions = serde_json::Map::new();
        let mut sizes = vec![0_usize; parts.words().len()];
        let mut order = Vec::new();
        for part in &parts.rows()[..self.originals()] {
            let size = &mut sizes[*part as usize];
            if *size == 0 {
                order.push(*part as usize);
            }
            *size += 1;
        }
        for part in order {
            partitions.insert(parts.words()[part].to_string(), json!(sizes[part]));
        }
        let classes = self.targets()?.map(|read| {
            let known = read.columns[0].iter().filter(|cell| !cell.is_nan());
            let known = known.map(|cell| (cell + 0.0).to_bits());
            known.collect::<HashSet<_>>().len()
        });
        let sources = rows.sources.iter().map(|source| &source.about);
        let widths = sources
            .clone()
            .map(|source| source.shape.1)
            .collect::<Vec<_>>();
        let features = match widths[..] {
            [width] => json!(width),
            _ => json!(widths),
        };
        let names = match rows.target_names.is_empty() {
            true => default_targets(rows.targets.len()),
            false => rows.target_names.clone(),
        };
        let joined = match &rows.aggregate {
            Some(Declared::Refused) => None,
            how => how
                .as_ref()
                .and_then(Declared::given)
                .map(|how| &how.column)
                .filter(|column| !column.is_empty())
                .or_else(|| rows.repetition.as_ref().and_then(Declared::given)),
        };
        let folds = rows.folds.iter().map(|fold| &fold.id).collect::<Vec<_>>();
        let repetitions = rows.folds.iter().map(|fold| fold.repetition);
        let task = rows.task_type.as_deref();
        let answer = json!({
            "name": rows.name, "target_names": names, "num_samples": self.len(),
            "partitions": partitions, "copies": rows.copies.len(), "n_sources": rows.sources.len(),
            "num_features": features, "sources": sources.map(without_rows).collect::<Vec<_>>(),
            "num_targets": rows.targets.len(), "task_type": task.or(self.detected),
            "task_type_declared": task.is_some(), "num_classes": classes,
            "metadata_columns": rows.metadata.keys().collect::<Vec<_>>(),
            "tags": self.tags.keys().collect::<Vec<_>>(), "folds": folds,
            "fold_repetitions": repetitions.collect::<Vec<_>>(),
            "groups_column": rows.group_column(), "independent_unit_ids": rows.independent_unit_ids,
            "identity": rows.identity, "repetition": rows.sample_column(), "aggregate": joined,
            "settings": {
                "task_type": task, "aggregate": rows.aggregate, "repetition": rows.repetition,
            },
        });
        Ok(self.with_folds(answer.into()))
    }

    /// The message with the rows of the declared folds.
    pub(super) fn with_folds(&self, message: Message) -> Message {
        let folds = self.rows.folds.iter().enumerate();
        folds.fold(message, |message, (number, fold)| {
            message
                .with(format!("fold.{number}.train"), fold.train.clone())
                .with(format!("fold.{number}.validation"), fold.validation.clone())
        })
    }
}

/// What the record of a message says of a source: everything but the list of its absent rows.
pub(super) fn without_rows(source: &RowSource) -> Value {
    let mut record = json!(RowSource {
        absent: Vec::new(),
        ..source.clone()
    });
    if let Some(fields) = record.as_object_mut() {
        fields.remove("absent");
    }
    record
}

/// Give the rows other names, also where the rows name their samples and their repetitions.
fn rename(rows: &mut Rows, old: &Codes, new: &Codes) -> Result<()> {
    let count = old.rows().len();
    if new.rows().len() != count {
        return Err(format!("{count} rows need one sample id each"));
    }
    let known = (0..count).filter_map(|row| Some((old.text(row)?, new.text(row)?)));
    let known = known.collect::<HashMap<_, _>>();
    let renamed = |codes: &Codes| {
        let words = codes
            .words()
            .iter()
            .map(|word| known.get(&**word).copied().unwrap_or(word));
        let words = words.collect::<Vec<_>>();
        let word = |code: &u32| words.get(*code as usize).copied();
        Codes::of(codes.rows().iter().map(word))
    };
    rows.origins = rows.origins.as_ref().map(renamed);
    rows.repetitions = rows.repetitions.as_ref().map(renamed);
    let names = (0..count).map(|row| new.text(row).unwrap_or_default());
    rows.names = sample_names(names)?;
    rows.unnamed = Unnamed::None;
    Ok(())
}

/// Leave what names a metadata column that the dataset no longer has.
fn leave_columns(data: &mut Dataset) {
    let lost = |column: &Option<String>| {
        let column = column.as_ref();
        column.is_some_and(|column| !data.metadata.contains_key(column))
    };
    let declared = &mut data.declared;
    for column in [
        &mut declared.repetition,
        &mut declared.sample_id,
        &mut declared.observation_id,
        &mut declared.groups,
        &mut declared.independent_unit_ids,
        &mut data.scans.repetition,
    ] {
        if lost(column) {
            *column = None;
        }
    }
    let joined = data.scans.aggregate.take();
    data.scans.aggregate = joined.filter(|how| data.metadata.contains_key(&how.column));
}
