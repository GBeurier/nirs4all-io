// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The targets that a user gives: measured numbers, or the labels of classes.
use dag_ml_data_core::{Codes, Numbers, NONE};

use super::build::complete;
use super::given::{class_text, without_words, GivenRows};
use super::types::*;
use crate::dataset_rows::{check_target_names, task_name, LARGE_LABEL};
use crate::public_dataset::default_targets;
use crate::targets::{is_missing_target, read_targets, TargetColumn};

/// The targets of the measured rows.
pub(super) struct ReadTarget {
    pub target: Target,
    /// The task that the cells show: `regression`, `binary` or `multiclass`.
    pub shown: &'static str,
    /// The cells that count as missing.
    pub warning: Option<String>,
}

/// The numbers of a column without any text, and whether all of them are whole for the user.
fn numbers(cells: &Column) -> Option<(Numbers, Whole)> {
    let number = |cell: &Cell| match cell {
        Cell::None => Some((f64::NAN, true)),
        Cell::Number(number, whole) => Some((*number, *whole)),
        Cell::Bool(cell) => Some((f64::from(u8::from(*cell)), true)),
        Cell::Text(_) => None,
    };
    if let Column::Numbers(cells, whole) = cells {
        return Some((cells.clone(), *whole));
    }
    let cells = cells.cells().map(|cell| number(&cell));
    let cells = cells.collect::<Option<Vec<_>>>()?;
    let whole = cells.iter().all(|(_, whole)| *whole);
    let cells = cells.into_iter().map(|(number, _)| number);
    Some((cells.collect::<Vec<_>>().into(), whole))
}

pub(super) fn as_read(cells: &Column) -> TargetColumn {
    match numbers(cells) {
        Some((numbers, _)) => TargetColumn::of_numbers(numbers.into_vec()),
        None => TargetColumn::of_texts(cells.cells().map(|cell| class_text(&cell)).collect()),
    }
}

/// The cells of a target that no regression reads: whole numbers or texts for classes. Without a
/// task, numbers are measured values.
fn labels(cells: &Column, classes: bool) -> Result<Column> {
    let Some((numbers, given)) = numbers(cells) else {
        return Ok(Column::Text(match cells {
            Column::Text(cells) => without_words(cells, is_missing_target),
            cells => {
                let texts = cells.cells().map(|cell| class_text(&cell));
                Codes::of(texts.map(|text| text.filter(|text| !is_missing_target(text))))
            }
        }));
    };
    // The check of the dataset refuses an infinite number.
    let whole = |cell: &f64| !cell.is_finite() || cell.fract() == 0.0;
    let whole = classes && numbers.iter().all(whole);
    if (given || whole)
        && numbers
            .iter()
            .any(|cell| cell.is_finite() && cell.abs() > LARGEST_WHOLE)
    {
        return Err(LARGE_LABEL.into());
    }
    if classes && !whole {
        let texts = numbers.iter().map(|cell| match cell.is_nan() {
            true => None,
            false => class_text(&Cell::Number(*cell, false)),
        });
        return Ok(Column::of_texts(texts));
    }
    Ok(Column::Numbers(numbers, whole))
}

impl GivenRows {
    /// The task that the user declared, and its name for [`read_targets`].
    pub(super) fn declared_task(&self) -> Result<(Option<Task>, Option<&'static str>)> {
        let name = self.task_type.as_deref().map(task_name).transpose()?;
        Ok(match name {
            None => (None, None),
            Some("regression") => (Some(Task::Regression), name),
            Some("classification") => (Some(Task::Classification), Some("multiclass")),
            Some(_) => (Some(Task::Classification), name),
        })
    }

    /// The targets of the measured rows, which have these partitions. None when the user gives none.
    pub(super) fn read_target(&self, partitions: &Codes) -> Result<Option<ReadTarget>> {
        let (task, name) = self.declared_task()?;
        let given = self.targets.first().map_or(0, Column::len);
        if self.targets.iter().any(|cells| cells.len() != given) {
            return Err("Targets need the same number of rows".into());
        }
        if given == 0 {
            return Ok(None);
        }
        let train = partitions.word("train").unwrap_or(NONE);
        let parts = partitions.rows().iter().take(given).enumerate();
        let trained = parts.filter(|(_, part)| **part == train);
        let trained = trained.map(|(row, _)| row).collect::<Vec<_>>();
        let columns = self.targets.iter().map(as_read).collect::<Vec<_>>();
        let read = read_targets(&columns, &trained, name, self.refuse_missing)?;
        let mut columns = match task {
            Some(Task::Regression) => read.columns.into_iter().map(Column::of_numbers).collect(),
            task => {
                let classes = task == Some(Task::Classification);
                let columns = self.targets.iter().map(|cells| labels(cells, classes));
                columns.collect::<Result<Vec<_>>>()?
            }
        };
        let measured = task != Some(Task::Classification)
            && columns
                .iter()
                .all(|cells| matches!(cells, Column::Numbers(..)));
        let narrow = measured && self.target_dtype.as_deref() == Some("float32");
        for cells in &mut columns {
            if let (true, Some(numbers)) = (narrow, cells.numbers()) {
                let numbers = numbers.iter().map(|cell| f64::from(*cell as f32));
                *cells = Column::of_numbers(numbers.collect::<Vec<_>>());
            }
            *cells = complete(cells, "targets", partitions)?;
        }
        check_target_names(&self.target_names, columns.len())?;
        let (names, names_from) = match (self.target_names.is_empty(), self.counted_targets) {
            (false, _) => (self.target_names.clone(), NamesFrom::User),
            (true, false) => (default_targets(columns.len()), NamesFrom::Nobody),
            (true, true) => (default_targets(columns.len()), NamesFrom::Counted),
        };
        Ok(Some(ReadTarget {
            target: Target {
                columns,
                names: names.into_iter().map(Name::from).collect(),
                names_from,
            },
            shown: read.task,
            warning: read.warning,
        }))
    }
}
