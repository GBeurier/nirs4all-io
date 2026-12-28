// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What the cells of a target are: measured numbers, classes or missing values.
//!
//! A host gives its cells as they are. The rows of the training decide the task and the first
//! class numbers, so a class of the test rows alone does not renumber those of the training.
use std::cmp::Ordering;
use std::collections::HashMap;

use crate::infer::{detect_target_task, detect_task_type};

/// One target column. A text holds what the user wrote, and its number is NaN when it is none.
#[derive(Debug, Clone, Default)]
pub struct TargetColumn {
    pub numbers: Vec<f64>,
    /// `None` for a column of numbers. A missing cell is `None`.
    pub texts: Option<Vec<Option<String>>>,
}

impl TargetColumn {
    /// A column of mixed numbers, text and missing cells as read from rows.
    pub fn from_cells(cells: &[serde_json::Value]) -> Self {
        crate::dataset_rows::target_column(cells)
    }

    pub fn of_numbers(numbers: Vec<f64>) -> Self {
        let texts = None;
        Self { numbers, texts }
    }

    /// A column in which at least one cell is a text. A text that [`is_missing_target`] is no value.
    pub fn of_texts(cells: Vec<Option<String>>) -> Self {
        let kept = |cell: String| (!is_missing_target(&cell)).then_some(cell);
        let texts: Vec<_> = cells.into_iter().map(|cell| cell.and_then(kept)).collect();
        let number = |text: &Option<String>| text.as_ref()?.trim().parse().ok();
        let numbers = texts.iter().map(|text| number(text).unwrap_or(f64::NAN));
        Self {
            numbers: numbers.collect(),
            texts: Some(texts),
        }
    }
}

/// The targets as numbers: the measured values, or the number of the class of each cell.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadTargets {
    /// `regression`, `binary` or `multiclass`.
    pub task: &'static str,
    pub columns: Vec<Vec<f64>>,
    /// The cells of a regression that are no number and count as missing, for the user.
    pub warning: Option<String>,
}

/// Whether a target written as this text is a missing one. NumPy writes a missing value as `nan`
/// when it makes a table of text.
pub fn is_missing_target(text: &str) -> bool {
    matches!(text.trim(), "" | "nan" | "NaN")
}

/// A class: a number, or the text of a column that has one.
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
enum Class<'a> {
    Number(u64),
    Text(&'a str),
}

fn class(column: &TargetColumn, row: usize) -> Option<Class<'_>> {
    match &column.texts {
        Some(texts) => texts[row].as_deref().map(Class::Text),
        None => {
            let number = column.numbers[row] + 0.0;
            (!number.is_nan()).then_some(Class::Number(number.to_bits()))
        }
    }
}

/// The number of the class of each cell: the classes of `rows` in their order, then the others as they come.
fn number_classes(columns: &[&TargetColumn], rows: &[usize]) -> Vec<Vec<f64>> {
    let mut known = columns
        .iter()
        .flat_map(|column| rows.iter().filter_map(|row| class(column, *row)))
        .collect::<Vec<_>>();
    known.sort_by(|a, b| match (a, b) {
        (Class::Number(a), Class::Number(b)) => f64::from_bits(*a).total_cmp(&f64::from_bits(*b)),
        (Class::Text(a), Class::Text(b)) => a.cmp(b),
        _ => Ordering::Equal,
    });
    known.dedup();
    let mut places: HashMap<_, _> = known.into_iter().zip(0_u32..).collect();
    let mut numbered = Vec::with_capacity(columns.len());
    for column in columns {
        let mut numbers = Vec::with_capacity(column.numbers.len());
        for row in 0..column.numbers.len() {
            let next = places.len() as u32;
            let place = class(column, row).map(|class| *places.entry(class).or_insert(next));
            numbers.push(place.map_or(f64::NAN, f64::from));
        }
        numbered.push(numbers);
    }
    numbered
}

/// The texts of `columns` that a regression cannot read as numbers.
fn unread(columns: &[TargetColumn]) -> Vec<(usize, usize, &str)> {
    let mut cells = Vec::new();
    for (at, column) in columns.iter().enumerate() {
        let texts = column.texts.iter().flatten().enumerate();
        let texts = texts.filter(|(row, _)| column.numbers[*row].is_nan());
        cells.extend(texts.filter_map(|(row, text)| Some((row, at, text.as_deref()?))));
    }
    cells.sort_unstable();
    cells
}

/// Name the first cells that are no number.
fn list_unread(cells: &[(usize, usize, &str)], several: bool) -> String {
    let shown = cells
        .iter()
        .take(10)
        .map(|(row, column, text)| match several {
            true => format!("row {row}, column {column}: '{text}'"),
            false => format!("row {row}: '{text}'"),
        });
    let shown = shown.collect::<Vec<_>>().join("; ");
    let more = match cells.len() {
        0..=10 => String::new(),
        count => format!("; and {} more", count - 10),
    };
    let count = cells.len();
    format!("{count} target cell(s) are not numbers (rows count from 0): {shown}{more}.")
}

/// Read the columns of a target.
///
/// `trained` lists the rows of the training; without a value in them, all the rows count. `task` is
/// the one that the user declared: `regression`, `binary` or `multiclass`. Without it, a column with
/// a name holds classes, and [`detect_task_type`] decides for numbers. The columns of a table of
/// numbers share one list of classes.
///
/// # Errors
/// When a declared regression has a column without any number, when no cell has a value and no task is
/// declared, and, with `refuse_missing`, when a text stands among the numbers of a regression.
pub fn read_targets(
    columns: &[TargetColumn],
    trained: &[usize],
    task: Option<&str>,
    refuse_missing: bool,
) -> Result<ReadTargets, String> {
    let task = match task {
        None => None,
        Some("regression") => Some("regression"),
        Some("binary") => Some("binary"),
        Some("multiclass") => Some("multiclass"),
        Some(task) => return Err(format!("unknown task {task:?}")),
    };
    let rows = columns.first().map_or(0, |column| column.numbers.len());
    if columns.iter().any(|column| column.numbers.len() != rows)
        || trained.iter().any(|i| *i >= rows)
    {
        return Err("Training rows and target columns must be aligned".into());
    }
    let valued = |row: &usize| columns.iter().any(|column| class(column, *row).is_some());
    let every_row = 0..rows;
    let rows: Vec<usize> = match trained.iter().any(valued) {
        true => trained.to_vec(),
        false => every_row.collect(),
    };
    if task.is_none() && !rows.iter().any(valued) {
        return Err("Target array contains only NaN or empty values".into());
    }
    let several = columns.len() > 1;
    let mut cells = unread(columns);
    let without_number = |column: usize| columns[column].numbers.iter().all(|n| n.is_nan());
    let no_target = cells.iter().any(|(_, column, _)| without_number(*column));
    if task == Some("regression") && no_target {
        return Err("Explicit regression targets must contain numeric values".into());
    }
    let measured = task.is_none_or(|task| task == "regression");
    if refuse_missing && measured && !no_target && !cells.is_empty() {
        let listed = list_unread(&cells, several);
        return Err(format!(
            "{listed} Missing targets are refused here (na_policy 'abort')."
        ));
    }
    let detected = |columns: &[Vec<f64>]| {
        let of_rows = |column: &Vec<f64>| rows.iter().map(|row| column[*row]).collect::<Vec<_>>();
        detect_task_type(
            &columns.iter().flat_map(of_rows).collect::<Vec<_>>(),
            crate::infer::detectors::TASK_THRESHOLD,
        )
        .0
    };
    if columns.iter().all(|column| column.texts.is_none()) {
        let numbers = columns.iter().map(|column| column.numbers.clone());
        let numbers = numbers.collect::<Vec<_>>();
        let task = task.unwrap_or_else(|| detected(&numbers));
        let columns = match task {
            "regression" => numbers,
            _ => number_classes(&columns.iter().collect::<Vec<_>>(), &rows),
        };
        return Ok(ReadTargets {
            task,
            columns,
            warning: None,
        });
    }
    let (mut tasks, mut values) = (Vec::new(), Vec::new());
    for column in columns {
        let task = task.unwrap_or_else(|| match &column.texts {
            Some(texts) => {
                let cell = |row: &usize| (column.numbers[*row], texts[*row].clone());
                detect_target_task(&rows.iter().map(cell).collect::<Vec<_>>()).0
            }
            None => "regression",
        });
        tasks.push(task);
        values.push(match task {
            "regression" => column.numbers.clone(),
            _ => number_classes(&[column], &rows).remove(0),
        });
    }
    cells.retain(|(_, column, _)| tasks[*column] == "regression");
    let warning = (!cells.is_empty()).then(|| {
        format!(
            "{} A regression reads them as missing targets: their rows take no part in training and scores. Write a decimal point and no thousands separator, as in 1234.5.",
            list_unread(&cells, several)
        )
    });
    let task = task.unwrap_or_else(|| if several { detected(&values) } else { tasks[0] });
    Ok(ReadTargets {
        task,
        columns: values,
        warning,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_cells_use_the_training_classes_and_require_aligned_rows() {
        let column = TargetColumn::from_cells(&[serde_json::json!("b"), serde_json::json!("a")]);
        let columns = [column];
        let labels = read_targets(&columns, &[1, 0], Some("binary"), false).unwrap();
        assert_eq!(labels.columns, [vec![1., 0.]]);
        assert!(read_targets(&columns, &[2], None, false).is_err());
        assert!(read_targets(&columns, &[], Some("classes"), false).is_err());
    }

    fn text(cells: &[&str]) -> TargetColumn {
        TargetColumn::of_texts(cells.iter().map(|cell| Some(cell.to_string())).collect())
    }

    fn numbers(cells: &[f64]) -> TargetColumn {
        TargetColumn::of_numbers(cells.to_vec())
    }

    fn read(column: TargetColumn, trained: &[usize], task: Option<&'static str>) -> ReadTargets {
        read_targets(&[column], trained, task, false).unwrap()
    }

    #[test]
    fn numbers_beside_whole_numbers_are_not_rounded() {
        for offset in [1e-8, -1e-8] {
            let values = [
                1.5,
                1. + offset,
                2. + offset,
                7.25,
                1. + 2. * offset,
                2. + 2. * offset,
            ];
            // The training rows alone look like the classes 1 and 2.
            let measured = read(numbers(&values), &[1, 2, 4, 5], None);
            assert_eq!(
                (measured.task, &measured.columns[0][..]),
                ("regression", &values[..])
            );
            assert_eq!(read(numbers(&values[1..3]), &[], None).task, "regression");
        }
        let labels = [1.00000001, 1.00000002, 1.00000001, 1.00000002];
        let declared = read(numbers(&labels), &[0, 1], Some("binary"));
        assert_eq!(
            (declared.task, &declared.columns[0][..]),
            ("binary", &[0., 1., 0., 1.][..])
        );
    }

    #[test]
    fn classes_of_the_training_come_first() {
        let labels = text(&["c", "a", "b", "a", "0"]);
        let read_all = read(labels.clone(), &[], None);
        assert_eq!(
            (read_all.task, &read_all.columns[0][..]),
            ("multiclass", &[3., 1., 2., 1., 0.][..])
        );
        let trained = read(labels, &[0, 1], None);
        assert_eq!(
            (trained.task, &trained.columns[0][..]),
            ("binary", &[1., 0., 2., 0., 3.][..])
        );
        // Rows without a value say nothing about the classes.
        assert_eq!(
            read(text(&["", "b", "a"]), &[0], None).columns[0][1..],
            [1., 0.]
        );
        // Numbers have their own order, and names that look like numbers that of a text.
        assert_eq!(
            read(numbers(&[10., 9., 10.]), &[], None).columns[0],
            [1., 0., 1.]
        );
        assert_eq!(
            read(text(&["10", "9", "10"]), &[], None).columns[0],
            [0., 1., 0.]
        );
        assert_eq!(
            read(numbers(&[0.5, 0.25, 0.5]), &[], Some("binary")).columns[0],
            [1., 0., 1.]
        );
    }

    #[test]
    fn a_regression_keeps_its_numbers_and_says_what_it_cannot_read() {
        let measured = read(numbers(&[1., 2., f64::NAN]), &[], Some("regression"));
        assert_eq!(measured.columns[0][..2], [1., 2.]);
        assert!(measured.columns[0][2].is_nan() && measured.warning.is_none());
        assert_eq!(
            read(text(&["1.5", "2.25", ""]), &[], None).task,
            "regression"
        );
        let cells = [text(&["1.5", "<LOD", "nan"])];
        let warned = read_targets(&cells, &[], Some("regression"), false).unwrap();
        assert!(warned.columns[0][1].is_nan());
        assert!(warned
            .warning
            .unwrap()
            .starts_with("1 target cell(s) are not numbers (rows count from 0): row 1: '<LOD'."));
        // One name makes classes, unless missing targets are refused.
        assert_eq!(read(cells[0].clone(), &[], None).task, "binary");
        for task in [None, Some("regression")] {
            let refused = read_targets(&cells, &[], task, true).unwrap_err();
            assert!(refused.contains("na_policy 'abort'"), "{refused}");
        }
        assert!(read_targets(&[text(&["a", "b"])], &[], Some("regression"), false).is_err());
        assert!(read_targets(&[text(&["", "nan"])], &[], None, false).is_err());
        assert_eq!(
            read_targets(&[text(&["a", "b"])], &[], None, true)
                .unwrap()
                .task,
            "binary"
        );
    }

    #[test]
    fn the_columns_of_a_table_are_read_together_or_apart() {
        let table = [numbers(&[1., 2., 1.]), numbers(&[5., 5., 6.])];
        let shared = read_targets(&table, &[], None, false).unwrap();
        assert_eq!(
            (shared.task, &shared.columns[1][..]),
            ("multiclass", &[2., 2., 3.][..])
        );
        let mixed = [text(&["b", "a", "b"]), numbers(&[0.1, 2.2, 3.7])];
        let apart = read_targets(&mixed, &[], None, false).unwrap();
        assert_eq!(apart.columns, [vec![1., 0., 1.], vec![0.1, 2.2, 3.7]]);
        assert_eq!((apart.task, apart.warning), ("regression", None));
    }
}
