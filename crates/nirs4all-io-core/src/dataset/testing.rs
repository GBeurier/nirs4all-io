// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Small datasets for the tests.
use dag_ml_data_core::{Codes, Matrix};

use super::types::*;

/// Texts, where an empty one is a row without text.
pub(super) fn codes(cells: &[&str]) -> Codes {
    Codes::of(cells.iter().map(|cell| (!cell.is_empty()).then_some(*cell)))
}

/// A table of numbers of `width` columns.
pub(super) fn table(name: &str, cells: Vec<f64>, width: usize) -> Source {
    let rows = cells.len() / width;
    let values = Values::Numbers(Matrix::new(cells, rows).unwrap().into());
    let axes = [Axis::new("feature", width)];
    Source::new(name, Representation::NumericTable, values, axes)
}

/// Rows with the numbers 0, 1, 2 and so on, in a source `x` of one column.
pub(super) fn rows(names: &[&str], partitions: &[&str]) -> Dataset {
    let numbers = (0..names.len()).map(|row| row as f64).collect();
    let names = sample_names(names.iter().copied()).unwrap();
    let rows = Rows::new(names, codes(partitions));
    Dataset::new("test", rows, vec![table("x", numbers, 1)])
}

/// Targets with the names `y0`, `y1` and so on.
pub(super) fn target(columns: Vec<Column>) -> Option<Target> {
    let names = (0..columns.len()).map(|column| format!("y{column}").into());
    Some(Target {
        names: names.collect(),
        columns,
        names_from: NamesFrom::User,
    })
}
