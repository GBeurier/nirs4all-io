// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Columns that grow or change: the metadata and the tags of a dataset that a user still edits.
use serde_json::json;

use super::message::{column_of, counts, repeated, stored, Message};
use super::{DatasetView, INDEX};
use crate::dataset::append::joined_codes;
use crate::dataset::given::of_one_kind;
use crate::dataset::types::*;

/// The cells of `first`, then those of `more`.
pub(super) fn joined(first: &Column, more: &Column) -> Column {
    match (first, more) {
        (Column::Text(first), Column::Text(more)) => Column::Text(joined_codes(first, more)),
        (Column::Numbers(first, whole), Column::Numbers(more, other)) if whole == other => {
            let cells = first.iter().chain(more.iter()).copied();
            Column::Numbers(cells.collect::<Vec<_>>().into(), *whole)
        }
        _ => stored(first.cells().chain(more.cells()).collect()),
    }
}

/// These cells, then `count` cells without a value.
pub(super) fn followed_by_none(cells: &Column, count: usize) -> Column {
    joined(cells, &repeated(&Cell::None, count))
}

/// The column with other cells at these rows.
fn replaced(column: &Column, rows: &[usize], values: &Column) -> Column {
    let mut cells = column.cells().collect::<Vec<_>>();
    for (row, cell) in rows.iter().zip(values.cells()) {
        cells[*row] = cell;
    }
    stored(cells)
}

impl DatasetView {
    /// Each tag has a cell for each row, also for the new ones.
    pub(super) fn complete_tags(&mut self) {
        let rows = self.len();
        for tag in self.tags.values_mut() {
            *tag = followed_by_none(tag, rows - tag.len());
        }
    }

    pub(super) fn set_tag(&mut self, options: &Message) -> Result<()> {
        let name = options["name"].as_str();
        let name = name.ok_or("Give the name of the tag")?;
        if INDEX.contains(&name) || self.rows.metadata.contains_key(name) {
            return Err(format!("The dataset already has a column '{name}'"));
        }
        let rows = self.places(&options.names("sample"))?;
        let values = options.column("values").unwrap_or_else(|| {
            let one = column_of(std::slice::from_ref(&options["values"]));
            repeated(&one.cell(0), rows.len())
        });
        if rows.len() != values.len() {
            return Err(format!(
                "{} rows and {} values of the tag '{name}'",
                rows.len(),
                values.len()
            ));
        }
        let none = || repeated(&Cell::None, self.len());
        let tag = self.tags.get(name).cloned().unwrap_or_else(none);
        let tag = replaced(&tag, &rows, &values);
        self.tags.insert(name.into(), tag);
        Ok(())
    }

    /// The number of rows that have metadata.
    pub(super) fn metadata_rows(&self) -> usize {
        self.rows.metadata.values().next().map_or(0, Column::len)
    }

    /// Put a column of one kind in the metadata. A text among numbers makes the column text, so the
    /// cells of the user stay beside it for the next change.
    pub(super) fn set_column(&mut self, name: String, cells: Column) {
        let column = of_one_kind(&cells);
        if column == cells {
            self.original_cells.remove(&name);
        } else {
            self.original_cells.insert(name.clone(), cells);
        }
        self.rows.metadata.insert(name, column);
    }

    pub(super) fn add_metadata(&mut self, options: &Message) -> Result<Message> {
        let before = self.metadata_rows();
        let mut added = options.under("metadata.");
        let count = added.values().next().map_or(0, Column::len);
        if added.values().any(|cells| cells.len() != count) {
            return Err("Metadata columns need the same number of rows".into());
        }
        for name in added.keys() {
            let column = self.rows.metadata.entry(name.clone());
            column.or_insert_with(|| repeated(&Cell::None, before));
        }
        for (name, column) in std::mem::take(&mut self.rows.metadata) {
            let cells = self.original_cells.remove(&name).unwrap_or(column);
            let cells = match added.swap_remove(&name) {
                Some(more) => joined(&cells, &more),
                None => followed_by_none(&cells, count),
            };
            self.set_column(name, cells);
        }
        let after = before + count;
        self.name_added_rows(before.max(self.named), after)?;
        let from = match before {
            0 => self.named,
            before => before,
        };
        if from < self.originals() {
            self.label(from)?;
        }
        let warning = self.earlier("metadata", before, after);
        let answer = Message::from(json!({ "warning": warning }));
        let columns = self.rows.metadata.iter();
        Ok(columns.fold(answer, |answer, (name, cells)| {
            answer.with(format!("metadata.{name}"), cells.clone())
        }))
    }

    pub(super) fn add_metadata_column(&mut self, options: &Message) -> Result<Message> {
        let name = options["column"].as_str().unwrap_or_default();
        let values = options
            .column("values")
            .ok_or("Give one value for each row")?;
        let rows = self.metadata_rows();
        if rows == 0 {
            return Err("No metadata available. Add metadata first.".into());
        }
        if self.rows.metadata.contains_key(name) {
            return Err(format!("Column '{name}' already exists"));
        }
        if values.len() != rows {
            return Err(format!(
                "Values length {} != metadata rows {rows}",
                values.len()
            ));
        }
        self.change_column(name, values, &[])
    }

    pub(super) fn update_metadata(&mut self, options: &Message) -> Result<Message> {
        let name = options["column"].as_str().unwrap_or_default();
        let values = options
            .column("values")
            .ok_or("Give one value for each row")?;
        let column = self.metadata_column(name)?;
        let rows = self.indices("metadata", options)?;
        if values.len() != rows.len() {
            return Err(format!(
                "Length mismatch: {} rows and {} values",
                rows.len(),
                values.len()
            ));
        }
        let cells = self.original_cells.get(name).unwrap_or(column);
        if rows.iter().any(|row| *row >= cells.len()) {
            return Err("This sample has no metadata".into());
        }
        let cells = replaced(cells, &rows, &values);
        self.change_column(name, cells, &rows)
    }

    /// A corrected column names its samples, units and groups again.
    fn change_column(&mut self, name: &str, cells: Column, rows: &[usize]) -> Result<Message> {
        self.set_column(name.into(), cells);
        self.forget_labels(name);
        self.label(self.originals())?;
        let column = self.rows.metadata[name].clone();
        Ok(Message::default()
            .with(format!("metadata.{name}"), column)
            .with("position", counts(rows.iter().copied())))
    }

    /// # Errors
    /// When the dataset has no such column.
    pub(super) fn metadata_column(&self, name: &str) -> Result<&Column> {
        if self.rows.metadata.is_empty() {
            return Err("No metadata available".into());
        }
        self.rows.column(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dag_ml_data_core::NONE;

    #[test]
    fn joined_cells_keep_their_kind() {
        let whole = counts([1, 2]);
        let decimal = Column::of_numbers(vec![0.5]);
        let both = joined(&whole, &decimal);
        assert_eq!(both.cell(0), Cell::Number(1.0, false));
        assert_eq!(both.cell(2), Cell::Number(0.5, false));
        let texts = joined(&repeated(&Cell::None, 1), &Column::of_texts([Some("a")]));
        assert!(matches!(&texts, Column::Text(cells) if cells.rows() == [NONE, 0]));
        let pending = replaced(&whole, &[1], &Column::of_texts([Some("pending")]));
        assert!(matches!(pending, Column::Mixed(_)));
        assert_eq!(replaced(&pending, &[1], &counts([3])), counts([1, 3]));
    }
}
