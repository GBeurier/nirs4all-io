// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What a host and a view say to each other.
use std::borrow::Cow;
use std::ops::Index;
use std::sync::Arc;

use dag_ml_data_core::frame::{self, Frame, Table};
use dag_ml_data_core::{Codes, Numbers};
use indexmap::IndexMap;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};

use crate::dataset::types::*;

/// A question, a change or an answer: a small record, and named columns for the lists. The columns
/// can have different lengths.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Message {
    pub record: Value,
    pub columns: IndexMap<String, Column>,
}

impl From<Value> for Message {
    fn from(record: Value) -> Self {
        let columns = IndexMap::new();
        Self { record, columns }
    }
}

/// The fields of the record. A field that is not there is null.
impl Index<&str> for Message {
    type Output = Value;
    fn index(&self, name: &str) -> &Value {
        &self.record[name]
    }
}

impl Message {
    /// This message with one more column.
    pub fn with(mut self, name: impl Into<String>, column: Column) -> Self {
        self.columns.insert(name.into(), column);
        self
    }

    /// The list with this name: a column, or a short list in the record.
    pub fn column(&self, name: &str) -> Option<Column> {
        let listed = || self[name].as_array().map(|cells| column_of(cells));
        self.columns.get(name).cloned().or_else(listed)
    }

    /// The lists whose names start with `prefix`, without it.
    pub(super) fn under(&self, prefix: &str) -> IndexMap<String, Column> {
        let listed = self.record.as_object().into_iter().flatten();
        let names = self.columns.keys().chain(listed.map(|(name, _)| name));
        let named = names.filter_map(|name| {
            let cells = name.starts_with(prefix).then(|| self.column(name))??;
            Some((name[prefix.len()..].to_owned(), cells))
        });
        named.collect()
    }

    /// The lists `<prefix>0`, `<prefix>1` and so on.
    pub(super) fn numbered(&self, prefix: &str) -> Vec<Column> {
        let lists = (0..).map_while(|number| self.column(&format!("{prefix}{number}")));
        lists.collect()
    }

    /// A field of the record with its type.
    pub(super) fn read<T: DeserializeOwned>(&self, name: &str) -> Result<T> {
        read(self[name].clone())
    }

    /// The bytes of the message, as a frame.
    pub fn write(&self) -> Vec<u8> {
        self.frame().write()
    }

    /// The message as a frame. A column with cells of several kinds is a list in the record. The
    /// other ones are in one table for each length.
    pub(super) fn frame(&self) -> Frame<'_> {
        let mut record = Cow::Borrowed(&self.record);
        let mut tables = IndexMap::<usize, Vec<_>>::new();
        for (name, column) in &self.columns {
            let cells = match column {
                Column::Numbers(cells, true) => frame::Column::Int(Cow::Borrowed(cells)),
                Column::Numbers(cells, false) => frame::Column::F64(Cow::Borrowed(cells)),
                Column::Bools(cells) => frame::Column::Bool(Cow::Borrowed(cells)),
                Column::Text(cells) => frame::Column::Text {
                    values: cells
                        .words()
                        .iter()
                        .map(|word| Cow::Borrowed(&**word))
                        .collect(),
                    codes: Cow::Borrowed(cells.rows()),
                },
                Column::Mixed(cells) => {
                    record.to_mut()[name] = cells.iter().map(Cell::json).collect();
                    continue;
                }
            };
            let table = tables.entry(column.len()).or_default();
            table.push((Cow::Borrowed(name.as_str()), cells));
        }
        let tables = tables.into_iter().map(|(rows, columns)| Table {
            name: format!("{rows} rows").into(),
            rows,
            notes: Cow::default(),
            columns,
        });
        Frame {
            record,
            tables: tables.collect(),
            ..Frame::default()
        }
    }

    /// # Errors
    /// When the bytes are not a frame.
    pub fn read_from(bytes: &[u8]) -> Result<Self> {
        Self::of(Frame::read(bytes).map_err(|error| error.to_string())?)
    }

    pub(super) fn of(frame: Frame<'_>) -> Result<Self> {
        let columns = frame.tables.into_iter().flat_map(|table| table.columns);
        let columns = columns.map(|(name, cells)| {
            let cells = match cells {
                frame::Column::F64(cells) => Column::of_numbers(cells.into_owned()),
                frame::Column::Int(cells) => Column::Numbers(cells.into_owned().into(), true),
                frame::Column::Bool(cells) => Column::Bools(cells.into()),
                frame::Column::Text { values, codes } => {
                    let words = values.iter().map(|word| &**word);
                    let cells = Codes::new(words, codes.into_owned());
                    Column::Text(cells.ok_or_else(|| {
                        format!("the column `{name}` has a word twice, or a row without its word")
                    })?)
                }
            };
            Ok::<_, String>((name.into_owned(), cells))
        });
        let columns = columns.collect::<Result<_>>()?;
        let record = frame.record.into_owned();
        Ok(Self { record, columns })
    }
}

pub(super) fn read<T: DeserializeOwned>(value: Value) -> Result<T> {
    serde_json::from_value(value).map_err(|error| error.to_string())
}

/// A whole number that 64 bits can round.
pub(super) fn is_large(cell: &Value) -> bool {
    let size = cell.as_i64().map(i64::unsigned_abs).or(cell.as_u64());
    size.is_some_and(|size| size > LARGEST_WHOLE as u64)
}

/// A cell as a host writes it in a record. A whole number that 64 bits can round keeps its digits
/// as text.
pub(super) fn cell_of(cell: &Value) -> Cell {
    match cell {
        Value::Bool(cell) => Cell::Bool(*cell),
        Value::String(text) => Cell::Text(text.as_str().into()),
        cell if is_large(cell) => Cell::Text(cell.to_string().into()),
        cell => match cell.as_f64() {
            Some(number) => Cell::Number(number, !cell.is_f64()),
            None => Cell::None,
        },
    }
}

pub(super) fn column_of(cells: &[Value]) -> Column {
    stored(cells.iter().map(cell_of).collect())
}

/// The cells as they are, in the storage of their kind.
pub(super) fn stored(cells: Vec<Cell>) -> Column {
    let known = || cells.iter().filter(|cell| **cell != Cell::None);
    let number = |cell: &Cell| match cell {
        Cell::Number(number, _) => *number,
        _ => f64::NAN,
    };
    let numbers = || cells.iter().map(number).collect::<Vec<_>>();
    if known().all(|cell| matches!(cell, Cell::Number(_, true))) {
        Column::Numbers(numbers().into(), true)
    } else if known().all(|cell| matches!(cell, Cell::Number(..))) {
        Column::of_numbers(numbers())
    } else if known().all(|cell| matches!(cell, Cell::Bool(_))) {
        Column::of_bools(cells.iter().map(|cell| match cell {
            Cell::Bool(cell) => Some(*cell),
            _ => None,
        }))
    } else if known().all(|cell| matches!(cell, Cell::Text(_))) {
        Column::of_texts(cells.iter().map(|cell| match cell {
            Cell::Text(text) => Some(text),
            _ => None,
        }))
    } else {
        Column::Mixed(cells.into())
    }
}

/// Numbers of rows, or how many there are of something.
pub(super) fn counts(numbers: impl IntoIterator<Item = usize>) -> Column {
    let cells = numbers.into_iter().map(|number| number as f64);
    Column::Numbers(Numbers::from(cells.collect::<Vec<_>>()), true)
}

/// A column of `count` times this cell.
pub(super) fn repeated(cell: &Cell, count: usize) -> Column {
    match cell {
        Cell::None => Column::of_numbers(vec![f64::NAN; count]),
        Cell::Number(number, whole) => Column::Numbers(vec![*number; count].into(), *whole),
        Cell::Bool(cell) => Column::of_bools(std::iter::repeat_n(Some(*cell), count)),
        Cell::Text(text) => {
            let codes = Codes::new([Arc::clone(text)], vec![0; count]);
            Column::Text(codes.expect("there is one word"))
        }
    }
}

/// The record of an answer that says nothing.
pub(super) fn nothing() -> Message {
    json!({}).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_is_the_same_after_its_bytes() {
        let mixed = json!([1, "a", null, true]);
        let sent = Message::from(json!({"name": "flag", "short": [1, 2]}))
            .with("position", counts([2, 0, 1]))
            .with("values", column_of(mixed.as_array().unwrap()))
            .with(
                "metadata.site",
                Column::of_texts([Some("A"), None, Some("A")]),
            )
            .with("fold.0.train", counts([]))
            .with("seen", Column::of_bools([Some(true), None, Some(false)]))
            .with("bands", Column::of_numbers(vec![1000.0, 1010.5]));
        let read = Message::read_from(&sent.write()).unwrap();
        for (name, column) in &sent.columns {
            assert_eq!(read.column(name).as_ref(), Some(column), "{name}");
        }
        assert_eq!(read["name"], "flag");
        assert_eq!(read["values"], mixed);
        assert_eq!(read.column("short"), Some(counts([1, 2])));
        assert_eq!(read.column("name"), None);
        let metadata = read.under("metadata.");
        assert_eq!(metadata.keys().collect::<Vec<_>>(), ["site"]);
        assert!(Message::read_from(b"{}").is_err());
    }

    #[test]
    fn a_large_whole_number_keeps_its_digits() {
        let cells = json!([9_007_199_254_740_993_u64, 1]);
        let column = column_of(cells.as_array().unwrap());
        assert_eq!(column.cell(0), Cell::Text("9007199254740993".into()));
        assert_eq!(column.cell(1), Cell::Number(1.0, true));
    }

    #[test]
    fn one_cell_fills_a_column() {
        for cell in [
            Cell::None,
            Cell::Number(2.0, true),
            Cell::Bool(false),
            Cell::Text("a".into()),
        ] {
            let column = repeated(&cell, 2);
            assert!(column.len() == 2 && column.cells().all(|other| other == cell));
        }
    }
}
