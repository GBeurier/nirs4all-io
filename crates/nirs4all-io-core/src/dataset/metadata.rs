// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What the user wrote beside the numbers: the columns that name the rows, the rows that conditions
//! select, and what a dataset is in a few words.
use std::collections::HashSet;

use dag_ml_data_core::NONE;
use indexmap::IndexMap;
use serde_json::{json, Map, Value};

use super::types::*;
use crate::public_dataset::is_reserved;
use crate::pyfmt::{py_repr, py_str_scalar};

/// The names of `rows` rows: the texts of the first of these columns that has another one in each
/// row, else none. The columns that a dataset cannot hold leave `metadata`, and the second answer has
/// their names.
pub fn name_samples(
    metadata: &mut IndexMap<String, Column>,
    columns: &[String],
    rows: usize,
) -> (Option<Vec<String>>, Vec<String>) {
    let names = columns.iter().find_map(|column| {
        let names = metadata.get(column)?.texts();
        let different = names.rows().iter().collect::<HashSet<_>>().len();
        let texts = (0..names.rows().len()).map(|row| names.text(row));
        let texts = texts.map(|text| Some(text?.to_owned()));
        let texts = texts.collect::<Option<Vec<_>>>()?;
        let named = texts.iter().all(|text| !text.trim().is_empty());
        (named && texts.len() == rows && different == rows).then_some(texts)
    });
    let reserved = metadata.keys().filter(|name| is_reserved(name)).cloned();
    let reserved = reserved.collect::<Vec<_>>();
    metadata.retain(|name, _| !is_reserved(name));
    (names, reserved)
}

/// Conditions on the rows of a dataset. A selected row meets all of them.
#[derive(Clone, Debug)]
pub struct Selector(Vec<Condition>);

#[derive(Clone, Debug)]
enum Condition {
    /// The name of the row is one of these.
    Samples(Vec<Value>),
    Partitions(Vec<String>),
    Metadata {
        column: String,
        wanted: Wanted,
    },
}

/// What a cell has to be: one of some values, or, in a column of numbers, in an interval.
#[derive(Clone, Debug)]
struct Wanted {
    values: Vec<Value>,
    interval: Option<Interval>,
}

/// The numbers between two bounds, or the others.
#[derive(Clone, Copy, Debug)]
pub(super) struct Interval {
    low: f64,
    high: f64,
    outside: bool,
}

impl Interval {
    /// Read `1..5`, `..5`, `>= 2` or `!= 3`.
    pub(super) fn read(text: &str) -> Option<Self> {
        let number = |text: &str| {
            let number = text.trim().parse::<f64>().ok();
            number.filter(|number| number.is_finite())
        };
        let interval = |low, high, outside| Self { low, high, outside };
        let text = text.trim();
        if let Some((low, high)) = text.split_once("..") {
            return match (low.is_empty(), high.is_empty()) {
                (true, true) => None,
                (true, false) => Some(interval(f64::NEG_INFINITY, number(high)?, false)),
                (false, true) => Some(interval(number(low)?, f64::INFINITY, false)),
                (false, false) => Some(interval(number(low)?, number(high)?, false)),
            };
        }
        let signs = ["<=", ">=", "==", "!=", "<>", "<", ">", "="];
        let sign = signs.into_iter().find(|sign| text.starts_with(sign))?;
        let bound = number(&text[sign.len()..])?;
        Some(match sign {
            "<=" => interval(f64::NEG_INFINITY, bound, false),
            ">=" => interval(bound, f64::INFINITY, false),
            "<" => interval(bound, f64::INFINITY, true),
            ">" => interval(f64::NEG_INFINITY, bound, true),
            sign => interval(bound, bound, matches!(sign, "!=" | "<>")),
        })
    }

    pub(super) fn has(&self, number: f64) -> bool {
        (self.low <= number && number <= self.high) != self.outside
    }
}

impl Wanted {
    fn read(wanted: &Value) -> Self {
        Self {
            values: values(wanted).to_vec(),
            interval: wanted.as_str().and_then(Interval::read),
        }
    }

    fn is(&self, cell: &Cell) -> bool {
        self.values.iter().any(|value| match (cell, value) {
            (Cell::None, value) => value.is_null(),
            (Cell::Number(cell, _), value) => value.as_f64() == Some(*cell),
            (Cell::Bool(cell), value) => value.as_bool() == Some(*cell),
            (Cell::Text(cell), value) => value.as_str() == Some(&**cell),
        })
    }

    /// Whether each cell is a wanted one. An empty cell is in no interval.
    fn rows(&self, cells: &Column) -> Vec<bool> {
        let is_number = |cell: Cell| matches!(cell, Cell::Number(..) | Cell::None);
        if let Some(interval) = &self.interval {
            if cells.cells().all(is_number) {
                let cells = cells.cells().map(|cell| match cell {
                    Cell::Number(cell, _) => interval.has(cell),
                    _ => false,
                });
                return cells.collect();
            }
        }
        let Column::Text(texts) = cells else {
            return cells.cells().map(|cell| self.is(&cell)).collect();
        };
        let words = texts.words().iter();
        let words = words.map(|word| self.is(&Cell::Text(word.clone())));
        let words = words.collect::<Vec<_>>();
        let empty = self.is(&Cell::None);
        let codes = texts.rows().iter();
        codes
            .map(|code| words.get(*code as usize).copied().unwrap_or(empty))
            .collect()
    }
}

/// A list of the user, or one value alone.
fn values(given: &Value) -> &[Value] {
    let list = given.as_array().map(Vec::as_slice);
    list.unwrap_or(std::slice::from_ref(given))
}

impl Selector {
    /// Read `{"partition": "test", "sample": ["a", "b"], "moisture": ">= 12"}`. A metadata column
    /// has a value, a list of values, or a comparison of its numbers.
    ///
    /// # Errors
    /// When it is not an object.
    pub fn read(given: &Value) -> Result<Self> {
        let given = given
            .as_object()
            .ok_or("give a selector with partition, sample or metadata columns")?;
        let condition = |(key, wanted): (&String, &Value)| match key.as_str() {
            "sample" => Some(Condition::Samples(values(wanted).to_vec())),
            "partition" if wanted == "all" => None,
            "partition" => {
                let names = values(wanted).iter().filter_map(Value::as_str);
                Some(Condition::Partitions(names.map(str::to_owned).collect()))
            }
            column => Some(Condition::Metadata {
                column: column.to_owned(),
                wanted: Wanted::read(wanted),
            }),
        };
        Ok(Self(given.iter().filter_map(condition).collect()))
    }
}

impl Dataset {
    /// The rows that the selector wants, in their order. A copy is a row like another one.
    ///
    /// # Errors
    /// When the dataset has no such sample, or no such metadata column.
    pub fn rows_where(&self, selector: &Selector) -> Result<Vec<u32>> {
        let mut kept = vec![true; self.len()];
        for condition in &selector.0 {
            let met = self.meets(condition)?;
            for (kept, met) in kept.iter_mut().zip(met) {
                *kept &= met;
            }
        }
        let rows = (0..).zip(kept);
        Ok(rows.filter_map(|(row, kept)| kept.then_some(row)).collect())
    }

    fn meets(&self, condition: &Condition) -> Result<Vec<bool>> {
        match condition {
            Condition::Samples(wanted) => {
                let names = wanted.iter().map(py_str_scalar).collect::<Vec<_>>();
                let places = self.rows.places(names.iter().map(String::as_str));
                let mut met = vec![false; self.len()];
                for (place, name) in places.into_iter().zip(wanted) {
                    if place == NONE {
                        return Err(format!("The dataset has no sample {}", py_repr(name)));
                    }
                    met[place as usize] = true;
                }
                Ok(met)
            }
            Condition::Partitions(wanted) => {
                let parts = &self.rows.partitions;
                let wanted = wanted.iter().filter_map(|name| parts.word(name));
                let wanted = wanted.collect::<Vec<_>>();
                let rows = parts.rows().iter();
                Ok(rows.map(|part| wanted.contains(part)).collect())
            }
            Condition::Metadata { column, wanted } => {
                let cells = self.metadata.get(column).ok_or_else(|| {
                    format!("Unknown selector '{column}'. Select by partition, sample, tag or metadata column")
                })?;
                Ok(wanted.rows(cells))
            }
        }
    }

    /// The metadata of a row: the name of each column, and its text.
    pub fn metadata_row(&self, row: usize) -> impl Iterator<Item = (&str, Option<String>)> {
        let columns = self.metadata.iter();
        columns.map(move |(name, cells)| (name.as_str(), cells.cell(row).text()))
    }

    /// What the dataset is, for a user: its name, its number of samples in each partition, its
    /// sources and its targets.
    pub fn summary(&self) -> Value {
        let sizes = self.rows.partition_sizes().into_iter();
        let sizes = sizes.map(|(part, size)| (part.to_string(), json!(size)));
        let sources = self.sources.iter().map(|source| {
            let columns = match source.values {
                Values::Series(_) => Some(source.width()),
                _ => source.axes.first().map(|axis| axis.size),
            };
            json!({"name": *source.name, "columns": columns})
        });
        let targets = self.target.as_ref().map(|target| {
            let names = target.names.iter().map(|name| json!(**name));
            names.collect::<Value>()
        });
        json!({
            "name": self.name,
            "samples": self.len(),
            "partitions": sizes.collect::<Map<_, _>>(),
            "sources": sources.collect::<Value>(),
            "targets": targets,
            "metadata": self.metadata.keys().collect::<Vec<_>>(),
        })
    }
}

#[cfg(test)]
#[path = "metadata_tests.rs"]
mod tests;
