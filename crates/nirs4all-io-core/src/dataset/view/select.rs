// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The rows that a user names, or describes by their labels.
use std::collections::{HashMap, HashSet};

use serde_json::Value;

use super::message::{cell_of, column_of, Message};
use super::DatasetView;
use crate::dataset::metadata::Interval;
use crate::dataset::types::*;
use crate::pyfmt::py_repr;

/// What a selector asks of one column: these cells, or the numbers of a comparison.
pub(super) enum Wanted {
    /// One cell. Beside numbers, a text such as `> 0.5` or `0.3..0.7` is a comparison.
    One(Cell),
    Any(Column),
}

impl Wanted {
    fn of(wanted: &Value) -> Self {
        match wanted {
            Value::Array(cells) => Self::Any(column_of(cells)),
            cell => Self::One(cell_of(cell)),
        }
    }

    fn cells(&self) -> Column {
        match self {
            Self::One(cell) => super::message::repeated(cell, 1),
            Self::Any(cells) => cells.clone(),
        }
    }
}

/// The conditions on the rows, which have to agree with all of them.
pub(super) type Selector = Vec<(String, Wanted)>;

impl Message {
    /// The `selector` of the record, and the columns `selector.<name>` for long lists.
    pub(super) fn selector(&self) -> Selector {
        let short = self["selector"].as_object().into_iter().flatten();
        let short = short.map(|(name, wanted)| (name.clone(), Wanted::of(wanted)));
        let long = self.under("selector.").into_iter();
        let long = long.map(|(name, cells)| (name, Wanted::Any(cells)));
        short.chain(long).collect()
    }
}

/// Some cells, to look up others. Two equal numbers are one cell, whole or not.
struct CellSet {
    none: bool,
    bools: [bool; 2],
    numbers: HashSet<u64>,
    texts: HashSet<Name>,
}

impl CellSet {
    fn of(column: &Column) -> Self {
        let mut set = Self {
            none: false,
            bools: [false; 2],
            numbers: HashSet::new(),
            texts: HashSet::new(),
        };
        for cell in column.cells() {
            match cell {
                Cell::None => set.none = true,
                Cell::Bool(cell) => set.bools[usize::from(cell)] = true,
                Cell::Number(number, _) => {
                    set.numbers.insert((number + 0.0).to_bits());
                }
                Cell::Text(text) => {
                    set.texts.insert(text);
                }
            }
        }
        set
    }

    fn has_number(&self, number: f64) -> bool {
        match number.is_nan() {
            true => self.none,
            false => self.numbers.contains(&(number + 0.0).to_bits()),
        }
    }

    /// Whether each cell of a column is one of these.
    fn matches(&self, column: &Column) -> Vec<bool> {
        match column {
            Column::Numbers(cells, _) => cells.iter().map(|cell| self.has_number(*cell)).collect(),
            Column::Bools(cells) => {
                let found = |cell: &u8| self.bools.get(usize::from(*cell)).unwrap_or(&self.none);
                cells.iter().map(|cell| *found(cell)).collect()
            }
            Column::Text(cells) => {
                let words = cells.words().iter().map(|word| self.texts.contains(word));
                let words = words.collect::<Vec<_>>();
                let found = |code: &u32| words.get(*code as usize).unwrap_or(&self.none);
                cells.rows().iter().map(|code| *found(code)).collect()
            }
            Column::Mixed(cells) => {
                let found = |cell: &Cell| match cell {
                    Cell::None => self.none,
                    Cell::Bool(cell) => self.bools[usize::from(*cell)],
                    Cell::Number(number, _) => self.has_number(*number),
                    Cell::Text(text) => self.texts.contains(text),
                };
                cells.iter().map(found).collect()
            }
        }
    }
}

/// Whether each cell of a column is wanted, and whether a row after its end is.
fn wanted_cells(column: &Column, wanted: &Wanted) -> (Vec<bool>, bool) {
    if let (Column::Numbers(cells, _), Wanted::One(Cell::Text(text))) = (column, wanted) {
        if let Some(interval) = Interval::read(text) {
            let cells = cells
                .iter()
                .map(|cell| !cell.is_nan() && interval.has(*cell));
            return (cells.collect(), false);
        }
    }
    let set = CellSet::of(&wanted.cells());
    (set.matches(column), set.none)
}

impl DatasetView {
    /// The rows with these names, in the order of the names.
    pub(super) fn places(&self, names: &Column) -> Result<Vec<usize>> {
        let names_of = names.texts();
        let known = self.ids().texts();
        // The row of each word.
        let mut rows = vec![None; known.words().len()];
        let codes = known.rows().iter().enumerate();
        codes.for_each(|(row, code)| rows[*code as usize] = Some(row));
        let words = known.words().iter().zip(rows);
        let rows = words.collect::<HashMap<_, Option<usize>>>();
        let words = names_of
            .words()
            .iter()
            .map(|word| rows.get(word).copied().flatten());
        let words = words.collect::<Vec<_>>();
        let place = |(at, code): (usize, &u32)| {
            let place = words.get(*code as usize).copied().flatten();
            place.ok_or_else(|| {
                let name = names.cell(at).json();
                format!("The dataset has no sample {}", py_repr(&name))
            })
        };
        names_of.rows().iter().enumerate().map(place).collect()
    }

    /// The rows that agree with the selector, in the order of the dataset. An `individual` row has
    /// its own name and its own tags. Otherwise, a copy has those of its original too.
    pub(super) fn positions(
        &self,
        selector: &Selector,
        include_augmented: bool,
        individual: bool,
    ) -> Result<Vec<usize>> {
        let count = match individual || include_augmented {
            true => self.len(),
            false => self.originals(),
        };
        let mut rows = (0..count).collect::<Vec<_>>();
        for (name, wanted) in selector {
            match name.as_str() {
                "sample" => {
                    let mut named = vec![false; self.len()];
                    for row in self.places(&wanted.cells())? {
                        named[row] = true;
                    }
                    rows.retain(|row| named[*row] || !individual && named[self.original(*row)]);
                }
                "partition" => {
                    let every = matches!(wanted, Wanted::One(Cell::Text(name)) if **name == *"all");
                    if !every {
                        let parts = Column::Text(self.parts().clone());
                        let found = CellSet::of(&wanted.cells()).matches(&parts);
                        rows.retain(|row| found[*row]);
                    }
                }
                _ => {
                    let (cells, tag) = self.selector_column(name)?;
                    let (found, after) = wanted_cells(cells, wanted);
                    rows.retain(|row| {
                        let row = match tag && individual {
                            true => *row,
                            false => self.original(*row),
                        };
                        found.get(row).copied().unwrap_or(after)
                    });
                }
            }
        }
        Ok(rows)
    }

    /// A tag, which has a cell for each copy too, or a metadata column.
    pub(super) fn selector_column(&self, name: &str) -> Result<(&Column, bool)> {
        if let Some(cells) = self.tags.get(name) {
            return Ok((cells, true));
        }
        let column = self.rows.metadata.get(name);
        column.map(|cells| (cells, false)).ok_or_else(|| {
            format!(
                "Unknown selector '{name}'. Select by partition, sample, tag or metadata column"
            )
        })
    }

    /// The places of the chosen rows in a matrix (`x`), in the metadata table (`metadata`) or in
    /// the targets (`y`), where a copy has the place of its original. For `places`, the rows with
    /// the names in `sample`.
    ///
    /// # Errors
    /// When a name or a column is not in the dataset, and when there are more targets than samples.
    pub fn indices(&self, kind: &str, options: &Message) -> Result<Vec<usize>> {
        if kind == "places" {
            return self.places(&options.names("sample"));
        }
        let mut selector = options.selector();
        if kind == "y" && matches!(options["selector"]["y"].as_str(), Some("raw" | "numeric")) {
            selector.retain(|(name, _)| name != "y");
        }
        let mut rows = self.positions(&selector, options["include_augmented"] != false, false)?;
        if !matches!(kind, "y" | "metadata") {
            return Ok(rows);
        }
        for row in &mut rows {
            *row = self.original(*row);
        }
        if kind == "y" {
            let count = self.target_rows();
            if count > self.originals() {
                self.check_paired(count, "targets")?;
            }
            rows.retain(|row| *row < count);
        }
        Ok(rows)
    }
}

impl Message {
    /// A name or a list of names.
    pub(super) fn names(&self, field: &str) -> Column {
        let one = || Wanted::of(&self[field]).cells();
        self.column(field).unwrap_or_else(one)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn found(column: &Column, wanted: Value) -> (Vec<bool>, bool) {
        wanted_cells(column, &Wanted::of(&wanted))
    }

    #[test]
    fn cells_are_compared_by_their_kind() {
        let numbers = Column::Numbers(vec![1.0, f64::NAN, -0.0].into(), true);
        assert_eq!(
            found(&numbers, json!([1.0, 0])),
            (vec![true, false, true], false)
        );
        assert_eq!(
            found(&numbers, json!(null)),
            (vec![false, true, false], true)
        );
        assert_eq!(found(&numbers, json!("1")), (vec![false; 3], false));
        let texts = Column::of_texts([Some("> 0"), None]);
        assert_eq!(found(&texts, json!("> 0")), (vec![true, false], false));
        let bools = Column::of_bools([Some(true), None]);
        assert_eq!(found(&bools, json!([true, null])), (vec![true, true], true));
        let mixed = column_of(&[json!("a"), json!(1), json!(true), json!(null)]);
        let expected = (vec![true, false, true, false], false);
        assert_eq!(found(&mixed, json!(["a", true])), expected);
    }
}
