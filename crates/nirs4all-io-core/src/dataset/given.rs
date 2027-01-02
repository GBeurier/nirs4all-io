// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What a user gives about the rows of a dataset, before [`GivenRows::build`] applies its rules.
use std::borrow::Cow;
use std::collections::HashSet;

use dag_ml_data_core::{Codes, NONE};
use indexmap::IndexMap;

use super::types::*;
use crate::dataset_rows::{no_column, Chosen, IdentityColumns, RowAggregate, RowSource};
use crate::pyfmt::{py_float_repr, py_repr_str};
use crate::row_settings::Declared;

/// The rows of a dataset as files or a host have them. The fields are those of
/// [`DatasetRows`](crate::dataset_rows::DatasetRows), with typed columns and with the numbers.
#[derive(Clone, Default)]
pub struct GivenRows {
    pub name: String,
    pub sources: Vec<GivenSource>,
    pub partitions: GivenPartitions,
    /// The name of each row, copies included.
    pub sample_ids: Option<Codes>,
    /// Nobody gave the names of `sample_ids`.
    pub numbered_rows: bool,
    // These labels are there for each row, copies included. Without them, columns give the labels.
    pub group_ids: Option<Codes>,
    pub origin_ids: Option<Codes>,
    pub unit_ids: Option<Codes>,
    pub repetition_ids: Option<Codes>,
    pub fold_ids: Option<Codes>,
    /// The cells of each target, without the copies. The last partitions can have none.
    pub targets: Vec<Column>,
    /// `float32` when the numbers of the targets have this precision.
    pub target_dtype: Option<String>,
    /// By default `y`, or `y0`, `y1` and so on.
    pub target_names: Vec<String>,
    pub counted_targets: bool,
    /// The cells of each metadata column, without the copies. The last partitions can have none.
    pub metadata: IndexMap<String, Column>,
    /// The last rows are copies: the row that each one copies.
    pub copies: Vec<u32>,
    pub folds: Vec<GivenFold>,
    /// The folds have the numbers of the rows, and not their names.
    pub folds_by_row: bool,
    pub task_type: Option<String>,
    /// Refuse a text among the numbers of a regression, instead of reading it as a missing value.
    pub refuse_missing: bool,
    pub identity: IdentityColumns,
    /// The groups that every fold keeps whole. By default the `group_id`.
    pub groups: Option<GivenGroups>,
    pub independent_unit_ids: Option<String>,
    pub repetition: Option<Declared<String>>,
    pub aggregate: Option<Declared<RowAggregate>>,
}

/// One table of numbers.
#[derive(Clone, Default)]
pub struct GivenSource {
    pub about: RowSource,
    /// None when the host keeps them.
    pub numbers: Option<Parts>,
}

/// The partition of each row, or the rows of each partition.
#[derive(Clone)]
pub enum GivenPartitions {
    /// One name for each row, or one name for all of them.
    Named(Codes),
    /// The rows go by partition, in the order of the partitions. The other rows are left out.
    Chosen(IndexMap<String, Chosen>),
}

impl Default for GivenPartitions {
    fn default() -> Self {
        Self::Chosen(IndexMap::new())
    }
}

#[derive(Clone)]
pub enum GivenGroups {
    /// The metadata column that has them.
    Column(String),
    /// The group of each row, without the copies.
    Rows(Column),
}

/// A fold by the names of its rows, or by their numbers.
#[derive(Clone)]
pub struct GivenFold {
    pub id: Option<String>,
    pub train: Column,
    pub validation: Column,
    /// The number of the cross-validation that the fold is a part of, from 0.
    pub repetition: u32,
}

impl GivenRows {
    /// A metadata column.
    ///
    /// # Errors
    /// When the dataset does not have it.
    pub(super) fn column(&self, name: &str) -> Result<&Column> {
        let column = self.metadata.get(name);
        column.ok_or_else(|| no_column(self.metadata.keys(), name))
    }

    pub(super) fn group_column(&self) -> Option<&String> {
        match &self.groups {
            Some(GivenGroups::Column(name)) => Some(name),
            Some(GivenGroups::Rows(_)) => None,
            None => self.identity.group_id.as_ref(),
        }
    }

    pub(super) fn sample_name_column(&self) -> Option<&String> {
        self.identity.sample_id.as_ref().or_else(|| {
            let (name, _) = self.metadata.get_key_value("sample_id")?;
            self.sample_ids.is_none().then_some(name)
        })
    }

    /// The `sample_id` column when it names specimens, which can have several scans, and not
    /// rows. The rows without metadata say nothing.
    fn specimen_column(&self) -> Option<&String> {
        let column = self.sample_name_column()?;
        if self.identity.observation_id.as_ref() == Some(column) {
            return None;
        }
        let GivenPartitions::Named(parts) = &self.partitions else {
            return None;
        };
        let names = match &self.origin_ids {
            Some(origins) => origins.clone(),
            None => of_one_kind(self.metadata.get(column)?).texts(),
        };
        if self.identity.observation_id.is_some() {
            return Some(column);
        }
        let measured = parts.rows().len().saturating_sub(self.copies.len());
        let mut rows = names.rows().iter().zip(parts.rows()).take(measured);
        let mut seen = HashSet::new();
        let repeated = rows.any(|(name, part)| *name != NONE && !seen.insert((name, part)));
        repeated.then_some(column)
    }

    /// The metadata column that names the sample of each row: `repetition`, a `sample_id` that
    /// names specimens, or the column of `aggregate`. `false` refuses the last one only: rows with
    /// the same name are always scans of one sample.
    pub(super) fn sample_column(&self) -> Option<&String> {
        if let Some(repetition) = &self.repetition {
            return repetition.given().or_else(|| self.specimen_column());
        }
        let how = self.aggregate.as_ref().and_then(Declared::given);
        let joined = how.map(|how| &how.column);
        self.specimen_column()
            .or(joined.filter(|column| !column.is_empty()))
    }

    /// What a user reads who wrote `repetition: false` beside names that several rows share.
    pub(super) fn refused_repetition(&self) -> Option<String> {
        let refused = matches!(self.repetition, Some(Declared::Refused));
        let column = refused.then(|| self.specimen_column())??;
        Some(format!("`repetition` is false, but several rows have the same `{column}`: they are scans of one sample and stay in one part of each fold. If `{column}` does not name the samples, rename the column."))
    }

    /// Complete `repetition` and `aggregate`. A dataset whose `sample_id` names specimens keeps
    /// them together whatever `aggregate` is. The partitions have the name of each row.
    ///
    /// The answer is a warning for a user who wrote `aggregate` alone.
    pub fn settle(&mut self) -> Option<String> {
        let repetition = self.repetition.as_ref().and_then(Declared::given);
        match (&mut self.aggregate, repetition) {
            (None, Some(column)) => {
                self.aggregate = Some(Declared::As(RowAggregate {
                    column: column.clone(),
                    ..Default::default()
                }));
            }
            (Some(Declared::As(how)), Some(column)) if how.column.is_empty() => {
                how.column.clone_from(column);
            }
            (Some(Declared::As(how)), None) if how.column.is_empty() => {
                let asked = *how != RowAggregate::default();
                self.aggregate = None;
                return asked.then(|| "`aggregate` names no column and there is no `repetition`: no prediction is joined. Write the metadata column that names the samples.".into());
            }
            _ => {}
        }
        let how = self.aggregate.as_ref().and_then(Declared::given)?;
        if self.repetition.is_some() || self.specimen_column().is_some() {
            return None;
        }
        let column = how.column.clone();
        let shown = py_repr_str(&column);
        self.repetition = Some(Declared::As(column));
        Some(format!("`aggregate` names the column {shown}, and nothing else names the sample of each row: the folds keep the rows with the same {shown} together. If this is what you want, write `repetition` with this column too. If not, write `repetition` as false, or with the column of the samples."))
    }
}

/// One cell, where its reader holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Read<'a> {
    None,
    Whole(i128),
    Number(f64),
    Bool(bool),
    Text(&'a str),
}

impl<'a> Read<'a> {
    fn of(cell: &'a Cell) -> Self {
        match cell {
            Cell::None => Self::None,
            Cell::Number(number, true) => Self::Whole(*number as i128),
            Cell::Number(number, false) => Self::Number(*number),
            Cell::Bool(cell) => Self::Bool(*cell),
            Cell::Text(text) => Self::Text(text),
        }
    }

    /// Whether the cell is a whole number that 64 bits can round.
    pub(crate) fn is_large(&self) -> bool {
        matches!(self, Self::Whole(number) if number.unsigned_abs() > LARGEST_WHOLE as u128)
    }

    fn number(self) -> f64 {
        match self {
            Self::Whole(number) => number as f64,
            Self::Number(number) => number,
            _ => f64::NAN,
        }
    }

    fn cell(self) -> Cell {
        match self {
            Self::None => Cell::None,
            Self::Whole(number) => Cell::Number(number as f64, true),
            Self::Number(number) if number.is_nan() => Cell::None,
            Self::Number(number) => Cell::Number(number, false),
            Self::Bool(cell) => Cell::Bool(cell),
            Self::Text(text) => Cell::Text(text.into()),
        }
    }

    /// The text of a cell in a column of texts.
    fn text(self) -> Option<Cow<'a, str>> {
        match self {
            Self::Text(text) => (!is_lost(text)).then_some(Cow::Borrowed(text)),
            Self::Bool(cell) => Some(Cow::Borrowed(if cell { "True" } else { "False" })),
            Self::Whole(number) => Some(Cow::Owned(number.to_string())),
            cell => cell.cell().text().map(Cow::Owned),
        }
    }
}

/// A blank text, or `nan`, which NumPy writes for a missing text.
fn is_lost(text: &str) -> bool {
    text.trim().is_empty() || matches!(text, "nan" | "NaN")
}

/// The kinds of some cells.
#[derive(Default)]
struct Kinds {
    whole: bool,
    decimal: bool,
    bools: bool,
    texts: bool,
}

impl Kinds {
    fn see(&mut self, cell: Read<'_>) {
        match cell {
            Read::None => {}
            Read::Whole(_) => self.whole = true,
            Read::Number(number) => self.decimal |= !number.is_nan(),
            Read::Bool(_) => self.bools = true,
            Read::Text(_) => self.texts = true,
        }
    }

    /// The column of cells that are all numbers, or all truth values. None for other cells.
    fn column<'a>(&self, cells: impl Iterator<Item = Read<'a>>) -> Option<Column> {
        let numbers = self.whole || self.decimal;
        if self.texts || numbers && self.bools {
            return None;
        }
        Some(if self.bools {
            let cell = |cell| match cell {
                Read::Bool(cell) => Some(cell),
                _ => None,
            };
            Column::of_bools(cells.map(cell))
        } else {
            let cells = cells.map(Read::number).collect::<Vec<_>>();
            Column::Numbers(cells.into(), self.whole && !self.decimal)
        })
    }
}

/// A column with the cells as they are, also when they are of several kinds.
pub(crate) fn as_is<'a>(cells: impl Iterator<Item = Read<'a>> + Clone) -> Column {
    let mut kinds = Kinds::default();
    cells.clone().for_each(|cell| kinds.see(cell));
    if let Some(column) = kinds.column(cells.clone()) {
        return column;
    }
    if kinds.whole || kinds.decimal || kinds.bools {
        return Column::Mixed(cells.map(Read::cell).collect());
    }
    Column::of_texts(cells.map(|cell| match cell {
        Read::Text(text) => Some(text),
        _ => None,
    }))
}

/// A column of one kind: numbers, truth values or texts. Beside a text, each cell is a text, and `2`
/// and `2.0` are one number: `2`. A whole number that 64 bits can round makes its column text. A
/// blank text and `nan` are cells without a value.
pub(crate) fn one_kind<'a>(cells: impl Iterator<Item = Read<'a>> + Clone) -> Column {
    let mut kinds = Kinds::default();
    for cell in cells.clone() {
        match cell {
            Read::Text(text) if text.trim().is_empty() => {}
            cell if cell.is_large() => kinds.texts = true,
            cell => kinds.see(cell),
        }
    }
    let column = kinds.column(cells.clone());
    column.unwrap_or_else(|| Column::of_texts(cells.map(Read::text)))
}

/// [`one_kind`] for the cells of a column.
pub(super) fn of_one_kind(column: &Column) -> Column {
    match column {
        Column::Numbers(..) | Column::Bools(_) => column.clone(),
        Column::Text(cells) => Column::Text(without_words(cells, is_lost)),
        Column::Mixed(cells) => one_kind(cells.iter().map(Read::of)),
    }
}

/// The column where the rows with these words have no text.
pub(super) fn without_words(cells: &Codes, lost: impl Fn(&str) -> bool) -> Codes {
    let lost = cells.words().iter().map(|word| lost(word));
    let lost = lost.collect::<Vec<_>>();
    if !lost.contains(&true) {
        return cells.clone();
    }
    let code = |code: &u32| match lost.get(*code as usize) {
        Some(true) => NONE,
        _ => *code,
    };
    let rows = cells.rows().iter().map(code).collect::<Vec<_>>();
    Codes::new(cells.words().iter().cloned(), rows).expect("the words of a column are distinct")
}

/// The text of a class, as Python writes the cell.
pub(super) fn class_text(cell: &Cell) -> Option<String> {
    match cell {
        Cell::None => None,
        Cell::Text(text) => Some(text.to_string()),
        Cell::Bool(cell) => Some(if *cell { "True" } else { "False" }.into()),
        Cell::Number(number, true) => Some((*number as i64).to_string()),
        Cell::Number(number, false) => Some(py_float_repr(*number)),
    }
}

/// The names of rows in a column of texts or of whole numbers.
///
/// # Errors
/// When a name is another number, or a truth value.
pub(super) fn row_names(column: &Column) -> Result<Codes> {
    let name = |cell: Cell| match cell {
        Cell::None => Ok(None),
        Cell::Text(text) => Ok(Some(text)),
        Cell::Number(number, _) if number.abs() > LARGEST_WHOLE => {
            Err("sample_ids at or above 2^53 need exact integers or text".to_owned())
        }
        Cell::Number(number, _) if number.fract() == 0.0 => {
            Ok(Some((number as i64).to_string().into()))
        }
        _ => Err("sample_ids must be text or whole numbers".into()),
    };
    if let Column::Text(names) = column {
        return Ok(names.clone());
    }
    let names = column.cells().map(name).collect::<Result<Vec<_>>>()?;
    Ok(Codes::of(names))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_column_has_one_kind() {
        let column = |cells: &[Read<'_>]| one_kind(cells.iter().copied());
        let texts = |cells: &[Option<&str>]| Column::of_texts(cells.iter().copied());
        assert_eq!(
            column(&[Read::Whole(2), Read::None]).cell(0),
            Cell::Number(2.0, true)
        );
        assert_eq!(
            column(&[Read::Whole(2), Read::Number(0.5), Read::Text(" ")]),
            Column::of_numbers(vec![2.0, 0.5, f64::NAN])
        );
        assert_eq!(
            column(&[Read::Whole(2), Read::Number(2.0), Read::Text("a")]),
            texts(&[Some("2"), Some("2"), Some("a")])
        );
        assert_eq!(
            column(&[Read::Bool(true), Read::Number(0.5), Read::Text("nan")]),
            texts(&[Some("True"), Some("0.5"), None])
        );
        // 64 bits do not hold this number.
        assert_eq!(
            column(&[Read::Whole(9_007_199_254_740_993), Read::Whole(1)]),
            texts(&[Some("9007199254740993"), Some("1")])
        );
        assert_eq!(
            of_one_kind(&texts(&[Some("nan"), Some("b"), Some("")])),
            texts(&[None, Some("b"), None])
        );
    }

    #[test]
    fn cells_of_several_kinds_stay_as_they_are() {
        let cells = [
            Read::Text(""),
            Read::Whole(2),
            Read::None,
            Read::Bool(false),
        ];
        let column = as_is(cells.into_iter());
        let expected = [
            Cell::Text("".into()),
            Cell::Number(2.0, true),
            Cell::None,
            Cell::Bool(false),
        ];
        assert_eq!(column.cells().collect::<Vec<_>>(), expected);
        let none = as_is([Read::None; 2].into_iter());
        assert_eq!((none.len(), none.has(0)), (2, false));
    }

    #[test]
    fn a_row_has_a_text_or_a_whole_number_for_a_name() {
        let numbers = Column::of_numbers(vec![1.0, f64::NAN]);
        let names = row_names(&numbers).unwrap();
        assert_eq!((names.text(0), names.text(1)), (Some("1"), None));
        for wrong in [2.5, 9_007_199_254_740_992.0] {
            assert!(row_names(&Column::of_numbers(vec![wrong])).is_err());
        }
        assert!(row_names(&Column::of_bools([Some(true)])).is_err());
    }
}
