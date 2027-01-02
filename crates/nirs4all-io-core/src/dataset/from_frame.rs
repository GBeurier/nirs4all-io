// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A dataset in a frame: numbers as arrays, and one column for what each row has.
//!
//! A host declares a dataset with the fields of [`DatasetRows`](crate::dataset_rows::DatasetRows) in
//! `rows`, its `sources`, and the columns `row.name`, `target.<name>` and so on. The answer to a host
//! has the written form in `dataset`, and can be read again.
use std::borrow::Cow;
use std::collections::HashMap;

use dag_ml_data_core::frame::{self, Array, Frame, Order, Table};
use dag_ml_data_core::{Codes, Matrix, Numbers};
use indexmap::IndexMap;
use serde_json::{Map, Value};

use super::check::CheckedDataset;
use super::given::{of_one_kind, row_names, GivenGroups, GivenPartitions, GivenRows};
use super::record::{read_item, read_record};
use super::record_cells::{Block, Blocks};
use super::record_write::{item, Beside};
use super::types::*;
use crate::dataset_item::rows_of_shapes;

impl Dataset {
    /// Read the dataset of a frame, which a host declares or which [`CheckedDataset::frame`] wrote.
    /// `lent` has the numbers of the arrays that the host gives beside the frame, in row order: one
    /// place for each array, or nothing at all.
    ///
    /// # Errors
    /// When an array or a column has not the shape that the record says, and those of
    /// [`GivenRows::build`] and [`Dataset::from_record`].
    pub fn from_frame(frame: Frame<'_>, lent: Vec<Option<Numbers>>) -> Result<Built> {
        let (record, blocks) = open(frame, lent)?;
        if record.get("schema").is_some() {
            return read_record(&record, &blocks);
        }
        if record.get("dataset").is_some() {
            return read_item(&record, &blocks);
        }
        declared(&record, blocks)?.build()
    }
}

impl GivenRows {
    /// The rows that a host declares in a frame. `lent` is that of [`Dataset::from_frame`]. An array
    /// whose numbers stay with the host has only its shape.
    ///
    /// # Errors
    /// When an array or a column has not the shape that the record says.
    pub fn from_frame(frame: Frame<'_>, lent: Vec<Option<Numbers>>) -> Result<Self> {
        let (record, blocks) = open(frame, lent)?;
        declared(&record, blocks)
    }
}

/// The text of a frame, and what it holds beside it.
fn open(frame: Frame<'_>, lent: Vec<Option<Numbers>>) -> Result<(Cow<'_, Value>, Blocks)> {
    let mut blocks = Blocks::default();
    for (name, cells) in frame.tables.into_iter().flat_map(|table| table.columns) {
        let cells = column(cells);
        let cells = cells.ok_or_else(|| format!("the column `{name}` has one text twice"))?;
        if blocks.columns.insert(name.to_string(), cells).is_some() {
            return Err(format!("the frame has two columns `{name}`"));
        }
    }
    if !lent.is_empty() && lent.len() != frame.arrays.len() {
        return Err(format!(
            "the frame has {} arrays, and {} are lent",
            frame.arrays.len(),
            lent.len()
        ));
    }
    let lent = lent.into_iter().chain(std::iter::repeat(None));
    let arrays = frame.arrays.into_iter().zip(lent);
    blocks.arrays = arrays
        .map(|(array, lent)| block(array, lent))
        .collect::<Result<_>>()?;
    Ok((frame.record, blocks))
}

fn column(cells: frame::Column<'_>) -> Option<Column> {
    Some(match cells {
        frame::Column::F64(cells) => Column::of_numbers(cells.into_owned()),
        frame::Column::Int(cells) => Column::Numbers(cells.into_owned().into(), true),
        frame::Column::Bool(cells) => Column::Bools(cells.into()),
        frame::Column::Text { values, codes } => {
            Column::Text(Codes::new(values.iter().map(|word| &**word), &*codes)?)
        }
    })
}

fn block(array: Array<'_>, lent: Option<Numbers>) -> Result<Block> {
    let written = array.numbers.filter(|_| lent.is_none());
    if written.is_some() && array.order == Order::Column && array.shape.len() > 1 {
        return Err(format!("the array `{}` is not in row order", array.name));
    }
    let numbers = lent.or(written.map(|cells| cells.into_owned().into()));
    let count = array.shape.iter().product::<usize>();
    if array.shape.is_empty() || numbers.as_ref().is_some_and(|cells| cells.len() != count) {
        return Err(format!(
            "the array `{}` has not the numbers of its shape {:?}",
            array.name, array.shape
        ));
    }
    Ok(Block {
        shape: array.shape,
        numbers,
    })
}

/// The array of each source, with the fields of the source. Without `sources`, each array is one.
fn sources(record: &Value, arrays: usize) -> Result<Vec<(usize, Value)>> {
    let sources = match &record["sources"] {
        Value::Null => return Ok((0..arrays).map(|at| (at, Map::new().into())).collect()),
        sources => sources.as_array().ok_or("`sources` is a list")?,
    };
    let array = |source: &Value| {
        let place = source["values"]["array"].as_u64();
        let place = place.and_then(|place| usize::try_from(place).ok());
        let place = place.filter(|place| *place < arrays);
        let place = place.ok_or("a source needs its array: `\"values\": {\"array\": 0}`")?;
        let mut fields = source.clone();
        if let Some(fields) = fields.as_object_mut() {
            fields.remove("values");
        }
        Ok((place, fields))
    };
    sources.iter().map(array).collect()
}

/// The rows that a host declares.
fn declared(record: &Value, blocks: Blocks) -> Result<GivenRows> {
    let mut rows = match &record["rows"] {
        Value::Null => Map::new(),
        rows => rows.as_object().ok_or("`rows` is an object")?.clone(),
    };
    let (places, fields): (Vec<_>, Vec<_>) =
        sources(record, blocks.arrays.len())?.into_iter().unzip();
    let (mut shapes, mut numbers) = (Vec::new(), Vec::new());
    for (number, place) in places.into_iter().enumerate() {
        let block = &blocks.arrays[place];
        let [count, width] = block.shape[..] else {
            return Err(format!(
                "the matrix {number} has {} axes: a table has rows and columns",
                block.shape.len()
            ));
        };
        if count == 0 || width == 0 {
            return Err(format!(
                "the matrix {number} is empty: a source needs a row and a column"
            ));
        }
        shapes.push((count, width));
        let cells = block.numbers.clone();
        let cells = cells.and_then(|cells| Matrix::from_numbers(cells, count));
        numbers.push(cells.map(Parts::from));
    }
    rows.insert("sources".into(), fields.into());
    // A null keeps the place of a column of the table among those of the text.
    let mut order = HashMap::new();
    if let Some(metadata) = rows.get_mut("metadata").and_then(Value::as_object_mut) {
        order.extend(metadata.keys().cloned().zip(0..));
        metadata.retain(|_, cells| !cells.is_null());
    }
    let mut given = rows_of_shapes(rows, &shapes)?.given(numbers)?;
    read_columns(&mut given, blocks.columns)?;
    let place = |name: &String| order.get(name).copied().unwrap_or(usize::MAX);
    given
        .metadata
        .sort_by(|one, _, other, _| place(one).cmp(&place(other)));
    Ok(given)
}

/// Put the columns of the rows in their fields.
fn read_columns(given: &mut GivenRows, mut columns: IndexMap<String, Column>) -> Result<()> {
    if let Some(copied) = columns.shift_remove("row.copy_of") {
        given.copies = read_copies(&copied)?;
    }
    let copies = given.copies.len();
    // The cells of a copy are those of its row.
    let measured = |cells: Column| match copies {
        0 => cells,
        copies => {
            let count = cells.len().saturating_sub(copies) as u32;
            cells.at(&(0..count).collect::<Vec<_>>())
        }
    };
    let mut targets = Vec::new();
    for (name, cells) in columns {
        let Some((kind, label)) = name.split_once('.') else {
            return Err(unknown(&name));
        };
        match (kind, label) {
            ("row", "name") => given.sample_ids = Some(row_names(&cells)?),
            ("row", "partition") => given.partitions = GivenPartitions::Named(cells.texts()),
            ("row", "fold") => given.fold_ids = Some(cells.texts()),
            ("row", "group") => {
                given.groups = Some(GivenGroups::Rows(of_one_kind(&measured(cells))));
            }
            ("row", "origin") => given.origin_ids = Some(cells.texts()),
            ("row", "unit") => given.unit_ids = Some(cells.texts()),
            ("row", "repetition") => given.repetition_ids = Some(cells.texts()),
            ("target", label) => {
                targets.push(label.to_owned());
                given.targets.push(measured(cells));
            }
            ("metadata", label) => {
                let cells = of_one_kind(&measured(cells));
                given.metadata.insert(label.to_owned(), cells);
            }
            _ => return Err(unknown(&name)),
        }
    }
    // The column `target.` is a target that nobody named.
    if given.target_names.len() < given.targets.len() && targets.iter().any(|name| !name.is_empty())
    {
        given.target_names.extend(targets);
    }
    Ok(())
}

fn unknown(name: &str) -> String {
    format!("the rows have no column `{name}`: write `row.name`, `row.partition`, `row.fold`, `row.group`, `row.origin`, `row.unit`, `row.repetition`, `row.copy_of`, `target.<name>` or `metadata.<name>`")
}

/// The row that each of the last rows copies.
fn read_copies(copied: &Column) -> Result<Vec<u32>> {
    let wrong = "`row.copy_of` has the number of the row that each row copies, counted from 0";
    let mut copies = Vec::new();
    for cell in copied.cells() {
        match cell {
            Cell::None if copies.is_empty() => {}
            Cell::None => return Err("Copies must follow the measured rows".into()),
            Cell::Number(row, _)
                if row.fract() == 0.0 && (0.0..copied.len() as f64).contains(&row) =>
            {
                copies.push(row as u32);
            }
            _ => return Err(wrong.into()),
        }
    }
    Ok(copies)
}

/// The answer to a host: the written form of a dataset, with its cells beside it.
pub struct DatasetFrame {
    /// The written form in `dataset`, with the folds and the scans beside it. Its cells are
    /// `{"array": 0}`, a place among the arrays, or `{"column": "row.name"}`.
    pub record: Value,
    rows: usize,
    beside: Beside,
}

impl CheckedDataset {
    /// The dataset for a frame, which [`Dataset::from_frame`] reads again.
    pub fn frame(&self) -> DatasetFrame {
        let mut beside = Beside {
            apart: true,
            ..Beside::default()
        };
        let mut record = item(self, &mut beside);
        record["kind"] = "dataset".into();
        DatasetFrame {
            record,
            rows: self.len(),
            beside,
        }
    }
}

impl DatasetFrame {
    /// The frame, which borrows the numbers. The columns with one cell for each row of the dataset
    /// are in the table `rows`, and each other one is a table.
    pub fn frame(&self) -> Frame<'_> {
        let columns = self.beside.columns.iter();
        let (rows, others): (Vec<_>, Vec<_>) =
            columns.partition(|(_, cells)| cells.len() == self.rows);
        let mut tables = vec![table("rows", self.rows, rows)];
        let others = others.into_iter();
        tables.extend(others.map(|one| table(&one.0, one.1.len(), vec![one])));
        let arrays = self.beside.arrays.iter();
        let arrays = arrays.map(|(name, shape, numbers)| Array {
            name: name.into(),
            shape: shape.clone(),
            order: Order::Row,
            numbers: Some(Cow::Borrowed(numbers)),
        });
        Frame {
            record: Cow::Borrowed(&self.record),
            tables,
            arrays: arrays.collect(),
            ..Frame::default()
        }
    }
}

fn table<'a>(name: &'a str, rows: usize, columns: Vec<&'a (String, Column)>) -> Table<'a> {
    Table {
        name: Cow::Borrowed(name),
        rows,
        notes: Cow::default(),
        columns: columns.into_iter().map(written).collect(),
    }
}

fn written((name, cells): &(String, Column)) -> (Cow<'_, str>, frame::Column<'_>) {
    let cells = match cells {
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
        Column::Mixed(_) => unreachable!("cells of several kinds stay in the text"),
    };
    (name.into(), cells)
}

#[cfg(test)]
#[path = "from_frame_tests.rs"]
mod tests;
