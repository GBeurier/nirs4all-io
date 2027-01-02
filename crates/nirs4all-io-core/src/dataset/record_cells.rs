// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The cells of a written dataset: lists of JSON, or the columns and the arrays of a frame that the
//! text names.
use std::collections::BTreeSet;

use dag_ml_data_core::{Codes, Numbers};
use indexmap::IndexMap;
use serde_json::Value;

use super::check::check_whole;
use super::given::{as_is, Read};
use super::types::*;
use crate::materialize::NumericStorage;

const UNFIT: &str = "Array scalar incompatible with dtype (finite fixed-size transport required)";

/// What a frame holds beside the text of a dataset. JSON alone has nothing here.
#[derive(Default)]
pub(super) struct Blocks {
    pub columns: IndexMap<String, Column>,
    pub arrays: Vec<Block>,
}

/// An array of a frame, in row order.
pub(super) struct Block {
    pub shape: Vec<usize>,
    /// None when the host keeps them.
    pub numbers: Option<Numbers>,
}

/// The type of the cells of a written array.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Dtype {
    Object,
    Bool,
    Float(NumericStorage),
    /// Whole numbers from the first one to the last one.
    Whole(i128, i128),
    /// Texts up to this length.
    Text(usize),
}

impl Dtype {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "object" => Self::Object,
            "bool" => Self::Bool,
            "float64" => Self::Float(NumericStorage::Float64),
            "float32" => Self::Float(NumericStorage::Float32),
            "int64" => Self::Whole(i64::MIN.into(), i64::MAX.into()),
            "uint64" => Self::Whole(0, u64::MAX.into()),
            "int32" => Self::Whole(i32::MIN.into(), i32::MAX.into()),
            "uint32" => Self::Whole(0, u32::MAX.into()),
            "int16" => Self::Whole(i16::MIN.into(), i16::MAX.into()),
            "uint16" => Self::Whole(0, u16::MAX.into()),
            "int8" => Self::Whole(i8::MIN.into(), i8::MAX.into()),
            "uint8" => Self::Whole(0, u8::MAX.into()),
            name => {
                let length = name
                    .strip_prefix("<U")
                    .and_then(|length| length.parse().ok());
                Self::Text(length.ok_or(UNFIT)?)
            }
        })
    }

    pub(super) fn is_numeric(self) -> bool {
        matches!(self, Self::Float(_) | Self::Whole(..))
    }

    /// The cell, or an error when the type cannot hold it. A null is a cell without a value.
    fn read<'a>(self, cell: &'a Value) -> Result<Read<'a>> {
        Ok(match (self, cell) {
            (_, Value::Null) => Read::None,
            (Self::Object, cell) => {
                let read = read_cell(cell)?;
                if read.is_large() {
                    return Err("Integer precision exceeds portable JSON range".into());
                }
                let whole = |x: f64| x.fract() == 0.0 && x.abs() > LARGEST_WHOLE;
                if matches!(read, Read::Number(number) if whole(number)) {
                    return Err(
                        "Object numeric integers must be exactly representable in JavaScript"
                            .into(),
                    );
                }
                read
            }
            (Self::Bool, Value::Bool(cell)) => Read::Bool(*cell),
            (Self::Text(length), Value::String(cell)) if cell.chars().count() <= length => {
                Read::Text(cell)
            }
            (Self::Float(storage), Value::Number(_)) => {
                Read::Number(storage.json_number(cell, None)?)
            }
            (Self::Whole(first, last), Value::Number(_)) => match read_cell(cell)? {
                Read::Whole(number) if (first..=last).contains(&number) => {
                    NumericStorage::Float64.json_number(cell, None)?;
                    Read::Whole(number)
                }
                _ => return Err(UNFIT.into()),
            },
            _ => return Err(UNFIT.into()),
        })
    }
}

/// A cell of JSON as it is.
pub(super) fn read_cell(cell: &Value) -> Result<Read<'_>> {
    Ok(match cell {
        Value::Null => Read::None,
        Value::Bool(cell) => Read::Bool(*cell),
        Value::String(cell) => Read::Text(cell),
        Value::Number(number) => {
            let whole = number.as_i64().map(i128::from);
            match whole.or(number.as_u64().map(i128::from)) {
                Some(number) => Read::Whole(number),
                None => Read::Number(number.as_f64().ok_or(UNFIT)?),
            }
        }
        Value::Array(_) | Value::Object(_) => return Err(UNFIT.into()),
    })
}

/// Refuse an object without the `required` members, or with one that is not known.
pub(super) fn closed(value: &Value, required: &[&str], optional: &[&str]) -> Result<()> {
    let object = value.as_object().ok_or("Expected object")?;
    let known = |key: &String| required.contains(&&**key) || optional.contains(&&**key);
    if !required.iter().all(|key| object.contains_key(*key)) || !object.keys().all(known) {
        return Err("Invalid dataset fields".into());
    }
    Ok(())
}

/// The texts of a list.
pub(super) fn strings(value: &Value) -> Result<Vec<&str>> {
    let texts = value.as_array().ok_or("Expected identity array")?;
    let text = |value: &Value| value.as_str().is_some_and(|text| !text.trim().is_empty());
    match texts.iter().find(|value| !text(value)) {
        Some(wrong) => Err(format!("Nonempty string identities required, got {wrong}")),
        None => Ok(texts.iter().filter_map(Value::as_str).collect()),
    }
}

/// The texts of a list, which are all different.
pub(super) fn distinct_strings(value: &Value) -> Result<Vec<&str>> {
    let texts = strings(value)?;
    let mut seen = BTreeSet::new();
    match texts.iter().find(|text| !seen.insert(**text)) {
        Some(twice) => Err(format!("Duplicate identities: '{twice}'")),
        None => Ok(texts),
    }
}

/// Cells of an array, row after row.
struct Written<'a> {
    shape: Vec<usize>,
    dtype: Dtype,
    values: &'a Value,
}

impl<'a> Written<'a> {
    fn read(value: &'a Value) -> Result<Self> {
        closed(value, &["dtype", "shape", "values"], &[])?;
        let shape = value["shape"].as_array().ok_or("Shape array required")?;
        if shape.is_empty() || shape.len() > 8 {
            return Err("Invalid tensor rank".into());
        }
        let size = |size: &Value| size.as_u64().and_then(|size| usize::try_from(size).ok());
        let shape = shape.iter().map(size).collect::<Option<Vec<_>>>();
        let shape = shape.ok_or("Shape must contain nonnegative integers")?;
        let count = shape
            .iter()
            .try_fold(1_usize, |count, size| count.checked_mul(*size));
        count.ok_or("Shape size overflows usize")?;
        Ok(Self {
            shape,
            dtype: Dtype::parse(value["dtype"].as_str().ok_or("Dtype string required")?)?,
            values: &value["values"],
        })
    }

    /// Give each cell to `put`.
    fn each(&self, put: &mut impl FnMut(Read<'a>)) -> Result<()> {
        fn walk<'a>(
            value: &'a Value,
            shape: &[usize],
            dtype: Dtype,
            put: &mut impl FnMut(Read<'a>),
        ) -> Result<()> {
            let Some((size, shape)) = shape.split_first() else {
                put(dtype.read(value)?);
                return Ok(());
            };
            let rows = value.as_array();
            let rows = rows.ok_or("Rectangular nested values required")?;
            if rows.len() != *size {
                return Err("Array shape differs from values".into());
            }
            rows.iter().try_for_each(|row| walk(row, shape, dtype, put))
        }
        walk(self.values, &self.shape, self.dtype, put)
    }

    fn cells(&self) -> Result<Vec<Read<'a>>> {
        let mut cells = Vec::new();
        self.each(&mut |cell| cells.push(cell))?;
        Ok(cells)
    }
}

/// The columns of cells that are written row after row.
pub(super) fn columns(cells: &[Read<'_>], width: usize) -> Vec<Column> {
    let column = |at: usize| as_is(cells.iter().skip(at).step_by(width).copied());
    (0..width).map(column).collect()
}

impl Blocks {
    /// The column of a frame that the text names.
    pub(super) fn named(&self, value: &Value) -> Result<Option<&Column>> {
        let Some(name) = value.get("column") else {
            return Ok(None);
        };
        let column = name.as_str().and_then(|name| self.columns.get(name));
        let column = column.ok_or_else(|| format!("the frame has no column {name}"))?;
        Ok(Some(column))
    }

    /// One cell for each row. `label` says what they are.
    pub(super) fn column(&self, value: &Value, label: &str) -> Result<Column> {
        if let Some(column) = self.named(value)? {
            return Ok(column.clone());
        }
        let cells = value.as_array();
        let cells = cells.ok_or_else(|| format!("the {label} values are a list of cells"))?;
        let cells = cells.iter().map(read_cell).collect::<Result<Vec<_>>>();
        let cells = cells
            .map_err(|_| format!("the {label} values accept text, numbers, booleans or null"))?;
        if cells.iter().any(Read::is_large) {
            check_whole(label, &[f64::MAX], true)?;
        }
        Ok(as_is(cells.iter().copied()))
    }

    /// One text for each row. A null is a row without a text, and `missing` allows it.
    pub(super) fn labels(&self, value: &Value, missing: bool) -> Result<Codes> {
        if let Some(column) = self.named(value)? {
            return Ok(column.texts());
        }
        if !missing {
            return Ok(Codes::of(strings(value)?.into_iter().map(Some)));
        }
        let cells = value.as_array().ok_or("Expected identity array")?;
        let text = |cell: &Value| cell.is_null() || cell.is_string();
        if let Some(wrong) = cells.iter().find(|cell| !text(cell)) {
            return Err(format!("Nonempty string identities required, got {wrong}"));
        }
        Ok(Codes::of(cells.iter().map(Value::as_str)))
    }

    /// The cells of an array with one cell for each row. None for another shape than `rows`.
    pub(super) fn vector(&self, value: &Value, rows: usize) -> Result<Option<Column>> {
        if let Some(column) = self.named(value)? {
            return Ok((column.len() == rows).then(|| column.clone()));
        }
        let array = Written::read(value)?;
        if array.shape != [rows] {
            return Ok(None);
        }
        Ok(Some(as_is(array.cells()?.iter().copied())))
    }

    /// The true and false cells of a mask of this shape. None for another shape or type.
    pub(super) fn mask(&self, value: &Value, shape: &[usize]) -> Result<Option<Vec<bool>>> {
        if let Some(column) = self.named(value)? {
            let Column::Bools(cells) = column else {
                return Ok(None);
            };
            let whole = shape == [cells.len()] && !cells.contains(&NO_BOOL);
            return Ok(whole.then(|| cells.iter().map(|cell| *cell == 1).collect()));
        }
        let array = Written::read(value)?;
        if array.shape != shape || array.dtype != Dtype::Bool {
            return Ok(None);
        }
        let cells = array.cells()?.into_iter().map(|cell| match cell {
            Read::Bool(cell) => Ok(cell),
            _ => Err(UNFIT.to_owned()),
        });
        Ok(Some(cells.collect::<Result<_>>()?))
    }

    /// The shape and the cells of a table or of a target, one column after the other. `shape` has
    /// the rows alone for one column.
    pub(super) fn table(&self, value: &Value) -> Result<(Vec<usize>, Dtype, Vec<Column>)> {
        if let Some(listed) = value.get("columns") {
            let listed = listed.as_array().ok_or("`columns` is a list")?;
            let made = listed.iter().map(|value| self.column(value, "table"));
            let made = made.collect::<Result<Vec<_>>>()?;
            let rows = made.first().map_or(0, Column::len);
            if made.iter().any(|cells| cells.len() != rows) {
                return Err("Array shape differs from values".into());
            }
            return Ok((vec![rows, made.len()], Dtype::Object, made));
        }
        let array = Written::read(value)?;
        let width = array.shape[1..].iter().product::<usize>();
        let cells = array.cells()?;
        Ok((array.shape, array.dtype, columns(&cells, width)))
    }

    /// The shape and the numbers of an array, where NaN is a null. The numbers are absent when the
    /// host keeps them.
    pub(super) fn numbers(&self, value: &Value) -> Result<(Vec<usize>, Dtype, Option<Numbers>)> {
        if let Some(place) = value.get("array") {
            let place = place.as_u64().and_then(|place| usize::try_from(place).ok());
            let block = place.and_then(|place| self.arrays.get(place));
            let block =
                block.ok_or_else(|| format!("the frame has no array {}", value["array"]))?;
            let dtype = Dtype::Float(NumericStorage::Float64);
            return Ok((block.shape.clone(), dtype, block.numbers.clone()));
        }
        let array = Written::read(value)?;
        let (mut cells, mut lost) = (Vec::new(), false);
        array.each(&mut |cell| {
            cells.push(match cell {
                Read::Number(number) => number,
                Read::Whole(number) => number as f64,
                Read::Bool(cell) => f64::from(u8::from(cell)),
                Read::None | Read::Text(_) => f64::NAN,
            });
            lost |= array.dtype == Dtype::Bool && cell == Read::None;
        })?;
        if lost {
            return Err(UNFIT.into());
        }
        Ok((array.shape, array.dtype, Some(cells.into())))
    }
}
