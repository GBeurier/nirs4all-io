// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The record of a dataset, from the rows that a host holds: what its user declared about them,
//! without the values of the matrices.
//!
//! [`DatasetRows::record`] is the one place with the rules of the names of the samples, of the
//! partitions, of the targets, of the groups and of the folds. The host keeps its matrices. It
//! puts the rows that [`DatasetRecord::rows`] lists in the sources of the record.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use dag_ml_data_core::{Codes, Matrix};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::bands::band_positions;
use crate::dataset::{
    as_is, fold_repetition, one_kind, Built, Column, GivenFold, GivenGroups, GivenPartitions,
    GivenRows, GivenSource, Parts, Read,
};
use crate::public_dataset::{metadata_text, name_samples, row_numbers, DECLARED_COLUMNS, NUMBERED};
use crate::pyfmt::{py_repr_str, py_str_scalar};
use crate::row_settings::Declared;
use crate::targets::{read_targets, ReadTargets, TargetColumn};

type Result<T> = std::result::Result<T, String>;

/// The partitions whose rows a recipe trains on, scores or predicts.
const PARTITIONS: [&str; 4] = ["train", "val", "test", "predict"];
/// The largest whole number up to which a number of 64 bits holds all of them.
const EXACT: f64 = 9_007_199_254_740_992.0;

/// What a user declared about the rows of a dataset. A cell is a number, a truth value, a text or null.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DatasetRows {
    pub name: String,
    pub sources: Vec<RowSource>,
    pub partitions: Partitions,
    /// The name of each row, copies included.
    pub sample_ids: Option<Vec<Value>>,
    /// Generated names stay with their rows when the rows move.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub numbered_rows: bool,
    // These labels belong to the rows. Columns supply labels only for new rows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_ids: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_ids: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit_ids: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_ids: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fold_ids: Option<Vec<Option<String>>>,
    /// The cells of each target. The last partitions can have none.
    pub targets: Vec<Vec<Value>>,
    /// The type of the target numbers that the user has. The record keeps `float32`, and measured
    /// values are `float64` otherwise.
    pub target_dtype: Option<String>,
    /// The name of each target. By default `y`, or `y0`, `y1` and so on.
    pub target_names: Vec<String>,
    pub counted_targets: bool,
    /// The cells of each metadata column. The last partitions can have none.
    pub metadata: Map<String, Value>,
    /// The last rows are copies: the row that each one copies.
    pub copies: Vec<usize>,
    /// The rows of each fold, by their `sample_ids`, or by the names of the record.
    pub folds: Vec<RowFold>,
    /// The folds have the numbers of the rows, counted from 0, as those of a file, and not their names.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub folds_by_row: bool,
    /// `regression`, `binary`, `multiclass` or `classification`. Without it, the models decide.
    pub task_type: Option<String>,
    /// Refuse a text among the numbers of a regression, instead of reading it as a missing value.
    pub refuse_missing: bool,
    pub identity: IdentityColumns,
    /// The groups that every fold keeps whole. By default the `group_id`.
    pub groups: Option<Groups>,
    /// The metadata column whose rows count once in the scores.
    pub independent_unit_ids: Option<String>,
    /// The metadata column that names the sample of each scan. By default the one of `aggregate`.
    pub repetition: Option<Declared<String>>,
    /// By default by the column of `repetition`.
    pub aggregate: Option<Declared<RowAggregate>>,
}

/// The name of the only source of a dataset whose user gives none.
pub const UNNAMED_SOURCE: &str = "spectra";

/// One matrix, which stays with the host.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RowSource {
    pub name: Option<String>,
    /// Its rows and its columns.
    pub shape: (usize, usize),
    /// The names of the columns, or their positions as numbers.
    #[serde(deserialize_with = "header_texts")]
    pub headers: Option<Vec<String>>,
    pub counted: bool,
    /// The declared unit of the headers.
    pub unit: Option<String>,
    /// The signal that the user or the file declared.
    pub signal: Option<String>,
    /// The rows of the matrix that the source does not have. Their cells are 0.
    pub absent: Vec<usize>,
}

/// Positions are numbers for a host, and text in a file.
fn header_texts<'de, D: serde::Deserializer<'de>>(
    headers: D,
) -> std::result::Result<Option<Vec<String>>, D::Error> {
    let headers = Option::<Vec<Value>>::deserialize(headers)?;
    Ok(headers.map(|headers| headers.iter().map(py_str_scalar).collect()))
}

/// The training rows and the validation rows of a fold. A fold without a name gets its number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RowFold {
    Pair(Vec<Value>, Vec<Value>),
    Named {
        fold_id: Option<String>,
        train_sample_ids: Vec<Value>,
        validation_sample_ids: Vec<Value>,
        /// `repetition` is the number of the cross-validation that the fold is a part of, from 0.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        metadata: Option<Value>,
    },
}

/// The groups of the rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Groups {
    /// The name of the metadata column that has them.
    Column(String),
    /// The group of each row, null when nobody knows it.
    Rows(Vec<Value>),
}

/// The metadata columns with an identity.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IdentityColumns {
    pub sample_id: Option<String>,
    pub observation_id: Option<String>,
    pub group_id: Option<String>,
    pub repetition_id: Option<String>,
}

/// How the predictions of the rows with one value in `column` are joined.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RowAggregate {
    pub column: String,
    /// `mean`, `median` or `vote`. By default the vote of classes and the mean of amounts.
    pub method: Option<String>,
    pub exclude_outliers: bool,
}

/// The partition of each row, or the rows of each partition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Partitions {
    /// One name for each row, or one name for all of them.
    Named(Vec<String>),
    /// The rows go by partition, in the order of the partitions. The other rows are left out.
    Chosen(IndexMap<String, Chosen>),
}

impl Default for Partitions {
    fn default() -> Self {
        Self::Chosen(IndexMap::new())
    }
}

/// The rows of a partition: their positions, or the number of the first ones.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Chosen {
    First(i64),
    Rows(Vec<usize>),
}

/// The record of a dataset and what a run reads beside it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DatasetRecord {
    /// The `dataset` of a run, with its `repetition`, its `aggregate` and its `folds` if it has
    /// some, and with `row_numbers`, the numbers of its rows, when the record leaves rows out.
    /// The `values` of its sources are null: the host writes them, and the `rows` of the
    /// `operands`, one domain for each partition of `apart`, under the names `<partition>:<number>`.
    pub item: Value,
    /// The rows of the matrices that the record has, in its order. None for all of them.
    pub rows: Option<Vec<usize>>,
    /// The rows of the partitions with another name, which a transfer method reads.
    pub apart: IndexMap<String, Vec<usize>>,
    /// The cells of a target that count as missing.
    pub target_warning: Option<String>,
    pub warnings: Vec<String>,
}

/// The rows of `partitions` in a table of `count` rows, in the order of the partitions.
///
/// A `train` alone leaves the rows after its last one for `test`. No partition at all makes all the
/// rows training rows.
///
/// # Errors
/// When a partition names rows that the table does not have, when two partitions have a common row,
/// and when a `val` has no rows, no training rows beside it or no targets.
pub fn partition_rows(
    partitions: &IndexMap<String, Chosen>,
    count: usize,
    targets: bool,
) -> Result<IndexMap<String, Vec<usize>>> {
    if partitions.is_empty() {
        return Ok([("train".to_string(), (0..count).collect())].into());
    }
    let mut chosen = IndexMap::new();
    for (name, rows) in partitions {
        let rows = match rows {
            Chosen::First(number) => match usize::try_from(*number) {
                Ok(number) if number <= count => (0..number).collect(),
                _ => return Err(format!("Invalid partition size for '{name}': {number}")),
            },
            Chosen::Rows(rows) => rows.clone(),
        };
        if let Some(row) = rows.iter().find(|row| **row >= count) {
            return Err(format!(
                "The partition '{name}' has the row {row}, and the last row is {}",
                count.saturating_sub(1)
            ));
        }
        chosen.insert(name.clone(), rows);
    }
    let empty = |name: &str| chosen.get(name).is_none_or(Vec::is_empty);
    if chosen.contains_key("val") {
        if empty("train") || empty("val") || !targets {
            return Err("A declared validation partition requires nonempty training and validation rows with targets".into());
        }
    } else if chosen.contains_key("train") && !chosen.contains_key("test") {
        let next = chosen["train"].iter().max().map_or(0, |last| last + 1);
        chosen.insert("test".into(), (next..count).collect());
    }
    let mut seen = BTreeSet::new();
    if !chosen.values().flatten().all(|row| seen.insert(*row)) {
        return Err("A source row occurs more than once in the partition selectors. Use unique, disjoint rows for train and test, and for any declared validation partition.".into());
    }
    Ok(chosen)
}

/// The cells of a metadata column, all of one kind: numbers, truth values or text. A column with
/// text beside numbers is text, and whole numbers beside others are decimal numbers. In a text, `2`
/// and `2.0` are one number, `2`. A whole number that no decimal number holds makes its column text.
/// A blank text and `nan`, which NumPy writes for a missing text, are null.
pub fn metadata_column(cells: &[Value]) -> Vec<Value> {
    let blank = |cell: &Value| cell.as_str().is_some_and(|text| text.trim().is_empty());
    let known = || {
        let cells = cells.iter();
        cells.filter(|cell| !cell.is_null() && !blank(cell))
    };
    let number = |cell: &Value| cell.is_number();
    let large = |cell: &Value| {
        let size = cell.as_i64().map(i64::unsigned_abs).or(cell.as_u64());
        size.is_some_and(|size| size > 1 << 53)
    };
    let decimal = known().all(number) && known().any(Value::is_f64);
    let one_kind = known().all(number) && !(decimal && known().any(large))
        || known().all(Value::is_boolean)
        || known().all(Value::is_string);
    let decimal = one_kind && decimal;
    let cells = cells.iter().map(|cell| match cell {
        Value::Null => Value::Null,
        cell if blank(cell) => Value::Null,
        Value::Number(_) if decimal => json!(cell.as_f64()),
        cell if one_kind => cell.clone(),
        Value::Number(_) => json!(crate::public_dataset::metadata_text(cell)),
        cell => Value::String(py_str_scalar(cell)),
    });
    let missing = |cell: &Value| matches!(cell.as_str(), Some("nan" | "NaN"));
    cells
        .map(|cell| if missing(&cell) { Value::Null } else { cell })
        .collect()
}

/// The sample or the group of each row, and a warning for the training rows that have none.
///
/// Nobody knows the group of a row without a label. The rows of one partition without it are one
/// block, or each one is alone under the name that `alone` gives. The partition of a record without
/// partitions is `all`.
pub fn block_labels(
    cells: &[Value],
    name: &str,
    partitions: &[&str],
    alone: Option<&[String]>,
) -> (Vec<String>, Option<String>) {
    let label = |(row, cell): (usize, &Value)| {
        metadata_text(cell).unwrap_or_else(|| match alone {
            Some(names) => format!("{} without {name}", names[row]),
            None => format!("{} rows without {name}", partitions[row]),
        })
    };
    let labels = cells.iter().enumerate().map(label).collect();
    let training = cells.iter().zip(partitions);
    let training = training.filter(|(_, part)| matches!(**part, "train" | "all"));
    let training = training.map(|(cell, _)| cell.is_null()).collect::<Vec<_>>();
    let unknown = training.iter().filter(|unknown| **unknown).count();
    let warning = (unknown > 0).then(|| {
        unlabelled_rows(unknown, training.len(), name) + " The folds keep them together as one block, but can separate them from labelled rows of the same sample or group. Fill in the labels, or remove these rows."
    });
    (labels, warning)
}

/// What the user reads first about training rows without a label.
pub(crate) fn unlabelled_rows(unknown: usize, training: usize, name: &str) -> String {
    format!(
        "{unknown} of {training} training rows have no label in {}, so their sample or group is unknown.",
        py_repr_str(name)
    )
}

/// A warning when a name of `column` is in the training rows and in other rows. Each row is a sample of
/// its own when no partition has a name twice, and the same name can still be in two partitions.
fn shared_names(cells: &[Value], column: &str, partitions: &[String]) -> Option<String> {
    let mut sides = [BTreeSet::new(), BTreeSet::new()];
    let named = cells.iter().zip(partitions);
    let named = named.filter(|(cell, part)| !cell.is_null() && PARTITIONS.contains(&part.as_str()));
    for (cell, part) in named {
        sides[usize::from(part == "train")].insert(py_str_scalar(cell));
    }
    let shared = sides[0].intersection(&sides[1]).count();
    (shared > 0).then(|| {
        format!(
            "{shared} name(s) of {} are in the training data and in the test or validation data. If they are the same samples, the scores are too good. If the numbers restart in each file, the scores are right.",
            py_repr_str(column)
        )
    })
}

/// The `groups` of a record with a label for the rows that have none, by the rule of
/// [`block_labels`], and its warning. `data` is the `dataset` of the record. None when each row has one.
pub fn complete_groups(data: &Value) -> Option<(Value, Option<String>)> {
    let empty = |cell: &Value| {
        cell.as_str()
            .map_or(cell.is_null(), |cell| cell.trim().is_empty())
    };
    let cells = data["groups"]["values"].as_array()?;
    if !cells.iter().any(empty) {
        return None;
    }
    let parts = data["partitions"]["values"].as_array();
    let parts = parts.filter(|parts| parts.len() == cells.len())?.iter();
    let parts = parts.map(|part| fold_partition(part.as_str().unwrap_or_default()));
    let known = |cell: &Value| (!empty(cell)).then(|| cell.clone());
    let cells = cells.iter().map(|cell| known(cell).unwrap_or_default());
    let (cells, parts) = (cells.collect::<Vec<_>>(), parts.collect::<Vec<_>>());
    let (labels, warning) = block_labels(&cells, "groups", &parts, None);
    Some((text_array(&labels), warning))
}

/// The validation rows and the training rows are one partition for the samples and the groups.
fn fold_partition(partition: &str) -> &str {
    match partition {
        "val" => "train",
        other => other,
    }
}

/// An array of text of the record.
fn text_array(texts: &[String]) -> Value {
    json!({"dtype": text_type(texts.iter().map(String::as_str)), "shape": [texts.len()], "values": texts})
}

fn text_type<'a>(texts: impl Iterator<Item = &'a str>) -> String {
    let width = texts.map(|text| text.chars().count()).max();
    format!("<U{}", width.unwrap_or_default().max(1))
}

/// The columns that `cells` has at `rows`.
fn take<T: Clone>(cells: &[T], rows: &[usize]) -> Vec<T> {
    rows.iter().map(|row| cells[*row].clone()).collect()
}

/// Refuse `given` rows of the targets or of the metadata, as `name` says, that cannot be paired with
/// the samples, which have these `partitions`: a partition has all its cells or none.
///
/// # Errors
/// When a partition has only some of its cells, or when there are more rows than samples.
pub fn check_paired(given: usize, name: &str, partitions: &[String]) -> Result<()> {
    let mut parts = IndexMap::<&str, (usize, usize)>::new();
    for (row, part) in partitions.iter().enumerate() {
        let (rows, paired) = parts.entry(part).or_default();
        *rows += 1;
        *paired += usize::from(row < given);
    }
    let parts = parts.into_values().collect::<Vec<_>>();
    check_pairs(given, name, partitions.len(), &parts)
}

/// [`check_paired`] for `rows` samples, from the samples of each partition and how many of them have
/// a cell.
pub(crate) fn check_pairs(
    given: usize,
    name: &str,
    rows: usize,
    parts: &[(usize, usize)],
) -> Result<()> {
    let cut = |(rows, paired): &(usize, usize)| *paired > 0 && paired < rows;
    if given <= rows && !parts.iter().any(cut) {
        return Ok(());
    }
    let sizes = parts.iter().map(|(rows, _)| rows.to_string());
    let sizes = sizes.collect::<Vec<_>>().join(" + ");
    Err(format!("The {name} have {given} rows for {sizes} samples. Row i of the {name} belongs to sample i: add one row for each sample, in the same order."))
}

pub(crate) fn unnamed_rows(rows: usize, given: usize) -> String {
    format!("{rows} samples need one sample id each, got {given}")
}

pub(crate) fn unpaired_groups(given: usize, rows: usize) -> String {
    format!("`groups` has {given} values for {rows} rows: give one for each row")
}

/// One value for each row: all the columns of a table, read row by row.
fn by_row(columns: &[Vec<Value>]) -> Value {
    match columns {
        [cells] => json!(cells),
        _ => {
            let rows = 0..columns[0].len();
            let row = |row: usize| columns.iter().map(|cells| &cells[row]).collect::<Vec<_>>();
            json!(rows.map(row).collect::<Vec<_>>())
        }
    }
}

/// Read the cells of a target: numbers, or a column with text.
pub(crate) fn target_column(cells: &[Value]) -> TargetColumn {
    match cells.iter().any(Value::is_string) {
        true => {
            let text = |cell: &Value| (!cell.is_null()).then(|| py_str_scalar(cell));
            TargetColumn::of_texts(cells.iter().map(text).collect())
        }
        false => TargetColumn::of_numbers(cells.iter().map(number).collect()),
    }
}

fn number(cell: &Value) -> f64 {
    match cell {
        Value::Bool(cell) => f64::from(*cell),
        cell => cell.as_f64().unwrap_or(f64::NAN),
    }
}

/// What a user reads whose whole numbers are too large for a target.
pub(crate) const LARGE_LABEL: &str = "A class label beyond 2**53 loses digits in a 64-bit number. Give the labels as text, and measured values as float.";

/// The `y` of a record and its mask, from the cells of each target. Class labels are whole numbers
/// or text. Without a task, numbers are measured values. A masked cell holds 0 or an empty text.
fn target_values(columns: &[Vec<Value>], classes: bool) -> Result<(Value, Value, bool)> {
    let rows = columns[0].len();
    let shape = if columns.len() == 1 {
        vec![rows]
    } else {
        vec![rows, columns.len()]
    };
    let mut values: Vec<Vec<Value>> = Vec::new();
    let mut masks = Vec::new();
    let mut text = false;
    let mut numeric = false;
    let mut known = true;
    for column in columns {
        let cells = || column.iter().filter(|cell| !cell.is_null());
        let numbers = !cells().any(Value::is_string);
        let whole = numbers && cells().all(|cell| number(cell).fract() == 0.0);
        let too_large = |cell: &Value| match cell.as_i64() {
            Some(cell) => cell.unsigned_abs() > EXACT as u64,
            None => number(cell).abs() > EXACT,
        };
        if numbers && cells().any(|cell| (!cell.is_f64() || classes && whole) && too_large(cell)) {
            return Err(LARGE_LABEL.into());
        }
        let labels = !numbers || classes && !whole;
        text |= labels;
        numeric |= !labels;
        let write = |cell: &Value| match (labels, classes, cell.is_null()) {
            (true, _, true) => json!(""),
            (true, _, false) => json!(py_str_scalar(cell)),
            (false, true, _) => json!(number(cell) as i64),
            (false, false, true) => json!(0.0),
            (false, false, false) => json!(number(cell)),
        };
        values.push(column.iter().map(write).collect());
        masks.push(column.iter().map(|cell| json!(!cell.is_null())).collect());
        known &= column.iter().all(|cell| !cell.is_null());
    }
    let dtype = match (text, numeric, classes) {
        (true, true, _) => "object".into(),
        (true, false, _) => text_type(values.iter().flatten().filter_map(Value::as_str)),
        (_, _, true) => "int64".into(),
        _ => "float64".into(),
    };
    Ok((
        json!({"dtype":dtype,"shape":shape,"values":by_row(&values)}),
        json!({"dtype":"bool","shape":shape,"values":by_row(&masks)}),
        known,
    ))
}

/// The targets of a record whose class labels are written as decimal numbers: whole numbers, or
/// their text. A record of a classification has no other labels.
pub fn write_class_labels(record: &mut Value) -> Result<()> {
    let data = &mut record["dataset"];
    let decimal = data["y"]["dtype"]
        .as_str()
        .is_some_and(|dtype| dtype.starts_with("float") || dtype.starts_with("<f"));
    if data["task_type"] != "classification" || !decimal {
        return Ok(());
    }
    let cells = data["y"]["values"]
        .as_array()
        .ok_or("The targets of a record are an array")?;
    let masks = &data["target_mask"]["values"];
    let width = data["y"]["shape"][1].as_u64().unwrap_or(1) as usize;
    let mut columns = vec![Vec::with_capacity(cells.len()); width];
    for (row, cells) in cells.iter().enumerate() {
        for (at, values) in columns.iter_mut().enumerate() {
            let (cell, seen) = match cells {
                Value::Array(_) => (&cells[at], &masks[row][at]),
                _ => (cells, &masks[row]),
            };
            values.push(if seen == false {
                Value::Null
            } else {
                cell.clone()
            });
        }
    }
    data["y"] = target_values(&columns, true)?.0;
    Ok(())
}

/// Check that a named table has one distinct name per target.
///
/// # Errors
/// Names repeat or do not cover the columns.
pub fn check_target_names(names: &[String], count: usize) -> Result<()> {
    if count > 0
        && !names.is_empty()
        && (names.len() != count || names.iter().collect::<BTreeSet<_>>().len() != count)
    {
        return Err(format!(
            "{count} targets need one name each, got {}",
            json!(names)
        ));
    }
    Ok(())
}

pub(crate) fn sample_name(id: &Value) -> Result<String> {
    match id {
        Value::String(name) => Ok(name.clone()),
        Value::Number(n) if !n.is_f64() => Ok(n.to_string()),
        _ => match id.as_f64() {
            Some(x) if x.abs() >= EXACT => {
                Err("sample_ids at or above 2^53 need exact integers or text".into())
            }
            Some(x) if x.fract() == 0.0 => Ok((x as i64).to_string()),
            _ => Err("sample_ids must be text or whole numbers".into()),
        },
    }
}

pub(crate) fn task_name(task: &str) -> Result<&'static str> {
    match task.to_ascii_lowercase().as_str() {
        "regression" | "reg" => Ok("regression"),
        "binary" | "binary_classification" => Ok("binary"),
        "multiclass" | "multiclass_classification" => Ok("multiclass"),
        "classification" | "clf" => Ok("classification"),
        _ => Err(format!("Unknown task_type '{task}': write 'regression', 'binary', 'multiclass' or 'classification'")),
    }
}

/// Names for a prediction, also when the estimator returns them in its metadata.
/// A repeated `sample_id` identifies specimens, not individual rows.
///
/// # Errors
/// A missing name or two different names for one row.
pub fn prediction_names(request: &Value) -> Result<Value> {
    let count = request["rows"].as_u64().ok_or("give the number of rows")? as usize;
    let metadata = &request["metadata"];
    let mut names = None;
    for given in [&request["sample_ids"], &metadata["sample_ids"]] {
        if given.is_null() {
            continue;
        }
        let ids = Vec::<String>::deserialize(given).map_err(|e| format!("sample_ids: {e}"))?;
        if ids.len() != count {
            return Err(format!(
                "sample_ids has {} names for {count} rows",
                ids.len()
            ));
        }
        if ids.iter().any(|id| id.trim().is_empty()) {
            return Err("sample_ids has an empty name".into());
        }
        if names.as_ref().is_some_and(|known| known != &ids) {
            return Err(
                "sample_ids and metadata['sample_ids'] give other names to the same rows".into(),
            );
        }
        names = Some(ids);
    }
    if let Some(column) = metadata.get("sample_id") {
        let mut columns = Map::from_iter([("sample_id".into(), column.clone())]);
        let (column, _) = name_samples(&mut columns, &["sample_id".into()], count);
        if matches!((&names, &column), (Some(ids), Some(known)) if ids != known) {
            return Err("sample_ids and the metadata column sample_id give other names to the same rows: keep the right ones".into());
        }
        names = names.or(column);
    }
    Ok(json!({"sample_ids":names}))
}

pub(crate) fn keep_columns(record: &mut Value, columns: Value) {
    if let Value::Object(mut columns) = columns {
        let metadata = &record["dataset"]["metadata"];
        columns.retain(|_, v| v.as_str().is_some_and(|name| metadata.get(name).is_some()));
        if !columns.is_empty() {
            record[DECLARED_COLUMNS] = columns.into();
        }
    }
}

pub(crate) fn column<'a>(metadata: &'a Map<String, Value>, name: &str) -> Result<&'a [Value]> {
    metadata
        .get(name)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| no_column(metadata.keys(), name))
}

/// What a user reads who names a metadata column that is not among the `known` ones.
pub(crate) fn no_column<'a>(known: impl Iterator<Item = &'a String>, name: &str) -> String {
    let known = known.map(String::as_str).collect::<Vec<_>>().join(", ");
    let known = if known.is_empty() { "none" } else { &known };
    format!("The dataset has no metadata column `{name}`. Its columns: {known}.")
}

/// One cell that a host wrote in JSON.
fn read_cell(cell: &Value) -> Read<'_> {
    match cell {
        Value::Null | Value::Array(_) | Value::Object(_) => Read::None,
        Value::Bool(cell) => Read::Bool(*cell),
        Value::String(cell) => Read::Text(cell),
        Value::Number(number) => {
            let whole = number.as_i64().map(i128::from);
            let whole = whole.or(number.as_u64().map(i128::from));
            let decimal = || Read::Number(number.as_f64().unwrap_or(f64::NAN));
            whole.map_or_else(decimal, Read::Whole)
        }
    }
}

/// The cells of a target. Beside a text, a number is the text that the user wrote.
///
/// # Errors
/// For a class that is a whole number which 64 bits can round.
fn typed_target(cells: &[Value], measured: bool) -> Result<Column> {
    if cells.iter().any(Value::is_string) {
        let text = |cell: &Value| (!cell.is_null()).then(|| py_str_scalar(cell));
        return Ok(Column::of_texts(cells.iter().map(text)));
    }
    let cells = cells.iter().map(read_cell);
    if !measured && cells.clone().any(|cell| cell.is_large()) {
        return Err(LARGE_LABEL.into());
    }
    Ok(as_is(cells))
}

/// The labels of the rows. The user gives one for each row, or none at all.
fn typed_labels(labels: Option<Vec<String>>) -> Option<Codes> {
    Some(Codes::of(labels?.into_iter().map(Some)))
}

/// A fold with a column for each side.
fn typed_fold(fold: RowFold) -> Result<GivenFold> {
    let (id, train, validation, metadata) = match fold {
        RowFold::Pair(train, held) => (None, train, held, None),
        RowFold::Named {
            fold_id,
            train_sample_ids,
            validation_sample_ids,
            metadata,
        } => (fold_id, train_sample_ids, validation_sample_ids, metadata),
    };
    let side = |cells: Vec<Value>| as_is(cells.iter().map(read_cell));
    Ok(GivenFold {
        id,
        train: side(train),
        validation: side(validation),
        repetition: fold_repetition(metadata.as_ref())?,
    })
}

impl DatasetRows {
    /// The dataset of these rows, with the numbers of each source: one line for each given row, where
    /// NaN is a missing cell.
    ///
    /// # Errors
    /// Those of [`GivenRows::build`], and when the numbers are not those of the sources.
    pub fn build(self, numbers: Vec<Matrix>) -> Result<Built> {
        let numbers = numbers
            .into_iter()
            .map(|numbers| Some(Parts::from(numbers)));
        self.given(numbers.collect())?.build()
    }

    /// These rows with typed columns, and the numbers of each source, or none when the host keeps them.
    ///
    /// # Errors
    /// When there are not as many sources, and for a cell that no column holds.
    pub fn given(self, numbers: Vec<Option<Parts>>) -> Result<GivenRows> {
        if numbers.len() != self.sources.len() {
            return Err(format!(
                "{} sources need one matrix each, got {}",
                self.sources.len(),
                numbers.len()
            ));
        }
        let sources = self.sources.into_iter().zip(numbers);
        let sources = sources.map(|(about, numbers)| GivenSource { about, numbers });
        let task = self.task_type.as_deref().map(task_name).transpose()?;
        let measured = task == Some("regression");
        let targets = self.targets.iter();
        let targets = targets.map(|cells| typed_target(cells, measured));
        let mut metadata = IndexMap::with_capacity(self.metadata.len());
        for (name, cells) in &self.metadata {
            let cells = cells.as_array();
            let cells = cells.ok_or("A metadata column is a list of cells")?;
            metadata.insert(name.clone(), one_kind(cells.iter().map(read_cell)));
        }
        let names = self.sample_ids.map(|names| {
            let empty = |name: &Value| name.is_null() || py_str_scalar(name).trim().is_empty();
            let name = |name: &Value| (!empty(name)).then(|| sample_name(name)).transpose();
            names.iter().map(name).collect::<Result<Vec<_>>>()
        });
        let copies = self.copies.iter().map(|row| u32::try_from(*row));
        let copies = copies.collect::<std::result::Result<_, _>>();
        let groups = self.groups.map(|groups| match groups {
            Groups::Column(name) => GivenGroups::Column(name),
            Groups::Rows(cells) => GivenGroups::Rows(one_kind(cells.iter().map(read_cell))),
        });
        Ok(GivenRows {
            name: self.name,
            sources: sources.collect(),
            partitions: match self.partitions {
                Partitions::Named(names) => {
                    GivenPartitions::Named(Codes::of(names.iter().map(Some)))
                }
                Partitions::Chosen(chosen) => GivenPartitions::Chosen(chosen),
            },
            sample_ids: names.transpose()?.map(Codes::of),
            numbered_rows: self.numbered_rows,
            group_ids: typed_labels(self.group_ids),
            origin_ids: typed_labels(self.origin_ids),
            unit_ids: typed_labels(self.unit_ids),
            repetition_ids: typed_labels(self.repetition_ids),
            fold_ids: self.fold_ids.map(Codes::of),
            targets: targets.collect::<Result<_>>()?,
            target_dtype: self.target_dtype,
            target_names: self.target_names,
            counted_targets: self.counted_targets,
            metadata,
            copies: copies.map_err(|_| "A dataset has less than 2^32 rows")?,
            folds: self
                .folds
                .into_iter()
                .map(typed_fold)
                .collect::<Result<_>>()?,
            folds_by_row: self.folds_by_row,
            task_type: self.task_type,
            refuse_missing: self.refuse_missing,
            identity: self.identity,
            groups,
            independent_unit_ids: self.independent_unit_ids,
            repetition: self.repetition,
            aggregate: self.aggregate,
        })
    }

    pub(crate) fn target_labels(&self) -> Vec<String> {
        if self.target_names.is_empty() {
            crate::public_dataset::default_targets(self.targets.len())
        } else {
            self.target_names.clone()
        }
    }

    pub(crate) fn group_column(&self) -> Option<&String> {
        match &self.groups {
            Some(Groups::Column(name)) => Some(name),
            Some(Groups::Rows(_)) => None,
            None => self.identity.group_id.as_ref(),
        }
    }

    pub(crate) fn sample_name_column(&self) -> Option<&String> {
        self.identity.sample_id.as_ref().or_else(|| {
            let (name, _) = self.metadata.get_key_value("sample_id")?;
            self.sample_ids.is_none().then_some(name)
        })
    }

    /// What a user reads whose column of sample names misses some: every row then has a number.
    fn rows_without_a_name(&self, measured: usize) -> Option<String> {
        let column = self.sample_name_column()?;
        let cells = self.metadata.get(column)?.as_array()?.iter().take(measured);
        let names = cells.map(metadata_text).collect::<Vec<_>>();
        let named = names
            .iter()
            .flatten()
            .filter(|name| !name.trim().is_empty());
        let missing = names.len() - named.clone().count();
        let one_each = named.collect::<BTreeSet<_>>().len() == names.len() - missing;
        (0 < missing && missing < names.len() && one_each).then(|| {
            format!(
                "{missing} of {} rows have no name in {} (an empty cell, or `nan`), so the rows have the numbers s0, s1, … and not the other names. Name each row to keep the names.",
                names.len(),
                py_repr_str(column)
            )
        })
    }

    /// What a user reads whose training rows share names in a column such as `Sample_ID` or `ID`,
    /// when nothing says what these names are: the folds do not read the column.
    fn undeclared_scans(&self, partitions: &[String]) -> Option<String> {
        let known = [self.group_column(), self.sample_name_column()];
        for (column, cells) in &self.metadata {
            if !crate::infer::identity::names_samples(column) || known.contains(&Some(column)) {
                continue;
            }
            let rows = cells.as_array()?.iter().zip(partitions);
            let rows = rows.filter(|(cell, part)| !cell.is_null() && *part == "train");
            let mut scans = BTreeMap::<String, usize>::new();
            for (cell, _) in rows {
                *scans.entry(py_str_scalar(cell)).or_default() += 1;
            }
            let repeated = scans.values().filter(|count| **count > 1).count();
            if repeated > 0 && scans.len() > 1 {
                return Some(format!("{repeated} of {} names of the column {shown} are on several training rows, and nothing says what this column is: the folds can put rows of one name in the training part and in the validation part, and the score is then too good if they are scans of one sample. Write `repetition` with {shown} if they are, or as false if they are not.", scans.len(), shown = py_repr_str(column)));
            }
        }
        None
    }

    /// The `sample_id` column when it names specimens, which can have several scans, and not
    /// rows. The rows without metadata say nothing.
    pub fn specimen_column(&self) -> Option<&String> {
        let column = self.sample_name_column()?;
        if self.identity.observation_id.as_ref() == Some(column) {
            return None;
        }
        let Partitions::Named(partitions) = &self.partitions else {
            return None;
        };
        let repeated = if let Some(origins) = &self.origin_ids {
            let mut seen = BTreeSet::new();
            let measured = partitions.len().saturating_sub(self.copies.len());
            origins
                .iter()
                .zip(&partitions[..measured])
                .any(|pair| !seen.insert(pair))
        } else {
            let mut seen = BTreeSet::new();
            let cells = self.metadata.get(column)?.as_array()?;
            cells
                .iter()
                .zip(partitions)
                .any(|(cell, part)| !cell.is_null() && !seen.insert((part, cell.to_string())))
        };
        (self.identity.observation_id.is_some() || repeated).then_some(column)
    }

    /// The name of each row that is no copy, or none when the user gave none, and the metadata
    /// columns that the record keeps for itself, which leave `metadata`.
    ///
    /// # Errors
    /// When the names are not one for each row, or when a row has none.
    pub fn names(
        &self,
        metadata: &mut Map<String, Value>,
        measured: usize,
    ) -> Result<(Option<Vec<String>>, Vec<String>)> {
        let count = measured + self.copies.len();
        let Some(own) = &self.sample_ids else {
            let identity = [&self.identity.observation_id, &self.identity.sample_id];
            let mut columns = identity.into_iter().flatten().cloned().collect::<Vec<_>>();
            columns.push("sample_id".into());
            return Ok(name_samples(metadata, &columns, measured));
        };
        let (_, reserved) = name_samples(metadata, &[], measured);
        if own.len() != count {
            return Err(unnamed_rows(count, own.len()));
        }
        let empty = |name: &Value| py_str_scalar(name).trim().is_empty() || name.is_null();
        let own = &own[..measured];
        let unnamed = own.iter().filter(|name| empty(name)).count();
        if unnamed > 0 {
            let of = own.len();
            return Err(format!("{unnamed} of {of} rows have no sample id: give one to each row, or leave `sample_ids` out"));
        }
        let names = own.iter().map(sample_name).collect::<Result<Vec<_>>>()?;
        let mut seen = BTreeSet::new();
        if let Some(name) = names.iter().find(|name| !seen.insert(*name)) {
            return Err(format!("the sample id {} is on several rows: each row needs its own. For several scans of one sample, name the metadata column of the samples in `repetition`", py_repr_str(name)));
        }
        Ok((Some(names), reserved))
    }

    /// The number of rows of the matrices, which all have the same.
    fn count(&self) -> Result<usize> {
        let counts: Vec<_> = self.sources.iter().map(|s| s.shape.0).collect();
        match counts.first() {
            None => Err("No features available: add samples first".into()),
            Some(first) if counts.iter().all(|count| count == first) => Ok(*first),
            _ => Err(format!(
                "All sources of X must have the same number of rows, got {counts:?}"
            )),
        }
    }

    /// Put the rows in the order of their partitions and name the partition of each one. Returns the
    /// rows of the matrices in that order, or None for all of them in their own.
    ///
    /// # Errors
    /// Those of [`partition_rows`], and when the targets or the metadata have other rows than the matrices.
    pub fn place(&mut self) -> Result<Option<Vec<usize>>> {
        let count = self.count()?;
        let measured = count
            .checked_sub(self.copies.len())
            .ok_or("The dataset has more copies than rows")?;
        for (number, &row) in self.copies.iter().enumerate() {
            if row >= measured {
                return Err(format!("The copy {number} copies the row {row}, and the last row that is no copy is {}",measured.saturating_sub(1)));
            }
        }
        if let Some(Groups::Rows(groups)) = &self.groups {
            if groups.len() != measured {
                return Err(unpaired_groups(groups.len(), measured));
            }
        }
        let labels = [
            &mut self.group_ids,
            &mut self.origin_ids,
            &mut self.unit_ids,
            &mut self.repetition_ids,
        ];
        let sizes = labels.iter().filter_map(|v| v.as_ref().map(Vec::len));
        if let Some(size) = sizes
            .chain(self.fold_ids.iter().map(Vec::len))
            .find(|&n| n != count)
        {
            return Err(format!(
                "The saved labels have {size} rows for {count} samples"
            ));
        }
        let chosen = match &mut self.partitions {
            Partitions::Named(names) => {
                if names.len() == 1 {
                    names.resize(count, names[0].clone());
                }
                if names.len() != count {
                    return Err(format!(
                        "{count} samples need one partition each, got {}",
                        names.len()
                    ));
                }
                return Ok(None);
            }
            Partitions::Chosen(chosen) => partition_rows(chosen, count, !self.targets.is_empty())?,
        };
        let rows = chosen.values().flatten().copied().collect::<Vec<_>>();
        let names = chosen
            .iter()
            .flat_map(|(name, rows)| std::iter::repeat_n(name.clone(), rows.len()));
        self.partitions = Partitions::Named(names.collect());
        let end = rows.iter().take_while(|&&i| i < measured).count();
        let originals = &rows[..end];
        if !self.copies.is_empty() {
            let places: HashMap<_, _> = originals.iter().copied().zip(0..).collect();
            let copies = std::mem::take(&mut self.copies);
            for &i in &rows[end..] {
                let at = i
                    .checked_sub(measured)
                    .ok_or("Copies must follow the measured rows")?;
                let row = places
                    .get(&copies[at])
                    .ok_or("Select each copy with its original row")?;
                self.copies.push(*row);
            }
        }
        for cells in &mut self.targets {
            if cells.len() != measured {
                return Err("X and y must have the same number of rows".into());
            }
            *cells = take(cells, originals);
        }
        for (name, cells) in &mut self.metadata {
            let Some(cells) = cells.as_array_mut().filter(|v| v.len() == measured) else {
                return Err(format!("the metadata column '{name}' must hold one value for each of the {measured} rows of X"));
            };
            *cells = take(cells, originals);
        }
        if let Some(names) = &mut self.sample_ids {
            if names.len() != count {
                return Err(unnamed_rows(count, names.len()));
            }
            *names = take(names, &rows);
        }
        if let Some(Groups::Rows(groups)) = &mut self.groups {
            *groups = take(groups, originals);
        }
        for labels in labels.into_iter().flatten() {
            *labels = take(labels, &rows);
        }
        if let Some(folds) = &mut self.fold_ids {
            *folds = take(folds, &rows);
        }
        self.move_folds(&rows, end)?;
        Ok((!rows.iter().copied().eq(0..count)).then_some(rows))
    }

    /// Give the folds the new numbers of their rows. Names stay as they are.
    fn move_folds(&mut self, rows: &[usize], measured: usize) -> Result<()> {
        if self.folds.is_empty() || rows.iter().copied().eq(0..rows.len()) {
            return Ok(());
        }
        let by_row = self.folds_by_row || self.numbered_rows;
        if !by_row
            && self
                .names(&mut self.metadata.clone(), measured)?
                .0
                .is_some()
        {
            return Ok(());
        }
        let places: HashMap<_, _> = rows.iter().map(usize::to_string).zip(0_usize..).collect();
        for (number, fold) in self.folds.iter_mut().enumerate() {
            let (RowFold::Pair(train, held)
            | RowFold::Named {
                train_sample_ids: train,
                validation_sample_ids: held,
                ..
            }) = fold;
            for cell in train.iter_mut().chain(held) {
                let row = py_str_scalar(cell);
                match places.get(&row) {
                    Some(place) => *cell = json!(place),
                    None if row.parse::<usize>().is_ok() => return Err(format!("The fold {number} attached to the dataset has the row {row}, which no partition has")),
                    None => {}
                }
            }
        }
        Ok(())
    }

    /// Give the rows of the last partitions without any cell a missing value. See [`check_paired`].
    fn complete(cells: &mut Vec<Value>, name: &str, partitions: &[String]) -> Result<()> {
        check_paired(cells.len(), name, partitions)?;
        cells.resize(partitions.len(), Value::Null);
        Ok(())
    }

    /// The task that the user declared, as a name of [`read_targets`].
    fn task(&self) -> Result<(Option<&'static str>, Option<bool>)> {
        let task = self.task_type.as_deref().map(task_name).transpose()?;
        Ok(match task {
            Some("classification") => (Some("multiclass"), Some(true)),
            other => (other, other.map(|task| task != "regression")),
        })
    }

    pub(crate) fn read_targets(&self, partitions: &[String]) -> Result<Option<ReadTargets>> {
        let given = self.targets.first().map_or(0, Vec::len);
        if self.targets.iter().any(|cells| cells.len() != given) {
            return Err("Targets need the same number of rows".into());
        }
        if given == 0 {
            return Ok(None);
        }
        let columns = self
            .targets
            .iter()
            .map(|cells| target_column(cells))
            .collect::<Vec<_>>();
        let trained = (0..given.min(partitions.len())).filter(|row| partitions[*row] == "train");
        read_targets(
            &columns,
            &trained.collect::<Vec<_>>(),
            self.task()?.0,
            self.refuse_missing,
        )
        .map(Some)
    }

    /// Write the targets in `data`. Returns the task that they show and a warning, or None without targets.
    fn write_targets(
        &mut self,
        data: &mut Value,
        partitions: &[String],
    ) -> Result<Option<ReadTargets>> {
        let (_, classes) = self.task()?;
        data["task_type"] = match classes {
            None => Value::Null,
            Some(true) => json!("classification"),
            Some(false) => json!("regression"),
        };
        let Some(read) = self.read_targets(partitions)? else {
            self.targets.clear();
            return Ok(None);
        };
        if classes == Some(false) {
            self.targets = read
                .columns
                .iter()
                .map(|cells| cells.iter().map(|cell| json!(cell)).collect())
                .collect();
        }
        for cells in &mut self.targets {
            for cell in cells.iter_mut() {
                if cell.as_str().is_some_and(crate::targets::is_missing_target) {
                    *cell = Value::Null;
                }
            }
            Self::complete(cells, "targets", partitions)?;
        }
        Ok(Some(read))
    }

    /// The columns of each source, as a record describes them, without its rows: their positions in the
    /// declared unit, or their names.
    pub fn source_bands(&self) -> Vec<Value> {
        let named = self.sources.iter().all(|source| source.name.is_some());
        let source = |(number, source): (usize, &RowSource)| {
            let name = match &source.name {
                Some(name) if named => name.clone(),
                _ if self.sources.len() == 1 => UNNAMED_SOURCE.into(),
                _ => format!("source_{number}"),
            };
            let headers = source.headers.as_deref().unwrap_or_default();
            let unit = source
                .unit
                .as_deref()
                .filter(|unit| ["nm", "cm-1"].contains(unit));
            let positions = unit
                .and_then(|_| band_positions(headers))
                .filter(|positions| !positions.is_empty());
            let distinct = || headers.iter().collect::<BTreeSet<_>>().len() == headers.len();
            let names =
                !headers.is_empty() && headers.iter().all(|name| !name.is_empty()) && distinct();
            let (units, coordinates) = match &positions {
                Some(positions) => (json!({"feature": unit}), json!({"feature": positions})),
                None => (json!({}), json!({})),
            };
            let mut bands = json!({
                "name": name, "axes": ["sample", "feature"], "shape": [null, source.shape.1],
                "axis_units": units, "axis_coordinates": coordinates,
                "feature_names": (positions.is_none() && names).then_some(headers),
            });
            if source.counted && headers.is_empty() {
                bands["counted"] = true.into();
            }
            bands
        };
        self.sources.iter().enumerate().map(source).collect()
    }

    /// `order` has the row of the matrices of each row of the record, or None for the same ones.
    fn write_sources(&self, ids: &[String], order: Option<&[usize]>) -> Vec<Value> {
        let mut sources = self.source_bands();
        for (source, own) in sources.iter_mut().zip(&self.sources) {
            let absent = own.absent.iter().collect::<BTreeSet<_>>();
            let row = |row: usize| order.map_or(row, |order| order[row]);
            let present = (0..ids.len()).map(|at| !absent.contains(&row(at)));
            let present = present.collect::<Vec<_>>();
            let columns = source["shape"][1].take();
            source
                .as_object_mut()
                .map(|source| source.shift_remove("shape"));
            source["representation_id"] = json!("tabular_numeric");
            source["sample_ids"] = json!(ids);
            source["presence_mask"] =
                json!({"dtype": "bool", "shape": [ids.len()], "values": present});
            source["array"] =
                json!({"dtype": "float64", "shape": [ids.len(), columns], "values": null});
        }
        sources
    }

    /// A corrected column names its samples, units and groups again.
    pub(crate) fn forget_labels(&mut self, column: &str) {
        let names = |declared: Option<&String>| declared.is_some_and(|name| name == column);
        if names(self.sample_column()) || names(self.identity.sample_id.as_ref()) {
            self.origin_ids = None;
        }
        if names(self.independent_unit_ids.as_ref()) {
            self.unit_ids = None;
        }
        if names(self.group_column()) {
            self.group_ids = None;
        }
    }

    /// Keep the labels before `start`. A new declaration clears just its own labels.
    pub(crate) fn label_rows(&mut self, start: usize, ids: &[String]) -> Result<Vec<String>> {
        let n = ids.len();
        let Partitions::Named(parts) = &self.partitions else {
            return Ok(vec![]);
        };
        let parts = parts[..n]
            .iter()
            .map(|p| fold_partition(p))
            .collect::<Vec<_>>();
        // The next scan may be the first repeat of a named sample.
        let sample = self.identity.sample_id.as_ref();
        let repetition = self
            .sample_column()
            .or(sample.filter(|_| self.origin_ids.is_some()))
            .cloned();
        let group = self.group_column().cloned();
        let fill = |saved: &mut Option<Vec<String>>, name: Option<&String>, alone: bool| {
            let mut missing = None;
            let from = if saved.is_some() { start.min(n) } else { 0 };
            let labels = saved.get_or_insert_with(Vec::new);
            if name.is_none() && alone {
                if from < n {
                    labels.truncate(from);
                    labels.extend_from_slice(&ids[from..]);
                }
            } else {
                let cells = match (name, &self.groups) {
                    (Some(key), _) if from == n && !self.metadata.contains_key(key) => None,
                    (Some(key), _) => Some(column(&self.metadata, key)?.to_vec()),
                    (_, Some(Groups::Rows(values))) => Some(metadata_column(values)),
                    _ => None,
                };
                // The warning also counts the rows whose labels are saved.
                let first = if cells.is_some() { 0 } else { from };
                let mut cells = cells.unwrap_or_default();
                cells.resize(n, Value::Null);
                let key = name.map_or("groups", String::as_str);
                let own = alone.then_some(&ids[first..]);
                let (new, warning) = block_labels(&cells[first..], key, &parts[first..], own);
                missing = warning;
                if from < n {
                    labels.truncate(from);
                    labels.extend(new.into_iter().skip(from - first));
                }
            }
            for &row in self.copies.iter().skip(labels.len() - n) {
                labels.push(labels[row].clone());
            }
            Ok::<_, String>(missing)
        };
        fill(&mut self.origin_ids, repetition.as_ref(), true)?;
        let mut warnings = Vec::new();
        if self.unit_ids.is_some() || self.independent_unit_ids.is_some() {
            let units = self.independent_unit_ids.as_ref();
            warnings.extend(fill(&mut self.unit_ids, units, true)?);
        }
        if self.group_ids.is_some() || self.groups.is_some() || group.is_some() {
            warnings.extend(fill(&mut self.group_ids, group.as_ref(), false)?);
        }
        // One column can give the units and the groups.
        warnings.dedup();
        Ok(warnings)
    }

    /// The record of these rows.
    ///
    /// # Errors
    /// When the rows of the sources, of the targets and of the metadata cannot be paired, when a
    /// setting names a column that the metadata does not have, and the errors of [`partition_rows`]
    /// and [`read_targets`].
    pub fn record(mut self) -> Result<DatasetRecord> {
        let mut order = self.place()?;
        for column in self.metadata.values_mut() {
            let Value::Array(cells) = column else {
                return Err("A metadata column is a list of cells".into());
            };
            *cells = metadata_column(cells);
        }
        let settled = self.settle();
        let refused = self.refused_repetition();
        let repetition = self.sample_column().cloned();
        let Partitions::Named(mut partitions) = self.partitions.clone() else {
            return Err("One partition for each row required".into());
        };
        let measured = partitions.len() - self.copies.len();
        partitions.truncate(measured);

        let mut data = json!({
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "source_alignment": "strict",
            "name": self.name, "groups": null, "y": null, "target_names": [], "target_mask": null,
        });
        let read = self.write_targets(&mut data, &partitions)?;
        for cells in self.metadata.values_mut().filter_map(Value::as_array_mut) {
            Self::complete(cells, "metadata", &partitions)?;
        }
        let mut metadata = self.metadata.clone();
        let (given, reserved) = self.names(&mut metadata, measured)?;
        let numbered = self.numbered_rows || given.is_none();
        let ids = given.unwrap_or_else(|| row_numbers(measured));
        let reserved = reserved.iter().map(|column| format!("The metadata column `{column}` is left out: the dataset record keeps this name for itself. Rename the column to read it."));
        let mut warnings: Vec<_> = settled.into_iter().chain(refused).chain(reserved).collect();

        // A binding can give the names as a column so they follow the rows through filtering.
        let explicit = match self.identity.sample_id.as_deref() {
            Some("sample_ids") => self.metadata.get("sample_ids").and_then(Value::as_array),
            None if !self.numbered_rows => self.sample_ids.as_ref(),
            _ => None,
        };
        let sample_ids = self.metadata.get("sample_id").and_then(Value::as_array);
        if let (Some(names), Some(cells)) = (explicit, sample_ids) {
            let names = names.iter().take(measured).map(py_str_scalar);
            if names.ne(cells.iter().map(py_str_scalar)) {
                warnings.push("The names in `sample_ids` take precedence over the metadata column `sample_id`.".into());
            }
        }

        if let (None, Some(name)) = (&repetition, self.sample_name_column()) {
            let cells = column(&self.metadata, name)?;
            warnings.extend(shared_names(cells, name, &partitions));
        }
        if numbered && repetition.is_none() {
            warnings.extend(self.rows_without_a_name(measured));
        }
        if repetition.is_none() && !matches!(self.repetition, Some(Declared::Refused)) {
            warnings.extend(self.undeclared_scans(&partitions));
        }
        let saved = self.origin_ids.is_some();
        warnings.extend(self.label_rows(measured, &ids)?);
        let origins = self.origin_ids.as_ref().unwrap();

        // A transfer method names the rows of another partition. No fold and no score has them.
        let mut apart = BTreeMap::<String, Vec<usize>>::new();
        let mut kept = Vec::with_capacity(measured);
        for (row, part) in partitions.iter().enumerate() {
            match PARTITIONS.contains(&part.as_str()) {
                true => kept.push(row),
                false => apart.entry(part.clone()).or_default().push(row),
            }
        }
        let mut copy_of = vec![Value::Null; kept.len()];
        let mut names = take(&ids, &kept);
        let mut known = names.iter().cloned().collect::<BTreeSet<_>>();
        let mut every = kept.clone();
        for (number, row) in self.copies.iter().enumerate() {
            let name = match &self.sample_ids {
                Some(ids) if saved => sample_name(&ids[measured + number])?,
                _ => crate::dataset_view::copy_name(&ids[*row], number),
            };
            if !known.insert(name.clone()) {
                return Err(format!(
                    "The sample name {} is the one that a copy of a row gets: write another one.",
                    py_repr_str(&name)
                ));
            }
            copy_of.push(json!(ids[*row]));
            names.push(name);
            every.push(*row);
        }
        // The sample of each row apart: a transfer method refuses those that the run has too. A
        // declared sample id names the sample of a single scan too, and the run can have it under
        // the number of its row.
        let samples = match (&repetition, self.sample_name_column()) {
            (None, Some(name)) if !apart.is_empty() => column(&self.metadata, name)?,
            _ => &[][..],
        };
        let mut first = BTreeMap::new();
        for row in kept.iter().filter(|_| !samples.is_empty()) {
            first.entry(samples[*row].to_string()).or_insert(*row);
        }
        let sample = |row: usize| match samples.get(row) {
            Some(sample) if !sample.is_null() => {
                &ids[*first.get(&sample.to_string()).unwrap_or(&row)]
            }
            _ => &origins[row],
        };
        let mut domains = Map::new();
        for (part, places) in &apart {
            let names = (0..).map(|number| format!("{part}:{number}"));
            let samples = places.iter().map(|row| json!(sample(*row)));
            let origins = names.zip(samples).collect::<Map<_, _>>();
            let domain = json!({"mode":"partition","origins":origins});
            domains.insert(part.clone(), domain);
        }
        let ids = names;
        if !apart.is_empty() || !self.copies.is_empty() {
            partitions = take(&partitions, &every);
            let columns = metadata.values_mut().filter_map(Value::as_array_mut);
            for cells in columns.chain(&mut self.targets) {
                *cells = take(cells, &every);
            }
        }
        let mut rows = kept;
        rows.extend(measured..measured + self.copies.len());
        order = match order {
            Some(order) => Some(take(&order, &rows)),
            None => (!apart.is_empty()).then(|| rows.clone()),
        };

        let mut version = 1;
        if !self.targets.is_empty() {
            let classes = data["task_type"] == "classification";
            let (mut y, mask, known) = target_values(&self.targets, classes)?;
            if y["dtype"] == "float64" && self.target_dtype.as_deref() == Some("float32") {
                y["dtype"] = json!("float32");
            }
            version = if known { 1 } else { 2 };
            check_target_names(&self.target_names, self.targets.len())?;
            if self.target_names.is_empty() {
                data[crate::public_dataset::UNNAMED_TARGETS] = true.into();
                if self.counted_targets {
                    data["counted_targets"] = true.into();
                }
            }
            data["target_names"] = json!(self.target_labels());
            (data["y"], data["target_mask"]) = (y, mask);
        }
        data["sources"] = json!(self.write_sources(&ids, order.as_deref()));
        if self.sources.iter().any(|source| !source.absent.is_empty()) {
            data["source_alignment"] = json!("left");
        }
        data["partitions"] = text_array(&partitions);
        if let Some(groups) = &self.group_ids {
            data["groups"] = text_array(&take(groups, &rows));
        }
        if let Some(units) = &self.unit_ids {
            data["independent_unit_ids"] = json!(take(units, &rows));
            if let Some(repetitions) = &self.repetition_ids {
                data["repetition_ids"] = json!(take(repetitions, &rows));
            } else if self.independent_unit_ids.is_some() {
                data["repetition_ids"] = json!(ids);
            }
        }
        if !metadata.is_empty() {
            data["metadata"] = Value::Object(metadata);
        }
        let origins = take(origins, &rows);
        let folds = self.write_folds(&rows, &ids, &partitions, numbered)?;
        let (count, kept) = (self.folds.len(), folds.len());
        if kept < count {
            warnings.push(format!(
                "{} of {count} folds attached to the dataset have no validation rows and are left out.",
                count - kept
            ));
        }
        let fold_ids = match &self.fold_ids {
            Some(labels) => take(labels, &rows),
            None => vec![None; ids.len()],
        };
        data["sample_ids"] = json!(ids);
        let mut record = json!({
            "schema": format!("nirs4all.dataset.v{version}"), "schema_version": version, "dataset": data,
            "origin_ids": origins, "fold_ids": fold_ids,
        });
        if !self.copies.is_empty() {
            record["copy_of"] = json!(copy_of);
        }
        if numbered {
            record[NUMBERED] = json!(true);
        }
        let columns = json!({
            "repetition": self.repetition.as_ref().and_then(Declared::given),
            "sample_id": self.sample_name_column(), "observation_id":self.identity.observation_id,
            "groups":self.group_column(), "independent_unit_ids":self.independent_unit_ids,
        });
        keep_columns(&mut record, columns);
        let mut item = json!({"dataset": record});
        if !apart.is_empty() && !rows.iter().copied().eq(0..rows.len()) {
            item["row_numbers"] = json!(rows);
        }
        if !domains.is_empty() {
            item["operands"] = json!({"domains": domains});
        }
        if let Some(repetition) = repetition {
            item["repetition"] = json!(repetition);
        }
        if let Some(Declared::As(aggregate)) = &self.aggregate {
            let task = self.task()?.0.or(read.as_ref().map(|read| read.task));
            let usual = if task.is_none_or(|task| task == "regression") {
                "mean"
            } else {
                "vote"
            };
            item["aggregate"] = json!({
                "column": aggregate.column, "method": aggregate.method.as_deref().unwrap_or(usual),
                "exclude_outliers": aggregate.exclude_outliers,
            });
        }
        if !folds.is_empty() {
            item["folds"] = json!(folds);
        }
        Ok(DatasetRecord {
            item,
            rows: order,
            apart: apart.into_iter().collect(),
            target_warning: read.and_then(|read| read.warning),
            warnings,
        })
    }

    pub(crate) fn set_folds(&mut self, folds: Vec<RowFold>) {
        self.fold_ids = None;
        self.folds_by_row = false;
        self.folds = folds;
    }

    /// The declared folds with the names of the record. A fold without validation rows is left out.
    /// A fold number is one of `rows`.
    fn write_folds(
        &self,
        rows: &[usize],
        ids: &[String],
        partitions: &[String],
        numbered: bool,
    ) -> Result<Vec<Value>> {
        let mut names = HashMap::new();
        if !self.folds_by_row {
            names.extend(ids.iter().cloned().zip(ids));
        }
        if numbered || self.folds_by_row {
            names.extend(rows.iter().map(usize::to_string).zip(ids));
        }
        let held_out = ids.iter().zip(partitions);
        let held_out = held_out.filter(|(_, part)| matches!(part.as_str(), "test" | "predict"));
        let held_out: HashSet<_> = held_out.map(|(name, _)| name).collect();
        let sides = self.folds.iter().map(|fold| match fold {
            RowFold::Pair(train, held) => (None, train, held, None),
            RowFold::Named {
                fold_id,
                train_sample_ids,
                validation_sample_ids,
                metadata,
            } => (
                fold_id.as_ref(),
                train_sample_ids,
                validation_sample_ids,
                metadata.as_ref(),
            ),
        });
        if !self.folds.is_empty() && sides.clone().all(|(_, _, held, _)| held.is_empty()) {
            let count = self.folds.len();
            return Err(format!(
                "None of the {count} folds attached to the dataset has validation rows."
            ));
        }
        let folds = sides.filter(|(_, _, held, _)| !held.is_empty()).enumerate();
        let folds = folds.map(|(number, (name, train, held, metadata))| {
            let name = name.cloned().unwrap_or_else(|| format!("fold{number}"));
            let known = |row: &Value| names.get(&py_str_scalar(row));
            let mut lost = train.iter().chain(held).filter(|row| known(row).is_none()).peekable();
            if let Some(first) = lost.peek().map(|row| py_str_scalar(row)) {
                let count = lost.map(Value::to_string).collect::<BTreeSet<_>>().len();
                return Err(format!("The fold {number} attached to the dataset has {count} rows that the dataset does not have, as {first}: write the names of its samples, or their numbers when they have no names."));
            }
            let named = |rows: &[Value]| rows.iter().filter_map(known).collect::<Vec<_>>();
            let apart = named(train).into_iter().chain(named(held)).filter(|name| held_out.contains(*name)).collect::<BTreeSet<_>>();
            if let Some(first) = apart.first() {
                return Err(format!("The fold {number} attached to the dataset has {} rows of the partition `test` or `predict`, as {first}. A fold has training rows only.", apart.len()));
            }
            let mut fold = json!({"fold_id": name, "train_sample_ids": named(train), "validation_sample_ids": named(held)});
            let repetition = fold_repetition(metadata)?;
            if repetition > 0 {
                fold["metadata"] = json!({"repetition": repetition});
            }
            Ok(fold)
        });
        folds.collect()
    }
}

#[cfg(test)]
#[path = "dataset_rows_tests.rs"]
mod tests;
