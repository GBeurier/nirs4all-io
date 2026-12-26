// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Edits of a dataset record before a training: which rows it has, and what its target is.
//! The caller decides; these functions write the record.
use std::collections::{BTreeMap, BTreeSet, HashSet};

use serde_json::{json, Value};

use crate::infer::detect_target_task;
use crate::public_dataset::DatasetResult;

/// The partition of each sample. A dataset without partitions gives nothing.
pub fn partitions(record: &Value) -> impl Iterator<Item = &str> {
    let given = &record["dataset"]["partitions"];
    let values = given.as_array().or_else(|| given["values"].as_array());
    let values = values.into_iter().flatten();
    values.map(|value| value.as_str().unwrap_or_default())
}

/// Give the rows of the partition `from` to the partition `to`.
pub fn rename_partition(record: &mut Value, from: &str, to: &str) {
    let values = record["dataset"]["partitions"]["values"].as_array_mut();
    for value in values.into_iter().flatten().filter(|value| *value == from) {
        *value = json!(to);
    }
}

/// Take the rows of a partition out of the record.
pub fn leave_out_partition(record: &mut Value, partition: &str) {
    let kept = partitions(record).map(|part| part != partition);
    let kept = kept.collect::<Vec<_>>();
    let ids = record["dataset"]["sample_ids"].as_array();
    let ids = ids.into_iter().flatten().filter_map(Value::as_str);
    let left = ids.zip(&kept).filter(|(_, kept)| !**kept);
    let left = left
        .map(|(id, _)| id.to_owned())
        .collect::<HashSet<String>>();
    for key in ["origin_ids", "fold_ids", "copy_of"] {
        keep(record.get_mut(key), &kept);
    }
    let raw = &mut record["dataset"];
    for key in ["sample_ids", "independent_unit_ids", "repetition_ids"] {
        keep(raw.get_mut(key), &kept);
    }
    for key in ["y", "target_mask", "groups", "partitions"] {
        keep_array(raw.get_mut(key), &kept);
    }
    let columns = raw.get_mut("metadata").and_then(Value::as_object_mut);
    for column in columns.into_iter().flat_map(|columns| columns.values_mut()) {
        keep(Some(column), &kept);
    }
    for source in raw["sources"].as_array_mut().into_iter().flatten() {
        // A source can have fewer samples than the dataset, in another order.
        let ids = source["sample_ids"].as_array().into_iter().flatten();
        let kept = ids.map(|id| id.as_str().is_none_or(|id| !left.contains(id)));
        let kept = kept.collect::<Vec<_>>();
        keep(source.get_mut("sample_ids"), &kept);
        keep_array(source.get_mut("presence_mask"), &kept);
        let offsets = source["offsets"]["values"].as_array();
        let offsets = offsets.into_iter().flatten().filter_map(Value::as_u64);
        let offsets = offsets.collect::<Vec<_>>();
        if offsets.is_empty() {
            keep_array(source.get_mut("array"), &kept);
            continue;
        }
        // Series of different lengths, one after the other.
        let lengths = offsets.windows(2).map(|ends| ends[1] - ends[0]);
        let lengths = lengths.zip(&kept).collect::<Vec<_>>();
        let points = lengths
            .iter()
            .flat_map(|(length, kept)| (0..*length).map(|_| **kept));
        let points = points.collect::<Vec<_>>();
        for key in ["array", "time_coordinates", "value_validity"] {
            keep_array(source.get_mut(key), &points);
        }
        let mut ends = vec![0];
        for (length, _) in lengths.iter().filter(|(_, kept)| **kept) {
            ends.push(ends[ends.len() - 1] + length);
        }
        source["offsets"]["shape"] = json!([ends.len()]);
        source["offsets"]["values"] = json!(ends);
    }
}

/// Keep some of the values of a list. An absent field stays absent.
fn keep(values: Option<&mut Value>, kept: &[bool]) {
    if let Some(values) = values.and_then(Value::as_array_mut) {
        let mut kept = kept.iter();
        values.retain(|_| kept.next().is_none_or(|kept| *kept));
    }
}

fn keep_array(array: Option<&mut Value>, kept: &[bool]) {
    if let Some(array) = array.filter(|array| array.is_object()) {
        keep(array.get_mut("values"), kept);
        array["shape"][0] = json!(array["values"].as_array().map_or(0, Vec::len));
    }
}

/// Whether the dataset has targets and does not say what they are.
pub fn is_task_undeclared(record: &Value) -> bool {
    let data = &record["dataset"];
    data["task_type"].is_null() && !data["y"].is_null()
}

/// The number of a cell, NaN when it is not one, and its text.
type TargetCell = (f64, Option<String>);

/// The target of a record without a declared task: its cells by column, as numbers and as
/// text. A cell without a value is `(NaN, None)`.
pub struct UndeclaredTarget {
    names: Vec<String>,
    columns: Vec<Vec<TargetCell>>,
    vector: bool,
    /// The rows that a model learns from.
    training: Vec<bool>,
    ids: Vec<String>,
}

impl UndeclaredTarget {
    pub fn read(record: &Value) -> DatasetResult<Self> {
        let data = &record["dataset"];
        let rows = data["y"]["values"].as_array();
        let rows = rows.ok_or("the targets of the dataset have no values")?;
        let mask = data["target_mask"]["values"].as_array();
        let row = |(at, row): (usize, &Value)| match row {
            Value::Array(cells) => {
                let cell = |(column, value)| cell(value, mask.map(|mask| &mask[at][column]));
                cells.iter().enumerate().map(cell).collect()
            }
            value => vec![cell(value, mask.map(|mask| &mask[at]))],
        };
        let vector = !rows.iter().any(Value::is_array);
        let rows = Vec::from_iter(rows.iter().enumerate().map(row));
        let width = rows.first().map_or(0, Vec::len);
        if rows.iter().any(|row: &Vec<_>| row.len() != width) {
            return Err("the rows of the target have different numbers of columns".into());
        }
        let column = |at: usize| rows.iter().map(|row| row[at].clone()).collect();
        let names = data["target_names"].as_array().into_iter().flatten();
        let names = Vec::from_iter(names.map(|name| name.as_str().unwrap_or_default().into()));
        let partitions = partitions(record).map(|part| part == "train");
        let ids = data["sample_ids"].as_array().into_iter().flatten();
        Ok(Self {
            names: match names.len() == width {
                true => names,
                false => (0..width).map(|at| format!("y{at}")).collect(),
            },
            columns: (0..width).map(column).collect(),
            vector,
            training: partitions
                .chain(std::iter::repeat(true))
                .take(rows.len())
                .collect(),
            ids: Vec::from_iter(ids.map(|id| id.as_str().unwrap_or_default().into())),
        })
    }

    /// The task that the values look like, for each column: `regression`, `binary` or
    /// `multiclass`.
    pub fn tasks(&self) -> Vec<&'static str> {
        let columns = self.columns.iter();
        columns.map(|column| detect_target_task(column).0).collect()
    }

    /// Whether no cell is a text.
    pub fn is_numeric(&self) -> bool {
        let mut cells = self.columns.iter().flatten();
        cells.all(|(_, text)| text.is_none())
    }

    /// Whether the numbers can be those of classes: they are whole, or they look like classes.
    pub fn can_be_classes(&self) -> bool {
        let mut cells = self.columns.iter().flatten();
        let whole = cells.all(|(number, _)| number.is_nan() || number.fract() == 0.0);
        whole || !self.is_numeric() || !self.tasks().contains(&"regression")
    }

    /// Write the task of the dataset, with the target that it learns: the measured values, or
    /// the classes.
    ///
    /// # Errors
    /// For a classification, when the target has measured values. For a regression, when its
    /// texts are numbers with a comma or a space.
    pub fn declare(
        mut self,
        record: &mut Value,
        classification: bool,
        warnings: &mut Vec<String>,
    ) -> DatasetResult<()> {
        if !classification {
            self.number(warnings)?;
            self.write(record, "float64", |(number, _)| json!(number));
            record["dataset"]["task_type"] = "regression".into();
            return Ok(());
        }
        if !self.can_be_classes() {
            return Err("the target has measured values, not classes".into());
        }
        let mut cells = self.columns.iter().flatten();
        let whole = cells.all(|(number, _)| number.is_nan() || number.fract() == 0.0);
        if whole && self.is_numeric() {
            self.write(record, "int64", |(number, _)| match number.is_nan() {
                true => json!(0),
                false => json!(*number as i64),
            });
        } else {
            self.write(record, "object", |(number, text)| match text {
                Some(text) => json!(text),
                None if number.is_nan() => Value::Null,
                None => json!(number.to_string()),
            });
        }
        record["dataset"]["task_type"] = "classification".into();
        Ok(())
    }

    /// Make measured values of the cells. A column of names has the numbers of its names, in
    /// their order.
    fn number(&mut self, warnings: &mut Vec<String>) -> DatasetResult<()> {
        for (name, column) in self.names.iter().zip(&mut self.columns) {
            let texts = column.iter().filter(|(number, _)| number.is_nan());
            let texts = Vec::from_iter(texts.filter_map(|(_, text)| text.as_deref()));
            let Some(first) = texts.first() else { continue };
            if texts.len() < column.iter().filter(|cell| is_observed(cell)).count() {
                let at = |(number, text): &TargetCell| number.is_nan() && text.is_some();
                let at = column.iter().position(at).and_then(|row| self.ids.get(row));
                let sample = at.map_or(String::new(), |id| format!(" of the sample `{id}`"));
                warnings.push(format!(
                    "the target `{name}` has {} cells that are no number, the first one is `{first}`{sample}: they count as missing",
                    texts.len()
                ));
                continue;
            }
            let joined = |text: &&str| {
                let digits = text.chars().filter(|c| !matches!(c, ' ' | ','));
                digits.collect::<String>().parse::<f64>().is_ok()
            };
            if texts.iter().all(joined) {
                return Err(format!(
                    "the values of the target `{name}` are numbers with a comma or a space, such as '{first}', and would be read as class names. Write a decimal point and no thousands separator, as in 1234.5"
                ));
            }
            // The names of the training rows come first, as `read_targets` numbers the classes.
            let known = column.iter().zip(&self.training);
            let known = known.filter_map(|((_, text), train)| text.clone().filter(|_| *train));
            let known = BTreeSet::from_iter(known);
            let every = BTreeSet::from_iter(column.iter().filter_map(|(_, text)| text.clone()));
            let labels = Vec::from_iter(known.iter().chain(every.difference(&known)));
            let shown = labels.iter().take(3).map(|label| label.as_str());
            let shown = shown.collect::<Vec<_>>().join(", ");
            let more = if labels.len() > 3 { ", ..." } else { "" };
            warnings.push(format!(
                "the target `{name}` has class names ({shown}{more}) and the model is a regressor. It learns the numbers of the names, 0, 1, 2..., as quantities, and the scores are errors on these numbers. For a classification, use a classifier: for PLS-DA, PLSDA of n4m.roles"
            ));
            let places = labels.into_iter().zip(0_u32..).collect::<BTreeMap<_, _>>();
            for (number, text) in column.iter_mut() {
                let place = text.as_ref().and_then(|text| places.get(text));
                *number = place.map_or(f64::NAN, |place| f64::from(*place));
            }
        }
        Ok(())
    }

    fn write(&self, record: &mut Value, dtype: &str, value: impl Fn(&TargetCell) -> Value) {
        let table = |value: &dyn Fn(&TargetCell) -> Value| match self.vector {
            true => self.columns[0].iter().map(value).collect::<Value>(),
            false => {
                let rows = 0..self.training.len();
                let row = |at: usize| self.columns.iter().map(|one| value(&one[at])).collect();
                rows.map(row).collect::<Vec<Value>>().into()
            }
        };
        let data = &mut record["dataset"];
        let shape = data["y"]["shape"].clone();
        data["y"] = json!({"dtype": dtype, "shape": shape, "values": table(&value)});
        let observed = |cell: &TargetCell| json!(!value(cell).is_null() && is_observed(cell));
        let mut cells = self.columns.iter().flatten();
        if cells.any(|cell| observed(cell) != true) {
            data["target_mask"] =
                json!({"dtype": "bool", "shape": shape, "values": table(&observed)});
        }
    }
}

fn is_observed((number, text): &TargetCell) -> bool {
    !number.is_nan() || text.is_some()
}

fn cell(value: &Value, observed: Option<&Value>) -> TargetCell {
    if observed == Some(&json!(false)) {
        return (f64::NAN, None);
    }
    match value {
        Value::Number(number) => (number.as_f64().unwrap_or(f64::NAN), None),
        Value::String(text) => match text.trim() {
            "" => (f64::NAN, None),
            trimmed => match trimmed.parse::<f64>().ok().filter(|n| n.is_finite()) {
                Some(number) => (number, Some(text.clone())),
                None => (f64::NAN, Some(text.clone())),
            },
        },
        _ => (f64::NAN, None),
    }
}

/// Cut the measured target of a record into classes. The class of a value is the number of
/// points that are not above it. `points` rise, with one list for every column or one for each.
///
/// # Errors
/// When the target of the dataset already has classes, or without a list of points.
pub fn cut_targets(record: &mut Value, points: &[Vec<f64>]) -> DatasetResult<()> {
    let data = &mut record["dataset"];
    if data["task_type"] == "classification" {
        return Err("the target of the dataset already has classes".into());
    }
    let every = points.first().ok_or("the cut of the target has no point")?;
    for row in data["y"]["values"].as_array_mut().into_iter().flatten() {
        let cells = match row {
            Value::Array(cells) => cells.as_mut_slice(),
            cell => std::slice::from_mut(cell),
        };
        for (column, cell) in cells.iter_mut().enumerate() {
            let points = points.get(column).unwrap_or(every);
            if let Some(value) = cell.as_f64() {
                *cell = points.partition_point(|point| *point <= value).into();
            }
        }
    }
    data["y"]["dtype"] = "int64".into();
    data["task_type"] = "classification".into();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(y: Value, dtype: &str) -> Value {
        let rows = y.as_array().unwrap();
        let shape = match rows[0].as_array() {
            Some(cells) => json!([rows.len(), cells.len()]),
            None => json!([rows.len()]),
        };
        let mut train = vec!["train"; rows.len()];
        *train.last_mut().unwrap() = "test";
        json!({"dataset": {
            "y": {"dtype": dtype, "shape": shape, "values": y},
            "partitions": {"dtype": "<U5", "shape": [train.len()], "values": train},
        }})
    }

    fn declared(y: Value, dtype: &str, classes: bool) -> Result<(Value, Vec<String>), String> {
        let (mut record, mut warnings) = (record(y, dtype), Vec::new());
        let target = UndeclaredTarget::read(&record).unwrap();
        target.declare(&mut record, classes, &mut warnings)?;
        Ok((record["dataset"].take(), warnings))
    }

    #[test]
    fn a_task_learns_the_measured_values_or_the_classes() {
        let y = json!([28.0, 29.0, 28.0, 31.0]);
        let (data, _) = declared(y.clone(), "float64", false).unwrap();
        assert_eq!(data["task_type"], "regression");
        assert_eq!(data["y"]["values"], y);
        let (data, _) = declared(y, "float64", true).unwrap();
        assert_eq!(data["task_type"], "classification");
        assert_eq!(data["y"]["dtype"], "int64");
        assert_eq!(data["y"]["values"], json!([28, 29, 28, 31]));
        let measured = declared(json!([1.25, 2.5, 3.125, 4.0625]), "float64", true);
        assert!(measured.unwrap_err().contains("measured values"));
    }

    #[test]
    fn a_regression_learns_numbers_beside_the_numbers_of_names() {
        // `a` is only in the test row, so it comes after the names of the training rows.
        let y = json!([["28.5", "low"], ["29", "high"], ["n/a", "low"], ["31", "a"]]);
        let (data, warnings) = declared(y, "object", false).unwrap();
        let expected = json!([[28.5, 1.0], [29.0, 0.0], [null, 1.0], [31.0, 2.0]]);
        assert_eq!(data["y"]["values"], expected);
        let mask = json!([[true, true], [true, true], [false, true], [true, true]]);
        assert_eq!(data["target_mask"]["values"], mask);
        assert!(warnings[0].contains("the first one is `n/a`"));
        assert!(warnings[1].contains("class names (high, low, a)"));
    }

    #[test]
    fn a_number_with_a_comma_is_not_a_class() {
        let refused = declared(json!(["1,5", "2,5"]), "<U3", false).unwrap_err();
        assert!(refused.contains("such as '1,5'"), "{refused}");
    }

    #[test]
    fn a_value_on_a_point_is_in_the_class_above_it() {
        let mut one = record(json!([1.0, 2.0, null, 3.5]), "float64");
        cut_targets(&mut one, &[vec![2.0, 3.0]]).unwrap();
        assert_eq!(one["dataset"]["y"]["values"], json!([0, 1, null, 2]));
        assert!(cut_targets(&mut one, &[vec![2.0]]).is_err());
        let mut two = record(json!([[1.0, 1.0], [2.0, 9.0]]), "float64");
        cut_targets(&mut two, &[vec![2.0], vec![1.0, 5.0]]).unwrap();
        assert_eq!(two["dataset"]["y"]["values"], json!([[0, 1], [1, 2]]));
    }

    /// The rows leave every field, also a source with other samples and series of other lengths.
    #[test]
    fn the_rows_of_a_partition_leave_the_record() {
        let mut data = json!({
            "origin_ids": ["a", "b", "c"], "fold_ids": [null, "f", null],
            "dataset": {
                "sample_ids": ["a", "b", "c"],
                "y": {"shape": [3], "values": [1, 2, 3]},
                "partitions": {"shape": [3], "values": ["train", "val", "test"]},
                "metadata": {"site": ["x", "y", "z"]},
                "sources": [
                    {"sample_ids": ["b", "a"], "array": {"shape": [2, 1], "values": [[20], [10]]}},
                    {"sample_ids": ["a", "b", "c"], "offsets": {"shape": [4], "values": [0, 2, 3, 5]},
                        "array": {"shape": [5], "values": [1, 2, 3, 4, 5]}},
                ],
            },
        });
        leave_out_partition(&mut data, "val");
        rename_partition(&mut data, "test", "train");
        assert_eq!(
            data,
            json!({
                "origin_ids": ["a", "c"], "fold_ids": [null, null],
                "dataset": {
                    "sample_ids": ["a", "c"],
                    "y": {"shape": [2], "values": [1, 3]},
                    "partitions": {"shape": [2], "values": ["train", "train"]},
                    "metadata": {"site": ["x", "z"]},
                    "sources": [
                        {"sample_ids": ["a"], "array": {"shape": [1, 1], "values": [[10]]}},
                        {"sample_ids": ["a", "c"], "offsets": {"shape": [3], "values": [0, 2, 4]},
                            "array": {"shape": [4], "values": [1, 2, 4, 5]}},
                    ],
                },
            })
        );
    }
}
