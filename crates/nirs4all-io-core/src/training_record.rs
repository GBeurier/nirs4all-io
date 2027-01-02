// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Edits of a dataset record before a training: which rows it has, and what its target is.
//! The caller decides; these functions write the record.
use std::collections::{BTreeMap, BTreeSet, HashSet};

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::bands::take_training_bands;
use crate::infer::detect_target_task;
use crate::public_dataset::{
    mark_unnamed, metadata_text, normalize_dataset, public_source_schema, unnamed_rows,
    DatasetResult, NUMBERED, PARENT, UNNAMED_TARGETS,
};

/// The partition of each sample. A dataset without partitions gives nothing.
pub fn partitions(record: &Value) -> impl Iterator<Item = &str> {
    let given = &record["dataset"]["partitions"];
    let values = given.as_array().or_else(|| given["values"].as_array());
    let values = values.into_iter().flatten();
    values.map(|value| value.as_str().unwrap_or_default())
}

/// Give the rows of the partition `from` to the partition `to`.
pub fn rename_partition(record: &mut Value, from: &str, to: &str) {
    let given = &mut record["dataset"]["partitions"];
    let values = match given.is_array() {
        true => given.as_array_mut(),
        false => given["values"].as_array_mut(),
    };
    for value in values.into_iter().flatten().filter(|value| *value == from) {
        *value = json!(to);
    }
    // The width of a text array holds its longest name.
    let width = partitions(record).map(|name| name.chars().count()).max();
    let given = &mut record["dataset"]["partitions"];
    if let (Some(dtype), Some(width)) = (given.get_mut("dtype"), width) {
        *dtype = json!(format!("<U{}", width.max(1)));
    }
}

/// Take the rows of a partition out of the record.
pub fn leave_out_partition(record: &mut Value, partition: &str) {
    let kept = partitions(record).map(|part| part != partition);
    let kept = kept.collect::<Vec<_>>();
    keep_rows(record, &kept);
}

/// Keep the indicated rows of a normalized record, including their rows in each source.
pub fn keep_rows(record: &mut Value, kept: &[bool]) {
    let ids = record["dataset"]["sample_ids"].as_array();
    let ids = ids.into_iter().flatten().filter_map(Value::as_str);
    let left = ids.zip(kept).filter(|(_, kept)| !**kept);
    let left = left
        .map(|(id, _)| id.to_owned())
        .collect::<HashSet<String>>();
    keep(
        record
            .get_mut(PARENT)
            .and_then(|parent| parent.get_mut("rows")),
        kept,
    );
    if let Some(numbers) = record.get_mut(NUMBERED).and_then(Value::as_array_mut) {
        numbers.retain(|name| name.as_str().is_none_or(|name| !left.contains(name)));
    }
    for key in ["origin_ids", "fold_ids", "copy_of"] {
        keep(record.get_mut(key), kept);
    }
    let raw = &mut record["dataset"];
    for key in ["sample_ids", "independent_unit_ids", "repetition_ids"] {
        keep(raw.get_mut(key), kept);
    }
    for key in ["y", "target_mask", "groups", "partitions"] {
        keep_array(raw.get_mut(key), kept);
    }
    let columns = raw.get_mut("metadata").and_then(Value::as_object_mut);
    for column in columns.into_iter().flat_map(|columns| columns.values_mut()) {
        keep(Some(column), kept);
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

/// Match a complete permutation of the numbers displayed for unnamed columns.
pub(crate) fn displayed_columns(names: &[String]) -> Option<Vec<usize>> {
    let (prefix, first) = match names.first()?.as_bytes().first()? {
        b'V' => ("V", 1),
        b'y' => ("y", 0),
        _ => ("", 0),
    };
    let places = names.iter().zip(0..).collect::<BTreeMap<_, _>>();
    (first..first + names.len())
        .map(|i| places.get(&format!("{prefix}{i}")).copied())
        .collect()
}

/// At least one table has no names. A reader can still show the column numbers.
/// A permutation on the training side needs the inverse of the lookup on the new side.
pub(crate) fn unnamed_columns(
    wanted: &[String],
    given: &[String],
    counted: bool,
    width: usize,
    notice: Option<String>,
) -> (Vec<usize>, Vec<String>) {
    if let Some(order) = displayed_columns(given) {
        return (order, vec![]);
    }
    let mut columns = (0..width).collect::<Vec<_>>();
    if let Some(order) = displayed_columns(wanted).filter(|order| counted && *order != columns) {
        for (number, place) in order.into_iter().enumerate() {
            columns[place] = number;
        }
        return (columns, vec![]);
    }
    (columns, notice.into_iter().collect())
}

/// The column of each training target in the new rows. An empty slice means nobody
/// named the columns. Only two named tables can select a subset by name.
///
/// # Errors
/// A training target is missing or the widths differ when reading by position.
pub fn target_columns(
    wanted: &[String],
    width: usize,
    given: &[String],
    count: usize,
    counted: bool,
    warnings: &mut Vec<String>,
) -> DatasetResult<Vec<usize>> {
    if !wanted.is_empty() && !given.is_empty() {
        let find = |name| {
            given.iter().position(|v| v == name).ok_or_else(|| {
                format!("the dataset has no target {name}. Given {given:?}, expected {wanted:?}")
            })
        };
        return wanted.iter().map(find).collect();
    }
    if width != count {
        return Err(format!(
            "The new targets have {count} columns, and the first ones have {width}"
        ));
    }
    let notice = match (width, wanted.is_empty(), given.is_empty()) {
        (2.., false, true) => Some(format!(
            "the training targets are {} and the new targets have no names: columns are read by position",
            wanted.join(", ")
        )),
        (2.., true, false) => Some(format!(
            "the training targets have no names and the new targets are {}: columns are read by position",
            given.join(", ")
        )),
        _ => None,
    };
    let (columns, told) = unnamed_columns(wanted, given, counted, width, notice);
    for warning in told {
        if !warnings.contains(&warning) {
            warnings.push(warning);
        }
    }
    Ok(columns)
}

/// The names supplied by the reader and the width of a normalized target table.
pub fn target_labels(data: &Value) -> (Vec<String>, usize) {
    let names = &data["target_names"];
    let width = names.as_array().map_or(0, Vec::len);
    let labels = if data[UNNAMED_TARGETS] == true {
        Vec::new()
    } else {
        Vec::deserialize(names).unwrap_or_default()
    };
    (labels, width)
}

/// Put the measured values and their mask in training order.
///
/// # Errors
/// A target required by the training is absent, or nothing says which column is the one of a target.
pub fn take_training_targets(
    data: &mut Value,
    trained: &Value,
    warnings: &mut Vec<String>,
) -> DatasetResult<()> {
    let (wanted, width) = target_labels(trained);
    let (given, count) = target_labels(data);
    let order = target_columns(
        &wanted,
        width,
        &given,
        count,
        data["counted_targets"] == true,
        warnings,
    )?;
    let vector = width <= 1 && trained["y"]["shape"][1].is_null();
    data["target_names"] = trained["target_names"].clone();
    if wanted.is_empty() && width > 0 {
        data[UNNAMED_TARGETS] = true.into();
    } else {
        data.as_object_mut().unwrap().remove(UNNAMED_TARGETS);
    }
    if order.iter().copied().eq(0..count) && vector == data["y"]["shape"][1].is_null() {
        return Ok(());
    }
    for key in ["y", "target_mask"] {
        let rows = data[key]["values"].as_array_mut().unwrap();
        for row in &mut *rows {
            *row = match &mut *row {
                Value::Array(cells) if vector => cells[order[0]].take(),
                Value::Array(cells) => order.iter().map(|&at| cells[at].take()).collect(),
                cell => json!([cell.take()]),
            };
        }
        let count = rows.len();
        data[key]["shape"] = if vector {
            json!([count])
        } else {
            json!([count, width])
        };
    }
    Ok(())
}

/// Add the rows of another record to `record`, in `partition`. They have the sources of `record`
/// and take its bands. A row without a group or a unit is one by itself, and a metadata column
/// that one side lacks is empty there. Rows that nobody named get the name of `label` before their
/// number, and `record` keeps the list of all these names. When a declared name is also a number of
/// `record`, the row of this number gets another one. Returns the names of the new rows, and the
/// new number of each row of `record` that has another one.
///
/// # Errors
/// When a name is in both records, and when the sources or the targets do not match.
pub fn append_rows(
    record: &mut Value,
    rows: &Value,
    partition: &str,
    label: &str,
    warnings: &mut Vec<String>,
) -> DatasetResult<(Vec<String>, BTreeMap<String, String>)> {
    let fail = |detail: String| Err(format!("`{label}`: {detail}"));
    let mut whole = normalize_dataset(record)?;
    let mut unnamed = unnamed_rows(&whole);
    let mut rows = normalize_dataset(rows).map_err(|error| format!("`{label}`: {error}"))?;
    let ids = |record: &Value| {
        let ids = record["dataset"]["sample_ids"].as_array().into_iter();
        let ids = ids.flatten().filter_map(Value::as_str);
        ids.map(String::from).collect::<Vec<_>>()
    };
    let mut known = ids(&whole);
    let mut names = ids(&rows);
    if rows[NUMBERED] == true {
        let named = other_numbers(&names, label, &known);
        // Origins that are not these numbers are samples that the user named.
        if rows["origin_ids"] == json!(names) {
            rows["origin_ids"] = json!(named);
        }
        rows["dataset"]["sample_ids"] = json!(named);
        names = named;
    }
    let numbers = unnamed_rows(&rows);
    let declared = names.iter().filter(|name| !numbers.contains(*name));
    let clash = declared.filter(|name| unnamed.contains(*name)).cloned();
    let clash = clash.collect::<Vec<_>>();
    let taken = [&known[..], &names].concat();
    let other = other_numbers(&clash, "dataset", &taken);
    let moved = clash.into_iter().zip(other).collect::<BTreeMap<_, _>>();
    if !moved.is_empty() {
        rename_rows(&mut whole, &moved);
        known = ids(&whole);
        unnamed = unnamed_rows(&whole);
    }
    unnamed.extend(numbers);
    let taken = known.iter().collect::<HashSet<_>>();
    if let Some(name) = names.iter().find(|name| taken.contains(name)) {
        return fail(format!("the row `{name}` is also in the dataset"));
    }
    let sources = whole["dataset"]["sources"].as_array().into_iter().flatten();
    let sources = sources.map(|source| source["name"].as_str().unwrap_or_default());
    let schemas = sources.map(|name| Ok((name.into(), public_source_schema(&whole, name)?)));
    let schemas = schemas.collect::<DatasetResult<Vec<(String, _)>>>()?;
    let version = [&whole, &rows].map(|record| record["schema_version"].as_u64());
    if version[0] < version[1] {
        whole["schema"] = rows["schema"].take();
        whole["schema_version"] = json!(version[1]);
    }
    for key in ["origin_ids", "fold_ids"] {
        extend(&mut whole[key], &mut rows[key]);
    }
    if !rows["copy_of"].is_null() {
        return fail("it has copies of rows".into());
    }
    if !whole["copy_of"].is_null() {
        extend(
            &mut whole["copy_of"],
            &mut json!(vec![Value::Null; names.len()]),
        );
    }

    if whole["dataset"]["task_type"] == "classification" && rows["dataset"]["task_type"].is_null() {
        rows["dataset"]["task_type"] = json!("classification");
        crate::dataset_rows::write_class_labels(&mut rows)?;
    }
    // A held-out measurement can come from a text column. Never number its labels
    // independently of the training rows.
    if matches!(
        whole["dataset"]["y"]["dtype"].as_str(),
        Some("float32" | "float64")
    ) && text(&rows["dataset"]["y"])
    {
        let target = UndeclaredTarget::read(&rows)?;
        if target
            .columns
            .iter()
            .flatten()
            .all(|cell| !is_observed(cell) || cell.0.is_finite())
        {
            target.write(&mut rows, "float64", |(value, _)| json!(value));
        }
    }
    let (data, more) = (&mut whole["dataset"], &mut rows["dataset"]);
    let sources = data["sources"].as_array_mut().ok_or("no source")?;
    let given = more["sources"].as_array_mut().ok_or("no source")?;
    let labels = |list: &[Value]| {
        list.iter()
            .map(|s| s["name"].as_str().unwrap_or_default().to_owned())
            .collect::<Vec<_>>()
    };
    let (first, second) = (labels(sources), labels(given));
    let numbered_sources = |names: &[String]| {
        names == [crate::dataset_rows::UNNAMED_SOURCE]
            || names
                .iter()
                .enumerate()
                .all(|(i, name)| *name == format!("source_{i}"))
    };
    let order: Option<Vec<_>> = first
        .iter()
        .map(|name| second.iter().position(|v| v == name))
        .collect();
    if first.len() != second.len()
        || order.is_none() && !numbered_sources(&first) && !numbered_sources(&second)
    {
        return fail(format!("The sources {second:?} do not match {first:?}"));
    }
    for (i, (own, (name, schema))) in sources.iter_mut().zip(schemas).enumerate() {
        let new = &mut given[order.as_ref().map_or(i, |order| order[i])];
        let told = take_training_bands(new, &schema, false);
        warnings.extend(told.map_err(|error| format!("`{label}`: {error}"))?);
        let form = |source: &Value| {
            let shape = source["array"]["shape"].as_array().cloned();
            let shape = shape.unwrap_or_default().into_iter().skip(1);
            let times = source["time_coordinates"].is_null();
            (
                source["representation_id"].clone(),
                shape.collect::<Vec<_>>(),
                times,
            )
        };
        if form(own) != form(new) {
            return fail(format!(
                "the source `{name}` has another shape than in the dataset"
            ));
        }
        own["sample_ids"] = json!(known.iter().chain(&names).collect::<Vec<_>>());
        extend_array(&mut own["presence_mask"], &mut new["presence_mask"])?;
        if own["offsets"].is_object() {
            let first = own["array"]["shape"][0].as_u64().unwrap_or_default();
            let ends = new["offsets"]["values"].as_array().into_iter().flatten();
            let ends = ends.skip(1).filter_map(Value::as_u64);
            let ends = ends.map(|end| json!(first + end)).collect::<Vec<_>>();
            extend(&mut own["offsets"]["values"], &mut json!(ends));
            own["offsets"]["shape"] = json!([known.len() + names.len() + 1]);
            if !own["time_coordinates"].is_null() {
                extend_array(&mut own["time_coordinates"], &mut new["time_coordinates"])?;
            }
        }
        extend_array(&mut own["array"], &mut new["array"])?;
    }

    let data = &mut whole["dataset"];
    take_training_targets(more, data, warnings).map_err(|e| format!("`{label}`: {e}"))?;
    if text(&data["y"]) != text(&more["y"]) {
        return fail("its target differs from that of the dataset".into());
    }
    if !data["y"].is_null() {
        for key in ["y", "target_mask"] {
            extend_array(&mut data[key], &mut more[key])?;
        }
    }
    for key in ["groups", "independent_unit_ids", "repetition_ids"] {
        let labels = |values: &mut Value, names: &[String]| {
            let given = match values.is_object() {
                true => values["values"].take(),
                false => values.take(),
            };
            let given = given
                .as_array()
                .map(|labels| labels.iter().map(metadata_text));
            let own = names.iter().map(|name| Some(format!("sample {name}")));
            given.map_or_else(|| own.collect(), Iterator::collect::<Vec<_>>)
        };
        if data[key].is_null() && more[key].is_null() {
            continue;
        }
        let mut labelled = labels(&mut data[key], &known);
        labelled.extend(labels(&mut more[key], &names));
        data[key] = match key {
            "groups" => {
                json!({"dtype": "object", "shape": [labelled.len()], "values": labelled})
            }
            _ => json!(labelled),
        };
    }
    let mut placed =
        json!({"dtype": "<U7", "shape": [names.len()], "values": vec![partition; names.len()]});
    extend_array(&mut data["partitions"], &mut placed)?;
    let columns = [&*data, &*more].map(|data| data["metadata"].as_object().cloned());
    if columns.iter().any(Option::is_some) {
        let [own, new] = columns.map(Option::unwrap_or_default);
        let every = own
            .keys()
            .chain(new.keys().filter(|name| !own.contains_key(*name)));
        let column = |name: &String| {
            let cells = |columns: &Map<String, Value>, rows: usize| match columns.get(name) {
                Some(Value::Array(cells)) => cells.clone(),
                _ => vec![Value::Null; rows],
            };
            let mut cells_of_all = cells(&own, known.len());
            cells_of_all.extend(cells(&new, names.len()));
            (name.clone(), Value::Array(cells_of_all))
        };
        data["metadata"] = every.map(column).collect::<Map<_, _>>().into();
    }
    extend(&mut data["sample_ids"], &mut json!(names));
    mark_unnamed(&mut whole, &unnamed);
    whole.as_object_mut().unwrap().remove(PARENT);
    *record = whole;
    Ok((names, moved))
}

/// The numbers of rows that nobody named with `label` before them, so that none is in `taken`.
fn other_numbers(numbers: &[String], label: &str, taken: &[String]) -> Vec<String> {
    let taken = taken.iter().collect::<HashSet<_>>();
    let mut made = numbers.to_vec();
    loop {
        for number in &mut made {
            *number = format!("{label}:{number}");
        }
        if !made.iter().any(|number| taken.contains(number)) {
            return made;
        }
    }
}

/// Give other names to rows of the record, wherever it has them.
pub(crate) fn rename_rows(record: &mut Value, names: &BTreeMap<String, String>) {
    let rename = |cells: Option<&mut Value>| {
        for cell in cells.and_then(Value::as_array_mut).into_iter().flatten() {
            if let Some(name) = cell.as_str().and_then(|name| names.get(name)) {
                *cell = json!(name);
            }
        }
    };
    for key in ["origin_ids", "copy_of", NUMBERED] {
        rename(record.get_mut(key));
    }
    let data = &mut record["dataset"];
    for key in ["sample_ids", "repetition_ids"] {
        rename(data.get_mut(key));
    }
    let sources = data["sources"].as_array_mut().into_iter().flatten();
    sources.for_each(|source| rename(source.get_mut("sample_ids")));
}

fn extend(values: &mut Value, more: &mut Value) {
    if let (Some(values), Some(more)) = (values.as_array_mut(), more.as_array_mut()) {
        values.append(more);
    }
}

fn text(array: &Value) -> bool {
    let dtype = array["dtype"].as_str().unwrap_or_default();
    dtype == "object" || dtype.starts_with("<U")
}

/// Add the rows of an array to another one with the same other dimensions.
fn extend_array(array: &mut Value, more: &mut Value) -> DatasetResult<()> {
    if array["dtype"] != more["dtype"] {
        let dtype = match text(array) {
            true => "object",
            false => "float64",
        };
        array["dtype"] = json!(dtype);
    }
    let rows = [&*array, &*more].map(|array| array["shape"][0].as_u64());
    let [Some(own), Some(new)] = rows else {
        return Err("an array has no shape".into());
    };
    extend(&mut array["values"], &mut more["values"]);
    array["shape"][0] = json!(own + new);
    Ok(())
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
        let names = Vec::<String>::deserialize(&data["target_names"])
            .unwrap_or_else(|_| crate::public_dataset::default_targets(width));
        let partitions = partitions(record).map(|part| part == "train");
        let ids = data["sample_ids"].as_array().into_iter().flatten();
        Ok(Self {
            names,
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
            let dtype = match record["dataset"]["y"]["dtype"] == "float32" {
                true => "float32",
                false => "float64",
            };
            self.write(record, dtype, |(number, _)| json!(number));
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

/// A measured target may be a number or the text of one.
pub fn measured_value(value: &Value) -> Option<f64> {
    match value {
        Value::String(text) => text.trim().parse::<f64>().ok().filter(|n| n.is_finite()),
        _ => value.as_f64(),
    }
}

fn cell(value: &Value, observed: Option<&Value>) -> TargetCell {
    if observed == Some(&json!(false)) {
        return (f64::NAN, None);
    }
    let text = value
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    (measured_value(value).unwrap_or(f64::NAN), text)
}

/// Cut the measured target of a record into classes. The class of a value is the number of
/// points that are not above it. `points` rise, with one list for every column or one for each of
/// the targets `learned`, whose order can be another one than here. Without `learned`, the places
/// say which list is the one of a column.
///
/// # Errors
/// When the target of the dataset already has classes, or without a list of points.
pub fn cut_targets(
    record: &mut Value,
    points: &[Vec<f64>],
    learned: &[String],
    warnings: &mut Vec<String>,
) -> DatasetResult<()> {
    let data = &mut record["dataset"];
    if data["task_type"] == "classification" {
        return Err("the target of the dataset already has classes".into());
    }
    let every = points.first().ok_or("the cut of the target has no point")?;
    let (names, _) = target_labels(data);
    let counted = data["counted_targets"] == true;
    let Some(rows) = data["y"]["values"].as_array_mut() else {
        return Ok(());
    };
    let width = rows.first().and_then(Value::as_array).map_or(1, Vec::len);
    // A model can predict just one of the targets cut by the recipe.
    let cuts: Vec<_> = if learned.is_empty() && points.len() == 1 {
        (0..width).map(|at| (at, every)).collect()
    } else if !names.is_empty() && names.len() < learned.len() {
        let lists = target_columns(&names, width, learned, points.len(), false, warnings)?;
        lists
            .into_iter()
            .map(|at| &points[at])
            .enumerate()
            .collect()
    } else {
        let columns = target_columns(learned, points.len(), &names, width, counted, warnings)?;
        columns.into_iter().zip(points.iter().cycle()).collect()
    };
    for row in rows {
        let cells = match row {
            Value::Array(cells) => cells.as_mut_slice(),
            cell => std::slice::from_mut(cell),
        };
        for &(column, points) in &cuts {
            let cell = &mut cells[column];
            if let Some(value) = measured_value(cell) {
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
        let (data, _) = declared(y.clone(), "float32", false).unwrap();
        assert_eq!(data["y"]["dtype"], "float32");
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
        cut_targets(&mut one, &[vec![2.0, 3.0]], &[], &mut vec![]).unwrap();
        assert_eq!(one["dataset"]["y"]["values"], json!([0, 1, null, 2]));
        assert!(cut_targets(&mut one, &[vec![2.0]], &[], &mut vec![]).is_err());
        let mut two = record(json!([[1.0, 1.0], [2.0, 9.0]]), "float64");
        cut_targets(&mut two, &[vec![2.0], vec![1.0, 5.0]], &[], &mut vec![]).unwrap();
        assert_eq!(two["dataset"]["y"]["values"], json!([[0, 1], [1, 2]]));
    }

    #[test]
    fn the_cut_of_a_target_follows_its_name() {
        let names = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        let points = [vec![11.0], vec![189.0]];
        let learned = names(&["low", "high"]);
        let cut = |columns: &[&str], y: Value| {
            let mut table = record(y, "float64");
            table["dataset"]["target_names"] = json!(columns);
            cut_targets(&mut table, &points, &learned, &mut vec![]).unwrap();
            table["dataset"]["y"]["values"].clone()
        };
        assert_eq!(
            cut(&["low", "high"], json!([["12", 188.0]])),
            json!([[1, 0]])
        );
        assert_eq!(
            cut(&["high", "low"], json!([["188", 12.0]])),
            json!([[0, 1]])
        );
        assert_eq!(
            cut(&["high", "other", "low"], json!([[190.0, 5.5, 12.0]])),
            json!([[1, 5.5, 1]])
        );
        assert_eq!(cut(&["high"], json!([188.0])), json!([0]));
        let wanted = names(&["a", "y0"]);
        assert!(target_columns(&wanted, 2, &names(&["y0", "y1"]), 2, false, &mut vec![]).is_err());
        assert_eq!(
            target_columns(&wanted, 2, &names(&["y0", "a"]), 2, false, &mut vec![]).unwrap(),
            [1, 0]
        );
    }

    fn cohort(ids: &[&str], wavelengths: [f64; 2], x: Value, y: Value) -> Value {
        let rows = ids.len();
        json!({"schema": "nirs4all.dataset.v1", "schema_version": 1,
            "origin_ids": ids, "fold_ids": vec![Value::Null; rows],
            "dataset": {"schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "d",
                "sample_ids": ids, "y": y, "groups": null,
                "partitions": {"dtype": "<U5", "shape": [rows], "values": vec!["train"; rows]},
                "sources": [{"name": "nir", "sample_ids": ids, "representation_id": "signal_1d",
                    "axes": ["sample", "wavelength"], "feature_names": null,
                    "axis_units": {"wavelength": "nm"},
                    "axis_coordinates": {"wavelength": wavelengths},
                    "array": {"dtype": "float64", "shape": [rows, 2], "values": x}}]}})
    }

    #[test]
    fn only_a_positional_match_of_several_targets_warns() {
        let names = ["oil".into(), "ash".into()];
        let mut warnings = Vec::new();
        for counted in [false, true] {
            target_columns(&names, 2, &[], 2, counted, &mut warnings).unwrap();
        }
        assert_eq!(warnings, ["the training targets are oil, ash and the new targets have no names: columns are read by position"]);
        warnings.clear();
        target_columns(&[], 2, &names, 2, false, &mut warnings).unwrap();
        assert_eq!(warnings, ["the training targets have no names and the new targets are oil, ash: columns are read by position"]);
        warnings.clear();
        target_columns(&names[..1], 1, &[], 1, false, &mut warnings).unwrap();
        target_columns(&[], 1, &names[..1], 1, false, &mut warnings).unwrap();
        target_columns(&[], 2, &[], 2, false, &mut warnings).unwrap();
        assert!(warnings.is_empty());
    }

    #[test]
    fn target_column_rules() {
        type Case<'a> = (&'a [&'a str], &'a [&'a str], Option<&'a [usize]>);
        let cases: &[Case] = &[
            (&["a", "b"], &["a", "b"], Some(&[0, 1])),
            (&["a", "b"], &["b", "a"], Some(&[1, 0])),
            (&["a", "b"], &["b", "a", "c"], Some(&[1, 0])),
            (&["a", "b"], &["a"], None),
            (&["a", "b"], &["c", "d"], None),
            (&["protein"], &["moisture"], None),
            (&["y"], &["moisture"], None),
            (&["0", "1"], &["1", "2"], None),
            (&["y0", "y1"], &["y1", "other"], None),
            (&[], &["1", "0"], Some(&[1, 0])),
            (&[], &["y1", "y0"], Some(&[1, 0])),
            (&[], &["V2", "V1"], Some(&[1, 0])),
            (&[], &["01", "00"], Some(&[0, 1])),
            (&[], &["y1", "column_1"], Some(&[0, 1])),
            (&[], &["1", "column_1"], Some(&[0, 1])),
            (&[], &["2", "1"], Some(&[0, 1])),
            (&[], &["a", "b"], Some(&[0, 1])),
            (&[], &["1", "0", "2"], None),
            (&["1", "0"], &[], Some(&[0, 1])),
            (&["y1", "y0"], &[], Some(&[0, 1])),
            (&[], &[], Some(&[0, 1])),
        ];
        for &(train, new, expected) in cases {
            let names = |v: &[&str]| v.iter().map(|name| name.to_string()).collect::<Vec<_>>();
            let width = |v: &[&str]| if v.is_empty() { 2 } else { v.len() };
            let actual = target_columns(
                &names(train),
                width(train),
                &names(new),
                width(new),
                false,
                &mut vec![],
            );
            assert_eq!(actual.ok().as_deref(), expected, "{train:?}, {new:?}");
        }
        assert!(target_columns(&[], 2, &[], 1, false, &mut vec![]).is_err());
    }

    #[test]
    fn declared_and_unnamed_targets_stay_distinct_after_normalization() {
        let row = |id, names| {
            let y = json!({"dtype":"float64","shape":[1,2],"values":[[1.25,101.25]]});
            let mut r = cohort(&[id], [1000., 1100.], json!([[1., 2.]]), y);
            r["dataset"]["target_names"] = names;
            normalize_dataset(&r).unwrap()
        };
        let mut d = row("train", json!(["b", "a"]));
        append_rows(
            &mut d,
            &row("test", Value::Null),
            "test",
            "test_data",
            &mut vec![],
        )
        .unwrap();
        assert_eq!(d["dataset"]["y"]["values"][1], json!([1.25, 101.25]));
        // The names of this training are the numbers of its columns, in another order.
        let mut d = row("train", json!(["y1", "y0"]));
        let test = row("test", Value::Null);
        let mut warnings = vec![];
        append_rows(&mut d, &test, "test", "test_data", &mut warnings).unwrap();
        assert!(warnings[0].contains("y1, y0"));
        assert_eq!(d["dataset"]["y"]["values"][1], json!([1.25, 101.25]));
        append_rows(
            &mut d,
            &row("named", json!(["y0", "y1"])),
            "test",
            "test_data",
            &mut vec![],
        )
        .unwrap();
        assert_eq!(d["dataset"]["y"]["values"][2], json!([101.25, 1.25]));
    }

    #[test]
    fn declaration_test_targets_and_masks_follow_training_names() {
        let row = |id, names, mask| {
            let y = json!({"dtype":"float64","shape":[1,2],"values":[[1.25,101.25]]});
            let mut r = cohort(&[id], [1000., 1100.], json!([[1., 2.]]), y);
            r["dataset"]["target_names"] = names;
            r["dataset"]["target_mask"] = json!({"dtype":"bool","shape":[1,2],"values":[mask]});
            r
        };
        let mut d = row("train", json!(["a", "b"]), json!([true, true]));
        let test = row("test", json!(["b", "a"]), json!([false, true]));
        append_rows(&mut d, &test, "test", "test_data", &mut vec![]).unwrap();
        assert_eq!(d["dataset"]["y"]["values"][1], json!([101.25, 1.25]));
        assert_eq!(
            d["dataset"]["target_mask"]["values"][1],
            json!([true, false])
        );
        let other = row("other", json!(["b", "c"]), json!([true, true]));
        let error = append_rows(&mut d, &other, "test", "test_data", &mut vec![]).unwrap_err();
        assert!(error.contains("a") && error.contains("c"), "{error}");
    }

    #[test]
    fn declaration_join_keeps_each_sources_row_names() {
        let mut train = cohort(
            &["a", "b"],
            [1000., 1100.],
            json!([[2., 2.], [1., 1.]]),
            Value::Null,
        );
        train["dataset"]["sources"][0]["sample_ids"] = json!(["b", "a"]);
        let mut test = cohort(
            &["c", "d"],
            [1000., 1100.],
            json!([[4., 4.], [3., 3.]]),
            Value::Null,
        );
        test["dataset"]["sources"][0]["sample_ids"] = json!(["d", "c"]);
        append_rows(&mut train, &test, "test", "test_data", &mut vec![]).unwrap();
        let source = &train["dataset"]["sources"][0];
        let pairs = source["sample_ids"]
            .as_array()
            .unwrap()
            .iter()
            .zip(source["array"]["values"].as_array().unwrap());
        for (id, values) in pairs {
            let at = ["a", "b", "c", "d"]
                .iter()
                .position(|name| id == name)
                .unwrap();
            assert_eq!(values[0].as_f64().unwrap(), (at + 1) as f64, "{id}");
        }
    }

    #[test]
    fn declaration_join_checks_a_single_named_source() {
        let mut train = cohort(&["a"], [1000., 1100.], json!([[1., 1.]]), Value::Null);
        let mut test = cohort(&["b"], [1000., 1100.], json!([[2., 2.]]), Value::Null);
        test["dataset"]["sources"][0]["name"] = json!("mir");
        let err = append_rows(&mut train, &test, "test", "test_data", &mut vec![]).unwrap_err();
        assert!(err.contains("nir") && err.contains("mir"), "{err}");
    }

    #[test]
    fn score_rows_can_give_measured_targets_as_text() {
        let row = |name, dtype, y: Value| {
            let y = json!({"dtype": dtype, "shape": [1], "values": [y]});
            cohort(&[name], [1000.0, 1100.0], json!([[1.0, 2.0]]), y)
        };
        let mut data = row("train", "float64", json!(1.25));
        let more = row("held", "object", json!(" 2.75 "));
        append_rows(&mut data, &more, "train", "score", &mut vec![]).unwrap();
        assert_eq!(data["dataset"]["y"]["values"], json!([1.25, 2.75]));
        let word = row("other", "object", json!("wheat"));
        assert!(append_rows(&mut data, &word, "train", "score", &mut vec![]).is_err());
    }

    #[test]
    fn rows_of_another_record_take_the_bands_and_the_columns_of_the_dataset() {
        let y = json!({"dtype": "float64", "shape": [2], "values": [1.0, 2.0]});
        let x = json!([[1.0, 2.0], [3.0, 4.0]]);
        let mut data = cohort(&["a", "b"], [1000.0, 1100.0], x, y);
        data["dataset"]["metadata"] = json!({"site": ["x", "y"]});
        let y = json!({"dtype": "int64", "shape": [1], "values": [3]});
        let mut more = cohort(&["s0"], [1100.0, 1000.0], json!([[6.0, 5.0]]), y);
        more["dataset"]["groups"] = json!({"dtype": "<U1", "shape": [1], "values": ["g"]});
        let mut told = Vec::new();
        more["numbered_rows"] = json!(true);
        let (names, _) = append_rows(&mut data, &more, "train", "score", &mut told).unwrap();
        assert_eq!(names, ["score:s0"]);
        let found = &normalize_dataset(&data).unwrap()["dataset"];
        assert_eq!(found["sample_ids"], json!(["a", "b", "score:s0"]));
        let x = json!([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        assert_eq!(found["sources"][0]["array"]["values"], x);
        assert_eq!(found["y"]["values"], json!([1.0, 2.0, 3.0]));
        assert_eq!(
            found["groups"]["values"],
            json!(["sample a", "sample b", "g"])
        );
        assert_eq!(found["metadata"]["site"], json!(["x", "y", null]));
        assert_eq!(data["numbered_rows"], json!(["score:s0"]));
        // A user who writes `s0` names a sample, whatever this name looks like.
        more["numbered_rows"].take();
        let mut own = data.clone();
        assert_eq!(
            append_rows(&mut own, &more, "train", "score", &mut told)
                .unwrap()
                .0,
            ["s0"]
        );
        let error = append_rows(&mut own, &more, "train", "score", &mut told).unwrap_err();
        assert_eq!(error, "`score`: the row `s0` is also in the dataset");
        more["dataset"]["sample_ids"] = json!(["a"]);
        more["dataset"]["sources"][0]["sample_ids"] = json!(["a"]);
        let error = append_rows(&mut data, &more, "test", "winner", &mut told).unwrap_err();
        assert_eq!(error, "`winner`: the row `a` is also in the dataset");
    }

    #[test]
    fn a_declared_name_stays_and_a_number_makes_room_for_it() {
        let y =
            |rows: usize| json!({"dtype": "float64", "shape": [rows], "values": vec![1.0; rows]});
        let x = |rows: usize| json!(vec![[1.0, 2.0]; rows]);
        let of = |ids: &[&str]| cohort(ids, [1000.0, 1100.0], x(ids.len()), y(ids.len()));
        let mut told = Vec::new();
        let mut join =
            |data: &mut Value, more: &Value| append_rows(data, more, "train", "score", &mut told);
        // User names that look like row numbers are still names.
        for first in ["s0", "lot0"] {
            let error = join(&mut of(&[first, "b", "c"]), &of(&[first, "b"])).unwrap_err();
            assert_eq!(
                error,
                format!("`score`: the row `{first}` is also in the dataset")
            );
        }
        let mut unnamed = of(&["s0", "s1", "s2"]);
        unnamed["numbered_rows"] = json!(true);

        let mut data = unnamed.clone();
        let (names, moved) = join(&mut data, &of(&["s1", "a"])).unwrap();
        assert_eq!(names, ["s1", "a"]);
        assert_eq!(json!(moved), json!({"s1": "dataset:s1"}));
        let every = json!(["s0", "dataset:s1", "s2", "s1", "a"]);
        for ids in [&data["dataset"]["sample_ids"], &data["origin_ids"]] {
            assert_eq!(*ids, every);
        }
        assert_eq!(data["dataset"]["sources"][0]["sample_ids"], every);
        assert_eq!(data["numbered_rows"], json!(["dataset:s1", "s0", "s2"]));
        normalize_dataset(&data).unwrap();

        // The new rows make room too.
        let mut data = of(&["score:s1", "b"]);
        let (names, moved) = join(&mut data, &unnamed).unwrap();
        assert_eq!(
            names,
            ["score:score:s0", "score:score:s1", "score:score:s2"]
        );
        assert!(moved.is_empty());

        // Beside declared names, a number that both have is refused.
        let mut chosen = of(&["s1"]);
        chosen["numbered_rows"] = json!(["s1"]);
        let error = join(&mut unnamed, &chosen).unwrap_err();
        assert_eq!(error, "`score`: the row `s1` is also in the dataset");
    }

    /// The rows leave every field, also a source with other samples and series of other lengths.
    #[test]
    fn the_rows_of_a_partition_leave_the_record() {
        let mut data = json!({
            "origin_ids": ["a", "b", "c"], "fold_ids": [null, "f", null],
            "parent": {"dataset":"source", "rows":[2,1,0]}, "numbered_rows": ["b", "c"],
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
                "parent": {"dataset":"source", "rows":[2,0]}, "numbered_rows": ["c"],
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

    #[test]
    fn counted_and_bare_columns() {
        let schema = |names: &[String], counted| {
            json!({
                "name": "nir", "shape": [null, 3], "axes": ["sample", "feature"],
                "feature_names": (!names.is_empty()).then_some(names), "counted": counted
            })
        };
        let straight = [0, 1, 2];
        for labels in [["2", "0", "1"], ["y2", "y0", "y1"], ["V3", "V1", "V2"]] {
            let names = labels.map(str::to_owned);
            let other = ["a", "b", "c"].map(str::to_owned);
            for (trained, new, counted, order, band_warning, target_warning) in [
                (&names[..], &[][..], true, [2, 0, 1], false, false),
                (&names, &[], false, straight, true, true),
                (&[], &names, false, [1, 2, 0], false, false),
                (&other, &[], true, straight, true, true),
                (&other, &[], false, straight, true, true),
                (&[], &other, false, straight, true, true),
                (&[], &[], true, straight, false, false),
            ] {
                let (bands, told) =
                    crate::bands::training_columns(&schema(new, counted), &schema(trained, false))
                        .unwrap();
                assert_eq!(bands, order);
                assert_eq!(!told.is_empty(), band_warning);
                let mut told = vec![];
                assert_eq!(
                    target_columns(trained, 3, new, 3, counted, &mut told).unwrap(),
                    order
                );
                assert_eq!(!told.is_empty(), target_warning);
            }
        }
    }

    #[test]
    fn displayed_numbers_survive_selection_without_changing_identity() {
        use crate::public_dataset::dataset_identity_facts;
        let y = json!({"dtype":"float64","shape":[2,2],"values":[[1.,2.],[3.,4.]]});
        let mut record = cohort(&["a", "b"], [1000., 1100.], json!([[5., 6.], [7., 8.]]), y);
        let source = &mut record["dataset"]["sources"][0];
        source["axis_coordinates"] = json!({});
        source["axis_units"] = json!({});
        let bare = dataset_identity_facts(&record).unwrap();
        record["dataset"]["sources"][0]["counted"] = true.into();
        record["dataset"]["counted_targets"] = true.into();
        let mut record = normalize_dataset(&record).unwrap();
        assert_eq!(dataset_identity_facts(&record).unwrap(), bare);
        keep_rows(&mut record, &[false, true]);
        let raw = &normalize_dataset(&record).unwrap()["dataset"];
        assert_eq!(raw["sources"][0]["counted"], true);
        assert_eq!(raw["counted_targets"], true);
        assert_eq!(raw[UNNAMED_TARGETS], true);
    }
}
