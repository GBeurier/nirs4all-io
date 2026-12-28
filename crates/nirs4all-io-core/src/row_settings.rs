// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! `repetition` and `aggregate` of a dataset: the scans of one sample, which the folds keep together,
//! and the rows that get one joined prediction. The column of one is also that of the other when a user
//! writes only one of them, for files, for arrays and for a dataset in memory.
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Map, Value};

use crate::dataset_rows::{DatasetRows, RowAggregate};
use crate::pyfmt::py_repr_str;
use crate::spec::enums::AggregateMethod;

/// A setting that a user wrote, or `false`, which also refuses the one that the other setting gives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Declared<T> {
    Refused,
    As(T),
}

impl<T> Declared<T> {
    pub fn given(&self) -> Option<&T> {
        match self {
            Self::Refused => None,
            Self::As(setting) => Some(setting),
        }
    }
}

impl<T: Serialize> Serialize for Declared<T> {
    fn serialize<S: Serializer>(&self, to: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Refused => to.serialize_bool(false),
            Self::As(setting) => setting.serialize(to),
        }
    }
}

impl<'de> Deserialize<'de> for Declared<String> {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        match Value::deserialize(from)? {
            Value::Bool(false) => Ok(Self::Refused),
            Value::String(column) => Ok(Self::As(column)),
            _ => Err(serde::de::Error::custom(
                "`repetition` is the metadata column that names the sample of each row, or false",
            )),
        }
    }
}

impl<'de> Deserialize<'de> for Declared<RowAggregate> {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        let fields = aggregate_fields(Value::deserialize(from)?);
        let Some(fields) = fields.map_err(serde::de::Error::custom)? else {
            return Ok(Self::Refused);
        };
        let how = RowAggregate::deserialize(Value::from(fields));
        how.map(Self::As).map_err(serde::de::Error::custom)
    }
}

/// The fields of an `aggregate`: a column, or an object with `column`, `method` and
/// `exclude_outliers`. None for `false`, which joins nothing.
///
/// # Errors
/// For the target in the place of a column, and for a method with another name.
pub fn aggregate_fields(aggregate: Value) -> Result<Option<Map<String, Value>>, String> {
    let mut fields = match aggregate {
        Value::Bool(false) => return Ok(None),
        Value::Object(fields) => fields,
        column => Map::from_iter([("column".to_string(), column)]),
    };
    fields.retain(|_, value| !value.is_null());
    match fields.get("column") {
        Some(Value::Bool(true)) => Err(TARGET.into()),
        Some(Value::String(column)) if column == "y" => Err(TARGET.into()),
        None | Some(Value::String(_)) => {
            if let Some(method) = fields.get("method") {
                AggregateMethod::coerce(method, "aggregate.method")
                    .map_err(|error| error.message)?;
            }
            Ok(Some(fields))
        }
        Some(_) => Err("`aggregate` is a metadata column, an object with `column`, `method` and `exclude_outliers`, or false".into()),
    }
}

/// Two samples can have the same target, so it does not say which rows are one sample.
const TARGET: &str = "`aggregate` joins the predictions of the rows of one sample, and the target does not name the samples: write the name of the metadata column that does";

impl DatasetRows {
    /// The metadata column that names the sample of each row: `repetition`, a `sample_id` that names
    /// specimens, or the column of `aggregate`. `false` refuses the last one only: rows with the same
    /// name are always scans of one sample.
    pub fn sample_column(&self) -> Option<&String> {
        if let Some(repetition) = &self.repetition {
            return repetition.given().or_else(|| self.specimen_column());
        }
        let how = self.aggregate.as_ref().and_then(Declared::given);
        let joined = how.map(|how| &how.column);
        self.specimen_column()
            .or(joined.filter(|column| !column.is_empty()))
    }

    /// What a user reads who wrote `repetition: false` beside names that several rows share.
    pub(crate) fn refused_repetition(&self) -> Option<String> {
        let refused = matches!(self.repetition, Some(Declared::Refused));
        let column = self.specimen_column().filter(|_| refused)?;
        Some(format!("`repetition` is false, but several rows have the same `{column}`: they are scans of one sample and stay in one part of each fold. If `{column}` does not name the samples, rename the column."))
    }

    /// Complete `repetition` and `aggregate`. A dataset whose `sample_id` names specimens keeps them
    /// together whatever `aggregate` is. The partitions have the name of each row.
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

/// `before` with the settings of `over`, field by field for `aggregate`. A method alone joins nothing
/// after a `false`.
///
/// # Errors
/// Those of [`aggregate_fields`].
pub fn declare_settings(
    before: &mut Map<String, Value>,
    over: Map<String, Value>,
) -> Result<(), String> {
    // A null declares nothing.
    for (key, value) in over.into_iter().filter(|(_, value)| !value.is_null()) {
        if key == "task_type" {
            let task = crate::dataset_rows::task_name(value.as_str().unwrap_or_default())?;
            before.insert(key, task.into());
            continue;
        }
        if key != "aggregate" {
            before.insert(key, value);
            continue;
        }
        let known = before.remove(&key);
        let value = match (known, aggregate_fields(value)?) {
            (_, None) => json!(false),
            (Some(Value::Object(mut known)), Some(fields)) => {
                known.extend(fields);
                known.into()
            }
            (Some(Value::Bool(false)), Some(fields)) if !fields.contains_key("column") => {
                json!(false)
            }
            (_, Some(fields)) => fields.into(),
        };
        before.insert(key, value);
    }
    Ok(())
}
