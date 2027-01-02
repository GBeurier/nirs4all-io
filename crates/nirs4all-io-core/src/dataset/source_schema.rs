// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What a model keeps of a source: everything but its rows. New rows must have the same.
use std::sync::Arc;

use dag_ml_data_core::Matrix;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::source::values_of;
use super::types::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(into = "Written", try_from = "Written")]
pub struct SourceSchema {
    pub name: Name,
    pub representation: Representation,
    /// Without `sample`.
    pub axes: Arc<[Axis]>,
    pub features: Option<Arc<[Name]>>,
    /// The features are known by their numbers only.
    pub counted: bool,
    /// Some columns hold something else than numbers.
    pub words: bool,
}

impl Source {
    pub fn schema(&self) -> SourceSchema {
        SourceSchema {
            name: Arc::clone(&self.name),
            representation: self.representation,
            axes: Arc::clone(&self.axes),
            features: self.features.clone(),
            counted: self.counted,
            words: self.has_words(),
        }
    }
}

/// Whether both have the same coordinates. `1000` and `1000.0` are one.
fn same_places(one: Option<&Column>, other: Option<&Column>) -> bool {
    match (one, other) {
        (Some(Column::Numbers(one, _)), Some(Column::Numbers(other, _))) => one[..] == other[..],
        (one, other) => one == other,
    }
}

impl SourceSchema {
    /// Whether a model trained on this source can read `given`: the same form, axes, units,
    /// coordinates and columns, under any name.
    pub fn accepts(&self, given: &Self) -> bool {
        let same = |(one, other): (&Axis, &Axis)| {
            (&one.name, one.size, &one.unit) == (&other.name, other.size, &other.unit)
                && same_places(one.places.as_ref(), other.places.as_ref())
        };
        self.representation == given.representation
            && self.axes.len() == given.axes.len()
            && self.axes.iter().zip(given.axes.iter()).all(same)
            && self.features == given.features
            && (self.words || !given.words)
    }

    /// Check that the labels of the columns of `given` are those of this training. A label that
    /// one side does not have is not compared.
    ///
    /// # Errors
    /// When the names, the units or the coordinates differ.
    pub fn check_labels(&self, given: &Self) -> Result<()> {
        let names = match (&self.features, &given.features) {
            (Some(one), Some(other)) => one == other,
            _ => true,
        };
        let units = |of: &Self| {
            let units = of.axes.iter();
            let units = units.filter_map(|axis| Some((axis.name.clone(), axis.unit.clone()?)));
            units.collect::<Vec<_>>()
        };
        let (one, other) = (units(self), units(given));
        let units = one.is_empty() || other.is_empty() || one == other;
        let places = |of: &Self| of.axes.iter().any(|axis| axis.places.is_some());
        let same = |(one, other): (&Axis, &Axis)| {
            let (here, there) = (one.places.as_ref(), other.places.as_ref());
            same_places(here, there) && (here.is_none() || one.name == other.name)
        };
        let coordinates =
            !places(self) || !places(given) || self.axes.iter().zip(given.axes.iter()).all(same);
        for (same, what) in [
            (names, "names of the columns"),
            (units, "units"),
            (coordinates, "coordinates"),
        ] {
            if !same {
                return Err(format!(
                    "the {what} of the source `{}` differ from those of the training",
                    given.name
                ));
            }
        }
        Ok(())
    }

    /// The number of columns of its matrix, or none for series.
    pub fn columns(&self) -> Option<usize> {
        let sizes = self.axes.iter().map(|axis| axis.size);
        (self.representation != Representation::Series).then(|| sizes.product())
    }

    /// The same source without the names, the units and the coordinates of its columns.
    pub fn without_labels(&self) -> Self {
        let bare = |axis: &Axis| Axis::new(Arc::clone(&axis.name), axis.size);
        Self {
            axes: self.axes.iter().map(bare).collect(),
            features: None,
            ..self.clone()
        }
    }

    /// The source that has these numbers, one line for each row.
    ///
    /// # Errors
    /// When it is a series, a table with words, or has another number of columns.
    pub fn source(&self, numbers: Matrix) -> Result<Source> {
        let width = self.columns().filter(|_| !self.words);
        if width.is_none_or(|width| numbers.width() != width && !numbers.is_empty()) {
            return Err(format!(
                "the source `{}` cannot hold a matrix of {} columns",
                self.name,
                numbers.width()
            ));
        }
        Ok(Source {
            name: Arc::clone(&self.name),
            representation: self.representation,
            values: values_of(self.representation, numbers),
            places: Places::Same,
            axes: Arc::clone(&self.axes),
            features: self.features.clone(),
            counted: self.counted,
            signal: None,
        })
    }

    /// This source with zeros for `rows` rows, in place of one that no step reads. None for series
    /// and for tables with words.
    pub fn zeros(&self, rows: usize) -> Option<Source> {
        let width = self.columns()?;
        let line = Matrix::new(vec![0.0; width], 1)?;
        let mut source = self.source(line).ok()?;
        source.places = Places::At(vec![0; rows].into());
        Some(source)
    }
}

/// Check that new sources are those that `saved` describes, by their names.
///
/// # Errors
/// When a name is missing, or when [`SourceSchema::accepts`] refuses a source.
pub fn compatible_schemas(current: &[SourceSchema], saved: &[SourceSchema]) -> Result<()> {
    if current.len() != saved.len() {
        return Err("Source schema names differ".into());
    }
    for given in current {
        let mut known = saved.iter();
        let trained = known.find(|trained| trained.name == given.name);
        if !trained.ok_or("Source schema names differ")?.accepts(given) {
            return Err(format!(
                "Source {} schema differs (shape, dtype, axes, units, coordinates or columns)",
                given.name
            ));
        }
    }
    Ok(())
}

/// The JSON form. Its first axis is `sample`, without a size.
#[derive(Serialize, Deserialize)]
struct Written {
    name: String,
    #[serde(default = "numeric_table")]
    representation_id: String,
    axes: Vec<String>,
    shape: Vec<Option<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dtype: Option<String>,
    #[serde(default)]
    feature_names: Option<Vec<String>>,
    #[serde(default)]
    counted: Option<bool>,
    #[serde(default)]
    axis_units: Option<IndexMap<String, Option<String>>>,
    #[serde(default)]
    axis_coordinates: Option<IndexMap<String, Option<Vec<Value>>>>,
}

fn numeric_table() -> String {
    Representation::NumericTable.text().into()
}

impl From<SourceSchema> for Written {
    fn from(schema: SourceSchema) -> Self {
        let axes = || schema.axes.iter();
        let names = axes().map(|axis| axis.name.to_string());
        let series = schema.representation == Representation::Series;
        // Each series has its own number of observations.
        let size = |(at, axis): (usize, &Axis)| (!series || at > 0).then_some(axis.size);
        let units = axes().filter_map(|axis| Some((axis.name.to_string(), axis.unit.as_ref()?)));
        let units = units.map(|(axis, unit)| (axis, Some(unit.to_string())));
        let places = axes().filter_map(|axis| Some((axis.name.to_string(), axis.places.as_ref()?)));
        let places = places.map(|(axis, places)| {
            let places = places.cells().map(|cell| cell.json());
            (axis, Some(places.collect()))
        });
        let features = schema.features.as_ref();
        let dtype = if schema.words { "object" } else { "float64" };
        Self {
            representation_id: schema.representation.text().into(),
            axes: ["sample".to_string()].into_iter().chain(names).collect(),
            shape: [None]
                .into_iter()
                .chain(axes().enumerate().map(size))
                .collect(),
            dtype: Some(dtype.into()),
            feature_names: features
                .map(|names| names.iter().map(|name| name.to_string()).collect()),
            counted: Some(schema.counted),
            axis_units: Some(units.collect()),
            axis_coordinates: Some(places.collect()),
            name: schema.name.to_string(),
        }
    }
}

impl TryFrom<Written> for SourceSchema {
    type Error = String;

    fn try_from(written: Written) -> Result<Self> {
        let units = written.axis_units.unwrap_or_default();
        let coordinates = written.axis_coordinates.unwrap_or_default();
        // The last size is the one of the last axis, also when a size is missing.
        let (shape, count) = (&written.shape, written.axes.len());
        let size = |axis: usize| *shape.get((shape.len() + axis).checked_sub(count)?)?;
        let names = written.axes.iter().enumerate().skip(1);
        let axes = names.map(|(at, name)| {
            let places = coordinates.get(name).and_then(Option::as_ref);
            Ok(Axis {
                unit: units.get(name).cloned().flatten().map(Name::from),
                places: places.map(|places| coordinate_column(places)).transpose()?,
                ..Axis::new(&**name, size(at).unwrap_or(0))
            })
        });
        let features = written.feature_names;
        Ok(Self {
            axes: axes.collect::<Result<Vec<_>>>()?.into(),
            name: written.name.into(),
            representation: Representation::parse(&written.representation_id)?,
            features: features.map(|names| names.into_iter().map(Name::from).collect()),
            counted: written.counted.unwrap_or(false),
            words: written.dtype.is_some_and(|dtype| dtype == "object"),
        })
    }
}

fn coordinate_column(places: &[Value]) -> Result<Column> {
    if let Some(numbers) = places.iter().map(Value::as_f64).collect::<Option<Vec<_>>>() {
        let whole = places.iter().all(|place| !place.is_f64());
        return Ok(Column::Numbers(numbers.into(), whole));
    }
    let texts = places.iter().map(Value::as_str);
    let texts = texts.collect::<Option<Vec<_>>>();
    let texts = texts.ok_or("Coordinates cannot mix numeric and string labels")?;
    Ok(Column::of_texts(texts.into_iter().map(Some)))
}

#[cfg(test)]
#[path = "source_schema_tests.rs"]
mod tests;
