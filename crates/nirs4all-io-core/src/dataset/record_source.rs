// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The sources of a written dataset.
use std::sync::Arc;

use dag_ml_data_core::{Codes, Matrix, NameList, Numbers, NONE};
use serde_json::Value;

use super::check::align;
use super::record_cells::{closed, distinct_strings, Blocks, Dtype};
use super::types::*;

const DENSE: &[&str] = &[
    "name",
    "sample_ids",
    "representation_id",
    "axes",
    "feature_names",
    "axis_units",
    "axis_coordinates",
    "array",
];
const RAGGED: &[&str] = &[
    "source_kind",
    "name",
    "sample_ids",
    "representation_id",
    "axes",
    "array",
    "offsets",
    "time_coordinates",
    "channel_names",
    "time_unit",
    "presence_mask",
];

/// A source with one line for each of its own rows.
pub(super) struct WrittenSource {
    pub source: Source,
    /// The row of the dataset, or the sample, of each line.
    pub rows: Codes,
    /// The name of each line among those of its sample.
    pub repetitions: Option<Codes>,
    present: Option<Vec<bool>>,
}

impl WrittenSource {
    /// Read a source. With `scans`, its rows are scans with a name in `repetition_ids`.
    pub(super) fn read(value: &Value, blocks: &Blocks, scans: bool) -> Result<Self> {
        if value["source_kind"] == "ragged_series" {
            return Self::ragged(value, blocks);
        }
        let optional = ["presence_mask", "counted", "repetition_ids"];
        let optional = &optional[..if scans { 3 } else { 2 }];
        closed(value, DENSE, optional)?;
        let name = value["name"]
            .as_str()
            .filter(|name| !name.trim().is_empty());
        let name = name.ok_or("Source name required")?;
        let is = value["representation_id"].as_str();
        let is = Representation::parse(is.ok_or("Representation required")?)?;
        if value["axes"].is_null() {
            return Err("Semantic axes differ from representation".into());
        }
        let wanted = [&["sample"][..], is.axes()].concat();
        if distinct_strings(&value["axes"])? != wanted {
            return Err(format!("{} requires axes {wanted:?}", is.text()));
        }
        let (shape, values) = dense_values(&value["array"], is, blocks)?;
        let size = || shape[1..].iter().product::<usize>();
        if shape.len() != wanted.len() || size() == 0 {
            return Err(format!("{} requires rank {} with non-empty axes and rgb_image requires exactly three channels", is.text(), wanted.len()));
        }
        let axes = is.axes().iter().zip(&shape[1..]);
        let mut axes = axes
            .map(|(name, size)| Axis::new(*name, *size))
            .collect::<Vec<_>>();
        describe_axes(&mut axes, value)?;
        let rows = blocks.labels(&value["sample_ids"], false)?;
        if rows.rows().len() != shape[0] {
            return Err("Source identity alignment mismatch".into());
        }
        let mask = value.get("presence_mask").filter(|mask| !mask.is_null());
        let mask = mask.map(|mask| {
            let mask = blocks.mask(mask, &shape[..1])?;
            mask.ok_or_else(|| "Invalid source presence mask".to_owned())
        });
        let repetitions = value.get("repetition_ids").filter(|names| !names.is_null());
        let repetitions = repetitions.map(|names| blocks.labels(names, false));
        Ok(Self {
            source: Source {
                features: names(&value["feature_names"])?,
                counted: value["counted"] == true,
                ..Source::new(name, is, values, axes)
            },
            rows,
            repetitions: repetitions.transpose()?,
            present: mask.transpose()?,
        })
    }

    fn ragged(value: &Value, blocks: &Blocks) -> Result<Self> {
        closed(value, RAGGED, &[])?;
        let name = value["name"]
            .as_str()
            .filter(|name| !name.trim().is_empty());
        let name = name.ok_or("Ragged source name required")?;
        let is = Representation::Series;
        let axes = value["axes"].as_array().map(Vec::as_slice);
        let axes = axes.unwrap_or_default().iter().map(Value::as_str);
        if value["representation_id"] != is.text()
            || !axes.eq(["sample", "time", "variable"].map(Some))
        {
            return Err("Invalid ragged representation or axes".into());
        }
        let rows = blocks.labels(&value["sample_ids"], false)?;
        let count = rows.rows().len();
        let (shape, dtype, points) = blocks.numbers(&value["array"])?;
        if shape.len() != 2 || shape[1] == 0 || !matches!(dtype, Dtype::Bool) && !dtype.is_numeric()
        {
            return Err("Ragged packed values require numeric matrix channels".into());
        }
        let (size, dtype, offsets) = blocks.numbers(&value["offsets"])?;
        let whole = Dtype::Whole(i64::MIN.into(), i64::MAX.into());
        let in_frame = value["offsets"].get("array").is_some();
        if size != [count + 1] || dtype != whole && !in_frame {
            return Err("Ragged offsets must be an int64 sample boundary vector".into());
        }
        let offset = |offset: &f64| {
            let whole = (0.0..=LARGEST_WHOLE).contains(offset) && offset.fract() == 0.0;
            whole.then_some(*offset as u64)
        };
        let offsets = offsets.unwrap_or_default();
        let offsets = offsets.iter().map(offset).collect::<Option<Arc<[u64]>>>();
        let present = blocks.mask(&value["presence_mask"], &[count])?;
        let present = present.ok_or("Invalid ragged presence mask")?;
        let times = &value["time_coordinates"];
        let times = (!times.is_null()).then(|| {
            let (size, dtype, times) = blocks.numbers(times)?;
            let wrong = || "Ragged time coordinates must match packed length".to_owned();
            let fits = size == shape[..1] && dtype.is_numeric();
            times.filter(|_| fits).ok_or_else(wrong)
        });
        let mut time = Axis::new("time", 0);
        time.unit = match &value["time_unit"] {
            Value::Null => None,
            Value::String(unit) => Some(unit.as_str().into()),
            _ => return Err("Invalid ragged time_unit".into()),
        };
        let series = Series {
            points: lines(points, shape[0]),
            offsets: offsets.ok_or("Invalid ragged offset")?,
            times: times.transpose()?,
        };
        let axes = [time, Axis::new("variable", shape[1])];
        Ok(Self {
            source: Source {
                features: names(&value["channel_names"])?,
                ..Source::new(name, is, Values::Series(series), axes)
            },
            rows,
            repetitions: None,
            present: Some(present),
        })
    }

    /// The source with a line for each row of the dataset, or none when it does not have the row.
    pub(super) fn aligned(self, rows: &NameList<SampleName>, strict: bool) -> Result<Source> {
        let names = (0..self.rows.rows().len()).filter_map(|row| self.rows.text(row));
        let places = align(&sample_names(names)?, rows, strict)?;
        let Some(present) = self.present.filter(|present| present.contains(&false)) else {
            return Ok(Source {
                places,
                ..self.source
            });
        };
        let line = |row: usize| places.place(row).filter(|line| present[*line]);
        let line = |row: usize| line(row).map_or(NONE, |line| line as u32);
        let places = Places::of((0..rows.len()).map(line).collect());
        Ok(Source {
            places,
            ..self.source
        })
    }

    /// The source with its own rows, where a row that it does not have has no line.
    pub(super) fn with_own_rows(self) -> (Source, Codes, Option<Codes>) {
        let mut source = self.source;
        if let Some(present) = self.present.filter(|present| present.contains(&false)) {
            let lines = (0..).zip(present);
            let lines = lines.map(|(line, present)| if present { line } else { NONE });
            source.places = Places::of(lines.collect());
        }
        (source, self.rows, self.repetitions)
    }
}

/// The lines of an array, or none when the host keeps them.
fn lines(numbers: Option<Numbers>, rows: usize) -> Parts {
    let block = numbers.and_then(|numbers| Matrix::from_numbers(numbers, rows));
    block.map_or_else(|| Parts::new([]), Parts::from)
}

/// The shape of an array, rows included, and its values as the representation holds them.
fn dense_values(
    array: &Value,
    is: Representation,
    blocks: &Blocks,
) -> Result<(Vec<usize>, Values)> {
    use Representation as Is;
    if matches!(is, Is::MixedTable | Is::SampleMetadata | Is::Text) {
        let (mut shape, dtype, columns) = blocks.table(array)?;
        if is == Is::Text {
            let in_frame = array.get("columns").is_some();
            if in_frame && shape[1] == 1 {
                shape.truncate(1);
            }
            if shape.len() != 1 || !in_frame && !matches!(dtype, Dtype::Text(_)) {
                return Err("Raw text requires a Unicode string vector".into());
            }
        }
        return Ok((shape, Values::Table(columns.into())));
    }
    if matches!(array["dtype"].as_str(), Some(dtype) if dtype == "object" || dtype.starts_with("<U"))
    {
        return Err("Numeric representation requires numeric dtype".into());
    }
    let (shape, _, numbers) = blocks.numbers(array)?;
    let parts = lines(numbers, shape[0]);
    Ok((shape, Values::Numbers(parts)))
}

/// Add the units and the coordinates to the axes.
fn describe_axes(axes: &mut [Axis], value: &Value) -> Result<()> {
    let units = value["axis_units"].as_object();
    for (name, unit) in units.ok_or("Axis units object required")? {
        let axis = axes.iter_mut().find(|axis| *axis.name == **name);
        let unit = match unit {
            Value::Null => Some(None),
            Value::String(unit) if !unit.trim().is_empty() => Some(Some(unit.as_str().into())),
            _ => None,
        };
        let (Some(axis), Some(unit)) = (axis, unit) else {
            return Err("Invalid axis unit".into());
        };
        axis.unit = unit;
    }
    let places = value["axis_coordinates"].as_object();
    for (name, places) in places.ok_or("Coordinates object required")? {
        let axis = axes.iter_mut().find(|axis| *axis.name == **name);
        let axis = axis.ok_or("Invalid coordinate axis")?;
        if !places.is_array() {
            return Err("Coordinates array required".into());
        }
        let wrong = |_| format!("Coordinate values/length mismatch on axis {name}");
        axis.places = Some(
            Blocks::default()
                .column(places, "coordinate")
                .map_err(wrong)?,
        );
    }
    Ok(())
}

/// The names of the features, when they have some.
fn names(value: &Value) -> Result<Option<Arc<[Name]>>> {
    if value.is_null() {
        return Ok(None);
    }
    let names = distinct_strings(value)?;
    Ok(Some(names.into_iter().map(Name::from).collect()))
}
