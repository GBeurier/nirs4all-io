// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The entry check of one source: its shape, its axes and the rows that it has.
use std::collections::HashSet;

use dag_ml_data_core::NONE;

use super::check::{distinct, first_blank};
use super::types::*;
use crate::dataset_item::check_infinite;

/// Check everything but the blocks of numbers, which the caller reads once.
pub(super) fn check_source(source: &Source, rows: usize) -> Result<()> {
    use Representation as Is;
    let is = source.representation;
    let axes = source.axes.iter().map(|axis| &*axis.name);
    if !axes.eq(is.axes().iter().copied()) {
        if is == Is::Series {
            return Err("Invalid ragged representation or axes".into());
        }
        let wanted = [&["sample"][..], is.axes()].concat();
        return Err(format!("{} requires axes {wanted:?}", is.text()));
    }
    match (&source.values, is) {
        (Values::Series(series), Is::Series) => check_series(series, source)?,
        // The same number of points for each row is a block of numbers.
        (Values::Series(_), _) | (Values::Table(_), Is::Series) => {
            return Err("Invalid ragged representation or axes".into())
        }
        (Values::Table(columns), Is::MixedTable | Is::SampleMetadata | Is::Text) => {
            check_shape(source)?;
            check_table(columns, source)?;
        }
        (Values::Numbers(_), Is::Text) => {
            return Err("Raw text requires a Unicode string vector".into())
        }
        (Values::Numbers(_), Is::MixedTable | Is::SampleMetadata) => {
            return Err(format!("{} requires columns with their types", is.text()))
        }
        (Values::Table(_), _) => {
            return Err("Numeric representation requires numeric dtype".into());
        }
        (Values::Numbers(parts), _) => {
            check_shape(source)?;
            check_widths(parts)?;
        }
    }
    check_places(source, rows)?;
    check_features(source)?;
    for axis in source.axes.iter() {
        check_axis(axis, source)?;
    }
    Ok(())
}

fn check_places(source: &Source, rows: usize) -> Result<()> {
    let lines = source.len();
    let known = match &source.places {
        Places::Same => true,
        Places::Range(places) => places.end as usize <= lines,
        Places::At(places) => {
            let known = |line: &u32| *line == NONE || (*line as usize) < lines;
            places.iter().all(known)
        }
    };
    if !known || source.rows() != rows {
        return Err("Source identity alignment mismatch".into());
    }
    Ok(())
}

fn check_shape(source: &Source) -> Result<()> {
    let sizes = source.axes.iter().map(|axis| axis.size);
    let colours = source.axes.last().map(|axis| axis.size);
    if sizes.clone().any(|size| size == 0)
        || (source.representation == Representation::RgbImage && colours != Some(3))
    {
        return Err(format!(
            "{} requires rank {} with non-empty axes and rgb_image requires exactly three channels",
            source.representation.text(),
            source.axes.len() + 1
        ));
    }
    if !source.is_empty() && sizes.product::<usize>() != source.width() {
        return Err("Array shape differs from values".into());
    }
    Ok(())
}

fn check_widths(parts: &Parts) -> Result<()> {
    let width = parts.width();
    if parts.blocks().iter().any(|block| block.width() != width) {
        return Err("Array shape differs from values".into());
    }
    Ok(())
}

fn check_table(columns: &[Column], source: &Source) -> Result<()> {
    if columns.iter().any(|cells| cells.len() != source.len()) {
        return Err("Array shape differs from values".into());
    }
    if source.representation == Representation::Text {
        let Some(Column::Text(texts)) = columns.first() else {
            return Err("Raw text requires a Unicode string vector".into());
        };
        let mut lines = (0..source.rows()).filter_map(|row| source.line(row));
        if lines.any(|line| texts.rows().get(line) == Some(&NONE)) {
            return Err(
                "Array scalar incompatible with dtype (finite fixed-size transport required)"
                    .into(),
            );
        }
        return Ok(());
    }
    for cells in columns {
        let numbers = match cells {
            Column::Numbers(cells, whole) => {
                check_numbers(cells.iter().map(|cell| (*cell, *whole)))
            }
            Column::Mixed(cells) => check_numbers(cells.iter().filter_map(|cell| match cell {
                Cell::Number(number, whole) => Some((*number, *whole)),
                _ => None,
            })),
            Column::Bools(_) | Column::Text(_) => Ok(()),
        };
        numbers?;
    }
    Ok(())
}

/// Check the numbers of a table, each with what its user wrote.
fn check_numbers(cells: impl Iterator<Item = (f64, Whole)> + Clone) -> Result<()> {
    check_infinite(cells.clone().filter(|(cell, _)| cell.is_infinite()).count())?;
    let mut cells = cells.filter(|(cell, _)| cell.fract() == 0.0);
    match cells.find(|(cell, _)| cell.abs() > LARGEST_WHOLE) {
        Some((_, true)) => Err("Integer precision exceeds portable JSON range".into()),
        Some((_, false)) => {
            Err("Object numeric integers must be exactly representable in JavaScript".into())
        }
        None => Ok(()),
    }
}

fn check_series(series: &Series, source: &Source) -> Result<()> {
    let channels = source.axes[1].size;
    let points = series.points.len();
    if channels == 0 || (points > 0 && series.points.width() != channels) {
        return Err("Ragged packed values require numeric matrix channels".into());
    }
    check_widths(&series.points)?;
    let offsets = &series.offsets;
    if offsets.first() != Some(&0)
        || offsets.last() != Some(&(points as u64))
        || offsets.windows(2).any(|pair| pair[1] < pair[0])
    {
        return Err("Ragged offsets must start at zero, increase and end at packed length".into());
    }
    let mut present = (0..source.rows()).filter_map(|row| source.line(row));
    if present.any(|line| line < series.len() && series.observations(line).is_empty()) {
        return Err(
            "Each present series needs at least one point between its packed point offsets".into(),
        );
    }
    let Some(times) = &series.times else {
        return Ok(());
    };
    if times.len() != points || times.iter().any(|time| !time.is_finite()) {
        return Err("Ragged time_coordinates must be finite and match packed length".into());
    }
    let increase = |line: usize| {
        let times = &times[series.observations(line)];
        times.windows(2).all(|pair| pair[1] > pair[0])
    };
    if !(0..series.len()).all(increase) {
        return Err("Ragged time_coordinates must strictly increase within each sample".into());
    }
    Ok(())
}

fn check_features(source: &Source) -> Result<()> {
    let Some(features) = &source.features else {
        return Ok(());
    };
    distinct(features.iter().map(|name| &**name))?;
    let columns = match (&source.values, &*source.axes) {
        (_, [_, variable]) if source.representation == Representation::Series => variable.size,
        (_, [columns]) => columns.size,
        _ => return Err("Feature names mismatch".into()),
    };
    if features.len() != columns {
        return Err(match source.values {
            Values::Series(_) => "Ragged channel_names mismatch".into(),
            _ => "Feature names mismatch".into(),
        });
    }
    Ok(())
}

fn check_axis(axis: &Axis, source: &Source) -> Result<()> {
    let ragged = matches!(source.values, Values::Series(_));
    if axis
        .unit
        .as_ref()
        .is_some_and(|unit| unit.trim().is_empty())
    {
        return Err(match ragged {
            true => "Invalid ragged time_unit".into(),
            false => "Invalid axis unit".into(),
        });
    }
    let Some(places) = &axis.places else {
        return Ok(());
    };
    if ragged {
        return Err("Invalid coordinate axis".into());
    }
    let name = &axis.name;
    let wrong = || Err(format!("Coordinate values/length mismatch on axis {name}"));
    let keys = match places {
        Column::Numbers(cells, _) => {
            let large = |cell: &f64| cell.fract() == 0.0 && cell.abs() > LARGEST_WHOLE;
            if cells.iter().any(large) {
                return Err("Axis coordinates must be exactly representable in JavaScript".into());
            }
            if cells.iter().any(|cell| !cell.is_finite()) {
                return wrong();
            }
            // Minus zero is zero.
            let keys = cells.iter().map(|cell| (cell + 0.0).to_bits());
            keys.collect::<Vec<_>>()
        }
        Column::Text(cells) => {
            if cells.rows().contains(&NONE) || first_blank(cells).is_some() {
                return wrong();
            }
            cells.rows().iter().map(|code| u64::from(*code)).collect()
        }
        Column::Bools(_) | Column::Mixed(_) => {
            return Err("Coordinates cannot mix numeric and string labels".into())
        }
    };
    if keys.len() != axis.size {
        return wrong();
    }
    let mut seen = HashSet::new();
    if let Some(twice) = keys.iter().position(|key| !seen.insert(key)) {
        return Err(format!(
            "two columns are at {} on the axis `{name}`: give each one its own position",
            places.cell(twice).json()
        ));
    }
    let bands = source.representation == Representation::Cube && **name == *"band";
    if ["time", "wavelength"].contains(&&**name) || bands {
        let Some(numbers) = places.numbers() else {
            return Err("Coordinates on time/wavelength axes must be numeric".into());
        };
        let up = numbers.windows(2).all(|pair| pair[1] > pair[0]);
        if !up && !numbers.windows(2).all(|pair| pair[1] < pair[0]) {
            return Err(format!(
                "Coordinates must be strictly monotonic on axis {name}"
            ));
        }
    }
    Ok(())
}
