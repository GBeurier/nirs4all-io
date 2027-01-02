// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The series of a source, one row of the dataset after the other.
use std::ops::Range;
use std::sync::Arc;

use dag_ml_data_core::{Matrix, Numbers};

use super::source::{matrix_from, quoted};
use super::types::*;

/// The observations of one source, for the rows that it has.
#[derive(Clone, Debug)]
pub struct PackedSeries {
    /// One line of channels for each observation.
    pub values: Matrix,
    pub channels: Vec<Name>,
    /// Row `i` has the observations from `offsets[i]` to `offsets[i + 1]`.
    pub offsets: Vec<i64>,
    /// False for a row without a series.
    pub present: Vec<bool>,
    pub times: Option<Numbers>,
    pub unit: Option<Name>,
}

impl Source {
    /// Whether each row is a series with its own length.
    pub fn is_series(&self) -> bool {
        matches!(self.values, Values::Series(_))
    }

    /// The series of the rows, in their order. They are shared when they follow each other in one
    /// block, and copied once otherwise.
    ///
    /// # Errors
    /// For a source that is not a series, and for an observation without a value.
    pub fn series(&self) -> Result<PackedSeries> {
        let Values::Series(series) = &self.values else {
            return Err(format!("the source {} is not a series", quoted(&self.name)));
        };
        let mut offsets = vec![0];
        let mut count = 0;
        let mut runs = Vec::<Range<usize>>::new();
        for row in 0..self.rows() {
            if let Some(line) = self.line(row) {
                let own = series.observations(line);
                count += own.len();
                match runs.last_mut() {
                    Some(last) if last.end == own.start => last.end = own.end,
                    _ => runs.push(own),
                }
            }
            offsets.push(count as i64);
        }
        let shared = match &*runs {
            [run] => series.points.shared(run.clone()),
            _ => None,
        };
        let values = shared.unwrap_or_else(|| {
            let width = series.points.width();
            let mut cells = Vec::with_capacity(count * width);
            for run in &runs {
                series.points.copy(run.clone(), &mut cells);
            }
            matrix_from(cells, count, width)
        });
        if values.values().iter().any(|cell| cell.is_nan()) {
            return Err(format!(
                "the series of the source {} have an observation without a value",
                quoted(&self.name)
            ));
        }
        let times = series.times.as_ref().map(|times| match &*runs {
            [run] => times.slice(run.clone()),
            runs => {
                let own = runs.iter().map(|run| &times[run.clone()]);
                own.collect::<Vec<_>>().concat().into()
            }
        });
        let (time, variable) = (&self.axes[0], &self.axes[1]);
        let counted = || (0..variable.size).map(|at| format!("channel{at}").into());
        Ok(PackedSeries {
            values,
            channels: match &self.features {
                Some(names) => names.to_vec(),
                None => counted().collect(),
            },
            offsets,
            present: (0..self.rows())
                .map(|row| self.line(row).is_some())
                .collect(),
            times,
            unit: time.unit.as_ref().map(Arc::clone),
        })
    }
}

#[cfg(test)]
#[path = "series_tests.rs"]
mod tests;
