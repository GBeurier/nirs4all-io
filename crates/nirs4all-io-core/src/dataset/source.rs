// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The numbers of some rows of a source. This is the only place where the rows of a fold are copied.
use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use dag_ml_data_core::{Codes, Matrix, NameList, Numbers, NONE};
use indexmap::IndexMap;

use super::check::CheckedDataset;
use super::types::*;

/// A name between quotes, as JSON writes it.
pub(super) fn quoted(name: &str) -> String {
    serde_json::Value::from(name).to_string()
}

/// Cells row after row. Without a row, the matrix still has its width.
pub(super) fn matrix_from(cells: Vec<f64>, rows: usize, width: usize) -> Matrix {
    assert_eq!(
        cells.len(),
        rows * width,
        "each row has one cell in each column"
    );
    let made = match rows {
        0 => Matrix::new(vec![0.0; width], 1).map(|one| one.slice(0..0)),
        _ => Matrix::new(cells, rows),
    };
    made.expect("the rows have one width")
}

/// The cells at these lines, and no value for [`NONE`].
pub(super) fn cells_at(cells: &Column, lines: &[u32]) -> Column {
    let places = lines
        .iter()
        .map(|line| (*line != NONE).then_some(*line as usize));
    match cells {
        Column::Numbers(cells, whole) => {
            let cells = places.map(|place| place.map_or(f64::NAN, |place| cells[place]));
            Column::Numbers(cells.collect::<Vec<_>>().into(), *whole)
        }
        Column::Bools(cells) => {
            let cells = places.map(|place| place.map_or(NO_BOOL, |place| cells[place]));
            Column::Bools(cells.collect())
        }
        Column::Text(cells) => {
            let codes = places.map(|place| place.map_or(NONE, |place| cells.rows()[place]));
            let codes = Codes::new(cells.words().iter().cloned(), codes.collect::<Vec<_>>());
            Column::Text(codes.expect("the words are those of a column"))
        }
        Column::Mixed(cells) => {
            let cells = places.map(|place| place.map_or(Cell::None, |place| cells[place].clone()));
            Column::Mixed(cells.collect())
        }
    }
}

/// Whether a column of a table holds numbers and empty cells only.
fn has_only_numbers(cells: &Column) -> bool {
    match cells {
        Column::Numbers(..) => true,
        Column::Mixed(cells) => {
            let mut cells = cells.iter();
            cells.all(|cell| matches!(cell, Cell::Number(..) | Cell::None))
        }
        Column::Bools(_) | Column::Text(_) => false,
    }
}

/// The number of a cell of a table. A text and a truth value are 0, and [`Joined::words`] has them.
fn number(cells: &Column, line: usize) -> f64 {
    match cells {
        Column::Numbers(cells, _) => cells[line],
        cells => match cells.cell(line) {
            Cell::Number(number, _) => number,
            Cell::None => f64::NAN,
            Cell::Bool(_) | Cell::Text(_) => 0.0,
        },
    }
}

/// The lines that follow each other, or none for rows without a line.
fn span(run: &[u32]) -> Option<Range<usize>> {
    let first = run[0] as usize;
    (run[0] != NONE).then(|| first..first + run.len())
}

impl Parts {
    /// These lines without a copy, when one block has all of them.
    pub(super) fn shared(&self, lines: Range<usize>) -> Option<Matrix> {
        let mut start = 0;
        for block in self.blocks() {
            let end = start + block.len();
            if start <= lines.start && lines.end <= end {
                return Some(block.slice(lines.start - start..lines.end - start));
            }
            start = end;
        }
        None
    }

    /// Add the cells of these lines to `cells`.
    pub(super) fn copy(&self, lines: Range<usize>, cells: &mut Vec<f64>) {
        let mut start = 0;
        for block in self.blocks() {
            let from = lines.start.max(start) - start;
            let to = lines.end.saturating_sub(start).min(block.len());
            if from < to {
                cells.extend_from_slice(&block.values()[from * block.width()..to * block.width()]);
            }
            start += block.len();
        }
    }
}

impl Axis {
    /// The unit and the coordinates, when both are known and the coordinates are numbers.
    pub fn positions(&self) -> Option<(&Name, &Numbers)> {
        Some((self.unit.as_ref()?, self.places.as_ref()?.numbers()?))
    }
}

impl Source {
    /// The values of these rows, one line for each. They are shared when they follow each other in
    /// one block, and copied once otherwise. The line of an absent row is 0: [`Source::incomplete`]
    /// tells whether there is one.
    ///
    /// # Errors
    /// As [`Source::columns`].
    pub fn matrix(&self, rows: &[u32]) -> Result<Matrix> {
        let Values::Numbers(parts) = &self.values else {
            return side_by_side(&[self], false, rows);
        };
        let width = self.columns()?;
        let lines = self.lines(rows);
        let runs = || {
            lines.chunk_by(|line, next| match *line {
                NONE => *next == NONE,
                line => *next == line + 1,
            })
        };
        if let (Some(run), None) = (runs().next(), runs().nth(1)) {
            if let Some(shared) = span(run).and_then(|lines| parts.shared(lines)) {
                return Ok(shared);
            }
        }
        let mut cells = Vec::with_capacity(rows.len() * width);
        for run in runs() {
            match span(run) {
                Some(lines) => parts.copy(lines, &mut cells),
                None => cells.resize(cells.len() + run.len() * width, 0.0),
            }
        }
        Ok(matrix_from(cells, rows.len(), width))
    }

    /// The line of each of these rows, or [`NONE`].
    fn lines(&self, rows: &[u32]) -> Vec<u32> {
        let count = self.rows();
        let known = rows.iter().all(|row| (*row as usize) < count);
        assert!(known, "a row is after the last one of the source");
        match &self.places {
            Places::Same => rows.to_vec(),
            Places::Range(lines) => rows.iter().map(|row| lines.start + row).collect(),
            Places::At(lines) => rows.iter().map(|row| lines[*row as usize]).collect(),
        }
    }

    /// Add the `width` cells of a line.
    fn push_line(&self, line: u32, width: usize, cells: &mut Vec<f64>) {
        match &self.values {
            _ if line == NONE => cells.resize(cells.len() + width, 0.0),
            Values::Numbers(parts) => cells.extend_from_slice(parts.line(line as usize)),
            Values::Table(columns) => {
                cells.extend(columns.iter().map(|column| number(column, line as usize)));
            }
            Values::Series(_) => unreachable!("a series has no matrix"),
        }
    }

    /// The number of columns of its matrix. The cells of an image come in one row, where the last
    /// axis changes first.
    ///
    /// # Errors
    /// For series of different lengths, which have no matrix.
    pub fn columns(&self) -> Result<usize> {
        match &self.values {
            Values::Numbers(_) => Ok(self.axes.iter().map(|axis| axis.size).product()),
            Values::Table(columns) => Ok(columns.len()),
            Values::Series(_) => Err(format!(
                "the source {} has series of different lengths; name the source to read with `source_id`, or use a multimodal pipeline",
                quoted(&self.name)
            )),
        }
    }

    /// The names of these columns: those of the user, or `x0`, `x1` and so on.
    ///
    /// # Errors
    /// As [`Source::columns`].
    pub fn column_names(&self) -> Result<Vec<Name>> {
        let width = self.columns()?;
        Ok(match &self.features {
            Some(names) if names.len() == width => names.to_vec(),
            _ => (0..width).map(|at| format!("x{at}").into()).collect(),
        })
    }

    /// Whether some columns hold something else than numbers.
    pub fn has_words(&self) -> bool {
        match &self.values {
            Values::Table(columns) => !columns.iter().all(has_only_numbers),
            Values::Numbers(_) | Values::Series(_) => false,
        }
    }

    /// The rows of the dataset that the source does not have.
    pub fn absent_rows(&self) -> Vec<u32> {
        let Places::At(lines) = &self.places else {
            return Vec::new();
        };
        let absent = (0..).zip(lines.iter()).filter(|(_, line)| **line == NONE);
        absent.map(|(row, _)| row).collect()
    }

    /// Why a source without some rows cannot give a matrix, or none when it has them all. `names`
    /// are those of the rows.
    pub fn incomplete(&self, names: &NameList<SampleName>) -> Option<String> {
        let absent = self.absent_rows();
        let shown = absent
            .iter()
            .take(10)
            .map(|row| names[*row as usize].as_str());
        let shown = shown.collect::<Vec<_>>().join(", ");
        (!absent.is_empty()).then(|| {
            format!(
                "the source {} has no row for {} sample(s): {shown}; leave these samples or this source out, or write `missing_source_policy: zero_with_indicator` in the merge of the sources",
                quoted(&self.name),
                absent.len()
            )
        })
    }

    /// This source with other numbers, under the same columns: one line for each row of the
    /// dataset, or for each row that the source has. An absent row stays absent.
    ///
    /// # Errors
    /// When the numbers have other rows or columns than the source, and as [`Source::columns`].
    pub fn with_numbers(&self, numbers: Matrix) -> Result<Self> {
        let width = self.columns()?;
        if numbers.width() != width && !numbers.is_empty() {
            return Err(format!(
                "the source `{}` has {width} columns, and its new numbers have {}",
                self.name,
                numbers.width()
            ));
        }
        Ok(Self {
            places: self.places_in(numbers.len())?,
            values: values_of(self.representation, numbers),
            ..self.clone()
        })
    }

    /// A table of numbers in place of this source, with the lines of [`Source::with_numbers`].
    ///
    /// # Errors
    /// When the numbers have other rows than the source, or other columns than `names`.
    pub fn as_table(&self, names: Vec<Name>, numbers: Matrix) -> Result<Self> {
        if numbers.width() != names.len() && !numbers.is_empty() {
            return Err(format!(
                "the table of the source `{}` has {} columns and {} names",
                self.name,
                numbers.width(),
                names.len()
            ));
        }
        let axes = [Axis::new("feature", names.len())];
        let places = self.places_in(numbers.len())?;
        let is = Representation::NumericTable;
        Ok(Self {
            places,
            features: Some(names.into()),
            ..Self::new(Arc::clone(&self.name), is, values_of(is, numbers), axes)
        })
    }

    /// The places of the rows in `lines` new lines.
    fn places_in(&self, lines: usize) -> Result<Places> {
        let (rows, absent) = (self.rows(), self.absent_rows().len());
        if lines != rows && lines != rows - absent {
            return Err(format!(
                "the source `{}` has {} rows, and {lines} are given",
                self.name,
                rows - absent
            ));
        }
        if absent == 0 {
            return Ok(Places::Same);
        }
        let mut next = 0;
        let place = |row: usize| {
            self.line(row)?;
            next += 1;
            Some(if lines == rows { row as u32 } else { next - 1 })
        };
        let places = (0..rows).map(place);
        let places = places.map(|place| place.unwrap_or(NONE));
        Ok(Places::of(places.collect()))
    }
}

/// How a source of this kind holds a matrix.
pub(super) fn values_of(is: Representation, numbers: Matrix) -> Values {
    if !matches!(
        is,
        Representation::MixedTable | Representation::SampleMetadata
    ) {
        return Values::Numbers(numbers.into());
    }
    let column = |at: usize| numbers.iter().map(|line| line[at]).collect::<Vec<_>>();
    let columns = (0..numbers.width()).map(|at| Column::of_numbers(column(at)));
    Values::Table(columns.collect())
}

/// The values of these rows in several sources side by side. With `presence`, each source ends with
/// one column, which is 1 for the rows that it has and 0 for the others. The cells of an absent row
/// are 0: without `presence`, ask [`Source::incomplete`] first.
///
/// # Errors
/// As [`Source::columns`].
pub fn matrix_of(sources: &[&Source], presence: bool, rows: &[u32]) -> Result<Matrix> {
    match sources {
        [source] if !presence => source.matrix(rows),
        sources => side_by_side(sources, presence, rows),
    }
}

/// [`matrix_of`] with a copy of every cell, in the order of the matrix.
fn side_by_side(sources: &[&Source], presence: bool, rows: &[u32]) -> Result<Matrix> {
    let read = sources.iter().map(|source| {
        let width = source.columns()?;
        Ok((source, width, source.lines(rows)))
    });
    let read = read.collect::<Result<Vec<_>>>()?;
    let widths = read
        .iter()
        .map(|(_, width, _)| width + usize::from(presence));
    let width = widths.sum::<usize>();
    let mut cells = Vec::with_capacity(rows.len() * width);
    for row in 0..rows.len() {
        for (source, width, lines) in &read {
            source.push_line(lines[row], *width, &mut cells);
            if presence {
                cells.push(f64::from(lines[row] != NONE));
            }
        }
    }
    Ok(matrix_from(cells, rows.len(), width))
}

/// What the columns of [`matrix_of`] are.
#[derive(Clone, Debug, PartialEq)]
pub struct Joined {
    /// `source:column` for each one, and `source:presence`.
    pub names: Vec<Name>,
    /// The first column of each source.
    pub starts: Vec<usize>,
    /// The columns of tables with a text, a truth value or an empty cell, by their name: one cell
    /// for each row of the dataset.
    pub words: IndexMap<Name, Column>,
}

impl Joined {
    /// `metadata` are the columns of the dataset, which cannot have the name of one of the words.
    ///
    /// # Errors
    /// When two columns have one name, and as [`Source::columns`].
    pub fn of(
        sources: &[&Source],
        presence: bool,
        metadata: &IndexMap<String, Column>,
    ) -> Result<Self> {
        let (mut names, mut starts) = (Vec::<Name>::new(), Vec::new());
        let mut words = IndexMap::<Name, Column>::new();
        for source in sources {
            starts.push(names.len());
            let columns = source.column_names()?;
            let columns = columns
                .iter()
                .map(|column| format!("{}:{column}", source.name));
            names.extend(columns.map(Name::from));
            if let Values::Table(columns) = &source.values {
                let own = names[starts[starts.len() - 1]..].iter().zip(columns.iter());
                words.extend(source.words(own));
            }
            names.extend(presence.then(|| Name::from(format!("{}:presence", source.name))));
        }
        if names.iter().collect::<HashSet<_>>().len() < names.len() {
            return Err(
                "Projected feature inventory repeats names or exceeds matrix budget".into(),
            );
        }
        if let Some(name) = words.keys().find(|name| metadata.contains_key(&***name)) {
            return Err(format!(
                "the metadata column '{name}' has the name of a column of a source; rename it"
            ));
        }
        Ok(Self {
            names,
            starts,
            words,
        })
    }
}

impl Source {
    /// The columns with a cell that is not a number, or is empty, for the rows of the dataset.
    fn words<'a>(
        &self,
        columns: impl Iterator<Item = (&'a Name, &'a Column)>,
    ) -> Vec<(Name, Column)> {
        let line = |row: usize| self.line(row).map_or(NONE, |line| line as u32);
        let lines = (0..self.rows()).map(line).collect::<Vec<_>>();
        let has_word = |cells: &Column| {
            let mut present = lines.iter().filter(|line| **line != NONE);
            present.any(|line| match cells {
                Column::Numbers(cells, _) => cells[*line as usize].is_nan(),
                Column::Mixed(cells) => !matches!(cells[*line as usize], Cell::Number(..)),
                Column::Bools(_) | Column::Text(_) => true,
            })
        };
        let columns = columns.filter(|(_, cells)| has_word(cells));
        columns
            .map(|(name, cells)| (Arc::clone(name), cells_at(cells, &lines)))
            .collect()
    }
}

impl CheckedDataset {
    /// This dataset with another source at this place. The other sources are shared.
    ///
    /// # Errors
    /// Those of [`Dataset::check`].
    pub fn with_source(&self, at: usize, source: Source) -> Result<Self> {
        let mut data = Dataset::clone(self);
        data.sources[at] = source;
        self.changed(data)
    }

    /// This dataset with these sources only. Those that it has already are not read again.
    ///
    /// # Errors
    /// Those of [`Dataset::check`].
    pub fn with_sources(&self, sources: Vec<Source>) -> Result<Self> {
        let mut data = Dataset::clone(self);
        data.sources = sources;
        self.changed(data)
    }
}

#[cfg(test)]
#[path = "source_tests.rs"]
mod tests;
