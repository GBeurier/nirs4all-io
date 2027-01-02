// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Sources that measured a sample another number of times, joined by the name of the sample: twice
//! by one instrument, three times by another.
//!
//! Each source has its own table of scans. [`Dataset::join_scans`] gives an ordinary dataset, where
//! the sample is the origin and the independent unit of its rows: nothing after it knows about
//! scans. A row with one scan of a source reads the numbers of the table, without a copy.
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::sync::Arc;

use dag_ml_data_core::{Codes, NameList, NONE};
use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::Value;

use super::source::matrix_from;
use super::types::*;
use crate::pyfmt::py_repr_str;

/// The metadata column with the sample of each row, when a sample can have several rows.
pub const SAMPLE: &str = "sample";
/// The rows that combinations can make without a `limit`.
const MOST_ROWS: usize = 1_000_000;

/// How the scans of a sample become rows and columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Join {
    /// One row for each sample: the mean of its scans in each source.
    Mean,
    /// One row for each sample: the median of its scans in each source.
    Median,
    /// One row for each choice of one scan in each source.
    Combinations,
    /// One row for each sample: each scan of a source is a source of its own.
    Columns,
    /// One row for each scan, which has the source that made it and no other one.
    Rows,
}

/// What weighs the same in a fit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Weight {
    /// Each sample, whatever its number of rows. The scores count each sample once.
    #[default]
    Sample,
    /// Each row.
    Row,
}

/// The member `repetitions` of a dataset.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Repetitions {
    pub join: Join,
    /// The most combinations of one sample. Without it, a sample has all of them.
    #[serde(default)]
    pub limit: Option<usize>,
    /// Draw `limit` combinations of a sample that has more. `false` refuses this sample.
    #[serde(default)]
    pub draw: Option<bool>,
    /// The seed of the draw. Default 0.
    #[serde(default)]
    pub seed: Option<u64>,
    /// The number of scans of a sample in each source. By default the largest one of the data.
    #[serde(default)]
    pub counts: IndexMap<String, usize>,
    /// Refuse a sample that has another number of scans in a source than the others.
    #[serde(default)]
    pub complete: bool,
    #[serde(default)]
    pub weight: Weight,
}

/// The scans of one source.
#[derive(Clone, Debug)]
pub struct ScanTable {
    /// One row for each scan.
    pub source: Source,
    /// The sample of each scan.
    pub samples: Codes,
    /// The name of each scan in its sample.
    pub names: Option<Codes>,
}

/// The rows that scans make, sample after sample.
struct JoinedRows {
    /// The place of the sample of each row.
    samples: Vec<u32>,
    names: Vec<String>,
    sources: Vec<JoinedSource>,
    /// What was drawn, with its seed.
    drawn: Option<String>,
}

struct JoinedSource {
    name: String,
    /// The table of its scans.
    table: usize,
    scans: Taken,
}

/// The scans of each row.
enum Taken {
    /// One, or [`NONE`].
    One(Vec<u32>),
    /// Those of a mean or of a median.
    Every(Vec<Vec<u32>>),
}

/// The order of some names: the numbers by their value, so that 2 is before 10, then the words.
fn ranks(names: &[Name]) -> Vec<u32> {
    let number = |name: &Name| name.trim().parse::<f64>().ok().filter(|n| n.is_finite());
    let sorted = names.iter().enumerate();
    let sorted = sorted.map(|(place, name)| (number(name), name, place));
    let mut sorted = sorted.collect::<Vec<_>>();
    sorted.sort_by(|(a, left, _), (b, right, _)| match (a, b) {
        (Some(a), Some(b)) => a.total_cmp(b).then_with(|| left.cmp(right)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => left.cmp(right),
    });
    let mut ranks = vec![0; names.len()];
    for (rank, (.., place)) in (0..).zip(sorted) {
        ranks[place] = rank;
    }
    ranks
}

/// A few names of a list, for a message.
fn some(names: &[&str]) -> String {
    let shown = names[..names.len().min(5)].join(", ");
    match names.len() {
        0..=5 => shown,
        more => format!("{shown} and {} more", more - 5),
    }
}

/// The places of `limit` of `count` combinations in their order, each set as likely as another.
/// The draw of a sample depends on its name and not on the other samples.
fn draw(count: usize, limit: usize, seed: u64, sample: &str) -> Vec<usize> {
    let named = sample
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    let mut state = named ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    // SplitMix64, then the high part of a product: a number below `end`.
    let mut below = |end: usize| {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut word = state;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        word ^= word >> 31;
        ((u128::from(word) * end as u128) >> 64) as usize
    };
    let mut chosen = BTreeSet::new();
    for last in count - limit..count {
        let place = below(last + 1);
        if !chosen.insert(place) {
            chosen.insert(last);
        }
    }
    chosen.into_iter().collect()
}

fn refuse(reason: impl std::fmt::Display) -> String {
    format!("`repetitions`: {reason}")
}

impl ScanTable {
    /// Check that each row is one scan with a sample.
    fn check(&self) -> Result<()> {
        let source = py_repr_str(&self.source.name);
        if self.source.is_series() {
            return Err(refuse(format!("the source {source} has series of different lengths, which have no mean and no common columns: give one row for each sample")));
        }
        if !self.source.absent_rows().is_empty() {
            return Err(refuse(format!("the table of the source {source} lists rows that it does not have: remove these rows and its `presence_mask`")));
        }
        let (rows, samples) = (self.source.rows(), self.samples.rows());
        if samples.contains(&NONE) {
            return Err("`sample_ids` of a source has a row without a name".into());
        }
        if samples.len() != rows {
            return Err(refuse(format!(
                "the source {source} has {rows} rows and {} names of samples",
                samples.len()
            )));
        }
        let Some(names) = &self.names else {
            return Ok(());
        };
        if names.rows().contains(&NONE) {
            return Err("`repetition_ids` of a source has a row without a name".into());
        }
        if names.rows().len() != rows {
            return Err(refuse(format!(
                "the source {source} has {rows} scans and {} names of repetitions",
                names.rows().len()
            )));
        }
        Ok(())
    }

    /// The scans of each sample, in the order of their names.
    fn by_sample(
        &self,
        samples: &NameList<SampleName>,
        places: &HashMap<&str, usize>,
    ) -> Result<Vec<Vec<u32>>> {
        let source = py_repr_str(&self.source.name);
        let words = self.samples.words();
        let places = words.iter().map(|word| places.get(&**word).copied());
        let places = places.collect::<Vec<_>>();
        let mut scans = vec![Vec::new(); samples.len()];
        for (scan, code) in (0..).zip(self.samples.rows()) {
            let place = places[*code as usize].ok_or_else(|| {
                format!("the source {source} has a scan of the sample {}, which the dataset does not have", py_repr_str(&words[*code as usize]))
            })?;
            scans[place].push(scan);
        }
        let Some(names) = &self.names else {
            return Ok(scans);
        };
        let ranks = ranks(names.words());
        let rank = |scan: &u32| ranks[names.rows()[*scan as usize] as usize];
        for (own, sample) in scans.iter_mut().zip(samples) {
            own.sort_by_key(rank);
            let mut pairs = own.windows(2);
            if let Some(pair) = pairs.find(|pair| rank(&pair[0]) == rank(&pair[1])) {
                let name = names.text(pair[0] as usize).unwrap_or_default();
                return Err(format!("the source {source} has two scans of the sample {} with the name {}: each repetition needs its own", py_repr_str(sample.as_str()), py_repr_str(name)));
            }
        }
        Ok(scans)
    }
}

impl Repetitions {
    /// Read the member `repetitions` of a dataset.
    ///
    /// # Errors
    /// When a key or a value is wrong, or when two of them contradict each other.
    pub fn read(value: &Value) -> Result<Self> {
        let how = Self::deserialize(value).map_err(|error| {
            format!("`repetitions`: {error}. `join` is `mean`, `median`, `combinations`, `columns` or `rows`, and it can have `limit`, `draw`, `seed`, `counts`, `complete` and `weight` beside it")
        })?;
        let drawn = how.limit.is_some() || how.draw.is_some() || how.seed.is_some();
        if drawn && how.join != Join::Combinations {
            return Err(refuse("`limit`, `draw` and `seed` choose combinations: write `join: combinations`, or remove them"));
        }
        if how.limit == Some(0) || how.counts.values().any(|count| *count == 0) {
            return Err(refuse("`limit` and each number of `counts` are 1 or more"));
        }
        if how.limit.is_none() && (how.draw.is_some() || how.seed.is_some()) {
            return Err(refuse(
                "`draw` and `seed` go with a `limit`, the most combinations of one sample",
            ));
        }
        if how.weight == Weight::Row && how.join != Join::Combinations {
            return Err(refuse("`weight: row` goes with `join: combinations`. The other ways give one row to each sample, or join the predictions of the rows of a sample"));
        }
        Ok(how)
    }

    /// Whether a sample can have several rows.
    pub fn repeats(&self) -> bool {
        matches!(self.join, Join::Combinations | Join::Rows)
    }

    /// The scans of each sample in each source, in the order of their names.
    fn by_sample(
        &self,
        samples: &NameList<SampleName>,
        tables: &[ScanTable],
    ) -> Result<Vec<Vec<Vec<u32>>>> {
        let places = samples.iter().map(SampleName::as_str).zip(0..);
        let places = places.collect::<HashMap<_, _>>();
        if places.len() != samples.len() {
            return Err("a sample has two rows in the list of the samples: `sample_ids` names each one once".into());
        }
        let unknown = |name: &&String| tables.iter().all(|table| *table.source.name != ***name);
        if let Some(name) = self.counts.keys().find(unknown) {
            return Err(format!(
                "`counts` names the source {}, which the dataset does not have",
                py_repr_str(name)
            ));
        }
        let mut found = Vec::with_capacity(tables.len());
        for table in tables {
            let scans = table.by_sample(samples, &places)?;
            let source = &*table.source.name;
            let count = self.count(source, &scans);
            let other = |own: &Vec<u32>| own.len() > count || self.complete && own.len() != count;
            let expected = self.complete || self.counts.contains_key(source);
            if let Some(place) = scans.iter().position(other).filter(|_| expected) {
                return Err(format!("the sample {} has {} scan(s) in the source {}, and the dataset expects {count}: correct the table, or the number in `counts`", py_repr_str(samples[place].as_str()), scans[place].len(), py_repr_str(source)));
            }
            found.push(scans);
        }
        let without = samples.iter().enumerate();
        let without = without.filter(|(place, _)| found.iter().all(|own| own[*place].is_empty()));
        let without = without.map(|(_, sample)| sample.as_str());
        let without = without.collect::<Vec<_>>();
        if !without.is_empty() {
            return Err(format!(
                "{} sample(s) have no scan in any source: {}. Leave them out",
                without.len(),
                some(&without)
            ));
        }
        Ok(found)
    }

    /// The number of scans of a sample in a source.
    fn count(&self, source: &str, scans: &[Vec<u32>]) -> usize {
        let largest = || scans.iter().map(Vec::len).max().unwrap_or_default();
        self.counts.get(source).copied().unwrap_or_else(largest)
    }

    /// The rows that the scans of `tables` make. `samples` names each sample once.
    fn join(&self, samples: &NameList<SampleName>, tables: &[ScanTable]) -> Result<JoinedRows> {
        let found = self.by_sample(samples, tables)?;
        let one_each = |sources: Vec<JoinedSource>| JoinedRows {
            samples: (0..samples.len() as u32).collect(),
            names: samples.iter().map(|name| name.as_str().into()).collect(),
            sources,
            drawn: None,
        };
        match self.join {
            Join::Mean | Join::Median => {
                let sources = tables.iter().zip(found).enumerate();
                let sources = sources.map(|(table, (of, scans))| JoinedSource {
                    name: of.source.name.to_string(),
                    table,
                    scans: Taken::Every(scans),
                });
                Ok(one_each(sources.collect()))
            }
            Join::Columns => Ok(one_each(self.columns(tables, &found)?)),
            Join::Rows => {
                let mut made = Made::new(samples, tables, &found);
                made.every_scan();
                Ok(made.finish(None))
            }
            Join::Combinations => {
                let mut made = Made::new(samples, tables, &found);
                let drawn = self.combine(&mut made)?;
                Ok(made.finish(drawn))
            }
        }
    }

    /// One source for each scan of a source.
    fn columns(&self, tables: &[ScanTable], found: &[Vec<Vec<u32>>]) -> Result<Vec<JoinedSource>> {
        let mut columns = Vec::new();
        for (table, scans) in found.iter().enumerate() {
            let source = &*tables[table].source.name;
            let count = self.count(source, scans);
            for place in 0..count {
                let name = match count {
                    1 => source.to_owned(),
                    _ => format!("{source}_{}", place + 1),
                };
                let own = scans.iter().map(|own| own.get(place).copied());
                let own = own.map(|scan| scan.unwrap_or(NONE));
                columns.push(JoinedSource {
                    name,
                    table,
                    scans: Taken::One(own.collect()),
                });
            }
        }
        let mut seen = BTreeSet::new();
        if let Some(twice) = columns.iter().find(|one| !seen.insert(one.name.as_str())) {
            return Err(format!(
                "{} is the name of a source and of a repetition of another one: rename the source",
                py_repr_str(&twice.name)
            ));
        }
        Ok(columns)
    }

    /// Add the combinations of each sample, and say what was drawn.
    fn combine(&self, made: &mut Made) -> Result<Option<String>> {
        let counts = (0..made.samples.len()).map(|sample| {
            let own = made.found.iter().map(|scans| scans[sample].len());
            let mut own = own.filter(|scans| *scans > 0);
            own.try_fold(1_usize, usize::checked_mul)
                .unwrap_or(usize::MAX)
        });
        let counts = counts.collect::<Vec<_>>();
        let every = counts.iter().map(|count| *count as u128).sum::<u128>();
        if self.limit.is_none() && every > MOST_ROWS as u128 {
            return Err(format!("the scans of the samples have {every} combinations, and a dataset gets up to {MOST_ROWS} rows without a `limit`: write one, the most combinations of one sample"));
        }
        let (limit, seed) = (self.limit.unwrap_or(usize::MAX), self.seed.unwrap_or(0));
        let (mut cut, mut most) = (0, 0);
        for (sample, count) in counts.into_iter().enumerate() {
            let name = made.samples[sample].as_str();
            if count > limit && self.draw == Some(false) {
                return Err(format!("the sample {} has {count} combinations, more than the `limit` {limit}: raise it, or write `draw: true`", py_repr_str(name)));
            }
            if count > limit {
                (cut, most) = (cut + 1, most.max(count));
                let chosen = draw(count, limit, seed, name);
                chosen
                    .into_iter()
                    .for_each(|at| made.combination(sample, at));
            } else {
                (0..count).for_each(|at| made.combination(sample, at));
            }
        }
        Ok((cut > 0).then(|| {
            format!("{limit} combinations of repetitions were drawn for each of {cut} sample(s), which have up to {most}. The seed is {seed}: the same `seed` draws the same ones.")
        }))
    }

    /// The mean or the median of some cells. A missing cell gives a missing one.
    fn centre(&self, cells: &mut [f64]) -> f64 {
        let count = cells.len();
        if self.join != Join::Median {
            return cells.iter().sum::<f64>() / count as f64;
        }
        if cells.iter().any(|cell| cell.is_nan()) {
            return f64::NAN;
        }
        cells.sort_by(f64::total_cmp);
        (cells[(count - 1) / 2] + cells[count / 2]) / 2.0
    }

    /// One new line for each list of scans, which are lines of `parts`.
    fn centre_lines(&self, parts: &Parts, lists: &[&[u32]]) -> Parts {
        let width = parts.width();
        let mut made = Vec::with_capacity(lists.len() * width);
        let mut cells = Vec::new();
        for list in lists {
            let lines = list.iter().map(|line| parts.line(*line as usize));
            let lines = lines.collect::<Vec<_>>();
            if let [line] = *lines {
                made.extend_from_slice(line);
                continue;
            }
            for column in 0..width {
                cells.clear();
                cells.extend(lines.iter().map(|line| line[column]));
                made.push(self.centre(&mut cells));
            }
        }
        matrix_from(made, lists.len(), width).into()
    }

    /// The same for a column of a table.
    fn centre_cells(&self, column: &Column, lists: &[&[u32]]) -> Result<Column> {
        let cell = |list: &&[u32]| {
            if let [line] = **list {
                return Ok(column.cell(line as usize));
            }
            let mut numbers = Vec::with_capacity(list.len());
            let mut other = false;
            for line in *list {
                match column.cell(*line as usize) {
                    Cell::None => return Ok(Cell::None),
                    Cell::Number(number, _) => numbers.push(number),
                    Cell::Bool(_) | Cell::Text(_) => other = true,
                }
            }
            if other {
                return Err(
                    "a text or a truth value has no mean and no median: write `join: columns`",
                );
            }
            Ok(Cell::Number(self.centre(&mut numbers), false))
        };
        let cells = lists.iter().map(cell);
        let cells = cells.collect::<std::result::Result<Vec<_>, _>>()?;
        if column.numbers().is_none() {
            return Ok(Column::Mixed(cells.into()));
        }
        let number = |cell: &Cell| match cell {
            Cell::Number(number, _) => *number,
            _ => f64::NAN,
        };
        Ok(Column::of_numbers(
            cells.iter().map(number).collect::<Vec<_>>(),
        ))
    }

    /// The source of some rows. Its numbers are those of the table, when each row has one scan.
    fn source(&self, made: JoinedSource, table: &Source) -> Result<Source> {
        let line = |scan: &u32| table.line(*scan as usize).map_or(NONE, |line| line as u32);
        let place = |scan: &u32| if *scan == NONE { NONE } else { line(scan) };
        let (places, values) = match made.scans {
            Taken::One(scans) => (scans.iter().map(place).collect(), table.values.clone()),
            Taken::Every(lists) if lists.iter().all(|list| list.len() < 2) => {
                let places = lists.iter().map(|list| list.first().map_or(NONE, line));
                (places.collect(), table.values.clone())
            }
            Taken::Every(mut lists) => {
                lists
                    .iter_mut()
                    .flatten()
                    .for_each(|scan| *scan = line(scan));
                let present = lists.iter().map(Vec::as_slice);
                let present = present.filter(|list| !list.is_empty()).collect::<Vec<_>>();
                let values = match &table.values {
                    Values::Table(columns) => {
                        let columns = columns.iter();
                        let columns = columns.map(|cells| self.centre_cells(cells, &present));
                        let columns = columns.collect::<Result<Arc<[_]>>>();
                        Values::Table(columns.map_err(|reason| {
                            refuse(format!("the source {}: {reason}", py_repr_str(&made.name)))
                        })?)
                    }
                    Values::Numbers(parts) => Values::Numbers(self.centre_lines(parts, &present)),
                    Values::Series(_) => unreachable!("a series is refused before"),
                };
                let mut next = 0..;
                let places = lists.iter().map(|list| match list.is_empty() {
                    true => NONE,
                    false => next.next().unwrap_or(NONE),
                });
                (places.collect(), values)
            }
        };
        Ok(Source {
            name: made.name.into(),
            values,
            places: Places::of(places),
            ..table.clone()
        })
    }
}

/// Rows of several scans of a sample, one after the other.
struct Made<'a> {
    samples: &'a NameList<SampleName>,
    tables: &'a [ScanTable],
    /// The scans of each sample in each table.
    found: &'a [Vec<Vec<u32>>],
    rows: Vec<u32>,
    names: Vec<String>,
    /// The scan of each row in each table.
    scans: Vec<Vec<u32>>,
}

impl<'a> Made<'a> {
    fn new(
        samples: &'a NameList<SampleName>,
        tables: &'a [ScanTable],
        found: &'a [Vec<Vec<u32>>],
    ) -> Self {
        Self {
            samples,
            tables,
            found,
            rows: Vec::new(),
            names: Vec::new(),
            scans: vec![Vec::new(); tables.len()],
        }
    }

    /// The name of a scan: its source, and its own name or its number in its sample.
    fn label(&self, table: usize, sample: usize, place: usize) -> String {
        let scan = self.found[table][sample][place] as usize;
        let (source, names) = (&self.tables[table].source.name, &self.tables[table].names);
        match names.as_ref().and_then(|names| names.text(scan)) {
            Some(name) => format!("{source}_{name}"),
            None => format!("{source}_{}", place + 1),
        }
    }

    /// Add one row for each scan of each sample.
    fn every_scan(&mut self) {
        let found = self.found;
        for sample in 0..self.samples.len() {
            for (table, own) in found.iter().enumerate() {
                for (place, scan) in own[sample].iter().enumerate() {
                    for (other, scans) in self.scans.iter_mut().enumerate() {
                        scans.push(if other == table { *scan } else { NONE });
                    }
                    let label = self.label(table, sample, place);
                    self.names.push(format!("{}:{label}", self.samples[sample]));
                    self.rows.push(sample as u32);
                }
            }
        }
    }

    /// Add the combination `at` of the scans of a sample. The scan of the last source changes first.
    fn combination(&mut self, sample: usize, at: usize) {
        let (found, mut rest) = (self.found, at);
        let mut labels = Vec::with_capacity(self.tables.len());
        for table in (0..self.tables.len()).rev() {
            let own = &found[table][sample];
            if own.is_empty() {
                self.scans[table].push(NONE);
                continue;
            }
            let place = rest % own.len();
            rest /= own.len();
            self.scans[table].push(own[place]);
            labels.push(self.label(table, sample, place));
        }
        labels.reverse();
        let name = format!("{}:{}", self.samples[sample], labels.join("+"));
        self.names.push(name);
        self.rows.push(sample as u32);
    }

    fn finish(self, drawn: Option<String>) -> JoinedRows {
        let sources = self.tables.iter().zip(self.scans).enumerate();
        let sources = sources.map(|(table, (of, scans))| JoinedSource {
            name: of.source.name.to_string(),
            table,
            scans: Taken::One(scans),
        });
        JoinedRows {
            sources: sources.collect(),
            samples: self.rows,
            names: self.names,
            drawn,
        }
    }
}

impl Dataset {
    /// Give this dataset the sources that the scans of `tables` make. It has one row for each
    /// sample, and no source yet. When a sample gets several rows, each one has the labels, the
    /// targets and the metadata of the sample, and the sample is its origin. With
    /// [`Weight::Sample`], the sample is also its independent unit.
    ///
    /// The warning says what was drawn.
    ///
    /// # Errors
    /// When a scan has an unknown sample, when two scans of a sample have one name, when a sample
    /// has no scan, and when a number of scans or of combinations is refused.
    pub fn join_scans(self, how: &Repetitions, tables: &[ScanTable]) -> Result<Built> {
        let copies = self.rows.copies.as_ref();
        if copies.is_some_and(|copies| copies.iter().any(|row| *row != NONE)) {
            return Err(refuse("a row of the dataset is a copy of another one: join the scans first, and make the copies in the recipe with `sample_augmentation`"));
        }
        tables.iter().try_for_each(ScanTable::check)?;
        let joined = how.join(&self.rows.names, tables).map_err(refuse)?;
        let mut dataset = self;
        if how.repeats() {
            dataset = dataset.spread(&joined.samples, &joined.names, how.weight)?;
        }
        let sources = joined.sources.into_iter().map(|made| {
            let table = &tables[made.table].source;
            how.source(made, table)
        });
        dataset.sources = sources.collect::<Result<_>>()?;
        Ok(Built {
            dataset,
            warnings: joined.drawn.into_iter().collect(),
        })
    }

    /// The rows of the samples at `rows`, which increase, with new names. Each sample has a row.
    fn spread(mut self, rows: &[u32], names: &[String], weight: Weight) -> Result<Self> {
        let count = self.len();
        let samples = Codes::of(self.rows.names.iter().map(|name| Some(name.as_str())));
        let column = Column::Text(samples.clone());
        let before = self.metadata.insert(SAMPLE.into(), column);
        if before.is_some_and(|before| before != self.metadata[SAMPLE]) {
            return Err(refuse(format!("the metadata has a column `{SAMPLE}` with other cells than the samples of the scans, and the joined dataset writes them there: rename the column")));
        }
        let own = &self.rows;
        let at = |codes: &Codes| codes.at(rows);
        let origins = Codes::of((0..count).map(|sample| Some(own.origin(sample))));
        let (units, repetitions) = match (weight, &own.units) {
            (Weight::Row, Some(_)) => return Err(refuse("`weight: row` and `independent_unit_ids` contradict each other: remove one of them")),
            (Weight::Row, None) => (None, own.repetitions.as_ref().map(at)),
            (Weight::Sample, units) => {
                let units = units.as_ref().unwrap_or(&samples);
                (Some(at(units)), Some(Codes::of(names.iter().map(Some))))
            }
        };
        // A sample that the dataset does not have is after the last row, where the check finds it.
        let rows_of = |sample: &u32| -> Range<u32> {
            let first = rows.partition_point(|row| row < sample);
            let end = rows.partition_point(|row| row <= sample);
            (first as u32)..(end.max(first + 1) as u32)
        };
        let every = |samples: &[u32]| samples.iter().flat_map(rows_of).collect::<Arc<[u32]>>();
        let unnamed = match &own.unnamed {
            Unnamed::Some(samples) => Unnamed::Some(every(samples)),
            all => all.clone(),
        };
        self.rows = Rows {
            names: sample_names(names.iter().map(String::as_str))?,
            unnamed,
            origins: Some(at(&origins)),
            partitions: at(&own.partitions),
            folds: own.folds.as_ref().map(at),
            groups: own.groups.as_ref().map(|cells| cells.at(rows)),
            units,
            repetitions,
            copies: None,
        };
        for fold in &mut self.listed_folds {
            fold.train = every(&fold.train);
            fold.validation = every(&fold.validation);
        }
        let targets = self
            .target
            .iter_mut()
            .flat_map(|target| &mut target.columns);
        for cells in targets.chain(self.metadata.values_mut()) {
            *cells = cells.at(rows);
        }
        Ok(self)
    }
}

#[cfg(test)]
#[path = "scans_tests.rs"]
mod tests;
