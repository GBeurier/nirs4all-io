// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Sources that measured a sample another number of times, joined by the name of the sample: twice
//! by one instrument, three times by another.
//!
//! Each source has its own table of scans. [`Repetitions::join`] says which scans each row of the
//! dataset has. [`join_record`] and [`crate::file_rows::FileRows`] then hold an ordinary dataset,
//! where the sample is the origin and the independent unit of its rows: nothing after them knows
//! about scans.
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};

use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::pyfmt::py_repr_str;

type Result<T> = std::result::Result<T, String>;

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

/// The scans of one source: the sample of each one, and its name if it has one.
#[derive(Clone, Copy, Debug)]
pub struct Scans<'a> {
    pub source: &'a str,
    pub samples: &'a [String],
    pub names: Option<&'a [String]>,
}

/// One row of the joined dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct JoinedRow {
    /// The place of its sample.
    pub sample: usize,
    pub name: String,
}

/// One source of the joined dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct JoinedSource {
    pub name: String,
    /// The table of its scans.
    pub table: usize,
    /// The scans of each row: none when the row lacks the source, several for a mean.
    pub scans: Vec<Vec<usize>>,
}

/// The rows of a dataset made of scans.
#[derive(Clone, Debug, PartialEq)]
pub struct Joined {
    pub rows: Vec<JoinedRow>,
    pub sources: Vec<JoinedSource>,
    /// What was drawn, with its seed.
    pub drawn: Option<String>,
}

/// The number before the words, numbers by their value: 2 is before 10.
fn by_name(left: &str, right: &str) -> Ordering {
    let number = |name: &str| name.trim().parse::<f64>().ok().filter(|n| n.is_finite());
    match (number(left), number(right)) {
        (Some(a), Some(b)) => a.total_cmp(&b).then_with(|| left.cmp(right)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => left.cmp(right),
    }
}

/// A few names of a list, for a message.
fn some<'a>(names: impl IntoIterator<Item = &'a str>) -> String {
    let names = names.into_iter().collect::<Vec<_>>();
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

impl Repetitions {
    /// Read the member `repetitions` of a dataset.
    pub fn read(value: &Value) -> Result<Self> {
        let how = Self::deserialize(value).map_err(|error| {
            format!("`repetitions`: {error}. `join` is `mean`, `median`, `combinations`, `columns` or `rows`, and it can have `limit`, `draw`, `seed`, `counts`, `complete` and `weight` beside it")
        })?;
        let drawn = how.limit.is_some() || how.draw.is_some() || how.seed.is_some();
        let refuse = |reason: &str| Err(format!("`repetitions`: {reason}"));
        if drawn && how.join != Join::Combinations {
            return refuse("`limit`, `draw` and `seed` choose combinations: write `join: combinations`, or remove them");
        }
        if how.limit == Some(0) || how.counts.values().any(|count| *count == 0) {
            return refuse("`limit` and each number of `counts` are 1 or more");
        }
        if how.limit.is_none() && (how.draw.is_some() || how.seed.is_some()) {
            return refuse(
                "`draw` and `seed` go with a `limit`, the most combinations of one sample",
            );
        }
        if how.weight == Weight::Row && how.join != Join::Combinations {
            return refuse("`weight: row` goes with `join: combinations`. The other ways give one row to each sample, or join the predictions of the rows of a sample");
        }
        Ok(how)
    }

    /// Whether a sample can have several rows.
    pub fn repeats(&self) -> bool {
        matches!(self.join, Join::Combinations | Join::Rows)
    }

    /// The scans of each sample in each source, in the order of their names.
    fn by_sample(&self, samples: &[String], tables: &[Scans]) -> Result<Vec<Vec<Vec<usize>>>> {
        let places = samples.iter().zip(0..).collect::<HashMap<_, usize>>();
        if places.len() != samples.len() {
            return Err("a sample has two rows in the list of the samples: `sample_ids` names each one once".into());
        }
        if let Some(name) = self
            .counts
            .keys()
            .find(|name| tables.iter().all(|table| table.source != **name))
        {
            return Err(format!(
                "`counts` names the source {}, which the dataset does not have",
                py_repr_str(name)
            ));
        }
        let mut found = Vec::with_capacity(tables.len());
        for table in tables {
            let source = py_repr_str(table.source);
            let mut scans = vec![Vec::new(); samples.len()];
            for (row, sample) in table.samples.iter().enumerate() {
                let place = places.get(sample).ok_or_else(|| {
                    format!("the source {source} has a scan of the sample {}, which the dataset does not have", py_repr_str(sample))
                })?;
                scans[*place].push(row);
            }
            if let Some(names) = table.names {
                if names.len() != table.samples.len() {
                    return Err(format!(
                        "the source {source} has {} scans and {} names of repetitions",
                        table.samples.len(),
                        names.len()
                    ));
                }
                for (own, sample) in scans.iter_mut().zip(samples) {
                    own.sort_by(|a, b| by_name(&names[*a], &names[*b]));
                    if let Some(pair) = own.windows(2).find(|pair| names[pair[0]] == names[pair[1]])
                    {
                        return Err(format!("the source {source} has two scans of the sample {} with the name {}: each repetition needs its own", py_repr_str(sample), py_repr_str(&names[pair[0]])));
                    }
                }
            }
            let count = self.count(table.source, &scans);
            let other = |own: &Vec<usize>| own.len() > count || self.complete && own.len() != count;
            let expected = self.complete || self.counts.contains_key(table.source);
            if let Some(place) = scans.iter().position(other).filter(|_| expected) {
                return Err(format!("the sample {} has {} scan(s) in the source {source}, and the dataset expects {count}: correct the table, or the number in `counts`", py_repr_str(&samples[place]), scans[place].len()));
            }
            found.push(scans);
        }
        let without =
            (0..samples.len()).filter(|place| found.iter().all(|scans| scans[*place].is_empty()));
        let without = without
            .map(|place| samples[place].as_str())
            .collect::<Vec<_>>();
        if !without.is_empty() {
            return Err(format!(
                "{} sample(s) have no scan in any source: {}. Leave them out",
                without.len(),
                some(without)
            ));
        }
        Ok(found)
    }

    /// The number of scans of a sample in a source.
    fn count(&self, source: &str, scans: &[Vec<usize>]) -> usize {
        let largest = || scans.iter().map(Vec::len).max().unwrap_or_default();
        self.counts.get(source).copied().unwrap_or_else(largest)
    }

    /// The rows that the scans of `tables` make. `samples` names each sample once.
    ///
    /// # Errors
    /// When a scan has an unknown sample, when two scans of a sample have one name, when a sample
    /// has no scan, and when a number of scans or of combinations is refused.
    pub fn join(&self, samples: &[String], tables: &[Scans]) -> Result<Joined> {
        self.make(samples, tables)
            .map_err(|reason| format!("`repetitions`: {reason}"))
    }

    fn make(&self, samples: &[String], tables: &[Scans]) -> Result<Joined> {
        let found = self.by_sample(samples, tables)?;
        let source = |table: usize| JoinedSource {
            name: tables[table].source.to_string(),
            table,
            scans: Vec::new(),
        };
        let mut sources = (0..tables.len()).map(source).collect::<Vec<_>>();
        let whole = |(sample, name): (usize, &String)| JoinedRow {
            sample,
            name: name.clone(),
        };
        let whole = || samples.iter().enumerate().map(whole).collect::<Vec<_>>();
        // The name of a scan, or its number in its sample.
        let label = |table: usize, sample: usize, place: usize| match tables[table].names {
            Some(names) => names[found[table][sample][place]].clone(),
            None => (place + 1).to_string(),
        };
        let mut drawn = None;
        let rows = match self.join {
            Join::Mean | Join::Median => {
                for (source, scans) in sources.iter_mut().zip(found) {
                    source.scans = scans;
                }
                whole()
            }
            Join::Columns => {
                let mut columns = Vec::new();
                for (table, scans) in found.iter().enumerate() {
                    let count = self.count(tables[table].source, scans);
                    for place in 0..count {
                        let name = match count {
                            1 => tables[table].source.to_string(),
                            _ => format!("{}_{}", tables[table].source, place + 1),
                        };
                        let scans = scans
                            .iter()
                            .map(|own| own.get(place).copied().into_iter().collect());
                        columns.push(JoinedSource {
                            name,
                            table,
                            scans: scans.collect(),
                        });
                    }
                }
                let mut seen = BTreeSet::new();
                if let Some(twice) = columns.iter().find(|one| !seen.insert(one.name.as_str())) {
                    return Err(format!("{} is the name of a source and of a repetition of another one: rename the source", py_repr_str(&twice.name)));
                }
                sources = columns;
                whole()
            }
            Join::Rows => {
                let mut rows = Vec::new();
                for (sample, name) in samples.iter().enumerate() {
                    for table in 0..tables.len() {
                        for (place, scan) in found[table][sample].iter().enumerate() {
                            for (other, source) in sources.iter_mut().enumerate() {
                                source.scans.push(if other == table {
                                    vec![*scan]
                                } else {
                                    vec![]
                                });
                            }
                            let name = format!(
                                "{name}:{}_{}",
                                tables[table].source,
                                label(table, sample, place)
                            );
                            rows.push(JoinedRow { sample, name });
                        }
                    }
                }
                rows
            }
            Join::Combinations => {
                let mut rows = Vec::new();
                let (mut cut, mut most) = (0, 0);
                let counts = (0..samples.len()).map(|sample| {
                    let own = found.iter().map(|scans| scans[sample].len());
                    let mut own = own.filter(|scans| *scans > 0);
                    own.try_fold(1_usize, usize::checked_mul)
                        .unwrap_or(usize::MAX)
                });
                let counts = counts.collect::<Vec<_>>();
                let every = counts.iter().map(|count| *count as u128).sum::<u128>();
                if self.limit.is_none() && every > MOST_ROWS as u128 {
                    return Err(format!("the scans of the samples have {every} combinations, and a dataset gets up to {MOST_ROWS} rows without a `limit`: write one, the most combinations of one sample"));
                }
                for ((sample, name), count) in samples.iter().enumerate().zip(counts) {
                    let own = (0..tables.len()).map(|table| &found[table][sample]);
                    let own = own.collect::<Vec<_>>();
                    let limit = self.limit.unwrap_or(usize::MAX);
                    if count > limit && self.draw == Some(false) {
                        return Err(format!("the sample {} has {count} combinations, more than the `limit` {limit}: raise it, or write `draw: true`", py_repr_str(name)));
                    }
                    let chosen = if count > limit {
                        (cut, most) = (cut + 1, most.max(count));
                        draw(count, limit, self.seed.unwrap_or_default(), name)
                    } else {
                        (0..count).collect()
                    };
                    for combination in chosen {
                        // The scan of the last source changes first.
                        let mut rest = combination;
                        let mut names = Vec::new();
                        for (table, source) in sources.iter_mut().enumerate().rev() {
                            let scans = own[table];
                            if scans.is_empty() {
                                source.scans.push(vec![]);
                                continue;
                            }
                            let place = rest % scans.len();
                            rest /= scans.len();
                            source.scans.push(vec![scans[place]]);
                            names.push(format!(
                                "{}_{}",
                                tables[table].source,
                                label(table, sample, place)
                            ));
                        }
                        names.reverse();
                        rows.push(JoinedRow {
                            sample,
                            name: format!("{name}:{}", names.join("+")),
                        });
                    }
                }
                drawn = (cut > 0).then(|| {
                    let (limit, seed) = (self.limit.unwrap_or_default(), self.seed.unwrap_or_default());
                    format!("{limit} combinations of repetitions were drawn for each of {cut} sample(s), which have up to {most}. The seed is {seed}: the same `seed` draws the same ones.")
                });
                rows
            }
        };
        Ok(Joined {
            rows,
            sources,
            drawn,
        })
    }

    /// The rows of a matrix of `width` columns for each list of scans. A row without a scan is 0.
    pub fn gather(&self, values: &[f64], width: usize, scans: &[Vec<usize>]) -> Vec<f64> {
        let mut made = Vec::with_capacity(scans.len() * width);
        for scans in scans {
            match scans.as_slice() {
                [] => made.resize(made.len() + width, 0.0),
                [scan] => made.extend_from_slice(&values[scan * width..(scan + 1) * width]),
                several => {
                    let cells = |column: usize| {
                        several
                            .iter()
                            .map(move |scan| values[scan * width + column])
                    };
                    made.extend((0..width).map(|column| self.centre(cells(column).collect())));
                }
            }
        }
        made
    }

    /// The mean or the median of some cells. A missing cell gives a missing one.
    fn centre(&self, mut cells: Vec<f64>) -> f64 {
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

    /// The mean or the median of some rows of an array with any axes.
    fn centre_of(&self, rows: &[&Value]) -> Result<Value> {
        if let Some(first) = rows[0].as_array() {
            let cell = |place: usize| {
                let cells = rows
                    .iter()
                    .map(|row| row.get(place))
                    .collect::<Option<Vec<_>>>();
                self.centre_of(&cells.ok_or("the scans of a sample have different shapes")?)
            };
            return (0..first.len()).map(cell).collect();
        }
        // A missing cell is null, and a host can write it as an object.
        if let Some(missing) = rows.iter().find(|cell| cell.is_null() || cell.is_object()) {
            return Ok((*missing).clone());
        }
        let cells = rows
            .iter()
            .map(|cell| cell.as_f64())
            .collect::<Option<Vec<_>>>();
        let cells = cells
            .ok_or("a text or a truth value has no mean and no median: write `join: columns`")?;
        Ok(json!(self.centre(cells)))
    }
}

fn texts(cells: &Value, what: &str) -> Result<Vec<String>> {
    let cells = cells
        .as_array()
        .ok_or_else(|| format!("{what} is a list of names"))?;
    let name = |cell: &Value| match cell {
        Value::String(name) if !name.trim().is_empty() => Some(name.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    };
    let names = cells.iter().map(name).collect::<Option<Vec<_>>>();
    names.ok_or_else(|| format!("{what} has a row without a name"))
}

/// A record with `repetitions` after the join, and what was drawn. None for another record.
///
/// # Errors
/// When `repetitions` is wrong, or when it refuses the scans: see [`Repetitions::join`].
pub fn joined_record(record: &Value) -> Result<Option<(Value, Option<String>)>> {
    if record["dataset"]
        .get("repetitions")
        .is_none_or(Value::is_null)
    {
        return Ok(None);
    }
    let mut joined = record.clone();
    let drawn = join_record(&mut joined)?;
    Ok(Some((joined, drawn)))
}

/// The member `repetitions` of a record and the rows that it makes, or None without one.
fn read_record(record: &Value) -> Result<Option<(Repetitions, Joined)>> {
    let data = &record["dataset"];
    let Some(how) = data.get("repetitions").filter(|how| !how.is_null()) else {
        return Ok(None);
    };
    let how = Repetitions::read(how)?;
    let refuse = |reason: String| Err(format!("`repetitions`: {reason}"));
    if record
        .get("copy_of")
        .is_some_and(|copies| !copies.is_null())
    {
        return refuse("a row of the dataset is a copy of another one: join the scans first, and make the copies in the recipe with `sample_augmentation`".into());
    }
    let samples = texts(&data["sample_ids"], "`sample_ids`")?;
    let sources = data["sources"].as_array().ok_or("Sources array required")?;
    let mut tables = Vec::with_capacity(sources.len());
    for source in sources {
        let name = source["name"].as_str().unwrap_or_default();
        if source["source_kind"] == "ragged_series" {
            return refuse(format!("the source {} has series of different lengths, which have no mean and no common columns: give one row for each sample", py_repr_str(name)));
        }
        let mask = source["presence_mask"]["values"].as_array();
        if mask.is_some_and(|mask| mask.contains(&json!(false))) {
            return refuse(format!("the table of the source {} lists rows that it does not have: remove these rows and its `presence_mask`", py_repr_str(name)));
        }
        let own = texts(&source["sample_ids"], "`sample_ids` of a source")?;
        let rows = source["array"]["values"].as_array().map(Vec::len);
        if rows.is_some_and(|rows| rows != own.len()) {
            return refuse(format!(
                "the source {} has {} rows and {} names of samples",
                py_repr_str(name),
                rows.unwrap_or_default(),
                own.len()
            ));
        }
        let names = source
            .get("repetition_ids")
            .filter(|names| !names.is_null());
        let names = names.map(|names| texts(names, "`repetition_ids` of a source"));
        tables.push((name, own, names.transpose()?));
    }
    let scans = tables.iter().map(|(source, samples, names)| Scans {
        source,
        samples,
        names: names.as_deref(),
    });
    let joined = how.join(&samples, &scans.collect::<Vec<_>>())?;
    Ok(Some((how, joined)))
}

/// Replace the tables of scans of a record that has the member `repetitions` by the rows that they
/// make. Each source lists the samples of its rows in `sample_ids`, where a sample can occur several
/// times, and the names of its repetitions in `repetition_ids`. The other members of the record
/// have one cell for each sample.
///
/// The answer says what was drawn.
///
/// # Errors
/// When `repetitions` is wrong, or when it refuses the scans: see [`Repetitions::join`].
pub(crate) fn join_record(record: &mut Value) -> Result<Option<String>> {
    let Some((how, joined)) = read_record(record)? else {
        if let Some(data) = record.get_mut("dataset").and_then(Value::as_object_mut) {
            data.shift_remove("repetitions");
        }
        return Ok(None);
    };
    let count = record["dataset"]["sample_ids"]
        .as_array()
        .map_or(0, Vec::len);
    let spread = |cells: &mut Value, what: &str| -> Result<()> {
        let Some(own) = cells.as_array().filter(|own| own.len() == count) else {
            return Err(format!(
                "`repetitions`: `{what}` needs one cell for each of the {count} samples"
            ));
        };
        *cells = joined
            .rows
            .iter()
            .map(|row| own[row.sample].clone())
            .collect();
        Ok(())
    };
    for name in ["origin_ids", "fold_ids"] {
        spread(&mut record[name], name)?;
    }
    let ids = joined
        .rows
        .iter()
        .map(|row| json!(row.name))
        .collect::<Vec<_>>();
    let data = &mut record["dataset"];
    for name in ["y", "target_mask", "groups", "partitions"] {
        if data.get(name).is_some_and(|table| !table.is_null()) {
            spread(&mut data[name]["values"], name)?;
            data[name]["shape"][0] = json!(ids.len());
        }
    }
    let metadata = data.get_mut("metadata").and_then(Value::as_object_mut);
    for (name, cells) in metadata.into_iter().flatten() {
        spread(cells, name)?;
    }
    if how.repeats() {
        let mut sample = data["sample_ids"].clone();
        spread(&mut sample, "sample_ids")?;
        let own = data
            .get("independent_unit_ids")
            .is_some_and(|units| !units.is_null());
        match how.weight {
            Weight::Row if own => return Err("`repetitions`: `weight: row` and `independent_unit_ids` contradict each other: remove one of them".into()),
            Weight::Row => {}
            Weight::Sample => {
                if own {
                    spread(&mut data["independent_unit_ids"], "independent_unit_ids")?;
                } else {
                    data["independent_unit_ids"] = sample.clone();
                }
                data["repetition_ids"] = json!(ids);
            }
        }
        if !data["metadata"].is_object() {
            data["metadata"] = json!({});
        }
        let before = data["metadata"].get(SAMPLE);
        if before.is_some_and(|before| *before != sample) {
            return Err(column_taken());
        }
        data["metadata"][SAMPLE] = sample;
    }
    let tables = std::mem::take(&mut data["sources"]);
    let mut incomplete = false;
    let mut sources = Vec::with_capacity(joined.sources.len());
    for made in &joined.sources {
        let mut source = tables[made.table].clone();
        let rows = source["array"]["values"].take();
        let rows = rows.as_array().ok_or("Array values required")?;
        let present = made
            .scans
            .iter()
            .zip(&ids)
            .filter(|(scans, _)| !scans.is_empty());
        let (scans, names) = present.unzip::<_, _, Vec<_>, Vec<_>>();
        incomplete |= names.len() < ids.len();
        let centred = scans.iter().any(|scans| scans.len() > 1);
        let row = |scans: &&Vec<usize>| match scans.as_slice() {
            [scan] => Ok(rows[*scan].clone()),
            several => how.centre_of(&several.iter().map(|scan| &rows[*scan]).collect::<Vec<_>>()),
        };
        let values = scans.iter().map(row).collect::<Result<Vec<_>>>();
        let values = values.map_err(|reason| {
            format!(
                "`repetitions`: the source {}: {reason}",
                py_repr_str(&made.name)
            )
        })?;
        if centred {
            source["array"]["dtype"] = json!("float64");
        }
        source["array"]["shape"][0] = json!(values.len());
        source["array"]["values"] = Value::Array(values);
        source["name"] = json!(made.name);
        source["sample_ids"] = json!(names);
        if let Some(source) = source.as_object_mut() {
            source.shift_remove("repetition_ids");
            source.shift_remove("presence_mask");
        }
        sources.push(source);
    }
    data["sources"] = Value::Array(sources);
    data["sample_ids"] = Value::Array(ids);
    if incomplete {
        data["source_alignment"] = json!("left");
    }
    if let Some(data) = data.as_object_mut() {
        data.shift_remove("repetitions");
    }
    Ok(joined.drawn)
}

/// The member `dataset` of a record with `repetitions` after the join, and what was drawn.
///
/// # Errors
/// When `repetitions` is wrong, or when it refuses the scans: see [`Repetitions::join`].
pub fn joined_dataset(dataset: Value) -> Result<(Value, Option<String>)> {
    // `origin_ids` of the record keeps the rows of a sample in one fold, and a dataset alone has none.
    if dataset["repetitions"]["weight"] == "row" {
        return Err("`repetitions`: `weight: row` needs a dataset file or a record, which names the sample of each row for the folds. Remove `weight`: each sample then counts once".into());
    }
    let samples = dataset["sample_ids"].clone();
    let folds = vec![Value::Null; samples.as_array().map_or(0, Vec::len)];
    let mut record = json!({"origin_ids": samples, "fold_ids": folds});
    record["dataset"] = dataset;
    let drawn = join_record(&mut record)?;
    Ok((record["dataset"].take(), drawn))
}

pub(crate) fn column_taken() -> String {
    format!("`repetitions`: the metadata has a column `{SAMPLE}` with other cells than the samples of the scans, and the joined dataset writes them there: rename the column")
}

#[cfg(test)]
#[path = "source_scans_tests.rs"]
mod tests;
