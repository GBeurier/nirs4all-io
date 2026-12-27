// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The [`FileRows`] of a configuration with scans: each source was read alone from its files, and
//! [`Repetitions`] joins them by sample.
use std::collections::HashMap;

use indexmap::{IndexMap, IndexSet};
use serde_json::{json, Map, Value};

use crate::dataset_rows::{target_column, DatasetRows, Partitions, RowAggregate, RowSource};
use crate::file_rows::FileRows;
use crate::materialize::frame::metadata_cell_value;
use crate::materialize::Frame;
use crate::pyfmt::{py_repr_str, py_str_scalar};
use crate::row_settings::Declared;
use crate::source_scans::{column_taken, Repetitions, Scans, Weight, SAMPLE};
use crate::targets::read_targets;

type Result<T> = std::result::Result<T, String>;

/// The scans of one source, from the files of its partitions.
#[derive(Debug, Clone)]
pub struct ScanTable {
    pub source: String,
    /// The metadata columns with the names of the samples and of the repetitions.
    pub sample: String,
    pub repetition: Option<String>,
    pub read: FileRows,
}

/// The columns of a file with one row for each sample, without the one of the sample.
#[derive(Debug, Clone)]
pub struct SampleTable {
    samples: Vec<Option<String>>,
    columns: IndexMap<String, Vec<Value>>,
}

/// The name of a sample or of a repetition, as text. A whole number has no decimals.
fn name(cell: &Value) -> Option<String> {
    match cell {
        Value::Null => None,
        Value::Number(number) => match number.as_f64() {
            Some(value) if value.fract() == 0.0 && value.abs() < 1e15 => {
                Some(format!("{value:.0}"))
            }
            _ => Some(number.to_string()),
        },
        cell => Some(py_str_scalar(cell).trim().to_string()).filter(|name| !name.is_empty()),
    }
}

/// The names in a column, one for each row.
fn names(cells: Option<&Value>, column: &str, owner: &str) -> Result<Vec<String>> {
    let cells = cells.and_then(Value::as_array);
    let cells = cells.ok_or_else(|| format!("{owner} has no column {}", py_repr_str(column)))?;
    let names = cells.iter().map(name).collect::<Option<Vec<_>>>();
    names.ok_or_else(|| {
        format!(
            "{owner} has a row without a name in the column {}",
            py_repr_str(column)
        )
    })
}

impl SampleTable {
    /// The table of a file that was read as metadata.
    ///
    /// # Errors
    /// When it has no column `sample`.
    pub fn read(table: &Frame, sample: &str, file: &str) -> Result<Self> {
        let mut columns = IndexMap::new();
        for column in &table.columns {
            let cells = column.values.iter().enumerate();
            let cells = cells.map(|(row, cell)| metadata_cell_value(column, row, cell));
            columns.insert(column.name.clone(), cells.collect::<Vec<_>>());
        }
        let own = columns.shift_remove(sample);
        let own =
            own.ok_or_else(|| format!("the file {file} has no column {}", py_repr_str(sample)))?;
        Ok(Self {
            samples: own.iter().map(name).collect(),
            columns,
        })
    }
}

/// The columns of some tables, with one cell for each sample. A sample without a row has null.
fn of_samples(
    tables: &[SampleTable],
    samples: &[String],
    what: &str,
) -> Result<IndexMap<String, Vec<Value>>> {
    let places = samples.iter().zip(0..).collect::<HashMap<_, usize>>();
    let mut columns = IndexMap::<String, Vec<Value>>::new();
    let mut seen = IndexSet::new();
    for table in tables {
        for (row, sample) in table.samples.iter().enumerate() {
            let Some(sample) = sample else { continue };
            let Some(place) = places.get(sample) else {
                continue;
            };
            for (name, cells) in &table.columns {
                if !seen.insert((name.clone(), *place)) {
                    return Err(format!(
                        "the {what} have two rows for the sample {}: keep one",
                        py_repr_str(sample)
                    ));
                }
                let own = columns
                    .entry(name.clone())
                    .or_insert_with(|| vec![Value::Null; samples.len()]);
                own[*place] = cells[row].clone();
            }
        }
    }
    Ok(columns)
}

/// The rows of the scans of `tables`, joined as `how` says. `targets` and `metadata` have one
/// row for each sample.
///
/// # Errors
/// When a sample is in two partitions, when a column of names is absent, and the errors of
/// [`Repetitions::join`].
pub fn join_scans(
    how: &Repetitions,
    dataset: &str,
    task_type: Option<String>,
    tables: Vec<ScanTable>,
    targets: &[SampleTable],
    metadata: &[SampleTable],
) -> Result<FileRows> {
    let refuse = |reason: String| format!("`repetitions`: {reason}");
    // The samples in the order of the partitions, then of the sources.
    let mut parts = IndexMap::<String, String>::new();
    let mut scans = Vec::with_capacity(tables.len());
    for table in &tables {
        let owner = format!("the source {}", py_repr_str(&table.source));
        let column = |name: &String| names(table.read.rows.metadata.get(name), name, &owner);
        let samples = column(&table.sample).map_err(refuse)?;
        let own = table
            .repetition
            .as_ref()
            .map(column)
            .transpose()
            .map_err(refuse)?;
        let Partitions::Named(partitions) = &table.read.rows.partitions else {
            return Err(refuse(format!("{owner} has rows without a partition")));
        };
        for (sample, part) in samples.iter().zip(partitions) {
            let before = parts.entry(sample.clone()).or_insert_with(|| part.clone());
            if before != part {
                return Err(refuse(format!("the sample {} has scans in `{before}` and in `{part}`: all its scans go in one partition", py_repr_str(sample))));
            }
        }
        scans.push((samples, own));
    }
    let order = |part: &str| {
        ["train", "val", "test", "predict"]
            .iter()
            .position(|one| *one == part)
    };
    parts.sort_by(|_, a, _, b| order(a).cmp(&order(b)));
    let samples = parts.keys().cloned().collect::<Vec<_>>();
    let listed = tables
        .iter()
        .zip(&scans)
        .map(|(table, (samples, names))| Scans {
            source: &table.source,
            samples,
            names: names.as_deref(),
        });
    let joined = how.join(&samples, &listed.collect::<Vec<_>>())?;

    let spread = |cells: &Vec<Value>| -> Vec<Value> {
        joined
            .rows
            .iter()
            .map(|row| cells[row.sample].clone())
            .collect()
    };
    let mut targets = of_samples(targets, &samples, "targets").map_err(refuse)?;
    // Beside a decimal number or a missing one, no number is a class number.
    let numbers = || targets.values().flatten();
    if !numbers().any(Value::is_string) && !numbers().all(Value::is_i64) {
        targets
            .values_mut()
            .flatten()
            .for_each(|cell| *cell = json!(cell.as_f64()));
    }
    let mut task_type = task_type;
    if how.repeats() && task_type.is_none() && !targets.is_empty() {
        // The task shows in the targets of the samples: the rows repeat them.
        let columns = targets
            .values()
            .map(|cells| target_column(cells))
            .collect::<Vec<_>>();
        let trained = (0..samples.len()).filter(|sample| parts[*sample] == "train");
        let read = read_targets(&columns, &trained.collect::<Vec<_>>(), None, false)?;
        task_type = Some(read.task.into());
    }
    let mut cells = Map::new();
    for (name, own) in of_samples(metadata, &samples, "metadata").map_err(refuse)? {
        cells.insert(name, Value::Array(spread(&own)));
    }
    if how.repeats() {
        let own = joined
            .rows
            .iter()
            .map(|row| json!(samples[row.sample]))
            .collect::<Vec<_>>();
        if cells
            .get(SAMPLE)
            .is_some_and(|before| before.as_array() != Some(&own))
        {
            return Err(column_taken());
        }
        cells.insert(SAMPLE.into(), Value::Array(own));
    }
    let mut sources = Vec::with_capacity(joined.sources.len());
    let mut matrices = Vec::with_capacity(joined.sources.len());
    for made in &joined.sources {
        let table = &tables[made.table].read;
        let own = &table.rows.sources[0];
        let absent = made
            .scans
            .iter()
            .enumerate()
            .filter(|(_, scans)| scans.is_empty());
        matrices.push(how.gather(&table.matrices[0], own.shape.1, &made.scans));
        sources.push(RowSource {
            name: Some(made.name.clone()),
            shape: (made.scans.len(), own.shape.1),
            absent: absent.map(|(row, _)| row).collect(),
            ..own.clone()
        });
    }
    let counted = how.repeats() && how.weight == Weight::Sample;
    let sample = || Some(SAMPLE.to_string());
    let every_row = how.repeats() && !counted;
    let partitions = joined.rows.iter().map(|row| parts[row.sample].clone());
    let mut warnings = tables
        .iter()
        .flat_map(|table| table.read.warnings.clone())
        .collect::<Vec<_>>();
    warnings.extend(joined.drawn.clone());
    Ok(FileRows {
        rows: DatasetRows {
            name: dataset.into(),
            sources,
            partitions: Partitions::Named(partitions.collect()),
            sample_ids: Some(joined.rows.iter().map(|row| json!(row.name)).collect()),
            targets: targets.values().map(spread).collect(),
            metadata: cells,
            task_type,
            independent_unit_ids: counted.then(sample).flatten(),
            repetition: every_row.then(|| Declared::As(SAMPLE.into())),
            aggregate: every_row.then(|| {
                Declared::As(RowAggregate {
                    column: SAMPLE.into(),
                    ..Default::default()
                })
            }),
            ..Default::default()
        },
        matrices,
        warnings,
    })
}
