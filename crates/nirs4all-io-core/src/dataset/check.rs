// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The entry check: a dataset that passed it needs no other one. Each number is read once.
use std::collections::HashSet;
use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

use dag_ml_data_core::{Codes, CoordinatorRelationSet, Matrix, NameList, Shared, NONE};

use super::check_rows::check_rows;
use super::check_source::check_source;
use super::types::*;
use crate::dataset_item::check_infinite;
use crate::public_dataset::is_reserved;

/// A dataset that passed the entry check. Nothing else can make one. A clone shares it.
#[derive(Clone)]
pub struct CheckedDataset(pub(super) Arc<Checked>);

pub(super) struct Checked {
    pub data: Dataset,
    warnings: Vec<String>,
    scans: Vec<Scan>,
    /// The digest of each source. The datasets that have the same source share it.
    pub digests: Vec<Arc<OnceLock<Digest>>>,
    pub numbers: OnceLock<Digest>,
    pub whole: OnceLock<Digest>,
    pub relations: OnceLock<Shared<CoordinatorRelationSet>>,
}

impl Deref for CheckedDataset {
    type Target = Dataset;
    fn deref(&self) -> &Dataset {
        &self.0.data
    }
}

impl fmt::Debug for CheckedDataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl Dataset {
    /// Check the whole dataset. The rows without a group get one, and labels that say nothing (folds
    /// without a name, copies of no row, origins that are the rows themselves) go.
    ///
    /// # Errors
    /// What is wrong, for the user.
    pub fn check(self) -> Result<CheckedDataset> {
        checked(self, None)
    }
}

impl CheckedDataset {
    /// Check this dataset after a change of its rows, its labels or its sources. The blocks of
    /// numbers that it still has are not read again.
    ///
    /// # Errors
    /// Those of [`Dataset::check`].
    pub fn changed(&self, data: Dataset) -> Result<Self> {
        checked(data, Some(&self.0))
    }

    /// What this check has to tell the user.
    pub fn warnings(&self) -> &[String] {
        &self.0.warnings
    }

    /// The number of cells without a value in a source, for the rows that it has.
    pub fn missing(&self, source: usize) -> usize {
        let source = &self.sources[source];
        let lines = (0..source.rows()).filter_map(|row| source.line(row));
        if let Values::Table(columns) = &source.values {
            let empty = |line: usize| columns.iter().filter(|cells| !cells.has(line)).count();
            return lines.map(empty).sum();
        }
        let missing = self.0.missing_by_line(&source.values);
        if missing.is_empty() {
            return 0;
        }
        let count = |lines: &[u32]| lines.iter().map(|count| *count as usize).sum::<usize>();
        match &source.values {
            Values::Series(series) => lines
                .map(|line| count(&missing[series.observations(line)]))
                .sum(),
            _ => lines.map(|line| missing[line] as usize).sum(),
        }
    }
}

/// A block that was read, and the number of cells without a value in each of its lines: an empty
/// list when every cell has one.
#[derive(Clone)]
struct Scan {
    block: Matrix,
    missing: Arc<[u32]>,
}

impl Scan {
    fn of(block: &Matrix) -> Result<Self> {
        let (mut missing, mut infinite) = (Vec::new(), 0);
        for (line, cells) in block.iter().enumerate() {
            let special = cells.iter().filter(|cell| !cell.is_finite()).count();
            if special == 0 {
                continue;
            }
            let empty = cells.iter().filter(|cell| cell.is_nan()).count();
            infinite += special - empty;
            if empty > 0 {
                missing.resize(block.len(), 0);
                missing[line] = empty as u32;
            }
        }
        check_infinite(infinite)?;
        Ok(Self {
            block: block.clone(),
            missing: missing.into(),
        })
    }
}

impl Checked {
    fn scan(&self, block: &Matrix) -> Option<&Scan> {
        self.scans
            .iter()
            .find(|scan| same_block(&scan.block, block))
    }

    /// The cells without a value in each line of all the blocks, or nothing when there are none.
    fn missing_by_line(&self, values: &Values) -> Vec<u32> {
        let blocks = blocks(values).iter();
        let scans = blocks.filter_map(|block| self.scan(block));
        let scans = scans.collect::<Vec<_>>();
        if scans.iter().all(|scan| scan.missing.is_empty()) {
            return Vec::new();
        }
        let mut lines = Vec::new();
        for scan in scans {
            let end = lines.len() + scan.block.len();
            lines.extend_from_slice(&scan.missing);
            lines.resize(end, 0);
        }
        lines
    }
}

fn blocks(values: &Values) -> &[Matrix] {
    match values {
        Values::Numbers(parts) => parts.blocks(),
        Values::Series(series) => series.points.blocks(),
        Values::Table(_) => &[],
    }
}

/// Whether both are the same lines in memory.
fn same_block(one: &Matrix, other: &Matrix) -> bool {
    one.len() == other.len() && std::ptr::eq(one.values(), other.values())
}

/// Whether both sources hold the same numbers for the same rows, as far as the memory shows it.
fn same_numbers(one: &Source, other: &Source) -> bool {
    let sizes = |source: &Source| source.axes.iter().map(|axis| axis.size).collect::<Vec<_>>();
    let same_blocks = |one: &Parts, other: &Parts| {
        let (one, other) = (one.blocks(), other.blocks());
        let pairs = || one.iter().zip(other);
        one.len() == other.len() && pairs().all(|(one, other)| same_block(one, other))
    };
    let same_values = match (&one.values, &other.values) {
        (Values::Numbers(one), Values::Numbers(other)) => same_blocks(one, other),
        (Values::Series(one), Values::Series(other)) => {
            same_blocks(&one.points, &other.points)
                && Arc::ptr_eq(&one.offsets, &other.offsets)
                && match (&one.times, &other.times) {
                    (Some(one), Some(other)) => std::ptr::eq(&**one, &**other),
                    (one, other) => one.is_none() && other.is_none(),
                }
        }
        (Values::Table(one), Values::Table(other)) => Arc::ptr_eq(one, other),
        _ => false,
    };
    same_values && one.places == other.places && sizes(one) == sizes(other)
}

fn checked(mut data: Dataset, before: Option<&Checked>) -> Result<CheckedDataset> {
    if data.name.trim().is_empty() {
        return Err("Unsupported multimodal dataset schema/name".into());
    }
    for (_, column) in data.declared.given() {
        if !data.metadata.contains_key(column) {
            return Err(format!("No metadata column {column:?} in the dataset"));
        }
    }
    check_sources(&data.sources, data.len())?;
    for (name, domain) in &data.domains {
        check_domain(name, domain)?;
    }
    let of_domains = data.domains.values().flat_map(|domain| &domain.sources);
    let every = data.sources.iter().chain(of_domains);
    let scan = |block| match before.and_then(|before| before.scan(block)) {
        Some(known) => Ok(known.clone()),
        None => Scan::of(block),
    };
    let scans = every.flat_map(|source| blocks(&source.values)).map(scan);
    let scans = scans.collect::<Result<_>>()?;
    check_target(&data)?;
    for (name, cells) in &data.metadata {
        check_metadata(name, cells, data.len())?;
    }
    let warnings = check_rows(&mut data)?;

    let digest = |source: &Source| {
        let before = before?;
        let mut known = before.data.sources.iter().zip(&before.digests);
        let (_, digest) = known.find(|(known, _)| same_numbers(known, source))?;
        Some(Arc::clone(digest))
    };
    let digests = data
        .sources
        .iter()
        .map(|source| digest(source).unwrap_or_default());
    Ok(CheckedDataset(Arc::new(Checked {
        digests: digests.collect(),
        data,
        warnings,
        scans,
        numbers: OnceLock::new(),
        whole: OnceLock::new(),
        relations: OnceLock::new(),
    })))
}

fn check_sources(sources: &[Source], rows: usize) -> Result<()> {
    if sources.is_empty() {
        return Err("Named sources required".into());
    }
    let mut names = HashSet::new();
    for source in sources {
        if source.name.trim().is_empty() {
            return Err(match source.values {
                Values::Series(_) => "Ragged source name required".into(),
                _ => "Source name required".into(),
            });
        }
        if !names.insert(&source.name) {
            return Err("Duplicate source names".into());
        }
        check_source(source, rows)?;
    }
    Ok(())
}

fn check_domain(name: &str, domain: &Domain) -> Result<()> {
    let rows = domain.names.len();
    let origins = domain.origins.rows();
    if rows == 0
        || distinct(domain.names.iter().map(|name| &**name)).is_err()
        || origins.len() != rows
        || origins.contains(&NONE)
        || domain.sources.iter().any(|source| source.rows() != rows)
    {
        return Err(format!("invalid reference domain `{name}`"));
    }
    check_sources(&domain.sources, rows)
}

fn check_target(data: &Dataset) -> Result<()> {
    let Some(target) = &data.target else {
        return Ok(());
    };
    distinct(target.names.iter().map(|name| &**name))
        .map_err(|why| format!("target_names: {why}"))?;
    // The user can name the outputs before they are measured.
    let named = target.names_from == NamesFrom::User && !target.names.is_empty();
    if target.columns.is_empty() && named {
        return Ok(());
    }
    if target.columns.is_empty() || target.columns.iter().any(|cells| cells.len() != data.len()) {
        return Err(
            "Target shape mismatch: y needs one row per sample and at least one target".into(),
        );
    }
    if target.names.len() != target.columns.len() {
        return Err("target_names mismatch".into());
    }
    let mut columns = target.columns.iter();
    columns.try_for_each(|cells| check_target_cells(cells, data))
}

fn check_target_cells(cells: &Column, data: &Dataset) -> Result<()> {
    let labels = "Class labels are text or int64. Write true/false as text, or as 0 and 1";
    match cells {
        Column::Numbers(cells, whole) => {
            if cells.iter().any(|cell| cell.is_infinite()) {
                return Err("Public dataset transport requires finite target values".into());
            }
            if data.task != Some(Task::Classification) {
                return check_whole("target", cells, *whole);
            }
            let mut known = cells.iter().filter(|cell| !cell.is_nan());
            if known.clone().any(|cell| cell.fract() != 0.0) {
                return Err(labels.into());
            }
            match known.find(|cell| cell.abs() > LARGEST_WHOLE) {
                Some(label) => Err(format!("class label {label} is not exact in every language: the largest is 9007199254740991")),
                None => Ok(()),
            }
        }
        Column::Text(cells) => {
            if data.task == Some(Task::Regression) {
                return Err("Text targets need task_type: classification".into());
            }
            match first_blank(cells) {
                Some(row) => Err(format!("Row {} has an empty class label. Set target_mask to false if the label is missing", data.rows.names[row])),
                None => Ok(()),
            }
        }
        Column::Bools(_) | Column::Mixed(_) => Err(labels.into()),
    }
}

fn check_metadata(name: &str, cells: &Column, rows: usize) -> Result<()> {
    if name.trim().is_empty() {
        return Err("metadata column names must be non-empty".into());
    }
    if is_reserved(name) {
        return Err(format!(
            "metadata column '{name}' has a reserved name; rename the column"
        ));
    }
    if cells.len() != rows {
        return Err(format!(
            "metadata column '{name}' needs one value for each of the {rows} samples"
        ));
    }
    let known = match cells {
        Column::Numbers(cells, whole) => {
            check_whole("metadata", cells, *whole)?;
            !cells.iter().any(|cell| cell.is_infinite())
        }
        Column::Bools(_) => true,
        Column::Text(cells) => first_blank(cells).is_none(),
        Column::Mixed(cells) => cells.iter().all(|cell| match cell {
            Cell::Text(text) => !text.trim().is_empty(),
            Cell::Number(number, _) => number.is_finite(),
            Cell::Bool(_) | Cell::None => true,
        }),
    };
    if !known {
        return Err(format!(
            "metadata column '{name}' accepts text, numbers, booleans or null; an empty text is null"
        ));
    }
    Ok(())
}

/// Refuse whole numbers of the user that 64 bits can round. `label` says what they are.
pub(super) fn check_whole(label: &str, cells: &[f64], whole: Whole) -> Result<()> {
    if whole && cells.iter().any(|cell| cell.abs() > LARGEST_WHOLE) {
        return Err(format!("The {label} values have integers above 2**53 - 1, which a number of 64 bits can round. Write names of classes, groups or samples as text"));
    }
    Ok(())
}

/// Check that each name is a text and is there once.
pub(super) fn distinct<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let mut seen = HashSet::new();
    for name in names {
        if name.trim().is_empty() {
            return Err(format!("Nonempty string identities required, got {name:?}"));
        }
        if !seen.insert(name) {
            return Err(format!("Duplicate identities: '{name}'"));
        }
    }
    Ok(())
}

/// The first row of each word, or [`NONE`] for a word that no row has.
pub(super) fn first_rows(codes: &Codes) -> Vec<u32> {
    let mut first = vec![NONE; codes.words().len()];
    for (row, code) in (0..).zip(codes.rows()) {
        if let Some(first) = first
            .get_mut(*code as usize)
            .filter(|first| **first == NONE)
        {
            *first = row;
        }
    }
    first
}

/// The first row with a blank text.
pub(super) fn first_blank(codes: &Codes) -> Option<usize> {
    let words = codes.words().iter().zip(first_rows(codes));
    let blank = words.filter(|(word, row)| *row != NONE && word.trim().is_empty());
    blank.map(|(_, row)| row as usize).min()
}

/// The places of the rows of a dataset in a source that has its own names. With `strict`, the
/// source has every row.
///
/// # Errors
/// When the source repeats a name, has a row that the dataset does not have, or misses one under
/// `strict`.
pub fn align(
    source: &NameList<SampleName>,
    rows: &NameList<SampleName>,
    strict: bool,
) -> Result<Places> {
    if let Some(name) = source.repeated() {
        return Err(format!("Duplicate identities: '{name}'"));
    }
    if source == rows {
        return Ok(Places::Same);
    }
    let lines = source.iter().zip(0..);
    let lines = lines.collect::<std::collections::HashMap<_, u32>>();
    let line = |name: &SampleName| lines.get(name).copied().unwrap_or(NONE);
    let places = rows.iter().map(line).collect::<Vec<_>>();
    let found = places.iter().filter(|place| **place != NONE).count();
    if found != source.len() || strict && source.len() != rows.len() {
        let lacks = |one: &NameList<SampleName>, other: &NameList<SampleName>| {
            let known = other.iter().collect::<HashSet<_>>();
            let names = one.iter().filter(|name| !known.contains(name));
            let mut names = names
                .map(|name| name.as_str().to_owned())
                .collect::<Vec<_>>();
            names.sort();
            names
        };
        return Err(format!(
            "Source identity alignment mismatch: missing={:?}, extra={:?}",
            lacks(rows, source),
            lacks(source, rows)
        ));
    }
    Ok(Places::of(places))
}

#[cfg(test)]
#[path = "check_tests.rs"]
mod tests;
