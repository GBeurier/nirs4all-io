// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The rows of a dataset that was read from files, as [`DatasetRows`] and one matrix for each source.
//!
//! The columns are those of the training file. A partition with the same bands in another order or
//! with more of them is read by their names, as new rows are, and a missing band is refused.
use std::borrow::Cow;

use dag_ml_data_core::{Codes, Matrix};
use indexmap::{IndexMap, IndexSet};
use serde_json::{json, Map, Value};

use crate::bands::{partition_columns, FileBands};
use crate::dataset::{one_kind, Column, GivenFold, GivenPartitions, GivenRows, Parts, Read};
use crate::dataset_rows::{
    DatasetRows, IdentityColumns, Partitions, RowAggregate, RowFold, RowSource,
};
use crate::materialize::frame::{self, metadata_cell_value, Cell};
use crate::materialize::loaders::is_wavelength;
use crate::materialize::package::{
    DatasetPackage, FeatureMatrix, MetadataTable, PackagePartition, PayloadBlock, TargetTable,
    WeightsVector,
};
use crate::materialize::projection::target_string;
use crate::pyfmt::py_float_repr;
use crate::row_settings::Declared;

type Result<T> = std::result::Result<T, String>;

const PARTITIONS: [&str; 4] = ["train", "val", "test", "predict"];
/// The metadata column with the weights of a file.
const WEIGHTS: &str = "__sample_weight__";

/// The rows of some files, with the values of each source, row by row. NaN is a missing cell.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FileRows {
    pub rows: DatasetRows,
    pub matrices: Vec<Vec<f64>>,
    pub warnings: Vec<String>,
}

impl FileRows {
    /// The rows with typed columns, and the warnings.
    ///
    /// # Errors
    /// For a cell that no column holds.
    pub fn given(self) -> Result<(GivenRows, Vec<String>)> {
        let sources = self.rows.sources.iter().zip(self.matrices);
        let numbers = sources
            .map(|(source, cells)| Matrix::new(cells, source.shape.0).map(Parts::from))
            .collect();
        Ok((self.rows.given(numbers)?, self.warnings))
    }
}

/// One partition of a package with rows.
struct Part<'a> {
    name: &'a str,
    size: usize,
    sources: Vec<(&'a str, &'a FeatureMatrix)>,
    targets: Option<&'a TargetTable>,
    metadata: Option<&'a MetadataTable>,
    weights: Option<&'a WeightsVector>,
}

impl<'a> Part<'a> {
    fn new(name: &'a str, part: &'a PackagePartition) -> Self {
        let mut read = Self {
            name,
            size: part.n_samples,
            sources: vec![],
            targets: None,
            metadata: None,
            weights: None,
        };
        for (_, payload) in &part.payloads {
            match payload {
                PayloadBlock::FeatureMatrix(matrix) => {
                    read.sources.push((&matrix.source_id, matrix))
                }
                PayloadBlock::TargetTable(table) => read.targets = Some(table),
                PayloadBlock::MetadataTable(table) => read.metadata = Some(table),
                PayloadBlock::Weights(weights) => read.weights = Some(weights),
                _ => {}
            }
        }
        read
    }

    /// The columns of a source in its file, before a policy for missing values removed some.
    fn bands(&self, source: usize, findings: &IndexMap<String, Value>) -> FileBands {
        let (id, matrix) = self.sources[source];
        let found = findings.get(id).unwrap_or(&Value::Null);
        let removed = found["removed_columns"].as_array().into_iter().flatten();
        let removed =
            removed.filter_map(|entry| Some((entry[0].as_u64()? as usize, entry[1].as_str()?)));
        let removed = removed.collect::<IndexMap<_, _>>();
        let width = found["width"]
            .as_u64()
            .map_or(matrix.headers.len(), |width| width as usize);
        let mut left = matrix.headers.iter();
        let names = (0..width).filter_map(|place| match removed.get(&place) {
            Some(name) => Some(name.to_string()),
            None => left.next().cloned(),
        });
        let mut names = names.collect::<Vec<_>>();
        // A declared wavelength takes precedence. Otherwise keep the original labels,
        // including digits and leading zeros.
        let axis = matrix.axes.iter().find(|axis| !axis["unit"].is_null());
        let positions = axis
            .filter(|axis| removed.is_empty() && axis["unit"].as_str().is_some_and(is_wavelength))
            .and_then(|axis| axis["coordinates"].as_array());
        if let Some(values) = positions {
            let position = |v: &Value| v.as_f64().map(py_float_repr);
            if let Some(labels) = values.iter().map(position).collect() {
                names = labels;
            }
        }
        // A first row that looks like a sample names no bands, unless the user declares that it does.
        let sample = &found["first_row_looks_like_a_sample"];
        let named =
            matrix.feature_names.is_some() && (sample.is_null() || sample["declared"] == true);
        FileBands {
            names,
            named,
            counted: found["counted"] == true,
            unit: (axis.is_some() && named).then(|| matrix.header_unit.clone()),
            removed: removed.into_keys().collect(),
        }
    }

    /// The targets of the partition and the place of each target of `labels` in them, or none for a
    /// partition without targets.
    fn target_columns(
        &self,
        labels: &Labels<'_>,
        warnings: &mut Vec<String>,
    ) -> Result<Option<(&'a TargetTable, Vec<usize>)>> {
        let (origin, first) = (labels.table, labels.origin);
        let headers = &origin.headers;
        let Some(table) = self.targets else {
            return Ok(None);
        };
        let names = &table.headers;
        let detail = || {
            format!(
                "The {} data has the targets {} and the {first} data has {}",
                self.name,
                listed(names),
                listed(headers)
            )
        };
        let disjoint = !origin.numbered
            && !table.numbered
            && names.len() == headers.len()
            && !names.iter().any(|name| headers.contains(name));

        let wanted = if origin.numbered { &[][..] } else { headers };
        let columns = if disjoint {
            warnings.push(format!("{}. They are paired by position.", detail()));
            (0..names.len()).collect()
        } else {
            let given = if table.numbered { &[][..] } else { names };
            crate::training_record::target_columns(
                wanted,
                headers.len(),
                given,
                names.len(),
                table.counted,
                warnings,
            )
            .map_err(|_| detail())?
        };
        if table.matrix.n_rows != self.size {
            return Err(format!(
                "The {} data has {} rows of targets for {} samples",
                self.name, table.matrix.n_rows, self.size
            ));
        }
        Ok(Some((table, columns)))
    }

    /// The cells of each target column in the order of `labels`.
    fn target_cells(
        &self,
        labels: &Labels<'_>,
        warnings: &mut Vec<String>,
    ) -> Result<Vec<Vec<Value>>> {
        let Some((table, columns)) = self.target_columns(labels, warnings)? else {
            let width = labels.table.headers.len();
            return Ok(vec![vec![Value::Null; self.size]; width]);
        };
        let whole = has_whole_numbers(table);
        let cell = |row: usize, column: usize| match (
            table.kinds[column],
            target_number(table, row, column),
        ) {
            (2, _) => json!(target_string(table, row, column)),
            (_, Some(value)) if whole => json!(value as i64),
            (_, value) => json!(value),
        };
        Ok(columns
            .into_iter()
            .map(|column| (0..self.size).map(|row| cell(row, column)).collect())
            .collect())
    }

    /// The metadata columns and the weights.
    fn metadata_cells(&self) -> Result<Vec<(String, Vec<Value>)>> {
        let mut columns = Vec::new();
        for column in self
            .metadata
            .into_iter()
            .flat_map(|table| &table.frame.columns)
        {
            let cells = column.values.iter().enumerate();
            columns.push((
                column.name.clone(),
                cells
                    .map(|(row, cell)| metadata_cell_value(column, row, cell))
                    .collect(),
            ));
        }
        if let Some(weights) = self.weights {
            let cells = weights.values.iter().zip(&weights.validity);
            columns.push((
                WEIGHTS.into(),
                cells
                    .map(|(weight, valid)| json!(valid.then_some(*weight)))
                    .collect(),
            ));
        }
        self.check_metadata(columns)
    }

    /// The metadata columns and the weights, as the files hold them.
    fn metadata_reads(&self) -> Result<Vec<(String, Vec<Read<'a>>)>> {
        let columns = self
            .metadata
            .into_iter()
            .flat_map(|table| &table.frame.columns);
        let mut columns = columns
            .map(|column| {
                let cells = column.values.iter().enumerate();
                let cells = cells.map(|(row, cell)| read_cell(column, row, cell));
                (column.name.clone(), cells.collect::<Vec<_>>())
            })
            .collect::<Vec<_>>();
        if let Some(weights) = self.weights {
            let cells = weights.values.iter().zip(&weights.validity);
            let cells = cells.map(|(weight, valid)| match valid {
                true => Read::Number(*weight),
                false => Read::None,
            });
            columns.push((WEIGHTS.into(), cells.collect()));
        }
        self.check_metadata(columns)
    }

    fn check_metadata<T>(&self, columns: Vec<(String, Vec<T>)>) -> Result<Vec<(String, Vec<T>)>> {
        match columns.iter().all(|(_, cells)| cells.len() == self.size) {
            true => Ok(columns),
            false => Err(format!(
                "The metadata or the weights of the {} data have other rows than its samples",
                self.name
            )),
        }
    }
}

/// [`metadata_cell_value`] without a copy of the texts.
fn read_cell<'a>(column: &'a frame::Column, row: usize, cell: &'a Cell) -> Read<'a> {
    match cell {
        Cell::Bool(cell) => Read::Bool(*cell),
        Cell::Int(cell) => Read::Whole((*cell).into()),
        Cell::Float(cell) if cell.is_finite() => Read::Number(*cell),
        Cell::Str(cell) => {
            let number = column.numeric_text_at(row).then(|| cell.parse::<u64>());
            match number {
                Some(Ok(number)) => Read::Whole(number.into()),
                _ => Read::Text(cell),
            }
        }
        Cell::Float(_) | Cell::Na => Read::None,
    }
}

fn target_number(table: &TargetTable, row: usize, column: usize) -> Option<f64> {
    let place = row * table.matrix.n_cols + column;
    table.matrix.validity[place].then(|| table.matrix.data[place])
}

/// Whether all the targets are whole numbers. They stay so: a model then predicts 7, not 7.0.
fn has_whole_numbers(table: &TargetTable) -> bool {
    let matrix = &table.matrix;
    let whole = |cell: &f64| cell.fract() == 0.0 && cell.abs() <= 9_007_199_254_740_992.0;
    !table.kinds.contains(&2)
        && matrix.validity.iter().all(|valid| *valid)
        && matrix.data.iter().all(whole)
}

/// Names as a user reads them in a message.
fn listed(names: &[impl AsRef<str>]) -> String {
    let names = names
        .iter()
        .map(|name| crate::pyfmt::py_repr_str(name.as_ref()));
    format!("[{}]", names.collect::<Vec<_>>().join(", "))
}

/// Whether a source has the name that a key of a configuration gives it, as `train_x` or `test_x_2`.
fn is_key(name: &str) -> bool {
    let rest = ["train_x", "val_x", "test_x"]
        .iter()
        .find_map(|key| name.strip_prefix(key));
    rest.is_some_and(|rest| {
        let digits = rest.strip_prefix('_').unwrap_or_default();
        rest.is_empty() || !digits.is_empty() && digits.bytes().all(|digit| digit.is_ascii_digit())
    })
}

/// The partitions with rows, in the order train, val, test, predict.
fn parts(package: &DatasetPackage) -> Result<Vec<Part<'_>>> {
    let parts = PARTITIONS
        .iter()
        .filter_map(|name| Some(Part::new(name, package.partitions.get(*name)?)));
    let parts = parts
        .filter(|part| !part.sources.is_empty())
        .collect::<Vec<_>>();
    match parts.is_empty() {
        true => Err("The dataset has no spectra".into()),
        false => Ok(parts),
    }
}

/// The columns of each source in the first partition.
fn trained_bands(parts: &[Part<'_>], package: &DatasetPackage) -> Vec<FileBands> {
    let first = &parts[0];
    let sources = 0..first.sources.len();
    sources
        .map(|source| first.bands(source, &package.findings))
        .collect()
}

/// For each partition, where each source of the first one is in it, and the places of its columns.
fn paired_columns(
    parts: &[Part<'_>],
    trained: &[FileBands],
    package: &DatasetPackage,
    warnings: &mut Vec<String>,
) -> Result<Vec<Vec<(usize, Vec<usize>)>>> {
    let first = &parts[0];
    let ids = first
        .sources
        .iter()
        .map(|(id, _)| *id)
        .collect::<IndexSet<_>>();
    let mut paired = Vec::with_capacity(parts.len());
    for part in parts {
        let given = part
            .sources
            .iter()
            .map(|(id, _)| *id)
            .collect::<IndexSet<_>>();
        if part.sources.len() != first.sources.len() {
            return Err(format!(
                "The {} data has {} sources and the {} data has {}",
                part.name,
                part.sources.len(),
                first.name,
                first.sources.len()
            ));
        }
        if part
            .sources
            .iter()
            .any(|(_, matrix)| !matrix.processings.is_empty())
        {
            return Err(format!("The {} data has several processings of its spectra, and a SpectroDataset has one matrix for each source: load target='dataset_package'", part.name));
        }
        let same = given.len() == ids.len() && given.iter().all(|id| ids.contains(id));
        if given.len() < part.sources.len() || !same && given.iter().any(|id| ids.contains(id)) {
            let own = part.sources.iter().map(|(id, _)| id).collect::<Vec<_>>();
            let trained = first.sources.iter().map(|(id, _)| id).collect::<Vec<_>>();
            return Err(format!("The {} data has the sources {} and the {} data has {}. Give the same names, or names that have nothing in common.", part.name, listed(&own), first.name, listed(&trained)));
        }
        let mut places = Vec::with_capacity(ids.len());
        for (source, id) in ids.iter().enumerate() {
            let slot = if same {
                given.get_index_of(id).unwrap_or(source)
            } else {
                source
            };
            let (name, block) = part.sources[slot];
            let signals = [&first.sources[source].1.signal_type, &block.signal_type];
            let mut signals = signals.into_iter().flatten().collect::<Vec<_>>();
            signals.sort();
            signals.dedup();
            if signals.len() > 1 {
                return Err(format!(
                    "The source '{name}' has another signal in the {} data than in the {} data: {}",
                    part.name,
                    first.name,
                    listed(&signals)
                ));
            }
            let matrix = &block.matrix;
            if matrix.n_rows != part.size {
                return Err(format!(
                    "The source '{name}' has {} rows for {} samples",
                    matrix.n_rows, part.size
                ));
            }
            let (columns, found) =
                partition_columns(&trained[source], &part.bands(slot, &package.findings), name)?;
            warnings.extend(found);
            places.push((slot, columns));
        }
        paired.push(places);
    }
    Ok(paired)
}

/// The targets of the first partition that has some.
struct Labels<'a> {
    table: &'a TargetTable,
    /// The name of this partition.
    origin: &'a str,
    /// The last partition with targets.
    last: &'a str,
    /// The type of the numbers, when all the partitions have the same.
    dtype: Option<String>,
}

fn labels<'a>(parts: &[Part<'a>]) -> Result<Option<Labels<'a>>> {
    let mut labelled = parts
        .iter()
        .filter_map(|part| Some((part.name, part.targets?)));
    let Some((origin, table)) = labelled.next() else {
        return Ok(None);
    };
    let last = labelled.clone().next_back();
    if origin != "train" && parts.iter().any(|part| part.name == "train") {
        return Err(format!("The {origin} data has targets and the training data has none. Give the targets of the training, or test data only."));
    }
    let dtype = &table.matrix.precision.source_dtype;
    let same = labelled.all(|(_, other)| other.matrix.precision.source_dtype == *dtype);
    Ok(Some(Labels {
        table,
        origin,
        last: last.map_or(origin, |(name, _)| name),
        dtype: dtype.clone().filter(|_| same),
    }))
}

/// What the files declare, without the cells of the rows.
fn settings(
    package: &DatasetPackage,
    parts: &[Part<'_>],
    trained: &[FileBands],
    labels: Option<&Labels<'_>>,
) -> Result<DatasetRows> {
    let first = &parts[0];
    let count = parts.iter().map(|part| part.size).sum::<usize>();
    let aggregate = package.aggregate.as_ref();
    if let Some(aggregate) = aggregate {
        aggregate
            .refuse_other_threshold()
            .map_err(|error| error.message)?;
    }
    let own_names = !first.sources.iter().all(|(id, _)| is_key(id));
    let source = |(source, bands): (usize, &FileBands)| {
        let (id, matrix) = first.sources[source];
        RowSource {
            name: own_names.then(|| id.to_string()),
            shape: (count, matrix.headers.len()),
            counted: bands.counted,
            headers: bands.named.then(|| matrix.headers.clone()),
            unit: bands.unit.clone(),
            signal: matrix.signal_type.clone(),
            absent: Vec::new(),
        }
    };
    let identity = &package.identity;
    let (mut target_names, mut target_dtype) = (Vec::new(), None);
    if let Some(labels) = labels {
        target_dtype.clone_from(&labels.dtype);
        if !labels.table.numbered {
            target_names.clone_from(&labels.table.headers);
        }
    }
    Ok(DatasetRows {
        name: package.name.clone(),
        sources: trained.iter().enumerate().map(source).collect(),
        target_dtype,
        target_names,
        counted_targets: labels.is_some_and(|labels| labels.table.counted),
        folds_by_row: !package.folds.is_empty(),
        task_type: Some(package.task_type.clone())
            .filter(|task| !task.is_empty() && task != "auto"),
        identity: IdentityColumns {
            sample_id: identity.sample_id.clone(),
            observation_id: identity.observation_id.clone(),
            group_id: identity.group_id.clone(),
            repetition_id: identity.repetition_id.clone(),
        },
        repetition: package.repetition.clone().map(Declared::As),
        aggregate: aggregate.map(|aggregate| {
            Declared::As(RowAggregate {
                column: aggregate.by.clone().unwrap_or_default(),
                method: Some(aggregate.method.value().into()),
                exclude_outliers: aggregate.exclude_outliers,
            })
        }),
        ..Default::default()
    })
}

/// The rows of the partitions of a package, in the order train, val, test, predict.
///
/// # Errors
/// When two partitions have other sources, other targets, another signal, when one lacks a band
/// of the first one, or when the outliers of a sample have another threshold than 0.95.
pub fn file_rows(package: &DatasetPackage) -> Result<FileRows> {
    let mut warnings = Vec::new();
    let parts = parts(package)?;
    let trained = trained_bands(&parts, package);
    let paired = paired_columns(&parts, &trained, package, &mut warnings)?;
    let mut matrices = vec![Vec::new(); trained.len()];
    for (part, places) in parts.iter().zip(&paired) {
        for (values, (slot, columns)) in matrices.iter_mut().zip(places) {
            let matrix = &part.sources[*slot].1.matrix;
            values.reserve_exact(matrix.n_rows * columns.len());
            for row in 0..matrix.n_rows {
                let start = row * matrix.n_cols;
                let cell = |column: &usize| {
                    if matrix.validity[start + column] {
                        matrix.data[start + column]
                    } else {
                        f64::NAN
                    }
                };
                values.extend(columns.iter().map(cell));
            }
        }
    }

    let count = parts.iter().map(|part| part.size).sum::<usize>();
    let labels = labels(&parts)?;
    let mut targets = Vec::new();
    if let Some(labels) = &labels {
        targets = vec![Vec::new(); labels.table.headers.len()];
        for part in &parts {
            let cells = part.target_cells(labels, &mut warnings)?;
            for (cells, more) in targets.iter_mut().zip(cells) {
                cells.extend(more);
            }
            if part.name == labels.last {
                break;
            }
        }
        // Beside a decimal number or a missing one, no number is a class number.
        let cells = || targets.iter().flatten();
        if !cells().any(Value::is_string) && !cells().all(Value::is_i64) {
            for cell in targets.iter_mut().flatten() {
                *cell = json!(cell.as_f64());
            }
        }
    }

    let mut metadata = Map::new();
    let tables = parts
        .iter()
        .map(Part::metadata_cells)
        .collect::<Result<Vec<_>>>()?;
    if let Some(last) = tables.iter().rposition(|table| !table.is_empty()) {
        let names = tables
            .iter()
            .flatten()
            .map(|(name, _)| name)
            .collect::<IndexSet<_>>();
        for name in names {
            let mut cells = Vec::with_capacity(count);
            for (part, table) in parts.iter().zip(&tables[..=last]) {
                match table.iter().find(|(own, _)| own == name) {
                    Some((_, own)) => cells.extend(own.iter().cloned()),
                    None => cells.resize(cells.len() + part.size, Value::Null),
                }
            }
            metadata.insert(name.clone(), json!(cells));
        }
    }

    let partitions = parts
        .iter()
        .flat_map(|part| std::iter::repeat_n(part.name.to_string(), part.size));
    let numbers = |rows: &[i64]| rows.iter().map(|row| json!(row)).collect::<Vec<_>>();
    let folds = package.folds.iter();
    let folds = folds.map(|(train, held)| RowFold::Pair(numbers(train), numbers(held)));
    Ok(FileRows {
        rows: DatasetRows {
            partitions: Partitions::Named(partitions.collect()),
            targets,
            metadata,
            folds: folds.collect(),
            ..settings(package, &parts, &trained, labels.as_ref())?
        },
        matrices,
        warnings,
    })
}

/// [`file_rows`] with typed columns, and its warnings. The numbers of a partition are moved, and
/// copied only when its columns are not those of the first one.
///
/// # Errors
/// Those of [`file_rows`].
pub fn given_files(mut package: DatasetPackage) -> Result<(GivenRows, Vec<String>)> {
    let mut warnings = Vec::new();
    let parts = parts(&package)?;
    let trained = trained_bands(&parts, &package);
    let paired = paired_columns(&parts, &trained, &package, &mut warnings)?;
    let labels = labels(&parts)?;
    let targets = match &labels {
        Some(labels) => typed_targets(&parts, labels, &mut warnings)?,
        None => Vec::new(),
    };
    let metadata = typed_metadata(&parts)?;
    let names = parts
        .iter()
        .flat_map(|part| std::iter::repeat_n(Some(part.name), part.size));
    let partitions = GivenPartitions::Named(Codes::of(names));
    let settings = settings(&package, &parts, &trained, labels.as_ref())?;
    let names = parts.iter().map(|part| part.name.to_owned());
    let names = names.collect::<Vec<_>>();

    let mut blocks = vec![Vec::new(); trained.len()];
    for (name, places) in names.iter().zip(paired) {
        let payloads = package.partitions[name.as_str()].payloads.iter_mut();
        let matrices = payloads.filter_map(|(_, payload)| match payload {
            PayloadBlock::FeatureMatrix(block) => Some(&mut block.matrix),
            _ => None,
        });
        let mut matrices = matrices.collect::<Vec<_>>();
        for (blocks, (slot, columns)) in blocks.iter_mut().zip(places) {
            blocks.extend(numbers(matrices[slot], &columns));
        }
    }
    let side = |rows: &[i64]| {
        let rows = rows.iter().map(|row| *row as f64);
        Column::Numbers(rows.collect::<Vec<_>>().into(), true)
    };
    let folds = package.folds.iter().map(|(train, held)| GivenFold {
        id: None,
        train: side(train),
        validation: side(held),
        repetition: 0,
    });
    let blocks = blocks.into_iter().map(|blocks| Some(Parts::new(blocks)));
    let rows = GivenRows {
        partitions,
        targets,
        metadata,
        folds: folds.collect(),
        ..settings.given(blocks.collect())?
    };
    Ok((rows, warnings))
}

/// The numbers of a partition, where NaN is a missing cell, or none without rows.
fn numbers(read: &mut frame::Matrix, columns: &[usize]) -> Option<Matrix> {
    let mut cells = std::mem::take(&mut read.data);
    for (cell, valid) in cells.iter_mut().zip(&read.validity) {
        if !valid {
            *cell = f64::NAN;
        }
    }
    if read.n_rows == 0 {
        return None;
    }
    if !columns.iter().copied().eq(0..read.n_cols) {
        let rows = cells.chunks_exact(read.n_cols);
        let rows = rows.flat_map(|row| columns.iter().map(move |column| row[*column]));
        cells = rows.collect();
    }
    Matrix::new(cells, read.n_rows)
}

/// The targets of a partition.
struct PartTargets<'a> {
    rows: usize,
    /// The place of each target in the table. None for a partition without targets.
    given: Option<(&'a TargetTable, Vec<usize>)>,
    whole: bool,
}

impl PartTargets<'_> {
    fn is_text(&self, target: usize) -> bool {
        let given = self.given.as_ref();
        given.is_some_and(|(table, columns)| table.kinds[columns[target]] == 2)
    }

    fn numbers(&self, target: usize) -> impl Iterator<Item = Option<f64>> + '_ {
        (0..self.rows).map(move |row| {
            let (table, columns) = self.given.as_ref()?;
            target_number(table, row, columns[target])
        })
    }

    /// The classes of the rows. Beside texts, a number is the text that the user wrote.
    fn texts(&self, target: usize) -> impl Iterator<Item = Option<Cow<'_, str>>> {
        let is_text = self.is_text(target);
        (0..self.rows).map(move |row| {
            let (table, columns) = self.given.as_ref()?;
            if is_text {
                return target_string(table, row, columns[target]).map(Cow::Borrowed);
            }
            let number = target_number(table, row, columns[target])?;
            Some(Cow::Owned(match self.whole {
                true => (number as i64).to_string(),
                false => py_float_repr(number),
            }))
        })
    }
}

/// One column for each target. Beside a decimal number or a missing one, no number is a class number.
fn typed_targets(
    parts: &[Part<'_>],
    labels: &Labels<'_>,
    warnings: &mut Vec<String>,
) -> Result<Vec<Column>> {
    let mut read = Vec::new();
    for part in parts {
        let given = part.target_columns(labels, warnings)?;
        let whole = given.as_ref();
        read.push(PartTargets {
            rows: part.size,
            whole: whole.is_some_and(|(table, _)| has_whole_numbers(table)),
            given,
        });
        if part.name == labels.last {
            break;
        }
    }
    let whole = read.iter().all(|part| part.whole);
    let column = |target: usize| {
        if read.iter().any(|part| part.is_text(target)) {
            return Column::of_texts(read.iter().flat_map(|part| part.texts(target)));
        }
        let numbers = read.iter().flat_map(|part| part.numbers(target));
        let numbers = numbers.map(|number| number.unwrap_or(f64::NAN));
        Column::Numbers(numbers.collect::<Vec<_>>().into(), whole)
    };
    Ok((0..labels.table.headers.len()).map(column).collect())
}

/// The metadata columns. The last partitions can have none.
fn typed_metadata(parts: &[Part<'_>]) -> Result<IndexMap<String, Column>> {
    let tables = parts.iter().map(Part::metadata_reads);
    let tables = tables.collect::<Result<Vec<_>>>()?;
    let Some(last) = tables.iter().rposition(|table| !table.is_empty()) else {
        return Ok(IndexMap::new());
    };
    let mut columns = IndexMap::<String, Vec<Read<'_>>>::new();
    let mut count = 0;
    for (part, table) in parts.iter().zip(&tables[..=last]) {
        for (name, cells) in table {
            let column = columns.entry(name.clone()).or_default();
            // The partitions before this one did not have the column.
            column.resize(count, Read::None);
            column.extend(cells);
        }
        count += part.size;
    }
    let columns = columns.into_iter().map(|(name, mut cells)| {
        cells.resize(count, Read::None);
        (name, one_kind(cells.iter().copied()))
    });
    Ok(columns.collect())
}
