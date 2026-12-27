// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The rows of a dataset that was read from files, as [`DatasetRows`] and one matrix for each source.
//!
//! The columns are those of the training file. A partition with the same bands in another order or
//! with more of them is read by their names, as new rows are, and a missing band is refused.
use indexmap::{IndexMap, IndexSet};
use serde_json::{json, Map, Value};

use crate::bands::{partition_columns, FileBands};
use crate::dataset_rows::{
    DatasetRows, IdentityColumns, Partitions, RowAggregate, RowFold, RowSource,
};
use crate::materialize::package::{
    DatasetPackage, FeatureMatrix, MetadataTable, PackagePartition, PayloadBlock, TargetTable,
    WeightsVector,
};
use crate::materialize::{frame::metadata_cell_value, projection::target_string};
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
        // A file without a header has the names 0, 1, 2... A target that comes from the same file leaves a gap.
        let targets = self
            .targets
            .into_iter()
            .flat_map(|table| table.headers.iter().cloned());
        let metadata = self
            .metadata
            .into_iter()
            .flat_map(|table| table.frame.column_names());
        let others = names
            .iter()
            .cloned()
            .chain(targets)
            .chain(metadata)
            .collect::<IndexSet<_>>();
        let digits =
            |name: &String| !name.is_empty() && name.bytes().all(|digit| digit.is_ascii_digit());
        let last = names
            .iter()
            .filter_map(|name| name.parse::<usize>().ok())
            .max();
        let counted = names.iter().all(digits)
            && last.unwrap_or_default() < others.len() + names.len()
            && (0..last.unwrap_or_default()).all(|place| others.contains(&place.to_string()));
        let mut declared = false;
        for axis in &matrix.axes {
            declared |= !axis["unit"].is_null();
            // The positions on the axis say more than the names.
            let positions = axis["coordinates"]
                .as_array()
                .filter(|_| removed.is_empty());
            let positions = positions.and_then(|positions| {
                positions
                    .iter()
                    .map(Value::as_f64)
                    .collect::<Option<Vec<_>>>()
            });
            if let Some(positions) = positions {
                names = positions.into_iter().map(py_float_repr).collect();
            }
        }
        // A first row that looks like a sample names no bands, unless the user declares that it does.
        let sample = &found["first_row_looks_like_a_sample"];
        let named = (declared || !counted) && (sample.is_null() || sample["declared"] == true);
        FileBands {
            names,
            named,
            unit: (declared && named).then(|| matrix.header_unit.clone()),
            removed: removed.into_keys().collect(),
        }
    }

    /// The cells of each target column in the order of `headers`.
    fn target_cells(&self, headers: &[String], first: &str) -> Result<Vec<Vec<Value>>> {
        let Some(table) = self.targets else {
            return Ok(vec![vec![Value::Null; self.size]; headers.len()]);
        };
        let names = &table.headers;
        let shared = names.iter().any(|name| headers.contains(name));
        let distinct = names.iter().collect::<IndexSet<_>>().len() == names.len();
        let same = distinct
            && names.len() == headers.len()
            && names.iter().all(|name| headers.contains(name));
        if shared && !same || names.len() != headers.len() {
            return Err(format!(
                "The {} data has the targets {} and the {first} data has {}",
                self.name,
                listed(names),
                listed(headers)
            ));
        }
        if table.matrix.n_rows != self.size {
            return Err(format!(
                "The {} data has {} rows of targets for {} samples",
                self.name, table.matrix.n_rows, self.size
            ));
        }
        let text = table.kinds.contains(&2);
        let number = |row: usize, column: usize| {
            let place = row * table.matrix.n_cols + column;
            table.matrix.validity[place].then(|| table.matrix.data[place])
        };
        let cells = (0..table.matrix.data.len())
            .map(|place| number(place / names.len(), place % names.len()));
        // Class numbers stay whole numbers: a model then predicts 7, not 7.0.
        let whole = |value: Option<f64>| {
            value
                .is_some_and(|value| value.fract() == 0.0 && value.abs() <= 9_007_199_254_740_992.0)
        };
        let whole = !text && cells.into_iter().all(whole);
        let cell = |row: usize, column: usize| match (table.kinds[column], number(row, column)) {
            (2, _) => json!(target_string(table, row, column)),
            (_, Some(value)) if whole => json!(value as i64),
            (_, value) => json!(value),
        };
        let place = |(at, name): (usize, &String)| match shared {
            true => names.iter().position(|other| other == name).unwrap_or(at),
            false => at,
        };
        let columns = headers.iter().enumerate().map(place);
        Ok(columns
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
        match columns
            .iter()
            .all(|(_, cells): &(_, Vec<_>)| cells.len() == self.size)
        {
            true => Ok(columns),
            false => Err(format!(
                "The metadata or the weights of the {} data have other rows than its samples",
                self.name
            )),
        }
    }
}

/// Names as a user reads them in a message.
fn listed(names: &[impl AsRef<str>]) -> String {
    let names = names
        .iter()
        .map(|name| crate::pyfmt::py_repr_str(name.as_ref()));
    format!("[{}]", names.collect::<Vec<_>>().join(", "))
}

/// Whether a name of a target is only a number, as in a file without a header.
fn is_number(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|letter| letter.is_ascii_digit() || "-+.,e".contains(letter))
}

/// The partitions with targets. Targets with other names in another partition are paired by position.
fn labelled<'a>(parts: &'a [Part<'a>], warnings: &mut Vec<String>) -> Result<Vec<&'a Part<'a>>> {
    let labelled = parts
        .iter()
        .filter(|part| part.targets.is_some())
        .collect::<Vec<_>>();
    let trained = parts.iter().any(|part| part.name == "train");
    let Some(first) = labelled.first() else {
        return Ok(labelled);
    };
    if trained && first.name != "train" {
        return Err(format!("The {} data has targets and the training data has none. Give the targets of the training, or test data only.", first.name));
    }
    let headers = |part: &Part| {
        part.targets
            .map(|table| table.headers.clone())
            .unwrap_or_default()
    };
    let names = headers(first);
    for part in &labelled[1..] {
        let given = headers(part);
        let apart = !given.iter().any(|name| names.contains(name));
        if names.len() == given.len()
            && apart
            && !names.iter().chain(&given).any(|name| is_number(name))
        {
            warnings.push(format!("The {} data has the targets {} and the {} data has {}. They are paired by position.", part.name, listed(&given), first.name, listed(&names)));
        }
    }
    Ok(labelled)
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

/// The rows of the partitions of a package, in the order train, val, test, predict.
///
/// # Errors
/// When two partitions have other sources, other targets, another signal, when one lacks a band
/// of the first one, or when the outliers of a sample have another threshold than 0.95.
pub fn file_rows(package: &DatasetPackage) -> Result<FileRows> {
    let mut warnings = Vec::new();
    let parts = PARTITIONS
        .iter()
        .filter_map(|name| Some(Part::new(name, package.partitions.get(*name)?)));
    let parts = parts
        .filter(|part| !part.sources.is_empty())
        .collect::<Vec<_>>();
    let Some(first) = parts.first() else {
        return Err("The dataset has no spectra".into());
    };
    let ids = first
        .sources
        .iter()
        .map(|(id, _)| *id)
        .collect::<IndexSet<_>>();
    let trained = (0..first.sources.len()).map(|source| first.bands(source, &package.findings));
    let trained = trained.collect::<Vec<_>>();
    let mut matrices = vec![Vec::new(); first.sources.len()];
    let mut count = 0;
    for part in &parts {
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
            let values = &mut matrices[source];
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
        count += part.size;
    }

    let labelled = labelled(&parts, &mut warnings)?;
    let (mut targets, mut target_names) = (Vec::new(), Vec::new());
    let mut target_dtype = None;
    if let (Some(origin), Some(last)) = (labelled.first(), labelled.last()) {
        let table = origin.targets.ok_or("Targets required")?;
        let headers = &table.headers;
        let dtype = &table.matrix.precision.source_dtype;
        if labelled
            .iter()
            .filter_map(|part| part.targets)
            .all(|other| other.matrix.precision.source_dtype == *dtype)
        {
            target_dtype.clone_from(dtype);
        }
        targets = vec![Vec::new(); headers.len()];
        // A table without a header has numbers.
        let mut names = headers.iter().enumerate();
        if !names.all(|(column, name)| *name == column.to_string()) {
            target_names.clone_from(headers);
        }
        for part in &parts {
            for (cells, more) in targets
                .iter_mut()
                .zip(part.target_cells(headers, origin.name)?)
            {
                cells.extend(more);
            }
            if part.name == last.name {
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
            headers: bands.named.then(|| matrix.headers.clone()),
            unit: bands.unit.clone(),
            signal: matrix.signal_type.clone(),
            absent: Vec::new(),
        }
    };
    let partitions = parts
        .iter()
        .flat_map(|part| std::iter::repeat_n(part.name.to_string(), part.size));
    let identity = &package.identity;
    let numbers = |rows: &[i64]| rows.iter().map(|row| json!(row)).collect::<Vec<_>>();
    Ok(FileRows {
        rows: DatasetRows {
            name: package.name.clone(),
            sources: trained.iter().enumerate().map(source).collect(),
            partitions: Partitions::Named(partitions.collect()),
            targets,
            target_dtype,
            target_names,
            metadata,
            folds: package
                .folds
                .iter()
                .map(|(train, held)| RowFold::Pair(numbers(train), numbers(held)))
                .collect(),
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
        },
        matrices,
        warnings,
    })
}
