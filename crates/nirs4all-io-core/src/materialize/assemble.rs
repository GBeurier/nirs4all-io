// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Assemble a DatasetSpec into a target-agnostic dataset (ports `materialize/assemble.py`).
//!
//! Per source: load → merge multi-file → split columns by role. Then per
//! partition: align feature sources (multi-source X), join targets/metadata/
//! lookups onto the sample rows, collect X/y/metadata/weights. The result is an
//! `AssembledDataset` IR that `to_spectrodataset`/`to_dag_ml_data` adapt — kept
//! target-agnostic so assembly is testable without nirs4all.
//!
//! This module is fs-free. Inputs arrive as named in-memory payloads
//! ([`InMemorySource`]): tabular bytes the facade already read (and decompressed)
//! or pre-decoded `nirs4all-formats` records. The facade resolves paths, reads
//! files, reads index files and fold files, then delegates to
//! [`assemble_in_memory`] so a single assembly core backs both the native (path)
//! and the browser (no-fs) paths (D-R4 / D-R7).

mod block;
mod missing;
mod partitions;
mod records;

#[cfg(test)]
use block::encode_categorical;
use block::{assemble_block, slice_block};
use missing::{
    apply_role_na_policy, defer_sample_removal, missing_rows, removed_columns, text_columns,
    text_in_spectra, text_to_missing,
};
#[cfg(test)]
use partitions::mask_from_index_lists;
use partitions::{attach_folds, split_partition_mask, FoldRows};
pub(crate) use records::{is_record_metadata_column, record_signal, select_signal};
use records::{records_to_frame, rows_to_frame};

use std::collections::{HashMap, HashSet};

use crate::bands::{partition_columns, FileBands};
use crate::conventions::engine::get_stem;
use crate::spec::dataset_spec::{
    AggregateSpec, ColumnRole, DatasetSpec, JoinSpec, LoadingParams, SourceSpec, VariationSpec,
};
use crate::spec::enums::{
    Cardinality, Coverage, HeaderUnit, MergeMode, NaPolicy, Role, SourceKind,
};
use crate::spec::selectors::Selector;
use crate::spec::SpecError;
use indexmap::{IndexMap, IndexSet};
use nirs4all_formats_core::ArrayFile;
use serde_json::{Map, Value};

use super::arrays::array_table;
use super::folds::{Fold, FoldFile};
use super::frame::{Cell, Column, Frame, Matrix};
use super::join::{
    concat_features_with_limits, concat_samples_with_limits, join_tables_with_limits,
    merge_by_key_with_limits,
};
use super::loaders::{
    apply_na_policy, effective_params, header_looks_like_a_row, read_sheet,
    read_table_bytes_for_keys, refuse_unapplied_options, refuse_undeclared_delimiter,
    MissingMarkers, Sheet, TabularReadLimits,
};
use super::numeric::NumericStorageOptions;

/// A source payload supplied in-memory instead of a file path.
///
/// Adding `Rows`, `Arrays` or `Members` is a breaking Rust source API change for external
/// exhaustive matches. It changes no C ABI, JSON transport or artifact schema.
pub enum SourcePayload {
    /// Raw CSV/tabular bytes the formats layer won't decode (y/metadata tables).
    Bytes(Vec<u8>),
    /// A facade-decoded typed table for formats that need filesystem-backed
    /// native loaders (for example Parquet).
    Frame(Frame),
    /// A facade-decoded spreadsheet; each source selects its worksheet.
    Sheets(Vec<Sheet>),
    /// The arrays of a decoded NumPy or MATLAB file; each source chooses one.
    Arrays(ArrayFile),
    /// Explicit scalar row objects, distinct from decoded Formats records.
    /// Columns follow first-seen key order; under `preserve_order`, different
    /// input key orders can produce different tables and fingerprints. Declare
    /// `format.columns` to fix column order. `tabular_limits=None` is uncapped.
    Rows(Vec<Value>),
    /// Pre-decoded nirs4all-formats records (signals[].values=X, targets{}, metadata{}).
    /// Plain row objects and malformed sections are refused, never reinterpreted.
    Records(Vec<Value>),
    /// Several members of one archive. A source reads the payload whose first
    /// field equals its `format.member`; `None` serves a source that names none.
    Members(Vec<(Option<Value>, SourcePayload)>),
}

/// A named in-memory source. `name` matches a `source.input` string / list /
/// glob-expansion entry (exact name first; otherwise a pattern, or a non-pattern file-stem fallback).
pub struct InMemorySource {
    pub name: String,
    pub payload: SourcePayload,
}

fn row_idx_col(source_id: &str) -> String {
    format!("__src_row_idx__{source_id}__")
}

#[derive(Clone)]
enum NumericScope {
    Uniform(char),
    Rows(Vec<char>),
    Columns(IndexMap<String, char>),
}

impl NumericScope {
    fn decimal(&self, column: &str, row: usize) -> char {
        match self {
            Self::Uniform(decimal) => *decimal,
            Self::Rows(rows) => rows.get(row).copied().unwrap_or('.'),
            Self::Columns(columns) => columns.get(column).copied().unwrap_or('.'),
        }
    }

    fn inputs(
        frames: &[Frame],
        decimals: &[char],
        merge: MergeMode,
        names: &[String],
        keys: &[String],
    ) -> Self {
        let first = decimals.first().copied().unwrap_or('.');
        if decimals.iter().all(|decimal| *decimal == first) {
            return Self::Uniform(first);
        }
        if merge == MergeMode::ConcatSamples {
            return Self::Rows(
                frames
                    .iter()
                    .zip(decimals)
                    .flat_map(|(frame, decimal)| std::iter::repeat_n(*decimal, frame.n_rows))
                    .collect(),
            );
        }
        let mut columns = IndexMap::new();
        for (index, (frame, decimal)) in frames.iter().zip(decimals).enumerate() {
            for column in &frame.columns {
                if index > 0 && keys.contains(&column.name) {
                    continue;
                }
                let name = if columns.contains_key(&column.name) {
                    if merge == MergeMode::ConcatFeatures && keys.is_empty() {
                        format!("{}__{}", names[index], column.name)
                    } else {
                        format!("{}__{}", column.name, names[index])
                    }
                } else {
                    column.name.clone()
                };
                columns.insert(name, *decimal);
            }
        }
        Self::Columns(columns)
    }
}

/// The payload that a source reads: the member it names when several members of
/// one archive were supplied.
fn read_payload<'a>(
    source: &'a InMemorySource,
    params: &LoadingParams,
) -> Result<&'a SourcePayload, SpecError> {
    let SourcePayload::Members(members) = &source.payload else {
        return Ok(&source.payload);
    };
    let wanted = params.format.values.get("member").filter(|v| !v.is_null());
    members
        .iter()
        .find(|(member, _)| member.as_ref() == wanted)
        .map(|(_, payload)| payload)
        .ok_or_else(|| {
            SpecError::new(format!(
                "input '{}': the archive member {} was not supplied",
                source.name,
                crate::pyfmt::py_repr(wanted.unwrap_or(&Value::Null))
            ))
        })
}

fn input_decimal(source: &InMemorySource, params: &LoadingParams) -> char {
    if matches!(
        read_payload(source, params),
        Ok(SourcePayload::Bytes(_) | SourcePayload::Rows(_))
    ) {
        params
            .decimal_separator
            .as_deref()
            .unwrap_or(".")
            .chars()
            .next()
            .unwrap_or('.')
    } else {
        '.'
    }
}

/// Actual loaded geometry stays internal until selected feature columns are known.
struct LoadedSource {
    warnings: Vec<String>,
    frame: Frame,
    numeric_scope: NumericScope,
    header_unit: String,
    signal_type: Option<String>,
    origins: Option<Vec<String>>,
    raw_unit: Option<String>,
    raw_coordinates: Option<IndexMap<String, Value>>,
}

/// Version of the JSON-compatible `AssembledDataset` summary/full wire.
///
/// Version 1 was unversioned and did not preserve source ids, scientific
/// identity, or stable fold provenance. Consumers must reject it rather than
/// silently interpreting it as this version.
pub const ASSEMBLED_DATASET_VERSION: u32 = 3;

#[derive(Debug, Clone, Default)]
pub struct PartitionBlock {
    pub n_samples: usize,
    /// Feature-source ids aligned with `x` and its per-source layout fields.
    pub source_ids: Vec<String>,
    pub x: Vec<Matrix>,
    pub feature_headers: Vec<Vec<String>>,
    pub feature_names: Vec<Option<Vec<String>>>,
    pub feature_axes: Vec<Vec<Value>>,
    pub representation_ids: Vec<String>,
    pub header_units: Vec<String>,
    pub signal_types: Vec<Option<String>>,
    pub processings: Vec<Vec<(String, Matrix)>>,
    pub y: Option<Matrix>,
    pub y_headers: Vec<String>,
    /// The table had no header row. Its target headers count the columns.
    pub numbered_targets: bool,
    pub counted_targets: bool,
    pub y_categorical: IndexMap<String, Value>,
    pub metadata: Option<Frame>,
    pub weights: Option<Vec<f64>>,
    pub weights_validity: Option<Vec<bool>>,
    pub weights_precision: super::numeric::PrecisionRecord,
    pub weights_header: Option<String>,
}

/// Column-level scientific identity provenance retained from `sample_index`.
///
/// The assembled matrices do not otherwise retain the `DatasetSpec`, so the
/// dag-ml bridge needs these names to recover the corresponding, sample-aligned
/// metadata values without guessing from row order. `sample_id` is only set for
/// a scalar `sample_index.key`; composite keys are deliberately left unsupported
/// at this v1 seam rather than serialised into an invented identifier.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IdentityProvenance {
    /// Ordered feature-source ids contributing to every assembled row.
    pub source_ids: Vec<String>,
    pub sample_id: Option<String>,
    pub observation_id: Option<String>,
    pub repetition_id: Option<String>,
    pub group_id: Option<String>,
}

/// Fold membership translated to stable observation ids before partitioning can
/// reorder assembled rows. Empty provenance with non-empty positional folds
/// means the v1 assembler could not establish that translation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FoldProvenance {
    pub train_observation_ids: Vec<String>,
    pub validation_observation_ids: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct AssembledDataset {
    pub name: String,
    pub task_type: String,
    pub signal_type: String,
    pub n_sources: usize,
    pub blocks: IndexMap<String, PartitionBlock>,
    pub folds: Vec<Fold>,
    pub fold_provenance: Vec<FoldProvenance>,
    pub repetition: Option<String>,
    /// Scientific identity columns carried from `DatasetSpec.sample_index`.
    pub identity: IdentityProvenance,
    pub aggregate: Option<AggregateSpec>,
    pub warnings: Vec<String>,
    pub audits: Vec<Value>,
    /// What a caller needs to know about a source that the blocks do not show, by
    /// source: `removed_columns` (position and name) of `width` columns, the first
    /// `text_in_features`, `first_row_looks_like_a_sample`.
    pub findings: IndexMap<String, Value>,
}

impl AssembledDataset {
    /// A canonical structural summary (shapes, headers, partitions, rounded
    /// X/y values, folds) for cross-language golden comparison. The explicit
    /// `assembled_schema_version` makes this public CLI/C-ABI artifact distinct
    /// from the `DatasetSpec` schema and rejects the former unversioned wire.
    /// Mirrors
    /// `tests/test_assembled_goldens.py`.
    pub fn to_summary_value(&self) -> Value {
        use crate::pyfmt::py_round;
        let mat_rows = |m: &Matrix| -> Value {
            Value::Array(
                (0..m.n_rows)
                    .map(|r| {
                        Value::Array(
                            m.data[r * m.n_cols..(r + 1) * m.n_cols]
                                .iter()
                                .map(|&v| Value::from(py_round(v, 4)))
                                .collect(),
                        )
                    })
                    .collect(),
            )
        };
        let mut blocks = Map::new();
        for (part, b) in &self.blocks {
            blocks.insert(
                part.clone(),
                serde_json::json!({
                    "n_samples": b.n_samples,
                    "source_ids": b.source_ids,
                    "x_shapes": b.x.iter().map(|m| vec![m.n_rows, m.n_cols]).collect::<Vec<_>>(),
                    "x": b.x.iter().map(mat_rows).collect::<Vec<_>>(),
                    "feature_headers": b.feature_headers,
                    "header_units": b.header_units,
                    "signal_types": b.signal_types,
                    "y_shape": b.y.as_ref().map(|m| vec![m.n_rows, m.n_cols]),
                    "y": b.y.as_ref().map(mat_rows),
                    "y_headers": b.y_headers,
                    "y_categorical": b.y_categorical,
                    "metadata_columns": b.metadata.as_ref().map(|f| f.column_names()).unwrap_or_default(),
                    "weights_header": b.weights_header,
                    "processings": b.processings.iter().map(|src| src.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>()).collect::<Vec<_>>(),
                }),
            );
        }
        let aggregate = self.aggregate.as_ref().map(|a| {
            serde_json::json!({
                "by": a.by,
                "method": a.method.value(),
                "exclude_outliers": a.exclude_outliers,
                "outlier_threshold": a.outlier_threshold,
            })
        });
        serde_json::json!({
            "assembled_schema_version": ASSEMBLED_DATASET_VERSION,
            "name": self.name,
            "task_type": self.task_type,
            "signal_type": self.signal_type,
            "n_sources": self.n_sources,
            "blocks": Value::Object(blocks),
            "folds": self.folds.iter().map(|(tr, vl)| vec![tr.clone(), vl.clone()]).collect::<Vec<_>>(),
            "fold_provenance": self.fold_provenance.iter().map(|fold| serde_json::json!({
                "train_observation_ids": fold.train_observation_ids,
                "validation_observation_ids": fold.validation_observation_ids,
            })).collect::<Vec<_>>(),
            "identity": { "provenance": identity_provenance_value(&self.identity) },
            "repetition": self.repetition,
            "aggregate": aggregate,
        })
    }

    /// Full-precision export for the binding-side SpectroDataset adapter. Unlike
    /// `to_summary_value` (a rounded structural fingerprint), this carries the
    /// complete X/y/processing matrices (flat f64 + shape), metadata column
    /// values, weights, and folds — everything `to_spectrodataset` needs to
    /// rebuild a `SpectroDataset` from the materialized data.
    pub fn to_full_value(&self) -> Result<Value, String> {
        let package = super::package::DatasetPackage::from_assembled(self)?;
        let normalized = package.to_assembled();
        let mut blocks = Map::new();
        for (part, b) in &normalized.blocks {
            use super::package::PayloadBlock;
            let (mut target, mut weight) = (None, None);
            for (_, payload) in &package.partitions[part].payloads {
                match payload {
                    PayloadBlock::TargetTable(t) => target = Some(t),
                    PayloadBlock::Weights(w) => weight = Some(w),
                    _ => {}
                }
            }
            blocks.insert(
                part.clone(),
                serde_json::json!({
                    "n_samples": b.n_samples,
                    "source_ids": b.source_ids,
                    "x": b.x.iter().map(matrix_full).collect::<Vec<_>>(),
                    "feature_headers": b.feature_headers,
                    "feature_names": b.feature_names,
                    "feature_axes": b.feature_axes.iter().map(|axes|super::projection::axes_full(axes)).collect::<Result<Vec<_>,_>>()?,
                    "representation_ids": b.representation_ids,
                    "header_units": b.header_units,
                    "signal_types": b.signal_types,
                    "y": target.map(|t| {
                        let mut y = serde_json::json!({"columns":super::projection::target_columns(t)});
                        if t.numbered {
                            y["numbered"] = true.into();
                        }
                        if t.counted { y["counted"] = true.into(); }
                        y
                    }),
                    "y_headers": b.y_headers,
                    "y_categorical": b.y_categorical,
                    "metadata": b.metadata.as_ref().map(frame_full),
                    "weights": weight.map(|w| { let mut matrix=Matrix::new(w.values.clone(),w.values.len(),1);matrix.validity=w.validity.clone();matrix.precision=w.precision.clone();matrix.full_value() }),
                    "weights_header": b.weights_header,
                    "processings": b.processings.iter().map(|src| {
                        src.iter()
                            .map(|(name, m)| serde_json::json!({"name": name, "matrix": matrix_full(m)}))
                            .collect::<Vec<_>>()
                    }).collect::<Vec<_>>(),
                }),
            );
        }
        let aggregate = self.aggregate.as_ref().map(|a| {
            serde_json::json!({
                "by": a.by,
                "method": a.method.value(),
                "exclude_outliers": a.exclude_outliers,
                "outlier_threshold": a.outlier_threshold,
            })
        });
        Ok(serde_json::json!({
            "partition_order":self.blocks.keys().collect::<Vec<_>>(),
            "assembled_schema_version": ASSEMBLED_DATASET_VERSION,
            "name": self.name,
            "task_type": self.task_type,
            "signal_type": self.signal_type,
            "n_sources": self.n_sources,
            "blocks": Value::Object(blocks),
            "folds": self.folds.iter().map(|(tr, vl)| vec![tr.clone(), vl.clone()]).collect::<Vec<_>>(),
            "fold_provenance": self.fold_provenance.iter().map(|fold| serde_json::json!({
                "train_observation_ids": fold.train_observation_ids,
                "validation_observation_ids": fold.validation_observation_ids,
            })).collect::<Vec<_>>(),
            "identity": { "provenance": identity_provenance_value(&self.identity) },
            "repetition": self.repetition,
            "aggregate": aggregate,
            "warnings": self.warnings,
            "audits": self.audits,
        }))
    }
}

fn matrix_full(m: &Matrix) -> Value {
    m.full_value()
}

pub fn identity_provenance_value(identity: &IdentityProvenance) -> Value {
    serde_json::json!({
        "source_ids": identity.source_ids,
        "sample_id": identity.sample_id,
        "observation_id": identity.observation_id,
        "repetition_id": identity.repetition_id,
        "group_id": identity.group_id,
    })
}

fn frame_full(f: &Frame) -> Value {
    let columns: Vec<Value> = f
        .columns
        .iter()
        .map(|c| serde_json::json!({"name": c.name, "values": c.values.iter().enumerate().map(|(row, v)| super::frame::metadata_cell_value(c, row, v)).collect::<Vec<_>>()}))
        .collect();
    serde_json::json!({ "n_rows": f.n_rows, "columns": columns })
}

/// Where a user names a column that is not a band. A request for one table has its own key.
pub const METADATA_KEYS: &str =
    "in 'metadata_columns' of the configuration or in 'metadata' beside 'target'";

struct SourceTable {
    warnings: Vec<String>,
    source_id: String,
    df: Frame,
    numeric_scope: NumericScope,
    /// column -> role, in `_split_roles` order.
    roles: Vec<(String, String)>,
    key: Option<Vec<String>>,
    partition: Option<String>,
    kind: String,
    join: Option<JoinSpec>,
    signal_type: Option<String>,
    header_unit: String,
    raw_unit: Option<String>,
    raw_coordinates: Option<IndexMap<String, Value>>,
    variations: Vec<(String, Matrix)>,
    /// Original source positions to remove, applied only after all sources align.
    remove_rows: Option<Vec<bool>>,
    first_row: FirstRow,
    /// The columns of texts that became metadata, with their first text.
    text_metadata: Vec<(String, String)>,
    /// The features with a word as their name among wavelengths.
    word_features: Vec<String>,
    findings: Map<String, Value>,
}

impl SourceTable {
    /// A lookup without a partition is for all of them.
    fn belongs_to(&self, part: &str) -> bool {
        match self.partition.as_deref() {
            Some(own) => own == part,
            None => self.kind == SourceKind::Lookup.value(),
        }
    }
}

/// What the row that names the columns looks like.
#[derive(Clone, Copy, PartialEq)]
enum FirstRow {
    Names,
    /// `0, 1, 2...`, as pandas writes an array. It can also be a sample.
    Counted,
    Sample,
}

/// Describe the first row of a table. Decoded records, and tables that hold their
/// names apart from the cells, have none. One that is declared (`has_header`) names
/// the columns of targets and metadata.
fn first_row_kind(
    source: &SourceSpec,
    spec: &DatasetSpec,
    sources: &[InMemorySource],
    df: &Frame,
    bands: &[String],
    scope: &NumericScope,
) -> FirstRow {
    let params = effective_params(&spec.params, &source.params);
    let has_names = |table: &InMemorySource| {
        source.input == table.name
            && !matches!(
                read_payload(table, &params),
                Ok(SourcePayload::Bytes(_) | SourcePayload::Sheets(_))
            )
    };
    let generated = params.has_header == Some(false)
        || source.merge != MergeMode::None
        || sources.iter().any(has_names);
    let spectra = !bands.is_empty();
    if generated || (!spectra && params.has_header.is_some()) {
        return FirstRow::Names;
    }
    let names = df.column_names();
    let decimal = names.first().map_or('.', |name| scope.decimal(name, 0));
    let table = if spectra {
        df.select(bands)
    } else {
        df.clone()
    };
    if !header_looks_like_a_row(&table, spectra, decimal) {
        FirstRow::Names
    } else if !spectra && crate::training_record::displayed_columns(&names).is_some() {
        FirstRow::Counted
    } else {
        FirstRow::Sample
    }
}

/// One message for all files whose first row can be a lost sample.
fn warn_lost_samples(
    spec: &DatasetSpec,
    tables: &IndexMap<String, SourceTable>,
    warnings: &mut Vec<String>,
) {
    let undeclared = |source: &&SourceSpec| {
        effective_params(&spec.params, &source.params)
            .has_header
            .is_none()
    };
    let sources: Vec<&SourceSpec> = spec.sources.iter().filter(undeclared).collect();
    let kind = |source: &&&SourceSpec| tables.get(&source.id).map(|table| table.first_row);
    let lost = |source: &&&SourceSpec| kind(source) == Some(FirstRow::Sample);
    // Targets numbered from 0 are names, unless the spectra lost a sample too.
    let spectra = sources
        .iter()
        .filter(lost)
        .any(|source| has_role(&tables[&source.id], "features"));
    let files: Vec<String> = sources
        .iter()
        .filter(|s| lost(s) || (spectra && kind(s) == Some(FirstRow::Counted)))
        .map(|source| crate::pyfmt::py_str_scalar(&source.input))
        .collect();
    if !files.is_empty() {
        warnings.push(format!(
            "{}: the first row holds only numbers and looks like a sample, but it is read as column \
             names, so this sample is lost; declare has_header: false if the file has no header, or \
             has_header: true if it has one",
            files.join(", ")
        ));
    }
}

fn key_list(v: &Value) -> Option<Vec<String>> {
    match v {
        Value::String(s) => Some(vec![s.clone()]),
        Value::Array(a) => {
            let ks: Vec<String> = a
                .iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect();
            if ks.is_empty() {
                None
            } else {
                Some(ks)
            }
        }
        _ => None,
    }
}

fn is_glob(text: &str) -> bool {
    text.chars().any(|c| matches!(c, '*' | '?' | '['))
}

/// Filename portion of a name (path-separator agnostic).
fn basename(name: &str) -> &str {
    name.rsplit(['/', '\\']).next().unwrap_or(name)
}

/// Only a full `**` component may span directories. File expansion normalizes
/// names to '/', while the pattern can still contain Windows separators.
fn glob_match(pattern: &str, text: &str) -> bool {
    let pattern: Vec<_> = pattern.split(['/', '\\']).collect();
    let path: Vec<_> = text.split(['/', '\\']).collect();
    let (mut pi, mut ti) = (0, 0);
    let mut recursive = None;
    while ti < path.len() {
        match pattern.get(pi) {
            Some(&"**") => {
                pi += 1;
                recursive = Some((pi, ti));
            }
            Some(part) if component_matches(part, path[ti]) => {
                pi += 1;
                ti += 1;
            }
            _ => {
                let Some((resume, consumed)) = recursive else {
                    return false;
                };
                pi = resume;
                ti = consumed + 1;
                recursive = Some((pi, ti));
            }
        }
    }
    pattern[pi..].iter().all(|part| *part == "**")
}

fn component_matches(pattern: &str, text: &str) -> bool {
    if !is_glob(pattern) {
        return pattern == text;
    }
    fn matches(p: &[char], t: &[char]) -> bool {
        let mut pi = 0;
        let mut ti = 0;
        let mut star: Option<(usize, usize)> = None;
        while ti < t.len() {
            if pi < p.len() {
                match p[pi] {
                    '*' => {
                        star = Some((pi, ti));
                        pi += 1;
                        continue;
                    }
                    '?' => {
                        pi += 1;
                        ti += 1;
                        continue;
                    }
                    '[' => {
                        if let Some((next_pi, ok)) = match_class(p, pi, t[ti]) {
                            if ok {
                                pi = next_pi;
                                ti += 1;
                                continue;
                            }
                        }
                    }
                    c if c == t[ti] => {
                        pi += 1;
                        ti += 1;
                        continue;
                    }
                    _ => {}
                }
            }
            if let Some((sp, st)) = star {
                pi = sp + 1;
                ti = st + 1;
                star = Some((sp, st + 1));
            } else {
                return false;
            }
        }
        while pi < p.len() && p[pi] == '*' {
            pi += 1;
        }
        pi == p.len()
    }
    fn match_class(p: &[char], start: usize, ch: char) -> Option<(usize, bool)> {
        let mut i = start + 1;
        let negate = i < p.len() && (p[i] == '!' || p[i] == '^');
        if negate {
            i += 1;
        }
        let mut matched = false;
        let mut first = true;
        while i < p.len() {
            if p[i] == ']' && !first {
                return Some((i + 1, matched != negate));
            }
            first = false;
            if i + 2 < p.len() && p[i + 1] == '-' && p[i + 2] != ']' {
                if ch >= p[i] && ch <= p[i + 2] {
                    matched = true;
                }
                i += 3;
            } else {
                if ch == p[i] {
                    matched = true;
                }
                i += 1;
            }
        }
        None
    }
    let pc: Vec<char> = pattern.chars().collect();
    let tc: Vec<char> = text.chars().collect();
    matches(&pc, &tc)
}

/// Resolve `input` against the named in-memory sources (replaces `resolve_inputs`).
///
/// Match exact names first. Without an exact name, patterns use glob matching
/// and non-patterns use the existing unique file-stem fallback:
/// - Globs match the full logical path, including for files directly under
///   the base directory. A separately supplied test directory must not add
///   rows to a nonrecursive training glob. Matches are deduped and sorted.
/// - Exact-name and file-stem fallbacks error on ambiguous duplicates instead of
///   silently picking the first source supplied.
fn resolve_inputs_mem<'a>(
    input: &Value,
    sources: &'a [InMemorySource],
) -> Result<Vec<&'a InMemorySource>, SpecError> {
    let items: Vec<&Value> = match input {
        Value::Array(a) => a.iter().collect(),
        other => vec![other],
    };
    let mut out: Vec<&InMemorySource> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for item in items {
        let Some(text) = item.as_str() else { continue };
        if let Some(s) = unique_match(text, sources, |s| s.name == text, "exact name")? {
            if seen.insert(s.name.as_str()) {
                out.push(s);
            }
        } else if is_glob(text) {
            let mut matched: Vec<&InMemorySource> = sources
                .iter()
                .filter(|s| glob_match(text, &s.name))
                .collect();
            matched.sort_by(|a, b| a.name.cmp(&b.name));
            for s in matched {
                if seen.insert(s.name.as_str()) {
                    out.push(s);
                }
            }
        } else if let Some(s) = unique_match(
            text,
            sources,
            |s| get_stem(basename(&s.name)) == get_stem(basename(text)),
            "file-stem",
        )? {
            if seen.insert(s.name.as_str()) {
                out.push(s);
            }
        }
    }
    Ok(out)
}

/// Find the single source satisfying `pred`; error if more than one matches so an
/// ambiguous `input` (e.g. `scan` matching both `scan.csv` and `scan.asd`) is a
/// hard error rather than silent first-wins (Codex #4).
fn unique_match<'a>(
    text: &str,
    sources: &'a [InMemorySource],
    pred: impl Fn(&&'a InMemorySource) -> bool,
    how: &str,
) -> Result<Option<&'a InMemorySource>, SpecError> {
    let mut matched = sources.iter().filter(|s| pred(s));
    let Some(first) = matched.next() else {
        return Ok(None);
    };
    if let Some(second) = matched.next() {
        let mut names = vec![first.name.clone(), second.name.clone()];
        names.extend(matched.map(|s| s.name.clone()));
        return Err(SpecError::new(format!(
            "input '{text}' is ambiguous: matches {how} of multiple sources {names:?}"
        )));
    }
    Ok(Some(first))
}

/// Decode one in-memory source into a [`Frame`].
fn frame_from_source(
    src: &InMemorySource,
    source: &SourceSpec,
    params: &LoadingParams,
    tabular_limits: Option<TabularReadLimits>,
    lexical_keys: &HashSet<String>,
    warnings: &mut Vec<String>,
) -> Result<Frame, SpecError> {
    match read_payload(src, params)? {
        SourcePayload::Bytes(bytes) => {
            refuse_undeclared_delimiter(bytes, params, &source.id, &src.name)?;
            let place = format!("source '{}', table '{}': ", source.id, src.name);
            let mut found = Vec::new();
            let read =
                read_table_bytes_for_keys(bytes, params, tabular_limits, lexical_keys, &mut found);
            warnings.extend(found.iter().map(|warning| format!("{place}{warning}")));
            read.map_err(|mut error| {
                if !error.message.contains(&src.name) {
                    error.message.insert_str(0, &place);
                }
                error
            })
        }
        SourcePayload::Frame(frame) => {
            if let Some(limits) = tabular_limits {
                limits.check_shape(frame.n_rows as u64, frame.columns.len() as u64)?;
            }
            frame_with_params(frame, params)
        }
        SourcePayload::Sheets(sheets) => read_sheet(sheets, params, tabular_limits),
        SourcePayload::Arrays(file) => {
            let by_sample = source.role != Role::Features;
            let table = array_table(file, &src.name, params, by_sample, tabular_limits)?;
            frame_with_params(&table, params)
        }
        SourcePayload::Rows(rows) => rows_to_frame(rows, params, tabular_limits),
        SourcePayload::Records(records) => {
            let signal = select_signal(records, params, &src.name)?;
            let mut frame = records_to_frame(records, signal.as_deref(), tabular_limits)?;
            refuse_unapplied_options(params, &frame.columns, "decoded records")?;
            MissingMarkers::declared(params).apply(&mut frame);
            Ok(frame)
        }
        SourcePayload::Members(_) => Err(SpecError::new(format!(
            "input '{}': an archive member cannot hold the members of another archive",
            src.name
        ))),
    }
}

fn frame_requested_columns(params: &LoadingParams) -> Result<Option<Vec<String>>, SpecError> {
    match params.format.values.get("columns") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) => Ok(Some(vec![name.clone()])),
        Some(Value::Array(values)) => values
            .iter()
            .map(|value| {
                value.as_str().map(str::to_string).ok_or_else(|| {
                    SpecError::new("loading.format.columns must be a string or a list of strings")
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
        Some(_) => Err(SpecError::new(
            "loading.format.columns must be a string or a list of strings",
        )),
    }
}

/// Apply the loading parameters to a table that has its own types.
pub fn frame_with_params(frame: &Frame, params: &LoadingParams) -> Result<Frame, SpecError> {
    let rows = super::filters::filtered_rows(frame, params)?;
    let frame = rows.as_ref().unwrap_or(frame);
    let mut out = if let Some(columns) = frame_requested_columns(params)? {
        for name in &columns {
            if !frame.has_column(name) {
                return Err(SpecError::new(format!(
                    "column name '{name}' not found; available: {:?}",
                    frame.column_names()
                )));
            }
        }
        frame.select(&columns)
    } else {
        frame.clone()
    };
    refuse_unapplied_options(params, &out.columns, "decoded tables")?;
    let counted = |unit: &str| out.numbered && super::loaders::is_wavelength(unit);
    if let Some(unit) = params.header_unit.filter(|unit| !counted(unit.value())) {
        out.header_unit = unit.value().to_string();
    }
    MissingMarkers::declared(params).apply(&mut out);
    apply_na_policy(&out, &params.na)
}

fn load_source_frame_mem(
    source: &SourceSpec,
    spec: &DatasetSpec,
    sources: &[InMemorySource],
    audits: &mut Vec<Value>,
    tabular_limits: Option<TabularReadLimits>,
) -> Result<LoadedSource, SpecError> {
    let mut params = effective_params(&spec.params, &source.params);
    // The NA policy depends on each column's role, so it is applied once roles
    // are split (`apply_role_na_policy`); rows are removed only after joining.
    params.na.policy = NaPolicy::Ignore;
    let matched = resolve_inputs_mem(&source.input, sources)?;
    if matched.is_empty() {
        return Err(SpecError::new(format!(
            "source '{}': no input files resolved from {}",
            source.id,
            crate::pyfmt::py_repr(&source.input)
        )));
    }
    let lexical_keys = source_lexical_keys(source, spec);
    let mut warnings = Vec::new();
    let mut frames: Vec<Frame> = matched
        .iter()
        .map(|s| {
            let limits = tabular_limits;
            frame_from_source(s, source, &params, limits, &lexical_keys, &mut warnings)
        })
        .collect::<Result<_, _>>()?;
    for frame in &frames {
        if let Some(report) = super::loaders::ignored_input_na_report(frame) {
            audits.push(serde_json::json!({"source": source.id, "na": report}));
        }
    }
    let raw_axis = common_axis(&matched, &params)?;
    let keys = key_list(&source.key).unwrap_or_default();
    let header = frames.iter().find(|frame| !frame.numbered);
    let counted = header.is_none();
    let header_unit = header.unwrap_or(&frames[0]).header_unit.clone();
    if source.merge == MergeMode::ConcatSamples {
        let aligned = super::join::align_samples(&mut frames, source.role, &matched)?;
        warnings.extend(aligned);
    } else if !counted && matches!(source.merge, MergeMode::ConcatFeatures | MergeMode::ByKey) {
        // Name the joined columns before resolving collisions and decimal separators.
        // A shared key appears once and keeps its name for each successive join.
        let mut place = 0;
        for (i, frame) in frames.iter_mut().enumerate() {
            for column in &mut frame.columns {
                if keys.contains(&column.name) {
                    if i > 0 {
                        continue;
                    }
                } else if frame.numbered {
                    column.name = format!("column_{place}");
                }
                place += 1;
            }
        }
    }
    let raw_unit = params
        .header_unit
        .map(|unit| unit.value().to_owned())
        .filter(|unit| !(counted && super::loaders::is_wavelength(unit)))
        .or_else(|| {
            raw_axis?["unit"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .or_else(|| super::loaders::is_wavelength(&header_unit).then(|| header_unit.clone()));
    let signal = params.signal_type.map(|s| s.value().to_string());
    let names: Vec<String> = matched
        .iter()
        .map(|s| get_stem(basename(&s.name)))
        .collect();
    let numeric_scope = NumericScope::inputs(
        &frames,
        &matched
            .iter()
            .map(|input| input_decimal(input, &params))
            .collect::<Vec<_>>(),
        source.merge,
        &names,
        &keys,
    );
    let (df, origins): (Frame, Option<Vec<String>>) = if frames.len() == 1 {
        (frames[0].clone(), None)
    } else {
        match source.merge {
            MergeMode::ConcatSamples => {
                let (df, origins, a) = concat_samples_with_limits(&frames, &names, tabular_limits)?;
                audits.push(serde_json::json!({"source": source.id, "merge": a.operation, "warnings": a.warnings}));
                (df, Some(origins))
            }
            MergeMode::ConcatFeatures => {
                let (df, a) = concat_features_with_limits(
                    &frames,
                    &names,
                    (!keys.is_empty()).then_some(keys.as_slice()),
                    tabular_limits,
                )?;
                audits.push(serde_json::json!({"source": source.id, "merge": a.operation, "warnings": a.warnings}));
                (df, None)
            }
            MergeMode::ByKey => {
                if keys.is_empty() {
                    return Err(SpecError::new(format!(
                        "source '{}': merge='by_key' requires a 'key'",
                        source.id
                    )));
                }
                let (df, a) = merge_by_key_with_limits(
                    &frames,
                    &names,
                    &keys,
                    Coverage::Complete,
                    tabular_limits,
                )?;
                audits.push(serde_json::json!({"source": source.id, "merge": a.operation, "warnings": a.warnings}));
                (df, None)
            }
            MergeMode::None => {
                return Err(SpecError::new(format!(
                    "source '{}': multi-file input requires a merge mode",
                    source.id
                )))
            }
        }
    };
    // Horizontal merges append non-key columns. Stacked rows use the first frame's order.
    let raw_coordinates = if let Some(axis) = raw_axis {
        let coordinates = &axis["values"];
        let horizontal = matches!(source.merge, MergeMode::ConcatFeatures | MergeMode::ByKey);
        let mut selected = Vec::new();
        for (index, frame) in frames.iter().enumerate() {
            if index > 0 && !horizontal {
                break;
            }
            for (at, column) in frame.columns.iter().enumerate() {
                if index == 0 || !keys.contains(&column.name) {
                    selected.push(coordinates.get(at));
                }
            }
        }
        if horizontal && selected.len() != df.columns.len() {
            return Err(SpecError::new(
                "Raw feature geometry lost column alignment during merge",
            ));
        }
        let mut mapped = IndexMap::new();
        for (column, coordinate) in df.columns.iter().zip(selected) {
            let Some(value) = coordinate else { continue };
            if mapped.insert(column.name.clone(), value.clone()).is_some() {
                return Err(SpecError::new(
                    "Decoded feature column names collide before geometry insertion",
                ));
            }
        }
        Some(mapped)
    } else {
        None
    };
    Ok(LoadedSource {
        warnings,
        frame: df,
        numeric_scope,
        header_unit,
        signal_type: signal,
        origins,
        raw_unit,
        raw_coordinates,
    })
}

fn join_key_columns(source: &SourceSpec) -> HashSet<String> {
    let mut cols = HashSet::new();
    if let Some(j) = &source.join {
        for k in [&j.left_on, &j.right_on] {
            if let Some(ks) = key_list(k) {
                cols.extend(ks);
            }
        }
    }
    cols
}

fn source_lexical_keys(source: &SourceSpec, spec: &DatasetSpec) -> HashSet<String> {
    let mut keys: HashSet<_> = key_list(&source.key).into_iter().flatten().collect();
    keys.extend(key_list(&spec.sample_index.key).into_iter().flatten());
    keys.extend(
        [
            &spec.sample_index.observation_id,
            &spec.sample_index.repetition_id,
            &spec.sample_index.group_id,
            &spec.sample_index.derive_from,
            &spec.repetition,
        ]
        .into_iter()
        .flatten()
        .cloned(),
    );
    if let Some(join) = &source.join {
        keys.extend(key_list(&join.right_on).into_iter().flatten());
    }
    for join in spec.sources.iter().filter_map(|peer| peer.join.as_ref()) {
        if join.right == source.id {
            keys.extend(key_list(&join.left_on).into_iter().flatten());
        }
    }
    keys
}

/// The role of each column. The `repetition` column is a target only when the configuration names
/// it as one or selects it alone.
fn split_roles(
    source: &SourceSpec,
    df: &Frame,
    repetition: Option<&str>,
) -> Result<Vec<(String, String)>, SpecError> {
    let headers = df.column_names();
    let dtypes = df.dtype_labels();
    let mut key_cols: HashSet<String> = key_list(&source.key)
        .unwrap_or_default()
        .into_iter()
        .collect();
    key_cols.extend(join_key_columns(source));
    key_cols.insert("filename_stem".into());
    key_cols.insert(row_idx_col(&source.id));

    let mut roles: Vec<(String, String)> = Vec::new();
    if source.role != Role::Mixed && source.columns.is_empty() {
        for col in &headers {
            if !key_cols.contains(col) {
                roles.push((col.clone(), source.role.value().to_string()));
            }
        }
        let other = |name: &str| {
            Some(name) != repetition && (source.role != Role::Targets || !is_sample_name(df, name))
        };
        if roles.iter().any(|(name, _)| other(name)) {
            roles.retain(|(name, _)| Some(name.as_str()) != repetition);
        }
        return Ok(roles);
    }

    let mut assigned: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let has_rest = source
        .columns
        .iter()
        .any(|cr| matches!(cr.select, Selector::Rest));
    for cr in &source.columns {
        let idxs = if let Selector::Auto { candidates } = &cr.select {
            let mut taken = key_cols.clone();
            if cr.role == Role::Targets && candidates.len() != 1 {
                taken.extend(repetition.map(String::from));
            }
            resolve_auto_selector(
                &source.id, cr.role, candidates, &headers, &dtypes, &assigned, &taken,
            )?
        } else {
            cr.select.resolve(&headers, &dtypes, &assigned)?
        };
        let chosen = matches!(cr.select, Selector::Names(_)) || idxs.len() == 1;
        for i in idxs {
            if assigned.contains(&i) {
                if source.strict_columns {
                    return Err(SpecError::new(format!(
                        "source '{}': column '{}' matched by multiple selectors (set strict_columns:false for first-match-wins)",
                        source.id, headers[i]
                    )));
                }
                continue;
            }
            assigned.insert(i);
            let label = Some(headers[i].as_str()) == repetition;
            if !key_cols.contains(&headers[i]) && (chosen || !label) {
                roles.push((headers[i].clone(), cr.role.value().to_string()));
            }
        }
    }
    let unmatched: Vec<&String> = headers
        .iter()
        .enumerate()
        .filter(|(i, h)| !assigned.contains(i) && !key_cols.contains(*h))
        .filter(|(_, h)| Some(h.as_str()) != repetition)
        .map(|(_, h)| h)
        .collect();
    if !unmatched.is_empty() && !has_rest {
        return Err(SpecError::new(format!(
            "source '{}': columns {unmatched:?} are unassigned and no 'rest' selector is present",
            source.id
        )));
    }
    Ok(roles)
}

/// Whether the column names samples. An identifier with decimals is a reference value.
fn is_sample_name(df: &Frame, name: &str) -> bool {
    let whole = |cell: &Cell| !matches!(cell, Cell::Float(v) if !v.is_nan() && v.fract() != 0.0);
    crate::infer::identity::names_samples(name)
        && (df.column(name)).is_some_and(|column| column.values.iter().all(whole))
}

/// Make metadata of the columns that name samples in a file of targets whose columns have no
/// declared roles: a model would learn `sample_id` as one more target. An identifier with decimals
/// is a reference value. The answer is a warning.
fn names_among_targets(
    source: &SourceSpec,
    df: &Frame,
    roles: &mut [(String, String)],
) -> Option<String> {
    if source.role != Role::Targets || !source.columns.is_empty() {
        return None;
    }
    let ids = |(name, _): &&mut (String, String)| is_sample_name(df, name);
    let (ids, targets): (Vec<_>, Vec<_>) = roles.iter_mut().partition(ids);
    if ids.is_empty() || targets.is_empty() {
        return None;
    }
    let list = |columns: &[&mut (String, String)]| {
        let names = columns.iter().map(|(name, _)| name.as_str());
        serde_json::json!(names.collect::<Vec<_>>()).to_string()
    };
    let (shown, all) = (list(&ids), list(&targets));
    for (_, role) in ids {
        *role = Role::Metadata.value().into();
    }
    Some(format!(
        "source '{}': {shown} names samples and is metadata, not a target; to predict it, declare the columns of the source: {{\"targets\": [...]}}. Its targets are {all}",
        source.id
    ))
}

#[allow(clippy::too_many_arguments)]
fn resolve_auto_selector(
    source_id: &str,
    role: Role,
    candidates: &[String],
    headers: &[String],
    dtypes: &[String],
    assigned: &std::collections::BTreeSet<usize>,
    key_cols: &HashSet<String>,
) -> Result<Vec<usize>, SpecError> {
    if !candidates.is_empty() {
        for name in candidates {
            if let Some(idx) = headers.iter().position(|h| h == name) {
                if !key_cols.contains(name) && !assigned.contains(&idx) {
                    return Ok(vec![idx]);
                }
            }
        }
        return Err(SpecError::new(format!(
            "source '{source_id}': auto selector with candidates {candidates:?} matched no available column (headers: {headers:?})"
        )));
    }
    let free: Vec<usize> = (0..headers.len())
        .filter(|i| !assigned.contains(i) && !key_cols.contains(&headers[*i]))
        .collect();
    let numeric: Vec<usize> = free
        .iter()
        .copied()
        .filter(|i| dtypes[*i] == "numeric")
        .collect();
    let non_numeric: Vec<usize> = free
        .iter()
        .copied()
        .filter(|i| dtypes[*i] != "numeric")
        .collect();
    match role {
        Role::Features => {
            if numeric.is_empty() {
                return Err(SpecError::new(format!("source '{source_id}': auto features selector found no unassigned numeric columns")));
            }
            Ok(numeric)
        }
        Role::Targets => {
            if numeric.is_empty() {
                return Err(SpecError::new(format!("source '{source_id}': auto targets selector found no unassigned numeric columns (provide explicit candidates for a categorical target)")));
            }
            Ok(vec![*numeric.last().unwrap()])
        }
        Role::Metadata => {
            if non_numeric.is_empty() {
                return Err(SpecError::new(format!("source '{source_id}': auto metadata selector found no unassigned non-numeric columns")));
            }
            Ok(non_numeric)
        }
        Role::Ignore => Ok(free),
        other => Err(SpecError::new(format!(
            "source '{source_id}': auto selector for role '{}' requires explicit candidates",
            other.value()
        ))),
    }
}

fn build_source_table(
    source: &SourceSpec,
    spec: &DatasetSpec,
    sources: &[InMemorySource],
    audits: &mut Vec<Value>,
    tabular_limits: Option<TabularReadLimits>,
    options: &NumericStorageOptions,
) -> Result<SourceTable, SpecError> {
    let LoadedSource {
        mut warnings,
        frame: mut df,
        numeric_scope,
        header_unit,
        signal_type: signal,
        origins,
        raw_unit,
        raw_coordinates,
    } = load_source_frame_mem(source, spec, sources, audits, tabular_limits)?;
    if let Some(column) = df
        .columns
        .iter()
        .find(|col| col.name.starts_with("__src_row_idx__"))
    {
        return Err(SpecError::new(format!("source '{}': reserved column name '{}' collides with a user-supplied column; rename it", source.id, column.name)));
    }

    if let Some(origins) = &origins {
        if !df.has_column("filename_stem") {
            df.add_str_column("filename_stem", origins.clone());
        }
    }
    // derive grouped sample id (e.g. mango_001_a -> mango_001) for vendor replicates
    let si = &spec.sample_index;
    if let (Some(from), Some(key)) = (&si.derive_from, si.key.as_str()) {
        if df.has_column(from) && !df.has_column(key) {
            let src = df.str_column(from);
            let derived: Vec<String> = match &si.derive_pattern {
                Some(pat) => {
                    let rx = regex::Regex::new(pat).map_err(|e| {
                        SpecError::new(format!("invalid derive strip_suffix /{pat}/: {e}"))
                    })?;
                    src.iter()
                        .map(|s| rx.replace_all(s, "").into_owned())
                        .collect()
                }
                None => src,
            };
            df.add_str_column(key, derived);
        }
    }
    let mut roles = split_roles(source, &df, spec.repetition.as_deref())?;
    warnings.extend(names_among_targets(source, &df, &mut roles));
    let is_target = |name: &str| roles.iter().any(|(c, r)| c == name && r == "targets");
    let repetition = spec.repetition.as_deref().filter(|name| !is_target(name));
    // Identity is never a feature/target role. It is retained separately as
    // aligned metadata for scientific traceability.
    for identity_column in [
        si.key.as_str(),
        si.observation_id.as_deref(),
        si.repetition_id.as_deref(),
        si.group_id.as_deref(),
        repetition,
    ]
    .into_iter()
    .flatten()
    {
        roles.retain(|(column, _)| column != identity_column);
        // Keep the actual values in the assembled frame as metadata. They are
        // needed to construct stable downstream identity and must never be
        // reconstructed from row position.
        if df.has_column(identity_column) {
            roles.push((identity_column.to_string(), "metadata".to_string()));
        }
    }
    let bands = |roles: &[(String, String)], df: &Frame| -> Vec<String> {
        let is_band = |name: &String| roles.iter().any(|(c, r)| c == name && r == "features");
        df.column_names().into_iter().filter(is_band).collect()
    };
    let decimal = |column: &str, row: usize| numeric_scope.decimal(column, row);
    let mut text_metadata = Vec::new();
    if source.text_is_metadata {
        let features = bands(&roles, &df);
        let texts = text_columns(&df, &features, decimal);
        // When every column is text, the decimal mark is wrong and the refusal shows a cell.
        if texts.len() < features.len() {
            for (column, role) in &mut roles {
                if texts.iter().any(|(name, _)| name == column) {
                    *role = "metadata".into();
                }
            }
            text_metadata = texts;
        }
    }
    let word_features = word_features(source, &df, &bands(&roles, &df), decimal);
    let features: Vec<&str> = roles
        .iter()
        .filter(|(_, role)| role == "features")
        .map(|(column, _)| column.as_str())
        .collect();
    if source.kind == SourceKind::Lookup && !features.is_empty() {
        return Err(SpecError::new(format!(
            "source '{}': a lookup table cannot supply features (number of columns: {}, first names: {}); write kind: 'table' to add them to X through the same join, or role: 'metadata' to keep them out of X",
            source.id,
            features.len(),
            crate::pyfmt::py_repr(&features.into_iter().take(5).collect())
        )));
    }
    let mut na = effective_params(&spec.params, &source.params).na;
    // nirs4all parity: metadata permits missing values and joins sample removal
    // only when that policy is explicitly requested.
    if source.role == Role::Metadata && na.policy != NaPolicy::RemoveSample {
        na.policy = NaPolicy::Ignore;
    }
    let before = bands(&roles, &df);
    let mut findings = Map::new();
    if df.counted && !before.is_empty() {
        findings.insert("counted".into(), true.into());
    }
    if let Some((column, row, text)) = text_in_spectra(&df, &before, |column, row| {
        numeric_scope.decimal(column, row)
    }) {
        let cell = serde_json::json!({"column": column, "row": row, "text": text});
        findings.insert("text_in_features".into(), cell);
        if !matches!(na.policy, NaPolicy::Auto | NaPolicy::Abort) {
            text_to_missing(&mut df, &before, |column, row| {
                numeric_scope.decimal(column, row)
            });
        }
    }
    let first_row = first_row_kind(source, spec, sources, &df, &before, &numeric_scope);
    if first_row == FirstRow::Sample && source.role == Role::Targets {
        df.numbered = true;
    }
    if first_row == FirstRow::Sample && !before.is_empty() {
        let declared = effective_params(&spec.params, &source.params)
            .has_header
            .is_some();
        findings.insert(
            "first_row_looks_like_a_sample".into(),
            serde_json::json!({"declared": declared}),
        );
    }
    let mut remove_rows = apply_role_na_policy(&mut df, &mut roles, &na)
        .map_err(|e| SpecError::new(format!("source '{}': {}", source.id, e.message)))?;
    if let Some(removed) = removed_columns(&before, &bands(&roles, &df)) {
        findings.insert("removed_columns".into(), serde_json::json!(removed));
        findings.insert("width".into(), before.len().into());
    }
    let row_idx_name = row_idx_col(&source.id);
    if df.has_column(&row_idx_name) {
        return Err(SpecError::new(format!(
            "source '{}': reserved column name '{row_idx_name}' collides with a user-supplied column; rename it",
            source.id
        )));
    }
    df.add_int_column(&row_idx_name, (0..df.n_rows as i64).collect());

    let key = key_list(&source.key);
    if let Some(absent) = key.iter().flatten().find(|name| !df.has_column(name)) {
        return Err(SpecError::new(format!(
            "source '{}': the key '{absent}' is not one of its columns, or its missing cells removed it (na.policy), and its rows cannot be paired by their place",
            source.id
        )));
    }
    let variations = load_variations(
        &mut warnings,
        source,
        spec,
        sources,
        &df,
        &roles,
        tabular_limits,
        &mut remove_rows,
        options,
    )?;
    let spec_signal = if spec.signal_type.value() != "auto" {
        Some(spec.signal_type.value().to_string())
    } else {
        None
    };
    Ok(SourceTable {
        warnings,
        source_id: source.id.clone(),
        df,
        numeric_scope,
        roles,
        key,
        partition: source.partition.map(|p| p.value().to_string()),
        kind: source.kind.value().to_string(),
        join: source.join.clone(),
        signal_type: signal.or(spec_signal),
        header_unit,
        raw_unit,
        raw_coordinates,
        variations,
        remove_rows,
        first_row,
        text_metadata,
        word_features,
        findings,
    })
}

/// The features of numbers whose name is a word when the names of most features are wavelengths,
/// unless the source names its features.
fn word_features(
    source: &SourceSpec,
    df: &Frame,
    features: &[String],
    decimal: impl Fn(&str, usize) -> char,
) -> Vec<String> {
    let named = |one: &ColumnRole| one.role == Role::Features && one.select != Selector::Rest;
    if source.columns.iter().any(named) {
        return vec![];
    }
    let is_word = |name: &&String| {
        // `1000#1` is a second column `1000`, and `0.85.1` a second column `0.85`.
        let bare = name.split_once('#').map_or(name.as_str(), |(bare, _)| bare);
        let bare = match bare.rsplit_once('.') {
            Some((first, _)) if features.iter().any(|other| other == first) => first,
            _ => bare,
        };
        let number = super::frame::numeric_view(bare, decimal(name, 0)).into_owned();
        crate::bands::band_positions(&[number]).is_none()
    };
    let mut words: Vec<String> = features.iter().filter(is_word).cloned().collect();
    // Spectra have more wavelengths than words. In a table of measurements or of markers, a word
    // is the usual name of a feature.
    if words.len() * 2 >= features.len() {
        return vec![];
    }
    words.retain(|name| df.column(name).is_some_and(Column::is_numeric_dtype));
    words
}

/// The metadata columns of the first source of a specification, which needs no spectra.
pub fn read_metadata(
    spec: &DatasetSpec,
    sources: &[InMemorySource],
    limits: Option<TabularReadLimits>,
) -> Result<Frame, SpecError> {
    let source = &spec.sources[0];
    let options = NumericStorageOptions::default();
    let table = build_source_table(source, spec, sources, &mut Vec::new(), limits, &options)?;
    let columns = table.roles.into_iter();
    let columns = columns.filter(|(_, role)| role == "metadata");
    Ok(table
        .df
        .select(&columns.map(|(name, _)| name).collect::<Vec<_>>()))
}

/// The spectra of the same partition that `header_unit: none` declares without an axis,
/// for targets or metadata that do not say whether they have a header row.
fn spectra_without_header<'a>(
    source: &SourceSpec,
    spec: &DatasetSpec,
    tables: &'a IndexMap<String, SourceTable>,
) -> Option<&'a SourceTable> {
    let params = effective_params(&spec.params, &source.params);
    let open = params.has_header.is_none()
        && matches!(params.header_unit, None | Some(HeaderUnit::None))
        && !matches!(source.role, Role::Features | Role::Mixed);
    let partition = source.partition.map(|part| part.value());
    tables.values().find(|table| {
        open && table.partition.as_deref() == partition
            && table.header_unit == "none"
            && has_role(table, "features")
    })
}

/// Read targets or metadata beside spectra without an axis. A first row of numbers is a
/// sample here too. One row less or more than the spectra tells a wrong reading: names of
/// classes that were read as a header, or the names 0, 1, 2 that pandas writes.
fn read_beside_spectra(
    source: &SourceSpec,
    spectra: &SourceTable,
    audits: &mut Vec<Value>,
    read: impl Fn(&SourceSpec, &mut Vec<Value>) -> Result<SourceTable, SpecError>,
) -> Result<SourceTable, SpecError> {
    let positions = |table: &SourceTable| {
        let mut names = table.roles.iter().map(|(name, _)| name).enumerate();
        names.all(|(column, name)| *name == column.to_string())
    };
    let mut source = source.clone();
    source.params.header_unit = Some(HeaderUnit::None);
    let mut seen = Vec::new();
    let table = read(&source, &mut seen)?;
    let (rows, expected) = (table.df.n_rows, spectra.df.n_rows);
    if rows + 1 == expected && positions(spectra) || rows == expected + 1 {
        source.params.has_header = Some(rows > expected);
        let mut other_seen = Vec::new();
        let mut other = read(&source, &mut other_seen)?;
        if other.df.n_rows == expected && positions(&other) {
            audits.append(&mut other_seen);
            let chosen = serde_json::json!({"has_header": rows > expected, "rows": expected});
            other
                .findings
                .insert("header_from_row_count".into(), chosen);
            return Ok(other);
        }
    }
    audits.append(&mut seen);
    Ok(table)
}

/// The axis of the decoded signals of a source, which is the same in all its records.
fn common_axis<'a>(
    matched: &[&'a InMemorySource],
    params: &LoadingParams,
) -> Result<Option<&'a Value>, SpecError> {
    let mut raw_axis: Option<&Value> = None;
    for input in matched {
        let SourcePayload::Records(records) = read_payload(input, params)? else {
            continue;
        };
        let name = select_signal(records, params, &input.name)?;
        let signal = |record| record_signal(record, name.as_deref());
        for signal in records.iter().filter_map(signal) {
            let axis = &signal["axis"];
            let values = &axis["values"];
            let coordinates = values.as_array().into_iter().flatten();
            for coordinate in coordinates.filter(|v| v.is_number()) {
                super::numeric::exact_json_number_f64(coordinate).map_err(SpecError::new)?;
            }
            if let Some(old) = raw_axis {
                let same = |(a, b): (&Value, &Value)| match (a.as_f64(), b.as_f64()) {
                    (Some(a), Some(b)) => a.to_bits() == b.to_bits(),
                    _ => a == b,
                };
                let equal = match (&old["values"], values) {
                    (Value::Array(a), Value::Array(b)) => {
                        a.len() == b.len() && a.iter().zip(b).all(same)
                    }
                    (a, b) => a == b,
                };
                if old["unit"] != axis["unit"] || !equal {
                    return Err(SpecError::new("Decoded feature axes differ across records"));
                }
            }
            raw_axis = Some(axis);
        }
    }
    Ok(raw_axis)
}

fn read_variation_frame_mem(
    variation: &VariationSpec,
    spec: &DatasetSpec,
    source: &SourceSpec,
    sources: &[InMemorySource],
    tabular_limits: Option<TabularReadLimits>,
    warnings: &mut Vec<String>,
) -> Result<(Frame, NumericScope), SpecError> {
    let mut params = effective_params(&spec.params, &source.params);
    if !variation.params.is_empty_value() {
        params = effective_params(&params, &variation.params);
    }
    defer_sample_removal(&mut params);
    let matched = resolve_inputs_mem(&variation.input, sources)?;
    if matched.is_empty() {
        return Err(SpecError::new(format!(
            "source '{}': variation '{}': no input files resolved",
            source.id, variation.name
        )));
    }
    let lexical_keys = HashSet::new();
    let mut frames: Vec<Frame> = matched
        .iter()
        .map(|s| {
            let limits = tabular_limits;
            frame_from_source(s, source, &params, limits, &lexical_keys, warnings)
        })
        .collect::<Result<_, _>>()?;
    common_axis(&matched, &params)?;
    warnings.extend(super::join::align_samples(
        &mut frames,
        source.role,
        &matched,
    )?);
    let names: Vec<String> = (0..frames.len()).map(|i| i.to_string()).collect();
    let scope = NumericScope::inputs(
        &frames,
        &matched
            .iter()
            .map(|input| input_decimal(input, &params))
            .collect::<Vec<_>>(),
        MergeMode::ConcatSamples,
        &names,
        &[],
    );
    if frames.len() > 1 {
        Ok((
            concat_samples_with_limits(&frames, &names, tabular_limits)?.0,
            scope,
        ))
    } else {
        Ok((frames.into_iter().next().unwrap(), scope))
    }
}

#[allow(clippy::too_many_arguments)]
fn load_variations(
    warnings: &mut Vec<String>,
    source: &SourceSpec,
    spec: &DatasetSpec,
    sources: &[InMemorySource],
    parent_df: &Frame,
    roles: &[(String, String)],
    tabular_limits: Option<TabularReadLimits>,
    remove_rows: &mut Option<Vec<bool>>,
    options: &NumericStorageOptions,
) -> Result<Vec<(String, Matrix)>, SpecError> {
    if source.variations.is_empty() {
        return Ok(vec![]);
    }
    if source.role != Role::Features && !roles.iter().any(|(_, r)| r == "features") {
        return Err(SpecError::new(format!(
            "source '{}': variations are only meaningful on a feature source (role/columns must declare 'features')",
            source.id
        )));
    }
    let feature_cols: Vec<String> = roles
        .iter()
        .filter(|(_, r)| r == "features")
        .map(|(c, _)| c.clone())
        .collect();
    if feature_cols.is_empty() {
        return Err(SpecError::new(format!(
            "source '{}': has variations but no feature columns to attach them to",
            source.id
        )));
    }
    let trained = FileBands {
        names: feature_cols,
        named: !parent_df.numbered,
        ..Default::default()
    };
    let parent_n = parent_df.n_rows;
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for variation in &source.variations {
        if !seen.insert(variation.name.clone()) {
            return Err(SpecError::new(format!(
                "source '{}': duplicate variation name '{}'",
                source.id, variation.name
            )));
        }
        let (vdf, scope) =
            read_variation_frame_mem(variation, spec, source, sources, tabular_limits, warnings)?;
        if vdf.n_rows != parent_n {
            return Err(SpecError::new(format!(
                "source '{}': variation '{}' has {} rows, expected {parent_n} (must row-align with the parent source)",
                source.id, variation.name, vdf.n_rows
            )));
        }
        let params = effective_params(
            &effective_params(&spec.params, &source.params),
            &variation.params,
        );
        if params.na.policy == NaPolicy::RemoveSample {
            let rows = remove_rows.get_or_insert_with(|| vec![false; parent_n]);
            for (remove, missing) in rows.iter_mut().zip(missing_rows(&vdf)) {
                *remove |= missing;
            }
        }
        let given = super::join::file_bands(&vdf);
        // A processing can have its own, entirely different set of headers.
        let names = if trained.named
            && given.named
            && trained.names.len() == given.names.len()
            && !crate::bands::share_names(&given.names, &trained.names)
        {
            given.names
        } else {
            let (order, told) =
                partition_columns(&trained, &given, &variation.name).map_err(SpecError::new)?;
            // A variation file can also hold the parent's targets and metadata.
            if order.len() == given.names.len() {
                warnings.extend(told);
            }
            order
                .into_iter()
                .map(|at| given.names[at].clone())
                .collect()
        };
        let arr = vdf
            .coerce_numeric_with_decimal(&names, options.features, |column, row| {
                scope.decimal(column, row)
            })
            .map_err(SpecError::new)?;
        out.push((variation.name.clone(), arr));
    }
    Ok(out)
}

fn has_role(table: &SourceTable, role: &str) -> bool {
    table.roles.iter().any(|(_, r)| r == role)
}

/// Load, role-split, join and partition `spec` into an [`AssembledDataset`],
/// using named in-memory sources (fs-free). `index_lists` supplies row indices
/// for `partitions.by=index_file` (keys: `train`/`test`/`predict`); `fold_file`
/// supplies parsed folds for `folds.file`. Both default empty/None.
pub fn assemble_in_memory(
    spec: &DatasetSpec,
    sources: &[InMemorySource],
    index_lists: &HashMap<String, Vec<i64>>,
    fold_file: Option<&FoldFile>,
) -> Result<AssembledDataset, SpecError> {
    assemble_in_memory_with_tabular_limits(spec, sources, index_lists, fold_file, None)
}

/// Assemble in-memory sources while applying parser budgets to every tabular
/// byte source and shape budgets before structured-frame and merge/join
/// allocations. Passing `None` is identical to [`assemble_in_memory`].
pub fn assemble_in_memory_with_tabular_limits(
    spec: &DatasetSpec,
    sources: &[InMemorySource],
    index_lists: &HashMap<String, Vec<i64>>,
    fold_file: Option<&FoldFile>,
    tabular_limits: Option<TabularReadLimits>,
) -> Result<AssembledDataset, SpecError> {
    assemble_in_memory_with_storage_and_tabular_limits(
        spec,
        sources,
        index_lists,
        fold_file,
        tabular_limits,
        &NumericStorageOptions::default(),
    )
}

pub fn assemble_in_memory_with_storage(
    spec: &DatasetSpec,
    sources: &[InMemorySource],
    index_lists: &HashMap<String, Vec<i64>>,
    fold_file: Option<&FoldFile>,
    options: &NumericStorageOptions,
) -> Result<AssembledDataset, SpecError> {
    assemble_in_memory_with_storage_and_tabular_limits(
        spec,
        sources,
        index_lists,
        fold_file,
        None,
        options,
    )
}

pub fn assemble_in_memory_with_storage_and_tabular_limits(
    spec: &DatasetSpec,
    sources: &[InMemorySource],
    index_lists: &HashMap<String, Vec<i64>>,
    fold_file: Option<&FoldFile>,
    tabular_limits: Option<TabularReadLimits>,
    options: &NumericStorageOptions,
) -> Result<AssembledDataset, SpecError> {
    if spec.repetitions.is_some() {
        return Err(SpecError::new("repetitions: `load_rows` joins the scans of the sources. This function keeps the rows of the files, which are not those of the samples"));
    }
    let mut audits: Vec<Value> = Vec::new();
    let mut tables: IndexMap<String, SourceTable> = IndexMap::new();
    for s in &spec.sources {
        let read = |source: &SourceSpec, audits: &mut Vec<Value>| {
            build_source_table(source, spec, sources, audits, tabular_limits, options)
        };
        let table = match spectra_without_header(s, spec, &tables) {
            Some(spectra) => read_beside_spectra(s, spectra, &mut audits, read)?,
            None => read(s, &mut audits)?,
        };
        tables.insert(s.id.clone(), table);
    }

    let mut partitions: Vec<String> = tables
        .values()
        .filter_map(|t| t.partition.clone())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    partitions.sort();

    let n_sources = tables
        .values()
        .filter(|t| t.kind != SourceKind::Lookup.value() && has_role(t, "features"))
        .count();
    // `repetition` groups repeated measurements of one sample and is opt-in;
    // `sample_index.repetition_id` is a per-scan index and never stands in for it.
    let repetition = spec.repetition.clone();
    let identity = IdentityProvenance {
        source_ids: tables
            .values()
            .filter(|table| table.kind != SourceKind::Lookup.value() && has_role(table, "features"))
            .map(|table| table.source_id.clone())
            .collect(),
        sample_id: (spec.sample_index.by.value() == "id")
            .then(|| spec.sample_index.key.as_str().map(str::to_string))
            .flatten(),
        observation_id: spec.sample_index.observation_id.clone(),
        repetition_id: spec.sample_index.repetition_id.clone(),
        group_id: spec.sample_index.group_id.clone(),
    };
    let mut assembled = AssembledDataset {
        name: spec.name.clone().unwrap_or_else(|| "dataset".into()),
        task_type: spec.task_type.value().to_string(),
        signal_type: spec.signal_type.value().to_string(),
        n_sources,
        blocks: IndexMap::new(),
        folds: vec![],
        fold_provenance: vec![],
        repetition,
        identity,
        aggregate: spec.aggregate.clone(),
        warnings: tables
            .values_mut()
            .flat_map(|t| std::mem::take(&mut t.warnings))
            .collect(),
        audits: vec![],
        findings: IndexMap::new(),
    };

    // The joined table of the training rows, and these rows in it.
    let mut training: Option<(Frame, Vec<usize>)> = None;
    if !partitions.is_empty() {
        // The in-memory route assembles a specification that nobody validated.
        crate::spec::validate::refuse_split_of_assigned_sources(spec)?;
        for table in tables
            .values()
            .filter(|t| t.partition.is_none() && t.kind != SourceKind::Lookup.value())
        {
            let message = format!(
                "source '{}' declares no partition while other sources do",
                table.source_id
            );
            // Without its metadata, X and y are still complete.
            if table
                .roles
                .iter()
                .any(|(_, role)| matches!(role.as_str(), "features" | "targets" | "weights"))
            {
                return Err(SpecError::new(format!(
                    "{message}: its rows would be dropped"
                )));
            }
            assembled
                .warnings
                .push(format!("{message}: its columns are not loaded"));
        }
        for part in &partitions {
            let part_tables: IndexMap<&String, &SourceTable> = tables
                .iter()
                .filter(|(_, table)| table.belongs_to(part))
                .collect();
            let (block, joined) = assemble_block(
                &part_tables,
                spec,
                &mut audits,
                &mut assembled.warnings,
                tabular_limits,
                options,
            )?;
            assembled.blocks.insert(part.clone(), block);
            if part == "train" {
                let rows = (0..joined.n_rows).collect();
                training = Some((joined, rows));
            }
        }
    } else {
        let all: IndexMap<&String, &SourceTable> = tables.iter().collect();
        let (block, combined) = assemble_block(
            &all,
            spec,
            &mut audits,
            &mut assembled.warnings,
            tabular_limits,
            options,
        )?;
        let mut train_rows = None;
        if spec.partitions.is_none() {
            train_rows = Some((0..combined.n_rows).collect());
            assembled.blocks.insert("train".into(), block);
        } else {
            let warnings = &mut assembled.warnings;
            let sources: Vec<_> = tables.values().collect();
            let masks = split_partition_mask(&combined, spec, &sources, index_lists, warnings)?;
            for (part, mask) in masks {
                if part == "train" {
                    train_rows = Some(
                        mask.iter()
                            .enumerate()
                            .filter_map(|(i, keep)| keep.then_some(i))
                            .collect(),
                    );
                }
                assembled.blocks.insert(part, slice_block(&block, &mask));
            }
        }
        training = train_rows.map(|rows| (combined, rows));
    }

    if let Some(column) = &assembled.repetition {
        let known = |block: &PartitionBlock| {
            let metadata = block.metadata.as_ref();
            metadata.is_some_and(|m| m.has_column(column)) || block.y_headers.contains(column)
        };
        if !assembled.blocks.values().any(known) {
            assembled.warnings.push(format!(
                "repetition column '{column}' is not in the metadata: repeated measurements are not grouped"
            ));
        }
    }
    warn_first_sheets(spec, sources, &mut assembled.warnings)?;
    warn_names_with_spaces(&mut assembled);
    warn_lost_samples(spec, &tables, &mut assembled.warnings);
    warn_targets_among_spectra(spec, &tables, &mut assembled.warnings);
    warn_columns_beside_bands(spec, &tables, &mut assembled.warnings);
    let found = tables
        .iter()
        .filter(|(_, table)| !table.findings.is_empty());
    assembled.findings = found
        .map(|(id, table)| (id.clone(), Value::Object(table.findings.clone())))
        .collect();
    warn_removed_columns(&assembled.findings, &mut assembled.warnings);
    warn_headers_from_row_counts(&assembled.findings, &mut assembled.warnings);
    refuse_unknown_names(spec, &assembled.blocks)?;
    assembled.audits = audits;
    let whole = partitions.is_empty();
    let in_training = |table: &&SourceTable| whole || table.belongs_to("train");
    let rows = training.as_ref().map(|(frame, training)| FoldRows {
        frame,
        training: training.clone(),
        whole,
        tables: tables.values().filter(in_training).collect(),
    });
    attach_folds(spec, fold_file, &mut assembled, rows)?;
    Ok(assembled)
}

/// Say which sheet is read when a workbook has several with rows and `sheet_name` names none.
fn warn_first_sheets(
    spec: &DatasetSpec,
    sources: &[InMemorySource],
    warnings: &mut Vec<String>,
) -> Result<(), SpecError> {
    let mut told = HashSet::new();
    for source in &spec.sources {
        let params = effective_params(&spec.params, &source.params);
        if params.format.values.contains_key("sheet_name") {
            continue;
        }
        for file in resolve_inputs_mem(&source.input, sources)? {
            let SourcePayload::Sheets(sheets) = read_payload(file, &params)? else {
                continue;
            };
            let mut others = sheets.iter().skip(1).filter(|(_, rows)| !rows.is_empty());
            if let Some((other, _)) = others.next().filter(|_| told.insert(&file.name)) {
                warnings.push(format!(
                    "{}: the workbook has several sheets, and '{}' is read because it is the first; \
                     declare sheet_name for another one, as sheet_name: '{other}'",
                    file.name, sheets[0].0,
                ));
            }
        }
    }
    Ok(())
}

/// Warn when one table gives the same column as a feature and as a target. A file can hold several.
fn warn_targets_among_spectra(
    spec: &DatasetSpec,
    tables: &IndexMap<String, SourceTable>,
    warnings: &mut Vec<String>,
) {
    let columns = |source: &SourceSpec, role: &str| -> Vec<&str> {
        let table = tables.get(&source.id).filter(|_| source.input.is_string());
        let roles = table.map_or(&[][..], |table| &table.roles);
        let held = roles.iter().filter(|(_, held)| held == role);
        held.map(|(name, _)| name.as_str()).collect()
    };
    let chosen = |source: &SourceSpec| {
        let format = effective_params(&spec.params, &source.params).format.values;
        ["member", "sheet_name", "key", "variable"].map(|option| format.get(option).cloned())
    };
    for source in &spec.sources {
        let targets = columns(source, "targets");
        let same_table =
            |other: &&SourceSpec| other.input == source.input && chosen(other) == chosen(source);
        for other in spec.sources.iter().filter(same_table) {
            let spectra = columns(other, "features");
            let both: Vec<&str> = targets
                .iter()
                .filter(|name| spectra.contains(name))
                .copied()
                .collect();
            if let Some(last) = both.last() {
                warnings.push(format!(
                    "{}: {} column(s) are features and targets at once, for example '{last}', so a model can \
                     read its target; name the target in target_column, or select the columns of each",
                    crate::pyfmt::py_str_scalar(&source.input),
                    both.len(),
                ));
            }
        }
    }
}

/// Say which columns of texts became metadata, and which columns of numbers stay features beside
/// wavelengths although their name is a word. The files with the same columns share a message.
fn warn_columns_beside_bands(
    spec: &DatasetSpec,
    tables: &IndexMap<String, SourceTable>,
    warnings: &mut Vec<String>,
) {
    let mut texts: IndexMap<Vec<&str>, (Vec<String>, &str)> = IndexMap::new();
    let mut words: IndexMap<Vec<&str>, Vec<String>> = IndexMap::new();
    let mut nameless = Vec::new();
    for source in &spec.sources {
        let Some(table) = tables.get(&source.id) else {
            continue;
        };
        let file = crate::pyfmt::py_str_scalar(&source.input);
        if let Some((_, text)) = table.text_metadata.first() {
            let names = table.text_metadata.iter().map(|(name, _)| name.as_str());
            let entry = texts.entry(names.collect()).or_insert((vec![], text));
            entry.0.push(file.clone());
        }
        let unit = effective_params(&spec.params, &source.params).header_unit;
        let unit = unit
            .map(|unit| unit.value())
            .filter(|unit| super::loaders::is_wavelength(unit));
        if let Some(unit) =
            unit.filter(|_| table.header_unit == "index" && has_role(table, "features"))
        {
            nameless.push((file.clone(), unit));
        }
        // `warn_targets_among_spectra` speaks of a target of the same file.
        let same = spec.sources.iter().filter(|o| o.input == source.input);
        let same = same.filter_map(|other| tables.get(&other.id));
        let targets: HashSet<&str> = same
            .flat_map(|table| &table.roles)
            .filter(|(_, role)| role == "targets")
            .map(|(name, _)| name.as_str())
            .collect();
        let named = table.word_features.iter().map(String::as_str);
        let named: Vec<&str> = named.filter(|name| !targets.contains(name)).collect();
        if !named.is_empty() {
            words.entry(named).or_default().push(file);
        }
    }
    // Five names show which columns they are.
    let listed = |names: &[&str]| {
        let shown = names.iter().take(5).map(|name| format!("'{name}'"));
        let more = if names.len() > 5 { ", ..." } else { "" };
        format!("{}{more}", shown.collect::<Vec<_>>().join(", "))
    };
    for (names, (files, text)) in texts {
        warnings.push(format!(
            "{}: {} column(s) hold text, as '{text}', and are read as metadata, not as spectra: {}",
            files.join(", "),
            names.len(),
            listed(&names),
        ));
    }
    for (file, unit) in nameless {
        warnings.push(format!(
            "{file}: the columns have no names, so its header_unit '{unit}' has no effect"
        ));
    }
    for (names, files) in words {
        warnings.push(format!(
            "{}: {} column(s) of numbers have a word as their name and are features beside the \
             wavelengths: {}; to leave them out of the spectra, name them {METADATA_KEYS}",
            files.join(", "),
            names.len(),
            listed(&names),
        ));
    }
}

/// Warn when the number of spectra decided whether a file has a header row.
fn warn_headers_from_row_counts(findings: &IndexMap<String, Value>, warnings: &mut Vec<String>) {
    for (source, found) in findings {
        if let Some(chosen) = found.get("header_from_row_count") {
            let (read, other) = match chosen["has_header"] == true {
                true => ("column names", "false"),
                false => ("a sample", "true"),
            };
            warnings.push(format!(
                "source '{source}': its first row is read as {read}, because the spectra have {} rows; \
                 declare has_header: {other} if this is wrong",
                chosen["rows"],
            ));
        }
    }
}

/// Warn when `remove_feature` leaves out more than a tenth of the columns of a source.
fn warn_removed_columns(findings: &IndexMap<String, Value>, warnings: &mut Vec<String>) {
    for (source, found) in findings {
        let removed = found["removed_columns"].as_array().map_or(0, Vec::len);
        let width = found["width"].as_u64().unwrap_or(0);
        if removed as u64 * 10 > width {
            warnings.push(format!(
                "source '{source}': na.policy 'remove_feature' removed {removed} of {width} columns"
            ));
        }
    }
}

/// Warn about names of samples or groups that differ only by spaces at the ends:
/// they stay two names.
fn warn_names_with_spaces(assembled: &mut AssembledDataset) {
    let identity = &assembled.identity;
    let columns: IndexSet<&String> = [
        &identity.sample_id,
        &identity.group_id,
        &assembled.repetition,
    ]
    .into_iter()
    .flatten()
    .collect();
    let mut warnings = Vec::new();
    for column in columns {
        let blocks = assembled.blocks.values();
        let values = blocks.filter_map(|b| b.metadata.as_ref()?.column(column));
        let mut first: HashMap<&str, &str> = HashMap::new();
        let pair = values.flat_map(|c| &c.values).find_map(|cell| {
            let Cell::Str(name) = cell else { return None };
            let other = *first.entry(name.trim()).or_insert(name);
            (other != name).then_some((other, name))
        });
        if let Some((other, name)) = pair {
            warnings.push(format!("column '{column}': the names '{other}' and '{name}' differ only by spaces at the ends; they are two names, so correct the file if they are one"));
        }
    }
    assembled.warnings.extend(warnings);
}

/// Refuse a grouping by a name that is no metadata column and no target of the
/// assembled data.
fn refuse_unknown_names(
    spec: &DatasetSpec,
    blocks: &IndexMap<String, PartitionBlock>,
) -> Result<(), SpecError> {
    let mut columns: IndexSet<String> = IndexSet::new();
    for block in blocks.values() {
        columns.extend(block.metadata.iter().flat_map(Frame::column_names));
        columns.extend(block.y_headers.iter().cloned());
    }
    let index = &spec.sample_index;
    // "y" is the target value in the Python SDK.
    let aggregate = spec.aggregate.as_ref().and_then(|a| a.by.as_ref());
    let aggregate = aggregate.filter(|by| *by != "y");
    for (field, name) in [
        ("sample_index.group_id", index.group_id.as_ref()),
        ("sample_index.repetition_id", index.repetition_id.as_ref()),
        ("aggregate.by", aggregate),
    ] {
        if let Some(name) = name.filter(|name| !columns.contains(*name)) {
            let quoted = crate::pyfmt::py_repr(&name.as_str().into());
            let is_key = spec.sources.iter().any(|source| {
                let mut keys = key_list(&source.key).into_iter().flatten();
                keys.any(|key| key == *name) || join_key_columns(source).contains(name)
            });
            let remedy = if is_key {
                format!("; {quoted} is only a join key: to keep its values, set sample_index: {{by: id, key: {name}}}")
            } else {
                String::new()
            };
            return Err(SpecError::new(format!(
                "{field}: {quoted} is not a column of the data; metadata columns and targets: {}{remedy}",
                crate::pyfmt::py_repr(&columns.into_iter().collect())
            )));
        }
    }
    Ok(())
}

fn same_names_moved<T: Eq + std::hash::Hash>(left: &[T], right: &[T]) -> bool {
    left != right && left.iter().collect::<HashSet<_>>() == right.iter().collect::<HashSet<_>>()
}

/// Refuse to pair by position two files that name the same samples in other rows.
fn refuse_moved_names(
    combined: &Frame,
    t: &SourceTable,
    primary_id: &str,
) -> Result<(), SpecError> {
    for column in &t.df.columns {
        let Some(other) = combined.columns.iter().find(|c| c.name == column.name) else {
            continue;
        };
        if !crate::infer::identity::is_id_like_name(&column.name) {
            continue;
        }
        let key = [column.name.clone()];
        let moved = if other.names.is_empty() || column.names.is_empty() {
            same_names_moved(&combined.join_key_tuples(&key), &t.df.join_key_tuples(&key))
        } else {
            same_names_moved(&other.names, &column.names)
        };
        if moved {
            return Err(SpecError::new(format!(
                "source '{}': its column '{}' names the same samples as '{primary_id}', but in other rows; declare it as the join key, \
                 with `key: {name}` in each of the `sources` and `sample_index: {{by: id, key: {name}}}`",
                t.source_id, column.name, name = column.name
            )));
        }
    }
    Ok(())
}

/// Warn when two tables that are paired by position have columns of sample names that differ in some
/// rows: with one title, or with two titles and the same names in other rows.
fn warn_other_names(
    combined: &Frame,
    t: &SourceTable,
    primary_id: &str,
    warnings: &mut Vec<String>,
) {
    let rows = combined.n_rows;
    if t.df.n_rows != rows {
        return;
    }
    let is_id = |column: &&Column| crate::infer::identity::is_id_like_name(&column.name);
    let mut warn = |ids: &Column, others: &[&Column], of_table: bool| {
        let names: Vec<_> = (0..rows).map(|row| ids.join_key_at(row)).collect();
        let known: HashSet<_> = names.iter().flatten().collect();
        for other in others {
            let twins = other.name == ids.name;
            // The names stand on one row each, or a column of two sites would name samples.
            if !twins && known.len() < rows.max(2) {
                continue;
            }
            let own = |row| other.join_key_at(row).filter(|name| known.contains(name));
            let shared: HashSet<_> = match twins {
                true => (0..rows).filter_map(own).collect(),
                false => (0..rows).map_while(own).collect(),
            };
            if shared.len() * 2 <= known.len() || !twins && shared.len() < rows {
                continue;
            }
            let differ = |row: &usize| other.join_key_at(*row) != names[*row];
            let differ = (0..rows).filter(differ).count();
            if differ > 0 {
                let (own, first) = if of_table {
                    (ids, *other)
                } else {
                    (*other, ids)
                };
                warnings.push(format!(
                    "source '{}' is paired with '{primary_id}' by position, and the samples in its column '{}' and \
                     in the column '{}' of '{primary_id}' differ on {differ} of {rows} rows; put the rows of both in \
                     the same order, or declare the join key",
                    t.source_id, own.name, first.name,
                ));
            }
        }
    };
    let (ids, features): (Vec<_>, Vec<_>) = combined.columns.iter().partition(is_id);
    let own: Vec<_> = t.df.columns.iter().collect();
    for ids in ids {
        warn(ids, &own, false);
    }
    // A pair of two such columns is already compared.
    for ids in t.df.columns.iter().filter(is_id) {
        warn(ids, &features, true);
    }
}

fn row_align(
    combined: &Frame,
    t: &SourceTable,
    primary_id: &str,
    limits: Option<TabularReadLimits>,
) -> Result<Frame, SpecError> {
    if t.df.n_rows != combined.n_rows {
        return Err(SpecError::new(format!(
            "source '{}' ({} rows) is not row-aligned with '{primary_id}' ({} rows); supply a join key",
            t.source_id, t.df.n_rows, combined.n_rows
        )));
    }
    let (merged, _) = concat_features_with_limits(
        &[combined.clone(), t.df.clone()],
        &[primary_id.to_string(), t.source_id.clone()],
        None,
        limits,
    )?;
    Ok(merged)
}

fn join_onto(
    combined: &Frame,
    primary: &SourceTable,
    t: &SourceTable,
    audits: &mut Vec<Value>,
    warnings: &mut Vec<String>,
    limits: Option<TabularReadLimits>,
) -> Result<(Frame, Option<Vec<String>>), SpecError> {
    if let Some(j) = &t.join {
        let left_on = key_list(&j.left_on);
        let right_on = key_list(&j.right_on).or_else(|| t.key.clone());
        if let (Some(left_on), Some(right_on)) = (&left_on, &right_on) {
            let missing_l: Vec<&String> =
                left_on.iter().filter(|c| !combined.has_column(c)).collect();
            let missing_r: Vec<&String> = right_on.iter().filter(|c| !t.df.has_column(c)).collect();
            if !missing_l.is_empty() || !missing_r.is_empty() {
                return Err(SpecError::new(format!(
                    "source '{}': join keys not found (left missing {missing_l:?} in assembled data, right missing {missing_r:?} in '{}')",
                    t.source_id, t.source_id
                )));
            }
            let left_name = j.left.clone().unwrap_or_else(|| primary.source_id.clone());
            let (out, audit) = join_tables_with_limits(
                combined,
                &t.df,
                left_on,
                right_on,
                j.cardinality,
                j.coverage,
                &left_name,
                &t.source_id,
                limits,
            )?;
            audits.push(serde_json::json!({"join": audit.operation, "dropped": audit.dropped_rows.len(), "warnings": audit.warnings}));
            warnings.extend(audit.warnings);
            return Ok((out, Some(right_on.clone())));
        }
        if j.cardinality == Cardinality::OneToOne {
            refuse_moved_names(combined, t, &primary.source_id)?;
            warn_other_names(combined, t, &primary.source_id, warnings);
            return row_align(combined, t, &primary.source_id, limits).map(|frame| (frame, None));
        }
        return Err(SpecError::new(format!(
            "source '{}': {} join needs explicit left_on/right_on",
            t.source_id,
            j.cardinality.value()
        )));
    }
    // no join spec: align by a shared key (1:1) if both declare one, else row order
    if let (Some(lkeys), Some(rkeys)) = (&primary.key, &t.key) {
        if lkeys.iter().all(|c| combined.has_column(c)) && rkeys.iter().all(|c| t.df.has_column(c))
        {
            let (out, audit) = join_tables_with_limits(
                combined,
                &t.df,
                lkeys,
                rkeys,
                Cardinality::OneToOne,
                Coverage::Complete,
                &primary.source_id,
                &t.source_id,
                limits,
            )?;
            warnings.extend(audit.warnings);
            return Ok((out, Some(rkeys.clone())));
        }
    }
    // A key on the first source only declares row order for this source: a
    // confirmed `row_order` pairing removes its key and its join.
    if primary.key.is_none() {
        refuse_moved_names(combined, t, &primary.source_id)?;
        warn_other_names(combined, t, &primary.source_id, warnings);
    }
    row_align(combined, t, &primary.source_id, limits).map(|frame| (frame, None))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod path_reference_tests;

#[cfg(test)]
mod delimiter_resolution_tests;

#[cfg(test)]
mod validation_partition_tests;

#[cfg(test)]
mod strict_partition_fold_tests;

#[cfg(test)]
mod native_column_ownership_tests;

#[cfg(test)]
mod partition_label_contract_tests;

#[cfg(test)]
mod partition_numeric_identity_tests;
