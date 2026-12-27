// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::pyfmt::py_repr_str;
use crate::spec::dataset_spec::DatasetSpec;
use crate::spec::enums::{PartitionBy, UnknownPolicy};
use crate::spec::SpecError;
use indexmap::IndexMap;
use serde_json::Value;

use super::super::folds::{self, Fold};
use super::super::frame::{Cell, Frame, JoinKey};
use super::super::numeric;
use super::{AssembledDataset, FoldProvenance};

#[derive(Debug, PartialEq, Eq, Hash)]
enum PartitionLabelKey {
    Text(String),
    Numeric(JoinKey),
}

fn partition_numeric_key(cell: &Cell) -> Option<JoinKey> {
    match cell {
        Cell::Float(value) if *value == 0.0 && value.is_sign_negative() => {
            Some(JoinKey::Num(value.to_bits()))
        }
        _ => cell.join_key(),
    }
}

fn partition_json_numeric_key(value: &Value, float32: bool) -> Option<JoinKey> {
    if float32 {
        let rounded = numeric::NumericStorage::Float32
            .json_number(value, None)
            .ok()?;
        return partition_numeric_key(&Cell::Float(rounded));
    }
    if let Some(integer) = value.as_i64() {
        return Cell::Int(integer).join_key();
    }
    if let Some(integer) = value.as_u64() {
        // The existing identity domain has an exact unsigned key; never widen it.
        return Some(JoinKey::Uint(integer));
    }
    let number = value.as_f64()?;
    if !number.is_finite() {
        return None;
    }
    partition_numeric_key(&Cell::Float(number))
}

fn partition_declared_keys(values: &[Value], float32: bool) -> HashSet<PartitionLabelKey> {
    static TOKEN: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\A-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?\z").unwrap()
    });
    let mut keys = HashSet::new();
    for value in values {
        keys.insert(PartitionLabelKey::Text(
            crate::pyfmt::py_str_scalar(value).to_lowercase(),
        ));
        let number = match value {
            Value::Number(_) => Some(value.clone()),
            Value::String(text) if TOKEN.is_match(text) => {
                crate::canonical_json::parse_json_value(text).ok()
            }
            _ => None,
        };
        if let Some(key) = number
            .as_ref()
            .and_then(|number| partition_json_numeric_key(number, float32))
        {
            keys.insert(PartitionLabelKey::Numeric(key));
        }
    }
    keys
}

pub(super) fn split_partition_mask(
    df: &Frame,
    spec: &DatasetSpec,
    index_lists: &HashMap<String, Vec<i64>>,
) -> Result<IndexMap<String, Vec<bool>>, SpecError> {
    let n = df.n_rows;
    let p = match &spec.partitions {
        Some(p) if p.by.is_some() => p,
        _ => {
            let mut m = IndexMap::new();
            m.insert("train".into(), vec![true; n]);
            return Ok(m);
        }
    };
    match p.by.unwrap() {
        PartitionBy::Column => {
            let column = p.column.as_deref().unwrap_or("");
            if !df.has_column(column) {
                return Err(SpecError::new(format!(
                    "partitions.column '{column}' not found in the assembled data (columns: {:?})",
                    df.column_names()
                )));
            }
            p.validate_column_values()?;
            let source_column = df.column(column).expect("partition column exists");
            let float32 = source_column.source_dtype.as_deref() == Some("float32");
            let values = [
                ("train_values", &p.train_values),
                ("test_values", &p.test_values),
                ("val_values", &p.val_values),
                ("predict_values", &p.predict_values),
            ];
            let declared: Vec<_> = values
                .iter()
                .map(|(_, list)| partition_declared_keys(list, float32))
                .collect();
            // Reuse the frame's identity projection for retained exact u64 carriers.
            let numeric_keys = df.join_key_tuples(&[column.to_string()]);
            let col: Vec<Option<PartitionLabelKey>> = source_column
                .values
                .iter()
                .enumerate()
                .map(|(row, cell)| match cell {
                    Cell::Na => None,
                    Cell::Float(value) if value.is_nan() => None,
                    Cell::Float(value) if value.is_infinite() => Some(PartitionLabelKey::Text(
                        if value.is_sign_negative() {
                            "-inf"
                        } else {
                            "inf"
                        }
                        .into(),
                    )),
                    Cell::Bool(_) => {
                        Some(PartitionLabelKey::Text(cell.to_str_scalar().to_lowercase()))
                    }
                    Cell::Int(_) | Cell::Float(_) => {
                        partition_numeric_key(cell).map(PartitionLabelKey::Numeric)
                    }
                    Cell::Str(text) if source_column.numeric_text_at(row) => {
                        let negative_zero = text.trim().starts_with('-')
                            && numeric::checked_decimal_f64(text.trim())
                                .is_ok_and(|v| v == 0.0 && v.is_sign_negative());
                        let key = if negative_zero {
                            Some(JoinKey::Num((-0.0f64).to_bits()))
                        } else {
                            numeric_keys[row]
                                .as_ref()
                                .and_then(|keys| keys.first())
                                .cloned()
                        };
                        key.map(|key| match key {
                            // Retained refused numerics are local lexical labels
                            // when ignored, never approximate numeric aliases.
                            JoinKey::Lexeme(token) => PartitionLabelKey::Text(token.to_lowercase()),
                            key => PartitionLabelKey::Numeric(key),
                        })
                    }
                    Cell::Str(_) => {
                        Some(PartitionLabelKey::Text(cell.to_str_scalar().to_lowercase()))
                    }
                })
                .collect();
            let mut matches: Vec<Vec<bool>> = declared
                .iter()
                .map(|keys| {
                    col.iter()
                        .map(|key| key.as_ref().is_some_and(|key| keys.contains(key)))
                        .collect()
                })
                .collect();
            for row in 0..n {
                let owners: Vec<_> = values
                    .iter()
                    .zip(&matches)
                    .filter_map(|((name, _), mask)| mask[row].then_some(*name))
                    .collect();
                if owners.len() > 1 {
                    return Err(SpecError::new(format!(
                        "partitions.column '{column}': row {row} matches both '{}' and '{}'",
                        owners[0], owners[1]
                    )));
                }
            }
            let unknown: Vec<bool> = (0..n)
                .map(|row| !matches.iter().any(|mask| mask[row]))
                .collect();
            let predict_mask = matches.pop().expect("four partition lists");
            let val_mask = matches.pop().expect("four partition lists");
            let mut test_mask = matches.pop().expect("four partition lists");
            let mut train_mask = matches.pop().expect("four partition lists");
            if unknown.iter().any(|&u| u) {
                match p.unknown_policy {
                    UnknownPolicy::Error => {
                        let rows = (0..n).filter(|row| unknown[*row]);
                        let labels = rows.map(|row| match &source_column.values[row] {
                            Cell::Na => "an empty cell".to_string(),
                            cell => py_repr_str(&cell.to_str_scalar()),
                        });
                        let labels = labels.collect::<BTreeSet<_>>();
                        let shown = labels.iter().take(5).cloned().collect::<Vec<_>>();
                        return Err(SpecError::new(format!(
                            "partitions: unknown values in '{column}': {}",
                            shown.join(", ")
                        )));
                    }
                    UnknownPolicy::Train => {
                        for (m, u) in train_mask.iter_mut().zip(&unknown) {
                            *m |= u;
                        }
                    }
                    UnknownPolicy::Test => {
                        for (m, u) in test_mask.iter_mut().zip(&unknown) {
                            *m |= u;
                        }
                    }
                    UnknownPolicy::Drop => {}
                }
            }
            let mut masks: IndexMap<String, Vec<bool>> = IndexMap::new();
            masks.insert("train".into(), train_mask);
            masks.insert("test".into(), test_mask);
            if !p.val_values.is_empty() {
                masks.insert("val".into(), val_mask);
            }
            if !p.predict_values.is_empty() {
                masks.insert("predict".into(), predict_mask);
            }
            Ok(masks
                .into_iter()
                .filter(|(_, m)| m.iter().any(|&b| b))
                .collect())
        }
        PartitionBy::Index => mask_from_index_lists(
            &[
                ("train", &p.train),
                ("test", &p.test),
                ("val", &p.val),
                ("predict", &p.predict),
            ],
            n,
            "partitions",
        ),
        PartitionBy::IndexFile => {
            // Index lists were read from index_file by the facade and supplied
            // in-memory. A referenced partition file that was not supplied is an
            // error (the facade only omits a key when the spec omits the file).
            let load = |part: &str, file: &Option<String>| -> Result<Value, SpecError> {
                match file {
                    Some(_) => match index_lists.get(part) {
                        Some(v) => Ok(Value::from(v.clone())),
                        None => Err(SpecError::new(format!(
                            "index file: '{part}' partition file content not supplied"
                        ))),
                    },
                    None => Ok(Value::Null),
                }
            };
            let train = load("train", &p.train_file)?;
            let test = load("test", &p.test_file)?;
            let val = load("val", &p.val_file)?;
            let predict = load("predict", &p.predict_file)?;
            mask_from_index_lists(
                &[
                    ("train", &train),
                    ("test", &test),
                    ("val", &val),
                    ("predict", &predict),
                ],
                n,
                "index file",
            )
        }
        PartitionBy::Files => Err(SpecError::new(
            "partitions.by=files is not supported by the assembler",
        )),
    }
}

pub(super) fn mask_from_index_lists(
    by_part: &[(&str, &Value)],
    n: usize,
    source: &str,
) -> Result<IndexMap<String, Vec<bool>>, SpecError> {
    let mut masks: IndexMap<String, Vec<bool>> = IndexMap::new();
    let mut seen: HashMap<i64, String> = HashMap::new();
    for (part, raw) in by_part {
        let Some(arr) = raw.as_array() else {
            if raw.is_null() {
                continue;
            }
            return Err(SpecError::new(format!(
                "{source}: '{part}' must be a list of row indices"
            )));
        };
        // Python `[int(v) for v in raw]`: coerce ints/floats/int-strings, raise
        // on anything else (don't silently drop, which would omit requested rows).
        let idx_list: Vec<i64> = arr
            .iter()
            .map(|v| {
                crate::pyfmt::py_int(v).ok_or_else(|| {
                    SpecError::new(format!(
                        "{source}: '{part}' contains a non-integer index {}",
                        crate::pyfmt::py_repr(v)
                    ))
                })
            })
            .collect::<Result<_, _>>()?;
        if idx_list.iter().any(|&i| i < 0 || i >= n as i64) {
            return Err(SpecError::new(format!(
                "{source}: '{part}' contains out-of-range indices (n={n})"
            )));
        }
        if idx_list.iter().collect::<HashSet<_>>().len() != idx_list.len() {
            return Err(SpecError::new(format!(
                "{source}: '{part}' contains duplicate indices"
            )));
        }
        for &i in &idx_list {
            if let Some(other) = seen.get(&i) {
                if other != part {
                    return Err(SpecError::new(format!(
                        "{source}: row {i} listed in both '{other}' and '{part}' (partitions must be disjoint)"
                    )));
                }
            }
            seen.insert(i, part.to_string());
        }
        let mut m = vec![false; n];
        for &i in &idx_list {
            m[i as usize] = true;
        }
        masks.insert(part.to_string(), m);
    }
    if masks.is_empty() {
        return Err(SpecError::new(format!(
            "{source}: no partition lists provided"
        )));
    }
    Ok(masks)
}

pub(super) fn attach_folds(
    spec: &DatasetSpec,
    fold_inline: Option<&[Fold]>,
    assembled: &mut AssembledDataset,
    combined_df: Option<&Frame>,
    train_rows: Option<&[usize]>,
) -> Result<(), SpecError> {
    let Some(folds) = &spec.folds else {
        return Ok(());
    };
    let block = assembled.blocks.get("train").ok_or_else(|| {
        SpecError::new("folds require a train block; only training rows may declare folds")
    })?;
    let n_rows = combined_df.map(|f| f.n_rows).unwrap_or(block.n_samples);
    let training: Vec<usize> = if combined_df.is_some() {
        train_rows.unwrap_or_default().to_vec()
    } else {
        (0..n_rows).collect()
    };
    let positions: HashMap<usize, i64> = training
        .iter()
        .enumerate()
        .map(|(pos, row)| (*row, pos as i64))
        .collect();
    let raw: Vec<Fold> = if !folds.inline.is_empty() {
        folds::parse_json(&Value::Array(folds.inline.clone()))?
    } else if let Some(column) = folds.column.as_deref().filter(|s| !s.is_empty()) {
        let combined = combined_df.ok_or_else(|| SpecError::new(format!("folds.column='{column}' requires a single combined frame (it does not apply with explicit per-source partitions)")))?;
        let col = combined.column(column).ok_or_else(|| {
            SpecError::new(format!(
                "folds.column='{column}' not found in the assembled data (columns: {:?})",
                combined.column_names()
            ))
        })?;
        let mut distinct: Vec<(String, Vec<usize>)> = Vec::new();
        for (i, cell) in col.values.iter().enumerate() {
            if matches!(cell, Cell::Na) || matches!(cell, Cell::Float(f) if f.is_nan()) {
                continue;
            }
            if !positions.contains_key(&i) {
                return Err(SpecError::new(format!(
                    "folds.column='{column}': only training rows may have fold labels"
                )));
            }
            let key = cell.to_str_scalar();
            match distinct.iter_mut().find(|(k, _)| *k == key) {
                Some((_, rows)) => rows.push(i),
                None => distinct.push((key, vec![i])),
            }
        }
        distinct.sort_by(|a, b| a.0.cmp(&b.0));
        if distinct.is_empty() {
            return Err(SpecError::new(format!(
                "folds.column='{column}' has no non-NaN values"
            )));
        }
        distinct
            .into_iter()
            .map(|(_, val_rows)| {
                let set: HashSet<usize> = val_rows.iter().copied().collect();
                (
                    training
                        .iter()
                        .filter(|i| !set.contains(*i))
                        .map(|i| *i as i64)
                        .collect(),
                    val_rows.iter().map(|i| *i as i64).collect(),
                )
            })
            .collect()
    } else if folds.file.as_deref().filter(|s| !s.is_empty()).is_some() {
        fold_inline
            .ok_or_else(|| {
                SpecError::new("folds.file content not supplied (not browser-reachable)")
            })?
            .to_vec()
    } else {
        vec![]
    };
    for (train, val) in &raw {
        for (name, side) in [("train", train), ("val", val)] {
            let mut seen = HashSet::new();
            for &index in side {
                let row = usize::try_from(index)
                    .ok()
                    .filter(|i| *i < n_rows)
                    .ok_or_else(|| {
                        SpecError::new(format!(
                            "folds.{name}: index out of range for {n_rows} frame rows"
                        ))
                    })?;
                if !positions.contains_key(&row) {
                    return Err(SpecError::new(format!(
                        "folds.{name}: only training rows may declare folds"
                    )));
                }
                if !seen.insert(index) {
                    return Err(SpecError::new(format!("folds.{name}: duplicate indices")));
                }
            }
        }
        if train.iter().any(|i| val.contains(i)) {
            return Err(SpecError::new(
                "fold train and validation sides must be disjoint",
            ));
        }
    }
    let provenance = combined_df
        .or(block.metadata.as_ref())
        .and_then(|frame| fold_provenance_from_frame(spec, frame, &raw))
        .unwrap_or_default();
    let mapped = raw
        .iter()
        .map(|(train, val)| {
            (
                train.iter().map(|i| positions[&(*i as usize)]).collect(),
                val.iter().map(|i| positions[&(*i as usize)]).collect(),
            )
        })
        .collect();
    assembled.fold_provenance = provenance;
    assembled.folds = mapped;
    Ok(())
}

fn fold_provenance_from_frame(
    spec: &DatasetSpec,
    frame: &Frame,
    folds: &[Fold],
) -> Option<Vec<FoldProvenance>> {
    let identity_column = spec.sample_index.observation_id.as_deref().or_else(|| {
        (spec.sample_index.by.value() == "id")
            .then(|| spec.sample_index.key.as_str())
            .flatten()
    })?;
    let values = frame.column(identity_column)?;
    if values.values.len() != frame.n_rows {
        return None;
    }
    folds
        .iter()
        .map(|(train, validation)| {
            let translate = |indices: &[i64]| -> Option<Vec<String>> {
                indices
                    .iter()
                    .map(|index| {
                        usize::try_from(*index)
                            .ok()
                            .and_then(|index| values.values.get(index))
                            .and_then(|cell| match cell {
                                Cell::Na => None,
                                Cell::Float(value) if value.is_nan() => None,
                                _ => Some(cell.to_str_scalar()),
                            })
                            .filter(|value| !value.trim().is_empty())
                    })
                    .collect()
            };
            Some(FoldProvenance {
                train_observation_ids: translate(train)?,
                validation_observation_ids: translate(validation)?,
            })
        })
        .collect()
}
