// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later

use std::collections::{HashMap, HashSet};

use crate::spec::dataset_spec::DatasetSpec;
use crate::spec::enums::{Cardinality, SourceKind};
use crate::spec::SpecError;
use indexmap::{IndexMap, IndexSet};
use serde_json::Value;

use super::super::frame::{numeric_view, Cell, Column, Frame, Matrix};
use super::super::loaders::{effective_params, is_comma_pair, TabularReadLimits};
use super::super::numeric::{self, NumericStorageOptions, PrecisionRecord};
use super::super::package;
use super::{has_role, join_onto, key_list, row_idx_col, PartitionBlock, SourceTable};

type RoleColumns = IndexMap<String, (String, String)>;

/// Collect roles and native names in frame merge order, including unassigned
/// keys and internal columns in name ownership. Dropped right keys claim nothing.
fn collect_roles(
    combined: &Frame,
    merge_steps: &[(&SourceTable, Option<Vec<String>>)],
) -> (RoleColumns, IndexMap<String, String>) {
    let mut role_cols = RoleColumns::new();
    let mut native_cols = IndexMap::new();
    let mut seen = HashSet::new();
    for (table, dropped_keys) in merge_steps {
        let left_names = seen.clone();
        for column in &table.df.columns {
            let col = &column.name;
            if dropped_keys.as_ref().is_some_and(|keys| keys.contains(col)) {
                continue;
            }
            let name = if dropped_keys.is_some() {
                if left_names.contains(col) {
                    format!("{col}__{}", table.source_id)
                } else {
                    col.clone()
                }
            } else if seen.contains(col) {
                format!("{}__{col}", table.source_id)
            } else {
                col.clone()
            };
            seen.insert(name.clone());
            if !combined.has_column(&name) {
                continue;
            }
            native_cols.insert(name.clone(), col.clone());
            if let Some((_, role)) = table.roles.iter().find(|(name, _)| name == col) {
                role_cols.insert(name, (role.clone(), table.source_id.clone()));
            }
        }
    }
    (role_cols, native_cols)
}

/// A column name of `source`. On an axis in nm or cm-1 it is a number, with the
/// decimal separator of the cells. `975.6#1` is a second point at 975.6.
fn axis_header(name: &str, source: &SourceTable) -> String {
    if matches!(source.header_unit.as_str(), "nm" | "cm-1") {
        let number = match name.split_once('#') {
            Some((number, n)) if n.parse::<usize>().is_ok() => number,
            _ => name,
        };
        let view = numeric_view(number, source.numeric_scope.decimal(name, 0));
        if view.parse::<f64>().is_ok_and(f64::is_finite) {
            return view.into_owned();
        }
    }
    name.to_string()
}

pub(super) fn assemble_block(
    tables: &IndexMap<&String, &SourceTable>,
    spec: &DatasetSpec,
    audits: &mut Vec<Value>,
    warnings: &mut Vec<String>,
    limits: Option<TabularReadLimits>,
    options: &NumericStorageOptions,
) -> Result<(PartitionBlock, Frame), SpecError> {
    let feature_tables: Vec<&SourceTable> = tables
        .values()
        .filter(|t| t.kind != SourceKind::Lookup.value() && has_role(t, "features"))
        .copied()
        .collect();
    if feature_tables.is_empty() {
        return Err(SpecError::new("partition has no feature source"));
    }
    let primary = feature_tables[0];
    let mut combined = primary.df.clone();
    let mut merge_steps = vec![(primary, None)];
    let mut repeated = false;
    for t in tables.values() {
        if t.source_id == primary.source_id {
            continue;
        }
        let (frame, dropped_keys) = join_onto(&combined, primary, t, audits, warnings, limits)?;
        combined = frame;
        merge_steps.push((t, dropped_keys));
        if t.join
            .as_ref()
            .is_some_and(|join| join.cardinality == Cardinality::OneToMany)
        {
            repeated |= combined.has_duplicate_keys(&[row_idx_col(&primary.source_id)]);
        }
    }

    if spec.sample_index.by.value() == "id" {
        if let Some(key) = spec.sample_index.key.as_str() {
            if !combined.has_column(key) {
                return Err(SpecError::new(format!(
                    "source '{}': declared sample identity '{key}' missing in this partition",
                    primary.source_id
                )));
            }
        }
    }

    let mut keep = vec![true; combined.n_rows];
    for table in tables.values() {
        if let Some(remove) = &table.remove_rows {
            let positions = combined.numeric_column_f64(&row_idx_col(&table.source_id));
            if positions.len() != combined.n_rows {
                return Err(SpecError::new(format!("source '{}': row-index column lost during assembly; NA samples cannot be aligned", table.source_id)));
            }
            for (keep_row, original_row) in keep.iter_mut().zip(positions) {
                *keep_row &= original_row.is_finite()
                    && original_row >= 0.0
                    && remove
                        .get(original_row as usize)
                        .is_some_and(|remove| !remove);
            }
        }
    }
    let joined = repeated.then(|| {
        let kept = (0_i64..).zip(&keep).filter(|(_, keep)| **keep);
        (kept.map(|(row, _)| row).collect(), combined.n_rows)
    });
    if keep.iter().any(|keep_row| !keep_row) {
        let removed = keep.iter().filter(|keep_row| !**keep_row).count();
        combined = combined.mask_rows(&keep);
        audits.push(serde_json::json!({"operation": "remove_na_samples", "removed": removed}));
    }

    combined.joined = joined;

    let (role_cols, native_cols) = collect_roles(&combined, &merge_steps);
    let owners = tables.values().map(|table| {
        let rows = combined.numeric_column_f64(&row_idx_col(&table.source_id));
        (table.source_id.as_str(), (*table, rows))
    });
    let owners: HashMap<_, _> = owners.collect();
    let decimal = |name: &str, row: usize| {
        let owner = role_cols.get(name).map(|(_, owner)| owner.as_str());
        let Some((table, rows)) = owner.and_then(|owner| owners.get(owner)) else {
            return '.';
        };
        let original = &native_cols[name];
        let position = rows.get(row).copied().unwrap_or(f64::NAN);
        if position.is_finite() && position >= 0.0 {
            table.numeric_scope.decimal(original, position as usize)
        } else {
            '.'
        }
    };
    for column in &combined.columns {
        let selected = role_cols
            .get(&column.name)
            .is_some_and(|(role, _)| role != "ignore")
            || key_list(&spec.sample_index.key).is_some_and(|keys| keys.contains(&column.name))
            || [
                spec.sample_index.observation_id.as_deref(),
                spec.sample_index.repetition_id.as_deref(),
                spec.sample_index.group_id.as_deref(),
            ]
            .into_iter()
            .flatten()
            .any(|key| key == column.name);
        if selected {
            for (row, cell) in column.values.iter().enumerate() {
                if matches!(cell, Cell::Float(value) if value.is_infinite()) {
                    return Err(SpecError::new("Observed numeric values must be finite"));
                }
                if !column.numeric_text_at(row) {
                    continue;
                }
                if let Cell::Str(text) = cell {
                    let body = text.trim().trim_start_matches(['+', '-']);
                    if !body.is_empty() && body.bytes().all(|b| b.is_ascii_digit()) {
                        if !numeric::integer_in_domain(text) {
                            return Err(SpecError::new(
                                "Integer numeric text is outside the supported i64/u64 domain",
                            ));
                        }
                    } else {
                        numeric::checked_decimal_f64(text.trim()).map_err(SpecError::new)?;
                    }
                }
            }
        }
    }
    let combined_names = combined.column_names();
    let mut block = PartitionBlock {
        n_samples: combined.n_rows,
        ..Default::default()
    };

    for ft in &feature_tables {
        let cols: Vec<String> = combined_names
            .iter()
            .filter(|c| {
                role_cols
                    .get(*c)
                    .map(|(r, s)| r == "features" && s == &ft.source_id)
                    .unwrap_or(false)
            })
            .cloned()
            .collect();
        if cols.is_empty() {
            continue;
        }
        block.source_ids.push(ft.source_id.clone());
        let headers: Vec<String> = cols
            .iter()
            .map(|c| axis_header(&native_cols[c], ft))
            .collect();
        block.x.push(
            combined
                .coerce_numeric_with_decimal(&cols, options.features, decimal)
                .map_err(SpecError::new)?,
        );
        let coordinates = if let Some(raw) = &ft.raw_coordinates {
            headers
                .iter()
                .map(|name| raw.get(name).cloned())
                .collect::<Option<Vec<_>>>()
        } else {
            package::header_coordinates(&headers).map_err(SpecError::new)?
        };
        block
            .feature_names
            .push((!ft.df.numbered).then(|| headers.clone()));
        // Names such as `5000 cm-1` give their unit, when nobody declared one.
        let own = ft.raw_unit.is_none() && ft.raw_coordinates.is_none() && !ft.df.numbered;
        let written = own.then(|| crate::bands::written_unit(&headers)).flatten();
        let unit = written.unwrap_or(&ft.header_unit).to_string();
        block.feature_axes.push(vec![serde_json::json!({
            "name":package::feature_axis_name(&unit),
            "unit":ft.raw_unit.as_deref().or(written),"coordinates":coordinates
        })]);
        block
            .representation_ids
            .push(package::repr_ids::SIGNAL_1D.into());
        block.feature_headers.push(headers);
        block.header_units.push(unit);
        block.signal_types.push(ft.signal_type.clone());
        let mut src_proc: Vec<(String, Matrix)> = Vec::new();
        if !ft.variations.is_empty() {
            let idx_col = row_idx_col(&ft.source_id);
            // A row without a match in this source has no number, and no variation.
            let row_idx: Vec<Option<usize>> = combined
                .numeric_column_f64(&idx_col)
                .iter()
                .map(|&v| (!v.is_nan()).then_some(v as usize))
                .collect();
            for (name, arr) in &ft.variations {
                let (mut data, mut validity) = (Vec::new(), Vec::new());
                for row in &row_idx {
                    match row.map(|row| row * arr.n_cols..(row + 1) * arr.n_cols) {
                        Some(cells) => {
                            data.extend_from_slice(&arr.data[cells.clone()]);
                            validity.extend_from_slice(&arr.validity[cells]);
                        }
                        None => {
                            data.resize(data.len() + arr.n_cols, f64::NAN);
                            validity.resize(validity.len() + arr.n_cols, false);
                        }
                    }
                }
                src_proc.push((
                    name.clone(),
                    Matrix {
                        validity,
                        precision: arr.precision.clone(),
                        data,
                        n_rows: row_idx.len(),
                        n_cols: arr.n_cols,
                    },
                ));
            }
        }
        block.processings.push(src_proc);
    }

    let target_cols: Vec<String> = combined_names
        .iter()
        .filter(|c| {
            role_cols
                .get(*c)
                .map(|(r, _)| r == "targets")
                .unwrap_or(false)
        })
        .cloned()
        .collect();
    if !target_cols.is_empty() {
        let numbered = |col: &String| tables[&role_cols[col].1].df.numbered;
        block.numbered_targets = target_cols.iter().all(numbered);
        block.counted_targets = target_cols
            .iter()
            .all(|col| tables[&role_cols[col].1].df.counted);
        let unnamed = |col| !block.numbered_targets && numbered(col);
        let mut counts = HashMap::new();
        for col in &target_cols {
            if !unnamed(col) {
                *counts.entry(&native_cols[col]).or_insert(0usize) += 1;
            }
        }
        let target_headers: Vec<String> = target_cols
            .iter()
            .enumerate()
            .map(|(place, col)| {
                if unnamed(col) {
                    format!("column_{place}")
                } else if counts[&native_cols[col]] == 1 {
                    native_cols[col].clone()
                } else {
                    col.clone()
                }
            })
            .collect();
        let mut seen = HashSet::new();
        if target_headers.iter().any(|name| !seen.insert(name)) {
            return Err(SpecError::new(format!(
                "target export labels must be unique, got {target_headers:?}"
            )));
        }
        let mode = spec
            .params
            .categorical
            .map(|c| c.value().to_string())
            .unwrap_or_else(|| "auto".into());
        let numeric_columns = target_cols
            .iter()
            .filter(|name| combined.column(name).unwrap().is_numeric_dtype())
            .cloned()
            .collect::<Vec<_>>();
        let numeric_source = combined.numeric_source_dtype(&numeric_columns);
        let precision = PrecisionRecord::select(numeric_source.as_deref(), options.targets)
            .map_err(SpecError::new)?;
        let mut y_cols: Vec<Vec<f64>> = Vec::new();
        let mut cats: IndexMap<String, Value> = IndexMap::new();
        for (c, header) in target_cols.iter().zip(&target_headers) {
            let owner_id = &role_cols[c].1;
            let source = spec
                .sources
                .iter()
                .find(|source| source.id.as_str() == owner_id.as_str())
                .expect("target source exists");
            let params = effective_params(&spec.params, &source.params);
            let target_mode = params.categorical.map(|mode| mode.value()).unwrap_or(&mode);
            let column = combined.column(c).unwrap();
            let cells: Vec<String> = column
                .values
                .iter()
                .filter(|cell| {
                    !matches!(cell, Cell::Na) && !matches!(cell, Cell::Float(v) if v.is_nan())
                })
                .map(Cell::to_str_scalar)
                .collect();
            static DOT: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
                regex::Regex::new(r"^[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
                    .unwrap()
            });
            if target_mode == "auto"
                && column.source_dtype.as_deref() != Some("object")
                && params
                    .decimal_separator
                    .as_deref()
                    .is_none_or(str::is_empty)
                && cells.iter().any(|cell| is_comma_pair(cell))
                && cells
                    .iter()
                    .all(|cell| is_comma_pair(cell) || DOT.is_match(cell.trim()))
            {
                return Err(SpecError::new(format!("source '{}': file {} target column '{}' contains numeric comma data; declare params.decimal_separator",source.id,source.input,c)));
            }
            let (enc, mapping) = encode_categorical_with_storage(
                column,
                target_mode,
                &precision,
                matches!(
                    spec.task_type.value(),
                    "classification" | "binary" | "multiclass"
                ),
                |row| decimal(c, row),
            )?;
            y_cols.push(enc);
            if let Some(m) = mapping {
                cats.insert(header.clone(), m);
            }
        }
        let mut matrix = column_stack(&y_cols);
        matrix.precision = precision;
        block.y = Some(matrix);
        block.y_headers = target_headers;
        block.y_categorical = cats;
    }

    let weight_cols: Vec<String> = combined_names
        .iter()
        .filter(|c| {
            role_cols
                .get(*c)
                .map(|(r, _)| r == "weights")
                .unwrap_or(false)
        })
        .cloned()
        .collect();
    if !weight_cols.is_empty() {
        if weight_cols.len() > 1 {
            return Err(SpecError::new(format!(
                "only one 'weights' column is supported, got {weight_cols:?}"
            )));
        }
        let precision = PrecisionRecord::select(
            combined.numeric_source_dtype(&weight_cols).as_deref(),
            options.weights,
        )
        .map_err(SpecError::new)?;
        let column = combined.column(&weight_cols[0]).unwrap();
        block.weights = Some(
            column
                .values
                .iter()
                .enumerate()
                .map(|(row, cell)| {
                    cell.to_numeric_with_decimal(
                        precision.dtype,
                        column.source_dtype.as_deref(),
                        decimal(&weight_cols[0], row),
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(SpecError::new)?,
        );
        block.weights_validity = block
            .weights
            .as_ref()
            .map(|values| values.iter().map(|value| !value.is_nan()).collect());
        block.weights_precision = precision;
        block.weights_header = Some(weight_cols[0].clone());
    }

    let mut meta_cols: Vec<String> = combined_names
        .iter()
        .filter(|c| {
            role_cols
                .get(*c)
                .map(|(r, _)| r == "metadata")
                .unwrap_or(false)
        })
        .cloned()
        .collect();
    // Identity columns are exempt from ordinary roles so they can drive joins
    // without leaking into X. Preserve them explicitly in the assembled IR:
    // downstream scientific adapters must never recreate IDs from row position.
    // Keep the source order stable and ignore unavailable columns here; the
    // bridge performs a typed preflight and names the missing capability.
    for column in [
        spec.sample_index.key.as_str(),
        spec.sample_index.observation_id.as_deref(),
        spec.sample_index.repetition_id.as_deref(),
        spec.sample_index.group_id.as_deref(),
        // A repetition column that is only a join key has no role of its own.
        spec.repetition
            .as_deref()
            .filter(|name| !role_cols.contains_key(*name)),
    ]
    .into_iter()
    .flatten()
    {
        if combined.has_column(column) && !meta_cols.iter().any(|name| name == column) {
            meta_cols.push(column.to_string());
        }
    }
    if !meta_cols.is_empty() {
        block.metadata = Some(combined.select(&meta_cols));
    }
    Ok((block, combined))
}

#[cfg(test)]
pub(super) fn encode_categorical(
    col: &Column,
    mode: &str,
) -> Result<(Vec<f64>, Option<Value>), SpecError> {
    encode_categorical_with_storage(col, mode, &PrecisionRecord::default(), false, |_| '.')
}
fn encode_categorical_with_storage(
    col: &Column,
    mode: &str,
    precision: &PrecisionRecord,
    classification: bool,
    decimal: impl Fn(usize) -> char,
) -> Result<(Vec<f64>, Option<Value>), SpecError> {
    // Only untyped columns need inference. A text array can name classes "01" and "1".
    let text = || {
        col.source_dtype.as_deref() == Some("object")
            || col.values.iter().enumerate().any(|(row, cell)| {
                matches!(cell, Cell::Str(_)) && cell.to_numeric_view(decimal(row)).is_nan()
            })
    };
    if mode == "auto" && !col.is_numeric_dtype() && text() {
        if precision.requested_dtype.is_some() {
            return Err(SpecError::new(
                "Numeric precision request for string targets is unsupported",
            ));
        }
        // pandas factorize over str(values): codes in first-appearance order.
        let mut categories = IndexSet::new();
        let mut codes = Vec::with_capacity(col.values.len());
        for v in &col.values {
            if matches!(v, Cell::Na) || matches!(v, Cell::Float(f) if f.is_nan()) {
                codes.push(f64::NAN);
                continue;
            }
            let (code, _) = categories.insert_full(v.to_str_scalar());
            codes.push(code as f64);
        }
        let categories: Vec<_> = categories.into_iter().collect();
        Ok((
            codes,
            Some(if let Some(dtype) = &col.source_dtype {
                serde_json::json!({ "categories": categories, "source_dtype": dtype })
            } else {
                serde_json::json!({ "categories": categories })
            }),
        ))
    } else {
        Ok((
            col.values
                .iter()
                .enumerate()
                .map(|(row, cell)| {
                    if classification {
                        let value = cell.to_numeric_with_decimal(
                            numeric::NumericStorage::Float64,
                            None,
                            decimal(row),
                        )?;
                        if value.is_nan() {
                            return Ok(value);
                        }
                        if value.fract() != 0.0 || value.abs() > 9_007_199_254_740_991.0 {
                            return Err("Classification requires portable integer labels".into());
                        }
                        numeric::validate_label(value as i64, precision.dtype)?;
                    }
                    cell.to_numeric_with_decimal(
                        precision.dtype,
                        col.source_dtype.as_deref(),
                        decimal(row),
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(SpecError::new)?,
            None,
        ))
    }
}

fn column_stack(cols: &[Vec<f64>]) -> Matrix {
    let n_cols = cols.len();
    let n_rows = cols.first().map(|c| c.len()).unwrap_or(0);
    let mut data = Vec::with_capacity(n_rows * n_cols);
    for row in 0..n_rows {
        for c in cols {
            data.push(c[row]);
        }
    }
    Matrix::new(data, n_rows, n_cols)
}

pub(super) fn slice_block(block: &PartitionBlock, mask: &[bool]) -> PartitionBlock {
    let take = |m: &Matrix| -> Matrix {
        let data: Vec<f64> = (0..m.n_rows)
            .filter(|&r| mask[r])
            .flat_map(|r| m.data[r * m.n_cols..(r + 1) * m.n_cols].iter().copied())
            .collect();
        Matrix {
            validity: (0..m.n_rows)
                .filter(|&r| mask[r])
                .flat_map(|r| m.validity[r * m.n_cols..(r + 1) * m.n_cols].iter().copied())
                .collect(),
            precision: m.precision.clone(),
            data,
            n_rows: mask.iter().filter(|&&b| b).count(),
            n_cols: m.n_cols,
        }
    };
    PartitionBlock {
        n_samples: mask.iter().filter(|&&b| b).count(),
        source_ids: block.source_ids.clone(),
        x: block.x.iter().map(take).collect(),
        feature_headers: block.feature_headers.clone(),
        feature_names: block.feature_names.clone(),
        feature_axes: block.feature_axes.clone(),
        representation_ids: block.representation_ids.clone(),
        header_units: block.header_units.clone(),
        signal_types: block.signal_types.clone(),
        processings: block
            .processings
            .iter()
            .map(|src| src.iter().map(|(n, m)| (n.clone(), take(m))).collect())
            .collect(),
        y: block.y.as_ref().map(take),
        y_headers: block.y_headers.clone(),
        numbered_targets: block.numbered_targets,
        counted_targets: block.counted_targets,
        y_categorical: block.y_categorical.clone(),
        metadata: block.metadata.as_ref().map(|f| f.mask_rows(mask)),
        weights: block.weights.as_ref().map(|w| {
            w.iter()
                .zip(mask)
                .filter(|(_, &m)| m)
                .map(|(v, _)| *v)
                .collect()
        }),
        weights_header: block.weights_header.clone(),
        weights_validity: block.weights_validity.as_ref().map(|v| {
            v.iter()
                .zip(mask)
                .filter_map(|(v, m)| m.then_some(*v))
                .collect()
        }),
        weights_precision: block.weights_precision.clone(),
    }
}
