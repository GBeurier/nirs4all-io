// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Relational merge/join engine on [`Frame`] (ports `materialize/join.py`).
//!
//! `concat_samples` stacks rows after matching bands or targets. `concat_features`
//! stacks column-blocks (by key or row order); `join_tables` is a single
//! cross-source join honoring cardinality, duplicate rules, coverage, and a
//! dropped-row audit; `merge_by_key` chains 1:1 joins on a shared key.

use std::collections::{HashMap, HashSet};

use crate::bands::{partition_columns, FileBands};
use crate::spec::enums::{Cardinality, Coverage, Role};
use crate::spec::SpecError;

use super::frame::{Cell, Column, Frame, JoinKey};
use super::loaders::TabularReadLimits;

/// A join error is a `SpecError` (cardinality / duplicate-key / coverage).
pub type JoinError = SpecError;

#[derive(Debug, Clone, Default)]
pub struct JoinAudit {
    pub operation: String,
    pub n_left: usize,
    pub n_right: usize,
    pub n_result: usize,
    pub n_matched: usize,
    pub dropped_rows: Vec<String>,
    pub warnings: Vec<String>,
}

fn keys(on: &[String]) -> Vec<String> {
    on.to_vec()
}

fn require_columns(frame: &Frame, cols: &[String], where_: &str) -> Result<(), SpecError> {
    let missing: Vec<&String> = cols.iter().filter(|c| !frame.has_column(c)).collect();
    if !missing.is_empty() {
        return Err(SpecError::new(format!(
            "{where_}: key column(s) {missing:?} not found (have {:?})",
            frame.column_names()
        )));
    }
    Ok(())
}

pub(super) fn file_bands(table: &Frame) -> FileBands {
    FileBands {
        names: table.column_names(),
        named: !table.numbered,
        counted: table.counted,
        ..Default::default()
    }
}

/// Stack in input order, using the first file with a header to name the columns.
pub(super) fn align_samples(
    frames: &mut [Frame],
    role: Role,
    files: &[&super::assemble::InMemorySource],
) -> Result<Vec<String>, SpecError> {
    let first = frames.iter().position(|f| !f.numbered).unwrap_or(0);
    let mut warnings = Vec::new();
    let mut unnamed = Vec::new();
    let trained = file_bands(&frames[first]);
    for (i, frame) in frames.iter_mut().enumerate() {
        if i == first {
            continue;
        }
        let given = file_bands(frame);
        let mut told = Vec::new();
        let order = match role {
            Role::Targets => crate::training_record::target_columns(
                trained.labels(),
                trained.names.len(),
                given.labels(),
                given.names.len(),
                given.counted,
                &mut told,
            )
            .map_err(SpecError::new)?,
            Role::Features => {
                let (columns, notices) = partition_columns(&trained, &given, "concat_samples")
                    .map_err(SpecError::new)?;
                told = notices;
                columns
            }
            _ => continue, // Mixed tables use the schema union below.
        };
        if given.named {
            warnings.extend(told);
        } else if !told.is_empty() {
            unnamed.push(files[i].name.as_str());
        }
        let mut columns = frame.columns.drain(..).map(Some).collect::<Vec<_>>();
        frame.columns = order
            .into_iter()
            .zip(&trained.names)
            .map(|(index, name)| {
                let mut column = columns[index].take().unwrap();
                column.name.clone_from(name);
                column
            })
            .collect();
    }
    if !unnamed.is_empty() {
        warnings.push(format!(
            "{}: columns have no names and are read by position in the order of {}",
            unnamed.join(", "),
            files[first].name
        ));
    }
    Ok(warnings)
}

/// Vertically stack rows with a schema-union of columns; track per-row origin.
pub fn concat_samples(frames: &[Frame], names: &[String]) -> (Frame, Vec<String>, JoinAudit) {
    if frames.is_empty() {
        return (
            Frame::empty(),
            vec![],
            JoinAudit {
                operation: "concat_samples".into(),
                ..Default::default()
            },
        );
    }
    let mut origins = Vec::new();
    for (frame, name) in frames.iter().zip(names) {
        origins.extend(std::iter::repeat_n(name.clone(), frame.n_rows));
    }
    let mut union = indexmap::IndexMap::<&str, usize>::new();
    for column in frames.iter().flat_map(|frame| &frame.columns) {
        *union.entry(&column.name).or_default() += 1;
    }
    let total_rows: usize = frames.iter().map(|f| f.n_rows).sum();
    let columns: Vec<Column> = union
        .keys()
        .copied()
        .map(|name| {
            let mut cells = Vec::with_capacity(total_rows);
            let mut numeric_text = Vec::with_capacity(total_rows);
            for f in frames {
                match f.column(name) {
                    Some(col) => {
                        cells.extend(col.values.iter().cloned());
                        numeric_text.extend(col.values.iter().enumerate().map(|(row, cell)| {
                            matches!(cell, Cell::Str(_)) && col.numeric_text_at(row)
                        }));
                    }
                    None => {
                        cells.extend(std::iter::repeat_n(Cell::Na, f.n_rows));
                        numeric_text.extend(std::iter::repeat_n(false, f.n_rows));
                    }
                }
            }
            let columns = || frames.iter().filter_map(|f| f.column(name));
            let dtype = super::frame::common_dtype(columns());
            let numeric = |c: &Column| c.dtype == crate::infer::table::ColDtype::Numeric;
            let mixed_bool =
                cells.iter().any(|cell| matches!(cell, Cell::Bool(_))) && columns().any(numeric);
            let mut column = if mixed_bool {
                Column {
                    values: cells,
                    ..Column::text(name, std::iter::empty())
                }
            } else {
                Column::from_cells(name, cells)
            };
            if numeric_text.iter().any(|numeric| *numeric) {
                column.numeric_text = numeric_text;
            }
            if columns().all(numeric) && !mixed_bool && !column.is_numeric_dtype() {
                column.dtype = crate::infer::table::ColDtype::Numeric;
                column.numeric_kind = crate::infer::table::NumericKind::Float;
            }
            column.with_source_dtype(dtype)
        })
        .collect();
    let mut audit = JoinAudit {
        operation: "concat_samples".into(),
        n_result: total_rows,
        ..Default::default()
    };
    let n_not_shared = union
        .values()
        .filter(|&&count| count != frames.len())
        .count();
    if n_not_shared > 0 {
        audit.warnings.push(format!(
            "concat_samples schema-union: {n_not_shared} column(s) not shared across files were null-filled"
        ));
    }
    (
        Frame {
            numbered: frames.iter().all(|f| f.numbered),
            counted: frames.iter().all(|f| f.counted),
            ..Frame::from_columns(columns, &frames[0].header_unit)
        },
        origins,
        audit,
    )
}

/// Horizontally stack column-blocks for the same samples (by key or row order).
pub fn concat_features(
    frames: &[Frame],
    names: &[String],
    key: Option<&[String]>,
) -> Result<(Frame, JoinAudit), SpecError> {
    concat_features_with_limits(frames, names, key, None)
}

/// Check the exact schema-union allocation before concatenating sample rows.
pub fn concat_samples_with_limits(
    frames: &[Frame],
    names: &[String],
    limits: Option<TabularReadLimits>,
) -> Result<(Frame, Vec<String>, JoinAudit), SpecError> {
    if let Some(limits) = limits {
        let rows = frames
            .iter()
            .try_fold(0u64, |count, frame| count.checked_add(frame.n_rows as u64))
            .ok_or_else(|| SpecError::new("load limit exceeded: concat rows overflow"))?;
        let columns: HashSet<_> = frames
            .iter()
            .flat_map(|frame| frame.columns.iter().map(|column| &column.name))
            .collect();
        limits.check_shape(rows, columns.len() as u64)?;
    }
    Ok(concat_samples(frames, names))
}

/// Concatenate feature blocks with checks before each rectangular allocation.
pub fn concat_features_with_limits(
    frames: &[Frame],
    names: &[String],
    key: Option<&[String]>,
    limits: Option<TabularReadLimits>,
) -> Result<(Frame, JoinAudit), SpecError> {
    if frames.is_empty() {
        return Ok((
            Frame::empty(),
            JoinAudit {
                operation: "concat_features".into(),
                ..Default::default()
            },
        ));
    }
    let mut audit = JoinAudit {
        operation: "concat_features".into(),
        ..Default::default()
    };
    if let Some(key) = key {
        let mut out = frames[0].clone();
        for (frame, name) in frames[1..].iter().zip(&names[1..]) {
            let (merged, step) = join_tables_with_limits(
                &out,
                frame,
                key,
                key,
                Cardinality::OneToOne,
                Coverage::Complete,
                &names[0],
                name,
                limits,
            )?;
            out = merged;
            audit.warnings.extend(step.warnings);
        }
        audit.n_result = out.n_rows;
        return Ok((out, audit));
    }
    let lengths: HashSet<usize> = frames.iter().map(|f| f.n_rows).collect();
    if lengths.len() > 1 {
        let mut sorted: Vec<usize> = lengths.into_iter().collect();
        sorted.sort();
        return Err(SpecError::new(format!(
            "concat_features by row order needs equal row counts, got {sorted:?} (supply a 'key')"
        )));
    }
    let mut seen: HashSet<String> = HashSet::new();
    if let Some(limits) = limits {
        let columns = frames
            .iter()
            .try_fold(0u64, |count, frame| {
                count.checked_add(frame.columns.len() as u64)
            })
            .ok_or_else(|| SpecError::new("load limit exceeded: concat columns overflow"))?;
        limits.check_shape(frames[0].n_rows as u64, columns)?;
    }
    let mut columns: Vec<Column> = Vec::new();
    for (frame, name) in frames.iter().zip(names) {
        for col in &frame.columns {
            let new_name = if seen.contains(&col.name) {
                format!("{name}__{}", col.name)
            } else {
                col.name.clone()
            };
            if !seen.insert(new_name.clone()) {
                return Err(SpecError::new(format!(
                    "source '{name}': column '{}' generates duplicate output column '{new_name}'",
                    col.name
                )));
            }
            columns.push(Column {
                name: new_name,
                ..col.clone()
            });
        }
    }
    let out = Frame {
        numbered: frames.iter().all(|frame| frame.numbered),
        counted: frames.iter().all(|frame| frame.counted),
        ..Frame::from_columns(columns, &frames[0].header_unit)
    };
    audit.n_result = out.n_rows;
    Ok((out, audit))
}

/// Join `right` onto `left` honoring cardinality, duplicate rules, coverage.
#[allow(clippy::too_many_arguments)]
pub fn join_tables(
    left: &Frame,
    right: &Frame,
    left_on: &[String],
    right_on: &[String],
    cardinality: Cardinality,
    coverage: Coverage,
    left_name: &str,
    right_name: &str,
) -> Result<(Frame, JoinAudit), SpecError> {
    join_tables_with_limits(
        left,
        right,
        left_on,
        right_on,
        cardinality,
        coverage,
        left_name,
        right_name,
        None,
    )
}

/// Say how to declare rows whose key repeats on both sides. Their order pairs
/// nothing: two files can list the scans of one sample in different orders.
fn repeated_key_hint(keys: &[String], right_name: &str) -> String {
    let key = keys.join(", ");
    format!(
        ". The key repeats in both sources, and rows with the same key are not paired by their order. Add a column that \
         numbers the scans to both files, and use it in the key and in the join: `[{key}, scan]`. If \
         all scans of a sample have the same values in '{right_name}', keep one row for each sample there and join \
         with `how: m:1`."
    )
}

/// Join with exact result cardinality checked before allocating output cells.
#[allow(clippy::too_many_arguments)]
pub fn join_tables_with_limits(
    left: &Frame,
    right: &Frame,
    left_on: &[String],
    right_on: &[String],
    cardinality: Cardinality,
    coverage: Coverage,
    left_name: &str,
    right_name: &str,
    limits: Option<TabularReadLimits>,
) -> Result<(Frame, JoinAudit), SpecError> {
    let lkeys = keys(left_on);
    let rkeys = keys(right_on);
    require_columns(left, &lkeys, left_name)?;
    require_columns(right, &rkeys, right_name)?;
    if lkeys.len() != rkeys.len() {
        return Err(SpecError::new(format!(
            "join keys must have equal arity: {lkeys:?} vs {rkeys:?}"
        )));
    }

    let left_dup = left.has_duplicate_keys(&lkeys);
    let right_dup = right.has_duplicate_keys(&rkeys);
    let hint = if left_dup && right_dup {
        repeated_key_hint(&lkeys, right_name)
    } else {
        String::new()
    };
    match cardinality {
        Cardinality::OneToOne => {
            if left_dup {
                return Err(SpecError::new(format!(
                    "1:1 join: duplicate keys on left '{left_name}'{hint}"
                )));
            }
            if right_dup {
                return Err(SpecError::new(format!(
                    "1:1 join: duplicate keys on right '{right_name}'{hint}"
                )));
            }
        }
        Cardinality::ManyToOne => {
            if right_dup {
                return Err(SpecError::new(format!(
                    "m:1 join: duplicate keys on the right (lookup) '{right_name}' — a dimension table must be unique on {rkeys:?}{hint}"
                )));
            }
        }
        Cardinality::OneToMany => {
            if left_dup {
                return Err(SpecError::new(format!(
                    "1:m join: duplicate keys on left '{left_name}' on {lkeys:?}{hint}"
                )));
            }
        }
    }

    let left_tuples = left.join_key_tuples(&lkeys);
    let right_tuples = right.join_key_tuples(&rkeys);
    let mut right_map: HashMap<Vec<JoinKey>, Vec<usize>> = HashMap::new();
    for (ri, t) in right_tuples.iter().enumerate() {
        if let Some(t) = t {
            right_map.entry(t.clone()).or_default().push(ri);
        }
    }

    // The first left row of every distinct key without a match.
    let mut missing_unique: Vec<usize> = Vec::new();
    let mut n_missing = 0;
    let mut seen: HashSet<&Option<Vec<JoinKey>>> = HashSet::new();
    for (row, tuple) in left_tuples.iter().enumerate() {
        if !tuple.as_ref().is_some_and(|k| right_map.contains_key(k)) {
            n_missing += 1;
            if seen.insert(tuple) {
                missing_unique.push(row);
            }
        }
    }
    let shown_key = |row: usize| -> String {
        let cells = left.columns.iter().filter(|c| lkeys.contains(&c.name));
        let values: Vec<String> = cells.map(|c| c.values[row].to_str_scalar()).collect();
        format!("'{}'", values.join("', '"))
    };

    if n_missing > 0 && coverage == Coverage::Complete {
        let shown: Vec<String> = missing_unique
            .iter()
            .take(10)
            .map(|&r| shown_key(r))
            .collect();
        let more = if missing_unique.len() > 10 {
            ", ..."
        } else {
            ""
        };
        return Err(SpecError::new(format!(
            "coverage 'complete': {} key(s) have no match in '{right_name}': {}{more}",
            missing_unique.len(),
            shown.join(", ")
        )));
    }
    if n_missing > 0 && coverage == Coverage::Error {
        return Err(SpecError::new(format!(
            "coverage 'error': key {} was not found in '{right_name}'",
            shown_key(missing_unique[0])
        )));
    }

    // result columns: all left columns, then right non-key columns (suffixed on
    // name collision). Right key columns are shared/dropped (mirrors Python).
    let left_names: HashSet<&String> = left.columns.iter().map(|c| &c.name).collect();
    let right_extra: Vec<(&Column, String)> = right
        .columns
        .iter()
        .filter(|c| !rkeys.contains(&c.name))
        .map(|c| {
            let name = if left_names.contains(&c.name) {
                format!("{}__{right_name}", c.name)
            } else {
                c.name.clone()
            };
            (c, name)
        })
        .collect();

    let mut seen = HashSet::new();
    for col in &left.columns {
        if !seen.insert(col.name.as_str()) {
            return Err(SpecError::new(format!(
                "source '{left_name}': duplicate output column '{}'",
                col.name
            )));
        }
    }
    for (col, name) in &right_extra {
        if !seen.insert(name.as_str()) {
            return Err(SpecError::new(format!(
                "source '{right_name}': column '{}' generates duplicate output column '{name}'",
                col.name
            )));
        }
    }

    let drop = coverage == Coverage::Drop;
    if let Some(limits) = limits {
        let columns = left
            .columns
            .len()
            .checked_add(right_extra.len())
            .ok_or_else(|| SpecError::new("load limit exceeded: join columns overflow"))?
            as u64;
        limits.check_shape(0, columns)?;
        let mut rows = 0u64;
        for key in &left_tuples {
            let count = key
                .as_ref()
                .and_then(|key| right_map.get(key))
                .map_or(u64::from(!drop), |matches| matches.len() as u64);
            rows = rows
                .checked_add(count)
                .ok_or_else(|| SpecError::new("load limit exceeded: join rows overflow"))?;
            limits.check_shape(rows, columns)?;
        }
    }
    let mut left_out: Vec<Vec<Cell>> = vec![Vec::new(); left.columns.len()];
    let mut right_out: Vec<Vec<Cell>> = vec![Vec::new(); right_extra.len()];
    let mut left_numeric: Vec<Vec<bool>> = vec![Vec::new(); left.columns.len()];
    let mut right_numeric: Vec<Vec<bool>> = vec![Vec::new(); right_extra.len()];
    let mut n_matched = 0;
    for (li, t) in left_tuples.iter().enumerate() {
        let matches = t.as_ref().and_then(|k| right_map.get(k));
        match matches {
            Some(rows) => {
                n_matched += 1;
                for &ri in rows {
                    for (ci, col) in left.columns.iter().enumerate() {
                        left_out[ci].push(col.values[li].clone());
                        left_numeric[ci].push(
                            matches!(col.values[li], Cell::Str(_)) && col.numeric_text_at(li),
                        );
                    }
                    for (ci, (col, _)) in right_extra.iter().enumerate() {
                        right_out[ci].push(col.values[ri].clone());
                        right_numeric[ci].push(
                            matches!(col.values[ri], Cell::Str(_)) && col.numeric_text_at(ri),
                        );
                    }
                }
            }
            None => {
                if drop {
                    continue;
                }
                for (ci, col) in left.columns.iter().enumerate() {
                    left_out[ci].push(col.values[li].clone());
                    left_numeric[ci]
                        .push(matches!(col.values[li], Cell::Str(_)) && col.numeric_text_at(li));
                }
                for (col, numeric) in right_out.iter_mut().zip(&mut right_numeric) {
                    col.push(Cell::Na);
                    numeric.push(false);
                }
            }
        }
    }

    let mut columns: Vec<Column> = Vec::with_capacity(left.columns.len() + right_extra.len());
    for (ci, col) in left.columns.iter().enumerate() {
        columns.push(col.aligned_cells(
            &col.name,
            std::mem::take(&mut left_out[ci]),
            std::mem::take(&mut left_numeric[ci]),
        ));
    }
    for (ci, (col, name)) in right_extra.iter().enumerate() {
        columns.push(col.aligned_cells(
            name,
            std::mem::take(&mut right_out[ci]),
            std::mem::take(&mut right_numeric[ci]),
        ));
    }
    let out = Frame {
        numbered: left.numbered && right.numbered,
        counted: left.counted && right.counted,
        ..Frame::from_columns(columns, &left.header_unit)
    };

    let mut audit = JoinAudit {
        operation: format!(
            "{} join '{left_name}' <- '{right_name}'",
            cardinality.value()
        ),
        n_left: left.n_rows,
        n_right: right.n_rows,
        n_result: out.n_rows,
        n_matched,
        ..Default::default()
    };
    if n_missing > 0 && coverage == Coverage::Drop {
        audit.dropped_rows = vec!["unmatched_left".into(); missing_unique.len()];
        audit.warnings.push(format!(
            "coverage 'drop': removed {n_missing} unmatched row(s) from '{left_name}' ({} distinct key(s))",
            missing_unique.len()
        ));
    }
    if n_missing > 0 && coverage == Coverage::Warn {
        audit.warnings.push(format!(
            "coverage 'warn': {} key(s) in '{left_name}' unmatched in '{right_name}'; right columns null-filled",
            missing_unique.len()
        ));
    }
    Ok((out, audit))
}

/// Relational 1:1 join of several frames on a shared key (the `by_key` merge).
pub fn merge_by_key(
    frames: &[Frame],
    names: &[String],
    key: &[String],
    coverage: Coverage,
) -> Result<(Frame, JoinAudit), SpecError> {
    merge_by_key_with_limits(frames, names, key, coverage, None)
}

/// Merge by key, checking each intermediate join before allocation.
pub fn merge_by_key_with_limits(
    frames: &[Frame],
    names: &[String],
    key: &[String],
    coverage: Coverage,
    limits: Option<TabularReadLimits>,
) -> Result<(Frame, JoinAudit), SpecError> {
    if frames.is_empty() {
        return Ok((
            Frame::empty(),
            JoinAudit {
                operation: "by_key".into(),
                ..Default::default()
            },
        ));
    }
    let mut out = frames[0].clone();
    let mut audit = JoinAudit {
        operation: "by_key".into(),
        n_result: frames[0].n_rows,
        ..Default::default()
    };
    for (frame, name) in frames[1..].iter().zip(&names[1..]) {
        let (merged, step) = join_tables_with_limits(
            &out,
            frame,
            key,
            key,
            Cardinality::OneToOne,
            coverage,
            &names[0],
            name,
            limits,
        )?;
        out = merged;
        audit.warnings.extend(step.warnings);
        audit.dropped_rows.extend(step.dropped_rows);
        audit.n_result = step.n_result;
    }
    Ok((out, audit))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_check_exact_join_cardinality_before_copying_cells() {
        let left = Frame::from_columns(vec![col("id", &[1, 2]), col("x", &[10, 20])], "text");
        let right = Frame::from_columns(vec![col("id", &[1, 1]), col("y", &[30, 40])], "text");
        let limits = TabularReadLimits::new(100, 100, 2, 10, 100);
        let error = join_tables_with_limits(
            &left,
            &right,
            &["id".into()],
            &["id".into()],
            Cardinality::OneToMany,
            Coverage::Warn,
            "x",
            "y",
            Some(limits),
        )
        .unwrap_err();
        assert!(error.message.contains("rows"));
        let (result, _) = join_tables_with_limits(
            &left,
            &right,
            &["id".into()],
            &["id".into()],
            Cardinality::OneToMany,
            Coverage::Warn,
            "x",
            "y",
            Some(TabularReadLimits {
                max_rows: 3,
                ..limits
            }),
        )
        .unwrap();
        assert_eq!(result.n_rows, 3);
    }
    use crate::materialize::frame::Frame;

    fn col(name: &str, vals: &[i64]) -> Column {
        Column::from_cells(name, vals.iter().map(|&v| Cell::Int(v)).collect())
    }
    fn fcol(name: &str, vals: &[f64]) -> Column {
        Column::from_cells(name, vals.iter().map(|&v| Cell::Float(v)).collect())
    }

    #[test]
    fn concat_features_row_order_suffixes_dupes() {
        let a = Frame::from_columns(vec![col("id", &[1, 2]), fcol("x", &[0.1, 0.2])], "text");
        let b = Frame::from_columns(vec![col("id", &[1, 2]), fcol("y", &[1.0, 2.0])], "text");
        let (out, _) = concat_features(&[a, b], &["a".into(), "b".into()], None).unwrap();
        assert_eq!(out.column_names(), vec!["id", "x", "b__id", "y"]);
        assert_eq!(out.n_rows, 2);
    }

    #[test]
    fn large_integer_keys_align_targets_exactly_in_composite_joins() {
        let ids = [1_i64 << 53, (1_i64 << 53) + 1, i64::MAX, i64::MIN];
        let left = Frame::from_columns(vec![col("id", &ids), col("batch", &[1, 1, 1, 1])], "text");
        let right = Frame::from_columns(
            vec![
                col("id", &[ids[3], ids[2], ids[1], ids[0]]),
                col("batch", &[1, 1, 1, 1]),
                col("target", &[40, 30, 20, 10]),
            ],
            "text",
        );
        assert!(!left.has_duplicate_keys(&["id".into()]));
        assert_eq!(left.column("id").unwrap().nunique_with_na(), 4);
        let (joined, audit) = join_tables(
            &left,
            &right,
            &["id".into(), "batch".into()],
            &["id".into(), "batch".into()],
            Cardinality::OneToOne,
            Coverage::Complete,
            "left",
            "right",
        )
        .unwrap();
        assert_eq!(audit.n_matched, 4);
        assert_eq!(
            joined.column("target").unwrap().values,
            vec![Cell::Int(10), Cell::Int(20), Cell::Int(30), Cell::Int(40)]
        );
    }

    #[test]
    fn distinct_large_ids_never_satisfy_complete_coverage() {
        let left = Frame::from_columns(vec![col("id", &[1_i64 << 53])], "text");
        let right = Frame::from_columns(vec![col("id", &[(1_i64 << 53) + 1])], "text");
        let error = join_tables(
            &left,
            &right,
            &["id".into()],
            &["id".into()],
            Cardinality::OneToOne,
            Coverage::Complete,
            "left",
            "right",
        )
        .unwrap_err();
        assert!(error.message.contains("coverage 'complete'"));
    }

    #[test]
    fn signed_zero_joins_and_duplicates_have_numeric_semantics() {
        let left = Frame::from_columns(vec![fcol("id", &[-0.0])], "text");
        let right = Frame::from_columns(vec![fcol("id", &[0.0])], "text");
        let (_, audit) = join_tables(
            &left,
            &right,
            &["id".into()],
            &["id".into()],
            Cardinality::OneToOne,
            Coverage::Complete,
            "left",
            "right",
        )
        .unwrap();
        assert_eq!(audit.n_matched, 1);
        let duplicate = Frame::from_columns(vec![fcol("id", &[0.0, -0.0])], "text");
        assert!(duplicate.has_duplicate_keys(&["id".into()]));
        assert_eq!(duplicate.column("id").unwrap().nunique_with_na(), 1);
    }

    #[test]
    fn m1_lookup_join_broadcasts() {
        // x.site in {S1,S2,S1}; lookup sites unique -> region broadcast.
        let x = Frame::from_columns(
            vec![
                Column::from_cells(
                    "site",
                    vec![
                        Cell::Str("S1".into()),
                        Cell::Str("S2".into()),
                        Cell::Str("S1".into()),
                    ],
                ),
                fcol("v", &[0.1, 0.2, 0.3]),
            ],
            "text",
        );
        let sites = Frame::from_columns(
            vec![
                Column::from_cells("site", vec![Cell::Str("S1".into()), Cell::Str("S2".into())]),
                Column::from_cells("region", vec![Cell::Str("n".into()), Cell::Str("s".into())]),
            ],
            "text",
        );
        let (out, audit) = join_tables(
            &x,
            &sites,
            &["site".into()],
            &["site".into()],
            Cardinality::ManyToOne,
            Coverage::Complete,
            "x",
            "sites",
        )
        .unwrap();
        assert_eq!(out.n_rows, 3);
        assert_eq!(out.str_column("region"), vec!["n", "s", "n"]);
        assert_eq!(audit.n_matched, 3);
    }

    #[test]
    fn one_to_one_duplicate_left_errors() {
        let l = Frame::from_columns(vec![col("id", &[1, 1])], "text");
        let r = Frame::from_columns(vec![col("id", &[1, 2])], "text");
        let err = join_tables(
            &l,
            &r,
            &["id".into()],
            &["id".into()],
            Cardinality::OneToOne,
            Coverage::Complete,
            "l",
            "r",
        )
        .unwrap_err();
        assert!(err.message.contains("duplicate keys on left"));
    }

    #[test]
    fn coverage_complete_missing_errors() {
        let l = Frame::from_columns(vec![col("id", &[1, 2, 3])], "text");
        let r = Frame::from_columns(vec![col("id", &[1, 2])], "text");
        let err = join_tables(
            &l,
            &r,
            &["id".into()],
            &["id".into()],
            Cardinality::ManyToOne,
            Coverage::Complete,
            "l",
            "r",
        )
        .unwrap_err();
        assert!(err.message.contains("coverage 'complete'"));
    }
    #[test]
    fn generated_concat_names_are_checked_in_column_order() {
        let anchor = Frame::from_columns(vec![col("0", &[100, 200])], "text");
        for reverse in [false, true] {
            let columns = if reverse {
                vec![col("b__0", &[11, 21]), col("0", &[10, 20])]
            } else {
                vec![col("0", &[10, 20]), col("b__0", &[11, 21])]
            };
            let other = Frame::from_columns(columns, "text");
            let result = concat_features(
                &[anchor.clone(), other],
                &["anchor".into(), "b".into()],
                None,
            );
            if reverse {
                assert!(result
                    .unwrap_err()
                    .message
                    .contains("source 'b': column '0' generates duplicate output column 'b__0'"));
            } else {
                let (frame, _) = result.unwrap();
                assert_eq!(frame.column_names(), vec!["0", "b__0", "b__b__0"]);
                assert_eq!(frame.numeric_column_f64("b__b__0"), vec![11., 21.]);
            }
        }
    }

    #[test]
    fn keyed_output_names_are_unique_before_constructing_frame() {
        for right_literal in [false, true] {
            let mut left = vec![col("id", &[1, 2]), col("a", &[1, 2])];
            let mut right = vec![col("id", &[1, 2]), col("a", &[70, 80])];
            if right_literal {
                right.push(col("a__y", &[90, 100]));
            } else {
                left.push(col("a__y", &[10, 20]));
            }
            let error = join_tables(
                &Frame::from_columns(left, "text"),
                &Frame::from_columns(right, "text"),
                &["id".into()],
                &["id".into()],
                Cardinality::OneToOne,
                Coverage::Complete,
                "x",
                "y",
            )
            .unwrap_err();
            assert!(error.message.contains("source 'y': column"));
            assert!(error.message.contains("duplicate output column 'a__y'"));
        }
    }
}
