// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later

use std::collections::{HashMap, HashSet};

use crate::spec::dataset_spec::{LoadingParams, NaConfig};
use crate::spec::enums::NaPolicy;
use crate::spec::SpecError;

use super::super::frame::{numeric_view, Cell, Column, Frame};
use super::super::loaders::apply_na_policy;

pub(super) fn missing_rows(frame: &Frame) -> Vec<bool> {
    (0..frame.n_rows)
        .map(|row| {
            frame
                .columns
                .iter()
                .any(|column| is_missing(&column.values[row]))
        })
        .collect()
}

fn is_missing(cell: &Cell) -> bool {
    matches!(cell, Cell::Na) || matches!(cell, Cell::Float(value) if value.is_nan())
}

pub(super) fn defer_sample_removal(params: &mut LoadingParams) {
    if params.na.policy == NaPolicy::RemoveSample {
        params.na.policy = NaPolicy::Ignore;
    }
}

/// Apply a source's NA policy once its column roles are known.
///
/// Loading is lossless for targets and metadata: a missing value stays NaN and
/// its sample is kept, because training and scoring exclude target-missing
/// samples downstream. Only `remove_sample` removes such a sample and only
/// `abort` refuses a missing target; a target is never imputed, dropped as a
/// column or encoded as a class. Every other column follows the policy
/// (`auto` = `abort`).
///
/// Columns assigned to `ignore` take no part in any policy.
///
/// Returns the source rows `remove_sample` removes once all sources are joined.
pub(super) fn apply_role_na_policy(
    df: &mut Frame,
    roles: &mut Vec<(String, String)>,
    na: &NaConfig,
) -> Result<Option<Vec<bool>>, SpecError> {
    if na.policy == NaPolicy::Ignore {
        return Ok(None);
    }
    // A column assigned to `ignore` is not part of the dataset: its missing
    // cells never remove a sample, abort the load or get filled.
    let role_of: HashMap<&str, &str> = roles
        .iter()
        .map(|(column, role)| (column.as_str(), role.as_str()))
        .collect();
    let role = |idx: &usize| role_of.get(df.columns[*idx].name.as_str()).copied();
    let indices = 0..df.columns.len();
    if na.policy == NaPolicy::RemoveSample {
        let selected: Vec<_> = indices.filter(|idx| role(idx) != Some("ignore")).collect();
        return Ok(Some(
            (0..df.n_rows)
                .map(|row| {
                    selected
                        .iter()
                        .any(|&idx| is_missing(&df.columns[idx].values[row]))
                })
                .collect(),
        ));
    }

    let policy_idx: Vec<_> = indices
        .clone()
        .filter(|idx| !matches!(role(idx), Some("targets" | "metadata" | "ignore")))
        .collect();
    let sub_frame = |idx: &[usize]| Frame {
        columns: idx.iter().map(|&i| df.columns[i].clone()).collect(),
        n_rows: df.n_rows,
        header_unit: df.header_unit.clone(),
        numbered: df.numbered,
        counted: df.counted,
        joined: None,
    };
    if na.policy == NaPolicy::Abort {
        let target_idx: Vec<_> = indices.filter(|idx| role(idx) == Some("targets")).collect();
        apply_na_policy(&sub_frame(&target_idx), na)?;
    }
    let treated = apply_na_policy(&sub_frame(&policy_idx), na)?;
    let mut treated: HashMap<String, Column> = treated
        .columns
        .into_iter()
        .map(|column| (column.name.clone(), column))
        .collect();
    let policy_idx: HashSet<usize> = policy_idx.into_iter().collect();
    let mut dropped: HashSet<String> = HashSet::new();
    let mut columns = Vec::with_capacity(df.columns.len());
    for (idx, column) in std::mem::take(&mut df.columns).into_iter().enumerate() {
        if !policy_idx.contains(&idx) {
            columns.push(column);
        } else if let Some(treated) = treated.remove(&column.name) {
            columns.push(treated);
        } else {
            dropped.insert(column.name);
        }
    }
    df.columns = columns;
    roles.retain(|(column, _)| !dropped.contains(column));
    Ok(None)
}

/// The first text cell of a spectra column: its column, row and content. It is read
/// as a missing value.
pub(super) fn text_in_spectra(
    df: &Frame,
    bands: &[String],
    decimal: impl Fn(&str, usize) -> char,
) -> Option<(String, usize, String)> {
    let bands: HashSet<&String> = bands.iter().collect();
    df.columns
        .iter()
        .filter(|column| !column.is_numeric_dtype() && bands.contains(&column.name))
        .find_map(|column| {
            let mut cells = column.values.iter().enumerate();
            cells.find_map(|(row, cell)| {
                let text = text_of(cell, decimal(&column.name, row))?;
                Some((column.name.clone(), row, text.chars().take(40).collect()))
            })
        })
}

/// The columns of `bands` whose cells are all texts, dates or empty, with their first text. A
/// column that is empty is not one of them: its values are missing.
pub(super) fn text_columns(
    df: &Frame,
    bands: &[String],
    decimal: impl Fn(&str, usize) -> char,
) -> Vec<(String, String)> {
    let bands: HashSet<&String> = bands.iter().collect();
    let first_text = |column: &Column| {
        let mut first = None;
        for (row, cell) in column.values.iter().enumerate() {
            let empty = matches!(cell, Cell::Str(text) if text.trim().is_empty());
            if !empty && !is_missing(cell) {
                let text = text_of(cell, decimal(&column.name, row))?;
                first.get_or_insert_with(|| text.chars().take(40).collect());
            }
        }
        first
    };
    let columns = df.columns.iter();
    let columns = columns.filter(|c| !c.is_numeric_dtype() && bands.contains(&c.name));
    columns
        .filter_map(|column| Some((column.name.clone(), first_text(column)?)))
        .collect()
}

/// The text of a cell that is no number.
fn text_of(cell: &Cell, decimal: char) -> Option<&str> {
    let Cell::Str(text) = cell else { return None };
    let number = numeric_view(text, decimal);
    number.trim().parse::<f64>().is_err().then_some(text)
}

/// Make a text among the spectra a missing cell, so that a declared policy treats it as one.
pub(super) fn text_to_missing(
    df: &mut Frame,
    bands: &[String],
    decimal: impl Fn(&str, usize) -> char,
) {
    let bands: HashSet<&String> = bands.iter().collect();
    for column in df.columns.iter_mut().filter(|c| bands.contains(&c.name)) {
        for (row, cell) in column.values.iter_mut().enumerate() {
            if text_of(cell, decimal(&column.name, row)).is_some() {
                *cell = Cell::Na;
            }
        }
    }
}

/// The columns that a policy removed: position among the columns before, and name.
pub(super) fn removed_columns(before: &[String], after: &[String]) -> Option<Vec<(usize, String)>> {
    let after: HashSet<&String> = after.iter().collect();
    let removed: Vec<_> = before
        .iter()
        .enumerate()
        .filter(|(_, name)| !after.contains(name))
        .map(|(position, name)| (position, name.clone()))
        .collect();
    (!removed.is_empty()).then_some(removed)
}
