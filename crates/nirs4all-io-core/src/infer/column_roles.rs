// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Column-role + structure inference (ports the pure parts of `infer/engine.py`).
//!
//! `infer_column_roles` assigns each column a role (features/targets/metadata)
//! with evidence; `structure_kind` decides the dataset structure from a
//! convention match. Both pure (over `FileDescription`/`TableProfile`/a match).

use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use super::describe::FileDescription;
use super::identity::{detect_sample_id, is_id_like_name};
use super::table::{ColumnProfile, TableProfile};
use crate::conventions::ConventionResult;
use crate::spec::enums::{Partition, Role};

// Mirrors engine.py `_BAND_RE`: `1100`, `1100.5 nm`, `1.1e+03`, `X1100`, `wl_1100`, `NIR.1100`.
// A repeated name ends in `#1`, or in `.1` in the files that pandas writes.
static BAND_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*([a-z]*)[_.]?([0-9]+(?:[.,][0-9]+)?(?:e[+-]?[0-9]+)?)\s*(?:nm|cm-1)?(?:[#.][0-9]+)?\s*$")
        .unwrap()
});

// Mirrors engine.py `_LAYOUT_RE`: `year`, `harvest_year`, `Plot no.`, `rep 2` name the layout of a trial.
static LAYOUT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)^(?:(?:harvest|sampling|field|trial)[ _.-]?)?",
        r"(?:year|ann[eé]e|date|season|campaign|plot|parcelle|rep|reps|replicate|replication|r[eé]p[eé]tition",
        r"|block|bloc|batch|lot|row|col|column|run|scan|order|tray|well|plate)",
        r"(?:[ _.-]*(?:id|no|nr|num|number|[0-9]+)\.?)?$"
    ))
    .unwrap()
});

/// Columns whose names form a spectral axis. Blocks side by side may turn it, noise turns it often.
/// Fewer than ten names with their own prefix beside a longer axis (`C160`, `yield_2019`) are not bands.
pub(super) fn band_names<'a>(headers: &[&'a str]) -> Vec<&'a str> {
    let mut runs: BTreeMap<String, Vec<(&str, f64)>> = BTreeMap::new();
    for name in headers {
        if let Some(c) = BAND_RE.captures(name) {
            let number = c[2].replace(',', ".").parse().unwrap_or(f64::NAN);
            runs.entry(c[1].into()).or_default().push((name, number));
        }
    }
    let longest = runs.values().map(Vec::len).max().unwrap_or(0);
    runs.retain(|_, run| {
        // The same wavelength twice is no turn.
        let steps = run.windows(2).map(|pair| pair[1].1 - pair[0].1);
        let steps: Vec<f64> = steps.filter(|step| *step != 0.0).collect();
        let turns = steps.windows(2).filter(|w| w[0] * w[1] < 0.0).count();
        run.len() >= 3
            && (run.len() == longest || run.len() >= 10.max(longest.div_ceil(10)))
            && !steps.is_empty()
            && turns * 10 <= run.len()
            && run.iter().all(|b| (100.0..=15000.0).contains(&b.1))
    });
    runs.into_values().flatten().map(|band| band.0).collect()
}

/// Values without the missing ones, how many differ, and whether all are whole.
fn numbers(column: &ColumnProfile) -> (Vec<f64>, usize, bool) {
    let values = column.numeric_values.iter().copied();
    let values: Vec<f64> = values.filter(|v| !v.is_nan()).collect();
    let mut distinct = values.clone();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    let whole = values.iter().all(|v| *v == v.floor());
    (values, distinct.len(), whole)
}

/// The row numbers that pandas and R write under an empty name, or the index that pandas keeps in Parquet.
fn is_index(c: &ColumnProfile) -> bool {
    c.name.starts_with("__index_level_") || (c.name == "Unnamed: 0" && c.is_unique && numbers(c).2)
}

/// Whether a column is a reference value: 0 maybe, 1 it counts or holds years, 2 it is constant,
/// 3 its name is of the trial layout.
fn target_doubt(c: &ColumnProfile) -> u8 {
    let (values, distinct, whole) = numbers(c);
    let n_rows = c.numeric_values.len();
    if whole && distinct > 0 && (LAYOUT_RE.is_match(c.name.trim()) || is_id_like_name(&c.name)) {
        return 3;
    }
    if n_rows < 3 || distinct < 2 {
        return if n_rows >= 3 { 2 } else { 0 };
    }
    let low = values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let counter = distinct == values.len() && high - low + 1.0 == distinct as f64;
    let years = low >= 1950.0 && high <= 2050.0 && distinct * 2 <= values.len();
    u8::from(whole && (counter || years))
}

/// A few repeated whole numbers: classes, or a layout column with an unknown name.
fn is_code(c: &ColumnProfile) -> bool {
    let (values, distinct, whole) = numbers(c);
    whole && distinct <= 12 && distinct * 2 <= values.len()
}

fn names(columns: Vec<&ColumnProfile>) -> Vec<&str> {
    columns.into_iter().map(|c| c.name.as_str()).collect()
}

/// Assign a role to each column with evidence (heuristics A/C/I). Returns the
/// per-column guess dicts in header order (→ `plan.columns[].column_roles`).
/// `warnings` receives the roles in `file` that the names do not settle.
pub fn infer_column_roles(
    desc: &FileDescription,
    table: &TableProfile,
    file: &str,
    warnings: &mut Vec<String>,
) -> Vec<Value> {
    let headers: Vec<&str> = table.columns.iter().map(|c| c.name.as_str()).collect();
    let bands = band_names(&headers);
    let id = detect_sample_id(table).map(|guess| guess.column);
    let (numeric, text): (Vec<_>, Vec<_>) =
        table.columns.iter().partition(|c| c.is_numeric_dtype());
    let (index, numeric): (Vec<_>, Vec<_>) = numeric.into_iter().partition(|c| is_index(c));
    let is_other =
        |c: &&ColumnProfile| !bands.contains(&c.name.as_str()) && id.as_ref() != Some(&c.name);
    let others: Vec<_> = numeric.iter().copied().filter(is_other).collect();
    let limit = match others.iter().any(|c| target_doubt(c) == 0) {
        _ if bands.is_empty() => 3,
        true => 1,
        false => 2,
    };
    let (mut targets, mut aside): (Vec<_>, Vec<_>) = others
        .iter()
        .copied()
        .partition(|c| target_doubt(c) < limit);
    if bands.is_empty() {
        let last = targets.last().or(others.last()).copied();
        targets = last.filter(|_| numeric.len() > 1).into_iter().collect();
        aside.clear();
    }
    let check = targets.iter().any(|c| target_doubt(c) > 0)
        || (targets.len() > 1 && targets.iter().any(|c| is_code(c)));
    let text: Vec<_> = text.into_iter().filter(is_other).collect();
    // An identifier with decimals, or with a few repeated numbers, can be the reference value.
    let key: Vec<_> = numeric
        .iter()
        .copied()
        .filter(|c| id.as_ref() == Some(&c.name) && (!numbers(c).2 || is_code(c)))
        .collect();
    let unsettled = names([text.clone(), aside.clone(), key].concat());
    let (index, text, aside) = (names(index), names(text), names(aside));
    let (numeric, targets) = (names(numeric), names(targets));
    let list = |names: &[&str]| {
        let quoted: Vec<String> = names.iter().map(|n| Value::from(*n).to_string()).collect();
        quoted.join(", ")
    };
    let metadata = [index, text.clone(), aside.clone()].concat();
    let change = format!("; to change a role, move the name in the columns of the source: {{\"targets\": [{}], \"metadata\": [{}], \"features\": \"auto\"}}", list(&targets), list(&metadata));
    if bands.is_empty() && others.len() > 1 {
        warnings.push(format!("file '{file}': the column names do not show which numeric columns are features and which is the target; check the role of '{}', proposed as the target{change}", targets[0]));
    } else if !targets.is_empty() && !aside.is_empty() {
        warnings.push(format!("file '{file}': proposed targets: {}; proposed as metadata, because the name or the values look like a year, a repetition, a number or a constant: {}{change}", targets.join(", "), aside.join(", ")));
    } else if !bands.is_empty() && (targets.len() > 3 || check) {
        warnings.push(format!("file '{file}': all numeric columns beside the spectral bands are proposed as targets; check them: {}{change}", targets.join(", ")));
    } else if !bands.is_empty() && targets.is_empty() && !unsettled.is_empty() {
        let metadata: Vec<&str> = metadata
            .into_iter()
            .filter(|h| *h != unsettled[0])
            .collect();
        warnings.push(format!("file '{file}': no target is proposed; if one of these columns holds the values to predict, declare it as the target: {}; for example, set the columns of the source: {{\"targets\": [{}], \"metadata\": [{}], \"features\": \"auto\"}}", unsettled.join(", "), list(&unsettled[..1]), list(&metadata)));
    }

    let guess = |col: &str, role: Role, score: f64, ev: &str| serde_json::json!({"col": col, "role": role.value(), "score": score, "evidence": [ev]});

    headers
        .iter()
        .map(|&h| {
            if desc.is_wavelength_header && bands.contains(&h) {
                guess(
                    h,
                    Role::Features,
                    0.9,
                    "monotonic nm/cm-1 wavelength column",
                )
            } else if !numeric.contains(&h) {
                guess(h, Role::Metadata, 0.7, "non-numeric / id-like column")
            } else if aside.contains(&h) {
                let evidence = "year, repetition, number or constant";
                guess(h, Role::Metadata, 0.6, evidence)
            } else if bands.contains(&h) {
                guess(h, Role::Features, 0.55, "numeric column")
            } else if targets.contains(&h)
                && (bands.is_empty() || (numeric.last() == Some(&h) && !desc.is_wavelength_header))
            {
                guess(h, Role::Targets, 0.6, "last numeric column (likely target)")
            } else if !bands.is_empty() {
                guess(
                    h,
                    Role::Targets,
                    0.65,
                    "numeric non-wavelength column alongside a spectral block",
                )
            } else {
                guess(h, Role::Features, 0.55, "numeric column")
            }
        })
        .collect()
}

/// Decide `(structure_kind, score)` from a convention match.
pub fn structure_kind(result: &ConventionResult) -> (&'static str, f64) {
    let partitions: std::collections::HashSet<Partition> = result
        .assignments
        .iter()
        .filter_map(|a| a.partition)
        .collect();
    let roles: std::collections::HashSet<Role> =
        result.assignments.iter().map(|a| a.role).collect();
    if partitions.len() > 1 {
        ("train_test_folder", 0.92)
    } else if roles.contains(&Role::Features) && roles.contains(&Role::Targets) {
        ("x_y_separate", 0.85)
    } else {
        ("single_partition_folder", 0.8)
    }
}

#[cfg(test)]
mod tests {
    use super::super::table::{ColDtype, ColumnProfile, NumericKind, TableProfile};
    use super::*;

    fn ncol(name: &str, numeric: bool) -> ColumnProfile {
        ColumnProfile {
            name: name.into(),
            dtype: if numeric {
                ColDtype::Numeric
            } else {
                ColDtype::String
            },
            numeric_kind: if numeric {
                NumericKind::Float
            } else {
                NumericKind::NonNumeric
            },
            nunique_with_na: 6,
            is_unique: false,
            str_values: vec![],
            numeric_values: vec![],
        }
    }

    #[test]
    fn combined_no_wl_last_numeric_is_target() {
        // data.csv: has_header verdict false -> is_wavelength_header false -> no wl_cols.
        let mut cols: Vec<ColumnProfile> = (0..12)
            .map(|i| ncol(&(1000 + i * 5).to_string(), true))
            .collect();
        cols.push(ncol("protein", true));
        let table = TableProfile {
            n_rows: 6,
            columns: cols,
        };
        let desc = FileDescription {
            is_wavelength_header: false,
            ..Default::default()
        };
        let guesses = infer_column_roles(&desc, &table, "data.csv", &mut vec![]);
        assert_eq!(guesses.len(), 13);
        assert_eq!(guesses[0]["role"], "features");
        assert_eq!(guesses[0]["score"], serde_json::json!(0.55));
        assert_eq!(guesses[12]["col"], "protein");
        assert_eq!(guesses[12]["role"], "targets");
        assert_eq!(guesses[12]["score"], serde_json::json!(0.6));
    }
}
