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
use super::identity::detect_sample_id;
use super::table::{ColumnProfile, TableProfile};
use crate::conventions::ConventionResult;
use crate::spec::enums::{Partition, Role};

// Mirrors engine.py `_BAND_RE`: `1100`, `1100.5 nm`, `1.1e+03`, `X1100`, `wl_1100`, `NIR.1100`.
// A repeated name ends in `.1`.
static BAND_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*([a-z]*)[_.]?([0-9]+(?:[.,][0-9]+)?(?:e[+-]?[0-9]+)?)\s*(?:nm|cm-1)?(?:\.[0-9]+)?\s*$")
        .unwrap()
});

/// Columns whose names form a spectral axis. Blocks side by side may turn it, noise turns it often.
/// Fewer than ten names with their own prefix beside a longer axis (`C160`, `yield_2019`) are not bands.
fn band_names<'a>(headers: &[&'a str]) -> Vec<&'a str> {
    let mut runs: BTreeMap<String, Vec<(&str, f64)>> = BTreeMap::new();
    for name in headers {
        if let Some(c) = BAND_RE.captures(name) {
            let number = c[2].replace(',', ".").parse().unwrap_or(f64::NAN);
            runs.entry(c[1].into()).or_default().push((name, number));
        }
    }
    let longest = runs.values().map(Vec::len).max().unwrap_or(0);
    runs.retain(|_, run| {
        let turn = |w: &&[(&str, f64)]| (w[1].1 - w[0].1) * (w[2].1 - w[1].1) <= 0.0;
        run.len() >= 3
            && (run.len() == longest || run.len() >= 10.max(longest.div_ceil(10)))
            && run.windows(3).filter(turn).count() * 10 <= run.len()
            && run.iter().all(|b| (100.0..=15000.0).contains(&b.1))
    });
    runs.into_values().flatten().map(|band| band.0).collect()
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
    // pandas and R write the row numbers under an empty name.
    let is_row_number = |c: &ColumnProfile| {
        c.name == "Unnamed: 0" && c.numeric_values.windows(2).all(|w| w[1] - w[0] == 1.0)
    };
    let (numeric, text): (Vec<_>, Vec<_>) =
        table.columns.iter().partition(|c| c.is_numeric_dtype());
    let numeric = numeric.into_iter().filter(|c| !is_row_number(c));
    let numeric: Vec<&str> = numeric.map(|c| c.name.as_str()).collect();
    let bands = band_names(&headers);
    let id = detect_sample_id(table).map(|guess| guess.column);
    let is_other = |h: &&str| !bands.contains(h) && id.as_deref() != Some(*h);
    let others: Vec<&str> = numeric.iter().copied().filter(is_other).collect();
    let text: Vec<&str> = text
        .iter()
        .map(|c| c.name.as_str())
        .filter(is_other)
        .collect();
    if bands.is_empty() && others.len() > 1 {
        warnings.push(format!("file '{file}': the column names do not show which numeric columns are features and which is the target; check the role of '{}'", numeric[numeric.len() - 1]));
    } else if !bands.is_empty() && others.len() > 3 {
        warnings.push(format!("file '{file}': all numeric columns beside the spectral bands are proposed as targets; check them: {}", others.join(", ")));
    } else if !bands.is_empty() && others.is_empty() && !text.is_empty() {
        warnings.push(format!("file '{file}': no target is proposed; if a text column holds the classes to predict, declare it as the target: {}", text.join(", ")));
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
            } else if bands.contains(&h) {
                guess(h, Role::Features, 0.55, "numeric column")
            } else if (bands.is_empty() || !desc.is_wavelength_header)
                && numeric.last() == Some(&h)
                && numeric.len() > 1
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
