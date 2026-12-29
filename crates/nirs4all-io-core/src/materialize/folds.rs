// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Fold-file parsing (ports `materialize/folds.py`).
//!
//! Supports csv-nirs4all (columns of TRAIN ids, val = complement),
//! csv-assignment (a `fold` column of VAL membership, train = complement),
//! JSON and YAML (`[{train, val|test}]`) and TXT (alternating train/val lines).
//!
//! This is the pure, fs-free parser: it consumes already-read text plus a
//! resolved format. The facade reads the file and infers the format from the
//! extension before delegating here, so the same parsing rules back both the
//! native (path) and in-memory paths.

use std::collections::BTreeSet;

use crate::spec::SpecError;
use serde_json::Value;

/// A `(train, val)` index pair.
pub type Fold = (Vec<i64>, Vec<i64>);

/// Parse fold-file `text` with an already-resolved `fmt` (`csv`/`json`/`txt`/
/// `yaml`). `auto` is resolved by the caller from the file extension.
pub fn parse_fold_str(text: &str, fmt: &str) -> Result<Vec<Fold>, SpecError> {
    let text = text.trim_start_matches('\u{feff}');
    let folds = match fmt {
        "csv" => parse_csv(text),
        "json" => parse_json(
            &crate::canonical_json::parse_json_value(text)
                .map_err(|e| SpecError::new(format!("fold JSON: {e}")))?,
        ),
        "yaml" | "yml" => parse_json(
            &crate::canonical_json::parse_yaml_value(text)
                .map_err(|e| SpecError::new(format!("fold YAML: {e}")))?,
        ),
        "txt" => parse_txt(text),
        other => Err(SpecError::new(format!(
            "unsupported fold-file format: {other:?}"
        ))),
    }?;
    if folds.is_empty() {
        return Err(SpecError::new("the fold file has no folds"));
    }
    Ok(folds)
}

/// A CSV value without its spaces and quotes: `, "x"` keeps both in the csv crate.
fn cell(value: &str) -> String {
    let value = value.trim();
    let inner = value.strip_prefix('"').and_then(|v| v.strip_suffix('"'));
    inner.unwrap_or(value).trim().to_string()
}

const SAMPLE_COLUMNS: [&str; 4] = ["sample_id", "id", "index", "sample"];

fn parse_csv(text: &str) -> Result<Vec<Fold>, SpecError> {
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .from_reader(text.as_bytes());
    let mut records = rdr.records();
    let headers: Vec<String> = match records.next() {
        Some(Ok(r)) => r.iter().map(cell).collect(),
        Some(Err(e)) => return Err(SpecError::new(format!("fold CSV: {e}"))),
        None => return Ok(vec![]),
    };
    let rows: Vec<Vec<String>> = records
        .map(|r| {
            r.map(|r| r.iter().map(cell).collect())
                .map_err(|e| SpecError::new(format!("fold CSV: {e}")))
        })
        .collect::<Result<_, _>>()?;
    let extra = |row: &Vec<String>| row.iter().skip(headers.len()).any(|v| !v.trim().is_empty());
    if let Some(row) = rows.iter().find(|row| extra(row)) {
        return Err(SpecError::new(format!(
            "a row of the fold CSV has {} values for {} columns: {}",
            row.len(),
            headers.len(),
            row.join(",")
        )));
    }
    let lower: Vec<String> = headers.iter().map(|h| h.to_lowercase()).collect();
    if headers.iter().all(|h| h.starts_with("fold_")) {
        return csv_nirs4all(&headers, &rows);
    }
    let fold = lower.iter().any(|h| h == "fold");
    let sample = lower.iter().any(|h| SAMPLE_COLUMNS.contains(&h.as_str()));
    // One of the two columns under another name would give folds by row position.
    if fold != sample && headers.len() > 1 {
        return Err(SpecError::new(format!(
            "a fold CSV with one row for each sample needs the columns fold and sample_id; it has {}",
            headers.join(", ")
        )));
    }
    if fold {
        csv_assignment(&headers, &rows)
    } else {
        csv_nirs4all(&headers, &rows)
    }
}

fn csv_nirs4all(headers: &[String], rows: &[Vec<String>]) -> Result<Vec<Fold>, SpecError> {
    let n_folds = headers.len();
    let mut fold_train: Vec<Vec<i64>> = vec![vec![]; n_folds];
    for row in rows {
        for (i, value) in row.iter().enumerate() {
            if i < n_folds && !value.trim().is_empty() {
                let index = value
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| SpecError::new(format!("non-integer fold index: {value:?}")))?;
                fold_train[i].push(index);
            }
        }
    }
    let all_ids: BTreeSet<i64> = fold_train.iter().flatten().copied().collect();
    Ok(fold_train
        .iter()
        .map(|train| {
            let train_set: BTreeSet<i64> = train.iter().copied().collect();
            let t = train.clone();
            let val: Vec<i64> = all_ids
                .iter()
                .copied()
                .filter(|s| !train_set.contains(s))
                .collect();
            (t, val)
        })
        .collect())
}

fn csv_assignment(headers: &[String], rows: &[Vec<String>]) -> Result<Vec<Fold>, SpecError> {
    let lower: Vec<String> = headers.iter().map(|h| h.to_lowercase()).collect();
    let fold_col = lower.iter().position(|h| h == "fold").unwrap();
    let sample_col = SAMPLE_COLUMNS
        .iter()
        .find_map(|c| lower.iter().position(|h| h == c));
    let mut fold_to_samples: std::collections::BTreeMap<i64, Vec<i64>> =
        std::collections::BTreeMap::new();
    for (row_idx, row) in rows.iter().enumerate() {
        let fold_value: i64 = row
            .get(fold_col)
            .and_then(|v| v.trim().parse().ok())
            .ok_or_else(|| SpecError::new("fold column has a non-integer value"))?;
        let sample_id = match sample_col {
            Some(c) => row
                .get(c)
                .and_then(|v| v.trim().parse().ok())
                .ok_or_else(|| SpecError::new("sample column has a non-integer value"))?,
            None => row_idx as i64,
        };
        fold_to_samples
            .entry(fold_value)
            .or_default()
            .push(sample_id);
    }
    let all_samples: BTreeSet<i64> = fold_to_samples.values().flatten().copied().collect();
    Ok(fold_to_samples
        .values()
        .map(|members| {
            let mset: BTreeSet<i64> = members.iter().copied().collect();
            let train: Vec<i64> = all_samples
                .iter()
                .copied()
                .filter(|s| !mset.contains(s))
                .collect();
            let val = members.clone();
            (train, val)
        })
        .collect())
}

pub(crate) fn parse_json(data: &Value) -> Result<Vec<Fold>, SpecError> {
    let arr = data
        .as_array()
        .ok_or_else(|| SpecError::new("fold JSON/YAML must be a list of {train, val} objects"))?;
    let int_list = |value: &Value| -> Result<Vec<i64>, SpecError> {
        let values = value
            .as_array()
            .ok_or_else(|| SpecError::new("fold sides must be arrays of integer indices"))?;
        values
            .iter()
            .map(|index| {
                index.as_i64().ok_or_else(|| {
                    SpecError::new("fold indices must be integers (not bool, float or string)")
                })
            })
            .collect()
    };
    arr.iter()
        .map(|obj| {
            let m = obj.as_object().ok_or_else(|| {
                SpecError::new("each fold entry must be a mapping with 'train' and 'val'/'test'")
            })?;
            let empty = |v: &Value| v.is_null() || v.as_array().is_some_and(Vec::is_empty);
            let val = m.get("val").filter(|val| !empty(val));
            let held = val.or_else(|| m.get("test")).or_else(|| m.get("val"));
            let sides = m.get("train").zip(held);
            let (train, val) = sides.ok_or_else(|| {
                let keys = m.keys().map(|key| format!("'{key}'")).collect::<Vec<_>>();
                SpecError::new(format!(
                    "a fold needs 'train' and 'val' (or 'test'); this one has {}",
                    keys.join(", ")
                ))
            })?;
            Ok((int_list(train)?, int_list(val)?))
        })
        .collect()
}

fn parse_txt(text: &str) -> Result<Vec<Fold>, SpecError> {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() & 1 != 0 {
        return Err(SpecError::new(
            "TXT fold file must have an even number of non-empty lines (train/val pairs)",
        ));
    }
    let parse_line = |line: &str| -> Result<Vec<i64>, SpecError> {
        line.split(',')
            .filter(|x| !x.trim().is_empty())
            .map(|x| {
                x.trim()
                    .parse::<i64>()
                    .map_err(|_| SpecError::new("non-integer fold index"))
            })
            .collect()
    };
    let mut folds = vec![];
    let mut i = 0;
    while i < lines.len() {
        folds.push((parse_line(lines[i])?, parse_line(lines[i + 1])?));
        i += 2;
    }
    Ok(folds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fold_with_other_keys_is_refused() {
        for text in [
            r#"[{"train": [0, 1], "validation": [2, 3]}]"#,
            r#"[{"val": [0, 1]}]"#,
        ] {
            let error = parse_fold_str(text, "json").unwrap_err().to_string();
            assert!(error.contains("a fold needs 'train' and 'val'"), "{error}");
        }
    }

    #[test]
    fn csv_nirs4all_train_columns() {
        // cookbook test_folds_file_case: fold_0,fold_1 with train ids per column.
        let folds = parse_fold_str("fold_0,fold_1\n0,2\n1,3\n,4\n,5\n", "csv").unwrap();
        assert_eq!(folds.len(), 2);
        assert_eq!(folds[0], (vec![0, 1], vec![2, 3, 4, 5]));
        assert_eq!(folds[1], (vec![2, 3, 4, 5], vec![0, 1]));
    }

    #[test]
    fn csv_columns_of_unequal_length() {
        let folds = parse_fold_str("fold_0,fold_1,fold_2\n0,3,6\n1,4,7\n2,5,\n", "csv").unwrap();
        assert_eq!(folds[0], (vec![0, 1, 2], vec![3, 4, 5, 6, 7]));
        assert_eq!(folds[2], (vec![6, 7], vec![0, 1, 2, 3, 4, 5]));
    }

    #[test]
    fn csv_assignment_names_the_validation_fold_of_each_sample() {
        let folds = parse_fold_str("sample_id,fold\n0,0\n1,0\n2,1\n3,1\n4,2\n5,2\n", "csv");
        assert_eq!(
            folds.unwrap(),
            vec![
                (vec![2, 3, 4, 5], vec![0, 1]),
                (vec![0, 1, 4, 5], vec![2, 3]),
                (vec![0, 1, 2, 3], vec![4, 5]),
            ]
        );
        // Without a column of samples, the rows are numbered from zero.
        assert_eq!(
            parse_fold_str("fold\n1\n0\n1\n", "csv").unwrap(),
            vec![(vec![0, 2], vec![1]), (vec![1], vec![0, 2])]
        );
    }

    #[test]
    fn csv_names_can_have_spaces_and_a_byte_order_mark() {
        let text = "fold, sample_id\n0,0\n0,2\n1,1\n1,3\n";
        let expected = vec![(vec![1, 3], vec![0, 2]), (vec![0, 2], vec![1, 3])];
        assert_eq!(parse_fold_str(text, "csv").unwrap(), expected);
        let text = format!("\u{feff}{text}");
        assert_eq!(parse_fold_str(&text, "csv").unwrap(), expected);
        let text = "\"fold\", \"sample_id\"\n0, \"0\"\n0, 2\n1, 1\n1, 3\n";
        assert_eq!(parse_fold_str(text, "csv").unwrap(), expected);
    }

    #[test]
    fn csv_rows_of_samples_need_both_columns() {
        for text in ["fold_id,sample_id\n0,2\n1,1\n", "fold,site\n0,2\n1,1\n"] {
            let error = parse_fold_str(text, "csv").unwrap_err().to_string();
            assert!(
                error.contains("needs the columns fold and sample_id"),
                "{error}"
            );
        }
    }

    #[test]
    fn a_file_without_folds_or_with_too_many_values_is_refused() {
        for (fmt, text, message) in [
            ("csv", "", "no folds"),
            ("csv", "sample_id,fold\n", "no folds"),
            (
                "csv",
                "fold_0,fold_1\n0,1,2\n",
                "3 values for 2 columns: 0,1,2",
            ),
        ] {
            let error = parse_fold_str(text, fmt).unwrap_err().to_string();
            assert!(error.contains(message), "{text}: {error}");
        }
    }

    #[test]
    fn json_test_is_another_name_of_val() {
        let folds = parse_fold_str(r#"[{"train":[0,1],"test":[2]}]"#, "json").unwrap();
        assert_eq!(folds, vec![(vec![0, 1], vec![2])]);
        for val in ["[]", "null"] {
            let text = format!(r#"[{{"train":[0,1],"val":{val},"test":[2]}}]"#);
            assert_eq!(parse_fold_str(&text, "json").unwrap(), folds);
        }
    }

    #[test]
    fn json_train_val() {
        let folds = parse_fold_str(r#"[{"train":[0,1,2,3],"val":[4,5]}]"#, "json").unwrap();
        assert_eq!(folds, vec![(vec![0, 1, 2, 3], vec![4, 5])]);
    }

    #[test]
    fn yaml_has_the_entries_of_json() {
        let block = "- train: [0, 1, 2]\n  val:\n    - 3\n- {train: [3], test: [0, 1, 2]}\n";
        let expected = vec![(vec![0, 1, 2], vec![3]), (vec![3], vec![0, 1, 2])];
        assert_eq!(parse_fold_str(block, "yaml").unwrap(), expected);
    }

    #[test]
    fn txt_alternating() {
        let folds = parse_fold_str("0,1,2\n3,4\n", "txt").unwrap();
        assert_eq!(folds, vec![(vec![0, 1, 2], vec![3, 4])]);
    }
}

#[cfg(test)]
mod strict_fold_parser_tests {
    use super::*;

    #[test]
    fn invalid_cells_never_disappear_or_coerce() {
        for (fmt, text) in [
            ("json", r#"[{"train":[true],"val":[5]}]"#),
            ("json", r#"[{"train":[1.0],"val":[5]}]"#),
            ("json", r#"[{"train":["1"],"val":[5]}]"#),
            ("json", r#"[{"train":1,"val":[5]}]"#),
            ("yaml", "- {train: [yes], val: [5]}"),
            ("yaml", "- {train: [1.0], val: [5]}"),
            ("yaml", "- {train: ['1'], val: [5]}"),
            ("yaml", "train: [1]"),
            ("txt", "1.0\n5\n"),
            ("csv", "fold_0\n1.0\n"),
            ("csv", "sample_id,fold\n1.0,0\n5,1\n"),
        ] {
            assert!(parse_fold_str(text, fmt).is_err(), "{fmt}: {text}");
        }
        // Admission must see duplicates rather than a silently deduplicated side.
        assert_eq!(
            parse_fold_str("fold_0\n1\n1\n", "csv").unwrap(),
            vec![(vec![1, 1], vec![])]
        );
        assert_eq!(
            parse_fold_str("fold_0\n1\n3\n5\n", "csv").unwrap(),
            vec![(vec![1, 3, 5], vec![])]
        );
    }
}
