// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Fold-file reading — the facade's filesystem entry.
//!
//! The pure parser (`parse_fold_str`) moved into `nirs4all-io-core`. This module
//! keeps only the IO side: existence check, read, and extension→format inference,
//! then delegates to the shared core parser. The types of the folds are re-exported.

use std::path::Path;

use super::limits::{LoadLimits, ReadBudget};
use nirs4all_io_core::materialize::folds::parse_fold_str;
use nirs4all_io_core::spec::SpecError;

pub use nirs4all_io_core::materialize::folds::{Fold, FoldFile, FoldSamples};

/// Format of a fold file by its extension, or `None` for another kind of file.
pub fn fold_file_format(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "csv" => Some("csv"),
        "json" => Some("json"),
        "yaml" | "yml" => Some("yaml"),
        "txt" => Some("txt"),
        _ => None,
    }
}

/// Parse a fold file (`fmt` `"auto"` infers from the extension).
pub fn parse_fold_file(path: &Path, fmt: &str) -> Result<FoldFile, SpecError> {
    parse_fold_file_with_budget(path, fmt, &mut ReadBudget::new(LoadLimits::default())?)
}

pub(crate) fn parse_fold_file_with_budget(
    path: &Path,
    fmt: &str,
    budget: &mut ReadBudget,
) -> Result<FoldFile, SpecError> {
    if !budget.supplied.contains_key(path) && !path.exists() {
        return Err(SpecError::new(format!(
            "fold file not found: {}",
            path.display()
        )));
    }
    let fmt = if fmt.is_empty() || fmt == "auto" {
        fold_file_format(path).ok_or_else(|| {
            SpecError::new(format!(
                "cannot infer fold-file format from {:?}; set folds.format",
                path.extension().and_then(|e| e.to_str()).unwrap_or("")
            ))
        })?
    } else {
        fmt
    };
    let text = String::from_utf8(budget.read(path)?)
        .map_err(|e| SpecError::new(format!("cannot read fold file {}: {e}", path.display())))?;
    parse_fold_str(&text, fmt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write(dir: &Path, name: &str, content: &str) -> std::path::PathBuf {
        let p = dir.join(name);
        std::fs::File::create(&p)
            .unwrap()
            .write_all(content.as_bytes())
            .unwrap();
        p
    }

    #[test]
    fn csv_nirs4all_train_columns() {
        // cookbook test_folds_file_case: fold_0,fold_1 with train ids per column.
        let tmp = tempfile::tempdir().unwrap();
        let p = write(tmp.path(), "folds.csv", "fold_0,fold_1\n0,2\n1,3\n,4\n,5\n");
        let folds = parse_fold_file(&p, "csv").unwrap().folds;
        assert_eq!(folds.len(), 2);
        assert_eq!(folds[0], (vec![0, 1], vec![2, 3, 4, 5]));
        assert_eq!(folds[1], (vec![2, 3, 4, 5], vec![0, 1]));
    }

    #[test]
    fn json_train_val() {
        let tmp = tempfile::tempdir().unwrap();
        let p = write(tmp.path(), "f.json", r#"[{"train":[0,1,2,3],"val":[4,5]}]"#);
        let folds = parse_fold_file(&p, "auto").unwrap().folds;
        assert_eq!(folds, vec![(vec![0, 1, 2, 3], vec![4, 5])]);
    }

    #[test]
    fn the_extension_gives_the_format_and_other_files_are_refused() {
        let formats = [
            ("a.csv", "csv"),
            ("a.JSON", "json"),
            ("a.yaml", "yaml"),
            ("a.yml", "yaml"),
            ("a.txt", "txt"),
        ];
        for (name, format) in formats {
            assert_eq!(fold_file_format(Path::new(name)), Some(format));
        }
        for name in ["sklearn.model_selection.KFold", "folds", "folds.xyz"] {
            assert_eq!(fold_file_format(Path::new(name)), None);
        }
        let tmp = tempfile::tempdir().unwrap();
        let other = write(tmp.path(), "folds.xyz", "0\n1\n");
        let error = parse_fold_file(&other, "auto").unwrap_err().message;
        assert!(error.contains("cannot infer fold-file format"), "{error}");
        let absent = parse_fold_file(&tmp.path().join("absent.csv"), "auto").unwrap_err();
        assert!(absent.message.contains("fold file not found"));
    }

    #[test]
    fn txt_alternating() {
        let tmp = tempfile::tempdir().unwrap();
        let p = write(tmp.path(), "f.txt", "0,1,2\n3,4\n");
        let folds = parse_fold_file(&p, "txt").unwrap().folds;
        assert_eq!(folds, vec![(vec![0, 1, 2], vec![3, 4])]);
    }
}
