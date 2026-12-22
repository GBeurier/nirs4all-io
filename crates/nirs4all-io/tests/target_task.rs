// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The task proposed for a target file.

use nirs4all_io::core::infer::memory::{infer_named_bytes, NamedBytes};
use nirs4all_io::core::infer::InferOptions;
use nirs4all_io::infer::infer_path;

/// Proposed task from files on disk and from the same files in memory.
fn task(targets: &str) -> String {
    let dir = tempfile::tempdir().unwrap();
    let n = targets.lines().count() - 1;
    let mut spectra = "1000;1100;1200\n".to_string();
    for row in 0..n {
        spectra += &format!("0.{row};1.{row};2.{row}\n");
    }
    let files = [("Xcal.csv", spectra.as_str()), ("Ycal.csv", targets)];
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    let options = InferOptions::default();
    let on_disk = infer_path(dir.path().to_str().unwrap(), &options).unwrap();
    let named = files.map(|(name, text)| NamedBytes {
        name: name.into(),
        bytes: text.into(),
    });
    let in_memory = infer_named_bytes(&named, &options).unwrap();
    let value = |plan: nirs4all_io::core::infer::DatasetPlan| {
        plan.task_type.unwrap().value.as_str().unwrap().to_string()
    };
    let (on_disk, in_memory) = (value(on_disk), value(in_memory));
    assert_eq!(on_disk, in_memory);
    on_disk
}

/// The sample names of a target file are not its labels.
#[test]
fn the_key_column_is_not_the_target() {
    let dir = tempfile::tempdir().unwrap();
    let mut spectra = "sample_id;1000;1100;1200\n".to_string();
    let mut targets = "sample_id;protein\n".to_string();
    for row in 0..30 {
        spectra += &format!("s{row};0.{row};1.{row};2.{row}\n");
        targets += &format!("s{row};{}.37\n", 10 + row);
    }
    let files = [("Xcal.csv", spectra), ("Ycal.csv", targets)];
    for (name, text) in &files {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    let options = InferOptions::default();
    let on_disk = infer_path(dir.path().to_str().unwrap(), &options).unwrap();
    let named = files.map(|(name, text)| NamedBytes {
        name: name.into(),
        bytes: text.into(),
    });
    let in_memory = infer_named_bytes(&named, &options).unwrap();
    for plan in [on_disk, in_memory] {
        assert_eq!(plan.task_type.unwrap().value, "regression");
        let spec = plan.resolved_spec.unwrap().to_value();
        assert_eq!(spec["sources"][1]["key"], "sample_id");
    }
}

#[test]
fn text_labels_are_classes() {
    assert_eq!(task("variety\nTauro\nRenzo\nTauro\nTauro\n"), "binary");
    assert_eq!(task("variety\nTauro\nRenzo\nTorino\nTauro\n"), "multiclass");
}

#[test]
fn numbers_keep_the_numeric_rule() {
    assert_eq!(task("y\n12.5\n8.25\n15\n9.75\n"), "regression");
    assert_eq!(
        task("y;z\n12,5;1,5\n8,25;2,5\n15,1;3,5\n9,75;4,5\n"),
        "regression"
    );
    assert_eq!(task("y\n0\n1\n1\n0\n"), "binary");
    // One column with decimal commas: the delimiter is unresolved.
    assert_eq!(task("Protein, %\n12,5\n13,1\n"), "regression");
}
