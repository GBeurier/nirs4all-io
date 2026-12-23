// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Several spectra of one sample: what is proposed, and how a name is derived.

use nirs4all_io::api::{load_assembled, Input};
use nirs4all_io::core::infer::{DatasetPlan, InferOptions};
use nirs4all_io::core::materialize::{AssembledDataset, Cell};
use nirs4all_io::core::spec::enums::AggregateMethod;
use nirs4all_io::infer::infer_path;
use serde_json::{json, Value};

struct Loaded {
    plan: DatasetPlan,
    accepted: AssembledDataset,
    folder: AssembledDataset,
}

/// A folder with one spectral file: its plan, the dataset of the accepted plan
/// and the dataset of the folder itself.
fn load(names: &[&str]) -> Loaded {
    let dir = tempfile::tempdir().unwrap();
    let mut text = "sample_id;1000;1100;1200\n".to_string();
    for (row, name) in names.iter().enumerate() {
        text += &format!("{name};0.{row}1;0.{row}2;0.{row}3\n");
    }
    std::fs::write(dir.path().join("Xcal.csv"), text).unwrap();
    let path = dir.path().to_str().unwrap().to_string();
    let plan = infer_path(&path, &InferOptions::default()).unwrap();
    let spec = plan.resolved_spec.as_ref().unwrap().to_value();
    Loaded {
        plan,
        accepted: load_assembled(&Input::Spec(spec), None, None).unwrap(),
        folder: load_assembled(&Input::Path(path), None, None).unwrap(),
    }
}

#[test]
fn repeated_names_are_proposed_as_repetitions() {
    for names in [vec!["a", "a", "b", "b"], vec!["a", "b", "a"]] {
        let loaded = load(&names);
        let data = &loaded.accepted;
        assert_eq!(data.repetition.as_deref(), Some("sample_id"));
        let aggregate = data.aggregate.as_ref().unwrap();
        assert_eq!(aggregate.by.as_deref(), Some("sample_id"));
        assert_eq!(aggregate.method, AggregateMethod::Median);
        // Every spectrum is still there: the scores are aggregated, not X.
        assert_eq!(data.blocks["train"].n_samples, names.len());
        assert!(loaded.plan.warnings.is_empty());
    }
}

/// Only the caller, who accepts a plan, decides that rows are repetitions.
#[test]
fn a_folder_loads_without_a_guessed_repetition() {
    let data = load(&["a", "a", "b", "b"]).folder;
    assert_eq!(data.repetition, None);
    assert!(data.aggregate.is_none());
    assert_eq!(data.blocks["train"].n_samples, 4);
}

#[test]
fn unique_names_are_not_repetitions() {
    let loaded = load(&["a", "b", "c", "d"]);
    assert_eq!(loaded.accepted.repetition, None);
    assert!(loaded.accepted.aggregate.is_none());
    assert!(loaded.plan.warnings.is_empty());
}

/// One name twice among four rows is more likely an error than a design.
#[test]
fn a_single_duplicate_is_a_warning_and_not_a_repetition() {
    let loaded = load(&["a", "a", "b", "c"]);
    assert_eq!(loaded.accepted.repetition, None);
    assert!(loaded.accepted.aggregate.is_none());
    let warnings = loaded.plan.warnings.join("\n");
    assert!(
        warnings.contains("'sample_id' has 1 duplicate"),
        "{warnings}"
    );
}

/// Sample names made from scan names by removing a suffix.
fn derived(scans: &[&str], suffix: &str) -> Result<AssembledDataset, String> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.csv");
    let mut text = "scan;1000\n".to_string();
    for (row, scan) in scans.iter().enumerate() {
        text += &format!("{scan};{row}\n");
    }
    std::fs::write(&path, text).unwrap();
    let spec: Value = json!({
        "sources": [{
            "id": "x", "role": "mixed", "input": path,
            "columns": {"metadata": ["scan", "sample"], "features": "1000"},
        }],
        "repetition": "sample",
        "sample_index": {
            "by": "id", "key": "sample", "repetition_id": "scan",
            "derive": {"from": "scan", "strip_suffix": suffix},
        },
    });
    load_assembled(&Input::Spec(spec), None, None).map_err(|error| error.to_string())
}

#[test]
fn a_suffix_rule_groups_the_scans_of_a_sample() {
    // A name without the suffix is a sample of its own.
    let scans = ["s1_rep1", "s2_rep1", "s1_rep2", "blank"];
    let data = derived(&scans, r"_rep\d+$").unwrap();
    let metadata = data.blocks["train"].metadata.as_ref().unwrap();
    let column = |name: &str| {
        let column = metadata.columns.iter().find(|c| c.name == name).unwrap();
        column.values.clone()
    };
    let text = |names: [&str; 4]| names.map(|name| Cell::Str(name.into())).to_vec();
    assert_eq!(column("scan"), text(scans));
    assert_eq!(column("sample"), text(["s1", "s2", "s1", "blank"]));
    assert_eq!(data.repetition.as_deref(), Some("sample"));
    assert_eq!(data.identity.repetition_id.as_deref(), Some("scan"));
}

#[test]
fn an_invalid_suffix_rule_is_refused() {
    let error = derived(&["s1_rep1"], "(").unwrap_err();
    assert!(error.contains("invalid derive strip_suffix"), "{error}");
}
