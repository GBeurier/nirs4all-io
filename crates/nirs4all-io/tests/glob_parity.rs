// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Native glob parity + ambiguity guards (Codex #2 / #4).
//!
//! 1. A path-scoped feature glob (`spectra/*.csv`) must stay path-scoped: it
//!    merges only the files under `spectra/`, never a sibling `meta.csv`. The old
//!    facade stripped glob matches to basenames and re-globbed against basenames,
//!    so `spectra/*.csv` also swallowed `meta.csv`.
//! 2. A separator-free glob (`*.csv`) still basename-matches everything in
//!    `base_dir`.
//! 3. An exact/stem `input` that matches several supplied files is a hard error,
//!    not silent first-wins.

use nirs4all_io::core::materialize::{assemble_in_memory, InMemorySource, SourcePayload};
use nirs4all_io::core::spec::{normalize_to_spec_dict, DatasetSpec};
use nirs4all_io::materialize::assemble;
use serde_json::{json, Value};

fn build_spec(spec_json: &Value) -> DatasetSpec {
    DatasetSpec::from_value(&normalize_to_spec_dict(spec_json).unwrap()).expect("spec parses")
}

#[test]
fn path_scoped_glob_does_not_match_sibling_files() {
    let dir = tempfile::tempdir().expect("tmp dir");
    std::fs::create_dir(dir.path().join("spectra")).unwrap();
    // Two 3-wide spectra files under spectra/, sharing the same axis header.
    std::fs::write(
        dir.path().join("spectra").join("a.csv"),
        "1000;1005;1010\n0.1;0.2;0.3\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("spectra").join("b.csv"),
        "1000;1005;1010\n0.4;0.5;0.6\n",
    )
    .unwrap();
    // A sibling table directly in base_dir that the glob must NOT pull in.
    std::fs::write(
        dir.path().join("meta.csv"),
        "sample_id;protein\nx;11.0\ny;12.0\n",
    )
    .unwrap();

    let spec = build_spec(&json!({
        "name": "globbed",
        "sources": [{
            "id": "x",
            "role": "features",
            "input": "spectra/*.csv",
            "merge": "concat_samples",
        }],
    }));
    let assembled = assemble(&spec, dir.path()).expect("assemble path-scoped glob");
    let block = &assembled.blocks["train"];
    // Only the 2 spectra rows — meta.csv (2 rows, different shape) was not merged.
    assert_eq!(
        block.n_samples, 2,
        "glob matched exactly the 2 spectra files"
    );
    assert_eq!(
        block.x[0].n_cols, 3,
        "feature width is the spectra axis only"
    );
}

#[test]
fn separator_free_glob_basename_matches_base_dir() {
    let dir = tempfile::tempdir().expect("tmp dir");
    std::fs::write(dir.path().join("a.csv"), "1000;1005\n0.1;0.2\n").unwrap();
    std::fs::write(dir.path().join("b.csv"), "1000;1005\n0.3;0.4\n").unwrap();

    let spec = build_spec(&json!({
        "name": "flat-glob",
        "sources": [{
            "id": "x",
            "role": "features",
            "input": "*.csv",
            "merge": "concat_samples",
        }],
    }));
    let assembled = assemble(&spec, dir.path()).expect("assemble flat glob");
    assert_eq!(assembled.blocks["train"].n_samples, 2);
}

#[test]
fn ambiguous_stem_input_is_an_error() {
    // Two in-memory sources share the stem `scan`; an `input: "scan"` must error
    // rather than silently pick whichever was supplied first.
    let spec = build_spec(&json!({
        "name": "ambiguous",
        "sources": [{"id": "x", "role": "features", "input": "scan"}],
    }));
    let sources = vec![
        InMemorySource {
            name: "scan.csv".into(),
            payload: SourcePayload::Bytes(b"1000;1005\n0.1;0.2\n".to_vec()),
        },
        InMemorySource {
            name: "scan.asd".into(),
            payload: SourcePayload::Bytes(b"1000;1005\n0.3;0.4\n".to_vec()),
        },
    ];
    let err = assemble_in_memory(&spec, &sources, &std::collections::HashMap::new(), None)
        .expect_err("ambiguous stem must error");
    assert!(
        err.message.contains("ambiguous"),
        "error should flag ambiguity: {}",
        err.message
    );
}

#[test]
fn training_globs_never_pick_up_nested_test_features_or_targets() {
    let dir = tempfile::tempdir().unwrap();
    let mut sources = Vec::new();
    for (name, csv) in [
        ("spectra/X.csv", "1000;1005\n1;2\n"),
        ("spectra/test/X.csv", "1000;1005\n91;92\n"),
        ("targets/Y.csv", "y\n3.3\n"),
        ("targets/test/Y.csv", "y\n93.3\n"),
    ] {
        let path = dir.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, csv).unwrap();
        sources.push(InMemorySource {
            name: name.into(),
            payload: SourcePayload::Bytes(csv.as_bytes().to_vec()),
        });
    }
    let check = |data: &nirs4all_io::core::materialize::AssembledDataset| {
        assert_eq!(data.blocks["train"].x[0].data, [1.0, 2.0]);
        assert_eq!(data.blocks["train"].y.as_ref().unwrap().data, [3.3]);
        assert_eq!(data.blocks["test"].x[0].data, [91.0, 92.0]);
        assert_eq!(data.blocks["test"].y.as_ref().unwrap().data, [93.3]);
    };
    for separator in ["/", "\\"] {
        let spec = build_spec(&json!({"name":"scoped", "sources":[
            {"id":"train_x","role":"features","partition":"train","input":format!("spectra{separator}*.csv"),"merge":"concat_samples"},
            {"id":"train_y","role":"targets","partition":"train","input":format!("targets{separator}*.csv"),"merge":"concat_samples"},
            {"id":"test_x","role":"features","partition":"test","input":"spectra/test/X.csv"},
            {"id":"test_y","role":"targets","partition":"test","input":"targets/test/Y.csv"}
        ]}));
        check(&assemble_in_memory(&spec, &sources, &Default::default(), None).unwrap());
        if separator == "/" || cfg!(windows) {
            check(&assemble(&spec, dir.path()).unwrap());
        }
    }
}
