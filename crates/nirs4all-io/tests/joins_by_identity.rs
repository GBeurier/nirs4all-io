// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Files are joined by sample identity, never by row position.
//!
//! Each value names its sample: sample `sN` has spectrum `N0, N1`, marker
//! `N00` and target `N.5`. A row joined to the wrong sample is visible.

use nirs4all_io::api::{load_assembled, Input};
use nirs4all_io::core::materialize::{AssembledDataset, Cell};
use serde_json::{json, Value};

fn load(files: &[(&str, &str)], mut spec: Value) -> Result<AssembledDataset, String> {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    for source in spec["sources"].as_array_mut().unwrap() {
        source["input"] = json!(dir.path().join(source["input"].as_str().unwrap()));
    }
    load_assembled(&Input::Spec(spec), None, None).map_err(|error| error.to_string())
}

const NIR: &str = "id;1000;1100\ns3;30;31\ns1;10;11\ns2;20;21\n";

/// Spectra, markers and targets, all keyed by `id`.
fn study(markers: &str, targets: &str, join: Value) -> Result<AssembledDataset, String> {
    let joined = |coverage: Option<&Value>| {
        let mut value = json!({"to": "nir", "on": "id", "how": "1:1"});
        if let Some(coverage) = coverage {
            value["coverage"] = coverage.clone();
        }
        value
    };
    load(
        &[("nir.csv", NIR), ("m.csv", markers), ("y.csv", targets)],
        json!({
            "params": {"delimiter": ";", "na": {"policy": "ignore"}},
            "sample_index": {"by": "id", "key": "id"},
            "sources": [
                {"id": "nir", "role": "mixed", "input": "nir.csv", "key": "id",
                 "columns": {"metadata": "id", "features": "rest"}},
                {"id": "markers", "role": "features", "input": "m.csv", "key": "id",
                 "join": joined(None)},
                {"id": "y", "role": "targets", "input": "y.csv", "key": "id",
                 "join": joined(Some(&join))},
            ],
        }),
    )
}

fn ids(data: &AssembledDataset, partition: &str) -> Vec<String> {
    let metadata = data.blocks[partition].metadata.as_ref().unwrap();
    metadata
        .columns
        .iter()
        .find(|c| c.name == "id")
        .unwrap()
        .values
        .iter()
        .map(|cell| match cell {
            Cell::Str(id) => id.clone(),
            other => panic!("{other:?}"),
        })
        .collect()
}

#[test]
fn shuffled_files_follow_the_order_of_the_first_source() {
    let data = study(
        "id;gene\ns1;100\ns2;200\ns3;300\n",
        "id;protein\ns2;2.5\ns3;3.5\ns1;1.5\n",
        json!("complete"),
    )
    .unwrap();
    let block = &data.blocks["train"];
    assert_eq!(ids(&data, "train"), ["s3", "s1", "s2"]);
    assert_eq!(block.x[0].data, [30., 31., 10., 11., 20., 21.]);
    assert_eq!(block.x[1].data, [300., 100., 200.]);
    assert_eq!(block.y.as_ref().unwrap().data, [3.5, 1.5, 2.5]);
}

#[test]
fn a_sample_without_a_target_follows_the_declared_coverage() {
    let markers = "id;gene\ns1;100\ns2;200\ns3;300\n";
    let targets = "id;protein\ns3;3.5\ns2;2.5\n";
    for coverage in ["complete", "error"] {
        let error = study(markers, targets, json!(coverage)).unwrap_err();
        assert!(
            error.contains("in 'y'") && error.contains("'s1'"),
            "{error}"
        );
    }
    let data = study(markers, targets, json!("drop")).unwrap();
    assert_eq!(ids(&data, "train"), ["s3", "s2"]);
    assert_eq!(data.blocks["train"].x[0].data, [30., 31., 20., 21.]);
    assert_eq!(data.blocks["train"].x[1].data, [300., 200.]);
    assert_eq!(data.blocks["train"].y.as_ref().unwrap().data, [3.5, 2.5]);

    let data = study(markers, targets, json!("warn")).unwrap();
    assert_eq!(ids(&data, "train"), ["s3", "s1", "s2"]);
    let y = data.blocks["train"].y.as_ref().unwrap();
    assert_eq!((y.data[0], y.data[2]), (3.5, 2.5));
    assert!(y.data[1].is_nan() && !y.validity[1]);
}

#[test]
fn a_repeated_id_is_refused_when_rows_must_match_one_to_one() {
    let markers = "id;gene\ns1;100\ns2;200\ns3;300\n";
    let error = study(
        markers,
        "id;protein\ns1;1.5\ns2;2.5\ns3;3.5\ns2;9.5\n",
        json!("complete"),
    )
    .unwrap_err();
    assert!(error.contains("duplicate keys on right 'y'"), "{error}");
}

/// Both files list `s1, s1, s2, s2`, but the second one lists the scans of each
/// sample from the last to the first. Pairing the rows by order would give each
/// scan the value of the other. The scan number in the key pairs them.
#[test]
fn a_key_repeated_in_both_files_needs_the_scan_number() {
    let scans = |on: Value, how: &str| {
        load(
            &[
                (
                    "x.csv",
                    "id;scan;1000\ns1;1;11\ns1;2;12\ns2;1;21\ns2;2;22\n",
                ),
                (
                    "y.csv",
                    "id;scan;protein\ns1;2;1.2\ns1;1;1.1\ns2;2;2.2\ns2;1;2.1\n",
                ),
            ],
            json!({
                "params": {"delimiter": ";"},
                "sources": [
                    {"id": "x", "role": "mixed", "input": "x.csv", "key": on,
                     "columns": {"metadata": ["id", "scan"], "features": "rest"}},
                    {"id": "y", "role": "mixed", "input": "y.csv", "key": on,
                     "columns": {"metadata": ["id", "scan"], "targets": "protein"},
                     "join": {"to": "x", "on": on, "how": how, "coverage": "complete"}},
                ],
            }),
        )
    };
    for how in ["1:1", "m:1", "1:m"] {
        let error = scans(json!("id"), how).unwrap_err();
        assert!(
            error.contains("duplicate keys on") && error.contains("`[id, scan]`"),
            "{error}"
        );
    }
    let data = scans(json!(["id", "scan"]), "1:1").unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.x[0].data, [11., 12., 21., 22.]);
    assert_eq!(block.y.as_ref().unwrap().data, [1.1, 1.2, 2.1, 2.2]);
}

/// Two scans of `s1` receive the one target of `s1`, wherever its row is. The
/// repetition column stays available, also when it is the join key.
#[test]
fn repeated_scans_share_the_target_of_their_sample() {
    let scans = |repetition: &str| {
        load(
            &[
                (
                    "scans.csv",
                    "id;1000;1100\ns2;20;21\ns1;10;11\ns2;22;23\ns1;12;13\n",
                ),
                ("y.csv", "id;protein\ns1;1.5\ns2;2.5\n"),
            ],
            json!({
                "params": {"delimiter": ";"},
                "repetition": repetition,
                "sources": [
                    {"id": "scans", "role": "features", "input": "scans.csv", "key": "id"},
                    {"id": "y", "role": "targets", "input": "y.csv", "key": "id",
                     "join": {"to": "scans", "on": "id", "how": "m:1", "coverage": "complete"}},
                ],
            }),
        )
    };
    let data = scans("id").unwrap();
    let block = &data.blocks["train"];
    assert_eq!(ids(&data, "train"), ["s2", "s1", "s2", "s1"]);
    assert_eq!(block.x[0].data, [20., 21., 10., 11., 22., 23., 12., 13.]);
    assert_eq!(block.y.as_ref().unwrap().data, [2.5, 1.5, 2.5, 1.5]);
    assert_eq!(data.repetition.as_deref(), Some("id"));

    // A name that no file holds changes neither X nor y, and it is said.
    assert!(data.warnings.is_empty());
    let unknown = scans("sample").unwrap();
    assert_eq!(unknown.blocks["train"].x[0].data, block.x[0].data);
    assert!(unknown.warnings[0].contains("'sample'"));
}

/// Naming a repetition column does not take it away from its declared role.
#[test]
fn a_repetition_column_keeps_its_declared_role() {
    let data = load(
        &[("X.csv", "rep;1000\n1;10\n1;12\n2;20\n")],
        json!({
            "params": {"delimiter": ";"},
            "repetition": "rep",
            "sources": [{"id": "x", "role": "mixed", "input": "X.csv",
                         "columns": {"features": ["1000"], "targets": ["rep"]}}],
        }),
    )
    .unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.x[0].data, [10., 12., 20.]);
    assert_eq!(block.y.as_ref().unwrap().data, [1., 1., 2.]);
}

/// Without a declared key, files are paired row by row. When both name the same
/// samples in other rows, the targets would belong to other spectra.
#[test]
fn files_that_name_other_rows_are_not_paired_by_position() {
    let pair = |targets: &str| {
        load(
            &[
                ("X.csv", "id;1000;1100\n3;30;31\n1;10;11\n2;20;21\n"),
                ("y.csv", targets),
            ],
            json!({
                "params": {"delimiter": ";"},
                "sources": [
                    {"id": "x", "input": "X.csv", "role": "mixed",
                     "columns": {"metadata": "id", "features": "rest"}},
                    {"id": "y", "input": "y.csv", "role": "mixed",
                     "columns": {"metadata": "id", "targets": "protein"}},
                ],
            }),
        )
    };
    // 1 in one file and 1.0 in the other are one name.
    for targets in [
        "id;protein\n1;1.5\n2;2.5\n3;3.5\n",
        "id;protein\n1.0;1.5\n2.0;2.5\n3.0;3.5\n",
    ] {
        let error = pair(targets).unwrap_err();
        assert!(
            error.contains("'id'") && error.contains("join key"),
            "{error}"
        );
    }

    let same_rows = pair("id;protein\n3;3.5\n1;1.5\n2;2.5\n").unwrap();
    let y = same_rows.blocks["train"].y.as_ref().unwrap();
    assert_eq!(y.data, [3.5, 1.5, 2.5]);
}

/// The names 1.10, 1.1 and 1.100 are one number: they cannot join two files.
#[test]
fn a_folder_with_ambiguous_numeric_names_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    for (name, text) in [
        (
            "Xcal.csv",
            "id;1000;1100\n1.10;1;2\n1.1;3;4\n1.100;5;6\n2;7;8\n",
        ),
        (
            "Ycal.csv",
            "id;protein\n2;4.5\n1.100;3.5\n1.1;2.5\n1.10;1.5\n",
        ),
    ] {
        std::fs::write(dir.path().join(name), text).unwrap();
    }
    let folder = Input::Path(dir.path().to_str().unwrap().into());
    let error = load_assembled(&folder, None, None).unwrap_err().to_string();
    assert!(error.contains("'id'"), "{error}");
}

/// The same when every name of the file is one number: 1.10 and 1.1 are swapped.
#[test]
fn names_that_are_one_number_are_not_paired_by_position() {
    let load = |x: &str, y: &str| {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Xcal.csv"), x).unwrap();
        std::fs::write(dir.path().join("Ycal.csv"), y).unwrap();
        let folder = Input::Path(dir.path().to_str().unwrap().into());
        load_assembled(&folder, None, None).map_err(|error| error.to_string())
    };
    for (one, two) in [("1.10", "1.1"), ("1e5", "100000")] {
        let x = format!("id;1000;1100\n{one};1;2\n{two};3;4\n");
        let error = load(&x, &format!("id;protein\n{two};2.5\n{one};1.5\n"))
            .expect_err("the two targets are swapped");
        assert!(error.contains("in other rows"), "{error}");
        let data = load(&x, &format!("id;protein\n{one};1.5\n{two};2.5\n")).unwrap();
        let y = data.blocks["train"].y.as_ref().unwrap();
        assert!(y.data.ends_with(&[2.5]) && y.data.contains(&1.5));
    }
}

/// `Xcal_MIR.csv` contains the letters `cal_m`, a name of metadata files.
#[test]
fn a_spectral_or_target_file_is_not_metadata_too() {
    for (x, y) in [("Xcal_MIR.csv", "Ycal.csv"), ("Xcal.csv", "Ycal_max.csv")] {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(x), "1000;1100\n1;2\n3;4\n").unwrap();
        std::fs::write(dir.path().join(y), "protein\n1.5\n2.5\n").unwrap();
        let folder = Input::Path(dir.path().to_str().unwrap().into());
        let data = load_assembled(&folder, None, None).unwrap();
        let block = &data.blocks["train"];
        assert_eq!(block.x[0].data, [1., 2., 3., 4.]);
        assert_eq!(block.y.as_ref().unwrap().data, [1.5, 2.5]);
        assert!(block.metadata.is_none(), "{x} {y}");
    }
}

/// `Xcal_metadata.csv` contains `xcal`, a name of spectral files.
#[test]
fn a_metadata_file_is_not_a_spectral_source_too() {
    for (x, metadata) in [
        ("Xcal.csv", "Xcal_metadata.csv"),
        ("Xtrain.csv", "Xtrain_meta.csv"),
        ("Xcal.csv", "XcalMetadata.csv"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(x), "1000;1100\n1;2\n3;4\n").unwrap();
        std::fs::write(dir.path().join("Ycal.csv"), "protein\n1.5\n2.5\n").unwrap();
        std::fs::write(dir.path().join(metadata), "site\nn\ns\n").unwrap();
        let folder = Input::Path(dir.path().to_str().unwrap().into());
        let data = load_assembled(&folder, None, None).unwrap();
        let block = &data.blocks["train"];
        assert_eq!(block.x.len(), 1, "{metadata}");
        assert_eq!(block.x[0].data, [1., 2., 3., 4.]);
        let site = &block.metadata.as_ref().expect(metadata).columns[0];
        assert_eq!(
            format!("{:?}", site.values),
            r#"[Str("n"), Str("s")]"#,
            "{metadata}"
        );
    }
}

/// `X_values.csv` contains `x_val`, a name of validation files.
#[test]
fn a_file_of_values_is_not_a_test_file() {
    let load = |names: &[&str]| {
        let dir = tempfile::tempdir().unwrap();
        for name in names {
            let text = if name.starts_with('Y') {
                "protein\n1.5\n2.5\n"
            } else {
                "1000;1100\n1;2\n3;4\n"
            };
            std::fs::write(dir.path().join(name), text).unwrap();
        }
        let folder = Input::Path(dir.path().to_str().unwrap().into());
        let data = load_assembled(&folder, None, None).unwrap();
        let mut partitions: Vec<_> = data.blocks.keys().cloned().collect();
        partitions.sort();
        partitions
    };
    assert_eq!(load(&["Xcal.csv", "Ycal.csv", "X_values.csv"]), ["train"]);
    assert_eq!(
        load(&["Xcal.csv", "Ycal.csv", "Xval_values.csv"]),
        ["test", "train"]
    );
}

/// `metabolites` does not end with `meta`: both files are spectral sources.
#[test]
fn a_spectral_file_whose_name_starts_like_metadata_stays_spectral() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("Xcal.csv"), "1000;1100\n1;2\n3;4\n").unwrap();
    std::fs::write(dir.path().join("Xcal_metabolites.csv"), "10;20\n5;6\n7;8\n").unwrap();
    let folder = Input::Path(dir.path().to_str().unwrap().into());
    let data = load_assembled(&folder, None, None).unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.x[1].data, [5., 6., 7., 8.]);
    assert!(block.metadata.is_none());
}

/// Neighbouring integers above 2^53 are one number in double precision.
#[test]
fn integers_and_decimals_keep_every_digit() {
    let data = load(
        &[(
            "all.csv",
            "id;a;b;protein\n9007199254740993;0.1;1e-300;2.5\n9007199254740992;0.30000000000000004;123456.789;-0.1\n",
        )],
        json!({
            "params": {"delimiter": ";"},
            "sources": [{"id": "t", "role": "mixed", "input": "all.csv",
                         "columns": {"metadata": "id", "targets": "protein", "features": ["a", "b"]}}],
        }),
    )
    .unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.x[0].data, [0.1, 1e-300, 0.1 + 0.2, 123456.789]);
    assert_eq!(block.y.as_ref().unwrap().data, [2.5, -0.1]);
    assert_eq!(
        format!("{:?}", block.metadata.as_ref().unwrap().columns[0].values),
        "[Int(9007199254740993), Int(9007199254740992)]"
    );
}

/// The declared split and folds are carried by row, with nothing drawn.
#[test]
fn a_declared_split_and_its_folds_keep_their_rows() {
    let data = load(
        &[(
            "all.csv",
            "id;set;fold;1000;protein\ns1;train;b;10;1.5\ns2;test;;20;2.5\ns3;train;a;30;3.5\ns4;train;b;40;4.5\n",
        )],
        json!({
            "params": {"delimiter": ";"},
            "sources": [{"id": "t", "role": "mixed", "input": "all.csv",
                         "columns": {"metadata": ["id", "set", "fold"], "targets": "protein", "features": "1000"}}],
            "partitions": {"by": "column", "column": "set", "train_values": ["train"], "test_values": ["test"]},
            "folds": {"column": "fold"},
        }),
    )
    .unwrap();
    assert_eq!(ids(&data, "train"), ["s1", "s3", "s4"]);
    assert_eq!(ids(&data, "test"), ["s2"]);
    assert_eq!(data.blocks["train"].x[0].data, [10., 30., 40.]);
    assert_eq!(data.blocks["test"].y.as_ref().unwrap().data, [2.5]);
    let mut folds: Vec<(Vec<i64>, Vec<i64>)> = data.folds.clone();
    folds.sort();
    assert_eq!(folds, [(vec![0, 2], vec![1]), (vec![1], vec![0, 2])]);
}
