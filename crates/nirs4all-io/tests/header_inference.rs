// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Native infer -> accepted spec -> assembly, without fitting.

use nirs4all_io::core::infer::memory::{infer_named_bytes, NamedBytes};
use nirs4all_io::core::infer::InferOptions;
use nirs4all_io::core::spec::DatasetSpec;
use nirs4all_io::infer::infer_path;
use nirs4all_io::materialize::assemble;
use serde_json::{json, Value};

#[test]
fn unnamed_headerless_native_inference_keeps_twenty_by_seven_hundred_cells() {
    let directory = tempfile::tempdir().unwrap();
    let mut text = String::new();
    for row in 0..20 {
        text.push_str(&format!("0.{:07}", 465041 + row * 10000));
        for _ in 1..700 {
            text.push_str(";0.2");
        }
        text.push('\n');
    }
    for name in ["data.csv", "myspectra.csv"] {
        let path = directory.path().join(name);
        std::fs::write(&path, &text).unwrap();
        let auto = infer_path(path.to_str().unwrap(), &Default::default()).unwrap();
        assert_eq!(auto.params[name]["header_ambiguous"], json!(true));
        assert_eq!(
            auto.resolved_spec.unwrap().to_value()["sources"][0]["params"]["has_header"],
            json!(true)
        );
        let choices = InferOptions {
            params: json!({"has_header": true}),
            file_params: [(name.into(), json!({"has_header": false}))]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let plan = infer_path(path.to_str().unwrap(), &choices).unwrap();
        assert_eq!(plan.params[name]["has_header"]["value"], json!(false));
        assert_eq!(
            plan.warnings
                .iter()
                .filter(|w| w.contains(name) && w.contains("has_header=false"))
                .count(),
            0
        );
        let spec = plan.resolved_spec.unwrap();
        assert_eq!(
            spec.to_value()["sources"][0]["params"]["has_header"],
            json!(false)
        );
        let data = assemble(&spec, directory.path()).unwrap();
        let block = &data.blocks["train"];
        assert_eq!(block.source_ids, vec!["data"]);
        assert_eq!(block.n_samples, 20);
        assert_eq!(block.x[0].n_rows, 20);
        assert_eq!(block.x[0].n_cols, 699);
        assert_eq!(block.x[0].data[0], 0.0465041);
        assert_eq!(block.x[0].data[19 * 699], 0.0655041);
        assert_eq!(block.y.as_ref().unwrap().data, vec![0.2; 20]);
        assert!(data.identity.sample_id.is_none());

        let mut explicit = spec.to_value();
        explicit["sources"][0]["params"]["has_header"] = json!(true);
        explicit["sources"][0]["role"] = json!("features");
        explicit["sources"][0]
            .as_object_mut()
            .unwrap()
            .remove("columns");
        let explicit = DatasetSpec::from_value(&explicit).unwrap();
        let data = assemble(&explicit, directory.path()).unwrap();
        assert_eq!(data.blocks["train"].n_samples, 19);
        assert_eq!(data.blocks["train"].x[0].data[0], 0.0475041);
        assert!(!data.warnings.iter().any(|w| w.contains("has_header=false")));
    }
}

#[test]
fn mixed_header_native_inference_preserves_scientific_contents() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/goldens/contract/corpus/single_combined/data.csv");
    let plan = infer_path(path.to_str().unwrap(), &Default::default()).unwrap();
    assert_eq!(
        plan.params["data.csv"]["has_header"],
        json!({"value": true, "score": 0.85})
    );
    assert!(plan.axis.is_none());
    let spec = plan.resolved_spec.unwrap();
    assert_eq!(
        spec.to_value()["sources"][0]["params"]["has_header"],
        json!(true)
    );
    let data = assemble(&spec, path.parent().unwrap()).unwrap();
    let block = &data.blocks["train"];
    assert_eq!(block.n_samples, 6);
    assert_eq!(block.x[0].n_rows, 6);
    assert_eq!(block.x[0].n_cols, 12);
    assert_eq!(
        block.feature_headers[0],
        (0..12)
            .map(|i| (1000 + i * 5).to_string())
            .collect::<Vec<_>>()
    );
    for row in block.x[0].data.as_chunks::<12>().0 {
        assert_eq!(
            row,
            &[0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3]
        );
    }
    assert_eq!(block.y_headers, vec!["protein"]);
    assert_eq!(
        block.y.as_ref().unwrap().data,
        vec![12.5, 8.3, 15.1, 9.7, 11.2, 13.8]
    );
    assert_eq!(block.header_units, vec!["nm"]);
    assert!(data.identity.sample_id.is_none());
    assert!(data.folds.is_empty());
}

#[test]
fn native_inferred_ambiguous_delimiter_still_refuses() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("Xtest.csv");
    std::fs::write(&path, "id,y\n1,2\n3,4\n").unwrap();
    let plan = infer_path(path.to_str().unwrap(), &Default::default()).unwrap();
    assert!(plan.params["Xtest.csv"]["delimiter"]["value"].is_null());
    assert!(!plan.warnings.iter().any(|w| w.contains("has_header=false")));
    let error = assemble(plan.resolved_spec.as_ref().unwrap(), directory.path()).unwrap_err();
    assert!(error.message.contains("delimiter"), "{}", error.message);
}

#[test]
fn headerless_convention_inference_keeps_all_twenty_rows() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("Xtest-no-header.csv");
    let mut text = String::new();
    for row in 0..20 {
        text.push_str(&format!("0.{:07};0.2;0.1\n", 465041 + row * 10000));
    }
    std::fs::write(&path, text).unwrap();

    let choices = InferOptions {
        params: json!({"has_header": false}),
        ..Default::default()
    };
    let plan = infer_path(path.to_str().unwrap(), &choices).unwrap();
    assert_eq!(
        plan.params["Xtest-no-header.csv"]["has_header"]["value"],
        json!(false)
    );
    let spec = plan.resolved_spec.unwrap();
    assert_eq!(
        spec.to_value()["sources"][0]["params"]["has_header"],
        json!(false)
    );
    let assembled = assemble(&spec, directory.path()).unwrap();
    let block = &assembled.blocks["test"];
    assert_eq!(assembled.n_sources, 1);
    assert_eq!(block.source_ids, vec!["test_x"]);
    assert_eq!(block.n_samples, 20);
    assert_eq!(block.x[0].n_rows, 20);
    assert_eq!(block.x[0].n_cols, 3);
    assert_eq!(block.x[0].data.len(), 60);
    assert_eq!(block.x[0].data[0], 0.0465041);
    assert_eq!(block.x[0].data[57], 0.0655041);
    assert_eq!(block.header_units, vec!["index"]);
    assert!(assembled.identity.sample_id.is_none());
    assert!(block.y.is_none());
}

#[test]
fn a_file_of_class_labels_keeps_every_sample() {
    let load = |targets: String, declared: serde_json::Value| {
        let directory = tempfile::tempdir().unwrap();
        let spectra = "1000;1100\n1;2\n3;4\n5;6\n7;8\n";
        std::fs::write(directory.path().join("Xcal.csv"), spectra).unwrap();
        std::fs::write(directory.path().join("Ycal.csv"), targets).unwrap();
        let mut spec = json!({"params": {"delimiter": ";"}, "sources": [
            {"id": "x", "role": "features", "input": "Xcal.csv"},
            {"id": "y", "role": "targets", "input": "Ycal.csv"}]});
        if declared.is_null() {
            let options = InferOptions::default();
            let plan = infer_path(directory.path().to_str().unwrap(), &options).unwrap();
            spec = plan.resolved_spec.unwrap().to_value();
        } else {
            spec["sources"][1]["params"] = json!({"has_header": declared});
        }
        assemble(&DatasetSpec::from_value(&spec).unwrap(), directory.path())
    };
    let labels = "Tauro\nTauro\nRenzo\nTorino\n";
    for (targets, declared) in [
        (format!("CoffeeType\n{labels}"), json!(null)),
        (format!("class\n{labels}"), json!(null)),
        (labels.to_string(), json!(false)),
    ] {
        let assembled = load(targets, declared).unwrap();
        let block = &assembled.blocks["train"];
        assert_eq!(block.n_samples, 4);
        assert_eq!(block.y.as_ref().unwrap().data, [0., 0., 1., 2.]);
        let classes = &block.y_categorical[&block.y_headers[0]]["categories"];
        assert_eq!(classes, &json!(["Tauro", "Renzo", "Torino"]));
    }
    // Without a declaration the first label is read as a header: the files then
    // have different lengths and nothing is loaded.
    let error = load(labels.to_string(), json!(null)).unwrap_err();
    assert!(error.to_string().contains("3 rows"), "{error}");
}

/// The Python test of the same name has the same values.
#[test]
fn a_missing_reference_value_keeps_the_proposal() {
    let y = ["12.5", "8.25", "", "9.5", "11.5"];
    let directory = tempfile::tempdir().unwrap();
    let (mut table, mut spectra, mut references) = (
        String::from("protein;1100;1120;1140;1160\n"),
        String::from("1100;1120;1140;1160\n"),
        String::from("protein\n"),
    );
    for (i, y) in y.iter().enumerate() {
        let bands: Vec<String> = (0..4)
            .map(|j| (0.25 + ((i * 7 + j) % 5) as f64).to_string())
            .collect();
        table += &format!("{y};{}\n", bands.join(";"));
        spectra += &format!("{}\n", bands.join(";"));
        references += &format!("{y}\n");
    }
    let (single, folder) = (
        directory.path().join("data.csv"),
        directory.path().join("xy"),
    );
    std::fs::create_dir(&folder).unwrap();
    std::fs::write(&single, table).unwrap();
    std::fs::write(folder.join("Xcal.csv"), spectra).unwrap();
    std::fs::write(folder.join("Ycal.csv"), references).unwrap();
    for path in [single, folder] {
        let plan = infer_path(path.to_str().unwrap(), &Default::default()).unwrap();
        assert_eq!(plan.task_type.unwrap().value, "regression");
        // The four wavelengths of Xcal.csv are too few to be sure of its header.
        let other = |text: &&String| !text.contains("header_ambiguous");
        assert_eq!(plan.warnings.iter().find(other), None);
        let data = assemble(&plan.resolved_spec.unwrap(), directory.path()).unwrap();
        let loaded = &data.blocks["train"].y.as_ref().unwrap().data;
        assert_eq!(loaded.len(), 5);
        assert!(loaded[2].is_nan());
        assert_eq!((loaded[1], loaded[3]), (8.25, 9.5));
    }
}

/// The Python test of the same name reads the same cases.
#[test]
fn a_band_is_never_the_target() {
    let cases: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/column_role_cases.json"
    ))
    .unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data.csv");
    for case in cases.as_array().unwrap() {
        let names = [&case["before"], &case["bands"]];
        let names = names.iter().flat_map(|part| part.as_array().unwrap());
        let names: Vec<&str> = names.map(|name| name.as_str().unwrap()).collect();
        let mut text = names.join(";") + "\n";
        for i in 0..8 {
            let cells = names.iter().enumerate().map(|(j, name)| match *name {
                name if case["values"][name].is_array() => case["values"][name][i].to_string(),
                "" => i.to_string(),
                "sample_id" => format!("S{i}"),
                "variety" => ["oat", "rye"][i % 2].to_string(),
                _ => (0.25 + ((i * 7 + j) % 5) as f64).to_string(),
            });
            text += &(cells.collect::<Vec<_>>().join(";") + "\n");
        }
        std::fs::write(&path, &text).unwrap();
        let file = NamedBytes {
            name: "data.csv".into(),
            bytes: text.into_bytes(),
        };
        for plan in [
            infer_path(path.to_str().unwrap(), &Default::default()).unwrap(),
            infer_named_bytes(&[file], &Default::default()).unwrap(),
        ] {
            let guesses = plan.columns[0]["column_roles"].as_array().unwrap();
            for role in ["targets", "metadata"] {
                let columns = guesses.iter().filter(|guess| guess["role"] == role);
                let columns: Vec<&Value> = columns.map(|guess| &guess["col"]).collect();
                assert_eq!(json!(columns), case[role], "{}", case["name"]);
            }
            let expected = case["warning"].as_str();
            let warnings = plan.warnings.join("\n");
            assert_eq!(plan.warnings.len(), expected.iter().len(), "{warnings}");
            assert!(warnings.contains(expected.unwrap_or("")), "{warnings}");
            // The setting of the message can be loaded.
            if let Some((_, columns)) = warnings.split_once("columns of the source: ") {
                let columns: Value = serde_json::from_str(columns).unwrap();
                let mut spec = plan.resolved_spec.unwrap().to_value();
                spec["sources"][0]["columns"] = columns.clone();
                let spec = DatasetSpec::from_value(&spec).unwrap();
                let block = &assemble(&spec, directory.path()).unwrap().blocks["train"];
                assert_eq!(json!(block.y_headers), columns["targets"]);
            }
        }
    }
}
