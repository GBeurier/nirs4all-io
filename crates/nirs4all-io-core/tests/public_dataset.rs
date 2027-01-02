use nirs4all_io_core::public_dataset::{
    absent_samples, canonical_content_bytes, canonical_content_tree, copied_rows,
    dataset_content_bytes, declare_groups, dense_dataset_package, is_table, join_sources,
    matrix_dataset_package, multimodal_runtime_input, name_samples, normalize_dataset,
    normalize_masked_ragged_dataset, parent_of_rows, public_source_schema, row_numbers, row_parent,
    samples_without_target, u07_sources, unnamed_rows, validate_metadata,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
fn input() -> Value {
    json!({"schema":"nirs4all.dataset.v1","schema_version":1,"origin_ids":["a","b","c","d"],"fold_ids":["0","0","1","1"],"dataset":{"schema":"nirs4all.multimodal-dataset","schema_version":1,"name":"public","sample_ids":["a","b","c","d"],"source_alignment":"strict","sources":[{"name":"spectra","sample_ids":["d","c","b","a"],"representation_id":"signal_1d","axes":["sample","wavelength"],"feature_names":null,"axis_units":{"wavelength":"nm"},"axis_coordinates":{"wavelength":[900,1000]},"array":{"dtype":"float64","shape":[4,2],"values":[[7.0,8.0],[5.0,6.0],[3.0,4.0],[1.0,2.0]]}}],"y":{"dtype":"float64","shape":[4],"values":[1.0,2.0,3.0,4.0]},"groups":null,"partitions":{"dtype":"<U5","shape":[4],"values":["train","train","train","train"]}}})
}

fn masked_ragged_input() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v3-masked-ragged.json"
    ))
    .unwrap()
}

#[test]
fn v3_ragged_aligns_packed_validity_and_keeps_source_presence_separate() {
    let mut record = masked_ragged_input();
    let left = normalize_masked_ragged_dataset(&record).unwrap();
    let source = &left["dataset"]["sources"][0];
    assert_eq!(source["sample_ids"], json!(["a", "b", "c"]));
    assert_eq!(
        source["presence_mask"]["values"],
        json!([true, false, true])
    );
    assert_eq!(source["offsets"]["values"], json!([0, 1, 1, 3]));
    assert_eq!(
        source["time_coordinates"]["values"],
        json!([12.0, 0.25, 1.5])
    );
    assert_eq!(
        source["array"]["values"],
        json!([[0.0, 0.0], [3.5, 0.0], [0.0, 6.25]])
    );
    assert_eq!(
        source["value_validity"]["values"],
        json!([[true, false], [true, false], [false, true]])
    );
    assert_eq!(normalize_masked_ragged_dataset(&left).unwrap(), left);

    record["dataset"]["source_alignment"] = json!("strict");
    assert!(normalize_masked_ragged_dataset(&record)
        .unwrap_err()
        .contains("alignment mismatch"));
    let source = &mut record["dataset"]["sources"][0];
    source["sample_ids"] = json!(["c", "a", "b"]);
    source["presence_mask"] = json!({"dtype":"bool","shape":[3],"values":[true,true,false]});
    source["offsets"] = json!({"dtype":"int64","shape":[4],"values":[0,2,3,3]});
    let strict = normalize_masked_ragged_dataset(&record).unwrap();
    assert_eq!(strict["dataset"]["sources"], left["dataset"]["sources"]);
}

#[test]
fn v3_ragged_refuses_malformed_masks_and_legacy_projection() {
    let record = masked_ragged_input();
    assert!(normalize_dataset(&record)
        .unwrap_err()
        .contains("Unsupported public dataset schema"));
    assert!(dataset_content_bytes(&record).is_err());
    assert!(matrix_dataset_package(&record, "weather").is_err());
    let mut v2 = record.clone();
    v2["schema"] = json!("nirs4all.dataset.v2");
    v2["schema_version"] = json!(2);
    assert!(normalize_dataset(&v2)
        .unwrap_err()
        .contains("Invalid dataset fields"));
    assert!(normalize_masked_ragged_dataset(&v2)
        .unwrap_err()
        .contains("Unsupported public dataset schema"));

    // The name of a file in place of the dataset is refused, and not a panic.
    let mut text = record.clone();
    text["dataset"] = json!("wheat.csv");
    assert!(normalize_dataset(&text).is_err());

    let mut absent_mask = record.clone();
    absent_mask["dataset"]["sources"][0]
        .as_object_mut()
        .unwrap()
        .remove("value_validity");
    assert!(normalize_masked_ragged_dataset(&absent_mask)
        .unwrap_err()
        .contains("require value_validity"));
    for (field, invalid) in [
        ("shape", json!([3])),
        ("dtype", json!("uint8")),
        ("values", json!([[true, 0], [false, true], [true, false]])),
    ] {
        let mut malformed = record.clone();
        malformed["dataset"]["sources"][0]["value_validity"][field] = invalid;
        assert!(
            normalize_masked_ragged_dataset(&malformed).is_err(),
            "{field}"
        );
    }
    let mut observed_null = record.clone();
    observed_null["dataset"]["sources"][0]["value_validity"]["values"][0][1] = json!(true);
    assert!(normalize_masked_ragged_dataset(&observed_null).is_err());
    let mut invalid_placeholder = record;
    invalid_placeholder["dataset"]["sources"][0]["array"]["values"][0][1] = json!("NA");
    assert!(normalize_masked_ragged_dataset(&invalid_placeholder)
        .unwrap_err()
        .contains("finite numeric placeholder"));
}

#[test]
fn compiled_owner_vocabulary_is_the_actual_normalizer_domain() {
    use nirs4all_io_core::public_dataset::{
        CONTENT_IDENTITY_PROFILES, OWNER_ID, PUBLIC_RECORD_CONTENT_TYPES,
    };
    assert_eq!(OWNER_ID, "nirs4all-io");
    assert_eq!(
        CONTENT_IDENTITY_PROFILES,
        ["sha256.raw.v1", "nirs4all.io.dataset-content.v1"]
    );
    assert_eq!(
        PUBLIC_RECORD_CONTENT_TYPES,
        [("nirs4all.dataset.v1", 1), ("nirs4all.dataset.v2", 2)]
    );
    for (schema, version) in PUBLIC_RECORD_CONTENT_TYPES {
        let mut record = input();
        record["schema"] = json!(schema);
        record["schema_version"] = json!(version);
        assert!(normalize_dataset(&record).is_ok());
        for wrong in [
            json!(3 - version),
            json!(true),
            json!(f64::from(*version)),
            json!("1"),
        ] {
            record["schema_version"] = wrong;
            assert!(normalize_dataset(&record).is_err());
        }
    }
    let mut foreign = input();
    foreign["schema"] = json!("foreign.dataset.v1");
    assert!(normalize_dataset(&foreign).is_err());
}

#[test]
fn u07_numeric_text_checks_underflow_and_original_integer_exactness_only_in_numeric_column() {
    let original: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/runtime-u07-groups.json"
    ))
    .unwrap();
    for token in [
        "1e-400",
        "2e-324",
        "-2e-324",
        "9007199254740993",
        "340282366920938463463374607431768211456",
    ] {
        let mut record = original.clone();
        record["dataset"]["sources"][3]["array"]["values"][0][0] = json!(token);
        assert!(dataset_content_bytes(&record).is_err(), "whole: {token}");
        assert!(u07_sources(&record).is_err(), "projection: {token}");
    }
    for (token, number) in [
        ("0e5", 0.0_f64),
        ("0.000e-999", 0.0),
        ("-0.000e-999", -0.0),
        ("18014398509481984", 18_014_398_509_481_984.0),
        ("9007199254740992.0", 9_007_199_254_740_992.0),
    ] {
        let mut record = original.clone();
        record["dataset"]["sources"][3]["array"]["values"][0][0] = json!(token);
        record["dataset"]["sources"][3]["array"]["values"][0][1] = json!("1e-400");
        let projected = u07_sources(&record).unwrap();
        assert_eq!(projected["sources"]["metadata"]["rows"][0][1], "1e-400");
        let mut numeric = record.clone();
        // Object numeric values retain their separate public portable cap.
        // Compare whole bytes only when that control belongs to its domain.
        if number.abs() <= 9_007_199_254_740_991.0 {
            numeric["dataset"]["sources"][3]["array"]["values"][0][0] = json!(number);
            assert_eq!(
                dataset_content_bytes(&record).unwrap(),
                dataset_content_bytes(&numeric).unwrap()
            );
        } else {
            assert!(dataset_content_bytes(&record).is_ok(), "{token}");
        }
    }
}

#[test]
fn projection_content_hashes_the_same_declared_storage_values_that_supply_rows() {
    use nirs4all_io_core::public_dataset::projected_matrix_dataset;
    use sha2::{Digest, Sha256};
    let input: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/runtime-u07-groups.json"
    ))
    .unwrap();
    let ids = &input["dataset"]["sample_ids"];
    let n = (1_i64 << 54) + (1_i64 << 30) + 1;
    let run = |integer| {
        let projections: Vec<Value> = input["dataset"]["sources"].as_array().unwrap().iter().enumerate().map(|(i, source)| {
            json!({"source_id":source["name"],"sample_ids":ids,"array":{"dtype":if i == 0 {"float32"} else {"float64"},"shape":[2,1],"values":if i == 0 {json!([[integer],[integer]])} else {json!([[1.0],[1.0]])}},"feature_names":["encoded"],"presence_encoded":true})
        }).collect();
        let (output, provenance) = projected_matrix_dataset(&input, &projections).unwrap();
        let mut normalized = projections.clone();
        normalized[0]["array"]["values"] =
            json!([[f64::from(integer as f32)], [f64::from(integer as f32)]]);
        let (control, control_provenance) = projected_matrix_dataset(&input, &normalized).unwrap();
        assert_eq!(output, control);
        assert_eq!(provenance, control_provenance);
        for (i, projection) in normalized.iter().enumerate() {
            // Already-normalized producers keep the pre-existing tagged-tree framing.
            let expected = format!(
                "{:x}",
                Sha256::digest(canonical_content_bytes(projection).unwrap())
            );
            assert_eq!(
                provenance["source_projections"][i]["projection_content_fingerprint"],
                expected
            );
        }
        (output, provenance)
    };
    let (upper, upper_p) = run(n);
    let (lower, lower_p) = run(n - 1);
    // Literal pre-correction actual-owner delivered-dataset controls; the
    // projection digest above is checked against the already-normalized input.
    assert_eq!(
        format!(
            "{:x}",
            Sha256::digest(dataset_content_bytes(&upper).unwrap())
        ),
        "89169f1513038d67318a6c1215a702d3bc950ced97f2d7912e18d7ba1eb45212"
    );
    assert_eq!(
        format!(
            "{:x}",
            Sha256::digest(dataset_content_bytes(&lower).unwrap())
        ),
        "296d2452ca3c5d2fa6433605e3314dadbf2fba1dcd8e019b376e60a8ceb60f56"
    );
    assert_ne!(
        upper["dataset"]["sources"][0]["array"]["values"],
        lower["dataset"]["sources"][0]["array"]["values"]
    );
    assert_ne!(
        dataset_content_bytes(&upper).unwrap(),
        dataset_content_bytes(&lower).unwrap()
    );
    assert_ne!(
        upper_p["source_projections"][0]["projection_content_fingerprint"],
        lower_p["source_projections"][0]["projection_content_fingerprint"]
    );
}
#[test]
fn aligns_by_identity_and_preserves_folds_in_existing_package() {
    let normalized = normalize_dataset(&input()).unwrap();
    assert_eq!(
        normalized["dataset"]["sources"][0]["array"]["values"][0],
        json!([1.0, 2.0])
    );
    let package = dense_dataset_package(&input(), "spectra").unwrap();
    let assembled = package.to_assembled();
    assert_eq!(
        assembled.blocks["train"].x[0].data,
        vec![1., 2., 3., 4., 5., 6., 7., 8.]
    );
    assert_eq!(assembled.fold_provenance.len(), 2);
    assert_eq!(
        assembled.fold_provenance[0].validation_observation_ids,
        vec!["a", "b"]
    );
}
#[test]
fn origin_group_and_axis_failures_are_closed() {
    let mut value = input();
    value["origin_ids"][2] = json!("a");
    assert!(normalize_dataset(&value).unwrap_err().contains("origin"));
    let mut value = input();
    value["dataset"]["groups"] = json!({"dtype":"<U1","shape":[4],"values":["x","y","x","z"]});
    assert!(normalize_dataset(&value).unwrap_err().contains("group"));
    let mut value = input();
    value["dataset"]["sources"][0]["axes"] = json!(["sample", "feature"]);
    assert!(normalize_dataset(&value).is_err());
    let mut value = input();
    value["dataset"]["sources"][0]["axis_coordinates"]["wavelength"] = json!([900, 900]);
    let twice = normalize_dataset(&value).unwrap_err();
    assert!(twice.contains("at 900 on the axis `wavelength`"), "{twice}");
}
#[test]
fn a_group_with_test_rows_is_accepted_with_a_warning_and_keeps_its_training_fold() {
    let shared = |groups: [&str; 4]| {
        let mut value = input();
        value["dataset"]["partitions"]["values"] = json!(["train", "train", "train", "test"]);
        value["fold_ids"] = json!(["0", "0", "1", null]);
        value["dataset"]["groups"] = json!({"dtype":"<U1","shape":[4],"values":groups});
        value["dataset"]["sources"][0]["representation_id"] = json!("tabular_numeric");
        value["dataset"]["sources"][0]["axes"] = json!(["sample", "feature"]);
        value["dataset"]["sources"][0]["axis_units"] = json!({});
        value["dataset"]["sources"][0]["axis_coordinates"] = json!({});
        value
    };
    let package = dense_dataset_package(&shared(["x", "x", "y", "x"]), "spectra").unwrap();
    assert_eq!(package.warnings, ["1 group(s) are in both the training and the test partition. The folds keep each group together, but the test score measures new samples of known groups, not new groups."]);
    let renamed = dense_dataset_package(&shared(["x", "x", "y", "z"]), "spectra").unwrap();
    assert!(renamed.warnings.is_empty());
    // The test row is in no fold, and the folds are those of the renamed group.
    assert_eq!(package.folds, renamed.folds);
    assert_eq!(
        package.folds,
        [(vec![2], vec![0, 1]), (vec![0, 1], vec![2])]
    );

    // Folds that cut the group in the training data, and one sample on both sides, stay refused.
    let error = normalize_dataset(&shared(["x", "y", "x", "z"])).unwrap_err();
    assert!(error.contains("group"), "{error}");
    let mut origin = shared(["x", "x", "y", "x"]);
    origin["origin_ids"][3] = json!("a");
    assert!(normalize_dataset(&origin).unwrap_err().contains("origin"));
    let mut unit = shared(["x", "x", "y", "x"]);
    unit["dataset"]["independent_unit_ids"] = json!(["u", "v", "w", "u"]);
    unit["dataset"]["repetition_ids"] = json!(["1", "1", "1", "2"]);
    assert!(normalize_dataset(&unit).unwrap_err().contains("unit"));
}
#[test]
fn missing_rows_require_explicit_left_alignment() {
    let mut value = input();
    let source = &mut value["dataset"]["sources"][0];
    source["sample_ids"] = json!(["a"]);
    source["array"]["shape"][0] = json!(1);
    source["array"]["values"] = json!([[1., 2.]]);
    assert!(normalize_dataset(&value).is_err());
    value["dataset"]["source_alignment"] = json!("left");
    let normalized = normalize_dataset(&value).unwrap();
    assert_eq!(
        normalized["dataset"]["sources"][0]["presence_mask"]["values"],
        json!([true, false, false, false])
    );
    assert!(dense_dataset_package(&value, "spectra").is_err());
}

#[test]
fn unknown_units_are_equivalent_and_float32_values_follow_declared_storage() {
    let mut omitted = input();
    omitted["dataset"]["sources"][0]["axis_units"] = json!({});
    let mut explicit = omitted.clone();
    explicit["dataset"]["sources"][0]["axis_units"] = json!({"wavelength":null});
    assert_eq!(
        public_source_schema(&omitted, "spectra").unwrap(),
        public_source_schema(&explicit, "spectra").unwrap()
    );
    assert_ne!(
        public_source_schema(&input(), "spectra").unwrap(),
        public_source_schema(&omitted, "spectra").unwrap()
    );
    explicit["dataset"]["sources"][0]["array"]["dtype"] = json!("float32");
    explicit["dataset"]["sources"][0]["array"]["values"][0][0] = json!(1.234567891);
    let normalized = normalize_dataset(&explicit).unwrap();
    assert_eq!(
        normalized["dataset"]["sources"][0]["array"]["values"][3][0],
        json!(1.234567891_f64 as f32 as f64)
    );
}

#[test]
fn unsafe_integer_coordinates_fail_before_transport() {
    let mut value = input();
    value["dataset"]["sources"][0]["axis_coordinates"]["wavelength"] =
        json!([9_007_199_254_740_992_u64, 9_007_199_254_740_994_u64]);
    assert!(normalize_dataset(&value)
        .unwrap_err()
        .contains("exactly representable"));
}

#[test]
fn content_bytes_match_shared_unicode_and_numeric_golden() {
    use sha2::{Digest, Sha256};
    let golden: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-content-v1.json"
    ))
    .unwrap();
    let bytes = canonical_content_bytes(&golden["input"]).unwrap();
    let tree = canonical_content_tree(&golden["input"]).unwrap();
    assert_eq!(serde_json::to_vec(&tree).unwrap(), bytes);
    assert_eq!(
        String::from_utf8(bytes.clone()).unwrap(),
        golden["canonical_content_utf8"]
    );
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), golden["sha256"]);
    let reversed = golden["input"]
        .as_object()
        .unwrap()
        .iter()
        .rev()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<Value>();
    assert_eq!(canonical_content_bytes(&reversed).unwrap(), bytes);
    assert_ne!(
        canonical_content_bytes(&json!([1])).unwrap(),
        canonical_content_bytes(&json!(["1"])).unwrap()
    );
    assert_eq!(
        canonical_content_bytes(&json!([0, 1, 1000])).unwrap(),
        canonical_content_bytes(&json!([-0.0, 1.0, 1e3])).unwrap()
    );
}

#[test]
fn content_tree_and_bytes_preserve_binary64_boundaries_and_empty_containers() {
    let value = json!({
        "bounds": [i64::MIN, u64::MAX, 9_007_199_254_740_993_u64, f64::from_bits(1), f64::MIN],
        "": {"z": {}, "a": []}
    });
    let expected = json!([
        "object",
        [
            [
                "",
                ["object", [["a", ["array", []]], ["z", ["object", []]]]]
            ],
            [
                "bounds",
                [
                    "array",
                    [
                        ["number", "c3e0000000000000"],
                        ["number", "43f0000000000000"],
                        ["number", "4340000000000000"],
                        ["number", "0000000000000001"],
                        ["number", "ffefffffffffffff"]
                    ]
                ]
            ]
        ]
    ]);
    assert_eq!(canonical_content_tree(&value).unwrap(), expected);
    assert_eq!(
        canonical_content_bytes(&value).unwrap(),
        serde_json::to_vec(&expected).unwrap()
    );
}

#[test]
fn portable_validators_do_not_infer_from_invalid_declarations() {
    let mut value = input();
    value["dataset"]["source_alignment"] = Value::Null;
    assert!(normalize_dataset(&value).is_err());
    let mut value = input();
    value["dataset"]["repetition_ids"] = json!(["a", "b", "c", "d"]);
    assert!(normalize_dataset(&value).is_err());
    let mut value = input();
    let source = &mut value["dataset"]["sources"][0];
    source["representation_id"] = json!("tabular_numeric");
    source["axes"] = json!(["sample", "feature"]);
    source["axis_units"] = json!({});
    source["axis_coordinates"] = json!({"feature":[1,"category"]});
    assert!(normalize_dataset(&value).is_err());
    let mut value = input();
    value["dataset"]["sources"][0]["array"]["values"][0][0] = json!(9_007_199_254_740_992_u64);
    assert!(normalize_dataset(&value).is_ok()); // Declared float64, independent of JSON integer spelling.
}

#[test]
fn metadata_ascii_whitespace_includes_vertical_tab() {
    use nirs4all_io_core::public_dataset::metadata_number;
    assert_eq!(metadata_number(&json!("1e3")).unwrap(), 1000.);
    for invalid in [
        json!("0x10"),
        json!("1_000"),
        json!(""),
        json!("NaN"),
        json!(true),
    ] {
        assert!(metadata_number(&invalid).is_err());
    }
    let original: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/runtime-u07-groups.json"
    ))
    .unwrap();
    for whitespace in [" ", "\t", "\n", "\r", "\u{000b}", "\u{000c}"] {
        let mut variant = original.clone();
        variant["dataset"]["sources"][3]["array"]["values"][0][0] =
            json!(format!("{whitespace}20.5{whitespace}"));
        assert!(
            u07_sources(&variant).is_ok(),
            "ASCII whitespace {whitespace:?}"
        );
        assert_eq!(
            dataset_content_bytes(&variant).unwrap(),
            dataset_content_bytes(&original).unwrap()
        );
    }
}

#[test]
fn runtime_groups_preserve_string_ids_and_refuse_numeric_labels() {
    let original: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/runtime-u07-groups.json"
    ))
    .unwrap();
    let output = multimodal_runtime_input(&original).unwrap();
    use nirs4all_io_core::public_dataset::{replay_plan, tensor_descriptor};
    let raw = &original["dataset"];
    let descriptors: Vec<_> = raw["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|source| tensor_descriptor(source, false).unwrap())
        .collect();
    let plan=replay_plan(&json!({"source_ids":output["source_ids"],"descriptors":descriptors,"sample_ids":raw["sample_ids"],"name":raw["name"]})).unwrap();
    assert_eq!(plan["schema"]["sources"][0]["id"], "src0");
    assert_eq!(
        plan["plan"]["steps"][4]["metadata"]["inputs"],
        json!(["src:src0", "src:src1", "src:src2", "src:src3"])
    );
    assert_eq!(
        output["coordinator_relations"]["records"][0]["group_id"],
        json!("1.0")
    );
    assert_eq!(
        output["coordinator_relations"]["records"][1]["group_id"],
        json!("1")
    );
    for labels in [json!([1.0, 1.5]), json!([1, 2]), json!(["1", 2.0])] {
        let mut variant = original.clone();
        variant["dataset"]["groups"] = json!({"dtype":"object","shape":[2],"values":labels});
        assert_eq!(
            normalize_dataset(&variant).unwrap()["dataset"]["groups"]["values"],
            labels
        );
        assert!(multimodal_runtime_input(&variant)
            .unwrap_err()
            .contains("group IDs must be nonempty strings"));
    }
}

#[test]
fn matrix_targets_preserve_width_and_classification_is_explicit() {
    use nirs4all_io_core::public_dataset::matrix_dataset_package;
    let mut value = input();
    value["dataset"]["y"] =
        json!({"dtype":"float64","shape":[4,2],"values":[[1.,10.],[2.,20.],[3.,30.],[4.,40.]]});
    value["dataset"]["target_names"] = json!(["first", "second"]);
    let package = matrix_dataset_package(&value, "spectra")
        .unwrap()
        .to_assembled();
    assert_eq!(package.blocks["train"].y.as_ref().unwrap().n_cols, 2);
    assert_eq!(
        package.blocks["train"].y.as_ref().unwrap().data,
        vec![1., 10., 2., 20., 3., 30., 4., 40.]
    );
    assert!(dense_dataset_package(&value, "spectra").is_err());
    value["dataset"]["y"] = json!({"dtype":"int64","shape":[4],"values":[0,1,0,1]});
    value["dataset"]["target_names"] = json!(["class"]);
    value["dataset"]["task_type"] = json!("classification");
    assert_eq!(
        matrix_dataset_package(&value, "spectra")
            .unwrap()
            .to_assembled()
            .task_type,
        "classification"
    );
    assert!(dense_dataset_package(&value, "spectra").is_err());
    value["dataset"]["y"]["values"][0] = json!(16_777_217);
    assert!(matrix_dataset_package(&value, "spectra").is_ok());
    let options = nirs4all_io_core::materialize::NumericStorageOptions {
        targets: Some(nirs4all_io_core::materialize::NumericStorage::Float32),
        ..Default::default()
    };
    assert!(
        nirs4all_io_core::public_dataset::matrix_dataset_package_with_storage(
            &value, "spectra", &options
        )
        .unwrap_err()
        .contains("float32")
    );
}

#[test]
fn v2_ragged_and_masked_targets_match_python_js_golden() {
    use nirs4all_io_core::public_dataset::{masked_matrix_dataset_package, matrix_dataset_package};
    let value: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2-normalized.json"
    ))
    .unwrap();
    assert_eq!(normalize_dataset(&value).unwrap(), expected);
    assert_eq!(normalize_dataset(&expected).unwrap(), expected);
    assert!(matrix_dataset_package(&value, "matrix")
        .unwrap_err()
        .contains("observed"));
    let (package, projection) = masked_matrix_dataset_package(&value, "matrix").unwrap();
    assert_eq!(projection["sample_ids"], expected["dataset"]["sample_ids"]);
    assert_eq!(
        projection["target_mask"],
        expected["dataset"]["target_mask"]
    );
    assert_eq!(
        projection["mask_content_fingerprint"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    assert_eq!(
        package.to_assembled().blocks["train"]
            .y
            .as_ref()
            .unwrap()
            .data,
        vec![1., 0., 2., 4., 3., 6., 0., 8.]
    );
    let schema = public_source_schema(&value, "series").unwrap();
    assert_eq!(schema["shape"], json!([null, null, 2]));
    assert_eq!(schema["time_unit"], json!("s"));
    assert!(masked_matrix_dataset_package(&value, "series").is_err());
}

#[test]
fn v2_rejects_corrupt_offsets_times_observed_missing_and_v1_ragged() {
    let value: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
    for kind in ["offsets", "times", "target", "v1"] {
        let mut wrong = value.clone();
        match kind {
            "offsets" => wrong["dataset"]["sources"][1]["offsets"]["values"][2] = json!(4),
            "times" => wrong["dataset"]["sources"][1]["time_coordinates"]["values"][1] = json!(0),
            "target" => wrong["dataset"]["target_mask"]["values"][0][1] = json!(true),
            _ => {
                wrong["schema"] = json!("nirs4all.dataset.v1");
                wrong["schema_version"] = json!(1);
            }
        }
        assert!(normalize_dataset(&wrong).is_err(), "{kind}");
    }
}

#[test]
fn projected_native_features_join_by_identity_and_refuse_unencoded_presence() {
    use nirs4all_io_core::public_dataset::{
        masked_matrix_dataset_package, projected_matrix_dataset,
    };
    let value: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
    let mut projections = vec![
        json!({"source_id":"matrix","sample_ids":["d","c","b","a"],"array":{"dtype":"float64","shape":[4,1],"values":[[4.],[3.],[2.],[1.]]},"feature_names":["mean"],"presence_encoded":false}),
        json!({"source_id":"series","sample_ids":["a","b","c","d"],"array":{"dtype":"float64","shape":[4,2],"values":[[0.,0.],[0.,0.],[4.,1.],[0.,0.]]},"feature_names":["mean","present"],"presence_encoded":false}),
    ];
    assert!(projected_matrix_dataset(&value, &projections)
        .unwrap_err()
        .contains("presence"));
    projections[1]["presence_encoded"] = json!(true);
    let (record, provenance) = projected_matrix_dataset(&value, &projections).unwrap();
    assert_eq!(
        record["dataset"]["sources"][0]["array"]["values"],
        json!([[1., 0., 0.], [2., 0., 0.], [3., 4., 1.], [4., 0., 0.]])
    );
    assert_eq!(
        record["dataset"]["sources"][0]["feature_names"],
        json!(["matrix:mean", "series:mean", "series:present"])
    );
    assert_eq!(
        record["dataset"]["target_mask"],
        value["dataset"]["target_mask"]
    );
    assert_eq!(
        provenance["source_projections"][1]["source_schema"]["time_unit"],
        json!("s")
    );
    assert!(masked_matrix_dataset_package(&record, "native_features").is_ok());
    projections[0]["sample_ids"] = json!(["d", "c", "b", "foreign"]);
    assert!(projected_matrix_dataset(&value, &projections).is_err());
}

#[test]
fn metadata_columns_declare_the_groups_of_a_record() {
    let columns = |names: &[&str]| {
        names
            .iter()
            .map(|name| name.to_string())
            .collect::<Vec<_>>()
    };
    let mut record = input();
    record["dataset"]["metadata"] = json!({
        "plant": ["p1", "p1", "p2", "p2"], "year": [2024.0, 2025, 2024, 2024],
        "plot": ["1", "2", null, "3"]
    });
    let mut one = record.clone();
    declare_groups(&mut one, &columns(&["year"])).unwrap();
    let groups = json!({"dtype": "<U4", "shape": [4], "values": ["2024", "2025", "2024", "2024"]});
    assert_eq!(one["dataset"]["groups"], groups);
    let error = declare_groups(&mut one, &columns(&["plant"])).unwrap_err();
    assert!(error.contains("other groups"), "{error}");
    let mut two = record.clone();
    declare_groups(&mut two, &columns(&["plant", "year"])).unwrap();
    let group = &two["dataset"]["groups"]["values"];
    assert_eq!(group[0], r#"["p1","2024"]"#);
    assert_eq!(group[2], group[3]);
    normalize_dataset(&two).unwrap();
    // Nobody knows the group of a row without a value.
    let mut gap = record.clone();
    gap["dataset"]["partitions"]["values"] = json!(["train", "train", "train", "test"]);
    let told = declare_groups(&mut gap, &columns(&["plot"])).unwrap();
    assert!(
        told[0].starts_with("1 of 3 training rows have no label in 'plot'"),
        "{told:?}"
    );
    let labels = json!(["1", "2", "train rows without plot", "3"]);
    assert_eq!(gap["dataset"]["groups"]["values"], labels);
    // The same groups under other names stay as the record has them.
    record["dataset"]["groups"] =
        json!({"dtype": "<U1", "shape": [4], "values": ["a", "a", "b", "b"]});
    let before = record.clone();
    declare_groups(&mut record, &columns(&["plant"])).unwrap();
    assert_eq!(record, before);
    let error = declare_groups(&mut record, &columns(&["tree"])).unwrap_err();
    assert!(
        error.contains("no column `tree`; it has: `plant`, `"),
        "{error}"
    );
}

#[test]
fn a_column_with_another_value_in_each_row_names_the_samples() {
    let metadata = json!({
        "leaf": ["l1", "l1", "l2"], "scan": [1, 2.0, "x"], "empty": ["a", null, "b"],
        "partition": ["p", "q", "r"], "io.row": [1, 2, 3], "site": ["A", "B", "A"],
    });
    let named = |identity: &[&str]| {
        let mut metadata = metadata.as_object().unwrap().clone();
        let identity = identity.iter().map(|name| name.to_string());
        let (names, mut reserved) = name_samples(&mut metadata, &Vec::from_iter(identity), 3);
        reserved.sort();
        assert_eq!(reserved, ["io.row", "partition"]);
        validate_metadata(&json!(metadata), 3).unwrap();
        names
    };
    let scans = named(&["other", "leaf", "empty", "scan"]);
    assert_eq!(scans.unwrap(), ["1", "2", "x"]);
    assert_eq!(named(&["partition"]).unwrap(), ["p", "q", "r"]);
    assert_eq!(named(&["leaf"]), None);
    let mut columns = json!({"plant":["p","p","q"],"leaf":["a","b","c"],"fold_id":["0","1","0"]});
    let (names, reserved) = name_samples(
        columns.as_object_mut().unwrap(),
        &["plant".into(), "leaf".into()],
        3,
    );
    assert_eq!(names.unwrap(), ["a", "b", "c"]);
    assert_eq!(reserved, ["fold_id"]);
    assert!(columns.get("fold_id").is_none());
    let numbers = row_numbers(3);
    assert_eq!(numbers, ["s0", "s1", "s2"]);
}

/// Only the mark says that nobody named the rows. It stays in the record, and the content of the
/// dataset does not depend on it.
#[test]
fn the_mark_of_the_rows_without_a_name_stays_in_the_record() {
    let mut record = input();
    let names = |record: &Value| Vec::from_iter(unnamed_rows(record));
    assert!(names(&record).is_empty());
    let content = dataset_content_bytes(&record).unwrap();
    for (mark, expected) in [
        (json!(true), &["a", "b", "c", "d"][..]),
        (json!(["b", "d"]), &["b", "d"]),
    ] {
        record["numbered_rows"] = mark.clone();
        let read = normalize_dataset(&record).unwrap();
        assert_eq!(read["numbered_rows"], mark);
        assert_eq!(names(&read), expected);
        assert_eq!(names(&join_sources(&read, false).unwrap()), expected);
        assert_eq!(dataset_content_bytes(&record).unwrap(), content);
    }
    // Another row says that its sample is `a`, so a user gave this name.
    record["numbered_rows"] = json!(true);
    record["origin_ids"] = json!(["a", "a", "c", "d"]);
    assert_eq!(names(&record), ["b", "c", "d"]);
    // A copy has the number of the row that it copies.
    record["copy_of"] = json!([null, "a", null, null]);
    assert_eq!(names(&record), ["a", "b", "c", "d"]);
    let mut record = input();
    record["numbered_rows"] = json!(false);
    assert!(normalize_dataset(&record)
        .unwrap()
        .get("numbered_rows")
        .is_none());
    record["numbered_rows"] = json!(3);
    assert!(normalize_dataset(&record).is_err());
}

#[test]
fn declared_columns_are_checked_but_do_not_change_the_content() {
    let mut record = input();
    record["dataset"]["metadata"] =
        json!({"fruit":record["origin_ids"], "barcode":record["origin_ids"]});
    let content = dataset_content_bytes(&record).unwrap();
    for column in ["fruit", "barcode"] {
        record["declared_columns"] = json!({"repetition":column});
        assert_eq!(
            normalize_dataset(&record).unwrap()["declared_columns"]["repetition"],
            column
        );
        assert_eq!(dataset_content_bytes(&record).unwrap(), content);
    }
    for invalid in [
        json!({"groups":"absent"}),
        json!({"repetition":3}),
        json!({"typo":"fruit"}),
    ] {
        record["declared_columns"] = invalid;
        assert!(normalize_dataset(&record).is_err());
    }
}

/// The rows of a dataset are the same with other names, metadata and partitions, and others with other
/// targets. A part of it says which ones it has, whatever it changed of them.
#[test]
fn a_record_tells_which_rows_of_which_dataset_it_has() {
    let whole = input();
    let own = row_parent(&whole).unwrap();
    assert_eq!(own["rows"], json!([0, 1, 2, 3]));
    let mut same = whole.clone();
    same["dataset"]["name"] = json!("other");
    same["dataset"]["metadata"] = json!({"site": ["x", "y", "z", "x"]});
    assert_eq!(row_parent(&same).unwrap(), own);
    let mut other = whole.clone();
    other["dataset"]["y"]["values"][0] = json!(-7);
    assert_ne!(row_parent(&other).unwrap()["dataset"], own["dataset"]);

    let names = ["c", "a", "apart"].map(String::from);
    let parent = parent_of_rows(&whole, &names).unwrap();
    let rows = json!([2, 0, "apart"]);
    assert_eq!(parent, json!({"dataset": own["dataset"], "rows": rows}));
    // A part of this part has the places of the first dataset.
    let content = dataset_content_bytes(&other).unwrap();
    other["parent"] = json!({"dataset": "first", "rows": [5, 6, 7, 8]});
    assert_eq!(dataset_content_bytes(&other).unwrap(), content);
    assert_eq!(
        normalize_dataset(&other).unwrap()["parent"],
        other["parent"]
    );
    let part = parent_of_rows(&other, &names[..2]).unwrap();
    assert_eq!(part, json!({"dataset": "first", "rows": [7, 5]}));
    other["parent"] = json!({"rows": []});
    assert!(normalize_dataset(&other).is_err());
}

#[test]
fn sources_join_by_sample_into_one_matrix() {
    let mut record = input();
    record["schema"] = json!("nirs4all.dataset.v2");
    record["schema_version"] = json!(2);
    record["dataset"]["source_alignment"] = json!("left");
    let mut counts = record["dataset"]["sources"][0].clone();
    counts["name"] = json!("counts");
    counts["sample_ids"] = json!(["a", "b", "c", "d"]);
    counts["axis_coordinates"] = json!({});
    counts["axis_units"] = json!({});
    counts["array"] = json!({"dtype":"int64","shape":[4,2],"values":[[1,2],[3,4],[5,6],[7,8]]});
    record["dataset"]["sources"]
        .as_array_mut()
        .unwrap()
        .push(counts);
    let joined = join_sources(&normalize_dataset(&record).unwrap(), false).unwrap();
    let [source] = joined["dataset"]["sources"].as_array().unwrap().as_slice() else {
        panic!("one source")
    };
    assert_eq!(source["array"]["dtype"], "float64");
    assert_eq!(source["array"]["values"][1], json!([3.0, 4.0, 3.0, 4.0]));
    assert_eq!(source["feature_names"][2], "counts:x0");
    let counts = &mut record["dataset"]["sources"][1];
    counts["sample_ids"] = json!(["a", "b", "d"]);
    counts["array"] = json!({"dtype":"int64","shape":[3,2],"values":[[1,2],[3,4],[7,8]]});
    let record = normalize_dataset(&record).unwrap();
    let error = join_sources(&record, false).unwrap_err();
    assert!(
        error.contains(r#""counts" has no row for 1 sample(s): c"#),
        "{error}"
    );
    assert_eq!(absent_samples(&record["dataset"]["sources"][1]), ["c"]);
    // One more column for each source.
    let joined = join_sources(&record, true).unwrap();
    let source = &joined["dataset"]["sources"][0];
    let names = [
        "spectra:presence",
        "counts:x0",
        "counts:x1",
        "counts:presence",
    ];
    assert_eq!(source["feature_names"].as_array().unwrap()[2..], names);
    assert_eq!(
        source["array"]["values"][1],
        json!([3.0, 4.0, 1.0, 3.0, 4.0, 1.0])
    );
    assert_eq!(
        source["array"]["values"][2],
        json!([5.0, 6.0, 1.0, 0.0, 0.0, 0.0])
    );
}

#[test]
fn images_and_tables_join_as_rows_of_numbers() {
    let mut record = input();
    let raw = &mut record["dataset"];
    raw["sources"] = json!([
        {"name": "image", "sample_ids": ["a", "b", "c", "d"], "representation_id": "gray_image",
         "axes": ["sample", "height", "width"], "feature_names": null, "axis_units": {}, "axis_coordinates": {},
         "array": {"dtype": "float64", "shape": [4, 2, 2],
                   "values": [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]], [[9.0, 10.0], [11.0, 12.0]], [[0.0, 0.0], [0.0, 0.0]]]}},
        {"name": "site", "sample_ids": ["a", "b", "c", "d"], "representation_id": "tabular_mixed",
         "axes": ["sample", "column"], "feature_names": ["age", "soil"], "axis_units": {}, "axis_coordinates": {},
         "array": {"dtype": "object", "shape": [4, 2], "values": [[1.5, "clay"], [2, null], [3, "2"], [4, true]]}},
    ]);
    let record = normalize_dataset(&record).unwrap();
    let sources = record["dataset"]["sources"].as_array().unwrap();
    assert_eq!(
        sources.iter().map(is_table).collect::<Vec<_>>(),
        [false, true]
    );
    let joined = join_sources(&record, false).unwrap();
    let source = &joined["dataset"]["sources"][0];
    assert_eq!(
        source["array"]["values"],
        json!([
            [1.0, 2.0, 3.0, 4.0, 1.5, 0.0],
            [5.0, 6.0, 7.0, 8.0, 2.0, 0.0],
            [9.0, 10.0, 11.0, 12.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 4.0, 0.0]
        ])
    );
    // A word, a cell without a value and the text of a number are three things.
    let words = &joined["dataset"]["metadata"];
    assert_eq!(
        words["site:soil"],
        json!([r#""clay""#, "null", r#""2""#, "true"])
    );
    assert!(words.get("site:age").is_none());
}

#[test]
fn a_record_names_its_samples_without_a_target() {
    let mut raw = input()["dataset"].take();
    assert!(samples_without_target(&raw).is_empty());
    raw["target_mask"] =
        json!({"values": [[true, true], [true, false], [false, false], [true, true]]});
    assert_eq!(samples_without_target(&raw), ["b", "c"]);
    raw["target_mask"] = json!({"values": [true, false, true, true]});
    assert_eq!(samples_without_target(&raw), ["b"]);
}

#[test]
fn false_target_sentinel_is_normalized_before_float32_conversion() {
    use nirs4all_io_core::public_dataset::masked_matrix_dataset_package;
    let mut value: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
    value["dataset"]["y"]["dtype"] = json!("float32");
    value["dataset"]["y"]["values"][0][1] = json!(1e99);
    let (package, _) = masked_matrix_dataset_package(&value, "matrix").unwrap();
    assert_eq!(
        package.to_assembled().blocks["train"]
            .y
            .as_ref()
            .unwrap()
            .data[1],
        0.
    );
    value["dataset"]["target_mask"]["values"][0][1] = json!(true);
    assert!(masked_matrix_dataset_package(&value, "matrix").is_err());
}

#[test]
fn ragged_matrix_projection_is_refused_even_when_fully_present() {
    use nirs4all_io_core::public_dataset::{masked_matrix_dataset_package, matrix_dataset_package};
    let mut value: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
    value["dataset"]["sources"][1]["sample_ids"] = json!(["a", "b", "c", "d"]);
    value["dataset"]["sources"][1]["offsets"] =
        json!({"dtype":"int64","shape":[5],"values":[0,2,3,4,5]});
    value["dataset"]["sources"][1]["array"] =
        json!({"dtype":"float64","shape":[5,2],"values":[[1.,2.],[2.,3.],[3.,4.],[4.,5.],[5.,6.]]});
    value["dataset"]["sources"][1]["time_coordinates"] =
        json!({"dtype":"float64","shape":[5],"values":[0.,1.,0.,0.,0.]});
    value["dataset"]["sources"][1]["presence_mask"] =
        json!({"dtype":"bool","shape":[4],"values":[true,true,true,true]});
    assert!(normalize_dataset(&value).is_ok());
    assert!(matrix_dataset_package(&value, "series").is_err());
    assert!(masked_matrix_dataset_package(&value, "series").is_err());
    value["dataset"]["sources"][1]["offsets"]["values"] = json!([0, 0, 3, 4, 5]);
    assert!(normalize_dataset(&value)
        .unwrap_err()
        .contains("packed point"));
    value["dataset"]["sources"][1]["offsets"]["values"] = json!([0, 2, 3, 4, 5]);
    value["dataset"]["sources"][1]["time_coordinates"]["dtype"] = json!("object");
    assert!(normalize_dataset(&value).is_err());
}

#[test]
fn masked_classifier_columns_preserve_independent_labels_and_observation_masks() {
    use nirs4all_io_core::public_dataset::{masked_matrix_dataset_package, matrix_dataset_package};
    let mut value: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
    value["dataset"]["task_type"] = json!("classification");
    value["dataset"]["y"]["dtype"] = json!("int64");
    value["dataset"]["y"]["values"] = json!([[0, null], [1, 3], [0, 7], [1e99, 3]]);
    value["dataset"]["target_names"] = json!(["class_a", "class_b"]);
    let (package, mask) = masked_matrix_dataset_package(&value, "matrix").unwrap();
    assert_eq!(package.to_assembled().task_type, "classification");
    let assembled = package.to_assembled();
    assert_eq!(
        assembled.blocks["train"].y_headers,
        vec!["class_a", "class_b"]
    );
    assert_eq!(
        assembled.blocks["train"].y.as_ref().unwrap().data,
        vec![0., 0., 1., 3., 0., 7., 0., 3.]
    );
    assert_eq!(mask["target_names"], json!(["class_a", "class_b"]));
    assert_eq!(mask["target_mask"], value["dataset"]["target_mask"]);
    assert!(matrix_dataset_package(&value, "matrix").is_err());
    value["dataset"]["y"]["values"][1][1] = json!(16777217);
    assert!(masked_matrix_dataset_package(&value, "matrix").is_ok());
    let options = nirs4all_io_core::NumericStorageOptions {
        targets: Some(nirs4all_io_core::NumericStorage::Float32),
        ..Default::default()
    };
    assert!(
        nirs4all_io_core::public_dataset::masked_matrix_dataset_package_with_storage(
            &value, "matrix", &options
        )
        .unwrap_err()
        .contains("float32")
    );
    value["dataset"]["y"]["values"][1][1] = json!(3);
    value["dataset"]["target_names"] = json!(["class_a", "class_a"]);
    assert!(masked_matrix_dataset_package(&value, "matrix").is_err());
    value["dataset"]["target_names"] = json!(["class_a", "class_b"]);
    value["dataset"]["target_mask"]["values"][0][1] = json!(true);
    assert!(masked_matrix_dataset_package(&value, "matrix").is_err());
    value["dataset"]["target_mask"]["values"][0][1] = json!(false);
    value["dataset"]["y"]["values"] = json!([[0, 3], [1, 3], [0, 7], [1, 3]]);
    value["dataset"]["target_mask"]["values"] =
        json!([[true, true], [true, true], [true, true], [true, true]]);
    assert!(masked_matrix_dataset_package(&value, "matrix").is_ok());
    assert!(matrix_dataset_package(&value, "matrix").is_err());
    value["dataset"]["y"]["dtype"] = json!("float64");
    assert!(masked_matrix_dataset_package(&value, "matrix").is_err());
}

#[test]
fn text_classes_share_one_codebook_and_the_package_bytes_of_python() {
    use nirs4all_io_core::public_dataset::masked_matrix_dataset_package;
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-text-classes.json"
    ))
    .unwrap();
    let mut record = fixture["record"].clone();
    let (package, _) = masked_matrix_dataset_package(&record, "nir").unwrap();
    for (name, block) in package.to_assembled().blocks {
        assert_eq!(
            block.y_categorical["cereal"]["categories"],
            fixture["classes"]
        );
        let y = block.y.unwrap();
        let codes = y.data.iter().zip(&y.validity);
        let codes: Vec<_> = codes
            .map(|(code, seen)| seen.then_some(*code as i64))
            .collect();
        assert_eq!(json!(codes), fixture["codes"][&name]);
    }
    assert_eq!(package.manifest().root, fixture["manifest_root"]);
    let (identity, ..) = package.executed_projection(&["nir".into()]).unwrap();
    assert_eq!(
        identity.target_content_fingerprint,
        fixture["target_content_fingerprint"]
    );
    record["dataset"]["y"]["dtype"] = json!("object");
    record["dataset"]["y"]["values"][4] = Value::Null;
    let (package, _) = masked_matrix_dataset_package(&record, "nir").unwrap();
    assert_eq!(package.manifest().root, fixture["manifest_root"]);
}

#[test]
fn a_masked_text_label_is_not_read_in_a_v2_record() {
    let mut record: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
    record["dataset"]["task_type"] = json!("classification");
    record["dataset"]["y"] = json!({"dtype":"<U1","shape":[4,2],
        "values":[["a","a long text"],["b","x"],["a","y"],[null,"x"]]});
    let normalized = normalize_dataset(&record).unwrap();
    assert_eq!(
        normalized["dataset"]["y"]["values"],
        json!([["a", ""], ["b", "x"], ["a", "y"], ["", "x"]])
    );
}

#[test]
fn text_class_refusals_say_what_to_do() {
    let labels = "Class labels are text or int64. Write true/false as text, or as 0 and 1";
    let empty = "Row c has an empty class label. Set target_mask to false if the label is missing";
    let task = "Text targets need task_type: classification";
    for (dtype, values, task_type, message) in [
        (
            "bool",
            json!([true, false, true, false]),
            json!("classification"),
            labels,
        ),
        (
            "object",
            json!(["a", 1, "a", "b"]),
            json!("classification"),
            labels,
        ),
        (
            "<U1",
            json!(["a", "b", " ", "b"]),
            json!("classification"),
            empty,
        ),
        (
            "<U1",
            json!(["a", "b", "a", "b"]),
            json!("regression"),
            task,
        ),
        ("<U1", json!(["a", "b", "a", "b"]), Value::Null, task),
    ] {
        let mut record = input();
        record["dataset"]["y"] = json!({"dtype":dtype,"shape":[4],"values":values});
        record["dataset"]["task_type"] = task_type;
        assert_eq!(
            matrix_dataset_package(&record, "spectra").unwrap_err(),
            message
        );
    }
}

#[test]
fn large_declared_arrays_reach_values_mismatch_without_a_cell_count_cap() {
    let mut source = input();
    source["dataset"]["sources"][0]["array"]["shape"] = json!([10_000, 2048]);
    assert_eq!(
        normalize_dataset(&source).unwrap_err(),
        "Array shape differs from values"
    );

    let mut targets = input();
    targets["dataset"]["y"]["shape"] = json!([10_000, 2048]);
    assert_eq!(
        normalize_dataset(&targets).unwrap_err(),
        "Array shape differs from values"
    );
}

#[test]
fn public_array_dimensions_still_refuse_overflow_invalid_rank_and_invalid_dimensions() {
    for (shape, expected) in [
        (json!([usize::MAX, 2]), "Shape size overflows usize"),
        (json!([]), "Invalid tensor rank"),
        (json!([1, 1, 1, 1, 1, 1, 1, 1, 1]), "Invalid tensor rank"),
        (json!([-1, 2]), "Shape must contain nonnegative integers"),
        (json!([1.5, 2]), "Shape must contain nonnegative integers"),
    ] {
        let mut record = input();
        record["dataset"]["sources"][0]["array"]["shape"] = shape;
        assert_eq!(normalize_dataset(&record).unwrap_err(), expected);
    }
}

#[test]
fn metadata_columns_reach_the_package_and_do_not_change_other_records() {
    use sha2::{Digest, Sha256};
    let shared: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/dataset-metadata-v1.json"
    ))
    .unwrap();
    let digest = |record: &Value| {
        let bytes = dataset_content_bytes(record).unwrap();
        json!(format!("{:x}", Sha256::digest(bytes)))
    };
    let mut record = shared["record"].clone();
    assert_eq!(digest(&record), shared["content_sha256"]["without"]);
    record["dataset"]["metadata"] = shared["metadata"].clone();
    assert_eq!(digest(&record), shared["content_sha256"]["with"]);
    let normalized = normalize_dataset(&record).unwrap();
    assert_eq!(normalize_dataset(&normalized).unwrap(), normalized);

    let package = matrix_dataset_package(&record, "spectra").unwrap();
    let assembled = package.to_assembled();
    for (partition, columns) in shared["package_columns"].as_object().unwrap() {
        let frame = assembled.blocks[partition].metadata.as_ref().unwrap();
        let names: Vec<_> = frame.columns.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["io.sample_id", "origin_id", "batch", "site"]);
        for (name, cells) in columns.as_object().unwrap() {
            let column = frame.columns.iter().find(|c| &c.name == name).unwrap();
            let found = column.values.iter().map(|cell| match cell {
                nirs4all_io_core::materialize::Cell::Str(text) => json!(text),
                nirs4all_io_core::materialize::Cell::Na => Value::Null,
                other => panic!("{other:?} is no text"),
            });
            assert_eq!(&found.collect::<Value>(), cells, "{partition} {name}");
        }
    }
    // A partition without any value has the same columns as the others.
    let partitions = record["dataset"]["partitions"]["values"].as_array();
    let known = partitions.unwrap().iter();
    let known = known.map(|name| {
        if name == "train" {
            json!("a")
        } else {
            Value::Null
        }
    });
    record["dataset"]["metadata"] = json!({"site": known.collect::<Vec<_>>()});
    let package = matrix_dataset_package(&record, "spectra").unwrap();
    assert!(package.to_assembled().blocks.len() > 1);
    for block in package.to_assembled().blocks.values() {
        let site = block.metadata.as_ref().unwrap().columns.last().unwrap();
        assert!(!site.is_numeric_dtype());
    }
    for case in shared["refused"].as_array().unwrap() {
        record["dataset"]["metadata"] = case["metadata"].clone();
        let error = normalize_dataset(&record).unwrap_err();
        assert!(
            error.contains(case["message"].as_str().unwrap()),
            "{case}: {error}"
        );
    }
}

#[test]
fn metadata_columns_follow_replay_relations_and_projections() {
    let mut replay: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/runtime-u07-groups.json"
    ))
    .unwrap();
    let count = replay["dataset"]["sample_ids"].as_array().unwrap().len();
    let sites: Vec<_> = (0..count).map(|i| format!("site {i}")).collect();
    replay["dataset"]["metadata"] = json!({ "site": sites });
    let output = multimodal_runtime_input(&replay).unwrap();
    let records = output["coordinator_relations"]["records"]
        .as_array()
        .unwrap();
    for (record, site) in records.iter().zip(&sites) {
        assert_eq!(record["metadata"]["site"], json!(site));
    }
    let mut packed = masked_ragged_input();
    packed["dataset"]["metadata"] = json!({"site": ["n", null, "s"]});
    let normalized = normalize_masked_ragged_dataset(&packed).unwrap();
    assert_eq!(
        normalized["dataset"]["metadata"],
        packed["dataset"]["metadata"]
    );
}

#[test]
fn a_copy_trains_with_the_row_that_it_copies_and_is_in_no_fold() {
    let mut value = input();
    value["origin_ids"] = json!(["a", "b", "a", "d"]);
    value["fold_ids"] = json!(["0", "0", "0", "1"]);
    value["dataset"]["y"]["values"] = json!([1.0, 2.0, 1.0, 4.0]);
    let plain = normalize_dataset(&value).unwrap();
    value["copy_of"] = json!([null, null, null, null]);
    assert_eq!(normalize_dataset(&value).unwrap(), plain);
    value["copy_of"] = json!([null, null, "a", null]);
    let record = normalize_dataset(&value).unwrap();
    assert_eq!(copied_rows(&record), BTreeMap::from([("c", "a")]));
    assert_ne!(
        dataset_content_bytes(&value).unwrap(),
        dataset_content_bytes(&plain).unwrap()
    );
    let package = matrix_dataset_package(&value, "spectra").unwrap();
    assert_eq!(
        package.folds,
        [(vec![3], vec![0, 1]), (vec![0, 1], vec![3])]
    );
    let refused = |change: &dyn Fn(&mut Value)| {
        let mut other = value.clone();
        change(&mut other);
        normalize_dataset(&other).unwrap_err()
    };
    for (change, reason) in [
        (
            json!([null, null, "z", null]),
            "not a sample of the dataset",
        ),
        (json!([null, "c", "a", null]), "a copy too"),
        (json!([null, null, "b", null]), "another origin"),
        (json!([null, null, "a"]), "one sample ID or null"),
    ] {
        let error = refused(&|record| record["copy_of"] = change.clone());
        assert!(error.contains(reason), "{error}");
    }
    let error = refused(&|record| record["dataset"]["y"]["values"][2] = json!(9.0));
    assert!(error.contains("another target"), "{error}");
    let error = refused(&|record| record["fold_ids"][2] = Value::Null);
    assert!(error.contains("write the fold of the row"), "{error}");
    let error = refused(&|record| {
        record["fold_ids"] = json!([null, null, null, null]);
        for row in [0, 2] {
            record["dataset"]["partitions"]["values"][row] = json!("test");
        }
    });
    assert!(error.contains("can only train a model"), "{error}");
}

/// A missing cell stays missing in the record, in its identity, in the matrix of all sources
/// and in the package. It is never a zero.
#[test]
fn a_missing_cell_of_a_source_stays_missing() {
    let mut value = input();
    value["dataset"]["sources"][0]["array"]["values"][2][1] = Value::Null;
    let record = normalize_dataset(&value).unwrap();
    let rows = json!([[1.0, 2.0], [3.0, null], [5.0, 6.0], [7.0, 8.0]]);
    let cells = |record: &Value| record["dataset"]["sources"][0]["array"]["values"].clone();
    assert_eq!(cells(&record), rows);
    assert_eq!(cells(&join_sources(&value, false).unwrap()), rows);
    let mut zero = value.clone();
    zero["dataset"]["sources"][0]["array"]["values"][2][1] = json!(0.0);
    assert_ne!(
        dataset_content_bytes(&value).unwrap(),
        dataset_content_bytes(&zero).unwrap()
    );
    let package = matrix_dataset_package(&value, "spectra").unwrap();
    let x = &package.to_assembled().blocks["train"].x[0];
    let expected = [true, true, true, false, true, true, true, true];
    assert_eq!(x.validity, expected);
    // A target, a group and a source of whole numbers have no missing cell.
    let mut target = input();
    target["dataset"]["y"]["values"][0] = Value::Null;
    assert!(normalize_dataset(&target).is_err());
    value["dataset"]["sources"][0]["array"]["dtype"] = json!("int64");
    assert!(normalize_dataset(&value).is_err());
}

#[test]
fn host_rows_match_the_normalized_left_join_and_reject_split_specimens() {
    use nirs4all_io_core::public_dataset::cohort_layout;
    let mut layout = json!({"name":"samples","sample_ids":["a","b","c"],"source_alignment":"left",
        "sources":{"nir":["c","a"]},"independent_unit_ids":["plant","plant","other"],"repetition_ids":["1","2","1"]});
    let joined = cohort_layout(&layout).unwrap();
    assert_eq!(joined["rows"]["nir"], json!([1, null, 0]));
    assert_eq!(joined["partitions"], json!(["train", "train", "train"]));
    layout["partitions"] = json!(["train", "test", "train"]);
    assert!(cohort_layout(&layout).unwrap_err().contains("plant"));
}

#[test]
fn host_time_runs_forward_and_wavelength_can_run_backward() {
    use nirs4all_io_core::public_dataset::tensor_layout;
    let mut source = json!({"rows":1,"representation_id":"series_mv","array":{"dtype":"float64","shape":[1,2,1]},
        "axis_units":{},"axis_coordinates":{"time":[2,1]}});
    assert!(tensor_layout(&source).unwrap_err().contains("time"));
    source["representation_id"] = json!("signal_1d");
    source["array"]["shape"] = json!([1, 2]);
    source["axis_coordinates"] = json!({"wavelength":[902,901]});
    assert_eq!(
        tensor_layout(&source).unwrap(),
        json!(["sample", "wavelength"])
    );
}

#[test]
fn producer_identity_uses_observed_targets_and_preserves_partitions() {
    use nirs4all_io_core::public_dataset::{
        dataset_identity_facts, labelled_dataset_content_identity,
    };
    let mut record = json!({"schema":"nirs4all.dataset.v2","schema_version":2,"origin_ids":["s1","s2","s3"],"fold_ids":[null,null,null],
        "dataset":{"schema":"nirs4all.multimodal-dataset","schema_version":1,"name":"multimodal","sample_ids":["s1","s2","s3"],
        "sources":[{"name":"nir","sample_ids":["s1","s2","s3"],"representation_id":"signal_1d","axes":["sample","wavelength"],
        "feature_names":null,"axis_units":{"wavelength":"nm"},"axis_coordinates":{"wavelength":[900.,901.]},
        "array":{"dtype":"float64","shape":[3,2],"values":[[1.,2.],[3.,4.],[5.,6.]]}}],
        "target_names":["protein"],"task_type":"regression","target_mask":{"dtype":"bool","shape":[3],"values":[false,true,true]},
        "y":{"dtype":"float64","shape":[3],"values":[7.,8.,9.]},"groups":{"dtype":"<U2","shape":[3],"values":["g1","g2","g3"]},
        "partitions":{"dtype":"<U5","shape":[3],"values":["train","train","test"]}}});
    let masked = dataset_identity_facts(&record).unwrap();
    assert_eq!(masked["partition_counts"], json!({"test":1,"train":2}));
    assert_eq!(masked["n_features"], 2);
    assert_eq!(
        masked["dataset_fingerprint"],
        labelled_dataset_content_identity(&record).unwrap()["fingerprint"]
    );
    record["dataset"]["y"]["values"][0] = json!(123.);
    assert_eq!(dataset_identity_facts(&record).unwrap(), masked);
    record["dataset"]["target_mask"]["values"][0] = json!(true);
    let observed = dataset_identity_facts(&record).unwrap();
    assert_ne!(observed["target_fingerprint"], masked["target_fingerprint"]);
    assert_ne!(
        observed["dataset_fingerprint"],
        masked["dataset_fingerprint"]
    );
    assert_eq!(
        observed["sample_manifest_fingerprint"],
        masked["sample_manifest_fingerprint"]
    );
    let ragged: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
    assert!(dataset_identity_facts(&ragged).unwrap()["n_features"].is_null());
}

#[test]
fn array_projection_preserves_order_and_checks_class_precision() {
    use nirs4all_io_core::public_dataset::matrix_arrays;
    let mut record: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
    let raw = &mut record["dataset"];
    raw["task_type"] = json!("classification");
    raw["target_names"] = json!(["class_a", "class_b"]);
    raw["y"]["dtype"] = json!("int64");
    raw["y"]["values"] = json!([[0, null], [1, 3], [0, 7], [1e99, 3]]);
    let arrays = matrix_arrays(&record, "matrix", false, true).unwrap();
    assert_eq!(arrays["y"], json!([[0, 0], [1, 3], [0, 7], [0, 3]]));
    assert_eq!(arrays["target_names"], record["dataset"]["target_names"]);
    assert_eq!(
        arrays["target_mask"],
        record["dataset"]["target_mask"]["values"]
    );
    assert!(matrix_arrays(&record, "matrix", false, false).is_err());
    record["dataset"]["y"]["values"][1][1] = json!(16777217);
    assert!(matrix_arrays(&record, "matrix", false, true)
        .unwrap_err()
        .contains("float32"));
}

#[test]
fn public_storage_separates_missing_sources_from_rounded_integer_labels() {
    use nirs4all_io_core::public_dataset::check_storage;
    assert!(check_storage("source", 0., 0, true).is_ok());
    assert!(check_storage("source", 0., 1, false).is_err());
    assert!(check_storage("target", 0., 0, true).is_err());
    assert!(check_storage("target", 9_007_199_254_740_992., 0, false).is_err());
    assert!(check_storage("target", 9_007_199_254_740_991., 0, false).is_ok());
}

#[test]
fn packed_series_keep_time_order_within_each_boundary() {
    use nirs4all_io_core::public_dataset::{check_offsets, check_times};
    for offsets in [vec![], vec![1, 2], vec![0, 1], vec![0, 3, 2]] {
        assert!(check_offsets(&offsets, 2).is_err());
    }
    for times in [
        vec![0.],
        vec![0., 0.],
        vec![2., 1.],
        vec![0., f64::NAN],
        vec![0., f64::INFINITY],
    ] {
        assert!(check_times(&[0, 2], &times).is_err());
    }
    assert!(check_times(&[0, 1, 2], &[2., 1.]).is_ok());
}

#[test]
fn tensor_shape_and_axes_follow_the_representation() {
    use nirs4all_io_core::public_dataset::tensor_layout;
    let mut source =
        json!({"rows":2,"array":{"dtype":"float64"},"axis_units":{},"axis_coordinates":{}});
    for (name, shape) in [
        ("signal_1d", json!([2, 3, 1])),
        ("rgb_image", json!([2, 3, 3])),
        ("series_mv", json!([2, 3])),
        ("rgb_image", json!([2, 3, 3, 4])),
        ("signal_1d", json!([2, 0])),
    ] {
        source["representation_id"] = json!(name);
        source["array"]["shape"] = shape;
        assert!(tensor_layout(&source).is_err());
    }
    source["representation_id"] = json!("series_mv");
    source["array"]["shape"] = json!([2, 3, 2]);
    source["axes"] = json!(["sample", "channel", "time"]);
    assert!(tensor_layout(&source)
        .unwrap_err()
        .contains("requires axes"));
    source["axes"] = json!(["sample", "time", "variable"]);
    assert!(tensor_layout(&source).is_ok());
    for times in [
        json!([0, 0, 1]),
        json!([2, 1, 0]),
        json!([0, 2, 1]),
        json!(["0", "1", "2"]),
    ] {
        source["axis_coordinates"]["time"] = times;
        assert!(tensor_layout(&source).is_err());
    }
}

#[test]
fn partitions_bind_units_and_let_groups_cross_boundaries() {
    use nirs4all_io_core::public_dataset::cohort_layout;
    let base = json!({"name":"samples","sample_ids":["a","b"],"sources":{"nir":["a","b"]}});
    for parts in [["train", "test"], ["train", "predict"], ["test", "predict"]] {
        let mut layout = base.clone();
        layout["partitions"] = json!(parts);
        layout["groups"] = json!({"values":["plant","plant"]});
        assert_eq!(cohort_layout(&layout).unwrap()["partitions"], json!(parts));
        layout["independent_unit_ids"] = json!(["plant", "plant"]);
        layout["repetition_ids"] = json!(["1", "2"]);
        assert!(cohort_layout(&layout).unwrap_err().contains("'plant'"));
    }
    for wrong in [
        json!({"y":{"shape":[1]}}),
        json!({"partitions":["train"]}),
        json!({"partitions":["train","dev"]}),
        json!({"groups":{"values":["a"]}}),
        json!({"groups":{"values":["a",null]}}),
    ] {
        let mut layout = base.clone();
        layout
            .as_object_mut()
            .unwrap()
            .extend(wrong.as_object().unwrap().clone());
        assert!(cohort_layout(&layout).is_err());
    }
}

#[test]
fn two_targets_have_two_distinct_names() {
    use nirs4all_io_core::public_dataset::cohort_layout;
    let mut layout = json!({"name":"samples","sample_ids":["a","b","c","d"],"sources":{"nir":["a","b","c","d"]},"y":{"shape":[4,2]}});
    assert_eq!(
        cohort_layout(&layout).unwrap()["target_names"],
        json!(["y0", "y1"])
    );
    for names in [
        json!("protein"),
        json!([]),
        json!(["protein"]),
        json!(["protein", "protein"]),
        json!(["protein", ""]),
        json!(["protein", 1]),
    ] {
        layout["target_names"] = names;
        assert!(cohort_layout(&layout).unwrap_err().contains("target_names"));
    }
}

#[test]
fn tensor_source_repetition_ids_follow_its_scans() {
    use nirs4all_io_core::public_dataset::tensor_layout;
    let mut source = json!({"rows":2,"representation_id":"signal_1d","array":{"shape":[2,1],"dtype":"float64"},"axis_units":{},"axis_coordinates":{}});
    source["repetition_ids"] = json!(["1", "2"]);
    assert!(tensor_layout(&source).is_ok());
    for ids in [json!(["1"]), json!(["", "2"]), json!(["1", "a\x00"])] {
        source["repetition_ids"] = ids;
        assert!(tensor_layout(&source).is_err());
    }
}

#[test]
fn ragged_series_require_finite_points_only_when_present() {
    let check = |points: &[usize]| {
        nirs4all_io_core::public_dataset::ragged_channels(
            &[0, 2, 2, 3],
            &[json!(true), json!(false), json!(false)],
            1,
            &Value::Null,
            &Value::Null,
            points,
        )
    };
    assert!(check(&[2]).is_ok());
    assert!(check(&[1, 2]).unwrap_err().contains("finite"));
}

/// A sample without the table has no number in it, and the record keeps its identity.
#[test]
fn a_table_beside_images_and_series_can_lack_a_sample() {
    let mut value: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/runtime-u07-groups.json"
    ))
    .unwrap();
    let whole = dataset_content_bytes(&value).unwrap();
    let table = &mut value["dataset"]["sources"][3];
    assert_eq!(table["name"], "metadata");
    table["array"]["values"][1] = json!([null, null]);
    table["presence_mask"]["values"][1] = json!(false);
    assert_ne!(dataset_content_bytes(&value).unwrap(), whole);
}

#[test]
fn cube_and_marker_sources_keep_their_own_axis_contracts() {
    use nirs4all_io_core::public_dataset::{tensor_descriptor, tensor_layout};
    let mut cube = json!({
        "name":"leaf","representation_id":"cube_hwb","rows":2,
        "array":{"shape":[2,1,2,3],"dtype":"float32"},
        "axis_units":{"band":"nm"},"axis_coordinates":{"band":[980,910,870]}
    });
    assert_eq!(
        tensor_layout(&cube).unwrap(),
        json!(["sample", "height", "width", "band"])
    );
    let descriptor = tensor_descriptor(&cube, false).unwrap();
    assert_eq!(
        descriptor["native_representation"]["axes"][3]["kind"],
        "wavelength"
    );
    cube["axis_coordinates"]["band"] = json!([980, 870, 910]);
    assert!(tensor_layout(&cube).is_err());
    for (name, dtype) in [("variant_matrix", "int8"), ("dosage_matrix", "float32")] {
        let mut source = json!({
            "name":"markers","representation_id":name,"rows":2,
            "array":{"shape":[2,2],"dtype":dtype},
            "axis_units":{},"axis_coordinates":{"variant":["m1","m2"]}
        });
        assert_eq!(
            tensor_layout(&source).unwrap(),
            json!(["sample", "variant"])
        );
        assert_eq!(
            tensor_descriptor(&source, false).unwrap()["type_id"],
            "genotype_matrix"
        );
        source["axis_coordinates"]["variant"] = json!(["m1", "m1"]);
        assert!(tensor_layout(&source).is_err());
    }
}
