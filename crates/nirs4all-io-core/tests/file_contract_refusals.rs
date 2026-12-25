// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::collections::BTreeMap;

use nirs4all_io_core::materialize::loaders::TabularReadLimits;
use nirs4all_io_core::multimodal_import::file_manifest::{
    assemble_file_manifest, FileDataset, FileManifest, FileSourceDeclaration,
    HyperspectralDeclaration,
};
use nirs4all_io_core::SpecError;
use serde_json::Value;

const DECLARATION: &str = r#"{
    "schema":"nirs4all.multimodal-import.v2","name":"reference",
    "metadata":{"file":"cohort.csv","sampleId":"id",
                "targets":[{"column":"y","allowMissing":true}]},
    "sources":[
        {"kind":"typed_csv","id":"context","file":"meta.csv","sampleId":"id",
         "allowMissing":true,"columns":[{"name":"measure","dtype":"float64"}]},
        {"kind":"ragged_csv","id":"weather","file":"weather.csv","sampleId":"id",
         "time":"time","timeUnit":"s","allowMissing":true,"channels":[{"name":"rain"}]}
    ]
}"#;

fn assemble(cohort: &str, table: &str, weather: &str) -> Result<FileDataset<Value>, SpecError> {
    let source = FileManifest::from_json(DECLARATION)?;
    let input = [
        ("cohort.csv", cohort),
        ("meta.csv", table),
        ("weather.csv", weather),
    ]
    .into_iter()
    .map(|(name, bytes)| (name.to_owned(), bytes.as_bytes().to_vec()))
    .collect();
    assemble_file_manifest(
        &source,
        &input,
        &BTreeMap::new(),
        TabularReadLimits::new(65536, 65536, 65536, 65536, 8192),
        65536,
        |_, _| unreachable!("this file manifest has no hyperspectral source"),
    )
}

#[test]
fn observed_nonfinite_values_are_refused_before_any_null_conversion() {
    for invalid in ["inf", "-inf", "1e999"] {
        let cases = [
            (
                format!("id,y\n001,{invalid}\n"),
                "id,measure\n001,7\n".into(),
                "id,time,rain\n001,0,1\n".into(),
            ),
            (
                "id,y\n001,1\n".into(),
                format!("id,measure\n001,{invalid}\n"),
                "id,time,rain\n001,0,1\n".into(),
            ),
            (
                "id,y\n001,1\n".into(),
                "id,measure\n001,7\n".into(),
                format!("id,time,rain\n001,0,{invalid}\n"),
            ),
            (
                "id,y\n001,1\n".into(),
                "id,measure\n001,7\n".into(),
                format!("id,time,rain\n001,{invalid},3\n"),
            ),
        ];
        for (cohort, table, weather) in cases {
            assert!(assemble(&cohort, &table, &weather).is_err(), "{invalid}");
        }
    }

    let missing = assemble(
        "id,y\n001,nan\n",
        "id,measure\n001,7\n",
        "id,time,rain\n001,0,nan\n",
    )
    .unwrap();
    assert_eq!(missing.cohort.targets[0].validity, [false]);
    assert!(assemble(
        "id,y\n001,1\n",
        "id,measure\n001,nan\n",
        "id,time,rain\n001,0,3\n"
    )
    .is_err());
    assert!(assemble(
        "id,y\n001,1\n",
        "id,measure\n001,7\n",
        "id,time,rain\n001,nan,3\n"
    )
    .is_err());
}

#[test]
fn sparse_table_rejects_unknown_and_duplicate_ids_and_keeps_canonical_order() {
    let cohort = "id,y\nB,1\nA,2\nC,3\n";
    let weather = "id,time,rain\nA,0,7\n";
    let dataset = assemble(cohort, "id,measure\nA,8\nB,9\n", weather).unwrap();
    assert_eq!(dataset.cohort.sample_ids, ["B", "A", "C"]);
    assert_eq!(dataset.sources[0].presence, [true, true, false]);
    let raw = serde_json::to_value(dataset).unwrap();
    assert_eq!(
        raw["sources"][0]["payload"]["columns"][0]["values"],
        serde_json::json!([9.0, 8.0, null]),
    );
    for table in [
        "id,measure\nA,8\nD,9\n",
        "id,measure\nA ,8\n",
        "id,measure\nA,8\nA,9\n",
        "id,measure\n,8\n",
    ] {
        assert!(assemble(cohort, table, weather).is_err(), "{table:?}");
    }
}

#[test]
fn an_envi_binding_cannot_pair_different_source_directories() {
    let manifest = r#"{
        "schema":"nirs4all.multimodal-import.v2","name":"mixed",
        "metadata":{"file":"cohort.csv","sampleId":"id"},
        "sources":[{"kind":"hyperspectral","id":"camera","format":"envi-standard-cube",
            "regions":[{"sampleId":"001","files":{"header":"a/raw.hdr","binary":"b/raw.dat"},
                        "window":{"rowStart":1,"rowEnd":2,"colStart":1,"colEnd":2}}]}]
    }"#;
    let manifest = FileManifest::from_json(manifest).unwrap();
    let FileSourceDeclaration::Hyperspectral {
        id,
        format,
        regions,
        ..
    } = &manifest.sources[0]
    else {
        panic!("expected a hyperspectral declaration");
    };
    let binding = HyperspectralDeclaration {
        id: id.clone(),
        format: format.clone(),
        regions: regions.clone(),
    };
    let error = binding.to_envi_recipe().unwrap_err();
    assert!(error.message.contains("same folder"), "{error}");
}

#[test]
fn hyperspectral_manifest_rejects_unknown_fields_at_each_declared_level() {
    let manifest = r#"{
        "schema":"nirs4all.multimodal-import.v2","name":"mixed",
        "metadata":{"file":"cohort.csv","sampleId":"id"},
        "sources":[{"kind":"hyperspectral","id":"camera","format":"reference",
            "regions":[{"sampleId":"001","files":{"container":"raw.cube"}}]}]
    }"#;
    let accepted = FileManifest::from_json(manifest).unwrap();
    assert!(accepted.canonical_json().unwrap().contains("reference"));
    for (field, replacement) in [
        ("\"kind\":", "\"unknown\":0,\"kind\":"),
        ("\"sampleId\":\"001\"", "\"unknown\":0,\"sampleId\":\"001\""),
    ] {
        assert!(FileManifest::from_json(&manifest.replace(field, replacement)).is_err());
    }
}

#[test]
fn a_group_can_have_test_rows_but_no_fold_origin_or_unit_can_be_cut() {
    let assemble = |role: &str, rows: &str| {
        let mut manifest: Value = serde_json::from_str(DECLARATION).unwrap();
        manifest["metadata"]["partition"] = "set".into();
        manifest["metadata"]["fold"] = "fold".into();
        manifest["metadata"][role] = "label".into();
        manifest["sources"].as_array_mut().unwrap().truncate(1);
        let cohort = format!("id,y,set,fold,label\n{rows}");
        let files = [
            ("cohort.csv", cohort.as_str()),
            ("meta.csv", "id,measure\nA,1\n"),
        ]
        .map(|(name, text)| (name.to_owned(), text.as_bytes().to_vec()));
        assemble_file_manifest(
            &FileManifest::from_json(&manifest.to_string()).unwrap(),
            &BTreeMap::from(files),
            &BTreeMap::new(),
            TabularReadLimits::new(65536, 65536, 65536, 65536, 8192),
            65536,
            |_, _| -> Result<_, SpecError> { unreachable!("no hyperspectral source") },
        )
        .map(|dataset: FileDataset<Value>| dataset.cohort)
    };
    let shared = "A,1,train,0,x\nB,2,train,1,y\nC,3,test,,x\nD,4,predict,,y\n";
    let cohort = assemble("group", shared).unwrap();
    assert_eq!(cohort.warnings.len(), 1);
    assert!(cohort.warnings[0].starts_with("1 group(s) are in both"));
    let separate = shared.replace("C,3,test,,x", "C,3,test,,z");
    assert!(assemble("group", &separate).unwrap().warnings.is_empty());
    assert!(assemble("group", "A,1,train,0,x\nB,2,train,1,x\n").is_err());
    for role in ["origin", "independentUnit"] {
        assert!(assemble(role, shared).is_err(), "{role}");
    }
}
