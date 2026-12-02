// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

use std::collections::BTreeMap;

use nirs4all_formats::{AxisKind, Provenance, SourceFile, SpectralAxis};
use nirs4all_io::materialize::{
    HyperspectralCubeDType, HyperspectralCubeRegion, HyperspectralProfile,
};
use nirs4all_io::multimodal_import::{
    load_file_manifest, load_file_manifest_with_hyperspectral_decoder,
};
use nirs4all_io_core::materialize::loaders::TabularReadLimits;
use nirs4all_io_core::multimodal_import::file_manifest::{
    BoundHyperspectral, FileManifest, FilePayload, HyperspectralDeclaration,
};
use nirs4all_io_core::SpecError;
use serde_json::json;

const MANIFEST: &str = r#"{
  "schema":"nirs4all.multimodal-import.v2","name":"custom cubes",
  "metadata":{"file":"cohort.csv","sampleId":"id"},
  "sources":[{"kind":"hyperspectral","id":"cube","format":"reference-cube",
    "regions":[{"sampleId":"001","files":{"container":"one.cube"}},
               {"sampleId":"002","files":{"container":"two.cube"},
                "window":{"rowStart":0,"rowEnd":1,"colStart":0,"colEnd":1}}]}]
}"#;

#[test]
fn a_whole_scene_format_can_be_bound_by_a_host_decoder_without_io_changes() {
    let manifest = FileManifest::from_json(MANIFEST).unwrap();
    let files = BTreeMap::from([
        ("cohort.csv".to_owned(), b"id\n002\n001\n".to_vec()),
        ("one.cube".to_owned(), vec![17]),
        ("two.cube".to_owned(), vec![52]),
    ]);
    let limits = TabularReadLimits::new(2048, 1024, 100, 100, 1024);
    let error = load_file_manifest(&manifest, &files, limits, 1024).unwrap_err();
    assert!(error
        .message
        .contains("unsupported native format 'reference-cube'"));

    let decode = |decl: &HyperspectralDeclaration, remaining: usize| -> Result<_, SpecError> {
        assert_eq!(decl.format, "reference-cube");
        assert_eq!(decl.regions[0].sample_id, "002");
        assert!(decl.regions[1].window.is_none());
        assert!(remaining >= 4);
        let mut file_sha256 = BTreeMap::new();
        let regions = decl
            .regions
            .iter()
            .map(|binding| {
                let path = &binding.files["container"];
                let values = &files[path];
                let file = SourceFile::from_bytes(path, values, "container");
                file_sha256.insert(path.clone(), file.sha256.clone());
                HyperspectralCubeRegion {
                    shape: [1, 1, 1],
                    origin: [0, 0],
                    dtype: HyperspectralCubeDType::U8,
                    values: values.clone(),
                    validity: vec![1],
                    rows: SpectralAxis::new(vec![100.0], "m", AxisKind::Index).unwrap(),
                    columns: SpectralAxis::new(vec![20.0], "m", AxisKind::Index).unwrap(),
                    bands: SpectralAxis::new(vec![700.0], "nm", AxisKind::Wavelength).unwrap(),
                    metadata: BTreeMap::new(),
                    profile: HyperspectralProfile::default(),
                    provenance: Provenance {
                        format: decl.format.clone(),
                        reader: "reference-test".into(),
                        reader_version: "1".into(),
                        sources: vec![file],
                        parsed_at_utc: None,
                        record_schema_version: "1".into(),
                        warnings: vec![],
                    },
                }
            })
            .collect();
        Ok(BoundHyperspectral {
            regions,
            decoded_bytes: 4,
            file_sha256,
        })
    };
    let dataset =
        load_file_manifest_with_hyperspectral_decoder(&manifest, &files, limits, 1024, decode)
            .unwrap();

    assert_eq!(dataset.cohort.sample_ids, ["002", "001"]);
    assert_eq!(dataset.sources[0].presence, [true, true]);
    assert_eq!(dataset.file_sha256.len(), 3);
    let FilePayload::Hyperspectral { regions } = &dataset.sources[0].payload else {
        panic!("expected a hyperspectral payload");
    };
    assert_eq!(regions[0].values, [52]);
    assert_eq!(regions[1].values, [17]);
    assert_eq!(regions[0].rows.values, [100.0]);
    assert_eq!(
        serde_json::to_value(&regions[0].profile).unwrap(),
        json!({"calibration":null,"dataIgnoreValue":null})
    );

    let error = load_file_manifest_with_hyperspectral_decoder(
        &manifest,
        &files,
        limits,
        1024,
        |decl, remaining| {
            let mut bound = decode(decl, remaining)?;
            bound.decoded_bytes -= 1;
            Ok(bound)
        },
    )
    .unwrap_err();
    assert!(error
        .message
        .contains("reported 3 decoded bytes for 4 voxel buffer bytes"));

    let error = load_file_manifest_with_hyperspectral_decoder(
        &manifest,
        &files,
        limits,
        1024,
        |decl, remaining| {
            let mut bound = decode(decl, remaining)?;
            bound.regions[0].validity[0] = 0;
            Ok(bound)
        },
    )
    .unwrap_err();
    assert!(error.message.contains("zero masked storage"));

    let error = load_file_manifest_with_hyperspectral_decoder(
        &manifest,
        &files,
        limits,
        1024,
        |decl, remaining| {
            let mut bound = decode(decl, remaining)?;
            bound.regions[0].bands.values[0] = f64::NAN;
            Ok(bound)
        },
    )
    .unwrap_err();
    assert!(error.message.contains("sample '002'"));
}

#[test]
fn native_extension_uses_the_owner_decoder_for_the_reserved_envi_id() {
    let manifest = FileManifest::from_json(
        r#"{
          "schema":"nirs4all.multimodal-import.v2","name":"reserved format",
          "metadata":{"file":"cohort.csv","sampleId":"id"},
          "sources":[{"kind":"hyperspectral","id":"cube","format":"envi-standard-cube",
            "regions":[{"sampleId":"001","files":{"header":"scene.hdr","binary":"scene.dat"}}]}]
        }"#,
    )
    .unwrap();
    let files = BTreeMap::from([("cohort.csv".into(), b"id\n001\n".to_vec())]);
    let limits = TabularReadLimits::new(2048, 1024, 100, 100, 1024);
    let error =
        load_file_manifest_with_hyperspectral_decoder(&manifest, &files, limits, 1024, |_, _| {
            panic!("the extension must not override the built-in ENVI decoder");
        })
        .unwrap_err();
    assert!(error
        .message
        .contains("ENVI requires an explicit pixel window"));
}
