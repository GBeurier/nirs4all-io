// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#![cfg(feature = "native-materialize")]

use std::collections::BTreeMap;
use std::path::Path;

use dag_ml_data::{
    CoordinatorDataMaterializationRequest, DataView, MixedColumnValues, NdTensorDType, SampleId,
    SourceId,
};
use dag_ml_data_provider::DagMlDataProvider;
use nirs4all_io::materialize::LoadLimits;
use nirs4all_io::multimodal_import::{load_file_manifest, load_file_manifest_with_ranges};
use nirs4all_io_core::materialize::loaders::TabularReadLimits;
use nirs4all_io_core::multimodal_import::file_manifest::{FileManifest, FilePayload};
use nirs4all_io_core::SpecError;
use nirs4all_io_dagml::SourceProvider;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const DECLARATION: &str = include_str!("fixtures/file-manifest-v2/manifest.json");
const LIMITS: TabularReadLimits = TabularReadLimits::new(2048, 1024, 100, 100, 16384);

fn original_files() -> BTreeMap<String, Vec<u8>> {
    let files: [(&str, &[u8]); 14] = [
        (
            "cohort/metadata.csv",
            include_bytes!("fixtures/file-manifest-v2/metadata.csv"),
        ),
        (
            "measures/typed.csv",
            include_bytes!("fixtures/file-manifest-v2/typed.csv"),
        ),
        (
            "measures/irregular.csv",
            include_bytes!("fixtures/file-manifest-v2/irregular.csv"),
        ),
        (
            "measures/spectra.csv",
            include_bytes!("fixtures/file-manifest-v2/spectra.csv"),
        ),
        (
            "lab/scene_a.hdr",
            include_bytes!("fixtures/cube_region/scene_a.hdr"),
        ),
        (
            "lab/scene_a.dat",
            include_bytes!("fixtures/cube_region/scene_a.dat"),
        ),
        (
            "lab/scene_b.hdr",
            include_bytes!("fixtures/cube_region/scene_b.hdr"),
        ),
        (
            "lab/scene_b.dat",
            include_bytes!("fixtures/cube_region/scene_b.dat"),
        ),
        ("a.png", include_bytes!("fixtures/imported_source/a.png")),
        ("b.png", include_bytes!("fixtures/imported_source/b.png")),
        ("c.png", include_bytes!("fixtures/imported_source/c.png")),
        (
            "images.csv",
            include_bytes!("fixtures/imported_source/images.csv"),
        ),
        (
            "markers.vcf",
            include_bytes!("fixtures/imported_source/markers.vcf"),
        ),
        (
            "weather.csv",
            include_bytes!("fixtures/imported_source/weather.csv"),
        ),
    ];
    files
        .into_iter()
        .map(|(name, bytes)| (name.to_owned(), bytes.to_vec()))
        .collect()
}

fn bind_again(root: &Path, originals: &BTreeMap<String, Vec<u8>>) -> BTreeMap<String, Vec<u8>> {
    for (name, bytes) in originals {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
    originals
        .keys()
        .map(|name| (name.clone(), std::fs::read(root.join(name)).unwrap()))
        .collect()
}

#[test]
fn hyperspectral_projection_depends_on_cube_coordinates_and_profile() {
    let declared = FileManifest::from_json(DECLARATION).unwrap();
    let mut dataset = load_file_manifest(&declared, &original_files(), LIMITS, 65_536).unwrap();
    let source = SourceId::new("cube").unwrap();
    let expected = SourceProvider::from_file_dataset(&dataset, &source).unwrap();
    let FilePayload::Hyperspectral { regions } = &mut dataset.sources[2].payload else {
        panic!("fixture requires a hyperspectral source");
    };
    for region in regions {
        // Simulate a reader with its own single-file layout and no ENVI metadata.
        let payload = region.provenance.sources.pop().unwrap();
        region.provenance.sources.clear();
        region.provenance.sources.push(payload);
        region.provenance.sources[0].role = "container".into();
        region.provenance.format = "fixture-hyperspectral".into();
        region.metadata.clear();
    }
    let projected = SourceProvider::from_file_dataset(&dataset, &source).unwrap();
    let expected_schema = &expected.envelope().metadata["io.dataset_schema"];
    let projected_schema = &projected.envelope().metadata["io.dataset_schema"];
    assert_eq!(projected_schema, expected_schema);
    let descriptor = &projected_schema["sources"][0]["schema"];
    assert_eq!(descriptor["io.hyperspectral_window_origin"], json!([1, 1]));
    assert!(descriptor["io.hyperspectral_profile"].is_object());
}

#[test]
fn mixed_originals_rebind_and_project_by_exact_identity() {
    let declared = FileManifest::from_json(DECLARATION).unwrap();
    let files = original_files();
    let first = load_file_manifest(&declared, &files, LIMITS, 65_536).unwrap();
    assert_eq!(first.cohort.sample_ids, ["001", "010", "002"]);
    assert_eq!(first.file_sha256.len(), 14);
    let relocated = tempfile::tempdir().unwrap();
    let rebound = bind_again(relocated.path(), &files);
    let canonical = declared.canonical_json().unwrap();
    let reopened = FileManifest::from_json(&canonical).unwrap();
    let dataset = load_file_manifest(&reopened, &rebound, LIMITS, 65_536).unwrap();
    assert_eq!(
        dataset.manifest_sha256,
        format!("{:x}", Sha256::digest(canonical.as_bytes()))
    );
    let expected = serde_json::to_value(first).unwrap();
    assert_eq!(expected, serde_json::to_value(&dataset).unwrap());

    let inputs_without_payloads = rebound
        .into_iter()
        .filter(|(name, _)| !name.ends_with(".dat"))
        .collect();
    let opened = |name: &str| {
        std::fs::File::open(relocated.path().join(name))
            .map_err(|error| SpecError::new(format!("test binding '{name}': {error}")))
    };
    let ranged = load_file_manifest_with_ranges(
        &reopened,
        &inputs_without_payloads,
        LoadLimits::default(),
        opened,
    )
    .unwrap();
    assert_eq!(expected, serde_json::to_value(ranged).unwrap());

    let selection = ["002", "010", "001"]
        .map(|sample| SampleId::new(sample).unwrap())
        .to_vec();
    for id in [
        "table", "packed", "cube", "spectra", "rgb", "markers", "weather",
    ] {
        let id = SourceId::new(id).unwrap();
        let provider = SourceProvider::from_file_dataset(&dataset, &id).unwrap();
        let envelope = provider.envelope();
        let provenance = &envelope.metadata["io.import_projection"]["provenance"];
        assert_eq!(provenance["manifest_sha256"], dataset.manifest_sha256);
        assert_eq!(provenance["targets"][1]["target_id"], "grade");
        assert_eq!(provenance["targets"][1]["classes"], json!(["high", "low"]));
        let materialized = provider
            .materialize(&CoordinatorDataMaterializationRequest {
                run_id: "file-owners".into(),
                node_id: "qualification".into(),
                input_name: "features".into(),
                phase: "fit".into(),
                variant_id: None,
                fold_id: None,
                request_id: format!("mixed-{id}"),
                schema_fingerprint: envelope.schema_fingerprint.clone(),
                plan_fingerprint: envelope.plan_fingerprint.clone(),
                relation_fingerprint: envelope.relation_fingerprint.clone(),
                output_representation: envelope.plan.output_representation.clone(),
                source_ids: vec![id.clone()],
                require_relations: true,
                predict_cohort: None,
            })
            .unwrap()
            .handle
            .handle;
        let view = provider
            .make_view(
                materialized,
                &DataView {
                    sample_ids: Some(selection.clone()),
                    ..Default::default()
                },
            )
            .unwrap()
            .handle
            .handle;
        let rows = provider.view_identity(view).unwrap().into_value().records;
        assert_eq!(rows[0].metadata["input_origin_id"], "scan-base");
        assert_eq!(rows[0].metadata["fold_id"], "fold.1");
        assert_eq!(rows[0].rep_id.as_deref(), Some("second"));
        assert!(rows[0].origin_sample_id.is_none());
        assert_eq!(rows[1].metadata["partition"], "test");
        assert_eq!(rows[1].group_id.as_ref().unwrap().as_str(), "g2");
        let targets = provider.multi_target_block(view).unwrap();
        assert_eq!(targets.sample_ids, selection);
        assert_eq!(
            targets.values,
            [
                vec![json!(5.25), Value::Null, json!(1.25)],
                vec![Value::Null, json!("high"), json!("low")]
            ]
        );
        assert_eq!(
            targets.validity_masks,
            [vec![true, false, true], vec![false, true, true]]
        );
        match id.as_str() {
            "table" => {
                let block = provider.mixed_table_block(view).unwrap();
                assert_eq!(block.sample_ids, selection);
                assert_eq!(
                    block.columns[0].data,
                    MixedColumnValues::Integer {
                        values: vec![9_007_199_254_740_993, 0, i64::MIN]
                    }
                );
                assert_eq!(
                    block.columns[0].validity.as_deref(),
                    Some([true, false, true].as_slice())
                );
                assert_eq!(
                    block.columns[1].data,
                    MixedColumnValues::Categorical {
                        vocabulary: vec!["wetland".into(), "prairie".into()],
                        codes: vec![1, 0, 0]
                    }
                );
                assert_eq!(
                    block.columns[3].data,
                    MixedColumnValues::Text {
                        values: vec!["NA".into(), "".into(), "".into()]
                    }
                );
                assert_eq!(rows[1].metadata["io.source_present"], false);
            }
            "packed" => {
                let block = provider.packed_series_block(view).unwrap();
                assert_eq!(block.data.offsets, [0, 1, 1, 4]);
                assert_eq!(block.data.presence, [true, false, true]);
                assert_eq!(block.data.time.unwrap(), [3.25, 0.25, 4.5, 11.0]);
                assert_eq!(block.data.time_unit.as_deref(), Some("min"));
                assert_eq!(
                    block.data.channel_units.unwrap(),
                    [Some("lx".into()), Some("mm".into())]
                );
                assert_eq!(block.data.values, [80., 2., 40., 0., 50., 0., 60., 8.]);
                assert_eq!(
                    block.data.validity.unwrap(),
                    [true, true, true, false, true, true, true, true]
                );
            }
            "cube" => {
                let (values, validity) = provider.tensor_blocks(view).unwrap();
                assert_eq!(values.dtype, NdTensorDType::F32);
                assert_eq!(values.shape, [3, 1, 2, 2]);
                assert_eq!(values.row_presence, Some(vec![true, false, true]));
                assert_eq!(validity.data, [1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1]);
                assert_eq!(&values.data[40..44], &(-0.0_f32).to_le_bytes());
            }
            _ => {
                let (values, validity) = provider.tensor_blocks(view).unwrap();
                assert_eq!(values.sample_ids, selection);
                assert_eq!(validity.sample_ids, selection);
            }
        }
        assert!(provider.release(view));
        assert!(provider.release(materialized));
        assert!(provider.view_identity(view).is_err());
    }
}

#[test]
fn sparse_dense_and_cube_projections_refuse_padding_beyond_the_host_budget() {
    let mut recipe: Value = serde_json::from_str(DECLARATION).unwrap();
    recipe["metadata"] = json!({"file": "cohort/metadata.csv", "sampleId": "id"});
    let mut dense = recipe["sources"][3].clone();
    dense["allowMissing"] = json!(true);
    let mut cube = recipe["sources"][2].clone();
    cube["regions"].as_array_mut().unwrap().remove(0);
    recipe["sources"] = json!([dense, cube]);
    let recipe = FileManifest::from_json(&recipe.to_string()).unwrap();
    let mut files = original_files();
    let cohort = ["id".into(), "001".into()]
        .into_iter()
        .chain((0..256).map(|row| format!("missing{row:03}")))
        .collect::<Vec<_>>()
        .join("\n");
    files.insert("cohort/metadata.csv".into(), cohort.into_bytes());
    files.insert(
        "measures/spectra.csv".into(),
        b"id,710,700\n001,1,2\n".to_vec(),
    );
    let rows = TabularReadLimits {
        max_rows: 512,
        ..LIMITS
    };
    let materialized = load_file_manifest(&recipe, &files, rows, 500).unwrap();
    for source in ["spectra", "cube"] {
        let error =
            SourceProvider::from_file_dataset(&materialized, &SourceId::new(source).unwrap())
                .err()
                .unwrap();
        assert!(error.message.contains(&format!(
            "projection for source '{source}' exceeds the host budget"
        )));
    }
}

#[test]
fn io_charges_aligned_typed_cells_targets_and_ragged_boundaries_before_materializing() {
    let mut recipe: Value = serde_json::from_str(DECLARATION).unwrap();
    recipe["metadata"] = json!({"file": "cohort/metadata.csv", "sampleId": "id"});
    let mut typed = recipe["sources"][0].clone();
    typed["columns"].as_array_mut().unwrap().truncate(1);
    let ragged = recipe["sources"][1].clone();
    let mut dense = recipe["sources"][3].clone();
    dense["allowMissing"] = json!(true);
    let mut files = original_files();
    let cohort = ["id,protein".into(), "001,1.25".into()]
        .into_iter()
        .chain((0..32).map(|row| format!("missing{row:03},0")))
        .collect::<Vec<_>>()
        .join("\n");
    files.insert("cohort/metadata.csv".into(), cohort.into_bytes());
    files.insert(
        "measures/typed.csv".into(),
        b"id,count,site,spring,note,pH\n001,5,wetland,true,,6.8\n".to_vec(),
    );
    files.insert(
        "measures/irregular.csv".into(),
        b"id,minute,light,rain\n001,1,2,3\n".to_vec(),
    );
    files.insert(
        "measures/spectra.csv".into(),
        b"id,710,700\n001,1,2\n".to_vec(),
    );
    let limit = 33 * (std::mem::size_of::<Value>() + 1) - 1;
    for source in [typed, ragged] {
        recipe["sources"] = json!([source]);
        let declaration = FileManifest::from_json(&recipe.to_string()).unwrap();
        let error = load_file_manifest(&declaration, &files, LIMITS, limit).unwrap_err();
        assert!(error
            .message
            .contains("exceeds the host decoded byte or cell budget"));
    }
    recipe["metadata"]["targets"] = json!([{"column": "protein"}]);
    recipe["sources"] = json!([dense]);
    let declaration = FileManifest::from_json(&recipe.to_string()).unwrap();
    let error = load_file_manifest(&declaration, &files, LIMITS, limit).unwrap_err();
    assert!(error
        .message
        .contains("exceeds the host decoded byte or cell budget"));
}

#[test]
fn target_free_and_replaced_inputs_have_distinct_admitted_identity() {
    let mut recipe: Value = serde_json::from_str(DECLARATION).unwrap();
    recipe["metadata"]
        .as_object_mut()
        .unwrap()
        .remove("targets");
    let recipe = FileManifest::from_json(&recipe.to_string()).unwrap();
    let mut files = original_files();
    let dataset = load_file_manifest(&recipe, &files, LIMITS, 65_536).unwrap();
    assert!(dataset.cohort.targets.is_empty());
    assert!(
        SourceProvider::from_file_dataset(&dataset, &SourceId::new("table").unwrap())
            .unwrap()
            .target_id()
            .is_none()
    );
    let spectra = files.get_mut("measures/spectra.csv").unwrap();
    *spectra = std::str::from_utf8(spectra)
        .unwrap()
        .replace("001,1,2", "001,1.0,2")
        .into_bytes();
    let replacement = load_file_manifest(&recipe, &files, LIMITS, 65_536).unwrap();
    assert_ne!(replacement.fingerprint, dataset.fingerprint);
    let FilePayload::Dense { source } = &replacement.sources[3].payload else {
        panic!("expected spectral source");
    };
    assert_eq!(source.data, [1.0, 2.0, 9.0, 10.0, 3.0, 0.0]);
    files.remove("lab/scene_a.dat");
    let error = load_file_manifest(&recipe, &files, LIMITS, 65_536).unwrap_err();
    assert!(error.message.contains("lab/scene_a.dat"));
}

#[test]
fn range_binding_reuses_scene_admission_and_checks_roi_limits() {
    let mut declaration: Value = serde_json::from_str(DECLARATION).unwrap();
    let mut repeated = declaration["sources"][2].clone();
    repeated["id"] = json!("cube_again");
    declaration["sources"]
        .as_array_mut()
        .unwrap()
        .push(repeated);
    let declaration = FileManifest::from_json(&declaration.to_string()).unwrap();
    let files = original_files();
    let inputs = files
        .iter()
        .filter(|(name, _)| !name.ends_with(".dat"))
        .map(|(name, bytes)| (name.clone(), bytes.clone()))
        .collect();
    let mut opened = Vec::new();
    let dataset =
        load_file_manifest_with_ranges(&declaration, &inputs, LoadLimits::default(), |name| {
            opened.push(name.to_owned());
            Ok(std::io::Cursor::new(files[name].as_slice()))
        })
        .unwrap();
    assert_eq!(opened, ["lab/scene_a.dat", "lab/scene_b.dat"]);
    assert_eq!(dataset.sources[7].presence, [true, false, true]);
    let limits = LoadLimits {
        max_decoded_file_bytes: 99,
        ..LoadLimits::default()
    };
    let error = load_file_manifest_with_ranges(&declaration, &inputs, limits, |name| {
        Ok(std::io::Cursor::new(files[name].as_slice()))
    })
    .unwrap_err();
    assert!(error.message.contains("ENVI ROI decoded bytes"));
}
