// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
#![cfg(feature = "cli")]

use std::{collections::BTreeMap, path::Path};

use dag_ml_data::{
    CoordinatorDataMaterializationRequest, DataView, NdTensorDType, SampleId, SourceId,
};
use dag_ml_data_provider::DagMlDataProvider;
use nirs4all_io::materialize::{
    read_envi_cube_region, read_envi_regions, CubeWindow, EnviCubeRegion, LoadLimits,
};
use nirs4all_io_dagml::SourceProvider;
use serde_json::json;
use sha2::{Digest, Sha256};

fn region(scene: &str, row: usize) -> EnviCubeRegion {
    let header = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/cube_region")
        .join(format!("{scene}.hdr"));
    read_envi_cube_region(
        &header,
        CubeWindow::new(row, Some(row + 1), 1, Some(3)),
        LoadLimits::default(),
    )
    .unwrap()
}

#[test]
fn envi_windows_project_by_sample_with_distinct_observed_zero_and_missing_voxels() {
    let a = SampleId::new("001").unwrap();
    let b = SampleId::new("002").unwrap();
    let source = SourceId::new("cubes").unwrap();
    let native =
        read_envi_regions(&portable_recipe().to_string(), &bound_regions(), 64 * 1024).unwrap();
    let replayed = read_envi_regions(native.recipe_json(), &bound_regions(), 64 * 1024).unwrap();
    assert_eq!(native.recipe_json(), replayed.recipe_json());
    assert_eq!(native.source_id(), "cubes");
    assert_eq!(
        native
            .regions()
            .iter()
            .map(|sample| sample.sample_id.as_str())
            .collect::<Vec<_>>(),
        ["001", "002"]
    );
    for (sample, reopened) in native.regions().iter().zip(replayed.regions()) {
        assert_eq!(sample.region.values, reopened.region.values);
        assert_eq!(sample.region.validity, reopened.region.validity);
        assert_eq!(sample.region.bands, reopened.region.bands);
    }
    let provider = SourceProvider::from_envi_source(replayed).unwrap();
    assert_eq!(provider.target_id().unwrap().as_str(), "protein");
    let envelope = provider.envelope();
    assert_eq!(
        envelope.metadata["io.import_projection"]["provenance"]["recipe_sha256"],
        format!("{:x}", Sha256::digest(native.recipe_json().as_bytes()))
    );
    assert_eq!(
        envelope.metadata["io.dataset_schema"]["groups"][0]["column"],
        "group_id"
    );
    let schema: dag_ml_data::DatasetSchema =
        serde_json::from_value(envelope.metadata["io.dataset_schema"].clone()).unwrap();
    assert!(schema.folds.is_empty());
    assert_eq!(envelope.plan.output_representation.as_str(), "cube_hwb");
    let schema = &envelope.metadata["io.dataset_schema"]["sources"][0];
    assert_eq!(schema["schema"]["io.envi_window_origin"], json!([1, 1]));
    let band_profile = &schema["schema"]["io.envi_band_profile"];
    assert_eq!(band_profile["bbl"], json!([1, 0]));
    assert_eq!(band_profile["wavelength_units"], "Nanometers");
    let axes = &schema["native_representation"]["axes"];
    assert_eq!(axes[1]["coordinate"]["values"]["values"], json!([1.0]));
    assert_eq!(axes[2]["coordinate"]["values"]["values"], json!([1.0, 2.0]));
    assert_eq!(axes[3]["unit"], "nm");
    assert_eq!(axes[3]["coordinate"]["ordered"], true);
    assert_eq!(
        axes[3]["coordinate"]["values"]["values"],
        json!([710.0, 700.0])
    );
    let materialized = provider
        .materialize(&CoordinatorDataMaterializationRequest {
            run_id: "cube-read".into(),
            node_id: "witness".into(),
            input_name: "features".into(),
            phase: "fit".into(),
            variant_id: None,
            fold_id: None,
            request_id: "cube-region".into(),
            schema_fingerprint: envelope.schema_fingerprint.clone(),
            plan_fingerprint: envelope.plan_fingerprint.clone(),
            relation_fingerprint: envelope.relation_fingerprint.clone(),
            output_representation: envelope.plan.output_representation.clone(),
            source_ids: vec![source],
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
                sample_ids: Some(vec![b.clone(), a.clone()]),
                ..Default::default()
            },
        )
        .unwrap()
        .handle
        .handle;
    let (values, validity) = provider.tensor_blocks(view).unwrap();
    assert_eq!(values.sample_ids, [b.clone(), a.clone()]);
    assert_eq!(values.observation_ids, validity.observation_ids);
    assert_eq!(values.shape, [2, 1, 2, 2]);
    assert_eq!(validity.shape, values.shape);
    assert_eq!(values.dtype, NdTensorDType::F32);
    assert_eq!(validity.dtype, NdTensorDType::Bool);
    assert_eq!(
        values.data,
        [5.0_f32, 6.0, 7.0, 8.0, 0.0, 0.0, -0.0, 2.5]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(validity.data, [1, 1, 1, 1, 1, 0, 1, 1]);
    let targets = provider.multi_target_block(view).unwrap();
    assert_eq!(targets.sample_ids, [b, a]);
    assert_eq!(targets.validity_masks, [vec![false, true]]);
    assert_eq!(targets.values, [vec![json!(null), json!(1.25)]]);
    let rows = provider.view_identity(view).unwrap().into_value().records;
    for row in &rows {
        assert_eq!(row.group_id.as_ref().unwrap().as_str(), "plant1");
        assert_eq!(row.metadata["input_origin_id"], "base-scan");
        assert_eq!(row.metadata["independent_unit_id"], "plant1");
        assert_eq!(row.metadata["partition"], "train");
        assert_eq!(row.metadata["io.partition"], "train");
        assert_eq!(row.metadata["fold_id"], "fold.1");
    }
    assert_eq!(rows[0].rep_id.as_deref(), Some("repeat2"));
    assert_eq!(rows[1].rep_id.as_deref(), Some("repeat1"));
    assert!(rows[0].metadata["io.envi_metadata"]["envi"]["map_info_parsed"].is_object());
    let sources = rows[0].metadata["io.envi_provenance"]["sources"]
        .as_array()
        .unwrap();
    let header = sources.iter().find(|source| source["role"] == "header");
    assert_eq!(
        header.unwrap()["sha256"],
        format!(
            "{:x}",
            Sha256::digest(include_bytes!("fixtures/cube_region/scene_b.hdr"))
        )
    );
    assert_eq!(
        rows[0].metadata["io.envi_metadata"]["envi"]["bbl_raw"],
        "1, 0"
    );
    assert!(sources
        .iter()
        .any(|source| source["path"].as_str().unwrap().ends_with("scene_b.hdr")));
    assert!(sources
        .iter()
        .any(|source| source["path"].as_str().unwrap().ends_with("scene_b.dat")));
    assert!(provider.release(view));
    assert!(provider.release(materialized));
}

fn bound_regions() -> BTreeMap<String, Vec<u8>> {
    BTreeMap::from([
        (
            "lab/scene_a.hdr".into(),
            include_bytes!("fixtures/cube_region/scene_a.hdr").to_vec(),
        ),
        (
            "lab/scene_a.dat".into(),
            include_bytes!("fixtures/cube_region/scene_a.dat").to_vec(),
        ),
        (
            "lab/scene_b.hdr".into(),
            include_bytes!("fixtures/cube_region/scene_b.hdr").to_vec(),
        ),
        (
            "lab/scene_b.dat".into(),
            include_bytes!("fixtures/cube_region/scene_b.dat").to_vec(),
        ),
    ])
}

fn portable_recipe() -> serde_json::Value {
    let window = json!({"rowStart":1,"rowEnd":2,"colStart":1,"colEnd":3});
    json!({
        "schema": "nirs4all.envi-regions.v1",
        "sourceId": "cubes",
        "regions": [
            {"sampleId":"002","header":"lab/scene_b.hdr","payload":"lab/scene_b.dat","window":window},
            {"sampleId":"001","header":"lab/scene_a.hdr","payload":"lab/scene_a.dat","window":window}
        ],
        "cohort": {
            "schema":"nirs4all.dataset.v2",
            "schema_version":2,
            "origin_ids":["base-scan","base-scan"],
            "fold_ids":["fold.1","fold.1"],
            "dataset":{
                "schema":"nirs4all.multimodal-dataset",
                "schema_version":1,
                "name":"cubes and QA",
                "sample_ids":["001","002"],
                "sources":[{
                    "name":"quality", "sample_ids":["002","001"],
                    "representation_id":"tabular_numeric","axes":["sample","feature"],
                    "feature_names":["temperature"], "axis_units":{}, "axis_coordinates":{},
                    "array":{"dtype":"float64","shape":[2,1],"values":[[17.0],[23.0]]}
                }],
                "y":{"dtype":"float64","shape":[2],"values":[1.25,99.0]},
                "target_mask":{"dtype":"bool","shape":[2],"values":[true,false]},
                "target_names":["protein"],
                "groups":{"dtype":"<U6","shape":[2],"values":["plant1","plant1"]},
                "independent_unit_ids":["plant1","plant1"],
                "repetition_ids":["repeat1","repeat2"],
                "partitions":{"dtype":"<U7","shape":[2],"values":["train","train"]}
            }
        }
    })
}

#[test]
fn envi_source_partition_changes_schema_and_relation_identity() {
    let mut recipe = portable_recipe();
    recipe["cohort"]["fold_ids"] = json!([null, null]);
    let read = |value: &serde_json::Value| {
        SourceProvider::from_envi_source(
            read_envi_regions(&value.to_string(), &bound_regions(), 64 * 1024).unwrap(),
        )
        .unwrap()
    };
    let train = read(&recipe);
    recipe["cohort"]["dataset"]["partitions"]["values"] = json!(["test", "test"]);
    let test = read(&recipe);
    let (a, b) = (train.envelope(), test.envelope());
    assert_ne!(
        a.metadata["io.import_projection"]["provenance"]["recipe_sha256"],
        b.metadata["io.import_projection"]["provenance"]["recipe_sha256"]
    );
    assert_ne!(a.schema_fingerprint, b.schema_fingerprint);
    assert_ne!(a.relation_fingerprint, b.relation_fingerprint);
    assert_eq!(a.data_content_fingerprint, b.data_content_fingerprint);
    assert_eq!(a.target_content_fingerprint, b.target_content_fingerprint);
}

#[test]
fn metadata_columns_reach_the_relations_of_each_source_kind() {
    let sites = |provider: &SourceProvider| {
        let relations = provider.envelope().coordinator_relations.clone().unwrap();
        let rows = relations.records.iter();
        json!(rows
            .map(|row| (row.sample_id.to_string(), row.metadata["site"].clone()))
            .collect::<Vec<_>>())
    };
    let mut recipe = portable_recipe();
    recipe["cohort"]["dataset"]["metadata"] = json!({"site": ["north", null]});
    let source = read_envi_regions(&recipe.to_string(), &bound_regions(), 64 * 1024).unwrap();
    let provider = SourceProvider::from_envi_source(source).unwrap();
    assert_eq!(sites(&provider), json!([["001", "north"], ["002", null]]));

    let mut packed: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v3-masked-ragged.json"
    ))
    .unwrap();
    packed["dataset"]["metadata"] = json!({"site": ["north", "south", "west"]});
    let name = packed["dataset"]["sources"][0]["name"].as_str().unwrap();
    let source = SourceId::new(name).unwrap();
    let provider = SourceProvider::from_packed_dataset_v3(&packed, &source).unwrap();
    assert_eq!(
        sites(&provider),
        json!([["a", "north"], ["b", "south"], ["c", "west"]])
    );
}

#[test]
fn envi_source_refuses_conflicting_groups_and_mismatched_cubes() {
    let mut recipe = portable_recipe();
    recipe["cohort"]["dataset"]["groups"]["values"] = json!(["plant1", "plant2"]);
    let source = read_envi_regions(&recipe.to_string(), &bound_regions(), 64 * 1024).unwrap();
    let error = SourceProvider::from_envi_source(source).err().unwrap();
    assert!(error.message.contains("crosses provider groups"));

    let mut recipe = portable_recipe();
    recipe["regions"][0]["window"]["rowStart"] = json!(0);
    recipe["regions"][0]["window"]["rowEnd"] = json!(1);
    let source = read_envi_regions(&recipe.to_string(), &bound_regions(), 64 * 1024).unwrap();
    let error = SourceProvider::from_envi_source(source).err().unwrap();
    assert!(error.message.contains("ROI origin"));
}

#[test]
fn envi_recipe_refuses_unbound_companions_escaped_paths_and_nonidentical_cohorts() {
    let recipe = portable_recipe();
    let mut missing = bound_regions();
    missing.remove("lab/scene_a.dat");
    let error = read_envi_regions(&recipe.to_string(), &missing, 64 * 1024).unwrap_err();
    assert!(error
        .message
        .contains("missing declared file `lab/scene_a.dat`"));
    let mut wrong_cohort = recipe.clone();
    wrong_cohort["regions"][0]["sampleId"] = json!("004");
    let error =
        read_envi_regions(&wrong_cohort.to_string(), &bound_regions(), 64 * 1024).unwrap_err();
    assert!(error.message.contains("identical sample IDs"));
    let mut escape = recipe;
    escape["regions"][0]["payload"] = json!("../scene_a.dat");
    let error = read_envi_regions(&escape.to_string(), &bound_regions(), 64 * 1024).unwrap_err();
    assert!(error.message.contains("portable relative file"));
}

#[test]
fn envi_provider_refuses_misaligned_windows() {
    let error = SourceProvider::from_envi_regions(
        &SourceId::new("cubes").unwrap(),
        vec![
            (SampleId::new("a").unwrap(), region("scene_a", 1)),
            (SampleId::new("b").unwrap(), region("scene_b", 0)),
        ],
    )
    .err()
    .unwrap();
    assert!(error.message.contains("sample `b`"));
    assert!(error.message.contains("ROI origin"));

    let duplicate = SourceProvider::from_envi_regions(
        &SourceId::new("cubes").unwrap(),
        vec![
            (SampleId::new("a").unwrap(), region("scene_a", 1)),
            (SampleId::new("b").unwrap(), region("scene_a", 1)),
        ],
    )
    .err()
    .unwrap();
    assert!(duplicate.message.contains("repeats a binary payload"));
}

#[test]
fn envi_provider_refuses_a_different_calibration_or_quality_header() {
    let recipe = portable_recipe().to_string();
    let source = SourceId::new("cubes").unwrap();
    let header = include_str!("fixtures/cube_region/scene_b.hdr");
    for (field, changed_header) in [
        (
            "reflectance scale factor",
            header.replace(
                "reflectance scale factor = 10000",
                "reflectance scale factor = 1000",
            ),
        ),
        (
            "data ignore value",
            header.replace("data ignore value = -9999", "data ignore value = -10000"),
        ),
        (
            "data gain values",
            format!("{header}data gain values = {{2, 3}}\n"),
        ),
        (
            "data offset values",
            format!("{header}data offset values = {{10, 20}}\n"),
        ),
        ("bbl", header.replace("bbl = {1, 0}", "bbl = {1, 1}")),
        ("fwhm", format!("{header}fwhm = {{6, 8}}\n")),
        ("data units", format!("{header}data units = reflectance\n")),
    ] {
        let mut files = bound_regions();
        files.insert("lab/scene_b.hdr".into(), changed_header.into_bytes());
        let native = read_envi_regions(&recipe, &files, 64 * 1024).unwrap();
        let error = SourceProvider::from_envi_regions(
            &source,
            native
                .into_regions()
                .into_iter()
                .map(|sample| (SampleId::new(sample.sample_id).unwrap(), sample.region))
                .collect(),
        )
        .err()
        .unwrap();
        assert!(error.message.contains("sample `002`"));
        assert!(error.message.contains(field), "{}", error.message);
    }
}

#[test]
fn envi_stacks_equivalent_calibration_across_distinct_headers() {
    let mut files = bound_regions();
    let header = include_str!("fixtures/cube_region/scene_b.hdr");
    files.insert(
        "lab/scene_b.hdr".into(),
        format!("{header}description = {{Independent acquisition}}\n")
            .replace("Nanometers", "nm")
            .replace("data ignore value = -9999", "data ignore value = -9.999e3")
            .into_bytes(),
    );
    let native = read_envi_regions(&portable_recipe().to_string(), &files, 64 * 1024).unwrap();
    let provider = SourceProvider::from_envi_source(native).unwrap();
    let band = &provider.envelope().metadata["io.dataset_schema"]["sources"][0]["schema"]
        ["io.envi_band_profile"];
    assert_eq!(band["calibration"]["reflectance_scale_factor"], 10000.0);
    assert_eq!(band["calibration"]["wavelength_units"], "nm");
}

#[test]
fn envi_rejects_repeated_binary_under_different_headers() {
    let mut files = bound_regions();
    let first_payload = files["lab/scene_a.dat"].clone();
    files.insert("lab/scene_b.dat".into(), first_payload);
    files
        .get_mut("lab/scene_b.hdr")
        .unwrap()
        .extend(b"description = {Another header}\n");
    let source = read_envi_regions(&portable_recipe().to_string(), &files, 64 * 1024).unwrap();
    let error = SourceProvider::from_envi_source(source).err().unwrap();
    assert!(error
        .message
        .contains("sample `002` repeats a binary payload"));
}

#[test]
fn envi_projects_big_endian_camera_integers_without_widening() {
    use dag_ml_data::NdTensorDType::{I16, U16, U32};
    for (code, dtype, sentinel, maximum_be, ordinary_be) in [
        (
            2,
            I16,
            "-1",
            i16::MAX.to_be_bytes().to_vec(),
            42_i16.to_be_bytes().to_vec(),
        ),
        (
            12,
            U16,
            "0",
            u16::MAX.to_be_bytes().to_vec(),
            42_u16.to_be_bytes().to_vec(),
        ),
        (
            13,
            U32,
            "0",
            u32::MAX.to_be_bytes().to_vec(),
            42_u32.to_be_bytes().to_vec(),
        ),
    ] {
        let header = format!("ENVI\nfile type = ENVI Standard\nsamples = 2\nlines = 1\nbands = 1\ninterleave = bsq\ndata type = {code}\nbyte order = 1\ndata ignore value = {sentinel}\nwavelength = {{710}}\nwavelength units = nm\n");
        let mask_byte = if code == 2 { 255 } else { 0 };
        let masked = vec![mask_byte; dtype.element_size()];
        let files = BTreeMap::from([
            ("a.hdr".into(), header.as_bytes().to_vec()),
            ("b.hdr".into(), header.as_bytes().to_vec()),
            ("a.dat".into(), [maximum_be.clone(), masked].concat()),
            (
                "b.dat".into(),
                [ordinary_be.clone(), maximum_be.clone()].concat(),
            ),
        ]);
        let recipe = json!({"schema":"nirs4all.envi-regions.v1","sourceId":"camera","regions":[
            {"sampleId":"001","header":"a.hdr","payload":"a.dat","window":{"rowStart":0,"rowEnd":1,"colStart":0,"colEnd":2}},
            {"sampleId":"002","header":"b.hdr","payload":"b.dat","window":{"rowStart":0,"rowEnd":1,"colStart":0,"colEnd":2}}
        ]});
        let native = read_envi_regions(&recipe.to_string(), &files, 64 * 1024).unwrap();
        let provider = SourceProvider::from_envi_source(native).unwrap();
        let envelope = provider.envelope();
        let data = provider
            .materialize(&CoordinatorDataMaterializationRequest {
                run_id: "camera".into(),
                node_id: "witness".into(),
                input_name: "features".into(),
                phase: "predict".into(),
                variant_id: None,
                fold_id: None,
                request_id: format!("camera-{code}"),
                schema_fingerprint: envelope.schema_fingerprint.clone(),
                plan_fingerprint: envelope.plan_fingerprint.clone(),
                relation_fingerprint: envelope.relation_fingerprint.clone(),
                output_representation: envelope.plan.output_representation.clone(),
                source_ids: vec![SourceId::new("camera").unwrap()],
                require_relations: true,
                predict_cohort: None,
            })
            .unwrap()
            .handle
            .handle;
        let view = provider
            .make_view(
                data,
                &DataView {
                    sample_ids: Some(vec![
                        SampleId::new("002").unwrap(),
                        SampleId::new("001").unwrap(),
                    ]),
                    ..Default::default()
                },
            )
            .unwrap()
            .handle
            .handle;
        let (values, validity) = provider.tensor_blocks(view).unwrap();
        assert_eq!(values.dtype, dtype);
        assert_eq!(values.shape, [2, 1, 2, 1]);
        assert_eq!(validity.data, [1, 1, 1, 0]);
        let maximum_le: Vec<_> = maximum_be.into_iter().rev().collect();
        let ordinary_le: Vec<_> = ordinary_be.into_iter().rev().collect();
        assert_eq!(
            values.data,
            [
                ordinary_le,
                maximum_le.clone(),
                maximum_le,
                vec![0; dtype.element_size()]
            ]
            .concat()
        );
        assert!(provider.release(view));
        assert!(provider.release(data));
    }
}
