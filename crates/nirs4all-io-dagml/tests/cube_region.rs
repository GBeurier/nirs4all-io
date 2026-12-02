// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
#![cfg(feature = "cli")]

use std::path::Path;

use dag_ml_data::{
    CoordinatorDataMaterializationRequest, DataView, NdTensorDType, SampleId, SourceId,
};
use dag_ml_data_provider::DagMlDataProvider;
use nirs4all_io::materialize::{read_envi_cube_region, CubeWindow, EnviCubeRegion, LoadLimits};
use nirs4all_io_dagml::SourceProvider;
use serde_json::json;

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
    let provider = SourceProvider::from_envi_regions(
        &source,
        vec![
            (a.clone(), region("scene_a", 1)),
            (b.clone(), region("scene_b", 1)),
        ],
    )
    .unwrap();
    assert!(provider.target_id().is_none());
    let envelope = provider.envelope();
    assert_eq!(envelope.plan.output_representation.as_str(), "cube_hwb");
    let schema = &envelope.metadata["io.dataset_schema"]["sources"][0];
    assert_eq!(schema["schema"]["io.envi_window_origin"], json!([1, 1]));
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
    assert_eq!(values.sample_ids, [b, a]);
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
    let rows = provider.view_identity(view).unwrap().records;
    assert!(rows[0].metadata["io.envi_metadata"]["envi"]["map_info_parsed"].is_object());
    let sources = rows[0].metadata["io.envi_provenance"]["sources"]
        .as_array()
        .unwrap();
    assert!(sources
        .iter()
        .any(|source| source["path"].as_str().unwrap().ends_with("scene_b.hdr")));
    assert!(sources
        .iter()
        .any(|source| source["path"].as_str().unwrap().ends_with("scene_b.dat")));
    assert!(provider.release(view));
    assert!(provider.release(materialized));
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
    assert!(duplicate.message.contains("repeats a header/payload pair"));
}
