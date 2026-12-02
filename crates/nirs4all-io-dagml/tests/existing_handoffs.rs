// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
#![cfg(feature = "cli")]

use std::path::Path;

use dag_ml_data::{
    collate_numeric_block, CollationPadding, CollationPolicy,
    CoordinatorDataMaterializationRequest, CoordinatorRelationSet, DataView,
    NumericCollationInputBlock, RepresentationId, SampleId,
};
use dag_ml_data_provider::DagMlDataProvider;
use nirs4all_io::materialize::{package_with_limits_and_storage, LoadLimits};
use nirs4all_io_core::public_dataset::{masked_matrix_dataset_package, normalize_dataset};
use nirs4all_io_core::spec::DatasetSpec;
use nirs4all_io_dagml::PackageProvider;
use serde_json::{json, Value};

fn select_view(provider: &PackageProvider, samples: &[&str]) -> (u64, u64) {
    let envelope = provider.envelope();
    let source = envelope.plan.steps[0].source_id.clone().unwrap();
    let handle = provider
        .materialize(&CoordinatorDataMaterializationRequest {
            run_id: "handoff".into(),
            node_id: "witness".into(),
            input_name: "features".into(),
            phase: "fit".into(),
            variant_id: None,
            fold_id: None,
            request_id: "handoff-view".into(),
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
            handle,
            &DataView {
                sample_ids: Some(
                    samples
                        .iter()
                        .map(|id| SampleId::new(*id).unwrap())
                        .collect(),
                ),
                ..Default::default()
            },
        )
        .unwrap()
        .handle
        .handle;
    (handle, view)
}

#[test]
fn joined_tabular_metadata_weights_masks_and_spectra_follow_the_same_ids() {
    let spec = serde_json::from_str(include_str!("fixtures/tabular_roles/spec.json")).unwrap();
    let spec = DatasetSpec::from_value(&spec).unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tabular_roles");
    let package =
        package_with_limits_and_storage(&spec, &root, LoadLimits::default(), &Default::default())
            .unwrap();
    let provider = PackageProvider::from_package_source(&package, "nir").unwrap();
    let (handle, view) = select_view(&provider, &["010", "002", "001"]);
    let rows = provider.view_identity(view).unwrap().records;
    assert_eq!(
        rows.iter()
            .map(|row| row.sample_id.as_str())
            .collect::<Vec<_>>(),
        ["010", "002", "001"]
    );
    assert_eq!(rows[0].metadata["site"], "north");
    assert_eq!(rows[1].metadata["site"], "east");
    assert_eq!(rows[2].metadata["site"], "south");
    assert_eq!(rows[0].metadata["count"].as_f64(), Some(8.0));
    assert_eq!(rows[1].metadata["count"], Value::Null);
    assert_eq!(rows[2].metadata["count"].as_f64(), Some(0.0));
    assert_eq!(rows[0].metadata["enabled"], false);
    assert_eq!(rows[2].metadata["enabled"], true);
    assert_eq!(rows[0].metadata["io.sample_weight"], 1.5);
    assert_eq!(rows[2].metadata["io.sample_weight"], 0.5);
    assert_eq!(rows[0].metadata["io.partition"], "test");
    assert_eq!(rows[1].metadata["io.partition"], "train");
    let features = provider.feature_block_f64(view).unwrap();
    assert_eq!(features.feature_names, ["900", "1000"]);
    assert_eq!(features.values, [30.0, 31.0, 20.0, 21.0, 10.0, 11.0]);
    let targets = provider.multi_target_block(view).unwrap();
    assert_eq!(targets.sample_ids, features.sample_ids);
    assert_eq!(targets.validity_masks, [vec![true, false, true]]);
    assert_eq!(targets.values[0][0].as_f64(), Some(30.0));
    assert_eq!(targets.values[0][1], Value::Null);
    assert_eq!(targets.values[0][2].as_f64(), Some(10.0));
    assert!(provider.release(view));
    assert!(provider.release(handle));
}

#[test]
fn packed_ragged_alignment_and_explicit_numeric_collation() {
    let mut record: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
    // Both measured sequences are present. Samples b and d have no series.
    record["dataset"]["sources"][1]["presence_mask"]["values"] = json!([true, true]);
    let canonical = normalize_dataset(&record).unwrap();
    let series = &canonical["dataset"]["sources"][1];
    assert_eq!(series["sample_ids"], json!(["a", "b", "c", "d"]));
    assert_eq!(series["offsets"]["values"], json!([0, 1, 1, 3, 3]));
    assert_eq!(
        series["presence_mask"]["values"],
        json!([true, false, true, false])
    );
    assert_eq!(
        series["time_coordinates"]["values"],
        json!([10.0, 0.0, 1.0])
    );
    assert_eq!(series["time_unit"], "s");
    assert_eq!(series["channel_names"], json!(["left", "right"]));
    let refused = masked_matrix_dataset_package(&record, "series").unwrap_err();
    assert!(refused.contains("complete numeric rank-2 source"));

    // The matrix sibling has a supported DMD provider. Reuse its view
    // identity to supply numeric collation in the requested sample order.
    let (matrix, _) = masked_matrix_dataset_package(&record, "matrix").unwrap();
    let provider = PackageProvider::from_package_source(&matrix, "matrix").unwrap();
    let (handle, view) = select_view(&provider, &["c", "d", "a"]);
    let rows = provider.view_identity(view).unwrap();
    let refused = collate_numeric_block(
        &collation_input(series, &rows, false),
        &CollationPolicy {
            padding: CollationPadding::Right,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(refused.to_string().contains("row `d` is empty"));
    assert!(provider.release(view));

    let measured = provider
        .make_view(
            handle,
            &DataView {
                sample_ids: Some(vec![
                    SampleId::new("c").unwrap(),
                    SampleId::new("a").unwrap(),
                ]),
                ..Default::default()
            },
        )
        .unwrap()
        .handle
        .handle;
    let rows = provider.view_identity(measured).unwrap();
    let values = collation_input(series, &rows, false);
    assert!(collate_numeric_block(&values, &CollationPolicy::default())
        .unwrap_err()
        .to_string()
        .contains("padding is none"));
    let padding = CollationPolicy {
        padding: CollationPadding::Right,
        ..Default::default()
    };
    let batch = collate_numeric_block(&values, &padding).unwrap();
    assert_eq!(batch.shape, [2, 4]);
    assert_eq!(batch.values, [3.0, 4.0, 5.0, 6.0, 1.0, 2.0, 0.0, 0.0]);
    assert_eq!(
        batch.validity_mask.unwrap(),
        [true, true, true, true, true, true, false, false]
    );
    let time = collate_numeric_block(&collation_input(series, &rows, true), &padding).unwrap();
    assert_eq!(time.sample_ids, batch.sample_ids);
    assert_eq!(time.values, [0.0, 1.0, 10.0, 0.0]);
    assert_eq!(time.presence_mask.unwrap(), [true, true, true, false]);
    assert!(provider.release(measured));
    assert!(provider.release(handle));

    // The v2 packed wire carries row presence. A null measurement would
    // require a separate cell-validity contract and is refused at admission.
    record["dataset"]["sources"][1]["array"]["values"][0][0] = Value::Null;
    assert!(normalize_dataset(&record).is_err());
}

fn collation_input(
    series: &Value,
    view: &CoordinatorRelationSet,
    coordinates: bool,
) -> NumericCollationInputBlock {
    let ids = series["sample_ids"].as_array().unwrap();
    let offsets = series["offsets"]["values"].as_array().unwrap();
    let rows = view
        .records
        .iter()
        .map(|row| {
            let index = ids
                .iter()
                .position(|id| id == row.sample_id.as_str())
                .unwrap();
            let start = offsets[index].as_u64().unwrap() as usize;
            let stop = offsets[index + 1].as_u64().unwrap() as usize;
            if coordinates {
                series["time_coordinates"]["values"].as_array().unwrap()[start..stop]
                    .iter()
                    .map(Value::as_f64)
                    .collect()
            } else {
                series["array"]["values"].as_array().unwrap()[start..stop]
                    .iter()
                    .flat_map(|point| point.as_array().unwrap().iter().map(Value::as_f64))
                    .collect()
            }
        })
        .collect();
    NumericCollationInputBlock {
        block_id: if coordinates { "time" } else { "measurements" }.into(),
        representation_id: RepresentationId::new("series_mv").unwrap(),
        observation_ids: view
            .records
            .iter()
            .map(|row| row.observation_id.clone())
            .collect(),
        sample_ids: view
            .records
            .iter()
            .map(|row| row.sample_id.clone())
            .collect(),
        rows,
        feature_names: None,
    }
}
