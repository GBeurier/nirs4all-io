// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
#![cfg(feature = "cli")]

use std::path::Path;

use dag_ml_data::{
    CoordinatorDataMaterializationRequest, CoordinatorDataPlanEnvelope, DataView,
    MixedColumnValues, SampleId, SourceId,
};
use dag_ml_data_provider::DagMlDataProvider;
use nirs4all_io::materialize::{package_with_limits_and_storage, LoadLimits};
use nirs4all_io_core::public_dataset::{masked_matrix_dataset_package, normalize_dataset};
use nirs4all_io_core::spec::DatasetSpec;
use nirs4all_io_dagml::{MixedTableField, PackageProvider, SourceProvider};
use serde_json::{json, Value};

fn select_view(
    provider: &impl DagMlDataProvider,
    envelope: &CoordinatorDataPlanEnvelope,
    samples: &[&str],
    phase: &str,
) -> (u64, u64) {
    let source = envelope.plan.steps[0].source_id.clone().unwrap();
    let handle = provider
        .materialize(&CoordinatorDataMaterializationRequest {
            run_id: "handoff".into(),
            node_id: "witness".into(),
            input_name: "features".into(),
            phase: phase.into(),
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
    let (handle, view) = select_view(
        &provider,
        provider.envelope(),
        &["010", "002", "001"],
        "fit",
    );
    let rows = provider.view_identity(view).unwrap().into_value().records;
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

    let fields = [
        MixedTableField {
            name: "site".into(),
            unit: None,
            categories: Some(vec!["south".into(), "east".into(), "north".into()]),
        },
        MixedTableField {
            name: "count".into(),
            unit: Some("count".into()),
            categories: None,
        },
        MixedTableField {
            name: "enabled".into(),
            unit: None,
            categories: None,
        },
    ];
    let table =
        SourceProvider::from_package_metadata(&package, &SourceId::new("table").unwrap(), &fields)
            .unwrap();
    assert_eq!(
        table.envelope().plan.output_representation.as_str(),
        "tabular_mixed"
    );
    let (table_handle, table_view) =
        select_view(&table, table.envelope(), &["010", "002", "001"], "fit");
    let mixed = table.mixed_table_block(table_view).unwrap();
    assert_eq!(mixed.schema_version, 1);
    assert_eq!(mixed.observation_ids, features.observation_ids);
    assert_eq!(mixed.sample_ids, features.sample_ids);
    assert_eq!(mixed.columns[0].name, "site");
    assert_eq!(
        mixed.columns[0].data,
        MixedColumnValues::Categorical {
            vocabulary: vec!["south".into(), "east".into(), "north".into()],
            codes: vec![2, 1, 0],
        }
    );
    assert_eq!(mixed.columns[1].name, "count");
    assert_eq!(mixed.columns[1].unit.as_deref(), Some("count"));
    assert_eq!(
        mixed.columns[1].validity.as_deref(),
        Some([true, false, true].as_slice())
    );
    let count = serde_json::to_value(&mixed.columns[1].data).unwrap();
    assert_eq!(count["values"][0].as_f64(), Some(8.0));
    assert_eq!(count["values"][2].as_f64(), Some(0.0));
    assert_eq!(
        mixed.columns[2].data,
        MixedColumnValues::Boolean {
            values: vec![false, true, true]
        }
    );
    let table_targets = table.multi_target_block(table_view).unwrap();
    assert_eq!(table_targets, targets);
    assert!(table.release(table_view));
    assert!(table.mixed_table_block(table_view).is_err());
    assert!(table.release(table_handle));
}

#[test]
fn v2_packed_series_projection_preserves_offsets_times_presence_and_targets() {
    let mut record: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v2.json"
    ))
    .unwrap();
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
    let refused = masked_matrix_dataset_package(&record, "series").unwrap_err();
    assert!(refused.contains("complete numeric rank-2 source"));

    let source = SourceId::new("series").unwrap();
    let provider = SourceProvider::from_packed_dataset_v2(&record, &source).unwrap();
    assert_eq!(
        provider.envelope().plan.output_representation.as_str(),
        "series_mv"
    );
    let (handle, view) = select_view(&provider, provider.envelope(), &["c", "d", "a"], "fit");
    let block = provider.packed_series_block(view).unwrap();
    assert_eq!(block.schema_version, 1);
    assert_eq!(
        block
            .sample_ids
            .iter()
            .map(SampleId::as_str)
            .collect::<Vec<_>>(),
        ["c", "d", "a"]
    );
    assert_eq!(block.data.offsets, [0, 2, 2, 3]);
    assert_eq!(block.data.presence, [true, false, true]);
    assert!(block.data.validity.is_none());
    assert_eq!(block.data.values, [3.0, 4.0, 5.0, 6.0, 1.0, 2.0]);
    assert_eq!(
        block.data.time.as_deref(),
        Some([0.0, 1.0, 10.0].as_slice())
    );
    assert_eq!(block.data.time_unit.as_deref(), Some("s"));
    assert_eq!(block.data.channel_names.unwrap(), ["left", "right"]);
    let targets = provider.multi_target_block(view).unwrap();
    assert_eq!(targets.sample_ids, block.sample_ids);
    assert_eq!(
        targets.validity_masks,
        [vec![true, false, true], vec![true, true, false]]
    );
    assert!(provider.release(view));
    assert!(provider.packed_series_block(view).is_err());
    assert!(provider.release(handle));

    // The v2 packed wire carries row presence. A null measurement requires
    // the separate masked ragged contract.
    record["dataset"]["sources"][1]["array"]["values"][0][0] = Value::Null;
    assert!(SourceProvider::from_packed_dataset_v2(&record, &source).is_err());
}

#[test]
fn v3_packed_series_projection_keeps_the_cell_mask_with_reordered_samples() {
    let mut record: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/public-dataset-v3-masked-ragged.json"
    ))
    .unwrap();
    record["dataset"]["groups"] =
        json!({"dtype":"<U5", "shape":[3], "values":["grp_a","grp_b","grp_c"]});
    let source = SourceId::new("weather").unwrap();
    assert!(SourceProvider::from_packed_dataset_v2(&record, &source).is_err());
    let provider = SourceProvider::from_packed_dataset_v3(&record, &source).unwrap();
    assert_eq!(
        provider.envelope().metadata["io.import_projection"]["profile"],
        "nirs4all-io.packed-series.v3"
    );
    assert!(provider.target_id().is_none());
    let (handle, view) = select_view(&provider, provider.envelope(), &["c", "b", "a"], "predict");
    let block = provider.packed_series_block(view).unwrap();
    assert_eq!(
        block
            .sample_ids
            .iter()
            .map(SampleId::as_str)
            .collect::<Vec<_>>(),
        ["c", "b", "a"]
    );
    assert_eq!(block.data.offsets, [0, 2, 2, 3]);
    assert_eq!(block.data.presence, [true, false, true]);
    assert_eq!(block.data.values, [3.5, 0.0, 0.0, 6.25, 0.0, 0.0]);
    assert_eq!(
        block.data.validity.as_deref(),
        Some([true, false, false, true, true, false].as_slice())
    );
    assert_eq!(
        block.data.time.as_deref(),
        Some([0.25, 1.5, 12.0].as_slice())
    );
    assert_eq!(block.data.time_unit.as_deref(), Some("h"));
    let relations = provider.view_identity(view).unwrap();
    assert_eq!(
        relations
            .records
            .iter()
            .map(|row| row.group_id.as_ref().unwrap().as_str())
            .collect::<Vec<_>>(),
        ["grp_c", "grp_b", "grp_a"]
    );
    assert_eq!(
        relations
            .records
            .iter()
            .map(|row| row.metadata["input_origin_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["oc", "ob", "oa"]
    );
    assert!(provider.release(view));
    assert!(provider.packed_series_block(view).is_err());
    assert!(provider.release(handle));
}
