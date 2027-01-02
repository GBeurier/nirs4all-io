// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
#![cfg(feature = "cli")]

use std::collections::BTreeMap;

use dag_ml_data::{
    CoordinatorDataMaterializationRequest, DataView, NdTensorBlock, NdTensorDType, SampleId,
    SourceId,
};
use dag_ml_data_provider::DagMlDataProvider;
use nirs4all_io::multimodal_import::load_multimodal_files;
use nirs4all_io_core::materialize::loaders::TabularReadLimits;
use nirs4all_io_core::multimodal_import::{ImportManifest, ImportedDataset};
use nirs4all_io_dagml::SourceProvider;
use serde_json::{json, Value};

const LIMITS: TabularReadLimits = TabularReadLimits::new(1024, 1024, 100, 100, 4096);
const MAX_DECODE_BYTES: usize = 4096;

fn fixture() -> (ImportManifest, BTreeMap<String, Vec<u8>>) {
    let manifest =
        serde_json::from_str(include_str!("fixtures/imported_source/manifest.json")).unwrap();
    let files: [(&str, &[u8]); 8] = [
        (
            "metadata.csv",
            include_bytes!("fixtures/imported_source/metadata.csv"),
        ),
        (
            "weather.csv",
            include_bytes!("fixtures/imported_source/weather.csv"),
        ),
        (
            "images.csv",
            include_bytes!("fixtures/imported_source/images.csv"),
        ),
        (
            "markers.vcf",
            include_bytes!("fixtures/imported_source/markers.vcf"),
        ),
        (
            "quality.csv",
            include_bytes!("fixtures/imported_source/quality.csv"),
        ),
        ("a.png", include_bytes!("fixtures/imported_source/a.png")),
        ("b.png", include_bytes!("fixtures/imported_source/b.png")),
        ("c.png", include_bytes!("fixtures/imported_source/c.png")),
    ];
    (
        manifest,
        files
            .into_iter()
            .map(|(name, bytes)| (name.to_owned(), bytes.to_vec()))
            .collect(),
    )
}

fn projected(
    dataset: &ImportedDataset,
    source: &str,
) -> (NdTensorBlock, NdTensorBlock, Value, Value) {
    let source_id = SourceId::new(source).unwrap();
    let provider = SourceProvider::from_dataset(dataset, &source_id).unwrap();
    let envelope = provider.envelope();
    assert!(envelope.data_content_fingerprint.is_some());
    assert!(envelope.target_content_fingerprint.is_some());
    assert_eq!(
        envelope.metadata["io.dataset_schema"]["groups"][0]["column"],
        "group_id"
    );
    let data = provider
        .materialize(&CoordinatorDataMaterializationRequest {
            run_id: "mixed-import".into(),
            node_id: "witness".into(),
            input_name: "features".into(),
            phase: "fit".into(),
            variant_id: None,
            fold_id: None,
            request_id: format!("read-{source}"),
            schema_fingerprint: envelope.schema_fingerprint.clone(),
            plan_fingerprint: envelope.plan_fingerprint.clone(),
            relation_fingerprint: envelope.relation_fingerprint.clone(),
            output_representation: envelope.plan.output_representation.clone(),
            source_ids: vec![provider.source_id().clone()],
            require_relations: true,
            predict_cohort: None,
        })
        .unwrap()
        .handle
        .handle;
    let sample_ids = ["002", "010", "001"]
        .map(|id| SampleId::new(id).unwrap())
        .to_vec();
    let selection = DataView {
        sample_ids: Some(sample_ids.clone()),
        source_ids: Some(vec![source_id]),
        ..Default::default()
    };
    let view = provider.make_view(data, &selection).unwrap().handle.handle;
    let (values, validity) = provider.tensor_blocks(view).unwrap();
    assert_eq!(values.sample_ids, sample_ids);
    assert_eq!(validity.sample_ids, values.sample_ids);
    assert_eq!(validity.observation_ids, values.observation_ids);
    assert_eq!(validity.shape, values.shape);
    assert_eq!(validity.dtype, NdTensorDType::Bool);
    assert!(values.row_presence.is_none());
    assert!(validity.row_presence.is_none());

    let rows = provider.view_identity(view).unwrap().into_value().records;
    assert_eq!(
        rows.iter()
            .map(|row| row.metadata["partition"].clone())
            .collect::<Vec<_>>(),
        json!(["train", "test", "train"])
            .as_array()
            .unwrap()
            .as_slice()
    );
    assert_eq!(
        rows.iter()
            .map(|row| row.group_id.as_ref().unwrap().as_str())
            .collect::<Vec<_>>(),
        ["g1", "g2", "g1"]
    );
    let targets = provider
        .target_block(view, provider.target_id().unwrap())
        .unwrap();
    assert_eq!(targets.sample_ids, values.sample_ids);
    assert_eq!(
        targets.values,
        [json!("green"), json!("ripe"), json!("green")]
    );
    let meta = &envelope.metadata["io.import_projection"]["provenance"];
    assert_eq!(meta["target"]["classes"], json!(["ripe", "green"]));
    assert_eq!(meta["target"]["unit"], "class");
    let test = provider
        .make_view(
            data,
            &DataView {
                partition: Some("test".into()),
                ..Default::default()
            },
        )
        .unwrap()
        .handle
        .handle;
    let test_rows = provider.view_identity(test).unwrap().into_value().records;
    assert_eq!(test_rows.len(), 1);
    assert_eq!(test_rows[0].sample_id.as_str(), "010");
    assert_eq!(test_rows[0].group_id.as_ref().unwrap().as_str(), "g2");
    assert!(provider.release(test));
    let mut invalid_view = selection;
    invalid_view.columns = Some(vec!["rain".into()]);
    assert!(provider.make_view(data, &invalid_view).is_err());
    assert!(provider.release(view));
    assert!(provider.tensor_blocks(view).is_err());
    assert!(provider.release(data));
    (
        values,
        validity,
        envelope.metadata["io.dataset_schema"]["sources"][0].clone(),
        meta.clone(),
    )
}

#[test]
fn declared_mixed_import_projects_series_rgb_and_dosage_by_exact_identity() {
    let (manifest, files) = fixture();
    let dataset = load_multimodal_files(&manifest, &files, LIMITS, MAX_DECODE_BYTES).unwrap();
    assert_eq!(dataset.sample_ids, ["001", "010", "002"]);
    assert_eq!(dataset.case_id, "harvest-study");

    let (weather, weather_valid, source, provenance) = projected(&dataset, "weather");
    assert_eq!(weather.representation_id.as_str(), "series_mv");
    assert_eq!(weather.dtype, NdTensorDType::F64);
    assert_eq!(weather.shape, [3, 2, 2]);
    let expected = [
        0.0f64, 42.0, 4.0, 43.0, 20.0, 23.0, 21.0, 24.0, 0.0, 30.0, 0.0, 31.0,
    ];
    assert_eq!(
        weather.data,
        expected
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(weather_valid.data, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1]);
    let axes = &source["native_representation"]["axes"];
    assert_eq!(axes[1]["unit"], "day");
    assert_eq!(
        axes[1]["coordinate"]["values"]["values"],
        json!([-1.0, 0.0])
    );
    assert_eq!(
        axes[2]["coordinate"]["values"]["values"],
        json!(["rain", "air"])
    );
    assert_eq!(
        source["schema"]["io.variable_units"],
        json!({"rain": "mm", "air": "degC"})
    );
    assert_eq!(
        source["schema"]["io.time_reference"],
        json!({"kind": "relative_event", "event": "harvest"})
    );
    assert_eq!(
        provenance["import_provenance"]["declaration"]["study"],
        "mixed-source qualification"
    );
    assert_eq!(provenance["import_fingerprint"], dataset.fingerprint);

    let (rgb, rgb_valid, source, _) = projected(&dataset, "rgb");
    assert_eq!(rgb.representation_id.as_str(), "rgb_image");
    assert_eq!(rgb.dtype, NdTensorDType::U8);
    assert_eq!(rgb.sample_ids, weather.sample_ids);
    assert_ne!(rgb.observation_ids, weather.observation_ids);
    assert_eq!(rgb.shape, [3, 1, 2, 3]);
    assert_eq!(
        rgb.data,
        [13, 14, 15, 16, 17, 18, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]
    );
    assert_eq!(rgb_valid.data, [1; 18]);
    let channels = &source["native_representation"]["axes"][3];
    assert_eq!(
        channels["coordinate"]["values"]["values"],
        json!(["R", "G", "B"])
    );

    let (dosage, dosage_valid, source, _) = projected(&dataset, "dosage");
    assert_eq!(dosage.representation_id.as_str(), "dosage_matrix");
    assert_eq!(dosage.dtype, NdTensorDType::F32);
    assert_eq!(dosage.shape, [3, 2]);
    let expected = [1.0f32, 2.0, 2.0, 0.0, 0.0, 0.0];
    assert_eq!(
        dosage.data,
        expected
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(dosage_valid.data, [1, 1, 1, 1, 1, 0]);
    let variants = &source["native_representation"]["axes"][1];
    assert_eq!(
        variants["coordinate"]["values"]["values"],
        json!(["1:10:A:C", "1:20:G:T"])
    );
    let provenance = &source["schema"]["io.import_source_provenance"];
    assert_eq!(provenance["originalVariantIds"], json!(["rs10", "rs20"]));
    assert_eq!(provenance["variantMetadata"][1]["reference"], "G");
    assert_eq!(provenance["variantMetadata"][1]["alternate"], "T");
    assert_eq!(provenance["phasedCalls"], 1);
    assert!(provenance["warnings"][0]
        .as_str()
        .unwrap()
        .contains("phase discarded"));

    let (table, table_valid, source, _) = projected(&dataset, "quality");
    assert_eq!(table.representation_id.as_str(), "tabular_numeric");
    assert_eq!(table.dtype, NdTensorDType::F64);
    assert_eq!(table.shape, [3, 2]);
    let expected = [2.25f64, 0.0, 4.0, 0.0, 3.5, 2.0];
    assert_eq!(
        table.data,
        expected
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(table_valid.data, [1, 0, 1, 1, 1, 1]);
    assert_eq!(
        source["native_representation"]["axes"][1]["coordinate"]["values"]["values"],
        json!(["firmness", "volume"])
    );
}

#[test]
fn import_payload_identity_distinguishes_changed_data_with_the_same_name() {
    let (manifest, mut files) = fixture();
    let first = load_multimodal_files(&manifest, &files, LIMITS, MAX_DECODE_BYTES).unwrap();
    let original = std::str::from_utf8(&files["weather.csv"]).unwrap();
    let changed = original.replace("002,0,4,43", "002,0,4,44");
    files.insert("weather.csv".into(), changed.into_bytes());
    let second = load_multimodal_files(&manifest, &files, LIMITS, MAX_DECODE_BYTES).unwrap();
    assert_eq!(first.name, second.name);
    let source = SourceId::new("weather").unwrap();
    let first = SourceProvider::from_dataset(&first, &source).unwrap();
    let second = SourceProvider::from_dataset(&second, &source).unwrap();
    assert_ne!(
        first.envelope().data_content_fingerprint,
        second.envelope().data_content_fingerprint
    );
    assert_eq!(
        first.envelope().target_content_fingerprint,
        second.envelope().target_content_fingerprint
    );
}

#[test]
fn fixed_cohort_import_refuses_a_missing_source_row() {
    let (manifest, mut files) = fixture();
    files.insert(
        "images.csv".into(),
        b"sample_id,file\n010,b.png\n001,a.png\n".to_vec(),
    );
    let error = load_multimodal_files(&manifest, &files, LIMITS, MAX_DECODE_BYTES).unwrap_err();
    assert!(error.to_string().contains("source 'rgb' identity mismatch"));
}
