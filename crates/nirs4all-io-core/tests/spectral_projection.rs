// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use nirs4all_io_core::public_dataset::{
    dataset_content_bytes, materialize_spectral_projection, normalize_dataset, public_source_schema,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn input() -> Value {
    json!({
        "schema": "nirs4all.dataset.v2", "schema_version": 2,
        "origin_ids": ["origin-a", "origin-b", "origin-c", "origin-c"],
        "fold_ids": [null, "fit-fold", null, null],
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "spectral",
            "sample_ids": ["a", "b", "c", "d"],
            "groups": {"dtype": "<U2", "shape": [4], "values": ["g1", "g2", "g3", "g3"]},
            "independent_unit_ids": ["u1", "u2", "u3", "u3"],
            "repetition_ids": ["r1", "r1", "r1", "r2"],
            "partitions": {"dtype": "<U7", "shape": [4], "values": ["predict", "train", "predict", "predict"]},
            "y": null,
            "sources": [{
                "name": "nir", "sample_ids": ["b", "d", "c", "a"], "representation_id": "signal_1d",
                "axes": ["sample", "wavelength"], "feature_names": ["a", "b", "c", "d"],
                "axis_units": {"wavelength": "cm^-1"},
                "axis_coordinates": {"wavelength": [4000, 4200, 4500, 5600]},
                "array": {"dtype": "float64", "shape": [4, 4], "values": [
                    [101.0, 104.0, 108.0, 112.0], [31.0, 34.0, 38.0, 42.0],
                    [21.0, 24.0, 28.0, 32.0], [1.0, 4.0, 8.0, 12.0]
                ]}
            }]
        }
    })
}

fn projection() -> Value {
    json!({
        "source_id": "nir", "sample_ids": ["d", "a", "c"], "axis_unit": "cm^-1",
        "axis_coordinates": [4000, 4250, 5600],
        "array": {"dtype": "float64", "shape": [3, 3], "values": [
            [31.0, 34.666666666666664, 42.0],
            [1.0, 4.666666666666667, 12.0],
            [21.0, 24.666666666666668, 32.0]
        ]}
    })
}

#[test]
fn a_projection_keeps_the_metadata_of_its_rows() {
    let project = |record: &Value| {
        materialize_spectral_projection(record, "nir", "predict", &projection()).unwrap()
    };
    let mut source = input();
    let (_, without) = project(&source);
    source["dataset"]["metadata"] = json!({"site": ["north", "south", null, "west"]});
    let (result, with) = project(&source);
    assert_eq!(
        result["dataset"]["metadata"],
        json!({"site": ["north", null, "west"]})
    );
    let relations = "output_relation_fingerprint";
    assert_ne!(with[relations], without[relations]);
}

#[test]
fn materializes_explicit_grid_and_keeps_ordered_apply_relations() {
    let source = input();
    let (result, evidence) =
        materialize_spectral_projection(&source, "nir", "predict", &projection()).unwrap();
    let expected = json!({
        "schema": "nirs4all.dataset.v2", "schema_version": 2,
        "origin_ids": ["origin-a", "origin-c", "origin-c"], "fold_ids": [null, null, null],
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "spectral",
            "sample_ids": ["a", "c", "d"],
            "groups": {"dtype": "<U2", "shape": [3], "values": ["g1", "g3", "g3"]},
            "independent_unit_ids": ["u1", "u3", "u3"],
            "repetition_ids": ["r1", "r1", "r2"],
            "partitions": {"dtype": "<U7", "shape": [3], "values": ["predict", "predict", "predict"]},
            "y": null,
            "sources": [{
                "name": "nir", "sample_ids": ["a", "c", "d"], "representation_id": "signal_1d",
                "axes": ["sample", "wavelength"], "feature_names": null,
                "axis_units": {"wavelength": "cm^-1"},
                "axis_coordinates": {"wavelength": [4000, 4250, 5600]},
                "array": {"dtype": "float64", "shape": [3, 3], "values": [
                    [1.0, 4.666666666666667, 12.0],
                    [21.0, 24.666666666666668, 32.0],
                    [31.0, 34.666666666666664, 42.0]
                ]}
            }]
        }
    });
    let bytes = dataset_content_bytes(&expected).unwrap();
    assert_eq!(result, normalize_dataset(&expected).unwrap());
    assert_eq!(dataset_content_bytes(&result).unwrap(), bytes);
    assert_eq!(
        evidence["output_content_fingerprint"],
        format!("{:x}", Sha256::digest(bytes))
    );
    assert_eq!(
        evidence["output_source_schema"],
        public_source_schema(&expected, "nir").unwrap()
    );

    let mut reordered = projection();
    reordered["sample_ids"].as_array_mut().unwrap().reverse();
    reordered["array"]["values"]
        .as_array_mut()
        .unwrap()
        .reverse();
    assert_eq!(
        materialize_spectral_projection(&source, "nir", "predict", &reordered).unwrap(),
        (result, evidence.clone())
    );
    reordered["axis_coordinates"][1] = json!(4200);
    let (_, changed) =
        materialize_spectral_projection(&source, "nir", "predict", &reordered).unwrap();
    assert_ne!(
        evidence["output_source_schema_fingerprint"],
        changed["output_source_schema_fingerprint"]
    );
    assert_ne!(
        evidence["output_content_fingerprint"],
        changed["output_content_fingerprint"]
    );
    assert_eq!(
        evidence["output_relation_fingerprint"],
        changed["output_relation_fingerprint"]
    );
}

#[test]
fn refuses_non_cohort_ids_and_invalid_spectral_contracts() {
    let source = input();
    for (field, invalid) in [
        ("source_id", json!("wrong")),
        ("sample_ids", json!(["b", "a", "c"])),
        ("sample_ids", json!(["d", "a", "a"])),
        ("sample_ids", json!(["a", "c"])),
        ("axis_coordinates", json!([4000, 4250])),
        ("axis_coordinates", json!([3999, 4250, 5600])),
        ("axis_coordinates", json!([5600, 4250, 4000])),
        ("axis_unit", json!("nm")),
    ] {
        let mut bad = projection();
        bad[field] = invalid;
        assert!(
            materialize_spectral_projection(&source, "nir", "predict", &bad).is_err(),
            "{field}: {}",
            bad[field]
        );
    }

    let mut bad = projection();
    bad["array"]["values"][0][0] = Value::Null;
    assert!(materialize_spectral_projection(&source, "nir", "predict", &bad).is_err());
    let mut incomplete = source.clone();
    incomplete["dataset"]["sources"][0]["presence_mask"] =
        json!({"dtype":"bool","shape":[4],"values":[true,false,true,true]});
    assert!(materialize_spectral_projection(&incomplete, "nir", "predict", &projection()).is_err());
    assert!(materialize_spectral_projection(&source, "nir", "train", &projection()).is_err());
}

#[test]
fn retains_held_out_targets_and_masks() {
    let mut source = input();
    let dataset = &mut source["dataset"];
    dataset["partitions"]["values"] = json!(["test", "train", "test", "test"]);
    dataset["y"] =
        json!({"dtype":"float64","shape":[4,2],"values":[[1.,2.],[3.,4.],[5.,6.],[7.,8.]]});
    dataset["target_mask"] = json!({"dtype":"bool","shape":[4,2],"values":[[true,false],[true,true],[false,true],[true,true]]});
    let (result, _) =
        materialize_spectral_projection(&source, "nir", "test", &projection()).unwrap();
    assert_eq!(
        result["dataset"]["target_mask"]["values"],
        json!([[true, false], [false, true], [true, true]])
    );
    assert_eq!(
        result["dataset"]["y"]["values"],
        json!([[1., 0.], [0., 6.], [7., 8.]])
    );
}

#[test]
fn expands_grid_using_declared_float32_storage() {
    let source = input();
    let mut expanded = projection();
    expanded["axis_coordinates"] = json!([4000, 4100, 4200, 4500, 5600]);
    expanded["array"] = json!({"dtype":"float32","shape":[3,5],"values":[
        [31.,32.5,34.,38.,42.],
        [1.23456789,2.5,4.,8.,12.],
        [21.,22.5,24.,28.,32.]
    ]});
    let (result, evidence) =
        materialize_spectral_projection(&source, "nir", "predict", &expanded).unwrap();
    let spectral = &result["dataset"]["sources"][0];
    assert_eq!(spectral["array"]["shape"], json!([3, 5]));
    assert_eq!(spectral["array"]["dtype"], json!("float32"));
    assert_eq!(
        spectral["array"]["values"][0],
        json!([1.2345679_f32 as f64, 2.5, 4., 8., 12.])
    );

    let mut other_unit = source;
    other_unit["dataset"]["sources"][0]["axis_units"]["wavelength"] = json!("nm");
    expanded["axis_unit"] = json!("nm");
    let (_, changed) =
        materialize_spectral_projection(&other_unit, "nir", "predict", &expanded).unwrap();
    assert_ne!(
        evidence["output_source_schema_fingerprint"],
        changed["output_source_schema_fingerprint"]
    );
}
