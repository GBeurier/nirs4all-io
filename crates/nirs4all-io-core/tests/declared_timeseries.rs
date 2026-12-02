// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::collections::BTreeMap;

use nirs4all_io_core::materialize::loaders::TabularReadLimits;
use nirs4all_io_core::multimodal_import::{
    assemble_multimodal_files, multimodal_decode_requests, ImportManifest,
};
use serde_json::{json, Value};

const LIMITS: TabularReadLimits = TabularReadLimits::new(1024, 1024, 100, 100, 4096);

fn manifest() -> Value {
    json!({
        "schema": "nirs4all.multimodal-import.v1",
        "caseId": "timeseries",
        "name": "weather",
        "metadata": {"file":"metadata.csv", "sampleId":"id", "target":"y", "targetUnit":"g"},
        "sources": [{
            "id": "weather",
            "label": "Weather",
            "file": "measurements.csv",
            "modality": "timeseries",
            "profile": "timeseries_csv",
            "sampleId": "id",
            "time": "time",
            "features": ["rain", "air"],
            "axis": {"values": [-1, 0], "unit": "day", "kind": "time"}
        }]
    })
}

fn files() -> BTreeMap<String, Vec<u8>> {
    BTreeMap::from([
        ("metadata.csv".into(), b"id,y\na,1\n".to_vec()),
        (
            "measurements.csv".into(),
            b"id,time,rain,air\na,0,NA,31\na,-1,0,30\n".to_vec(),
        ),
    ])
}

fn assemble(declaration: Value) -> Value {
    let declaration: ImportManifest = serde_json::from_value(declaration).unwrap();
    serde_json::to_value(
        assemble_multimodal_files(&declaration, &files(), &BTreeMap::new(), LIMITS).unwrap(),
    )
    .unwrap()
}

#[test]
fn weather_reference_and_per_variable_units_survive_materialization() {
    let mut document = manifest();
    let legacy = assemble(document.clone());
    assert!(legacy["sources"][0].get("variableUnits").is_none());
    assert!(legacy["sources"][0].get("timeReference").is_none());
    document["sources"][0]["variableUnits"] = json!({"air": "degC"});
    document["sources"][0]["timeReference"] = json!({"kind": "relative_event", "event": "harvest"});
    let relative = assemble(document.clone());
    let source = &relative["sources"][0];
    assert_eq!(source["featureNames"], json!(["rain", "air"]));
    assert_eq!(source["variableUnits"], json!({"air": "degC"}));
    assert_eq!(
        source["timeReference"],
        document["sources"][0]["timeReference"]
    );
    assert_eq!(source["data"], json!([0.0, 30.0, 0.0, 31.0]));
    assert_eq!(source["validity"], json!([1, 1, 0, 1]));
    assert_ne!(relative["fingerprint"], legacy["fingerprint"]);

    document["sources"][0]["timeReference"] = json!({"kind": "unix_epoch_utc"});
    document["sources"][0]["axis"]["unit"] = json!("s");
    let epoch = assemble(document);
    assert_eq!(
        epoch["sources"][0]["timeReference"],
        json!({"kind": "unix_epoch_utc"})
    );
    assert_ne!(epoch["fingerprint"], relative["fingerprint"]);
}

#[test]
fn weather_metadata_must_be_applicable_and_correctly_labelled() {
    let check = |field: &str, value: Value, message: &str| {
        let mut input = manifest();
        input["sources"][0][field] = value;
        let manifest = serde_json::from_value(input).unwrap();
        let error = multimodal_decode_requests(&manifest, &files(), LIMITS).unwrap_err();
        assert!(error.message.contains(message), "{}", error.message);
    };
    check("variableUnits", json!({"Rain": "mm"}), "unknown variable");
    check("variableUnits", json!({"rain": " "}), "blank unit");
    check(
        "timeReference",
        json!({"kind": "relative_event", "event": ""}),
        "blank timeReference",
    );
    check(
        "timeReference",
        json!({"kind": "unix_epoch_utc"}),
        "time axis unit 's'",
    );

    let mut input = manifest();
    input["sources"][0]["timeReference"] = json!({"kind": "unix_epoch_utc", "offset": 1});
    assert!(serde_json::from_value::<ImportManifest>(input).is_err());
}
