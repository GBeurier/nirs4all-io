// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The dataset record of IO for JavaScript. `public-dataset.mjs` passes JSON texts.
use nirs4all_io_core::public_dataset::{self, DatasetResult};
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

fn js_error(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}

fn read(text: &str) -> Result<Value, JsError> {
    serde_json::from_str(text).map_err(js_error)
}

fn write(value: DatasetResult<Value>) -> Result<String, JsError> {
    serde_json::to_string(&value.map_err(js_error)?).map_err(js_error)
}

#[wasm_bindgen(js_name = normalizeDataset, skip_typescript)]
pub fn normalize_dataset(record: &str) -> Result<String, JsError> {
    write(public_dataset::normalize_dataset(&read(record)?))
}

#[wasm_bindgen(js_name = matrixArrays, skip_typescript)]
pub fn matrix_arrays(
    record: &str,
    source: &str,
    vector: bool,
    masked: bool,
) -> Result<String, JsError> {
    let record = read(record)?;
    write(public_dataset::matrix_arrays(
        &record, source, vector, masked,
    ))
}

#[wasm_bindgen(js_name = sourceDefaults, skip_typescript)]
pub fn source_defaults(request: &str) -> Result<String, JsError> {
    write(public_dataset::source_defaults(&read(request)?))
}

#[wasm_bindgen(js_name = projectedMatrixDataset, skip_typescript)]
pub fn projected_matrix_dataset(record: &str, projections: &str) -> Result<String, JsError> {
    let projections: Vec<Value> = serde_json::from_str(projections).map_err(js_error)?;
    let projected = public_dataset::projected_matrix_dataset(&read(record)?, &projections);
    write(projected.map(|(record, provenance)| json!({"record": record, "provenance": provenance})))
}

#[wasm_bindgen(js_name = publicSourceSchema, skip_typescript)]
pub fn public_source_schema(record: &str, source: &str) -> Result<String, JsError> {
    write(public_dataset::public_source_schema(&read(record)?, source))
}

#[wasm_bindgen(js_name = compatibleSourceSchemas, skip_typescript)]
pub fn compatible_source_schemas(current: &str, saved: &str) -> Result<String, JsError> {
    let (current, saved) = (read(current)?, read(saved)?);
    write(public_dataset::compatible_source_schemas(&current, &saved))
}

#[wasm_bindgen(js_name = canonicalSourceSchema, skip_typescript)]
pub fn canonical_source_schema(schema: &str) -> Result<String, JsError> {
    write(public_dataset::canonical_source_schema(&read(schema)?))
}

#[wasm_bindgen(js_name = u07Sources, skip_typescript)]
pub fn u07_sources(record: &str) -> Result<String, JsError> {
    write(public_dataset::u07_sources(&read(record)?))
}

#[wasm_bindgen(js_name = multimodalRuntimeInput, skip_typescript)]
pub fn multimodal_runtime_input(record: &str) -> Result<String, JsError> {
    write(public_dataset::multimodal_runtime_input(&read(record)?))
}

#[wasm_bindgen(js_name = datasetContentBytes, skip_typescript)]
pub fn dataset_content_bytes(record: &str) -> Result<Vec<u8>, JsError> {
    public_dataset::dataset_content_bytes(&read(record)?).map_err(js_error)
}

#[wasm_bindgen(js_name = canonicalContentBytes, skip_typescript)]
pub fn canonical_content_bytes(value: &str) -> Result<Vec<u8>, JsError> {
    public_dataset::canonical_content_bytes(&read(value)?).map_err(js_error)
}

#[wasm_bindgen(js_name = metadataNumber, skip_typescript)]
pub fn metadata_number(value: &str) -> Result<f64, JsError> {
    public_dataset::metadata_number(&read(value)?).map_err(js_error)
}
