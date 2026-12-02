// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::collections::BTreeMap;

use js_sys::{Array, Function, Reflect, Uint8Array};
use nirs4all_io_core::materialize::loaders::TabularReadLimits;
use nirs4all_io_core::multimodal_import::file_manifest::{
    assemble_file_manifest, file_decode_requests, FileManifest, FilePayload,
};
use nirs4all_io_core::multimodal_import::{
    assemble_multimodal_files as assemble_core, multimodal_decode_requests, DecodedAsset,
    ImportManifest,
};
use serde_json::Value;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

use crate::envi::{error_message, read_hyperspectral};
use crate::{canonical_json, float64_array, get, js_err, refuse_envi_files, to_js, WasmFile};

/// Explicit multimodal file profile. IO parses declarations/CSV and aligns IDs;
/// the supplied synchronous Formats owner callback decodes non-spectral bytes.
#[wasm_bindgen(js_name = assembleMultimodalFiles, skip_typescript)]
pub fn assemble_multimodal_files(
    manifest_json: &str,
    files: JsValue,
    decode: &js_sys::Function,
    max_decoded_bytes: u32,
) -> Result<JsValue, JsError> {
    let manifest: ImportManifest = parse_manifest(manifest_json)?;
    let raw = named_files(files, max_decoded_bytes)?;
    let limits = tabular_limits(max_decoded_bytes);
    refuse_envi_files(
        raw.iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice())),
    )?;
    let requests = multimodal_decode_requests(&manifest, &raw, limits)
        .map_err(|error| JsError::new(&error.message))?;
    let decoded = decode_assets(requests, &raw, decode, max_decoded_bytes)?;
    let mut assembled = assemble_core(&manifest, &raw, &decoded, limits).map_err(js_error)?;
    // Send the scientific payload across once as typed arrays. Keep descriptors
    // on the ordinary object path so their public shape remains stable.
    let buffers: Vec<_> = assembled
        .sources
        .iter_mut()
        .map(|source| {
            (
                std::mem::take(&mut source.data),
                std::mem::take(&mut source.validity),
            )
        })
        .collect();
    let target_json = assembled.target["values"].take();
    let target_values = target_json
        .as_array()
        .ok_or_else(|| JsError::new("assembled target values are absent"))?
        .iter()
        .map(|value| {
            value
                .as_f64()
                .ok_or_else(|| JsError::new("assembled target must be numeric"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let object = to_js(
        &serde_json::to_value(&assembled).map_err(|error| JsError::new(&error.to_string()))?,
    )?;
    let sources = get(&object, "sources")?;
    for (index, (data, validity)) in buffers.into_iter().enumerate() {
        let target = Reflect::get_u32(&sources, index as u32).map_err(js_err)?;
        Reflect::set(&target, &"data".into(), &float64_array(&data)).map_err(js_err)?;
        Reflect::set(
            &target,
            &"validity".into(),
            &Uint8Array::from(validity.as_slice()),
        )
        .map_err(js_err)?;
    }
    let target = get(&object, "target")?;
    Reflect::set(&target, &"values".into(), &float64_array(&target_values)).map_err(js_err)?;
    Ok(object)
}

fn parse_manifest<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, JsError> {
    canonical_json::parse_json_value(text)
        .and_then(serde_json::from_value)
        .map_err(js_error)
}

fn tabular_limits(max_bytes: u32) -> TabularReadLimits {
    let budget = u64::from(max_bytes);
    TabularReadLimits::new(budget, budget, budget, budget, budget / 8)
}

fn named_files(files: JsValue, max_bytes: u32) -> Result<BTreeMap<String, Vec<u8>>, JsError> {
    if max_bytes == 0 {
        return Err(JsError::new("host decode budget must be positive"));
    }
    let array: Array = files
        .dyn_into()
        .map_err(|_| JsError::new("named files must be an array"))?;
    let mut remaining = max_bytes;
    for entry in array.iter() {
        let bytes: Uint8Array = get(&entry, "bytes")?
            .dyn_into()
            .map_err(|_| JsError::new("named file bytes must be a Uint8Array"))?;
        remaining = remaining
            .checked_sub(bytes.length())
            .ok_or_else(|| JsError::new("multimodal input exceeds host byte budget"))?;
    }
    let inputs: Vec<WasmFile> = serde_wasm_bindgen::from_value(array.into()).map_err(js_error)?;
    let mut raw = BTreeMap::new();
    for file in inputs {
        if file.name.is_empty() || raw.insert(file.name, file.bytes).is_some() {
            return Err(JsError::new(
                "named input files must be nonempty and unique",
            ));
        }
    }
    Ok(raw)
}

fn decode_assets(
    requests: Vec<(String, String)>,
    raw: &BTreeMap<String, Vec<u8>>,
    decode: &Function,
    max_bytes: u32,
) -> Result<BTreeMap<String, DecodedAsset>, JsError> {
    let mut decoded = BTreeMap::new();
    let mut remaining = max_bytes as usize;
    for (name, profile) in requests {
        let bytes = raw
            .get(&name)
            .ok_or_else(|| JsError::new(&format!("declared file '{name}' is missing")))?;
        let array = Uint8Array::from(bytes.as_slice());
        let result = decode
            .call3(
                &JsValue::NULL,
                &profile.into(),
                &array,
                &(remaining as u32).into(),
            )
            .map_err(|error| {
                JsError::new(&format!(
                    "Formats decode failed for '{name}': {}",
                    error_message(&error)
                ))
            })?;
        let asset: DecodedAsset = serde_wasm_bindgen::from_value(result).map_err(js_error)?;
        remaining = asset
            .decoded_bytes()
            .and_then(|bytes| remaining.checked_sub(bytes))
            .ok_or_else(|| JsError::new("aggregate decoded payloads exceed host byte budget"))?;
        decoded.insert(name, asset);
    }
    Ok(decoded)
}

fn js_error(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}

/// Validate a file-backed v2 declaration and return canonical JSON for replay.
#[wasm_bindgen(js_name = normalizeFileManifest, skip_typescript)]
pub fn normalize_file_manifest(text: &str) -> Result<String, JsError> {
    FileManifest::from_json(text)
        .and_then(|manifest| manifest.canonical_json())
        .map_err(js_error)
}

/// Materialize file-backed v2 using owner byte and hyperspectral decoders.
#[wasm_bindgen(js_name = assembleFileManifest, skip_typescript)]
pub fn assemble_file_manifest_wasm(
    text: &str,
    files: JsValue,
    decode: &Function,
    decode_hyperspectral: &Function,
    max_bytes: u32,
) -> Result<JsValue, JsError> {
    let manifest = FileManifest::from_json(text).map_err(js_error)?;
    let raw = named_files(files, max_bytes)?;
    let limits = tabular_limits(max_bytes);
    refuse_envi_files(
        raw.iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice())),
    )?;
    let requests = file_decode_requests(&manifest, &raw, limits).map_err(js_error)?;
    let decoded = decode_assets(requests, &raw, decode, max_bytes)?;
    let mut dataset = assemble_file_manifest(
        &manifest,
        &raw,
        &decoded,
        limits,
        max_bytes as usize,
        |declaration, remaining| read_hyperspectral(declaration, decode_hyperspectral, remaining),
    )
    .map_err(js_error)?;
    // Keep dense outputs out of the intermediate JSON string. Typed table
    // integers are restored from their exact Rust values after serialization.
    let dense_buffers: Vec<_> = dataset
        .sources
        .iter_mut()
        .map(|source| match &mut source.payload {
            FilePayload::Dense { source } => Some((
                std::mem::take(&mut source.data),
                std::mem::take(&mut source.validity),
            )),
            _ => None,
        })
        .collect();
    let result = to_js(&serde_json::to_value(&dataset).map_err(js_error)?)?;
    let outputs = get(&result, "sources")?;
    for (index, (source, dense)) in dataset.sources.iter().zip(dense_buffers).enumerate() {
        let output = Reflect::get_u32(&outputs, index as u32).map_err(js_err)?;
        let payload = get(&output, "payload")?;
        match &source.payload {
            FilePayload::Dense { .. } => {
                let data = get(&payload, "source")?;
                let (values, validity) = dense.expect("dense payload was detached");
                Reflect::set(&data, &"data".into(), &float64_array(&values)).map_err(js_err)?;
                Reflect::set(
                    &data,
                    &"validity".into(),
                    &Uint8Array::from(validity.as_slice()),
                )
                .map_err(js_err)?;
            }
            FilePayload::Typed { columns } => {
                let output_columns = get(&payload, "columns")?;
                for (column_index, column) in columns.iter().enumerate() {
                    let output_column =
                        Reflect::get_u32(&output_columns, column_index as u32).map_err(js_err)?;
                    crate::restore_wide_integers(&get(&output_column, "values")?, &column.values)?;
                }
            }
            FilePayload::Ragged { .. } => {}
            FilePayload::Hyperspectral { regions } => {
                let outputs = get(&payload, "regions")?;
                for (index, region) in regions.iter().enumerate() {
                    let object = Reflect::get_u32(&outputs, index as u32).map_err(js_err)?;
                    region.attach_buffers(&object)?;
                }
            }
        }
    }
    Ok(result)
}
