// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use std::collections::BTreeMap;

use js_sys::{Array, Function, Object, Reflect, Uint8Array};
use nirs4all_formats::SpectralRecord;
use nirs4all_io_core::materialize::envi::ENVI_CUBE_FORMAT;
use nirs4all_io_core::materialize::envi_region::{
    pack_envi_voxels, verify_envi_inputs, EnviRegionRecipe,
};
use serde_json::json;
use wasm_bindgen::prelude::*;

use crate::{canonical_json, to_js, WasmFile};

/// Validate a portable ENVI source declaration and return canonical JSON.
#[wasm_bindgen(js_name = normalizeEnviRegionRecipe, skip_typescript)]
pub fn normalize_envi_region_recipe(recipe_json: &str) -> Result<String, JsError> {
    EnviRegionRecipe::from_json(recipe_json)
        .and_then(|recipe| recipe.canonical_json())
        .map_err(js_error)
}

/// Normalize the opt-in v3 packed dataset without narrowing JSON integers in JS.
#[wasm_bindgen(js_name = normalizeMaskedRaggedDataset, skip_typescript)]
pub fn normalize_masked_ragged_dataset(record_json: &str) -> Result<String, JsError> {
    let value = canonical_json::parse_json_value(record_json).map_err(js_error)?;
    let mut result = nirs4all_io_core::public_dataset::normalize_masked_ragged_dataset(&value)
        .map_err(js_error)?;
    result.sort_all_objects();
    serde_json::to_string(&result).map_err(js_error)
}

/// Replay explicitly bound ENVI regions via the released Formats openWithSidecars API.
#[wasm_bindgen(js_name = assembleEnviRegions, skip_typescript)]
pub fn assemble_envi_regions(
    recipe_json: &str,
    files: JsValue,
    open_with_sidecars: &Function,
    max_bytes: u32,
) -> Result<JsValue, JsError> {
    let recipe = EnviRegionRecipe::from_json(recipe_json).map_err(js_error)?;
    let named: Vec<WasmFile> = serde_wasm_bindgen::from_value(files).map_err(js_error)?;
    let mut inputs = BTreeMap::new();
    for file in named {
        if file.name.is_empty() || inputs.insert(file.name, file.bytes).is_some() {
            return Err(JsError::new(
                "named ENVI inputs must be nonempty and unique",
            ));
        }
    }
    recipe
        .validate_bound_files(&inputs, max_bytes as usize)
        .map_err(js_error)?;
    let output = to_js(&json!({
        "sourceId": recipe.source_id,
        "recipeJson": recipe.canonical_json().map_err(js_error)?,
    }))?;
    let regions = Array::new();
    for declaration in recipe.regions {
        let payload = declaration
            .payload
            .rsplit('/')
            .next()
            .expect("validated file name");
        let binary = Uint8Array::from(inputs[&declaration.payload].as_slice());
        let entry = Array::of2(&JsValue::from_str(payload), &binary);
        let sidecars = Object::from_entries(&Array::of1(&entry))
            .map_err(|_| JsError::new("cannot bind the named ENVI companion"))?;
        let window = declaration.window;
        let options = to_js(&json!({
            "single_record": true,
            "rows": [window.row_start, window.row_end],
            "cols": [window.col_start, window.col_end],
        }))?;
        let header = Uint8Array::from(inputs[&declaration.header].as_slice());
        let arguments = Array::of4(
            &declaration.header.clone().into(),
            &header,
            &sidecars,
            &options,
        );
        let raw_records =
            Reflect::apply(open_with_sidecars, &JsValue::NULL, &arguments).map_err(|error| {
                JsError::new(&format!(
                    "ENVI sample `{}`: {}",
                    declaration.sample_id,
                    Reflect::get(&error, &JsValue::from_str("message"))
                        .ok()
                        .and_then(|message| message.as_string())
                        .unwrap_or_else(|| format!("{error:?}")),
                ))
            })?;
        let mut records: Vec<SpectralRecord> =
            serde_wasm_bindgen::from_value(raw_records).map_err(js_error)?;
        let record = records
            .pop()
            .filter(|record| {
                records.is_empty()
                    && record.provenance.format == ENVI_CUBE_FORMAT
                    && record.signals.len() == 1
            })
            .ok_or_else(|| JsError::new("Formats did not return one dense ENVI record"))?;
        let owner_hashes = record
            .provenance
            .sources
            .iter()
            .map(|file| file.sha256.as_str())
            .collect::<Vec<_>>();
        verify_envi_inputs(
            &inputs[&declaration.header],
            &inputs[&declaration.payload],
            &owner_hashes,
        )
        .map_err(js_error)?;
        let mut signal = record
            .signals
            .into_values()
            .next()
            .filter(|signal| signal.dims == ["row", "col", "x"])
            .ok_or_else(|| {
                JsError::new("Formats did not return an ENVI height/width/band signal")
            })?;
        let shape: [usize; 3] = signal
            .shape
            .try_into()
            .map_err(|_| JsError::new("Formats returned an ENVI signal with an unexpected rank"))?;
        let rows = signal
            .coords
            .remove("row")
            .ok_or_else(|| JsError::new("ENVI row coordinates are missing"))?;
        let columns = signal
            .coords
            .remove("col")
            .ok_or_else(|| JsError::new("ENVI column coordinates are missing"))?;
        window
            .validate_geometry(shape, &rows.values, &columns.values)
            .map_err(js_error)?;
        let storage = pack_envi_voxels(
            record
                .metadata
                .get("envi")
                .and_then(|envi| envi["data_type"].as_u64()),
            &record.provenance.warnings,
            shape,
            signal.values,
        )
        .map_err(js_error)?;
        let region = to_js(&json!({
            "sampleId": declaration.sample_id, "shape": shape,
            "origin": [window.row_start, window.col_start], "dtype": storage.dtype,
            "rows": rows, "columns": columns, "bands": signal.axis,
            "metadata": record.metadata, "provenance": record.provenance,
        }))?;
        set(
            &region,
            "values",
            &Uint8Array::from(storage.values.as_slice()),
        )?;
        set(
            &region,
            "validity",
            &Uint8Array::from(storage.validity.as_slice()),
        )?;
        regions.push(&region);
    }
    set(&output, "regions", &regions)?;
    Ok(output)
}

fn set(object: &JsValue, key: &str, value: &JsValue) -> Result<(), JsError> {
    if Reflect::set(object, &JsValue::from_str(key), value)
        .map_err(|_| JsError::new(&format!("cannot write ENVI property `{key}`")))?
    {
        Ok(())
    } else {
        Err(JsError::new(&format!("cannot write ENVI property `{key}`")))
    }
}

fn js_error(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}
