// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use std::collections::BTreeMap;

use js_sys::{Array, Function, Object, Reflect, Uint8Array};
use nirs4all_formats::{Provenance, SpectralAxis, SpectralRecord};
use nirs4all_io_core::materialize::envi::ENVI_CUBE_FORMAT;
use nirs4all_io_core::materialize::envi_region::{
    pack_envi_voxels, verify_envi_inputs, EnviCubeDType, EnviRegionDeclaration, EnviRegionRecipe,
};
use nirs4all_io_core::multimodal_import::file_manifest::BoundEnvi;
use nirs4all_io_core::SpecError;
use serde::Serialize;
use serde_json::{json, Value};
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
                    error_message(&error),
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
        regions.push(&BrowserRegion::new(declaration, record, None)?.into_js()?);
    }
    set(&output, "regions", &regions)?;
    Ok(output)
}

/// Replay an ENVI declaration with the host's immutable range-backed decoder.
#[wasm_bindgen(js_name = assembleEnviRegionRanges, skip_typescript)]
pub fn assemble_envi_region_ranges(
    recipe_json: &str,
    read_window: &Function,
    max_bytes: u32,
) -> Result<JsValue, JsError> {
    let recipe = EnviRegionRecipe::from_json(recipe_json).map_err(js_error)?;
    let bound = read_region_ranges(&recipe, read_window, max_bytes as usize).map_err(js_error)?;
    let output = to_js(&json!({
        "sourceId": recipe.source_id,
        "recipeJson": recipe.canonical_json().map_err(js_error)?,
        "fileSha256": bound.file_sha256,
    }))?;
    let regions = Array::new();
    for region in bound.regions {
        regions.push(&region.into_js()?);
    }
    set(&output, "regions", &regions)?;
    Ok(output)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BrowserRegion {
    sample_id: String,
    shape: [usize; 3],
    origin: [u32; 2],
    dtype: EnviCubeDType,
    rows: SpectralAxis,
    columns: SpectralAxis,
    bands: SpectralAxis,
    metadata: BTreeMap<String, Value>,
    provenance: Provenance,
    #[serde(skip_serializing_if = "Option::is_none")]
    calibration: Option<Value>,
    #[serde(skip)]
    values: Vec<u8>,
    #[serde(skip)]
    validity: Vec<u8>,
}

impl BrowserRegion {
    fn new(
        declaration: EnviRegionDeclaration,
        mut record: SpectralRecord,
        calibration: Option<Value>,
    ) -> Result<Self, JsError> {
        if record.provenance.format != ENVI_CUBE_FORMAT || record.signals.len() != 1 {
            return Err(JsError::new("Formats did not return one dense ENVI record"));
        }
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
        let window = declaration.window;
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
        if let Some(value) = &calibration {
            record
                .metadata
                .insert("io_envi_calibration".into(), value.clone());
        }
        Ok(Self {
            sample_id: declaration.sample_id,
            shape,
            origin: [window.row_start, window.col_start],
            dtype: storage.dtype,
            rows,
            columns,
            bands: signal.axis,
            metadata: record.metadata,
            provenance: record.provenance,
            calibration,
            values: storage.values,
            validity: storage.validity,
        })
    }

    pub(crate) fn attach_buffers(&self, object: &JsValue) -> Result<(), JsError> {
        set(object, "values", &Uint8Array::from(self.values.as_slice()))?;
        set(
            object,
            "validity",
            &Uint8Array::from(self.validity.as_slice()),
        )
    }

    fn into_js(self) -> Result<JsValue, JsError> {
        let object = to_js(&serde_json::to_value(&self).map_err(js_error)?)?;
        self.attach_buffers(&object)?;
        Ok(object)
    }
}

/// Upper bound for simultaneously held voxel data across the Formats/IO WASM
/// boundary. This covers the owner f64 buffers, typed output and validity.
const MAX_BYTES_PER_VOXEL: usize = 32;

pub(crate) fn read_region_ranges(
    recipe: &EnviRegionRecipe,
    read_window: &Function,
    budget: usize,
) -> Result<BoundEnvi<BrowserRegion>, SpecError> {
    let error = |message: &str| SpecError::new(message);
    let mut regions = Vec::new();
    let mut file_sha256 = BTreeMap::new();
    let mut decoded_bytes: usize = 0;
    for declaration in &recipe.regions {
        let remaining = budget.saturating_sub(decoded_bytes);
        if remaining == 0 {
            return Err(error("ENVI region outputs exceed the host byte budget"));
        }
        let js_window = serde_wasm_bindgen::to_value(&declaration.window)
            .map_err(|cause| SpecError::new(cause.to_string()))?;
        let response = Reflect::apply(
            read_window,
            &JsValue::NULL,
            &Array::of4(
                &JsValue::from_str(&declaration.header),
                &JsValue::from_str(&declaration.payload),
                &js_window,
                &JsValue::from((remaining / MAX_BYTES_PER_VOXEL) as u32),
            ),
        )
        .map_err(|cause| {
            SpecError::new(format!(
                "ENVI sample `{}`: {}",
                declaration.sample_id,
                error_message(&cause)
            ))
        })?;
        let record: SpectralRecord =
            serde_wasm_bindgen::from_value(crate::get(&response, "record").map_err(owner_error)?)
                .map_err(|cause| SpecError::new(cause.to_string()))?;
        let calibration: Value = serde_wasm_bindgen::from_value(
            crate::get(&response, "calibration").map_err(owner_error)?,
        )
        .map_err(|cause| SpecError::new(cause.to_string()))?;
        let sources = &record.provenance.sources;
        match sources.as_slice() {
            [header, payload]
                if header.path == declaration.header
                    && header.role == "header"
                    && payload.path == declaration.payload
                    && payload.role == "binary" =>
            {
                for file in [header, payload] {
                    if file.sha256.len() != 64
                        || !file
                            .sha256
                            .bytes()
                            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                    {
                        return Err(error("Formats returned an invalid ENVI SHA-256"));
                    }
                    if file_sha256
                        .get(&file.path)
                        .is_some_and(|known| known != &file.sha256)
                    {
                        return Err(error(
                            "Formats returned different bytes for the same ENVI binding",
                        ));
                    }
                    file_sha256.insert(file.path.clone(), file.sha256.clone());
                }
            }
            _ => {
                return Err(error(
                    "Formats provenance does not match the declared ENVI bindings",
                ))
            }
        }
        let region = BrowserRegion::new(declaration.clone(), record, Some(calibration))
            .map_err(owner_error)?;
        if region.validity.len() > remaining / MAX_BYTES_PER_VOXEL {
            return Err(error("ENVI window exceeds the host voxel budget"));
        }
        decoded_bytes = decoded_bytes
            .checked_add(region.values.len())
            .and_then(|bytes| bytes.checked_add(region.validity.len()))
            .ok_or_else(|| error("ENVI decoded byte count overflow"))?;
        regions.push(region);
    }
    Ok(BoundEnvi {
        regions,
        decoded_bytes,
        file_sha256,
    })
}

pub(crate) fn error_message(error: &JsValue) -> String {
    error
        .as_string()
        .or_else(|| {
            Reflect::get(error, &JsValue::from_str("message"))
                .ok()?
                .as_string()
        })
        .unwrap_or_else(|| format!("{error:?}"))
}

fn owner_error(cause: JsError) -> SpecError {
    SpecError::new(error_message(&cause.into()))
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
