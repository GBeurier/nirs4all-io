// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use std::collections::{BTreeMap, BTreeSet};

use js_sys::{Array, Function, Object, Reflect, Uint8Array};
use nirs4all_formats::{Provenance, SpectralAxis, SpectralRecord};
use nirs4all_io_core::materialize::envi::ENVI_CUBE_FORMAT;
use nirs4all_io_core::materialize::envi_region::{
    envi_profile, pack_envi_voxels, verify_envi_inputs, EnviRegionDeclaration, EnviRegionRecipe,
};
use nirs4all_io_core::materialize::hyperspectral::{
    validate_voxel_layout, validate_voxel_masks, HyperspectralCubeDType, HyperspectralProfile,
};
use nirs4all_io_core::multimodal_import::file_manifest::{
    BoundHyperspectral, HyperspectralDeclaration, HyperspectralRegionDeclaration,
};
use nirs4all_io_core::SpecError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use wasm_bindgen::{prelude::*, JsCast};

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
    let bound = read_region_ranges(&recipe, max_bytes as usize, |declaration, max_voxels| {
        let window = serde_wasm_bindgen::to_value(&declaration.window)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Reflect::apply(
            read_window,
            &JsValue::NULL,
            &Array::of4(
                &JsValue::from_str(&declaration.header),
                &JsValue::from_str(&declaration.payload),
                &window,
                &JsValue::from(max_voxels),
            ),
        )
    })
    .map_err(js_error)?;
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

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BrowserRegion {
    #[serde(skip_serializing_if = "Option::is_none")]
    sample_id: Option<String>,
    shape: [usize; 3],
    origin: [u32; 2],
    dtype: HyperspectralCubeDType,
    rows: SpectralAxis,
    columns: SpectralAxis,
    bands: SpectralAxis,
    metadata: BTreeMap<String, Value>,
    provenance: Provenance,
    #[serde(skip_serializing_if = "Option::is_none")]
    calibration: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<HyperspectralProfile>,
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
            sample_id: Some(declaration.sample_id),
            shape,
            origin: [window.row_start, window.col_start],
            dtype: storage.dtype,
            rows,
            columns,
            bands: signal.axis,
            metadata: record.metadata,
            provenance: record.provenance,
            calibration,
            profile: None,
            values: storage.values,
            validity: storage.validity,
        })
    }

    fn from_callback(
        object: JsValue,
        declaration: &HyperspectralRegionDeclaration,
        format: &str,
        max_voxels: usize,
    ) -> Result<Self, SpecError> {
        let mut region: Self =
            serde_wasm_bindgen::from_value(object.clone()).map_err(spec_error)?;
        if region.sample_id.as_deref() != Some(declaration.sample_id.as_str())
            || region.provenance.format != format
        {
            return Err(SpecError::new(
                "hyperspectral decoder returned a different sample or format",
            ));
        }
        let profile = region.profile.as_ref().ok_or_else(|| {
            SpecError::new("hyperspectral decoder must supply a measurement profile")
        })?;
        if profile
            .calibration
            .as_ref()
            .is_some_and(|calibration| !calibration.is_object())
            || profile
                .data_ignore_value
                .is_some_and(|value| !value.is_finite())
        {
            return Err(SpecError::new(
                "hyperspectral decoder returned an invalid measurement profile",
            ));
        }
        for (axis, extent) in [&region.rows, &region.columns, &region.bands]
            .into_iter()
            .zip(region.shape)
        {
            if axis.values.len() != extent {
                return Err(SpecError::new(
                    "hyperspectral axis length differs from its dimension",
                ));
            }
            axis.validate().map_err(spec_error)?;
        }
        if let Some(window) = &declaration.window {
            window.validate_footprint(region.shape, region.origin.map(|coord| coord as usize))?;
        }

        let buffer = |field| {
            crate::get(&object, field)
                .map_err(owner_error)?
                .dyn_into::<Uint8Array>()
                .map_err(|_| SpecError::new(format!("hyperspectral {field} must be a Uint8Array")))
        };
        let values = buffer("values")?;
        let validity = buffer("validity")?;
        let voxel_count = validity.length() as usize;
        validate_voxel_layout(
            region.shape,
            region.dtype,
            values.length() as usize,
            voxel_count,
        )?;
        if voxel_count > max_voxels {
            return Err(SpecError::new(
                "hyperspectral region exceeds the host voxel budget",
            ));
        }
        region.values = values.to_vec();
        region.validity = validity.to_vec();
        validate_voxel_masks(region.dtype, &region.values, &region.validity)?;
        region.sample_id = None;
        region.calibration = None;
        Ok(region)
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

/// Dispatch the declared hyperspectral format to its owner data adapter.
pub(crate) fn read_hyperspectral(
    declaration: &HyperspectralDeclaration,
    read_hyperspectral: &Function,
    budget: usize,
) -> Result<BoundHyperspectral<BrowserRegion>, SpecError> {
    let read = |region: &HyperspectralRegionDeclaration, max_voxels: u32| {
        let request = to_js(&json!({
            "format": declaration.format,
            "sampleId": region.sample_id,
            "files": region.files,
        }))
        .map_err(JsValue::from)?;
        if let Some(window) = &region.window {
            let window = serde_wasm_bindgen::to_value(window)
                .map_err(|error| JsValue::from_str(&error.to_string()))?;
            set(&request, "window", &window).map_err(JsValue::from)?;
        }
        Reflect::apply(
            read_hyperspectral,
            &JsValue::NULL,
            &Array::of2(&request, &JsValue::from(max_voxels)),
        )
    };
    if declaration.format == ENVI_CUBE_FORMAT {
        let recipe = declaration.to_envi_recipe()?;
        let mut regions = declaration.regions.iter();
        let mut bound = read_region_ranges(&recipe, budget, |_, max_voxels| {
            read(
                regions
                    .next()
                    .expect("checked ENVI conversion preserves regions"),
                max_voxels,
            )
        })?;
        recipe.verify_distinct_payloads(&bound.file_sha256)?;
        for region in &mut bound.regions {
            region.sample_id = None;
            region.profile = Some(envi_profile(
                region.calibration.take(),
                region.metadata.get("envi"),
            ));
        }
        return Ok(bound);
    }

    let mut bound = BoundHyperspectral {
        regions: Vec::with_capacity(declaration.regions.len()),
        decoded_bytes: 0,
        file_sha256: BTreeMap::new(),
    };
    for sample in &declaration.regions {
        let max_voxels = budget.saturating_sub(bound.decoded_bytes) / MAX_BYTES_PER_VOXEL;
        if max_voxels == 0 {
            return Err(SpecError::new(
                "hyperspectral region outputs exceed the host byte budget",
            ));
        }
        let response = read(sample, max_voxels as u32).map_err(|cause| {
            SpecError::new(format!(
                "hyperspectral sample '{}': {}",
                sample.sample_id,
                error_message(&cause)
            ))
        })?;
        let region = BrowserRegion::from_callback(
            crate::get(&response, "region").map_err(owner_error)?,
            sample,
            &declaration.format,
            max_voxels,
        )?;
        let sources = &region.provenance.sources;
        let roles = sources
            .iter()
            .map(|file| file.role.as_str())
            .collect::<BTreeSet<_>>();
        if sources.len() != sample.files.len()
            || roles.len() != sources.len()
            || sources
                .iter()
                .any(|file| sample.files.get(&file.role) != Some(&file.path))
        {
            return Err(SpecError::new(format!(
                "hyperspectral sample '{}' provenance does not match the declared files and roles",
                sample.sample_id
            )));
        }
        for file in sources {
            if bound
                .file_sha256
                .get(&file.path)
                .is_some_and(|known| known != &file.sha256)
            {
                return Err(SpecError::new(format!(
                    "hyperspectral decoder returned different bytes for '{}'",
                    file.path
                )));
            }
            bound
                .file_sha256
                .insert(file.path.clone(), file.sha256.clone());
        }
        bound.decoded_bytes = charge_region(bound.decoded_bytes, &region)?;
        bound.regions.push(region);
    }
    Ok(bound)
}

fn charge_region(decoded_bytes: usize, region: &BrowserRegion) -> Result<usize, SpecError> {
    decoded_bytes
        .checked_add(region.values.len())
        .and_then(|bytes| bytes.checked_add(region.validity.len()))
        .ok_or_else(|| SpecError::new("hyperspectral decoded byte count overflow"))
}

fn spec_error(error: impl std::fmt::Display) -> SpecError {
    SpecError::new(error.to_string())
}

fn read_region_ranges(
    recipe: &EnviRegionRecipe,
    budget: usize,
    mut read_window: impl FnMut(&EnviRegionDeclaration, u32) -> Result<JsValue, JsValue>,
) -> Result<BoundHyperspectral<BrowserRegion>, SpecError> {
    let error = |message: &str| SpecError::new(message);
    let mut regions = Vec::new();
    let mut file_sha256 = BTreeMap::new();
    let mut decoded_bytes: usize = 0;
    for declaration in &recipe.regions {
        let remaining = budget.saturating_sub(decoded_bytes);
        if remaining == 0 {
            return Err(error("ENVI region outputs exceed the host byte budget"));
        }
        let response = read_window(declaration, (remaining / MAX_BYTES_PER_VOXEL) as u32).map_err(
            |cause| {
                SpecError::new(format!(
                    "ENVI sample `{}`: {}",
                    declaration.sample_id,
                    error_message(&cause)
                ))
            },
        )?;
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
        decoded_bytes = charge_region(decoded_bytes, &region)?;
        regions.push(region);
    }
    Ok(BoundHyperspectral {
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
