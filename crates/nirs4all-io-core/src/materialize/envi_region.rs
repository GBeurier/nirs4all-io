// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Portable ENVI region declarations and storage shared by native and WASM.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::canonical_json;
use crate::public_dataset::{normalize_dataset, normalize_masked_ragged_dataset};
use crate::SpecError;

use super::hyperspectral::HyperspectralProfile;
pub use super::hyperspectral::{
    HyperspectralCubeDType as EnviCubeDType, HyperspectralRegionWindow as EnviRegionWindow,
};
use super::portable_input;

/// Discriminator for a portable ENVI source declaration.
pub const ENVI_REGION_RECIPE_SCHEMA: &str = "nirs4all.envi-regions.v1";

impl EnviRegionWindow {
    /// Check that the decoded footprint matches the declared ROI.
    pub fn validate_geometry(
        &self,
        shape: [usize; 3],
        rows: &[f64],
        columns: &[f64],
    ) -> Result<(), SpecError> {
        let axis_matches = |start: u32, stop: u32, size: usize, coordinates: &[f64]| {
            stop.checked_sub(start) == u32::try_from(size).ok()
                && coordinates.len() == size
                && coordinates
                    .iter()
                    .zip(start..stop)
                    .all(|(&coord, pixel)| coord == f64::from(pixel))
        };
        if !axis_matches(self.row_start, self.row_end, shape[0], rows)
            || !axis_matches(self.col_start, self.col_end, shape[1], columns)
        {
            return Err(SpecError::new(
                "Formats returned a footprint different from the declared ENVI window",
            ));
        }
        Ok(())
    }
}

/// One ENVI window bound to an exact sample identity and explicit files.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct EnviRegionDeclaration {
    pub sample_id: String,
    pub header: String,
    pub payload: String,
    pub window: EnviRegionWindow,
}

/// Portable declaration for one ENVI source alongside an optional public IO cohort.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct EnviRegionRecipe {
    pub schema: String,
    pub source_id: String,
    pub regions: Vec<EnviRegionDeclaration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort: Option<Value>,
}

impl EnviRegionRecipe {
    /// Validate the binding declaration and canonicalize its optional cohort.
    pub fn from_json(text: &str) -> Result<Self, SpecError> {
        let mut recipe: Self = canonical_json::parse_json_value(text)
            .and_then(serde_json::from_value)
            .map_err(error)?;
        let ids = recipe.validate_bindings()?;
        if let Some(cohort) = &recipe.cohort {
            let normalized = match cohort["schema"].as_str() {
                Some("nirs4all.dataset.v2") => normalize_dataset(cohort),
                Some("nirs4all.dataset.v3") => normalize_masked_ragged_dataset(cohort),
                _ => {
                    return Err(error(
                        "ENVI composition requires a public IO dataset v2 or v3",
                    ))
                }
            }
            .map_err(error)?;
            let raw = &normalized["dataset"];
            if raw["sources"]
                .as_array()
                .unwrap()
                .iter()
                .any(|source| source["name"] == recipe.source_id)
            {
                return Err(error(format!(
                    "ENVI source ID `{}` is already declared in the cohort",
                    recipe.source_id
                )));
            }
            let order = raw["sample_ids"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(index, id)| (id.as_str().unwrap(), index))
                .collect::<BTreeMap<_, _>>();
            if order.keys().copied().collect::<BTreeSet<_>>() != ids {
                return Err(error(
                    "ENVI regions and the cohort require identical sample IDs",
                ));
            }
            recipe
                .regions
                .sort_by_key(|region| order[region.sample_id.as_str()]);
            recipe.cohort = Some(normalized);
        }
        Ok(recipe)
    }

    pub(crate) fn validate_bindings(&self) -> Result<BTreeSet<&str>, SpecError> {
        if self.schema != ENVI_REGION_RECIPE_SCHEMA
            || self.source_id.trim().is_empty()
            || self.regions.is_empty()
        {
            return Err(error(
                "expected a v1 ENVI region recipe with a named source and regions",
            ));
        }
        let mut ids = BTreeSet::new();
        let mut aliases = BTreeMap::new();
        for region in &self.regions {
            let sample = region.sample_id.as_str();
            if sample.trim().is_empty() || !ids.insert(sample) {
                return Err(error(format!(
                    "ENVI recipe repeats or omits a sample ID: `{sample}`"
                )));
            }
            for name in [&region.header, &region.payload] {
                if !portable_input(name) {
                    return Err(error(format!(
                        "ENVI sample `{sample}` needs a portable relative file: `{name}`"
                    )));
                }
                if aliases
                    .insert(name.to_ascii_lowercase(), name)
                    .is_some_and(|previous| previous != name)
                {
                    return Err(error(format!(
                        "ENVI recipe uses ambiguous file spellings for `{name}`"
                    )));
                }
            }
            if !region.header.to_ascii_lowercase().ends_with(".hdr")
                || region.header == region.payload
                || directory(&region.header) != directory(&region.payload)
            {
                return Err(error(format!(
                    "ENVI sample `{sample}` needs a .hdr file and a distinct companion in the same folder"
                )));
            }
            if region.window.row_start >= region.window.row_end
                || region.window.col_start >= region.window.col_end
            {
                return Err(error(format!(
                    "ENVI sample `{sample}` has an empty or reversed window"
                )));
            }
        }
        Ok(ids)
    }

    /// Check that the independent samples in this source use distinct binary bytes.
    /// A v2 file-backed decoder calls this after collecting Formats provenance.
    pub fn verify_distinct_payloads(
        &self,
        hashes: &BTreeMap<String, String>,
    ) -> Result<(), SpecError> {
        let mut payloads = BTreeSet::new();
        for region in &self.regions {
            let digest = hashes.get(&region.payload).ok_or_else(|| {
                error(format!(
                    "ENVI sample '{}' has no digest for companion '{}'",
                    region.sample_id, region.payload
                ))
            })?;
            if !payloads.insert(digest) {
                return Err(error(format!(
                    "ENVI source '{}' sample '{}' repeats a binary payload",
                    self.source_id, region.sample_id
                )));
            }
        }
        Ok(())
    }

    /// Serialize the admitted declaration without paths or state from its current host.
    pub fn canonical_json(&self) -> Result<String, SpecError> {
        let mut value = serde_json::to_value(self).map_err(error)?;
        value.sort_all_objects();
        serde_json::to_string(&value).map_err(error)
    }

    /// Admit explicitly bound file bytes before starting any ROI decode.
    pub fn validate_bound_files(
        &self,
        files: &BTreeMap<String, Vec<u8>>,
        max_bytes: usize,
    ) -> Result<(), SpecError> {
        let budget_error = || error("ENVI recipe exceeds the host byte budget");
        let raw = files
            .values()
            .try_fold(0usize, |total, file| total.checked_add(file.len()))
            .ok_or_else(budget_error)?;
        let mut decoded = 0usize;
        let mut largest = 0usize;
        for region in &self.regions {
            for name in [&region.header, &region.payload] {
                if !files.contains_key(name) {
                    return Err(error(format!(
                        "ENVI sample `{}` is missing declared file `{name}`",
                        region.sample_id
                    )));
                }
            }
            let payload = files[&region.payload].len();
            largest = largest.max(payload);
            // Formats reads the full payload. Each source voxel occupies at
            // least one source byte and may need f64, typed storage and validity.
            decoded = payload
                .checked_mul(17)
                .and_then(|bound| decoded.checked_add(bound))
                .ok_or_else(budget_error)?;
        }
        let temporary = largest.checked_mul(2).ok_or_else(budget_error)?;
        if max_bytes == 0
            || raw
                .checked_add(decoded)
                .and_then(|total| total.checked_add(temporary))
                .is_none_or(|total| total > max_bytes)
        {
            return Err(budget_error());
        }
        Ok(())
    }
}

fn directory(name: &str) -> Option<&str> {
    name.rsplit_once('/').map(|(directory, _)| directory)
}

/// Check the Formats callback attested the exact bytes selected by the host.
pub fn verify_envi_inputs(
    header: &[u8],
    payload: &[u8],
    owner_hashes: &[&str],
) -> Result<(), SpecError> {
    let expected = [header, payload].map(|bytes| format!("{:x}", Sha256::digest(bytes)));
    if owner_hashes
        .iter()
        .copied()
        .eq(expected.iter().map(String::as_str))
    {
        Ok(())
    } else {
        Err(error(
            "Formats ENVI provenance does not match the declared header and payload bytes",
        ))
    }
}

/// Adapt resolved ENVI descriptors to the shared hyperspectral profile.
pub fn envi_profile(calibration: Option<Value>, metadata: Option<&Value>) -> HyperspectralProfile {
    HyperspectralProfile {
        calibration,
        data_ignore_value: metadata.and_then(|envi| envi["data_ignore_value"].as_f64()),
    }
}

/// Canonical little-endian bytes and one bool byte per voxel.
pub struct EnviVoxelStorage {
    pub dtype: EnviCubeDType,
    pub values: Vec<u8>,
    pub validity: Vec<u8>,
}

/// Recover exact native storage from a decoded ENVI region and keep the voxel mask.
pub fn pack_envi_voxels(
    code: Option<u64>,
    warnings: &[String],
    shape: [usize; 3],
    decoded: Vec<f64>,
) -> Result<EnviVoxelStorage, SpecError> {
    use EnviCubeDType::*;
    if warnings
        .iter()
        .any(|warning| warning == "envi_standard_invalid_data_ignore_value")
    {
        return Err(error(
            "ENVI data ignore value is invalid for the source storage type",
        ));
    }
    if shape.contains(&0)
        || shape.into_iter().try_fold(1usize, usize::checked_mul) != Some(decoded.len())
    {
        return Err(error("ENVI region shape and voxel count differ"));
    }
    let dtype =
        match code {
            Some(1) => U8,
            Some(2) => I16,
            Some(3) => I32,
            Some(4) => F32,
            Some(5) => F64,
            Some(12) => U16,
            Some(13) => U32,
            Some(14 | 15) => return Err(error(
                "ENVI 64-bit integer storage cannot be recovered exactly from Formats 0.4 records",
            )),
            _ => return Err(error("unsupported ENVI storage type")),
        };
    let mut validity = Vec::new();
    validity.try_reserve_exact(decoded.len()).map_err(error)?;
    let values = match dtype {
        U8 => encode(decoded, &mut validity, |value| value as u8, u8::to_le_bytes),
        I16 => encode(
            decoded,
            &mut validity,
            |value| value as i16,
            i16::to_le_bytes,
        ),
        I32 => encode(
            decoded,
            &mut validity,
            |value| value as i32,
            i32::to_le_bytes,
        ),
        F32 => encode(
            decoded,
            &mut validity,
            |value| value as f32,
            f32::to_le_bytes,
        ),
        F64 => encode(
            decoded,
            &mut validity,
            std::convert::identity,
            f64::to_le_bytes,
        ),
        U16 => encode(
            decoded,
            &mut validity,
            |value| value as u16,
            u16::to_le_bytes,
        ),
        U32 => encode(
            decoded,
            &mut validity,
            |value| value as u32,
            u32::to_le_bytes,
        ),
    }?;
    Ok(EnviVoxelStorage {
        dtype,
        values,
        validity,
    })
}

fn encode<T: Copy + Default + Into<f64>, const N: usize>(
    decoded: Vec<f64>,
    validity: &mut Vec<u8>,
    convert: impl Fn(f64) -> T,
    little_endian: impl Fn(T) -> [u8; N],
) -> Result<Vec<u8>, SpecError> {
    let bytes = decoded
        .len()
        .checked_mul(N)
        .ok_or_else(|| error("ENVI voxel storage size overflow"))?;
    let mut values = Vec::new();
    values.try_reserve_exact(bytes).map_err(error)?;
    for value in decoded {
        let present = value.is_finite();
        validity.push(u8::from(present));
        let stored = if present {
            convert(value)
        } else {
            T::default()
        };
        if present && stored.into().to_bits() != value.to_bits() {
            return Err(error(
                "ENVI decoded voxel cannot be stored exactly in its declared dtype",
            ));
        }
        values.extend_from_slice(&little_endian(stored));
    }
    Ok(values)
}

fn error(message: impl std::fmt::Display) -> SpecError {
    SpecError::new(message.to_string())
}
