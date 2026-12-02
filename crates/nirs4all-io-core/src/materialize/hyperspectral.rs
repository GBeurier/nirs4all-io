// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Shared hyperspectral window and exact storage descriptors.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::SpecError;

/// Half-open pixel window with explicit zero-based boundaries.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct HyperspectralRegionWindow {
    pub row_start: u32,
    pub row_end: u32,
    pub col_start: u32,
    pub col_end: u32,
}

impl HyperspectralRegionWindow {
    /// Check the returned pixel footprint independently of physical axis coordinates.
    pub fn validate_footprint(
        &self,
        shape: [usize; 3],
        origin: [usize; 2],
    ) -> Result<(), SpecError> {
        let same_dimension = |start: u32, stop: u32, count: usize, offset: usize| {
            stop.checked_sub(start)
                .is_some_and(|extent| extent != 0 && u32::try_from(count).ok() == Some(extent))
                && u32::try_from(offset).ok() == Some(start)
        };
        if !same_dimension(self.row_start, self.row_end, shape[0], origin[0])
            || !same_dimension(self.col_start, self.col_end, shape[1], origin[1])
        {
            return Err(SpecError::new("decoder returned a hyperspectral footprint different from the declared pixel window"));
        }
        Ok(())
    }
}

/// Exact storage type of a hyperspectral cube.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HyperspectralCubeDType {
    U8,
    I16,
    I32,
    F32,
    F64,
    U16,
    U32,
}

impl HyperspectralCubeDType {
    /// Width of one element in the exact little-endian voxel buffer.
    pub const fn element_size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

/// Check the exact storage extent before handling a returned voxel buffer.
pub fn validate_voxel_layout(
    shape: [usize; 3],
    dtype: HyperspectralCubeDType,
    values_len: usize,
    validity_len: usize,
) -> Result<(), SpecError> {
    let cells = shape
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&n| n > 0);
    if cells != Some(validity_len)
        || cells.and_then(|n| n.checked_mul(dtype.element_size())) != Some(values_len)
    {
        return Err(SpecError::new(
            "hyperspectral voxel buffer lengths do not match the shape and dtype",
        ));
    }
    Ok(())
}

/// Admit canonical buffers from an external decoder before projecting them.
pub fn validate_voxel_masks(
    dtype: HyperspectralCubeDType,
    values: &[u8],
    validity: &[u8],
) -> Result<(), SpecError> {
    use HyperspectralCubeDType::{F32, F64};
    let width = dtype.element_size();
    if validity.len().checked_mul(width) != Some(values.len()) {
        return Err(SpecError::new(
            "hyperspectral voxel buffer lengths do not match the dtype and mask",
        ));
    }
    for (bytes, &valid) in values.chunks_exact(width).zip(validity) {
        let canonical = match (dtype, valid) {
            (_, 0) => bytes.iter().all(|&byte| byte == 0),
            (F32, 1) => {
                f32::from_le_bytes(bytes.try_into().expect("validated f32 width")).is_finite()
            }
            (F64, 1) => {
                f64::from_le_bytes(bytes.try_into().expect("validated f64 width")).is_finite()
            }
            (_, 1) => true,
            _ => false,
        };
        if !canonical {
            return Err(SpecError::new("hyperspectral voxels must use finite valid values, zero masked storage and a bool-byte mask"));
        }
    }
    Ok(())
}

/// Resolved measurement metadata shared by hyperspectral projections.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct HyperspectralProfile {
    /// Normalized calibration and band quality in decoder-defined fields.
    pub calibration: Option<Value>,
    /// Resolved source value that the decoder interpreted as missing.
    pub data_ignore_value: Option<f64>,
}
