// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Native hyperspectral region returned by file-backed acquisition decoders.

use std::collections::BTreeMap;

use nirs4all_formats::{Provenance, SpectralAxis};
use serde::Serialize;
use serde_json::Value;

pub use nirs4all_io_core::materialize::hyperspectral::{
    HyperspectralCubeDType, HyperspectralProfile,
};

/// A contiguous, row-major hyperspectral region with band as the fastest axis.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HyperspectralCubeRegion {
    /// Height, width, and band count.
    pub shape: [usize; 3],
    /// Zero-based row/column offset in the source image.
    pub origin: [usize; 2],
    pub dtype: HyperspectralCubeDType,
    /// Little-endian values, with zeroes at unobserved positions.
    pub values: Vec<u8>,
    /// One byte per voxel, 1 for observed and 0 for missing.
    pub validity: Vec<u8>,
    pub rows: SpectralAxis,
    pub columns: SpectralAxis,
    pub bands: SpectralAxis,
    /// Formats metadata, including source shape and available spatial reference.
    pub metadata: BTreeMap<String, Value>,
    pub profile: HyperspectralProfile,
    pub provenance: Provenance,
}
