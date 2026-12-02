// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Native ENVI Standard rectangular windows with exact typed voxel storage.

use std::collections::BTreeMap;
use std::mem::size_of;
use std::path::Path;
use std::sync::{Arc, Mutex};

use cap_std::{ambient_authority, fs::Dir};
use nirs4all_formats::{
    open_with_sidecars_and_options, probe_bytes, Error, ReadOptions, SidecarResolver,
};
use nirs4all_io_core::materialize::envi::ENVI_CUBE_FORMAT;
use nirs4all_io_core::SpecError;
use serde_json::Value;

use super::limits::{LoadLimits, ReadBudget};

pub use nirs4all_formats::{AxisKind, AxisOrder, CubeWindow, Provenance, SpectralAxis};

/// Exact storage type of a supported ENVI Standard signal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EnviCubeDType {
    U8,
    I16,
    I32,
    F32,
    F64,
    U16,
    U32,
}

impl EnviCubeDType {
    fn from_record(code: Option<u64>) -> Result<Self, SpecError> {
        match code {
            Some(1) => Ok(Self::U8),
            Some(2) => Ok(Self::I16),
            Some(3) => Ok(Self::I32),
            Some(4) => Ok(Self::F32),
            Some(5) => Ok(Self::F64),
            Some(12) => Ok(Self::U16),
            Some(13) => Ok(Self::U32),
            Some(14 | 15) => Err(SpecError::new(
                "ENVI 64-bit integer storage cannot be recovered exactly from Formats 0.4 records",
            )),
            _ => Err(SpecError::new("unsupported ENVI storage type")),
        }
    }

    fn encode(self, decoded: Vec<f64>) -> (Vec<u8>, Vec<u8>) {
        let mut validity = Vec::with_capacity(decoded.len());
        macro_rules! encode {
            ($type:ty, $convert:expr) => {{
                let mut bytes = Vec::with_capacity(decoded.len() * size_of::<$type>());
                for value in decoded {
                    let present = value.is_finite();
                    validity.push(u8::from(present));
                    let stored: $type = if present {
                        ($convert)(value)
                    } else {
                        <$type>::default()
                    };
                    bytes.extend_from_slice(&stored.to_le_bytes());
                }
                bytes
            }};
        }
        let values = match self {
            Self::U8 => encode!(u8, |value| value as u8),
            Self::I16 => encode!(i16, |value| value as i16),
            Self::I32 => encode!(i32, |value| value as i32),
            Self::F32 => encode!(f32, |value| value as f32),
            Self::F64 => encode!(f64, std::convert::identity),
            Self::U16 => encode!(u16, |value| value as u16),
            Self::U32 => encode!(u32, |value| value as u32),
        };
        (values, validity)
    }
}

/// A contiguous, row-major ENVI window with band as the fastest axis.
#[derive(Clone, Debug)]
pub struct EnviCubeRegion {
    /// Height, width, and band count.
    pub shape: [usize; 3],
    /// Zero-based row/column offset in the source image.
    pub origin: [usize; 2],
    pub dtype: EnviCubeDType,
    /// Little-endian values, with zeroes at unobserved positions.
    pub values: Vec<u8>,
    /// One byte per voxel, 1 for observed and 0 for missing.
    pub validity: Vec<u8>,
    pub rows: SpectralAxis,
    pub columns: SpectralAxis,
    pub bands: SpectralAxis,
    /// Formats metadata, including source shape and available spatial reference.
    pub metadata: BTreeMap<String, Value>,
    pub provenance: Provenance,
}

/// Read a rectangular half-open region from an ENVI Standard header and its
/// binary companion. Formats resolves the declared data filename or ordinary
/// same-stem companion. The companion must be inside the header's directory.
///
/// The owner reads the full payload. Budget admission uses the payload size as
/// a conservative upper bound on voxel count and decoded value/mask storage.
pub fn read_envi_cube_region(
    header: &Path,
    window: CubeWindow,
    limits: LoadLimits,
) -> Result<EnviCubeRegion, SpecError> {
    let mut budget = ReadBudget::new(limits)?;
    let header_bytes = budget.read_raw(header)?;
    if !header
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("hdr"))
        || !probe_bytes(header, &header_bytes)
            .iter()
            .any(|probe| probe.format == ENVI_CUBE_FORMAT)
    {
        return Err(SpecError::new(format!(
            "'{}' is not a recognized ENVI Standard cube header",
            header.display()
        )));
    }
    let base = header.parent().filter(|path| !path.as_os_str().is_empty());
    let base = Dir::open_ambient_dir(base.unwrap_or_else(|| Path::new(".")), ambient_authority())
        .map_err(|error| {
        SpecError::new(format!("cannot open ENVI header directory: {error}"))
    })?;
    let origin = [window.row_start, window.col_start];
    let resolver = BoundedEnviPayload {
        base,
        budget: Mutex::new(budget),
    };
    let options = ReadOptions::default()
        .with_cube_window(window)
        .single_record();
    let mut records =
        open_with_sidecars_and_options(header, &header_bytes, Arc::new(resolver), &options)
            .map_err(|error| SpecError::new(format!("ENVI '{}': {error}", header.display())))?;
    let record = records
        .pop()
        .filter(|record| records.is_empty() && record.provenance.format == ENVI_CUBE_FORMAT)
        .ok_or_else(|| SpecError::new("Formats did not return one dense ENVI record"))?;
    // Formats parses this header field and supplies finite values or a missing
    // sentinel. The supported source types all round-trip exactly through f64.
    let dtype = EnviCubeDType::from_record(
        record
            .metadata
            .get("envi")
            .and_then(|envi| envi["data_type"].as_u64()),
    )?;
    if record
        .provenance
        .warnings
        .iter()
        .any(|warning| warning == "envi_standard_invalid_data_ignore_value")
    {
        return Err(SpecError::new(
            "ENVI data ignore value is invalid for the source storage type",
        ));
    }
    let mut signal = record
        .signals
        .into_values()
        .next()
        .filter(|signal| signal.dims == ["row", "col", "x"])
        .ok_or_else(|| SpecError::new("Formats did not return an ENVI height/width/band signal"))?;
    let shape: [usize; 3] = signal
        .shape
        .try_into()
        .map_err(|_| SpecError::new("Formats returned an ENVI signal with an unexpected rank"))?;
    let rows = signal
        .coords
        .remove("row")
        .ok_or_else(|| SpecError::new("Formats ENVI row coordinates are missing"))?;
    let columns = signal
        .coords
        .remove("col")
        .ok_or_else(|| SpecError::new("Formats ENVI column coordinates are missing"))?;
    let (values, validity) = dtype.encode(signal.values);
    Ok(EnviCubeRegion {
        shape,
        origin,
        dtype,
        values,
        validity,
        rows,
        columns,
        bands: signal.axis,
        metadata: record.metadata,
        provenance: record.provenance,
    })
}

struct BoundedEnviPayload {
    base: Dir,
    budget: Mutex<ReadBudget>,
}

impl SidecarResolver for BoundedEnviPayload {
    fn read(&self, relative: &Path) -> Result<Vec<u8>, Error> {
        // Every voxel occupies at least one source byte. Reserve for the
        // owner's f64 values, the typed output (at most eight bytes) and mask.
        const OUTPUT_BYTES_PER_VOXEL: u64 = 17;
        let mut budget = self.budget.lock().map_err(|_| Error::UnsupportedSidecar {
            path: relative.to_path_buf(),
            reason: "ENVI payload budget state is unavailable".to_string(),
        })?;
        let allowance =
            (budget.decoded_allowance() / OUTPUT_BYTES_PER_VOXEL).min(budget.limits.max_cells);
        budget
            .read_bounded_file(relative, allowance, || {
                self.base.open(relative).map(cap_std::fs::File::into_std)
            })
            .map_err(|error| Error::UnsupportedSidecar {
                path: relative.to_path_buf(),
                reason: format!(
                    "ENVI payload must be a readable regular file inside the header directory: {}",
                    error.message
                ),
            })
    }

    fn contains(&self, relative: &Path) -> bool {
        self.base.is_file(relative)
    }
}
