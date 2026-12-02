// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Native ENVI Standard rectangular windows with exact typed voxel storage.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use cap_std::{ambient_authority, fs::Dir};
use nirs4all_formats::{
    open_with_sidecars_and_options, probe_bytes, Error, InMemorySidecars, ReadOptions,
    SidecarResolver, SpectralRecord,
};
use nirs4all_io_core::materialize::envi::ENVI_CUBE_FORMAT;
use nirs4all_io_core::materialize::envi_region::{pack_envi_voxels, EnviRegionRecipe};
use nirs4all_io_core::SpecError;
use serde_json::Value;

use super::limits::{LoadLimits, ReadBudget};

pub use nirs4all_formats::{AxisKind, AxisOrder, CubeWindow, Provenance, SpectralAxis};
pub use nirs4all_io_core::materialize::envi_region::EnviCubeDType;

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

/// Exact region for one sample from an ENVI source declaration.
#[derive(Clone, Debug)]
pub struct EnviSampleRegion {
    pub sample_id: String,
    pub region: EnviCubeRegion,
}

/// Replayed source and its canonical declaration.
#[derive(Clone, Debug)]
pub struct EnviRegionSource {
    source_id: String,
    recipe_json: String,
    regions: Vec<EnviSampleRegion>,
}

impl EnviRegionSource {
    /// The exact source ID declared by the admitted recipe.
    pub fn source_id(&self) -> &str {
        &self.source_id
    }

    /// The canonical declaration used to bind and read these regions.
    pub fn recipe_json(&self) -> &str {
        &self.recipe_json
    }

    /// The admitted sample bindings and read-only views of their regions.
    pub fn regions(&self) -> &[EnviSampleRegion] {
        &self.regions
    }

    /// Consume the source to take ownership of its decoded sample regions.
    pub fn into_regions(self) -> Vec<EnviSampleRegion> {
        self.regions
    }
}

/// Bind portable logical file names and replay the declared ENVI source.
///
/// The supplied files are caller-owned bytes. Only the exact declared
/// companion is visible to the Formats reader for each header.
pub fn read_envi_regions(
    recipe_json: &str,
    files: &BTreeMap<String, Vec<u8>>,
    max_bytes: usize,
) -> Result<EnviRegionSource, SpecError> {
    let recipe = EnviRegionRecipe::from_json(recipe_json)?;
    recipe.validate_bound_files(files, max_bytes)?;
    let recipe_json = recipe.canonical_json()?;
    let mut regions = Vec::with_capacity(recipe.regions.len());
    for declaration in recipe.regions {
        let header = Path::new(&declaration.header);
        let payload = Path::new(&declaration.payload)
            .file_name()
            .expect("validated relative filename");
        let window = declaration.window;
        let origin = [window.row_start as usize, window.col_start as usize];
        let roi = CubeWindow::new(
            origin[0],
            Some(window.row_end as usize),
            origin[1],
            Some(window.col_end as usize),
        );
        let resolver = InMemorySidecars::new().with(payload, files[&declaration.payload].clone());
        let records = open_with_sidecars_and_options(
            header,
            &files[&declaration.header],
            Arc::new(resolver),
            &ReadOptions::default().with_cube_window(roi).single_record(),
        )
        .map_err(|error| {
            SpecError::new(format!("ENVI sample `{}`: {error}", declaration.sample_id))
        })?;
        let region = region_from_records(records, origin)?;
        window.validate_geometry(region.shape, &region.rows.values, &region.columns.values)?;
        regions.push(EnviSampleRegion {
            sample_id: declaration.sample_id,
            region,
        });
    }
    Ok(EnviRegionSource {
        source_id: recipe.source_id,
        recipe_json,
        regions,
    })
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
    let records =
        open_with_sidecars_and_options(header, &header_bytes, Arc::new(resolver), &options)
            .map_err(|error| SpecError::new(format!("ENVI '{}': {error}", header.display())))?;
    region_from_records(records, origin)
}

fn region_from_records(
    mut records: Vec<SpectralRecord>,
    origin: [usize; 2],
) -> Result<EnviCubeRegion, SpecError> {
    let record = records
        .pop()
        .filter(|record| {
            records.is_empty()
                && record.provenance.format == ENVI_CUBE_FORMAT
                && record.signals.len() == 1
        })
        .ok_or_else(|| SpecError::new("Formats did not return one dense ENVI record"))?;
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
    let storage = pack_envi_voxels(
        record
            .metadata
            .get("envi")
            .and_then(|envi| envi["data_type"].as_u64()),
        &record.provenance.warnings,
        shape,
        signal.values,
    )?;
    Ok(EnviCubeRegion {
        shape,
        origin,
        dtype: storage.dtype,
        values: storage.values,
        validity: storage.validity,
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
