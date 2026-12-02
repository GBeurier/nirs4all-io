// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Native ENVI Standard rectangular windows with exact typed voxel storage.

use std::collections::{btree_map::Entry, BTreeMap};
use std::io::{Cursor, Read, Seek};
use std::path::{Component, Path, PathBuf};

use cap_std::{ambient_authority, fs::Dir};
use nirs4all_formats::{sidecar_requirements, EnviScene, SpectralRecord};
use nirs4all_io_core::materialize::envi::ENVI_CUBE_FORMAT;
use nirs4all_io_core::materialize::envi_region::{pack_envi_voxels, EnviRegionRecipe};
use nirs4all_io_core::multimodal_import::file_manifest::BoundEnvi;
use nirs4all_io_core::SpecError;
use serde::Serialize;
use serde_json::Value;

use super::limits::{limit_error, LoadLimits, ReadBudget};

pub use nirs4all_formats::{AxisKind, AxisOrder, CubeWindow, Provenance, SpectralAxis};
pub use nirs4all_io_core::materialize::envi_region::EnviCubeDType;

/// A contiguous, row-major ENVI window with band as the fastest axis.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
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
    let raw = files
        .values()
        .try_fold(0usize, |total, file| total.checked_add(file.len()));
    let allowance = raw
        .and_then(|bytes| max_bytes.checked_sub(bytes))
        .ok_or_else(|| SpecError::new("ENVI recipe exceeds the host byte budget"))?;
    let bound = EnviBindings::new(files, companion_bytes(files), u64::MAX, u64::MAX)
        .bind(&recipe, allowance)?;
    let regions = recipe
        .regions
        .iter()
        .zip(bound.regions)
        .map(|(declaration, region)| EnviSampleRegion {
            sample_id: declaration.sample_id.clone(),
            region,
        })
        .collect();
    Ok(EnviRegionSource {
        recipe_json: recipe.canonical_json()?,
        source_id: recipe.source_id,
        regions,
    })
}

pub(crate) fn companion_bytes<'a>(
    files: &'a BTreeMap<String, Vec<u8>>,
) -> impl FnMut(&str) -> Result<Cursor<&'a [u8]>, SpecError> {
    move |name| {
        files
            .get(name)
            .map(|bytes| Cursor::new(bytes.as_slice()))
            .ok_or_else(|| SpecError::new(format!("missing declared file `{name}`")))
    }
}

/// Shared scene admission and range cache for one complete materialization.
pub(crate) struct EnviBindings<'a, S, F> {
    files: &'a BTreeMap<String, Vec<u8>>,
    open_companion: F,
    scenes: BTreeMap<(String, String), EnviScene<S>>,
    max_decoded_file_bytes: u64,
    max_cells: u64,
}

impl<'a, S: Read + Seek, F: FnMut(&str) -> Result<S, SpecError>> EnviBindings<'a, S, F> {
    pub(crate) fn new(
        files: &'a BTreeMap<String, Vec<u8>>,
        open_companion: F,
        max_decoded_file_bytes: u64,
        max_cells: u64,
    ) -> Self {
        Self {
            files,
            open_companion,
            scenes: BTreeMap::new(),
            max_decoded_file_bytes,
            max_cells,
        }
    }

    pub(crate) fn bind(
        &mut self,
        recipe: &EnviRegionRecipe,
        max_bytes: usize,
    ) -> Result<BoundEnvi<EnviCubeRegion>, SpecError> {
        let mut regions = Vec::with_capacity(recipe.regions.len());
        let mut file_sha256 = BTreeMap::new();
        let mut decoded_bytes = 0usize;
        for declaration in &recipe.regions {
            let error = |message: &dyn std::fmt::Display| {
                SpecError::new(format!(
                    "ENVI sample '{}': {message}",
                    declaration.sample_id
                ))
            };
            let header = Path::new(&declaration.header);
            let payload = Path::new(&declaration.payload);
            let names = (&declaration.header, &declaration.payload);
            let scene = match self.scenes.entry((names.0.clone(), names.1.clone())) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let binding = |name: &str| {
                        self.files
                            .get(name)
                            .ok_or_else(|| error(&format!("missing declared file `{name}`")))
                    };
                    let header_bytes = binding(&declaration.header)?;
                    let allowed =
                        payload_candidates(header, header_bytes).map_err(|e| error(&e.message))?;
                    if !allowed
                        .iter()
                        .any(|name| Some(name.as_os_str()) == payload.file_name())
                    {
                        return Err(error(&format!(
                            "companion '{}' does not match the Formats header declaration",
                            declaration.payload
                        )));
                    }
                    let reader = (self.open_companion)(&declaration.payload)
                        .map_err(|e| error(&e.message))?;
                    entry.insert(
                        EnviScene::new(header, header_bytes, payload, reader)
                            .map_err(|e| error(&e))?,
                    )
                }
            };
            let window = declaration.window;
            let origin = [window.row_start as usize, window.col_start as usize];
            let roi = CubeWindow::new(
                origin[0],
                Some(window.row_end as usize),
                origin[1],
                Some(window.col_end as usize),
            );
            let (region, charged) = read_scene(
                scene,
                roi,
                (max_bytes.saturating_sub(decoded_bytes) as u64).min(self.max_decoded_file_bytes),
                self.max_cells,
            )
            .map_err(|e| error(&e.message))?;
            decoded_bytes += charged as usize;
            window.validate_geometry(region.shape, &region.rows.values, &region.columns.values)?;
            for (role, logical_name) in [("header", names.0), ("binary", names.1)] {
                let hash = region
                    .provenance
                    .sources
                    .iter()
                    .find(|source| source.role == role)
                    .ok_or_else(|| error(&format!("Formats provenance lacks the {role}")))?;
                file_sha256.insert(logical_name.clone(), hash.sha256.clone());
            }
            regions.push(region);
        }
        Ok(BoundEnvi {
            regions,
            decoded_bytes,
            file_sha256,
        })
    }
}

/// Read a rectangular half-open region from an ENVI Standard header and its
/// companion. Formats admits the source once and reads only the region into
/// memory. Raw file limits apply to the inputs and decoded limits to the ROI.
pub fn read_envi_cube_region(
    header: &Path,
    window: CubeWindow,
    limits: LoadLimits,
) -> Result<EnviCubeRegion, SpecError> {
    let mut budget = ReadBudget::new(limits)?;
    let header_bytes = budget.read_raw(header)?;
    let base = header.parent().filter(|path| !path.as_os_str().is_empty());
    let base = Dir::open_ambient_dir(base.unwrap_or_else(|| Path::new(".")), ambient_authority())
        .map_err(|error| {
        SpecError::new(format!("cannot open ENVI header directory: {error}"))
    })?;
    let candidates = payload_candidates(header, &header_bytes)?;
    let payload = candidates
        .iter()
        .find(|path| base.is_file(path))
        .unwrap_or(&candidates[0]);
    let file = budget.open_range_file(payload, || {
        base.open(payload).map(cap_std::fs::File::into_std)
    })?;
    let mut scene = EnviScene::new(header, &header_bytes, payload, file)
        .map_err(|error| SpecError::new(format!("ENVI '{}': {error}", header.display())))?;
    let (region, _) = read_scene(
        &mut scene,
        window,
        budget.decoded_allowance(),
        limits.max_cells,
    )?;
    Ok(region)
}

fn payload_candidates(header: &Path, bytes: &[u8]) -> Result<Vec<PathBuf>, SpecError> {
    let requirement = sidecar_requirements(header, bytes)
        .into_iter()
        .find(|req| req.format == ENVI_CUBE_FORMAT && req.role == "binary")
        .ok_or_else(|| {
            SpecError::new(format!(
                "'{}' is not a recognized ENVI Standard cube header",
                header.display()
            ))
        })?;
    let paths = std::iter::once(requirement.path)
        .chain(requirement.alternatives)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    if paths.iter().any(|path| {
        path.as_os_str().is_empty()
            || path
                .components()
                .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    }) {
        return Err(SpecError::new(
            "ENVI payload must be a readable regular file inside the header directory",
        ));
    }
    Ok(paths)
}

fn read_scene(
    scene: &mut EnviScene<impl Read + Seek>,
    window: CubeWindow,
    max_bytes: u64,
    max_cells: u64,
) -> Result<(EnviCubeRegion, u64), SpecError> {
    let origin = [window.row_start, window.col_start];
    let shape = scene
        .window_shape(&window)
        .map_err(|e| SpecError::new(e.to_string()))?;
    let cells = shape
        .into_iter()
        .try_fold(1u64, |cells, n| cells.checked_mul(n as u64))
        .filter(|&n| n <= max_cells)
        .ok_or_else(|| limit_error("ENVI ROI cells", max_cells))?;
    // Bound the float64 decode, native bytes, voxel mask, and read scratch.
    let bytes = cells
        .checked_mul(25)
        .filter(|&n| n <= max_bytes)
        .ok_or_else(|| limit_error("ENVI ROI decoded bytes", max_bytes))?;
    let calibration = serde_json::to_value(
        scene
            .calibration()
            .map_err(|e| SpecError::new(e.to_string()))?,
    )
    .map_err(|e| SpecError::new(e.to_string()))?;
    let mut record = scene
        .read_window(window)
        .map_err(|e| SpecError::new(e.to_string()))?;
    record
        .metadata
        .insert("io_envi_calibration".into(), calibration);
    Ok((region_from_record(record, origin)?, bytes))
}

fn region_from_record(
    record: SpectralRecord,
    origin: [usize; 2],
) -> Result<EnviCubeRegion, SpecError> {
    if record.provenance.format != ENVI_CUBE_FORMAT || record.signals.len() != 1 {
        return Err(SpecError::new(
            "Formats did not return one dense ENVI record",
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
