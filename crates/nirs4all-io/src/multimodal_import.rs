//! Native facade for the same declared multimodal import used by WASM.
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

use nirs4all_io_core::materialize::envi::{envi_cube_names, envi_table_refusal, ENVI_CUBE_FORMAT};
use nirs4all_io_core::materialize::hyperspectral::{validate_voxel_layout, validate_voxel_masks};
use nirs4all_io_core::materialize::loaders::TabularReadLimits;
use nirs4all_io_core::multimodal_import::file_manifest::{
    assemble_file_manifest, file_decode_requests, BoundHyperspectral, FileDataset, FileManifest,
    HyperspectralDeclaration,
};

use crate::materialize::envi::{companion_bytes, EnviBindings};
use crate::materialize::limits::ReadBudget;
use crate::materialize::HyperspectralCubeRegion;
use crate::materialize::LoadLimits;
use nirs4all_io_core::multimodal_import::{
    assemble_multimodal_files, multimodal_decode_requests, DecodedAsset, ImportManifest,
    ImportedDataset,
};
use nirs4all_io_core::SpecError;

/// Import supplied file bytes; callers retain filesystem and resource policy.
pub fn load_multimodal_files(
    manifest: &ImportManifest,
    files: &BTreeMap<String, Vec<u8>>,
    limits: TabularReadLimits,
    max_decoded_bytes: usize,
) -> Result<ImportedDataset, SpecError> {
    let cubes = cube_names(files);
    if let Some(name) = files.keys().find(|name| cubes.contains(name.as_str())) {
        return Err(SpecError::new(envi_table_refusal(name)));
    }
    let requests = multimodal_decode_requests(manifest, files, limits)?;
    let decoded = decode_assets(requests, files, max_decoded_bytes)?;
    assemble_multimodal_files(manifest, files, &decoded, limits)
}

/// Bind and materialize an IO v2 file-backed declaration. The caller supplies
/// original bytes at their portable logical paths and owns raw input storage.
pub fn load_file_manifest(
    manifest: &FileManifest,
    files: &BTreeMap<String, Vec<u8>>,
    limits: TabularReadLimits,
    max_decoded_bytes: usize,
) -> Result<FileDataset<HyperspectralCubeRegion>, SpecError> {
    let mut scenes = EnviBindings::new(files, companion_bytes(files), u64::MAX, limits.max_cells);
    load_manifest_with_decoder(
        manifest,
        files,
        limits,
        max_decoded_bytes,
        |decl, remaining| decode_hyperspectral(decl, remaining, &mut scenes),
    )
}

/// Materialize a portable file declaration using seekable ENVI companions.
/// `files` supplies CSV, PNG, VCF and ENVI headers by their portable names.
/// The host opens immutable companions by their exact logical names. IO and
/// Formats admit and hash each scene once and load only requested windows.
/// Host limits cover input extents and each ROI's decoded allocation.
pub fn load_file_manifest_with_ranges<S: Read + Seek>(
    manifest: &FileManifest,
    files: &BTreeMap<String, Vec<u8>>,
    limits: LoadLimits,
    mut open_companion: impl FnMut(&str) -> Result<S, SpecError>,
) -> Result<FileDataset<HyperspectralCubeRegion>, SpecError> {
    let mut budget = ReadBudget::new(limits)?;
    for (name, bytes) in files {
        budget
            .charge_supplied_file(bytes.len() as u64)
            .map_err(|error| SpecError::new(format!("input '{name}': {}", error.message)))?;
    }
    let bounded = |name: &str| {
        let mut reader = open_companion(name)?;
        let len = reader.seek(SeekFrom::End(0)).map_err(|error| {
            SpecError::new(format!(
                "cannot determine ENVI companion '{name}' size: {error}"
            ))
        })?;
        budget.charge_supplied_file(len)?;
        Ok(reader)
    };
    let mut scenes = EnviBindings::new(
        files,
        bounded,
        limits.max_decoded_file_bytes,
        limits.max_cells,
    );
    load_manifest_with_decoder(
        manifest,
        files,
        limits.tabular(),
        usize::try_from(limits.max_decoded_total_bytes).unwrap_or(usize::MAX),
        |decl, remaining| decode_hyperspectral(decl, remaining, &mut scenes),
    )
}

/// Bind a file manifest with a caller-provided hyperspectral decoder.
///
/// The decoder receives the declared format ID, its admitted file roles and
/// regions in cohort order, and the remaining host byte budget. It returns
/// one region per binding with owner provenance and matching file digests.
/// CSV, PNG, VCF and the built-in ENVI format use their default decoders.
/// The caller owns raw inputs and dispatch for additional hyperspectral formats.
pub fn load_file_manifest_with_hyperspectral_decoder(
    manifest: &FileManifest,
    files: &BTreeMap<String, Vec<u8>>,
    limits: TabularReadLimits,
    max_decoded_bytes: usize,
    mut decode: impl FnMut(
        &HyperspectralDeclaration,
        usize,
    ) -> Result<BoundHyperspectral<HyperspectralCubeRegion>, SpecError>,
) -> Result<FileDataset<HyperspectralCubeRegion>, SpecError> {
    let mut scenes = EnviBindings::new(files, companion_bytes(files), u64::MAX, limits.max_cells);
    load_manifest_with_decoder(
        manifest,
        files,
        limits,
        max_decoded_bytes,
        |decl, remaining| {
            if decl.format == ENVI_CUBE_FORMAT {
                return decode_hyperspectral(decl, remaining, &mut scenes);
            }
            let bound = decode(decl, remaining)?;
            for (binding, region) in decl.regions.iter().zip(&bound.regions) {
                validate_voxel_masks(region.dtype, &region.values, &region.validity).map_err(
                    |error| {
                        SpecError::new(format!(
                            "hyperspectral source '{}' sample '{}': {}",
                            decl.id, binding.sample_id, error.message
                        ))
                    },
                )?;
            }
            Ok(bound)
        },
    )
}

fn load_manifest_with_decoder(
    manifest: &FileManifest,
    files: &BTreeMap<String, Vec<u8>>,
    limits: TabularReadLimits,
    max_decoded_bytes: usize,
    mut decode: impl FnMut(
        &HyperspectralDeclaration,
        usize,
    ) -> Result<BoundHyperspectral<HyperspectralCubeRegion>, SpecError>,
) -> Result<FileDataset<HyperspectralCubeRegion>, SpecError> {
    let cubes = cube_names(files);
    if let Some(name) = manifest.csv_bindings().find(|name| cubes.contains(*name)) {
        return Err(SpecError::new(envi_table_refusal(name)));
    }
    let requests = file_decode_requests(manifest, files, limits)?;
    let decoded = decode_assets(requests, files, max_decoded_bytes)?;
    assemble_file_manifest(
        manifest,
        files,
        &decoded,
        limits,
        max_decoded_bytes,
        |decl, remaining| {
            let bound = decode(decl, remaining)?;
            validate_hyperspectral_binding(decl, &bound)?;
            Ok(bound)
        },
    )
}

fn validate_hyperspectral_binding(
    declaration: &HyperspectralDeclaration,
    bound: &BoundHyperspectral<HyperspectralCubeRegion>,
) -> Result<(), SpecError> {
    let mut retained_bytes = 0usize;
    for (binding, region) in declaration.regions.iter().zip(&bound.regions) {
        let failure = |detail: &str| {
            SpecError::new(format!(
                "hyperspectral source '{}' sample '{}': {detail}",
                declaration.id, binding.sample_id
            ))
        };
        if let Some(window) = &binding.window {
            window
                .validate_footprint(region.shape, region.origin)
                .map_err(|error| failure(&error.message))?;
        }
        validate_voxel_layout(
            region.shape,
            region.dtype,
            region.values.len(),
            region.validity.len(),
        )
        .map_err(|error| failure(&error.message))?;
        retained_bytes = retained_bytes
            .checked_add(region.values.len())
            .and_then(|bytes| bytes.checked_add(region.validity.len()))
            .ok_or_else(|| failure("voxel buffer byte count overflow"))?;
        for (axis, extent) in [&region.rows, &region.columns, &region.bands]
            .into_iter()
            .zip(region.shape)
        {
            if axis.values.len() != extent {
                return Err(failure("axis length does not match the returned region"));
            }
            axis.validate()
                .map_err(|error| failure(&error.to_string()))?;
        }
        if region
            .profile
            .data_ignore_value
            .is_some_and(|value| !value.is_finite())
            || region
                .profile
                .calibration
                .as_ref()
                .is_some_and(|value| !value.is_object())
        {
            return Err(failure("invalid resolved calibration or data ignore value"));
        }
        if region.provenance.format != declaration.format
            || region.provenance.sources.len() != binding.files.len()
        {
            return Err(failure(
                "returned provenance does not match the declared format and file roles",
            ));
        }
        for (role, path) in &binding.files {
            let digest = bound.file_sha256.get(path);
            if !region.provenance.sources.iter().any(|file| {
                file.role == *role && file.path == *path && digest == Some(&file.sha256)
            }) {
                return Err(failure(&format!(
                    "returned provenance does not match file role '{role}'"
                )));
            }
        }
    }
    if retained_bytes > bound.decoded_bytes {
        return Err(SpecError::new(format!(
            "hyperspectral source '{}' decoder reported {} decoded bytes for {retained_bytes} voxel buffer bytes",
            declaration.id, bound.decoded_bytes
        )));
    }
    Ok(())
}

fn decode_hyperspectral<S: Read + Seek>(
    declaration: &HyperspectralDeclaration,
    remaining: usize,
    scenes: &mut EnviBindings<'_, S, impl FnMut(&str) -> Result<S, SpecError>>,
) -> Result<BoundHyperspectral<HyperspectralCubeRegion>, SpecError> {
    match declaration.format.as_str() {
        ENVI_CUBE_FORMAT => {
            let recipe = declaration.to_envi_recipe()?;
            let bound = scenes.bind(&recipe, remaining)?;
            recipe.verify_distinct_payloads(&bound.file_sha256)?;
            Ok(bound)
        }
        format => Err(SpecError::new(format!(
            "hyperspectral source '{}' uses unsupported native format '{format}'; supply a decoder for that format",
            declaration.id
        ))),
    }
}

fn cube_names(files: &BTreeMap<String, Vec<u8>>) -> std::collections::HashSet<&str> {
    envi_cube_names(
        files
            .iter()
            .map(|(name, bytes)| (name.as_str(), bytes.as_slice())),
        |header, bytes| {
            nirs4all_formats::probe_bytes(header, bytes)
                .iter()
                .any(|probe| probe.format == ENVI_CUBE_FORMAT)
                .then(|| {
                    nirs4all_formats::sidecar_requirements(header, bytes)
                        .into_iter()
                        .filter(|req| req.format == ENVI_CUBE_FORMAT && req.role == "binary")
                        .flat_map(|req| std::iter::once(req.path).chain(req.alternatives))
                        .collect()
                })
        },
    )
}

fn decode_assets(
    requests: Vec<(String, String)>,
    files: &BTreeMap<String, Vec<u8>>,
    max_decoded_bytes: usize,
) -> Result<BTreeMap<String, DecodedAsset>, SpecError> {
    let mut decoded = BTreeMap::<String, DecodedAsset>::new();
    let mut decoded_total = 0_usize;
    for (name, profile) in requests {
        let bytes = files
            .get(&name)
            .ok_or_else(|| SpecError::new(format!("declared file '{name}' is missing")))?;
        let asset = nirs4all_formats::decode_multimodal_bytes(
            &profile,
            bytes,
            max_decoded_bytes - decoded_total,
        )
        .map_err(SpecError::new)?;
        let neutral = match asset {
            nirs4all_formats::DecodedMultimodal::Image {
                schema,
                source_sha256,
                shape,
                pixels,
                layout,
                intensity_range,
                warnings,
            } => DecodedAsset::Image {
                schema,
                source_sha256,
                shape,
                pixels,
                layout,
                intensity_range,
                warnings,
            },
            nirs4all_formats::DecodedMultimodal::Genotype {
                schema,
                source_sha256,
                sample_ids,
                variant_ids,
                original_variant_ids,
                variant_metadata,
                data,
                validity,
                phased_calls,
                missing_calls,
                warnings,
            } => DecodedAsset::Genotype {
                schema,
                source_sha256,
                sample_ids,
                variant_ids,
                original_variant_ids,
                variant_metadata,
                data,
                validity,
                phased_calls,
                missing_calls,
                warnings,
            },
        };
        decoded_total = neutral
            .decoded_bytes()
            .and_then(|bytes| decoded_total.checked_add(bytes))
            .ok_or_else(|| SpecError::new("aggregate decoded payload size overflow"))?;
        if decoded_total > max_decoded_bytes {
            return Err(SpecError::new(
                "aggregate decoded payloads exceed host byte budget",
            ));
        }
        decoded.insert(name, neutral);
    }
    Ok(decoded)
}
