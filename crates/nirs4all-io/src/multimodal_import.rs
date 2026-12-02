//! Native facade for the same declared multimodal import used by WASM.
use std::collections::BTreeMap;

use nirs4all_io_core::materialize::envi::{envi_cube_names, envi_table_refusal, ENVI_CUBE_FORMAT};
use nirs4all_io_core::materialize::loaders::TabularReadLimits;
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
    let cubes = envi_cube_names(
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
    );
    if let Some(name) = files.keys().find(|name| cubes.contains(name.as_str())) {
        return Err(SpecError::new(envi_table_refusal(name)));
    }
    let requests = multimodal_decode_requests(manifest, files, limits)?;
    let mut decoded = BTreeMap::<String, DecodedAsset>::new();
    let mut decoded_total = 0_usize;
    for (name, profile) in requests {
        let bytes = files
            .get(&name)
            .ok_or_else(|| SpecError::new(format!("declared file '{name}' is missing")))?;
        let asset = nirs4all_formats::decode_multimodal_bytes(&profile, bytes, max_decoded_bytes)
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
    assemble_multimodal_files(manifest, files, &decoded, limits)
}
