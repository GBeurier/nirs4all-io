//! Column ownership in a declared multimodal import.
use super::{err, ImportManifest, SpecError};
use std::collections::BTreeMap;

/// Reject options the selected profile cannot apply, including before a host decode.
pub(super) fn validate_fields(manifest: &ImportManifest) -> Result<(), SpecError> {
    for source in &manifest.sources {
        let series = source.profile == "timeseries_csv";
        let csv = series || source.profile == "numeric_csv";
        let has_axis = series || (csv && source.modality == "spectroscopy");
        for (field, present, allowed) in [
            ("sampleId", source.sample_id.is_some(), csv),
            ("features", source.features.is_some(), csv),
            ("time", source.time.is_some(), series),
            (
                "shape",
                source.shape.is_some(),
                source.profile == "png_manifest",
            ),
            ("axis", source.axis.is_some(), has_axis),
        ] {
            if present && !allowed {
                return Err(err(format!(
                    "source '{}' in '{}' cannot declare '{field}' for profile '{}' and modality '{}'",
                    source.id, source.file, source.profile, source.modality
                )));
            }
        }
    }
    Ok(())
}

/// Declarations sharing one named file also share its physical columns.
/// Build the role index before inspecting features so declaration order has no effect.
pub(super) fn validate_features(manifest: &ImportManifest) -> Result<(), SpecError> {
    let metadata = &manifest.metadata;
    let mut files = BTreeMap::<&str, BTreeMap<&str, &str>>::new();
    let roles = files.entry(&metadata.file).or_default();
    for (column, role) in [
        (Some(metadata.target.as_str()), "target"),
        (Some(metadata.sample_id.as_str()), "sampleId"),
        (metadata.group.as_deref(), "group"),
        (metadata.partition.as_deref(), "partition"),
    ] {
        if let Some(column) = column {
            roles.entry(column).or_insert(role);
        }
    }
    for source in &manifest.sources {
        let roles = files.entry(&source.file).or_default();
        if source.profile == "png_manifest" {
            roles.entry("sample_id").or_insert("sampleId");
            roles.entry("file").or_insert("image file");
        }
        if let Some(column) = &source.sample_id {
            roles.entry(column).or_insert("sampleId");
        }
        if let Some(column) = &source.time {
            roles.entry(column).or_insert("time");
        }
    }
    for source in &manifest.sources {
        if let Some(features) = &source.features {
            let roles = &files[source.file.as_str()];
            for feature in features {
                if let Some(role) = roles.get(feature.as_str()) {
                    return Err(err(format!(
                        "source '{}' in '{}' cannot use column '{feature}' as a feature because it is declared as {role}",
                        source.id, source.file
                    )));
                }
            }
        }
    }
    Ok(())
}
