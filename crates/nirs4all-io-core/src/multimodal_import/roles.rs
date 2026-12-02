//! Column ownership in a declared multimodal import.
use super::{err, ImportManifest, SourceDeclaration, SpecError, TimeReference};
use std::collections::BTreeMap;

/// Reject options the selected profile cannot apply, including before a host decode.
pub(super) fn validate_fields(manifest: &ImportManifest) -> Result<(), SpecError> {
    for source in &manifest.sources {
        validate_source_fields(source)?;
    }
    Ok(())
}

pub(super) fn validate_source_fields(source: &SourceDeclaration) -> Result<(), SpecError> {
    let series = source.profile == "timeseries_csv";
    let csv = series || source.profile == "numeric_csv";
    let has_axis = series || (csv && source.modality == "spectroscopy");
    for (field, present, allowed) in [
        ("sampleId", source.sample_id.is_some(), csv),
        ("features", source.features.is_some(), csv),
        ("time", source.time.is_some(), series),
        ("variableUnits", source.variable_units.is_some(), series),
        ("timeReference", source.time_reference.is_some(), series),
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
    validate_series_metadata(source)
}

fn validate_series_metadata(source: &SourceDeclaration) -> Result<(), SpecError> {
    if let Some(units) = &source.variable_units {
        let variables = source.features.as_deref().unwrap_or_default();
        for (variable, unit) in units {
            if !variables.contains(variable) || unit.trim().is_empty() {
                return Err(err(format!(
                    "source '{}' in '{}' declares a blank unit or unknown variable '{}' in variableUnits",
                    source.id, source.file, variable
                )));
            }
        }
    }
    match &source.time_reference {
        Some(TimeReference::RelativeEvent { event }) if event.trim().is_empty() => {
            Err(err(format!(
                "source '{}' in '{}' declares a blank timeReference event",
                source.id, source.file
            )))
        }
        Some(TimeReference::UnixEpochUtc {})
            if source.axis.as_ref().is_none_or(|axis| axis.unit != "s") =>
        {
            Err(err(format!(
                "source '{}' in '{}' requires time axis unit 's' for Unix UTC timeReference",
                source.id, source.file
            )))
        }
        _ => Ok(()),
    }
}

// Two names that can select the same path on another supported host are
// ambiguous in a portable manifest. File acquisition stays with the host.
fn portable_key(name: &str) -> String {
    let path = name.replace('\\', "/").to_ascii_lowercase();
    let mut parts = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." if parts.last().is_some_and(|p| *p != "..") => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

/// Declarations sharing one named file also share its physical columns.
/// Build the role index before inspecting features so declaration order has no effect.
pub(super) fn validate_features(manifest: &ImportManifest) -> Result<(), SpecError> {
    let mut spellings = BTreeMap::new();
    let names =
        std::iter::once(&manifest.metadata.file).chain(manifest.sources.iter().map(|s| &s.file));
    for name in names {
        if let Some(previous) = spellings.insert(portable_key(name), name) {
            if previous != name {
                return Err(err(format!(
                    "ambiguous input names '{previous}' and '{name}': use one spelling per input or distinct relative paths"
                )));
            }
        }
    }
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
