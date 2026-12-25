// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Portable file-backed dataset declarations, independent of host file access.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{
    assemble_dense_source, decode_requests, distinct, err, numeric, order, roles,
    shared_group_warning, source_digest, table, DecodedAsset, ImportedSource, SourceDeclaration,
    Table, TimeReference,
};
use crate::canonical_json;
use crate::materialize::envi::ENVI_CUBE_FORMAT;
use crate::materialize::envi_region::{
    EnviRegionDeclaration, EnviRegionRecipe, ENVI_REGION_RECIPE_SCHEMA,
};
use crate::materialize::hyperspectral::HyperspectralRegionWindow;
use crate::materialize::loaders::TabularReadLimits;
use crate::materialize::portable_input;
use crate::public_dataset::normalize_ragged;
use crate::SpecError;

/// The independently versioned file-backed declaration profile.
pub const FILE_MANIFEST_SCHEMA: &str = "nirs4all.multimodal-import.v2";

/// Named bindings and scientific roles. No measurement values or host paths are embedded.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FileManifest {
    pub schema: String,
    pub name: String,
    pub metadata: FileMetadata,
    pub sources: Vec<FileSourceDeclaration>,
    #[serde(default)]
    pub provenance: BTreeMap<String, Value>,
}

/// The cohort CSV establishes sample order, labels and independently masked targets.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FileMetadata {
    pub file: String,
    pub sample_id: String,
    pub group: Option<String>,
    pub partition: Option<String>,
    pub origin: Option<String>,
    pub independent_unit: Option<String>,
    pub repetition: Option<String>,
    pub fold: Option<String>,
    #[serde(default)]
    pub targets: Vec<TargetDeclaration>,
}

/// A target column in the cohort CSV. Ordered classes select a categorical target.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TargetDeclaration {
    pub column: String,
    pub unit: Option<String>,
    pub classes: Option<Vec<String>>,
    #[serde(default)]
    pub allow_missing: bool,
}

/// A fixed signal/image/marker source, an independently typed CSV, an irregular
/// long-format CSV, or a hyperspectral source.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(
    tag = "kind",
    rename_all = "snake_case",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
pub enum FileSourceDeclaration {
    Dense {
        declaration: SourceDeclaration,
        #[serde(default)]
        allow_missing: bool,
    },
    TypedCsv {
        id: String,
        file: String,
        sample_id: String,
        columns: Vec<TypedColumnDeclaration>,
        #[serde(default)]
        allow_missing: bool,
    },
    RaggedCsv {
        id: String,
        file: String,
        sample_id: String,
        time: String,
        time_unit: String,
        time_reference: Option<TimeReference>,
        channels: Vec<ChannelDeclaration>,
        #[serde(default)]
        allow_missing: bool,
    },
    Hyperspectral {
        id: String,
        format: String,
        regions: Vec<HyperspectralRegionDeclaration>,
        #[serde(default)]
        allow_missing: bool,
    },
}

/// One hyperspectral sample bound to the named file roles of its format.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HyperspectralRegionDeclaration {
    pub sample_id: String,
    pub files: BTreeMap<String, String>,
    /// A half-open pixel window. A format can admit a whole scene when omitted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<HyperspectralRegionWindow>,
}

/// Canonically ordered bindings supplied to a hyperspectral decoder.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HyperspectralDeclaration {
    pub id: String,
    pub format: String,
    pub regions: Vec<HyperspectralRegionDeclaration>,
}

impl HyperspectralDeclaration {
    /// Convert an ENVI source to the established explicit companion/window declaration.
    /// ENVI requires exactly the `header` and `binary` file roles and an explicit ROI.
    pub fn to_envi_recipe(&self) -> Result<EnviRegionRecipe, SpecError> {
        if self.format != ENVI_CUBE_FORMAT {
            return Err(err(format!(
                "hyperspectral source '{}' uses '{}', expected {ENVI_CUBE_FORMAT}",
                self.id, self.format
            )));
        }
        let regions = self
            .regions
            .iter()
            .map(|region| {
                let explain = |message: &str| {
                    err(format!(
                        "ENVI source '{}' sample '{}': {message}",
                        self.id, region.sample_id
                    ))
                };
                if region.files.len() != 2 {
                    return Err(explain("expected exactly the header and binary file roles"));
                }
                let header = region
                    .files
                    .get("header")
                    .ok_or_else(|| explain("missing 'header' file role"))?;
                let payload = region
                    .files
                    .get("binary")
                    .ok_or_else(|| explain("missing 'binary' file role"))?;
                let window = region
                    .window
                    .ok_or_else(|| explain("ENVI requires an explicit pixel window"))?;
                Ok(EnviRegionDeclaration {
                    sample_id: region.sample_id.clone(),
                    header: header.clone(),
                    payload: payload.clone(),
                    window,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let recipe = EnviRegionRecipe {
            schema: ENVI_REGION_RECIPE_SCHEMA.into(),
            source_id: self.id.clone(),
            regions,
            cohort: None,
        };
        recipe.validate_bindings()?;
        Ok(recipe)
    }
}

/// An ordered typed column. Missing cells use the empty CSV field only.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TypedColumnDeclaration {
    pub name: String,
    pub dtype: ColumnType,
    pub unit: Option<String>,
    pub categories: Option<Vec<String>>,
}

/// Exact per-column storage; integer values never pass through floating point.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnType {
    Boolean,
    Int64,
    Float64,
    Text,
    Categorical,
}

/// Numeric channel for one packed time series, in declared channel order.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChannelDeclaration {
    pub name: String,
    pub unit: Option<String>,
}

/// Shared cohort with declared labels and independent target masks in sample order.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileCohort {
    pub sample_ids: Vec<String>,
    pub group_ids: Option<Vec<String>>,
    pub partitions: Option<Vec<String>>,
    pub origin_ids: Option<Vec<String>>,
    pub independent_unit_ids: Option<Vec<String>>,
    pub repetition_ids: Option<Vec<String>>,
    pub fold_ids: Option<Vec<Option<String>>>,
    pub targets: Vec<FileTarget>,
    /// Messages for the host to show. They are no part of the fingerprint.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Exact class labels or float64 values, with null only at missing positions.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileTarget {
    pub name: String,
    pub unit: Option<String>,
    pub classes: Option<Vec<String>>,
    pub values: Vec<Value>,
    pub validity: Vec<bool>,
}

/// Typed column in canonical cohort order. Null storage always denotes a missing cell.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileColumn {
    pub declaration: TypedColumnDeclaration,
    pub values: Vec<Value>,
    pub validity: Vec<bool>,
}

/// Materialized observations and complete file identity without host-local paths.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileDataset<C> {
    pub schema: &'static str,
    pub name: String,
    pub fingerprint: String,
    pub manifest_sha256: String,
    pub cohort: FileCohort,
    pub sources: Vec<FileSource<C>>,
    pub file_sha256: BTreeMap<String, String>,
    pub provenance: BTreeMap<String, Value>,
    #[serde(skip)]
    projection_budget: Budget,
}

impl<C> FileDataset<C> {
    /// Admit a projection's additional allocation using the materializing host's
    /// remaining limits. The limits are local policy and are not serialized.
    pub fn check_projection_budget(
        &self,
        source_id: &str,
        cells: usize,
        bytes: usize,
    ) -> Result<(), SpecError> {
        if cells as u64 > self.projection_budget.cells || bytes > self.projection_budget.bytes {
            return Err(err(format!(
                "projection for source '{source_id}' exceeds the host budget: requires {cells} cells and {bytes} bytes, with {} cells and {} bytes available",
                self.projection_budget.cells, self.projection_budget.bytes
            )));
        }
        Ok(())
    }
}

/// File source with explicit row presence in canonical cohort order.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileSource<C> {
    pub id: String,
    pub presence: Vec<bool>,
    pub payload: FilePayload<C>,
}

/// Separate measurement representations, with native cube buffers held by the decoder host.
#[derive(Debug, Serialize)]
#[serde(
    tag = "kind",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
pub enum FilePayload<C> {
    Dense {
        source: Box<ImportedSource>,
    },
    Typed {
        columns: Vec<FileColumn>,
    },
    Ragged {
        source: Value,
        channels: Vec<ChannelDeclaration>,
        time_reference: Option<TimeReference>,
    },
    Hyperspectral {
        // Bound regions follow the true entries of `FileSource::presence`.
        regions: Vec<C>,
    },
}

/// Result of binding and decoding a hyperspectral source through its owner.
pub struct BoundHyperspectral<C> {
    pub regions: Vec<C>,
    pub decoded_bytes: usize,
    pub file_sha256: BTreeMap<String, String>,
}

impl FileSourceDeclaration {
    fn id(&self) -> &str {
        match self {
            Self::Dense { declaration, .. } => &declaration.id,
            Self::TypedCsv { id, .. } | Self::RaggedCsv { id, .. } => id,
            Self::Hyperspectral { id, .. } => id,
        }
    }
}

impl FileManifest {
    /// Reject duplicate JSON keys, unknown fields and invalid portable declarations.
    pub fn from_json(text: &str) -> Result<Self, SpecError> {
        let manifest: Self = canonical_json::parse_json_value(text)
            .and_then(serde_json::from_value)
            .map_err(|error| err(error.to_string()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Canonical declaration text suitable for saving and rebinding to relocated inputs.
    pub fn canonical_json(&self) -> Result<String, SpecError> {
        self.validate()?;
        let mut value = serde_json::to_value(self).map_err(|e| err(e.to_string()))?;
        value.sort_all_objects();
        serde_json::to_string(&value).map_err(|e| err(e.to_string()))
    }

    /// Logical CSV bindings, including the cohort and PNG index tables.
    pub fn csv_bindings(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.metadata.file.as_str()).chain(self.sources.iter().filter_map(
            |source| match source {
                FileSourceDeclaration::Dense { declaration, .. }
                    if declaration.profile != "vcf_gt_dosage" =>
                {
                    Some(declaration.file.as_str())
                }
                FileSourceDeclaration::TypedCsv { file, .. }
                | FileSourceDeclaration::RaggedCsv { file, .. } => Some(file.as_str()),
                _ => None,
            },
        ))
    }

    fn validate(&self) -> Result<(), SpecError> {
        if self.schema != FILE_MANIFEST_SCHEMA || self.name.trim().is_empty() {
            return Err(err(
                "expected a named nirs4all.multimodal-import.v2 declaration",
            ));
        }
        distinct(
            &self
                .sources
                .iter()
                .map(|s| s.id().to_owned())
                .collect::<Vec<_>>(),
            "source IDs",
        )?;
        let metadata = &self.metadata;
        let reserved = [
            Some(&metadata.sample_id),
            metadata.group.as_ref(),
            metadata.partition.as_ref(),
            metadata.origin.as_ref(),
            metadata.independent_unit.as_ref(),
            metadata.repetition.as_ref(),
            metadata.fold.as_ref(),
        ];
        let mut names = BTreeMap::new();
        declare_binding(&mut names, &metadata.file)?;
        let meta_columns = reserved
            .into_iter()
            .flatten()
            .chain(metadata.targets.iter().map(|t| &t.column));
        distinct(
            &meta_columns.cloned().collect::<Vec<_>>(),
            "cohort column roles",
        )?;
        if metadata.repetition.is_some() && metadata.independent_unit.is_none() {
            return Err(err("repetition requires an independentUnit column"));
        }
        if metadata.fold.is_some() && metadata.partition.is_none() {
            return Err(err("fold requires a partition column"));
        }
        for target in &metadata.targets {
            validate_unit(target.unit.as_deref())?;
            if let Some(classes) = &target.classes {
                distinct(classes, "target classes")?;
                if classes.len() < 2 {
                    return Err(err("categorical targets require at least two classes"));
                }
            }
        }
        let mut files = BTreeMap::<&str, BTreeMap<&str, &str>>::new();
        let roles = files.entry(&metadata.file).or_default();
        for column in reserved.into_iter().flatten() {
            roles.insert(
                column,
                if column == &metadata.sample_id {
                    "sampleId"
                } else {
                    "cohort metadata"
                },
            );
        }
        for target in &metadata.targets {
            roles.insert(&target.column, "target");
        }
        for source in &self.sources {
            match source {
                FileSourceDeclaration::Dense { declaration: s, .. } => {
                    declare_binding(&mut names, &s.file)?;
                    validate_dense(s)?;
                    if s.profile == "png_manifest" {
                        reserve(&mut files, &s.file, "sample_id", "sampleId")?;
                        reserve(&mut files, &s.file, "file", "image file")?;
                    }
                    if let Some(column) = &s.sample_id {
                        reserve(&mut files, &s.file, column, "sampleId")?;
                    }
                    if let Some(column) = &s.time {
                        reserve(&mut files, &s.file, column, "time")?;
                    }
                }
                FileSourceDeclaration::TypedCsv {
                    file,
                    sample_id,
                    columns,
                    ..
                } => {
                    declare_binding(&mut names, file)?;
                    reserve(&mut files, file, sample_id, "sampleId")?;
                    distinct(
                        &columns.iter().map(|c| c.name.clone()).collect::<Vec<_>>(),
                        "typed CSV fields",
                    )?;
                    for field in columns {
                        validate_unit(field.unit.as_deref())?;
                        match (field.dtype, &field.categories) {
                            (ColumnType::Categorical, Some(categories)) => {
                                distinct(categories, "declared categories")?
                            }
                            (ColumnType::Categorical, None) => {
                                return Err(err(format!(
                                    "typed field '{}' requires categories",
                                    field.name
                                )))
                            }
                            (_, Some(_)) => {
                                return Err(err(format!(
                                "typed field '{}' only accepts categories for categorical dtype",
                                field.name
                            )))
                            }
                            (_, None) => {}
                        }
                    }
                }
                FileSourceDeclaration::RaggedCsv {
                    file,
                    sample_id,
                    time,
                    time_unit,
                    time_reference,
                    channels,
                    ..
                } => {
                    declare_binding(&mut names, file)?;
                    reserve(&mut files, file, sample_id, "sampleId")?;
                    reserve(&mut files, file, time, "time")?;
                    validate_unit(Some(time_unit))?;
                    match time_reference {
                        Some(TimeReference::UnixEpochUtc {}) if time_unit != "s" => {
                            return Err(err("Unix UTC series time requires unit 's'"))
                        }
                        Some(TimeReference::RelativeEvent { event }) if event.trim().is_empty() => {
                            return Err(err("series time reference event must be nonempty"))
                        }
                        _ => {}
                    }
                    distinct(
                        &channels.iter().map(|c| c.name.clone()).collect::<Vec<_>>(),
                        "ragged CSV channels",
                    )?;
                    for channel in channels {
                        validate_unit(channel.unit.as_deref())?;
                    }
                }
                FileSourceDeclaration::Hyperspectral {
                    id,
                    format,
                    regions,
                    ..
                } => {
                    if format.trim().is_empty() || format.trim() != format {
                        return Err(err(format!(
                            "hyperspectral source '{id}' requires an exact format ID"
                        )));
                    }
                    let mut sample_ids = BTreeSet::new();
                    for region in regions {
                        let sample = &region.sample_id;
                        if sample.trim().is_empty() || !sample_ids.insert(sample) {
                            return Err(err(format!("hyperspectral source '{id}' repeats or omits a sample ID: '{sample}'")));
                        }
                        if region.files.is_empty()
                            || region
                                .files
                                .keys()
                                .any(|role| role.trim().is_empty() || role.trim() != role)
                        {
                            return Err(err(format!("hyperspectral source '{id}' sample '{sample}' requires named file roles")));
                        }
                        if region.window.is_some_and(|window| {
                            window.row_start >= window.row_end || window.col_start >= window.col_end
                        }) {
                            return Err(err(format!("hyperspectral source '{id}' sample '{sample}' has an empty or reversed window")));
                        }
                        for name in region.files.values() {
                            declare_binding(&mut names, name)?;
                        }
                    }
                    if regions.is_empty() {
                        return Err(err(format!(
                            "hyperspectral source '{id}' requires at least one sample region"
                        )));
                    }
                }
            }
        }
        for source in &self.sources {
            let (file, measured): (&str, Vec<&str>) = match source {
                FileSourceDeclaration::Dense { declaration: s, .. } => (
                    &s.file,
                    s.features.iter().flatten().map(String::as_str).collect(),
                ),
                FileSourceDeclaration::TypedCsv { file, columns, .. } => {
                    (file, columns.iter().map(|c| c.name.as_str()).collect())
                }
                FileSourceDeclaration::RaggedCsv { file, channels, .. } => {
                    (file, channels.iter().map(|c| c.name.as_str()).collect())
                }
                FileSourceDeclaration::Hyperspectral { .. } => continue,
            };
            for column in measured {
                if let Some(role) = files.get(file).and_then(|roles| roles.get(column)) {
                    return Err(err(format!("source '{}' in '{file}' cannot use column '{column}' as a measurement because it is declared as {role}", source.id())));
                }
            }
        }
        Ok(())
    }
}

fn validate_dense(source: &SourceDeclaration) -> Result<(), SpecError> {
    roles::validate_source_fields(source)?;
    let profile = source.profile.as_str();
    let modality = source.modality.as_str();
    let valid = match (profile, modality) {
        ("numeric_csv", "spectroscopy" | "genetics" | "tabular") => {
            source.sample_id.is_some() && source.features.is_some()
        }
        ("timeseries_csv", "timeseries") => {
            source.sample_id.is_some() && source.features.is_some() && source.time.is_some()
        }
        ("vcf_gt_dosage", "genetics") => true,
        ("png_manifest", "image") => {
            matches!(source.shape.as_deref(), Some([h, w, 1 | 3]) if *h > 0 && *w > 0)
        }
        _ => false,
    };
    if !valid || source.label.trim().is_empty() {
        return Err(err(format!("source '{}' has an incomplete or unsupported '{profile}' declaration for modality '{modality}'", source.id)));
    }
    if let Some(features) = &source.features {
        distinct(features, "dense source features")?;
    }
    if matches!(modality, "timeseries" | "spectroscopy") {
        let axis = source
            .axis
            .as_ref()
            .ok_or_else(|| err(format!("source '{}' requires a declared axis", source.id)))?;
        let valid_kind = if modality == "timeseries" {
            axis.kind == "time"
        } else {
            matches!(
                axis.kind.as_str(),
                "wavelength" | "wavenumber" | "frequency" | "index"
            )
        };
        if !valid_kind
            || axis.unit.trim().is_empty()
            || axis.values.is_empty()
            || axis.values.iter().any(|value| !value.is_finite())
            || !(axis.values.windows(2).all(|pair| pair[0] < pair[1])
                || axis.values.windows(2).all(|pair| pair[0] > pair[1]))
            || (modality == "spectroscopy"
                && source
                    .features
                    .as_ref()
                    .is_none_or(|values| values.len() != axis.values.len()))
        {
            return Err(err(format!("source '{}' requires a finite monotonic {modality} axis with an explicit kind and unit", source.id)));
        }
    }
    Ok(())
}

fn validate_unit(unit: Option<&str>) -> Result<(), SpecError> {
    if unit.is_some_and(|value| value.trim().is_empty()) {
        return Err(err("a declared unit must be nonempty"));
    }
    Ok(())
}

fn declare_binding<'a>(
    names: &mut BTreeMap<String, &'a str>,
    name: &'a str,
) -> Result<(), SpecError> {
    if !portable_input(name) {
        return Err(err(format!(
            "'{name}' must be an exact portable relative input name"
        )));
    }
    if let Some(previous) = names.insert(name.to_ascii_lowercase(), name) {
        if previous != name {
            return Err(err(format!(
                "ambiguous input names '{previous}' and '{name}'"
            )));
        }
    }
    Ok(())
}

fn reserve<'a>(
    files: &mut BTreeMap<&'a str, BTreeMap<&'a str, &'static str>>,
    file: &'a str,
    column: &'a str,
    role: &'static str,
) -> Result<(), SpecError> {
    let roles = files.entry(file).or_default();
    if roles
        .insert(column, role)
        .is_some_and(|previous| previous != role)
    {
        return Err(err(format!(
            "column '{column}' in '{file}' has conflicting roles including {role}"
        )));
    }
    Ok(())
}

/// Discover the bound PNG and VCF assets which require the Formats owner decoder.
pub fn file_decode_requests(
    manifest: &FileManifest,
    files: &BTreeMap<String, Vec<u8>>,
    limits: TabularReadLimits,
) -> Result<Vec<(String, String)>, SpecError> {
    manifest.validate()?;
    let dense = manifest.sources.iter().filter_map(|source| match source {
        FileSourceDeclaration::Dense { declaration, .. } => Some(declaration),
        _ => None,
    });
    let requests = decode_requests(dense, files, limits)?;
    let mut names = BTreeMap::new();
    for name in manifest
        .csv_bindings()
        .chain(requests.iter().map(|(name, _)| name.as_str()))
    {
        declare_binding(&mut names, name)?;
    }
    let non_hyperspectral = names.values().copied().collect::<BTreeSet<_>>();
    for source in &manifest.sources {
        if let FileSourceDeclaration::Hyperspectral { regions, .. } = source {
            for name in regions.iter().flat_map(|region| region.files.values()) {
                declare_binding(&mut names, name)?;
                if non_hyperspectral.contains(name.as_str()) {
                    return Err(err(format!(
                        "hyperspectral input '{name}' also has a tabular or decoded-asset role"
                    )));
                }
            }
        }
    }
    Ok(requests)
}

/// Assemble one file-backed declaration from exact name bindings and owner decodes.
/// The hyperspectral callback returns decoded regions in the admitted order and their
/// charged byte count. The byte limit covers decoded asset and measurement buffers.
/// The CSV limits also bound working shapes and the aggregate tabular cell count.
pub fn assemble_file_manifest<C>(
    manifest: &FileManifest,
    files: &BTreeMap<String, Vec<u8>>,
    decoded: &BTreeMap<String, DecodedAsset>,
    limits: TabularReadLimits,
    max_decoded_bytes: usize,
    mut decode_hyperspectral: impl FnMut(
        &HyperspectralDeclaration,
        usize,
    ) -> Result<BoundHyperspectral<C>, SpecError>,
) -> Result<FileDataset<C>, SpecError> {
    let canonical = manifest.canonical_json()?;
    // Register the exact logical paths used, including the PNG paths read from CSV.
    let mut names = BTreeMap::new();
    declare_binding(&mut names, &manifest.metadata.file)?;
    let requests = file_decode_requests(manifest, files, limits)?;
    let mut budget = Budget {
        cells: limits.max_cells,
        bytes: max_decoded_bytes,
    };
    for (name, _) in &requests {
        declare_binding(&mut names, name)?;
        let asset = decoded
            .get(name)
            .ok_or_else(|| err(format!("Formats decode is missing for '{name}'")))?;
        budget.charge(0, asset.decoded_bytes().ok_or_else(budget_error)?)?;
    }
    for source in &manifest.sources {
        match source {
            FileSourceDeclaration::Dense { declaration, .. } => {
                declare_binding(&mut names, &declaration.file)?
            }
            FileSourceDeclaration::TypedCsv { file, .. }
            | FileSourceDeclaration::RaggedCsv { file, .. } => declare_binding(&mut names, file)?,
            FileSourceDeclaration::Hyperspectral { .. } => {}
        }
    }
    let mut file_sha256 = names
        .into_values()
        .map(|name| Ok((name.to_owned(), source_digest(files, name)?)))
        .collect::<Result<BTreeMap<_, _>, SpecError>>()?;
    let cohort = {
        let metadata = table(&manifest.metadata.file, files, limits)?;
        materialize_cohort(&manifest.metadata, &metadata, &mut budget)?
    };
    let ids = &cohort.sample_ids;
    let mut sources = Vec::new();
    for declaration in &manifest.sources {
        let id = declaration.id();
        let (presence, payload) = match declaration {
            FileSourceDeclaration::Dense {
                declaration,
                allow_missing,
            } => {
                let source = assemble_dense_source(
                    declaration,
                    ids,
                    files,
                    decoded,
                    limits,
                    budget.cells.min((budget.bytes / 9) as u64),
                    *allow_missing,
                )?;
                budget.charge_cells(source.data.len(), 9)?;
                let present = presence(ids, &source.sample_ids);
                (
                    present,
                    FilePayload::Dense {
                        source: Box::new(source),
                    },
                )
            }
            FileSourceDeclaration::TypedCsv {
                file,
                sample_id,
                columns,
                allow_missing,
                ..
            } => {
                let table = table(file, files, limits)?;
                let actual = table.strings(sample_id)?;
                let indices = order(ids, &actual, id, *allow_missing)?;
                let present = presence(ids, &actual);
                budget.charge_cells(
                    ids.len()
                        .checked_mul(columns.len())
                        .ok_or_else(budget_error)?,
                    JSON_CELL_BYTES + size_of::<bool>(),
                )?;
                let mut ordered_rows = indices.into_iter();
                let rows = present
                    .iter()
                    .map(|&present| if present { ordered_rows.next() } else { None })
                    .collect::<Vec<_>>();
                let columns = columns
                    .iter()
                    .map(|column| materialize_column(column, &table, &rows, &mut budget))
                    .collect::<Result<_, _>>()
                    .map_err(|error: SpecError| {
                        err(format!("source '{id}' in '{file}': {}", error.message))
                    })?;
                (present, FilePayload::Typed { columns })
            }
            FileSourceDeclaration::RaggedCsv {
                file,
                sample_id,
                time,
                time_unit,
                time_reference,
                channels,
                allow_missing,
                ..
            } => {
                let table = table(file, files, limits)?;
                budget.charge_ragged(table.rows.len(), channels.len(), ids.len())?;
                let mut source =
                    materialize_ragged(id, &table, sample_id, time, time_unit, channels)?;
                normalize_ragged(&mut source, ids, !allow_missing, true)
                    .map_err(|error| err(format!("source '{id}' in '{file}': {error}")))?;
                let present = serde_json::from_value(source["presence_mask"]["values"].clone())
                    .map_err(|error| err(error.to_string()))?;
                (
                    present,
                    FilePayload::Ragged {
                        source,
                        channels: channels.clone(),
                        time_reference: time_reference.clone(),
                    },
                )
            }
            FileSourceDeclaration::Hyperspectral {
                format,
                regions,
                allow_missing,
                ..
            } => {
                let actual = regions
                    .iter()
                    .map(|region| region.sample_id.clone())
                    .collect::<Vec<_>>();
                let indices = order(ids, &actual, id, *allow_missing)?;
                let declaration = HyperspectralDeclaration {
                    id: id.into(),
                    format: format.clone(),
                    regions: indices
                        .into_iter()
                        .map(|row| regions[row].clone())
                        .collect(),
                };
                let bound = decode_hyperspectral(&declaration, budget.bytes)?;
                if bound.regions.len() != declaration.regions.len() {
                    return Err(err(format!(
                        "source '{id}' decoder returned a different hyperspectral region count"
                    )));
                }
                budget.charge(0, bound.decoded_bytes)?;
                let expected = declaration
                    .regions
                    .iter()
                    .flat_map(|r| r.files.values())
                    .collect::<BTreeSet<_>>();
                if !expected.into_iter().eq(bound.file_sha256.keys()) {
                    return Err(err(format!(
                        "source '{id}' decoder returned a different hyperspectral file binding"
                    )));
                }
                for (file, hash) in bound.file_sha256 {
                    if hash.len() != 64
                        || !hash
                            .bytes()
                            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                    {
                        return Err(err(format!(
                            "source '{id}' decoder returned an invalid SHA-256 for '{file}'"
                        )));
                    }
                    if file_sha256.get(&file).is_some_and(|known| known != &hash) {
                        return Err(err(format!(
                            "source '{id}' decoder returned inconsistent bytes for '{file}'"
                        )));
                    }
                    file_sha256.insert(file, hash);
                }
                (
                    presence(ids, &actual),
                    FilePayload::Hyperspectral {
                        regions: bound.regions,
                    },
                )
            }
        };
        sources.push(FileSource {
            id: id.into(),
            presence,
            payload,
        });
    }
    let mut digest = Sha256::new();
    digest.update(b"nirs4all.multimodal-import.v2\0");
    digest.update(canonical.as_bytes());
    digest.update(serde_json::to_vec(&file_sha256).map_err(|error| err(error.to_string()))?);
    Ok(FileDataset {
        schema: FILE_MANIFEST_SCHEMA,
        name: manifest.name.clone(),
        fingerprint: format!("{:x}", digest.finalize()),
        manifest_sha256: format!("{:x}", Sha256::digest(canonical.as_bytes())),
        cohort,
        sources,
        file_sha256,
        provenance: manifest.provenance.clone(),
        projection_budget: budget,
    })
}

fn presence(ids: &[String], actual: &[String]) -> Vec<bool> {
    let actual = actual.iter().collect::<BTreeSet<_>>();
    ids.iter().map(|id| actual.contains(id)).collect()
}

const JSON_CELL_BYTES: usize = size_of::<Value>();

#[derive(Debug)]
struct Budget {
    cells: u64,
    bytes: usize,
}

fn budget_error() -> SpecError {
    err("file-backed dataset exceeds the host decoded byte or cell budget")
}

impl Budget {
    fn charge(&mut self, cells: usize, bytes: usize) -> Result<(), SpecError> {
        self.cells = self
            .cells
            .checked_sub(cells as u64)
            .ok_or_else(budget_error)?;
        self.bytes = self.bytes.checked_sub(bytes).ok_or_else(budget_error)?;
        Ok(())
    }

    fn charge_cells(&mut self, cells: usize, width: usize) -> Result<(), SpecError> {
        self.charge(cells, cells.checked_mul(width).ok_or_else(budget_error)?)
    }

    fn charge_ragged(
        &mut self,
        points: usize,
        channels: usize,
        samples: usize,
    ) -> Result<(), SpecError> {
        // Normalization gathers both values and masks in cohort order while
        // retaining the original arrays. Each point also has a nested row and
        // a time coordinate, and each sample has offsets and presence flags.
        let cells = points.checked_mul(channels).ok_or_else(budget_error)?;
        self.charge_cells(cells, 4 * JSON_CELL_BYTES)?;
        let point_bytes = points
            .checked_mul(7 * JSON_CELL_BYTES + size_of::<(f64, &Table)>())
            .ok_or_else(budget_error)?;
        let sample_bytes = samples
            .checked_mul(6 * JSON_CELL_BYTES)
            .ok_or_else(budget_error)?;
        self.charge(
            0,
            point_bytes
                .checked_add(sample_bytes)
                .ok_or_else(budget_error)?,
        )
    }
}

fn materialize_cohort(
    decl: &FileMetadata,
    table: &Table,
    budget: &mut Budget,
) -> Result<FileCohort, SpecError> {
    let sample_ids = table.strings(&decl.sample_id)?;
    distinct(&sample_ids, "cohort sample IDs")?;
    let labelled = |col: Option<&String>| -> Result<Option<Vec<String>>, SpecError> {
        let Some(col) = col else {
            return Ok(None);
        };
        let values = table.strings(col)?;
        if values.iter().any(|label| label.trim().is_empty()) {
            return Err(err(format!(
                "cohort column '{col}' requires complete labels"
            )));
        }
        Ok(Some(values))
    };
    let group_ids = labelled(decl.group.as_ref())?;
    let partitions = labelled(decl.partition.as_ref())?;
    let origin_ids = labelled(decl.origin.as_ref())?;
    let independent_unit_ids = labelled(decl.independent_unit.as_ref())?;
    let repetition_ids = labelled(decl.repetition.as_ref())?;
    let fold_ids = decl
        .fold
        .as_ref()
        .map(|col| {
            table.strings(col).map(|values| {
                values
                    .into_iter()
                    .map(|f| (!f.trim().is_empty()).then_some(f))
                    .collect::<Vec<_>>()
            })
        })
        .transpose()?;
    let mut warnings = Vec::new();
    if let Some(partitions) = &partitions {
        if partitions
            .iter()
            .any(|part| !matches!(part.as_str(), "train" | "test" | "predict"))
        {
            return Err(err("partitions must be train, test or predict"));
        }
        if fold_ids.as_ref().is_some_and(|folds| {
            folds
                .iter()
                .zip(partitions)
                .any(|(fold, part)| fold.is_some() && part != "train")
        }) {
            return Err(err("only training samples can declare folds"));
        }
        let groups = group_ids.as_ref();
        warnings.extend(groups.and_then(|g| shared_group_warning(g, partitions)));
        for labels in [&group_ids, &origin_ids, &independent_unit_ids]
            .into_iter()
            .flatten()
        {
            let mut memberships = BTreeMap::new();
            for (row, label) in labels.iter().enumerate() {
                // A group can also have rows outside the training data.
                if partitions[row] != "train" && groups.is_some_and(|g| std::ptr::eq(g, labels)) {
                    continue;
                }
                let membership = (
                    &partitions[row],
                    fold_ids.as_ref().and_then(|folds| folds[row].as_ref()),
                );
                if memberships
                    .insert(label, membership)
                    .is_some_and(|prev| prev != membership)
                {
                    return Err(err(format!("cohort group, acquisition origin or independent unit '{label}' crosses declared partitions or folds")));
                }
            }
        }
    }
    if let Some(units) = &independent_unit_ids {
        let mut repeated = BTreeSet::new();
        for (row, unit) in units.iter().enumerate() {
            if !repeated.insert((unit, repetition_ids.as_ref().map(|ids| &ids[row]))) {
                return Err(err(format!(
                    "cohort independent unit '{unit}' requires distinct repetition labels"
                )));
            }
        }
    }
    budget.charge_cells(
        sample_ids
            .len()
            .checked_mul(decl.targets.len())
            .ok_or_else(budget_error)?,
        JSON_CELL_BYTES + size_of::<bool>(),
    )?;
    let mut targets = Vec::new();
    for target in &decl.targets {
        let column = table.column(&target.column)?;
        let values = table
            .rows
            .iter()
            .zip(&sample_ids)
            .map(|(row, sample)| {
                let cell = &row[column];
                let value = match &target.classes {
                    Some(_) if cell.is_empty() => Value::Null,
                    Some(classes) if classes.contains(cell) => {
                        budget.charge(0, cell.len())?;
                        json!(cell)
                    }
                    Some(_) => {
                        return Err(err(format!(
                            "target '{}' sample '{sample}' has undeclared class '{cell}'",
                            target.column
                        )))
                    }
                    None => json!(numeric(cell)?),
                };
                if value.is_null() && !target.allow_missing {
                    return Err(err(format!(
                        "target '{}' is missing for sample '{sample}'",
                        target.column
                    )));
                }
                Ok(value)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let validity = values.iter().map(|value| !value.is_null()).collect();
        targets.push(FileTarget {
            name: target.column.clone(),
            unit: target.unit.clone(),
            classes: target.classes.clone(),
            values,
            validity,
        });
    }
    Ok(FileCohort {
        sample_ids,
        group_ids,
        partitions,
        origin_ids,
        independent_unit_ids,
        repetition_ids,
        fold_ids,
        targets,
        warnings,
    })
}

fn materialize_column(
    decl: &TypedColumnDeclaration,
    table: &Table,
    rows: &[Option<usize>],
    budget: &mut Budget,
) -> Result<FileColumn, SpecError> {
    let column = table.column(&decl.name)?;
    let values = rows
        .iter()
        .map(|row| {
            let cell = row
                .map(|row| table.rows[row][column].as_str())
                .unwrap_or_default();
            if cell.is_empty() {
                return Ok(Value::Null);
            }
            let invalid = || {
                err(format!(
                    "typed column '{}' has invalid {:?} cell '{cell}'",
                    decl.name, decl.dtype
                ))
            };
            match decl.dtype {
                ColumnType::Boolean => cell
                    .parse::<bool>()
                    .map(|v| json!(v))
                    .map_err(|_| invalid()),
                ColumnType::Int64 => cell.parse::<i64>().map(|v| json!(v)).map_err(|_| invalid()),
                ColumnType::Float64 => numeric(cell)?.map(|v| json!(v)).ok_or_else(invalid),
                ColumnType::Text | ColumnType::Categorical => {
                    if decl
                        .categories
                        .as_ref()
                        .is_some_and(|classes| !classes.iter().any(|label| label == cell))
                    {
                        return Err(invalid());
                    }
                    budget.charge(0, cell.len())?;
                    Ok(json!(cell))
                }
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let validity = values.iter().map(|value| !value.is_null()).collect();
    Ok(FileColumn {
        declaration: decl.clone(),
        values,
        validity,
    })
}

fn materialize_ragged(
    id: &str,
    table: &Table,
    sample_id: &str,
    time: &str,
    time_unit: &str,
    channels: &[ChannelDeclaration],
) -> Result<Value, SpecError> {
    let id_col = table.column(sample_id)?;
    let time_col = table.column(time)?;
    let columns = channels
        .iter()
        .map(|channel| table.column(&channel.name))
        .collect::<Result<Vec<_>, _>>()?;
    let mut by_sample = BTreeMap::<&str, Vec<(f64, &Vec<String>)>>::new();
    for row in &table.rows {
        let time = numeric(&row[time_col])?.ok_or_else(|| {
            err(format!(
                "source '{id}' sample '{}' has a missing time coordinate",
                row[id_col]
            ))
        })?;
        by_sample.entry(&row[id_col]).or_default().push((time, row));
    }
    let mut ids = Vec::new();
    let mut offsets = vec![0];
    let mut coords = Vec::new();
    let mut packed = Vec::new();
    let mut mask = Vec::new();
    for (sample, mut points) in by_sample {
        ids.push(sample);
        points.sort_by(|(a, _), (b, _)| a.total_cmp(b));
        for (time, row) in points {
            coords.push(time);
            let values = columns
                .iter()
                .map(|&column| numeric(&row[column]))
                .collect::<Result<Vec<_>, _>>()?;
            mask.push(values.iter().map(Option::is_some).collect::<Vec<_>>());
            packed.push(
                values
                    .into_iter()
                    .map(Option::unwrap_or_default)
                    .collect::<Vec<_>>(),
            );
        }
        offsets.push(coords.len());
    }
    let width = channels.len();
    let names = channels
        .iter()
        .map(|channel| &channel.name)
        .collect::<Vec<_>>();
    Ok(json!({
        "source_kind": "ragged_series", "name": id, "sample_ids": ids,
        "representation_id": "series_mv", "axes": ["sample", "time", "variable"],
        "array": {"dtype":"float64", "shape":[coords.len(), width], "values":packed},
        "offsets": {"dtype":"int64", "shape":[offsets.len()], "values":offsets},
        "time_coordinates": {"dtype":"float64", "shape":[coords.len()], "values":coords},
        "channel_names": names, "time_unit": time_unit,
        "presence_mask": {"dtype":"bool", "shape":[ids.len()], "values":vec![true; ids.len()]},
        "value_validity": {"dtype":"bool", "shape":[coords.len(), width], "values":mask},
    }))
}
