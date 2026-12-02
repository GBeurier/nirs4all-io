// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_data::{
    hyperspectral_cube, AxisKind, AxisSpec, CoordinateDType, CoordinateSpec, CoordinateValues,
    DatasetSchema, NdTensorDType, NdTensorStore, ObservationId, SampleId, SampleRelation,
    SampleRelationTable, SourceDescriptor, SourceGranularity, SourceId,
};
use nirs4all_io::materialize::envi::{
    AxisKind as FormatsAxisKind, AxisOrder, EnviCubeRegion, SpectralAxis,
};
use nirs4all_io::materialize::{HyperspectralCubeDType, HyperspectralCubeRegion};
use nirs4all_io_core::materialize::envi::ENVI_CUBE_FORMAT;
use nirs4all_io_core::spec::SpecError;
use serde_json::{json, Value};

use crate::envi_source::{project_envi_cohort, EnviAuthority};
use crate::err;
use crate::imported_source::{
    content_digest, declared_groups, observation_id, tensor_pair, SourceProvider,
};

impl SourceProvider {
    /// Project IO's native ENVI windows as an unlabeled `cube_hwb` source.
    ///
    /// One window supplies each exact sample ID. The windows must share dtype,
    /// shape, ROI origin, axis coordinates, declared calibration and band quality.
    /// Each sample retains its own file provenance and ENVI metadata.
    pub fn from_envi_regions(
        source_id: &SourceId,
        regions: Vec<(SampleId, EnviCubeRegion)>,
    ) -> Result<Self, SpecError> {
        Self::project_envi_regions(source_id, regions, None)
    }

    pub(super) fn project_envi_regions(
        source_id: &SourceId,
        regions: Vec<(SampleId, EnviCubeRegion)>,
        authority: Option<EnviAuthority>,
    ) -> Result<Self, SpecError> {
        let sample_ids = regions
            .iter()
            .map(|(sample, _)| sample.clone())
            .collect::<Vec<_>>();
        let observations = sample_ids
            .iter()
            .map(|sample| observation_id(source_id, sample.as_str()))
            .collect::<Result<Vec<_>, _>>()?;
        let observed = regions
            .iter()
            .map(|(sample, region)| (sample, region))
            .collect::<Vec<_>>();
        let band_profile = standalone_envi_profile(source_id, &observed)?;
        let CubeParts {
            mut descriptor,
            store,
            mut identity,
            origin,
        } = build_cube(source_id, &observed, &observations, None)?;
        descriptor.schema = BTreeMap::from([
            ("io.envi_window_origin".into(), json!(origin)),
            ("io.envi_band_profile".into(), band_profile),
        ]);
        let mut relations = regions
            .into_iter()
            .zip(observations)
            .map(|((sample_id, region), observation_id)| SampleRelation {
                observation_id,
                sample_id,
                source_id: Some(source_id.clone()),
                target_id: None,
                group_id: None,
                origin_id: None,
                repetition_id: None,
                augmented: false,
                excluded: false,
                metadata: BTreeMap::from([
                    ("io.envi_metadata".into(), json!(region.metadata)),
                    ("io.envi_provenance".into(), json!(region.provenance)),
                ]),
                tags: Vec::new(),
                augmentation: None,
            })
            .collect::<Vec<_>>();
        let mut provenance = json!({"window_origin": origin});
        if let Some(authority) = &authority {
            identity["recipe_sha256"] = json!(authority.recipe_sha256);
            provenance["recipe_sha256"] = json!(authority.recipe_sha256);
        }
        let cohort = authority
            .as_ref()
            .and_then(|authority| authority.cohort.as_ref());
        let (targets, target_ids, target_tables) = match cohort {
            Some(cohort) => {
                provenance["cohort_schema"] = cohort["schema"].clone();
                project_envi_cohort(cohort, &sample_ids, &mut relations)?
            }
            None => Default::default(),
        };
        let schema = DatasetSchema {
            dataset_id: format!(
                "envi.{}",
                content_digest(b"nirs4all-io.envi-cohort.v1\0", identity)?,
            ),
            sample_ids,
            sources: vec![descriptor],
            targets,
            metadata: BTreeMap::new(),
            metadata_schema: None,
            groups: if cohort.is_some() {
                vec![declared_groups("group_id")?]
            } else {
                Vec::new()
            },
            folds: Vec::new(),
        };
        Self::new(
            if authority.is_some() {
                "nirs4all-io.envi-source.v1"
            } else {
                "nirs4all-io.envi-region.v1"
            },
            schema,
            SampleRelationTable { rows: relations },
            store,
            (target_ids, target_tables),
            provenance,
            None,
        )
    }
}

/// Bind the observed cubes to their present rows in the canonical file cohort.
pub(super) fn file_cube_parts(
    source_id: &SourceId,
    regions: &[HyperspectralCubeRegion],
    samples: &[SampleId],
    presence: &[bool],
    observations: &[ObservationId],
) -> Result<(SourceDescriptor, NdTensorStore), SpecError> {
    let bound = samples
        .iter()
        .zip(presence)
        .filter(|(_, have)| **have)
        .map(|(sample, _)| sample)
        .zip(regions)
        .collect::<Vec<_>>();
    let cube = build_cube(source_id, &bound, observations, Some(presence))?;
    Ok((cube.descriptor, cube.store))
}

struct CubeParts {
    descriptor: SourceDescriptor,
    store: NdTensorStore,
    identity: Value,
    origin: [usize; 2],
}

fn build_cube(
    source_id: &SourceId,
    regions: &[(&SampleId, &HyperspectralCubeRegion)],
    observations: &[ObservationId],
    presence: Option<&[bool]>,
) -> Result<CubeParts, SpecError> {
    let (_, first) = regions
        .first()
        .ok_or_else(|| err("at least one hyperspectral region is required"))?;
    let (dtype, dtype_name) = match first.dtype {
        HyperspectralCubeDType::U8 => (NdTensorDType::U8, "uint8"),
        HyperspectralCubeDType::U16 => (NdTensorDType::U16, "uint16"),
        HyperspectralCubeDType::U32 => (NdTensorDType::U32, "uint32"),
        HyperspectralCubeDType::I16 => (NdTensorDType::I16, "int16"),
        HyperspectralCubeDType::I32 => (NdTensorDType::I32, "int32"),
        HyperspectralCubeDType::F32 => (NdTensorDType::F32, "float32"),
        HyperspectralCubeDType::F64 => (NdTensorDType::F64, "float64"),
    };
    let band_kind = match &first.bands.kind {
        FormatsAxisKind::Wavelength => AxisKind::Wavelength,
        FormatsAxisKind::Wavenumber => AxisKind::Wavenumber,
        FormatsAxisKind::Frequency => AxisKind::Frequency,
        FormatsAxisKind::Index => AxisKind::Feature,
        _ => {
            return Err(err(
                "the hyperspectral band axis kind has no DMD cube mapping",
            ))
        }
    };
    let [height, width, bands] = first.shape;
    let mut repr = hyperspectral_cube();
    repr.dtype = Some(dtype_name.into());
    repr.axes[0].size = Some(observations.len());
    repr.axes[1] = cube_axis("height", AxisKind::Height, height, &first.rows)?;
    repr.axes[2] = cube_axis("width", AxisKind::Width, width, &first.columns)?;
    repr.axes[3] = cube_axis("band", band_kind, bands, &first.bands)?;
    let shape = vec![observations.len(), height, width, bands];
    let voxels = height
        .checked_mul(width)
        .and_then(|pixels| pixels.checked_mul(bands))
        .ok_or_else(|| err("hyperspectral region voxel count overflow"))?;
    let scene_bytes = voxels
        .checked_mul(dtype.element_size())
        .ok_or_else(|| err("hyperspectral region byte count overflow"))?;
    let mut unique = BTreeSet::new();
    let mut scenes = BTreeMap::new();
    for (sample, region) in regions {
        if !unique.insert(sample) {
            return Err(err(format!(
                "hyperspectral source '{source_id}' repeats sample '{sample}'"
            )));
        }
        if region.dtype != first.dtype
            || region.origin != first.origin
            || region.shape != first.shape
            || region.rows != first.rows
            || region.columns != first.columns
            || region.bands != first.bands
        {
            return Err(err(format!("hyperspectral source `{source_id}` sample `{sample}` has a different dtype, ROI origin, shape, or coordinates")));
        }
        if region.profile != first.profile {
            return Err(err(format!(
                "hyperspectral source `{source_id}` sample `{sample}` has an incompatible measurement profile"
            )));
        }
        if region.values.len() != scene_bytes || region.validity.len() != voxels {
            return Err(err(format!("hyperspectral source `{source_id}` sample `{sample}` has unaligned voxel values or validity")));
        }
        let mut hashes = region
            .provenance
            .sources
            .iter()
            .map(|file| file.sha256.clone())
            .collect::<Vec<_>>();
        hashes.sort();
        scenes.insert(sample.to_string(), hashes);
    }
    let mut values = Vec::new();
    let mut validity = Vec::new();
    for (buffer, row_bytes) in [(&mut values, scene_bytes), (&mut validity, voxels)] {
        let len = observations
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| err("hyperspectral tensor size overflow"))?;
        buffer.try_reserve_exact(len).map_err(err)?;
    }
    let mut observed = regions.iter();
    for row in 0..observations.len() {
        if presence.is_none_or(|mask| mask[row]) {
            let (_, region) = observed
                .next()
                .ok_or_else(|| err("hyperspectral regions do not match tensor rows"))?;
            values.extend_from_slice(&region.values);
            validity.extend_from_slice(&region.validity);
        } else {
            values.resize(values.len() + scene_bytes, 0);
            validity.resize(validity.len() + voxels, 0);
        }
    }
    if observed.next().is_some() {
        return Err(err("hyperspectral regions do not match tensor rows"));
    }
    let origin = first.origin;
    let store = tensor_pair(
        &repr,
        dtype,
        shape,
        observations.to_vec(),
        values,
        validity,
        presence.map(<[bool]>::to_vec),
    )?;
    Ok(CubeParts {
        descriptor: SourceDescriptor {
            id: source_id.clone(),
            name: source_id.to_string(),
            type_id: repr.type_id.clone(),
            modality: "hyperspectral".into(),
            native_representation: repr,
            sample_key: "sample_id".into(),
            granularity: SourceGranularity::PerSample,
            schema: BTreeMap::from([
                ("io.hyperspectral_window_origin".into(), json!(origin)),
                ("io.hyperspectral_profile".into(), json!(first.profile)),
            ]),
            tags: BTreeMap::new(),
            shape_contract: None,
        },
        store,
        identity: json!({"scenes": scenes, "origin": origin, "shape": [height, width, bands]}),
        origin,
    })
}

// Preserve the explicitly ENVI recipe's descriptor and format-specific checks.
fn standalone_envi_profile(
    source_id: &SourceId,
    regions: &[(&SampleId, &EnviCubeRegion)],
) -> Result<Value, SpecError> {
    let (_, first) = regions
        .first()
        .ok_or_else(|| err("at least one ENVI region is required"))?;
    let calibration = envi_calibration(first)?;
    let metadata = &first.metadata["envi"];
    let ignore = metadata.get("data_ignore_value");
    let mut payloads = BTreeSet::new();
    for (sample, region) in regions {
        let current = envi_calibration(region)?;
        if let Some(field) = calibration
            .keys()
            .chain(current.keys())
            .find(|&field| calibration.get(field) != current.get(field))
        {
            let field = if field == "bad_band_list" {
                "bbl (bad band list)".into()
            } else {
                field.replace('_', " ")
            };
            return Err(err(format!(
                "ENVI source `{source_id}` sample `{sample}` has conflicting {field}"
            )));
        }
        if region.metadata["envi"].get("data_ignore_value") != ignore {
            return Err(err(format!(
                "ENVI source `{source_id}` sample `{sample}` has conflicting data ignore value"
            )));
        }
        let payload = region
            .provenance
            .sources
            .iter()
            .find(|file| file.role == "binary")
            .ok_or_else(|| err("ENVI binary provenance is required for cube stacking"))?;
        if !payloads.insert(payload.sha256.as_str()) {
            return Err(err(format!(
                "ENVI source `{source_id}` sample `{sample}` repeats a binary payload"
            )));
        }
    }
    Ok(json!({
        "bbl": metadata.get("bbl"),
        "wavelength_units": metadata.get("wavelength_units"),
        "data_ignore_value": ignore,
        "calibration": calibration,
    }))
}

fn envi_calibration(region: &EnviCubeRegion) -> Result<&serde_json::Map<String, Value>, SpecError> {
    let is_admitted = region.provenance.format == ENVI_CUBE_FORMAT
        && region
            .provenance
            .sources
            .iter()
            .any(|file| file.role == "header")
        && region.metadata.get("envi").is_some_and(Value::is_object);
    if !is_admitted {
        return Err(err(
            "ENVI header provenance and metadata are required for cube stacking",
        ));
    }
    region
        .metadata
        .get("io_envi_calibration")
        .and_then(Value::as_object)
        .ok_or_else(|| err("Formats ENVI calibration metadata is required for cube stacking"))
}

fn cube_axis(
    name: &str,
    kind: AxisKind,
    size: usize,
    axis: &SpectralAxis,
) -> Result<AxisSpec, SpecError> {
    if axis.order == AxisOrder::NonMonotonic || size == 0 || axis.values.len() != size {
        return Err(err(format!(
            "hyperspectral `{name}` axis requires one ordered coordinate per element"
        )));
    }
    let axis = AxisSpec {
        name: name.into(),
        kind,
        unit: Some(axis.unit.clone()),
        size: Some(size),
        variable: false,
        coordinate: Some(CoordinateSpec {
            dtype: CoordinateDType::Numeric,
            ordered: true,
            values: CoordinateValues::Explicit {
                values: axis.values.iter().copied().map(Value::from).collect(),
            },
        }),
    };
    axis.validate().map_err(err)?;
    Ok(axis)
}
