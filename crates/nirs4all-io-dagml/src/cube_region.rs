// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_data::{
    hyperspectral_cube, AxisKind, AxisSpec, CoordinateDType, CoordinateSpec, CoordinateValues,
    DatasetSchema, NdTensorDType, SampleId, SampleRelation, SampleRelationTable, SourceDescriptor,
    SourceGranularity, SourceId,
};
use nirs4all_io::materialize::envi::{
    AxisKind as FormatsAxisKind, AxisOrder, EnviCubeDType, EnviCubeRegion, SpectralAxis,
};
use nirs4all_io_core::materialize::envi::ENVI_CUBE_FORMAT;
use nirs4all_io_core::spec::SpecError;
use serde_json::{json, Value};

use crate::err;
use crate::imported_source::{content_digest, observation_id, tensor_pair, SourceProvider};

impl SourceProvider {
    /// Project IO's native ENVI windows as an unlabeled `cube_hwb` source.
    ///
    /// One window supplies each exact sample ID. The windows must share dtype,
    /// shape, ROI origin and axis coordinates. Spatial reference and file
    /// provenance may vary per sample and travel with its relation. DMD
    /// supports exact u8, i32, f32 and f64 values here.
    pub fn from_envi_regions(
        source_id: &SourceId,
        regions: Vec<(SampleId, EnviCubeRegion)>,
    ) -> Result<Self, SpecError> {
        let (_, first) = regions
            .first()
            .ok_or_else(|| err("at least one ENVI region is required"))?;
        let (dtype, dtype_name) = match first.dtype {
            EnviCubeDType::U8 => (NdTensorDType::U8, "uint8"),
            EnviCubeDType::I32 => (NdTensorDType::I32, "int32"),
            EnviCubeDType::F32 => (NdTensorDType::F32, "float32"),
            EnviCubeDType::F64 => (NdTensorDType::F64, "float64"),
            _ => {
                return Err(err(format!(
                    "ENVI source `{source_id}` dtype {:?} has no exact DMD tensor dtype",
                    first.dtype
                )))
            }
        };
        let band_kind = match &first.bands.kind {
            FormatsAxisKind::Wavelength => AxisKind::Wavelength,
            FormatsAxisKind::Wavenumber => AxisKind::Wavenumber,
            FormatsAxisKind::Frequency => AxisKind::Frequency,
            FormatsAxisKind::Index => AxisKind::Feature,
            _ => return Err(err("the ENVI band axis kind has no DMD cube mapping")),
        };
        let mut representation = hyperspectral_cube();
        representation.dtype = Some(dtype_name.into());
        representation.axes[0].size = Some(regions.len());
        let [height, width, bands] = first.shape;
        representation.axes[1] = cube_axis("height", AxisKind::Height, height, &first.rows)?;
        representation.axes[2] = cube_axis("width", AxisKind::Width, width, &first.columns)?;
        representation.axes[3] = cube_axis("band", band_kind, bands, &first.bands)?;
        let shape = vec![regions.len(), height, width, bands];
        let voxels = height
            .checked_mul(width)
            .and_then(|pixels| pixels.checked_mul(bands))
            .ok_or_else(|| err("ENVI region voxel count overflow"))?;
        let scene_bytes = voxels
            .checked_mul(dtype.element_size())
            .ok_or_else(|| err("ENVI region byte count overflow"))?;
        let mut unique = BTreeSet::new();
        let mut scenes = BTreeMap::new();
        let mut seen_files = BTreeSet::new();
        for (sample, region) in &regions {
            if !unique.insert(sample) {
                return Err(err(format!(
                    "ENVI source `{source_id}` repeats sample `{sample}`"
                )));
            }
            if region.provenance.format != ENVI_CUBE_FORMAT
                || region.dtype != first.dtype
                || region.origin != first.origin
                || region.shape != first.shape
                || region.rows != first.rows
                || region.columns != first.columns
                || region.bands != first.bands
            {
                return Err(err(format!(
                    "ENVI source `{source_id}` sample `{sample}` has a different profile, dtype, ROI origin, shape, or coordinates"
                )));
            }
            if region.values.len() != scene_bytes || region.validity.len() != voxels {
                return Err(err(format!(
                    "ENVI source `{source_id}` sample `{sample}` has unaligned voxel values or validity"
                )));
            }
            let mut hashes = region
                .provenance
                .sources
                .iter()
                .map(|file| file.sha256.clone())
                .collect::<Vec<_>>();
            hashes.sort();
            if !seen_files.insert(hashes.clone()) {
                return Err(err(format!(
                    "ENVI source `{source_id}` sample `{sample}` repeats a header/payload pair"
                )));
            }
            scenes.insert(sample.to_string(), hashes);
        }

        let mut values = Vec::new();
        let mut validity = Vec::new();
        for (payload, row_bytes) in [(&mut values, scene_bytes), (&mut validity, voxels)] {
            let total = regions
                .len()
                .checked_mul(row_bytes)
                .ok_or_else(|| err("ENVI tensor size overflow"))?;
            payload.try_reserve_exact(total).map_err(err)?;
        }
        let origin = first.origin;
        let mut relations = Vec::with_capacity(regions.len());
        let mut observation_ids = Vec::with_capacity(regions.len());
        let mut sample_ids = Vec::with_capacity(regions.len());
        for (sample, region) in regions {
            let id = observation_id(source_id, sample.as_str())?;
            sample_ids.push(sample.clone());
            observation_ids.push(id.clone());
            values.extend(region.values);
            validity.extend(region.validity);
            relations.push(SampleRelation {
                observation_id: id,
                sample_id: sample,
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
            });
        }
        let store = tensor_pair(
            &representation,
            dtype,
            shape,
            observation_ids,
            values,
            validity,
        )?;
        let schema = DatasetSchema {
            dataset_id: format!(
                "envi.{}",
                content_digest(
                    b"nirs4all-io.envi-cohort.v1\0",
                    json!({"scenes": scenes, "origin": origin, "shape": [height, width, bands]})
                )?,
            ),
            sample_ids,
            sources: vec![SourceDescriptor {
                id: source_id.clone(),
                name: source_id.to_string(),
                type_id: representation.type_id.clone(),
                modality: "hyperspectral".into(),
                native_representation: representation,
                sample_key: "sample_id".into(),
                granularity: SourceGranularity::PerSample,
                schema: BTreeMap::from([("io.envi_window_origin".into(), json!(origin))]),
                tags: BTreeMap::new(),
                shape_contract: None,
            }],
            targets: BTreeMap::new(),
            metadata: BTreeMap::new(),
            metadata_schema: None,
            groups: Vec::new(),
            folds: Vec::new(),
        };
        Self::new(
            "nirs4all-io.envi-region.v1",
            schema,
            SampleRelationTable { rows: relations },
            store,
            (Vec::new(), BTreeMap::new()),
            json!({"window_origin": origin}),
            None,
        )
    }
}

fn cube_axis(
    name: &str,
    kind: AxisKind,
    size: usize,
    axis: &SpectralAxis,
) -> Result<AxisSpec, SpecError> {
    if axis.order == AxisOrder::NonMonotonic || size == 0 || axis.values.len() != size {
        return Err(err(format!(
            "ENVI `{name}` axis requires one ordered coordinate per element"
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
