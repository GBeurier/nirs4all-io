// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Project a source and its common cohort from an admitted file manifest.

use std::collections::BTreeMap;

use dag_ml_data::{
    gray_image, signal_1d, tabular_mixed, target_categorical, target_numeric, AxisKind,
    CoordinateDType, CoordinateSpec, CoordinateValues, CoordinatorTargetTable,
    CoordinatorTargetValue, DatasetSchema, GroupId, MetadataValueKind, MixedColumn, MixedTable,
    NdTensorDType, NdTensorStore, ObservationId, RepetitionId, RepresentationSpec, SampleId,
    SampleRelation, SampleRelationTable, SignalKind, SourceDescriptor, SourceGranularity, SourceId,
    TargetId,
};
use nirs4all_io::materialize::HyperspectralCubeRegion;
use nirs4all_io_core::multimodal_import::{
    file_manifest::{
        ColumnType, FileCohort, FileDataset, FilePayload, FileSource, FILE_MANIFEST_SCHEMA,
    },
    ImportedSource,
};
use nirs4all_io_core::SpecError;
use serde_json::{json, Value};

use crate::imported_source::{
    content_digest, declared_groups, observation_id, source_representation, tensor_store,
    RowPayload,
};
use crate::mixed_table::mixed_column;
use crate::packed_dataset::{packed_source_parts, PublicTargets};
use crate::{err, sanitize, MixedTableField, SourceProvider};

impl SourceProvider {
    /// Project the selected source and shared cohort from a materialized IO file manifest.
    /// Views include missing source rows and independently masked scalar targets.
    pub fn from_file_dataset(
        dataset: &FileDataset<HyperspectralCubeRegion>,
        source_id: &SourceId,
    ) -> Result<Self, SpecError> {
        if dataset.schema != FILE_MANIFEST_SCHEMA {
            return Err(err("expected an admitted IO v2 file-backed dataset"));
        }
        let source = dataset
            .sources
            .iter()
            .find(|source| source.id == source_id.as_str())
            .ok_or_else(|| err(format!("file-backed dataset has no source '{source_id}'")))?;
        let projection = FileProjection { dataset, source };
        let samples = projection.samples()?;
        let (relations, targets) = projection.relations(source_id, &samples)?;
        let observations = relations
            .rows
            .iter()
            .map(|row| row.observation_id.clone())
            .collect::<Vec<_>>();
        let (descriptor, store, row_payload) = match &source.payload {
            FilePayload::Dense { source: dense } => {
                if !samples
                    .iter()
                    .zip(&source.presence)
                    .filter(|(_, have)| **have)
                    .map(|(sample, _)| sample.as_str())
                    .eq(dense.sample_ids.iter().map(String::as_str))
                {
                    return Err(err(
                        "dense source observations do not match the cohort presence mask",
                    ));
                }
                let (repr, dtype) = dense_representation(dense, source_id, samples.len())?;
                check_tensor_budget(dataset, source_id, &dense.shape, dtype.element_size(), true)?;
                let store = tensor_store(
                    dense,
                    source_id,
                    &repr,
                    dtype,
                    observations,
                    Some(source.presence.clone()),
                )?;
                let mut schema = BTreeMap::from([
                    ("io.import_feature_names".into(), json!(dense.feature_names)),
                    (
                        "io.import_source_provenance".into(),
                        dense.provenance.clone(),
                    ),
                ]);
                if let Some(units) = &dense.variable_units {
                    schema.insert("io.variable_units".into(), json!(units));
                }
                if let Some(reference) = &dense.time_reference {
                    schema.insert("io.time_reference".into(), json!(reference));
                }
                (
                    descriptor(
                        source_id,
                        &dense.label,
                        &dense.modality,
                        repr,
                        SourceGranularity::PerSample,
                        schema,
                    ),
                    store,
                    None,
                )
            }
            FilePayload::Typed { columns } => {
                let mut fields = Vec::new();
                for column in columns {
                    let field = &column.declaration;
                    if items_match_mask(&column.values, &column.validity, samples.len()).is_err() {
                        return Err(err(format!(
                            "typed file column '{}' disagrees with its validity mask",
                            field.name
                        )));
                    }
                    let kind = match field.dtype {
                        ColumnType::Boolean => MetadataValueKind::Boolean,
                        ColumnType::Int64 => MetadataValueKind::Integer,
                        ColumnType::Float64 => MetadataValueKind::Number,
                        ColumnType::Text => MetadataValueKind::String,
                        ColumnType::Categorical => MetadataValueKind::Categorical,
                    };
                    let values = column.values.iter().collect::<Vec<_>>();
                    let field = MixedTableField {
                        name: field.name.clone(),
                        unit: field.unit.clone(),
                        categories: field.categories.clone(),
                    };
                    let data = mixed_column(&field, &kind, &values)?;
                    fields.push(MixedColumn {
                        name: field.name,
                        unit: field.unit,
                        validity: Some(column.validity.clone()),
                        data,
                    });
                }
                let mut repr = tabular_mixed();
                repr.axes[0].size = Some(samples.len());
                repr.axes[1].size = Some(fields.len());
                repr.axes[1].coordinate = Some(CoordinateSpec {
                    dtype: CoordinateDType::Categorical,
                    ordered: true,
                    values: CoordinateValues::Explicit {
                        values: fields.iter().map(|field| json!(field.name)).collect(),
                    },
                });
                let digest = content_digest(
                    b"nirs4all-io.file-typed-table.v2\0",
                    json!({"observation_ids": observations, "columns": fields, "presence": source.presence}),
                )?;
                let table =
                    MixedTable::new(source_id.clone(), observations, fields).map_err(err)?;
                (
                    descriptor(
                        source_id,
                        &source.id,
                        "tabular",
                        repr,
                        SourceGranularity::PerSample,
                        BTreeMap::new(),
                    ),
                    NdTensorStore::default(),
                    Some((RowPayload::Table(table), digest)),
                )
            }
            FilePayload::Ragged {
                source: packed,
                channels,
                time_reference,
            } => {
                if packed["sample_ids"] != json!(dataset.cohort.sample_ids)
                    || packed["presence_mask"]["values"] != json!(source.presence)
                {
                    return Err(err("packed source observations do not agree with the cohort identities and presence mask"));
                }
                let channel_units = channels.iter().map(|c| c.unit.clone()).collect();
                let (series, repr) =
                    packed_source_parts(source_id, packed, observations, Some(channel_units))?;
                let mut schema = BTreeMap::new();
                if let Some(reference) = time_reference {
                    schema.insert("io.time_reference".into(), json!(reference));
                }
                let digest = content_digest(
                    b"nirs4all-io.file-packed-series.v2\0",
                    json!({"source": packed, "channels": channels, "time_reference": time_reference}),
                )?;
                (
                    descriptor(
                        source_id,
                        &source.id,
                        "timeseries",
                        repr,
                        SourceGranularity::PerSampleSequence,
                        schema,
                    ),
                    NdTensorStore::default(),
                    Some((RowPayload::Series(series), digest)),
                )
            }
            FilePayload::Hyperspectral { regions } => {
                let present = samples
                    .iter()
                    .zip(&source.presence)
                    .filter(|(_, have)| **have)
                    .map(|(sample, _)| sample.clone());
                if present.count() != regions.len() {
                    return Err(err(
                        "hyperspectral region count disagrees with the cohort presence mask",
                    ));
                }
                let region = regions
                    .first()
                    .ok_or_else(|| err("at least one hyperspectral region is required"))?;
                check_tensor_budget(
                    dataset,
                    source_id,
                    &region.shape,
                    region.dtype.element_size(),
                    false,
                )?;
                let (descriptor, store) = crate::cube_region::file_cube_parts(
                    source_id,
                    regions,
                    &samples,
                    &source.presence,
                    &observations,
                )?;
                (descriptor, store, None)
            }
        };
        projection.finish(descriptor, store, samples, relations, targets, row_payload)
    }
}

fn descriptor(
    id: &SourceId,
    name: &str,
    modality: &str,
    native_representation: RepresentationSpec,
    granularity: SourceGranularity,
    schema: BTreeMap<String, Value>,
) -> SourceDescriptor {
    SourceDescriptor {
        id: id.clone(),
        name: name.into(),
        type_id: native_representation.type_id.clone(),
        modality: modality.into(),
        native_representation,
        sample_key: "sample_id".into(),
        granularity,
        schema,
        tags: BTreeMap::new(),
        shape_contract: None,
    }
}

struct FileProjection<'a> {
    dataset: &'a FileDataset<HyperspectralCubeRegion>,
    source: &'a FileSource<HyperspectralCubeRegion>,
}

impl FileProjection<'_> {
    fn samples(&self) -> Result<Vec<SampleId>, SpecError> {
        let cohort = &self.dataset.cohort;
        let count = cohort.sample_ids.len();
        if self.source.presence.len() != count
            || [
                &cohort.group_ids,
                &cohort.partitions,
                &cohort.origin_ids,
                &cohort.independent_unit_ids,
                &cohort.repetition_ids,
            ]
            .into_iter()
            .flatten()
            .any(|labels| labels.len() != count)
            || cohort
                .fold_ids
                .as_ref()
                .is_some_and(|folds| folds.len() != count)
        {
            return Err(err(
                "file-backed dataset has misaligned cohort labels or sample presence",
            ));
        }
        cohort
            .sample_ids
            .iter()
            .map(|id| SampleId::new(id).map_err(err))
            .collect()
    }

    fn relations(
        &self,
        source_id: &SourceId,
        samples: &[SampleId],
    ) -> Result<(SampleRelationTable, PublicTargets), SpecError> {
        let cohort = &self.dataset.cohort;
        let targets = file_target_tables(cohort, samples)?;
        let target_id = match targets.1.as_slice() {
            [id] => Some(id),
            _ => None,
        };
        let regions = match &self.source.payload {
            FilePayload::Hyperspectral { regions } => Some(regions),
            _ => None,
        };
        let mut region_iter = regions.into_iter().flatten();
        let mut groups_by_origin = BTreeMap::new();
        let mut groups_by_unit = BTreeMap::new();
        let mut rows = Vec::new();
        for (index, sample) in samples.iter().enumerate() {
            let present = self.source.presence[index];
            let mut metadata = BTreeMap::from([("io.source_present".into(), json!(present))]);
            if let Some(partitions) = &cohort.partitions {
                let partition = &partitions[index];
                metadata.insert("partition".into(), json!(partition));
                metadata.insert("io.partition".into(), json!(partition));
            }
            if let Some(fold) = cohort
                .fold_ids
                .as_ref()
                .and_then(|folds| folds[index].as_ref())
            {
                metadata.insert("fold_id".into(), json!(fold));
            }
            let origin = cohort.origin_ids.as_ref().map(|ids| &ids[index]);
            let unit = cohort.independent_unit_ids.as_ref().map(|ids| &ids[index]);
            if let Some(origin) = origin {
                metadata.insert("input_origin_id".into(), json!(origin));
            }
            if let Some(unit) = unit {
                metadata.insert("independent_unit_id".into(), json!(unit));
            }
            let group_id = cohort
                .group_ids
                .as_ref()
                .map(|ids| &ids[index])
                .or(unit)
                .or(origin)
                .map(GroupId::new)
                .transpose()
                .map_err(err)?;
            if let Some(group) = &group_id {
                for (label, groups) in
                    [(origin, &mut groups_by_origin), (unit, &mut groups_by_unit)]
                {
                    if let Some(label) = label {
                        if groups
                            .insert(label, group.clone())
                            .is_some_and(|old| &old != group)
                        {
                            return Err(err(format!("file-backed origin or independent unit '{label}' crosses provider groups")));
                        }
                    }
                }
                metadata.insert("group_id".into(), json!(group));
            }
            if present {
                if let Some(region) = region_iter.next() {
                    metadata.insert("io.hyperspectral_metadata".into(), json!(region.metadata));
                    metadata.insert(
                        "io.hyperspectral_provenance".into(),
                        json!(region.provenance),
                    );
                }
            }
            let repetition_id = cohort
                .repetition_ids
                .as_ref()
                .map(|ids| RepetitionId::new(&ids[index]))
                .transpose()
                .map_err(err)?;
            rows.push(SampleRelation {
                observation_id: observation_id(source_id, sample.as_str())?,
                sample_id: sample.clone(),
                source_id: Some(source_id.clone()),
                target_id: target_id.cloned(),
                group_id,
                origin_id: None,
                repetition_id,
                augmented: false,
                excluded: false,
                metadata,
                tags: vec![],
                augmentation: None,
            });
        }
        Ok((SampleRelationTable { rows }, targets))
    }

    fn finish(
        &self,
        source: SourceDescriptor,
        store: NdTensorStore,
        samples: Vec<SampleId>,
        relations: SampleRelationTable,
        targets: PublicTargets,
        payload: Option<(RowPayload, String)>,
    ) -> Result<SourceProvider, SpecError> {
        let (target_schema, ids, tables) = targets;
        let groups = if relations.rows.iter().any(|row| row.group_id.is_some()) {
            vec![declared_groups("group_id")?]
        } else {
            Vec::new()
        };
        let target_metadata = self.dataset.cohort.targets.iter().zip(&ids).map(|(target, id)| {
            json!({"target_id": id, "name": target.name, "unit": target.unit, "classes": target.classes})
        }).collect::<Vec<_>>();
        SourceProvider::new(
            "nirs4all-io.file-source.v2",
            DatasetSchema {
                dataset_id: format!("file.{}", self.dataset.fingerprint),
                sample_ids: samples,
                sources: vec![source],
                targets: target_schema,
                metadata: BTreeMap::new(),
                metadata_schema: None,
                groups,
                folds: Vec::new(),
            },
            relations,
            store,
            (ids, tables),
            json!({"dataset_name": self.dataset.name, "manifest_sha256": self.dataset.manifest_sha256,
                   "file_sha256": self.dataset.file_sha256, "manifest_provenance": self.dataset.provenance,
                   "targets": target_metadata}),
            payload,
        )
    }
}

fn check_tensor_budget(
    dataset: &FileDataset<HyperspectralCubeRegion>,
    source_id: &SourceId,
    row_shape: &[usize],
    element_size: usize,
    encode_before_alignment: bool,
) -> Result<(), SpecError> {
    let rows = dataset.cohort.sample_ids.len();
    let overflow = || {
        err(format!(
            "projection for source '{source_id}' tensor size overflow"
        ))
    };
    let cells = row_shape
        .iter()
        .try_fold(rows, |cells, &axis| cells.checked_mul(axis))
        .ok_or_else(overflow)?;
    // Both tensors carry presence; dense encoding may temporarily hold an
    // additional pair of unaligned value and validity buffers.
    let pairs = if encode_before_alignment { 2 } else { 1 };
    let bytes = cells
        .checked_mul(pairs * (element_size + 1))
        .and_then(|bytes| bytes.checked_add(rows.checked_mul(2)?))
        .ok_or_else(overflow)?;
    dataset.check_projection_budget(source_id.as_str(), cells, bytes)
}

fn items_match_mask(values: &[Value], validity: &[bool], size: usize) -> Result<(), SpecError> {
    if values.len() != size
        || validity.len() != size
        || values
            .iter()
            .zip(validity)
            .any(|(value, valid)| value.is_null() == *valid)
    {
        return Err(err("file-backed values do not match their validity mask"));
    }
    Ok(())
}

fn file_target_tables(
    cohort: &FileCohort,
    samples: &[SampleId],
) -> Result<PublicTargets, SpecError> {
    let (mut schemas, mut ids, mut tables) = PublicTargets::default();
    for (column, target) in cohort.targets.iter().enumerate() {
        items_match_mask(&target.values, &target.validity, samples.len())?;
        let target_id =
            TargetId::new(sanitize(&target.name, &format!("target{column}"))).map_err(err)?;
        let mut repr = if target.classes.is_some() {
            target_categorical()
        } else {
            target_numeric()
        };
        repr.axes[0].size = Some(samples.len());
        if schemas.insert(target_id.clone(), repr).is_some() {
            return Err(err(format!(
                "declared target names collide on DMD target ID '{target_id}'"
            )));
        }
        let values = target
            .values
            .iter()
            .zip(samples)
            .filter(|(value, _)| !value.is_null())
            .map(|(value, sample)| CoordinatorTargetValue {
                sample_id: sample.clone(),
                value: value.clone(),
            })
            .collect::<Vec<_>>();
        if !values.is_empty() {
            tables.insert(
                target_id.clone(),
                CoordinatorTargetTable {
                    target_id: target_id.clone(),
                    values,
                },
            );
        }
        ids.push(target_id);
    }
    Ok((schemas, ids, tables))
}

fn dense_representation(
    source: &ImportedSource,
    source_id: &SourceId,
    samples: usize,
) -> Result<(RepresentationSpec, NdTensorDType), SpecError> {
    match (
        source.modality.as_str(),
        source.representation.as_str(),
        source.shape.as_slice(),
    ) {
        ("spectroscopy", "signal_1d", [features]) => {
            let axis = source
                .axis
                .as_ref()
                .ok_or_else(|| err("spectral source requires a declared axis"))?;
            let kind = match axis.kind.as_str() {
                "wavelength" => AxisKind::Wavelength,
                "wavenumber" => AxisKind::Wavenumber,
                "frequency" => AxisKind::Frequency,
                "index" => AxisKind::Feature,
                _ => {
                    return Err(err(format!(
                        "spectroscopy axis '{}' has no DMD mapping",
                        axis.kind
                    )))
                }
            };
            let mut repr = signal_1d(SignalKind::Unknown);
            repr.axes[0].size = Some(samples);
            repr.axes[1].name = axis.kind.clone();
            repr.axes[1].kind = kind;
            repr.axes[1].unit = Some(axis.unit.clone());
            repr.axes[1].size = Some(*features);
            repr.axes[1].coordinate = Some(CoordinateSpec {
                dtype: CoordinateDType::Numeric,
                ordered: true,
                values: CoordinateValues::Explicit {
                    values: axis.values.iter().copied().map(Value::from).collect(),
                },
            });
            Ok((repr, NdTensorDType::F64))
        }
        ("image", "gray_image", [height, width, 1]) => {
            let mut repr = gray_image();
            for (axis, extent) in repr.axes.iter_mut().zip([samples, *height, *width]) {
                axis.size = Some(extent);
            }
            Ok((repr, NdTensorDType::U8))
        }
        _ => source_representation(source, source_id, samples),
    }
}
