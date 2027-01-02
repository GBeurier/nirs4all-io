// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_data::{
    genotype_dosage_matrix, rgb_image, series_mv, tabular_numeric, target_categorical,
    target_numeric, CoordinateDType, CoordinateSpec, CoordinateValues, CoordinatorDataHandleRecord,
    CoordinatorDataMaterializationRequest, CoordinatorDataPlanEnvelope, CoordinatorDataViewRecord,
    CoordinatorFeatureBlock, CoordinatorMultiTargetBlock, CoordinatorRelationSet,
    CoordinatorTargetBlock, CoordinatorTargetTable, CoordinatorTargetValue, DataError, DataPlan,
    DataPlanStep, DataPlanStepKind, DataView, DatasetSchema, FitScope, GroupId, GroupKind,
    GroupSpec, MixedTable, MixedTableBlock, NdTensorBlock, NdTensorDType, NdTensorInput,
    NdTensorStore, NumericFeatureBufferStore, ObservationId, PackedSeries, PackedSeriesBlock,
    RepresentationSpec, SampleId, SampleRelation, SampleRelationTable, Shared, SourceDescriptor,
    SourceGranularity, SourceId, TargetId, REPRESENTATION_SERIES_MV,
};
use dag_ml_data_provider::{DagMlDataProvider, InMemoryProvider};
use nirs4all_io_core::multimodal_import::{ImportedDataset, ImportedSource};
use nirs4all_io_core::spec::SpecError;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::{err, project_target_tables, sanitize};

const VALUES: &str = "values";
const VALIDITY: &str = "validity";

/// One selected source projected from IO into a DMD provider.
///
/// Fixed tensors return a value block and its element-validity block. Packed
/// series and mixed tables return their native DMD blocks. All use the same
/// materialization and view lifecycle.
pub struct SourceProvider {
    envelope: CoordinatorDataPlanEnvelope,
    source_id: SourceId,
    target_ids: Vec<TargetId>,
    target_tables: BTreeMap<TargetId, CoordinatorTargetTable>,
    matrix_target: bool,
    provider: InMemoryProvider,
    row_payload: Option<RowPayload>,
}

pub(super) enum RowPayload {
    Series(PackedSeries),
    Table(MixedTable),
}

impl SourceProvider {
    /// Project fixed series, HWC RGB, numeric tables, or diploid biallelic dosage from
    /// `nirs4all.multimodal-import.v1`. All declared samples must have a row
    /// in the selected source. Missing cells within that row stay masked.
    pub fn from_dataset(
        dataset: &ImportedDataset,
        source_id: &SourceId,
    ) -> Result<Self, SpecError> {
        let mut sources = dataset
            .sources
            .iter()
            .filter(|source| source.id == source_id.as_str());
        let source = sources
            .next()
            .ok_or_else(|| source_error(source_id, "is not present in the imported dataset"))?;
        if sources.next().is_some() {
            return Err(source_error(source_id, "has a duplicate declaration"));
        }
        let sample_ids = dataset
            .sample_ids
            .iter()
            .map(SampleId::new)
            .collect::<dag_ml_data::Result<Vec<_>>>()
            .map_err(err)?;
        let (representation, dtype) = source_representation(source, source_id, sample_ids.len())?;
        representation
            .validate()
            .map_err(|error| source_error(source_id, &error.to_string()))?;
        let (target, mut target_repr, target_metadata) =
            imported_target(&dataset.target, &sample_ids)?;
        target_repr.axes[0].size = Some(sample_ids.len());
        let target_id = target.target_id.clone();
        let (relations, tensor_rows) =
            imported_relations(dataset, source, source_id, &sample_ids, &target_id)?;
        let mut source_schema = BTreeMap::from([
            (
                "io.import_feature_names".into(),
                json!(source.feature_names),
            ),
            (
                "io.import_source_provenance".into(),
                source.provenance.clone(),
            ),
        ]);
        if let Some(units) = &source.variable_units {
            source_schema.insert("io.variable_units".into(), json!(units));
        }
        if let Some(reference) = &source.time_reference {
            source_schema.insert("io.time_reference".into(), json!(reference));
        }
        let schema = DatasetSchema {
            dataset_id: format!("import.{}", dataset.fingerprint),
            sample_ids,
            sources: vec![SourceDescriptor {
                id: source_id.clone(),
                name: source.label.clone(),
                type_id: representation.type_id.clone(),
                modality: source.modality.clone(),
                native_representation: representation.clone(),
                sample_key: "sample_id".into(),
                granularity: SourceGranularity::PerSample,
                schema: source_schema,
                tags: BTreeMap::new(),
                shape_contract: None,
            }],
            targets: BTreeMap::from([(target_id.clone(), target_repr)]),
            metadata: BTreeMap::new(),
            metadata_schema: None,
            groups: if dataset.group_ids.is_some() {
                vec![declared_groups("group_id")?]
            } else {
                Vec::new()
            },
            folds: Vec::new(),
        };
        let store = tensor_store(source, source_id, &representation, dtype, tensor_rows, None)?;
        Self::new(
            "nirs4all-io.imported-source.v1",
            schema,
            relations,
            store,
            (
                vec![target_id.clone()],
                BTreeMap::from([(target_id, target)]),
            ),
            json!({
                "import_name": dataset.name,
                "import_fingerprint": dataset.fingerprint,
                "import_provenance": dataset.provenance,
                "declared_partitions": dataset.partitions.as_ref().map(|parts| parts.iter().collect::<BTreeSet<_>>()),
                "target": target_metadata,
            }),
            None,
        )
    }

    pub(super) fn new(
        profile: &str,
        schema: DatasetSchema,
        relations: SampleRelationTable,
        store: NdTensorStore,
        targets: (Vec<TargetId>, BTreeMap<TargetId, CoordinatorTargetTable>),
        provenance: Value,
        payload: Option<(RowPayload, String)>,
    ) -> Result<Self, SpecError> {
        let source = &schema.sources[0];
        let source_id = source.id.clone();
        let representation = source.native_representation.id.clone();
        let plan = DataPlan {
            id: profile.into(),
            steps: vec![DataPlanStep {
                kind: DataPlanStepKind::Materialize,
                source_id: Some(source_id.clone()),
                adapter_id: None,
                input_representation: None,
                output_representation: Some(representation.clone()),
                fit_scope: FitScope::Stateless,
                requires_user_choice: false,
                metadata: BTreeMap::new(),
            }],
            output_representation: representation,
            issues: Vec::new(),
        };
        let mut envelope = CoordinatorDataPlanEnvelope::from_parts(&schema, plan, Some(&relations))
            .map_err(err)?;
        let manifests = store.manifests().map_err(err)?;
        let (row_payload, payload_digest) =
            payload.map_or((None, None), |(rows, digest)| (Some(rows), Some(digest)));
        if let Some(digest) = payload_digest {
            envelope.data_content_fingerprint = Some(digest);
        } else if !manifests.is_empty() {
            envelope.data_content_fingerprint = Some(content_digest(
                b"nirs4all-io.tensor-source.v1\0",
                json!(manifests),
            )?);
        }
        let (target_ids, target_tables) = targets;
        if !target_ids.is_empty() {
            envelope.target_content_fingerprint = Some(content_digest(
                b"nirs4all-io.target-source.v1\0",
                json!({"targets": target_ids, "tables": target_tables, "schema": schema.targets,
                       "target_metadata": provenance.get("targets").or_else(|| provenance.get("target"))}),
            )?);
        }
        let matrix_target = schema.targets.len() == 1
            && schema
                .targets
                .values()
                .next()
                .is_some_and(|target| target.rank == Some(2));
        envelope
            .metadata
            .insert("io.dataset_schema".into(), json!(schema));
        let mut projection =
            json!({"profile": profile, "source_id": source_id, "provenance": provenance});
        if !manifests.is_empty() {
            projection["values_tensor"] = json!(VALUES);
            projection["validity_tensor"] = json!(VALIDITY);
        }
        envelope
            .metadata
            .insert("io.import_projection".into(), projection);
        let provider = InMemoryProvider::new_with_tensors(
            envelope.clone(),
            target_tables.clone(),
            NumericFeatureBufferStore::default(),
            store,
        )
        .map_err(err)?;
        Ok(Self {
            envelope,
            source_id,
            target_ids,
            target_tables,
            matrix_target,
            provider,
            row_payload,
        })
    }

    /// Envelope used to construct materialization requests for this source.
    pub fn envelope(&self) -> &CoordinatorDataPlanEnvelope {
        &self.envelope
    }

    /// Exact selected source identity.
    pub fn source_id(&self) -> &SourceId {
        &self.source_id
    }

    /// Target identity when the source declares a single target block.
    pub fn target_id(&self) -> Option<&TargetId> {
        let [target] = self.target_ids.as_slice() else {
            return None;
        };
        Some(target)
    }

    /// Project declared scalar targets with per-target validity masks.
    pub fn multi_target_block(
        &self,
        view: u64,
    ) -> dag_ml_data::Result<CoordinatorMultiTargetBlock> {
        if self.target_ids.is_empty() || self.matrix_target {
            return Err(DataError::Validation(
                "masked target projection requires declared scalar target tables".into(),
            ));
        }
        let relations = self.provider.view_identity(view)?;
        project_target_tables(&relations, &self.target_ids, &self.target_tables, view)
    }

    /// Return the owned row-major values and bool validity tensors for a view.
    /// Multibyte values use DMD's canonical little-endian representation.
    pub fn tensor_blocks(&self, view: u64) -> dag_ml_data::Result<(NdTensorBlock, NdTensorBlock)> {
        Ok((
            self.provider.nd_tensor_block(view, VALUES, None)?,
            self.provider.nd_tensor_block(view, VALIDITY, None)?,
        ))
    }

    /// Project packed series values, time, offsets and masks by observation identity.
    pub fn packed_series_block(&self, view: u64) -> dag_ml_data::Result<PackedSeriesBlock> {
        let Some(RowPayload::Series(series)) = &self.row_payload else {
            return Err(DataError::Validation(
                "source has no packed series payload".into(),
            ));
        };
        let relations = self.provider.view_identity(view)?;
        series.project(&relations)
    }

    /// Project mixed columns and per-field validity by observation identity.
    pub fn mixed_table_block(&self, view: u64) -> dag_ml_data::Result<MixedTableBlock> {
        let Some(RowPayload::Table(table)) = &self.row_payload else {
            return Err(DataError::Validation(
                "source has no mixed table payload".into(),
            ));
        };
        let relations = self.provider.view_identity(view)?;
        table.project(&relations)
    }
}

impl DagMlDataProvider for SourceProvider {
    fn materialize(
        &self,
        request: &CoordinatorDataMaterializationRequest,
    ) -> dag_ml_data::Result<CoordinatorDataHandleRecord> {
        self.provider.materialize(request)
    }

    fn make_view(
        &self,
        data: u64,
        view: &DataView,
    ) -> dag_ml_data::Result<CoordinatorDataViewRecord> {
        if view.columns.is_some() {
            return Err(DataError::Validation(
                "the IO source projection only supports whole row selection".into(),
            ));
        }
        self.provider.make_view(data, view)
    }

    fn view_identity(&self, view: u64) -> dag_ml_data::Result<Shared<CoordinatorRelationSet>> {
        self.provider.view_identity(view)
    }

    fn target_block(
        &self,
        view: u64,
        target: &TargetId,
    ) -> dag_ml_data::Result<CoordinatorTargetBlock> {
        self.provider.target_block(view, target)
    }

    fn feature_block(
        &self,
        _view: u64,
        _name: &str,
    ) -> dag_ml_data::Result<CoordinatorFeatureBlock> {
        Err(DataError::Validation(
            "the IO source exports typed blocks through its payload-specific projection".into(),
        ))
    }

    fn release(&self, handle: u64) -> bool {
        self.provider.release(handle)
    }
}

fn source_error(id: &SourceId, detail: &str) -> SpecError {
    err(format!("imported source `{id}` {detail}"))
}

pub(super) fn declared_groups(column: &str) -> Result<GroupSpec, SpecError> {
    Ok(GroupSpec {
        id: GroupId::new("io.sample_group").map_err(err)?,
        kind: GroupKind::Custom,
        column: column.into(),
        source_id: None,
        strict: true,
        metadata: BTreeMap::new(),
    })
}

pub(super) fn content_digest(domain: &[u8], mut value: Value) -> Result<String, SpecError> {
    value.sort_all_objects();
    let mut digest = Sha256::new();
    digest.update(domain);
    digest.update(serde_json::to_vec(&value).map_err(err)?);
    Ok(format!("{:x}", digest.finalize()))
}

pub(super) fn source_representation(
    source: &ImportedSource,
    id: &SourceId,
    sample_count: usize,
) -> Result<(RepresentationSpec, NdTensorDType), SpecError> {
    let profile = source.provenance["profile"].as_str().unwrap_or_default();
    let (mut repr, dtype) = match (
        source.modality.as_str(),
        profile,
        source.representation.as_str(),
        source.shape.as_slice(),
    ) {
        ("timeseries", "timeseries_csv", "series_mv", [times, width]) => {
            let time = source
                .axis
                .as_ref()
                .filter(|axis| axis.kind == "time" && axis.values.len() == *times)
                .ok_or_else(|| source_error(id, "needs one declared time coordinate per step"))?;
            if source.feature_names.len() != *width {
                return Err(source_error(id, "has unaligned series variable names"));
            }
            let mut repr = series_mv(REPRESENTATION_SERIES_MV);
            repr.ragged = false;
            repr.axes[1].variable = false;
            repr.axes[1].unit = Some(time.unit.clone());
            repr.axes[1].coordinate = Some(CoordinateSpec {
                dtype: CoordinateDType::Numeric,
                ordered: true,
                values: CoordinateValues::Explicit {
                    values: time.values.iter().copied().map(Value::from).collect(),
                },
            });
            repr.axes[2].coordinate = Some(labels(source.feature_names.iter().map(String::as_str)));
            (repr, NdTensorDType::F64)
        }
        ("image", "png_manifest", "rgb_image", [_, _, 3]) if source.axis.is_none() => {
            let mut repr = rgb_image();
            repr.axes[3].coordinate = Some(labels(["R", "G", "B"]));
            (repr, NdTensorDType::U8)
        }
        ("genetics", "numeric_csv" | "vcf_gt_dosage", "tabular_numeric", [width])
            if source.axis.is_none() && source.feature_names.len() == *width =>
        {
            let mut repr = genotype_dosage_matrix();
            repr.axes[1].coordinate = Some(labels(source.feature_names.iter().map(String::as_str)));
            (repr, NdTensorDType::F32)
        }
        ("tabular", "numeric_csv", "tabular_numeric", [width])
            if source.axis.is_none() && source.feature_names.len() == *width =>
        {
            let mut repr = tabular_numeric();
            repr.container = "ndarray".into();
            repr.axes[1].coordinate = Some(labels(source.feature_names.iter().map(String::as_str)));
            (repr, NdTensorDType::F64)
        }
        _ => {
            return Err(source_error(
                id,
                "has an unsupported profile, representation, or shape",
            ))
        }
    };
    for (axis, size) in repr
        .axes
        .iter_mut()
        .zip(std::iter::once(sample_count).chain(source.shape.iter().copied()))
    {
        axis.size = Some(size);
    }
    Ok((repr, dtype))
}

fn labels<'a>(values: impl IntoIterator<Item = &'a str>) -> CoordinateSpec {
    CoordinateSpec {
        dtype: CoordinateDType::Categorical,
        ordered: true,
        values: CoordinateValues::Explicit {
            values: values.into_iter().map(Value::from).collect(),
        },
    }
}

fn imported_target(
    target: &Value,
    sample_ids: &[SampleId],
) -> Result<(CoordinatorTargetTable, RepresentationSpec, Value), SpecError> {
    let name = target["name"]
        .as_str()
        .filter(|name| !name.trim().is_empty())
        .ok_or_else(|| err("imported target has no name"))?;
    let unit = target["unit"]
        .as_str()
        .ok_or_else(|| err("imported target has no unit field"))?;
    let values = target["values"]
        .as_array()
        .filter(|values| values.len() == sample_ids.len())
        .ok_or_else(|| err("imported target values are not aligned to the dataset samples"))?;
    let classes = match target["kind"].as_str() {
        None | Some("continuous") if target["classes"].is_null() => None,
        Some("categorical") => Some(
            target["classes"]
                .as_array()
                .filter(|classes| {
                    if classes.len() < 2 {
                        return false;
                    }
                    let mut unique = BTreeSet::new();
                    classes.iter().all(|label| {
                        label
                            .as_str()
                            .is_some_and(|label| !label.trim().is_empty() && unique.insert(label))
                    })
                })
                .ok_or_else(|| {
                    err("imported categorical target needs an ordered class vocabulary")
                })?,
        ),
        _ => return Err(err("unsupported imported target kind or class vocabulary")),
    };
    let mut target_values = Vec::with_capacity(sample_ids.len());
    for (sample, value) in sample_ids.iter().zip(values) {
        let number = value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| {
                err(format!(
                    "imported target `{name}` has a non-finite or missing value for `{sample}`"
                ))
            })?;
        let value = if let Some(classes) = classes {
            if number < 0.0 || number.fract() != 0.0 || number >= classes.len() as f64 {
                return Err(err(format!(
                    "target `{name}` class index is out of range for `{sample}`"
                )));
            }
            classes[number as usize].clone()
        } else {
            value.clone()
        };
        target_values.push(CoordinatorTargetValue {
            sample_id: sample.clone(),
            value,
        });
    }
    let target_id = TargetId::new(sanitize(name, "target")).map_err(err)?;
    let repr = if classes.is_some() {
        target_categorical()
    } else {
        target_numeric()
    };
    Ok((
        CoordinatorTargetTable {
            target_id,
            values: target_values,
        },
        repr,
        json!({"name": name, "unit": unit, "classes": classes}),
    ))
}

fn imported_relations(
    dataset: &ImportedDataset,
    source: &ImportedSource,
    source_id: &SourceId,
    sample_ids: &[SampleId],
    target_id: &TargetId,
) -> Result<(SampleRelationTable, Vec<ObservationId>), SpecError> {
    let dataset_ids: BTreeSet<_> = dataset.sample_ids.iter().collect();
    let source_ids: BTreeSet<_> = source.sample_ids.iter().collect();
    if source_ids != dataset_ids
        || source_ids.len() != source.sample_ids.len()
        || dataset_ids.len() != dataset.sample_ids.len()
    {
        return Err(source_error(
            source_id,
            "requires one row for every imported sample",
        ));
    }
    if [&dataset.group_ids, &dataset.partitions]
        .into_iter()
        .flatten()
        .any(|values| values.len() != sample_ids.len())
    {
        return Err(err(
            "imported groups or partitions are not aligned to sample IDs",
        ));
    }
    let observation = |id: &str| observation_id(source_id, id);
    let mut rows = Vec::with_capacity(sample_ids.len());
    for (index, sample) in sample_ids.iter().enumerate() {
        let mut metadata = BTreeMap::new();
        if let Some(partitions) = &dataset.partitions {
            metadata.insert("partition".into(), json!(partitions[index]));
            metadata.insert("io.partition".into(), json!(partitions[index]));
        }
        let group_id = dataset
            .group_ids
            .as_ref()
            .map(|groups| GroupId::new(&groups[index]))
            .transpose()
            .map_err(err)?;
        if let Some(group) = &group_id {
            metadata.insert("group_id".into(), json!(group));
        }
        rows.push(SampleRelation {
            observation_id: observation(sample.as_str())?,
            sample_id: sample.clone(),
            source_id: Some(source_id.clone()),
            target_id: Some(target_id.clone()),
            group_id,
            origin_id: None,
            repetition_id: None,
            augmented: false,
            excluded: false,
            metadata,
            tags: Vec::new(),
            augmentation: None,
        });
    }
    let tensor_rows = source
        .sample_ids
        .iter()
        .map(|id| observation(id))
        .collect::<Result<_, _>>()?;
    Ok((SampleRelationTable { rows }, tensor_rows))
}

pub(super) fn observation_id(
    source_id: &SourceId,
    sample_id: &str,
) -> Result<ObservationId, SpecError> {
    let mut digest = Sha256::new();
    digest.update(source_id.as_str().as_bytes());
    digest.update([0]);
    digest.update(sample_id.as_bytes());
    ObservationId::new(format!("obs.{:x}", digest.finalize())).map_err(err)
}

pub(super) fn tensor_store(
    source: &ImportedSource,
    source_id: &SourceId,
    repr: &RepresentationSpec,
    dtype: NdTensorDType,
    rows: Vec<ObservationId>,
    presence: Option<Vec<bool>>,
) -> Result<NdTensorStore, SpecError> {
    let shape = repr
        .axes
        .iter()
        .map(|axis| axis.size)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| source_error(source_id, "needs a fixed extent per axis"))?;
    let width = shape[1..]
        .iter()
        .try_fold(1_usize, |cells, &size| cells.checked_mul(size))
        .filter(|&n| n > 0)
        .ok_or_else(|| source_error(source_id, "tensor extent overflow"))?;
    let samples_present = presence
        .as_ref()
        .map_or(rows.len(), |mask| mask.iter().filter(|&&have| have).count());
    let cells = width.checked_mul(samples_present);
    if cells != Some(source.data.len()) || source.validity.len() != source.data.len() {
        return Err(source_error(
            source_id,
            "has unaligned values, validity, or shape",
        ));
    }
    let bytes = match dtype {
        NdTensorDType::U8
            if source
                .data
                .iter()
                .all(|n| (0.0..=255.0).contains(n) && n.fract() == 0.0) =>
        {
            source.data.iter().map(|&n| n as u8).collect()
        }
        NdTensorDType::F32 if source.data.iter().all(|n| [0.0, 1.0, 2.0].contains(n)) => source
            .data
            .iter()
            .flat_map(|&n| (n as f32).to_le_bytes())
            .collect(),
        NdTensorDType::F64 if source.data.iter().all(|n| n.is_finite()) => {
            source.data.iter().flat_map(|&n| n.to_le_bytes()).collect()
        }
        _ => {
            return Err(source_error(
                source_id,
                "has values outside its declared numeric profile",
            ))
        }
    };
    let expand = |values: Vec<u8>, width: usize| -> Result<Vec<u8>, SpecError> {
        let Some(presence) = &presence else {
            return Ok(values);
        };
        if !presence.contains(&false) {
            return Ok(values);
        }
        let len = width
            .checked_mul(presence.len())
            .ok_or_else(|| source_error(source_id, "aligned tensor size overflow"))?;
        let mut aligned = Vec::new();
        aligned.try_reserve_exact(len).map_err(err)?;
        let mut observed = values.chunks_exact(width);
        for &present in presence {
            if present {
                aligned
                    .extend_from_slice(observed.next().expect("observed tensor lengths checked"));
            } else {
                aligned.resize(aligned.len() + width, 0);
            }
        }
        Ok(aligned)
    };
    let element_width = width
        .checked_mul(dtype.element_size())
        .ok_or_else(|| source_error(source_id, "tensor row size overflow"))?;
    let bytes = expand(bytes, element_width)?;
    let validity = expand(source.validity.clone(), width)?;
    tensor_pair(repr, dtype, shape, rows, bytes, validity, presence)
}

pub(super) fn tensor_pair(
    repr: &RepresentationSpec,
    dtype: NdTensorDType,
    shape: Vec<usize>,
    rows: Vec<ObservationId>,
    values: Vec<u8>,
    validity: Vec<u8>,
    presence: Option<Vec<bool>>,
) -> Result<NdTensorStore, SpecError> {
    NdTensorStore::from_inputs(vec![
        NdTensorInput {
            tensor_id: VALUES.into(),
            representation_id: repr.id.clone(),
            container: repr.container.clone(),
            dtype,
            shape: shape.clone(),
            observation_ids: rows.clone(),
            sample_ids: None,
            data: values,
            row_presence: presence.clone(),
        },
        NdTensorInput {
            tensor_id: VALIDITY.into(),
            representation_id: repr.id.clone(),
            container: repr.container.clone(),
            dtype: NdTensorDType::Bool,
            shape,
            observation_ids: rows,
            sample_ids: None,
            data: validity,
            row_presence: presence,
        },
    ])
    .map_err(err)
}
