// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_data::{
    genotype_dosage_matrix, rgb_image, series_mv, target_categorical, target_numeric,
    CoordinateDType, CoordinateSpec, CoordinateValues, CoordinatorDataHandleRecord,
    CoordinatorDataMaterializationRequest, CoordinatorDataPlanEnvelope, CoordinatorDataViewRecord,
    CoordinatorFeatureBlock, CoordinatorRelationSet, CoordinatorTargetBlock,
    CoordinatorTargetTable, CoordinatorTargetValue, DataError, DataPlan, DataPlanStep,
    DataPlanStepKind, DataView, DatasetSchema, FitScope, GroupId, NdTensorBlock, NdTensorDType,
    NdTensorInput, NdTensorStore, NumericFeatureBufferStore, ObservationId, RepresentationSpec,
    SampleId, SampleRelation, SampleRelationTable, SourceDescriptor, SourceGranularity, SourceId,
    TargetId, REPRESENTATION_SERIES_MV,
};
use dag_ml_data_provider::{DagMlDataProvider, InMemoryProvider};
use nirs4all_io_core::multimodal_import::{ImportedDataset, ImportedSource};
use nirs4all_io_core::spec::SpecError;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::{err, sanitize};

const VALUES: &str = "values";
const VALIDITY: &str = "validity";

/// One fixed-shape source projected from IO into a DMD provider.
///
/// The backing DMD provider owns both tensors. The values and per-element
/// validity have identical geometry and follow the same observation IDs in
/// each view. The envelope keeps the source's declared metadata and provenance.
pub struct TensorSourceProvider {
    envelope: CoordinatorDataPlanEnvelope,
    source_id: SourceId,
    target_id: Option<TargetId>,
    provider: InMemoryProvider,
}

impl TensorSourceProvider {
    /// Project fixed series, HWC RGB, or diploid biallelic dosage from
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
        let (target, mut target_repr, target_metadata) =
            imported_target(&dataset.target, &sample_ids)?;
        target_repr.axes[0].size = Some(sample_ids.len());
        let target_id = target.target_id.clone();
        let (relations, tensor_rows) =
            imported_relations(dataset, source, source_id, &sample_ids, &target_id)?;
        let schema = DatasetSchema {
            dataset_id: dataset.name.clone(),
            sample_ids,
            sources: vec![SourceDescriptor {
                id: source_id.clone(),
                name: source.label.clone(),
                type_id: representation.type_id.clone(),
                modality: source.modality.clone(),
                native_representation: representation.clone(),
                sample_key: "sample_id".into(),
                granularity: SourceGranularity::PerSample,
                schema: BTreeMap::from([
                    (
                        "io.import_feature_names".into(),
                        json!(source.feature_names),
                    ),
                    (
                        "io.import_source_provenance".into(),
                        source.provenance.clone(),
                    ),
                ]),
                tags: BTreeMap::new(),
                shape_contract: None,
            }],
            targets: BTreeMap::from([(target_id.clone(), target_repr)]),
            metadata: BTreeMap::new(),
            metadata_schema: None,
            groups: Vec::new(),
            folds: Vec::new(),
        };
        let store = tensor_store(source, source_id, &representation, dtype, tensor_rows)?;
        Self::new(
            "nirs4all-io.imported-source.v1",
            schema,
            relations,
            store,
            Some(target),
            json!({
                "import_fingerprint": dataset.fingerprint,
                "import_provenance": dataset.provenance,
                "target": target_metadata,
            }),
        )
    }

    pub(super) fn new(
        profile: &str,
        schema: DatasetSchema,
        relations: SampleRelationTable,
        store: NdTensorStore,
        target: Option<CoordinatorTargetTable>,
        provenance: Value,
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
        envelope
            .metadata
            .insert("io.dataset_schema".into(), json!(schema));
        envelope.metadata.insert(
            "io.import_projection".into(),
            json!({
                "profile": profile,
                "source_id": source_id,
                "provenance": provenance,
                "values_tensor": VALUES,
                "validity_tensor": VALIDITY
            }),
        );
        let target_id = target.as_ref().map(|table| table.target_id.clone());
        let provider = InMemoryProvider::new_with_tensors(
            envelope.clone(),
            target
                .into_iter()
                .map(|table| (table.target_id.clone(), table))
                .collect(),
            NumericFeatureBufferStore::default(),
            store,
        )
        .map_err(err)?;
        Ok(Self {
            envelope,
            source_id,
            target_id,
            provider,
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

    /// Scalar target identity, when the source has declared targets.
    pub fn target_id(&self) -> Option<&TargetId> {
        self.target_id.as_ref()
    }

    /// Return the owned row-major values and bool validity tensors for a view.
    /// Multibyte values use DMD's canonical little-endian representation.
    pub fn tensor_blocks(&self, view: u64) -> dag_ml_data::Result<(NdTensorBlock, NdTensorBlock)> {
        Ok((
            self.provider.nd_tensor_block(view, VALUES, None)?,
            self.provider.nd_tensor_block(view, VALIDITY, None)?,
        ))
    }
}

impl DagMlDataProvider for TensorSourceProvider {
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
                "the IO tensor projection only supports whole row selection".into(),
            ));
        }
        self.provider.make_view(data, view)
    }

    fn view_identity(&self, view: u64) -> dag_ml_data::Result<CoordinatorRelationSet> {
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
            "the IO tensor source exports typed features through tensor_blocks".into(),
        ))
    }

    fn release(&self, handle: u64) -> bool {
        self.provider.release(handle)
    }
}

fn source_error(id: &SourceId, detail: &str) -> SpecError {
    err(format!("imported source `{id}` {detail}"))
}

fn source_representation(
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
                .filter(|classes| classes.len() >= 2 && classes.iter().all(Value::is_string))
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
    if source_ids != dataset_ids || source_ids.len() != source.sample_ids.len() {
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
        }
        let group_id = dataset
            .group_ids
            .as_ref()
            .map(|groups| GroupId::new(&groups[index]))
            .transpose()
            .map_err(err)?;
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

fn tensor_store(
    source: &ImportedSource,
    source_id: &SourceId,
    repr: &RepresentationSpec,
    dtype: NdTensorDType,
    rows: Vec<ObservationId>,
) -> Result<NdTensorStore, SpecError> {
    let shape: Vec<_> = std::iter::once(rows.len())
        .chain(source.shape.iter().copied())
        .collect();
    let cells = shape
        .iter()
        .try_fold(1_usize, |cells, &size| cells.checked_mul(size));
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
    tensor_pair(repr, dtype, shape, rows, bytes, source.validity.clone())
}

pub(super) fn tensor_pair(
    repr: &RepresentationSpec,
    dtype: NdTensorDType,
    shape: Vec<usize>,
    rows: Vec<ObservationId>,
    values: Vec<u8>,
    validity: Vec<u8>,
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
            row_presence: None,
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
            row_presence: None,
        },
    ])
    .map_err(err)
}
