// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::collections::BTreeMap;

use dag_ml_data::{
    series_mv, target_categorical, target_numeric, CoordinateDType, CoordinateSpec,
    CoordinateValues, CoordinatorTargetTable, CoordinatorTargetValue, DatasetSchema, GroupId,
    NdTensorStore, ObservationId, PackedSeries, PackedSeriesData, RepetitionId, RepresentationSpec,
    SampleId, SampleRelation, SampleRelationTable, SourceDescriptor, SourceGranularity, SourceId,
    TargetId, REPRESENTATION_SERIES_MV,
};
use nirs4all_io_core::public_dataset::{
    group_hides_origins, metadata_row, normalize_dataset, normalize_masked_ragged_dataset,
};
use nirs4all_io_core::spec::SpecError;
use serde_json::{json, Value};

use crate::imported_source::{content_digest, declared_groups, observation_id, RowPayload};
use crate::{err, sanitize, SourceProvider};

impl SourceProvider {
    /// Project an IO v2 packed f64 series after IO has aligned it to its cohort.
    ///
    /// The v2 packed source carries sequence presence. Every stored cell is
    /// observed. This profile serves exact f64 measurements and optional f64
    /// time coordinates. Each public target column stays independently masked.
    pub fn from_packed_dataset_v2(record: &Value, source_id: &SourceId) -> Result<Self, SpecError> {
        if record["schema"] != "nirs4all.dataset.v2" || record["schema_version"] != 2 {
            return Err(err("packed series projection requires nirs4all.dataset.v2"));
        }
        let normalized = normalize_dataset(record).map_err(err)?;
        packed_provider(&normalized, source_id)
    }

    /// Project the opt-in v3 packed f64 source with its cell validity mask.
    ///
    /// IO validates the mask alongside each packed segment before DMD gathers
    /// the selected observations. Missing cells retain canonical zero storage.
    pub fn from_packed_dataset_v3(record: &Value, source_id: &SourceId) -> Result<Self, SpecError> {
        let normalized = normalize_masked_ragged_dataset(record).map_err(err)?;
        packed_provider(&normalized, source_id)
    }
}

fn packed_provider(normalized: &Value, source_id: &SourceId) -> Result<SourceProvider, SpecError> {
    let raw = &normalized["dataset"];
    if normalized.get("copy_of").is_some() {
        return Err(err("a packed series has no rows that are copies of others"));
    }
    let source = raw["sources"]
        .as_array()
        .unwrap()
        .iter()
        .find(|source| source["name"] == source_id.as_str())
        .filter(|source| source["source_kind"] == "ragged_series")
        .ok_or_else(|| err(format!("source `{source_id}` is not a packed series")))?;
    let sample_ids = source["sample_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| SampleId::new(id.as_str().unwrap()).map_err(err))
        .collect::<Result<Vec<_>, _>>()?;
    let observation_ids = sample_ids
        .iter()
        .map(|sample| observation_id(source_id, sample.as_str()))
        .collect::<Result<Vec<_>, _>>()?;
    let (series, repr) = packed_source_parts(source_id, source, observation_ids.clone(), None)?;
    let (targets, target_ids, target_tables) = public_dataset_targets(raw, &sample_ids)?;
    let target_id = match target_ids.as_slice() {
        [id] => Some(id),
        _ => None,
    };
    let groups = raw["groups"]["values"].as_array();
    let independent_units = raw["independent_unit_ids"].as_array();
    let hidden_origins = group_hides_origins(normalized);
    let cohort = sample_ids
        .iter()
        .zip(observation_ids)
        .enumerate()
        .map(|(index, (sample, observation_id))| {
            let partition = &raw["partitions"]["values"][index];
            let mut metadata = BTreeMap::from([
                ("partition".into(), partition.clone()),
                ("io.partition".into(), partition.clone()),
                (
                    "input_origin_id".into(),
                    normalized["origin_ids"][index].clone(),
                ),
            ]);
            metadata.extend(metadata_row(raw, index));
            if let Some(fold) = normalized["fold_ids"][index].as_str() {
                metadata.insert("fold_id".into(), json!(fold));
            }
            if let Some(units) = independent_units {
                metadata.insert("independent_unit_id".into(), units[index].clone());
            }
            if hidden_origins {
                metadata.insert(
                    "io.origin_id".into(),
                    normalized["origin_ids"][index].clone(),
                );
            }
            let group = groups
                .or(independent_units)
                .map(|rows| &rows[index])
                .unwrap_or(&normalized["origin_ids"][index]);
            let group_id = GroupId::new(
                group
                    .as_str()
                    .map_or_else(|| group.to_string(), str::to_owned),
            )
            .map_err(err)?;
            metadata.insert("group_id".into(), json!(group_id));
            let repetition_id = raw["repetition_ids"][index]
                .as_str()
                .map(RepetitionId::new)
                .transpose()
                .map_err(err)?;
            Ok(SampleRelation {
                observation_id,
                sample_id: sample.clone(),
                source_id: Some(source_id.clone()),
                target_id: target_id.cloned(),
                group_id: Some(group_id),
                origin_id: None,
                repetition_id,
                augmented: false,
                excluded: false,
                metadata,
                tags: Vec::new(),
                augmentation: None,
            })
        })
        .collect::<Result<Vec<_>, SpecError>>()?;
    let (profile, domain): (&str, &[u8]) = if normalized["schema_version"] == 3 {
        (
            "nirs4all-io.packed-series.v3",
            b"nirs4all-io.packed-series.v3\0",
        )
    } else {
        (
            "nirs4all-io.packed-series.v2",
            b"nirs4all-io.packed-series.v2\0",
        )
    };
    let fingerprint = content_digest(domain, source.clone())?;
    SourceProvider::new(
        profile,
        DatasetSchema {
            dataset_id: format!("series.{fingerprint}"),
            sample_ids,
            sources: vec![SourceDescriptor {
                id: source_id.clone(),
                name: source_id.to_string(),
                type_id: repr.type_id.clone(),
                modality: "timeseries".into(),
                native_representation: repr,
                sample_key: "sample_id".into(),
                granularity: SourceGranularity::PerSampleSequence,
                schema: BTreeMap::new(),
                tags: BTreeMap::new(),
                shape_contract: None,
            }],
            targets,
            metadata: BTreeMap::new(),
            metadata_schema: None,
            groups: vec![declared_groups("group_id")?],
            folds: Vec::new(),
        },
        SampleRelationTable { rows: cohort },
        NdTensorStore::default(),
        (target_ids, target_tables),
        json!({"dataset_name": raw["name"], "target_names": raw["target_names"], "source_alignment": raw["source_alignment"]}),
        Some((RowPayload::Series(series), fingerprint)),
    )
}

pub(super) fn packed_source_parts(
    source_id: &SourceId,
    source: &Value,
    observation_ids: Vec<ObservationId>,
    channel_units: Option<Vec<Option<String>>>,
) -> Result<(PackedSeries, RepresentationSpec), SpecError> {
    let sample_count = observation_ids.len();
    let time = &source["time_coordinates"];
    if source["array"]["dtype"] != "float64" || (!time.is_null() && time["dtype"] != "float64") {
        return Err(err(format!(
            "packed source `{source_id}` requires float64 values and optional float64 time"
        )));
    }
    let channel_names: Option<Vec<String>> =
        serde_json::from_value(source["channel_names"].clone()).map_err(err)?;
    let channel_count = source["array"]["shape"][1]
        .as_u64()
        .and_then(|width| usize::try_from(width).ok())
        .filter(|&width| width > 0)
        .ok_or_else(|| err("packed source needs a positive channel count"))?;
    let time_unit = source["time_unit"].as_str().map(str::to_owned);
    let validity = source
        .get("value_validity")
        .map(|mask| packed_matrix(&mask["values"], channel_count, Value::as_bool))
        .transpose()?;
    let series = PackedSeries::new(
        source_id.clone(),
        observation_ids,
        PackedSeriesData {
            offsets: serde_json::from_value(source["offsets"]["values"].clone()).map_err(err)?,
            channel_count,
            channel_names: channel_names.clone(),
            channel_units,
            presence: serde_json::from_value(source["presence_mask"]["values"].clone())
                .map_err(err)?,
            validity,
            values: packed_matrix(&source["array"]["values"], channel_count, Value::as_f64)?,
            time: serde_json::from_value(time["values"].clone()).map_err(err)?,
            time_unit: time_unit.clone(),
        },
    )
    .map_err(err)?;

    let mut repr = series_mv(REPRESENTATION_SERIES_MV);
    repr.axes[0].size = Some(sample_count);
    repr.axes[1].unit = time_unit;
    repr.axes[2].size = Some(channel_count);
    if let Some(channel_names) = channel_names {
        repr.axes[2].coordinate = Some(CoordinateSpec {
            dtype: CoordinateDType::Categorical,
            ordered: true,
            values: CoordinateValues::Explicit {
                values: channel_names.into_iter().map(Value::String).collect(),
            },
        });
    }
    Ok((series, repr))
}

fn packed_matrix<T>(
    value: &Value,
    width: usize,
    parse: impl Fn(&Value) -> Option<T>,
) -> Result<Vec<T>, SpecError> {
    let points = value
        .as_array()
        .ok_or_else(|| err("packed source requires an array of points"))?;
    let mut cells = Vec::new();
    for point in points {
        let values = point
            .as_array()
            .filter(|values| values.len() == width)
            .ok_or_else(|| err("packed source point width differs from its channel count"))?;
        for entry in values {
            cells.push(
                parse(entry)
                    .ok_or_else(|| err("packed source point has an invalid value or mask"))?,
            );
        }
    }
    Ok(cells)
}

pub(super) type PublicTargets = (
    BTreeMap<TargetId, RepresentationSpec>,
    Vec<TargetId>,
    BTreeMap<TargetId, CoordinatorTargetTable>,
);

pub(super) fn public_dataset_targets(
    raw: &Value,
    samples: &[SampleId],
) -> Result<PublicTargets, SpecError> {
    let mut representations = BTreeMap::new();
    let mut target_ids = Vec::new();
    let mut tables = BTreeMap::new();
    let y = &raw["y"];
    if y.is_null() {
        return Ok((representations, target_ids, tables));
    }
    let matrix = y["shape"].as_array().unwrap().len() == 2;
    let categorical = raw["task_type"] == "classification";
    let masks = raw["target_mask"]["values"].as_array().unwrap();
    for (column, name) in raw["target_names"].as_array().unwrap().iter().enumerate() {
        let name = name.as_str().unwrap();
        let id = TargetId::new(sanitize(name, &format!("target{column}"))).map_err(err)?;
        let mut repr = if categorical {
            target_categorical()
        } else {
            target_numeric()
        };
        repr.axes[0].size = Some(samples.len());
        repr.dtype = y["dtype"].as_str().map(str::to_owned);
        if representations.insert(id.clone(), repr).is_some() {
            return Err(err(format!("target names collide on DMD target ID `{id}`")));
        }
        target_ids.push(id.clone());
        let mut values = Vec::new();
        for (row, sample) in samples.iter().enumerate() {
            let visible = if matrix {
                &masks[row][column]
            } else {
                &masks[row]
            };
            if visible != true {
                continue;
            }
            let raw = &y["values"][row];
            let value = if matrix { &raw[column] } else { raw };
            if !(value.is_number() || categorical && value.is_string()) {
                return Err(err(format!(
                    "target `{id}` has an unsupported value at sample `{sample}`"
                )));
            }
            values.push(CoordinatorTargetValue {
                sample_id: sample.clone(),
                value: value.clone(),
            });
        }
        if !values.is_empty() {
            tables.insert(
                id.clone(),
                CoordinatorTargetTable {
                    target_id: id,
                    values,
                },
            );
        }
    }
    Ok((representations, target_ids, tables))
}
