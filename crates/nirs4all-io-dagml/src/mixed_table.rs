// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::collections::BTreeMap;

use dag_ml_data::{
    tabular_mixed, CoordinateDType, CoordinateSpec, CoordinateValues, MetadataValueKind,
    MixedColumn, MixedColumnValues, MixedTable, NdTensorStore, SourceDescriptor, SourceGranularity,
    SourceId,
};
use nirs4all_io_core::spec::SpecError;
use serde_json::{json, Value};

use crate::imported_source::{content_digest, RowPayload};
use crate::{
    build_dag_ml_data_parts, collect_identity_rows, err, package_target_ids, package_target_names,
    package_target_tables, preflight_err, DatasetPackage, SourceProvider,
};

/// One selected DatasetSpec metadata field for a typed mixed table.
pub struct MixedTableField {
    /// Exact field name after IO joins.
    pub name: String,
    /// Optional explicit measurement unit.
    pub unit: Option<String>,
    /// Optional declared categorical vocabulary in caller-supplied order.
    /// Text columns without a vocabulary retain their original strings.
    pub categories: Option<Vec<String>>,
}

impl SourceProvider {
    /// Project selected typed metadata fields as `tabular_mixed` using the
    /// same observation identities, targets and partitions as the IO package.
    ///
    /// The order of `fields` is the exported column order. Boolean, exact i64
    /// and f64, text and explicitly declared categorical fields are supported.
    pub fn from_package_metadata(
        package: &DatasetPackage,
        source_id: &SourceId,
        fields: &[MixedTableField],
    ) -> Result<Self, SpecError> {
        package.validate_storage().map_err(err)?;
        let assembled = package.to_assembled();
        let (mut schema, _, relations) = build_dag_ml_data_parts(&assembled)?;
        let mut relations =
            relations.ok_or_else(|| err("mixed metadata has no observation rows"))?;
        let description = schema
            .metadata_schema
            .as_mut()
            .ok_or_else(|| err("package declares no metadata fields"))?;
        let mut columns = Vec::with_capacity(fields.len());
        for field in fields {
            let field_schema = description
                .fields
                .get_mut(&field.name)
                .ok_or_else(|| err(format!("unknown metadata field `{}`", field.name)))?;
            let values = relations
                .rows
                .iter()
                .map(|row| row.metadata.get(&field.name).unwrap_or(&Value::Null))
                .collect::<Vec<_>>();
            let validity = values
                .iter()
                .map(|value| !value.is_null())
                .collect::<Vec<_>>();
            let validity = validity.contains(&false).then_some(validity);
            let data = mixed_column(field, &field_schema.kind, &values)?;
            let unit = field.unit.clone().or_else(|| field_schema.unit.clone());
            if let Some(categories) = &field.categories {
                field_schema.kind = MetadataValueKind::Categorical;
                field_schema.allowed_values =
                    categories.iter().cloned().map(Value::String).collect();
            }
            field_schema.unit.clone_from(&unit);
            columns.push(MixedColumn {
                name: field.name.clone(),
                unit,
                validity,
                data,
            });
        }
        let observations = relations
            .rows
            .iter()
            .map(|row| row.observation_id.clone())
            .collect::<Vec<_>>();
        let digest = content_digest(
            b"nirs4all-io.mixed-table.v1\0",
            json!({
                "observation_ids": observations,
                "columns": columns
            }),
        )?;
        let table = MixedTable::new(source_id.clone(), observations, columns).map_err(err)?;
        for row in &mut relations.rows {
            row.source_id = Some(source_id.clone());
            let partition = row.metadata["io.partition"].clone();
            row.metadata.insert("partition".into(), partition);
        }
        let mut repr = tabular_mixed();
        repr.axes[0].size = Some(schema.sample_ids.len());
        repr.axes[1].size = Some(fields.len());
        repr.axes[1].coordinate = Some(CoordinateSpec {
            dtype: CoordinateDType::Categorical,
            ordered: true,
            values: CoordinateValues::Explicit {
                values: fields.iter().map(|field| json!(field.name)).collect(),
            },
        });
        schema.dataset_id = format!("table.{digest}");
        let names = package_target_names(&assembled)?;
        let targets = package_target_ids(&schema, &names)?;
        let rows = collect_identity_rows(&assembled).map_err(preflight_err)?;
        let tables = package_target_tables(&assembled, &schema, &rows)?;
        schema.sources = vec![SourceDescriptor {
            id: source_id.clone(),
            name: source_id.to_string(),
            type_id: repr.type_id.clone(),
            modality: "tabular".into(),
            native_representation: repr,
            sample_key: "sample_id".into(),
            granularity: if relations.rows.iter().any(|row| row.repetition_id.is_some()) {
                SourceGranularity::PerSampleRepeated
            } else {
                SourceGranularity::PerSample
            },
            schema: BTreeMap::new(),
            tags: BTreeMap::new(),
            shape_contract: None,
        }];
        Self::new(
            "nirs4all-io.mixed-table.v1",
            schema,
            relations,
            NdTensorStore::default(),
            (targets, tables),
            json!({"dataset_name": package.name, "target_names": names}),
            Some((RowPayload::Table(table), digest)),
        )
    }
}

pub(super) fn mixed_column(
    field: &MixedTableField,
    kind: &MetadataValueKind,
    values: &[&Value],
) -> Result<MixedColumnValues, SpecError> {
    if let Some(categories) = &field.categories {
        if !matches!(
            kind,
            MetadataValueKind::String | MetadataValueKind::Categorical
        ) {
            return Err(err(format!(
                "metadata field `{}` is not categorical text",
                field.name
            )));
        }
        let codes = categories
            .iter()
            .enumerate()
            .map(|(index, category)| (category.as_str(), index))
            .collect::<BTreeMap<_, _>>();
        return Ok(MixedColumnValues::Categorical {
            vocabulary: categories.clone(),
            codes: nullable(field, values, |value| codes.get(value.as_str()?).copied())?,
        });
    }
    match kind {
        MetadataValueKind::Boolean => Ok(MixedColumnValues::Boolean {
            values: nullable(field, values, Value::as_bool)?,
        }),
        MetadataValueKind::Integer => Ok(MixedColumnValues::Integer {
            values: nullable(field, values, exact_i64)?,
        }),
        MetadataValueKind::Number => Ok(MixedColumnValues::Float {
            values: nullable(field, values, exact_f64)?,
        }),
        MetadataValueKind::String => Ok(MixedColumnValues::Text {
            values: nullable(field, values, |value| value.as_str().map(str::to_owned))?,
        }),
        _ => Err(err(format!(
            "metadata field `{}` requires a supported scalar type or declared vocabulary",
            field.name
        ))),
    }
}

fn nullable<T: Default>(
    field: &MixedTableField,
    values: &[&Value],
    parse: impl Fn(&Value) -> Option<T>,
) -> Result<Vec<T>, SpecError> {
    values
        .iter()
        .enumerate()
        .map(|(row, value)| {
            if value.is_null() {
                Ok(T::default())
            } else {
                parse(value).ok_or_else(|| {
                    err(format!(
                        "metadata field `{}` has an incompatible value at row {row}",
                        field.name
                    ))
                })
            }
        })
        .collect()
}

fn exact_i64(value: &Value) -> Option<i64> {
    value.as_i64().or_else(|| {
        let real = value.as_f64()?;
        // Check the open upper bound before narrowing. i64::MAX rounds to
        // 2^63 as f64, which would otherwise let saturation pass a round trip.
        if (i64::MIN as f64..-(i64::MIN as f64)).contains(&real) && real.fract() == 0.0 {
            Some(real as i64)
        } else {
            None
        }
    })
}

fn exact_f64(value: &Value) -> Option<f64> {
    let number = value.as_f64()?;
    let integer = value
        .as_i64()
        .map(i128::from)
        .or_else(|| value.as_u64().map(i128::from));
    if integer.is_none_or(|integer| number as i128 == integer) {
        Some(number)
    } else {
        None
    }
}
