// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Read what `AssembledDataset::to_full_value` writes.
use indexmap::{IndexMap, IndexSet};
use serde_json::{json, Value};

use super::assemble::{
    AssembledDataset, FoldProvenance, IdentityProvenance, PartitionBlock, ASSEMBLED_DATASET_VERSION,
};
use super::frame::{Cell, Column, Frame, Matrix};
use super::numeric::decode_hex;
use super::package::DatasetPackage;
use crate::spec::dataset_spec::AggregateSpec;

type Result<T> = std::result::Result<T, String>;

fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_string)
}

fn list(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

fn texts(value: &Value) -> Vec<String> {
    list(value).iter().filter_map(text).collect()
}

/// The texts of a column of class names: each one after its length on eight bytes.
fn labels(block: &Value) -> Result<Vec<Option<String>>> {
    let encoded = block["data_bytes_hex"].as_str().unwrap_or_default();
    if block["dtype"] != "string-label" || block["n_cols"] != 1 {
        return Err("Invalid assembled string-label block".into());
    }
    let bytes = decode_hex(encoded, encoded.len() / 2)?;
    let mut left = bytes.as_slice();
    let mut names = Vec::new();
    if list(&block["validity"]).len() as u64 != block["n_rows"].as_u64().unwrap_or(u64::MAX) {
        return Err("Invalid assembled string-label validity".into());
    }
    for valid in list(&block["validity"]) {
        let valid = valid
            .as_bool()
            .ok_or("Invalid assembled string-label validity")?;
        let (size, rest) = left
            .split_first_chunk()
            .ok_or("Truncated assembled string-label length")?;
        let size = usize::try_from(u64::from_le_bytes(*size)).unwrap_or(usize::MAX);
        let (name, rest) = rest
            .split_at_checked(size)
            .ok_or("Truncated assembled string-label value")?;
        let name = std::str::from_utf8(name).map_err(|error| error.to_string())?;
        names.push(valid.then(|| name.to_string()));
        left = rest;
    }
    match left {
        [] => Ok(names),
        _ => Err("Trailing assembled string-label bytes".into()),
    }
}

fn read_targets(value: &Value, block: &mut PartitionBlock) -> Result<()> {
    let columns = list(&value["y"]["columns"]);
    if columns.is_empty() {
        return Err("Assembled target table requires columns".into());
    }
    let names = columns
        .iter()
        .filter_map(|column| text(&column["name"]))
        .collect::<Vec<_>>();
    block.y_headers = texts(&value["y_headers"]);
    block.numbered_targets = value["y"]["numbered"] == true;
    block.counted_targets = value["y"]["counted"] == true;
    if names != block.y_headers {
        return Err("SpectroDataset target shape differs from its header/row layout".into());
    }
    let mut read = Vec::new();
    for (column, name) in columns.iter().zip(&names) {
        let kind = column["kind"].as_str().unwrap_or_default();
        let matrix = match kind {
            "classification_string" => {
                let cells = labels(&column["block"])?;
                let known = cells.iter().flatten().collect::<IndexSet<_>>();
                let code = |cell: &Option<String>| {
                    known.get_index_of(cell.as_ref()?).map(|code| code as f64)
                };
                let codes = cells.iter().map(code).collect::<Vec<_>>();
                let mut matrix = Matrix::new(
                    codes.iter().map(|code| code.unwrap_or(0.0)).collect(),
                    codes.len(),
                    1,
                );
                matrix.validity = codes.iter().map(Option::is_some).collect();
                block.y_categorical.insert(
                    name.clone(),
                    json!({"categories": known, "source_dtype": column["block"]["precision"]["source_dtype"]}),
                );
                matrix
            }
            "numeric" | "classification_integer" => Matrix::from_full_value(&column["block"])?,
            _ => return Err(format!("Unsupported assembled target kind '{kind}'")),
        };
        if (matrix.n_rows, matrix.n_cols) != (block.n_samples, 1) {
            return Err("SpectroDataset target shape differs from its header/row layout".into());
        }
        read.push(matrix);
    }
    let rows = 0..block.n_samples;
    let places = || {
        rows.clone()
            .flat_map(|row| read.iter().map(move |column| (row, column)))
    };
    let data = places().map(|(row, column)| column.data[row]).collect();
    let mut matrix = Matrix::new(data, block.n_samples, read.len());
    if let Some((_, numeric)) = columns
        .iter()
        .zip(&read)
        .find(|(column, _)| column["kind"] != "classification_string")
    {
        matrix.precision = numeric.precision.clone();
    }
    matrix.validity = places().map(|(row, column)| column.validity[row]).collect();
    block.y = Some(matrix);
    Ok(())
}

fn read_axis(axis: &Value) -> Result<Value> {
    let coordinates = &axis["coordinates"];
    let coordinates = match coordinates["kind"].as_str() {
        Some("numeric") => {
            let encoded = coordinates["data_bytes_hex"].as_str().unwrap_or_default();
            let bytes = decode_hex(encoded, encoded.len() / 2)?;
            let numbers = bytes
                .chunks_exact(8)
                .map(|cell| f64::from_le_bytes(cell.try_into().expect("eight bytes")));
            json!(numbers.collect::<Vec<_>>())
        }
        Some(_) => coordinates["values"].clone(),
        None => Value::Null,
    };
    Ok(json!({"name": axis["name"], "unit": axis["unit"], "coordinates": coordinates}))
}

fn read_metadata(value: &Value) -> Result<Frame> {
    let rows = value["n_rows"].as_u64().unwrap_or_default() as usize;
    let mut columns = Vec::new();
    for column in list(&value["columns"]) {
        let cells = list(&column["values"]);
        if cells.len() != rows {
            return Err("SpectroDataset metadata rows differ from sample rows".into());
        }
        // A number above the largest `i64` keeps its text.
        let large = cells
            .iter()
            .map(|cell| cell.is_u64() && !cell.is_i64())
            .collect();
        let values = cells.iter().map(|cell| match cell {
            Value::Null => Cell::Na,
            Value::Bool(cell) => Cell::Bool(*cell),
            Value::String(cell) => Cell::Str(cell.clone()),
            cell => match (cell.as_i64(), cell.as_f64()) {
                (Some(cell), _) => Cell::Int(cell),
                (None, Some(number)) if cell.is_f64() => Cell::Float(number),
                _ => Cell::Str(cell.to_string()),
            },
        });
        let mut column =
            Column::from_cells(&text(&column["name"]).unwrap_or_default(), values.collect());
        use crate::infer::table::{ColDtype, NumericKind};
        if cells.iter().all(Value::is_null) {
            column.dtype = ColDtype::String;
            column.numeric_kind = NumericKind::NonNumeric;
        } else if column.dtype == ColDtype::String
            && cells.iter().all(|v| v.is_null() || v.is_number())
        {
            column.dtype = ColDtype::Numeric;
            column.numeric_kind = if cells.iter().any(Value::is_f64) {
                NumericKind::Float
            } else {
                NumericKind::NonFloatNumeric
            };
        }
        column.numeric_text = large;
        columns.push(column);
    }
    let mut frame = Frame::from_columns(columns, "index");
    frame.n_rows = rows;
    Ok(frame)
}

fn read_block(value: &Value) -> Result<PartitionBlock> {
    let each = |name: &str| list(&value[name]).iter();
    let mut block = PartitionBlock {
        n_samples: value["n_samples"].as_u64().unwrap_or_default() as usize,
        source_ids: texts(&value["source_ids"]),
        x: each("x")
            .map(Matrix::from_full_value)
            .collect::<Result<_>>()?,
        feature_headers: each("feature_headers").map(texts).collect(),
        feature_names: each("feature_names")
            .map(|names| names.is_array().then(|| texts(names)))
            .collect(),
        feature_axes: each("feature_axes")
            .map(|axes| list(axes).iter().map(read_axis).collect())
            .collect::<Result<_>>()?,
        representation_ids: texts(&value["representation_ids"]),
        header_units: texts(&value["header_units"]),
        signal_types: each("signal_types").map(text).collect(),
        ..Default::default()
    };
    for named in each("processings") {
        let read = |entry: &Value| {
            Ok((
                text(&entry["name"]).unwrap_or_default(),
                Matrix::from_full_value(&entry["matrix"])?,
            ))
        };
        block
            .processings
            .push(list(named).iter().map(read).collect::<Result<_>>()?);
    }
    if !value["y"].is_null() {
        read_targets(value, &mut block)?;
    }
    if !value["metadata"].is_null() {
        block.metadata = Some(read_metadata(&value["metadata"])?);
    }
    if !value["weights"].is_null() {
        let weights = Matrix::from_full_value(&value["weights"])?;
        if (weights.n_rows, weights.n_cols) != (block.n_samples, 1) {
            return Err("SpectroDataset weights rows or columns are unaligned".into());
        }
        block.weights = Some(weights.data);
        block.weights_validity = Some(weights.validity);
        block.weights_precision = weights.precision;
        block.weights_header = text(&value["weights_header"]);
    }
    Ok(block)
}

impl DatasetPackage {
    /// The package whose assembled values `full` has.
    ///
    /// # Errors
    /// When `full` has another version, or a block whose rows and columns disagree.
    pub fn from_full_value(full: &Value) -> Result<Self> {
        if full["assembled_schema_version"].as_u64() != Some(ASSEMBLED_DATASET_VERSION.into()) {
            return Err(format!("unsupported AssembledDataset wire: expected assembled_schema_version={ASSEMBLED_DATASET_VERSION}"));
        }
        let mut blocks = IndexMap::new();
        for name in texts(&full["partition_order"]) {
            let block = read_block(&full["blocks"][&name])?;
            blocks.insert(name, block);
        }
        let identity = &full["identity"]["provenance"];
        let folds = list(&full["folds"]).iter();
        let folds = folds
            .map(|fold| serde_json::from_value(fold.clone()).map_err(|error| error.to_string()));
        let findings = full["findings"].as_object().into_iter().flatten();
        Self::from_assembled(&AssembledDataset {
            name: text(&full["name"]).unwrap_or_default(),
            task_type: text(&full["task_type"]).unwrap_or_default(),
            signal_type: text(&full["signal_type"]).unwrap_or_default(),
            n_sources: full["n_sources"].as_u64().unwrap_or_default() as usize,
            blocks,
            folds: folds.collect::<Result<_>>()?,
            fold_provenance: list(&full["fold_provenance"])
                .iter()
                .map(|fold| FoldProvenance {
                    train_observation_ids: texts(&fold["train_observation_ids"]),
                    validation_observation_ids: texts(&fold["validation_observation_ids"]),
                })
                .collect(),
            repetition: text(&full["repetition"]),
            identity: IdentityProvenance {
                source_ids: texts(&identity["source_ids"]),
                sample_id: text(&identity["sample_id"]),
                observation_id: text(&identity["observation_id"]),
                repetition_id: text(&identity["repetition_id"]),
                group_id: text(&identity["group_id"]),
            },
            aggregate: AggregateSpec::from_value(Some(&full["aggregate"]))
                .map_err(|error| error.message)?,
            warnings: texts(&full["warnings"]),
            audits: vec![],
            findings: findings
                .map(|(name, found)| (name.clone(), found.clone()))
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_wire_requires_the_integer_version() {
        let read = |value: Value| DatasetPackage::from_full_value(&value).is_err();
        assert!(read(json!({})));
        for version in [
            Value::Null,
            json!(1),
            json!(2),
            json!(3.0),
            json!(true),
            json!("3"),
            json!(4),
        ] {
            assert!(read(
                json!({"assembled_schema_version":version, "blocks":{}})
            ));
        }
        assert!(!read(json!({"assembled_schema_version":3, "blocks":{}})));
    }

    #[test]
    fn full_wire_refuses_malformed_cells() {
        let numbers = Matrix::new(vec![1.0], 1, 1).full_value();
        assert!(labels(&numbers).unwrap_err().contains("string-label"));
        for code in [-1., 0.5, 2., f64::INFINITY] {
            let block = Matrix::new(vec![code], 1, 1).full_value();
            assert!(labels(&block).is_err());
        }
        let mut block = numbers.clone();
        block["validity"] = json!([1]);
        assert!(Matrix::from_full_value(&block)
            .unwrap_err()
            .contains("validity"));
        let mut block = numbers;
        block["data_bytes_hex"] = json!("00");
        assert!(Matrix::from_full_value(&block).is_err());
        block["data"] = json!([42.0]);
        assert!(Matrix::from_full_value(&block).is_err());
        assert!(read_metadata(&json!({"n_rows":2,"columns":[{"name":"m","values":[1]}]})).is_err());
    }

    #[test]
    fn full_wire_metadata_keeps_the_cells_and_their_type() {
        for (values, label) in [
            (json!([9007199254740993_i64, null]), "numeric"),
            (json!([9007199254740993_i64, 1.5]), "numeric"),
            (json!([u64::MAX, null]), "numeric"),
            (json!([true, false]), "bool"),
            (json!([true, null]), "string"),
            (json!(["a", null]), "string"),
            (json!([1.5, null]), "numeric"),
            (json!([null, null]), "string"),
            (json!([9007199254740993_i64, "x"]), "string"),
            (json!([9007199254740993_i64, 2]), "numeric"),
        ] {
            let frame =
                read_metadata(&json!({"n_rows":2,"columns":[{"name":"m","values":values}]}))
                    .unwrap();
            let column = &frame.columns[0];
            let cells: Value = column
                .values
                .iter()
                .enumerate()
                .map(|(i, cell)| super::super::frame::metadata_cell_value(column, i, cell))
                .collect();
            assert_eq!(cells, values);
            assert_eq!(column.dtype.label(), label, "{values}");
        }
    }

    #[test]
    fn full_wire_keeps_fold_provenance() {
        let full = json!({"assembled_schema_version":3,"folds":[[[0],[1]]],"fold_provenance":[{"train_observation_ids":["O1"],"validation_observation_ids":["O2"]}]});
        let package = DatasetPackage::from_full_value(&full).unwrap();
        assert_eq!(
            package.to_summary_value()["fold_provenance"],
            full["fold_provenance"]
        );
    }

    #[test]
    fn full_wire_carries_the_source_dtype_of_each_target() {
        let mut numbers = Matrix::new(vec![1.0], 1, 1);
        numbers.precision =
            super::super::numeric::PrecisionRecord::select(Some("float32"), None).unwrap();
        let data = json!({"y_headers":["class","mass"],"y":{"columns":[
            {"name":"class","kind":"classification_string","block":{"data_bytes_hex":"010000000000000061","dtype":"string-label",
                "n_rows":1,"n_cols":1,"validity":[true],"precision":{"source_dtype":"object"}}},
            {"name":"mass","kind":"numeric","block":numbers.full_value()}
        ]}});
        let mut block = PartitionBlock {
            n_samples: 1,
            ..Default::default()
        };
        read_targets(&data, &mut block).unwrap();
        assert_eq!(block.y_categorical["class"]["source_dtype"], "object");
        assert_eq!(block.y.unwrap().precision, numbers.precision);
    }
}
