//! The series of variable length of a record, and the table that a summary of them makes.
use serde_json::{json, Value};

use crate::public_dataset::DatasetResult;

const RAGGED: &str = "ragged_series";

/// Whether each sample of this source is a series with its own length.
pub fn is_series(source: &Value) -> bool {
    source["source_kind"] == RAGGED
}

/// The observations of one source, sample after sample.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedSeries {
    /// One row of channels for each observation.
    pub values: Vec<f64>,
    pub channels: Vec<String>,
    /// Sample `i` has the observations from `offsets[i]` to `offsets[i + 1]`.
    pub offsets: Vec<i64>,
    /// False for a sample without a series.
    pub present: Vec<bool>,
    pub times: Option<Vec<f64>>,
}

impl PackedSeries {
    /// The series of a source of a normalized record. The hidden observations of an absent
    /// sample stay out.
    pub fn of(source: &Value) -> DatasetResult<Self> {
        let list = |of: &'_ Value| of["values"].as_array().cloned().unwrap_or_default();
        let rows = list(&source["array"]);
        let times = list(&source["time_coordinates"]);
        let present = list(&source["presence_mask"]).into_iter();
        let present = present.map(|cell| cell == true).collect::<Vec<_>>();
        let ends = list(&source["offsets"]).into_iter();
        let ends = ends.filter_map(|end| end.as_u64().map(|end| end as usize));
        let ends = ends.collect::<Vec<_>>();
        let (mut values, mut kept, mut offsets) = (Vec::new(), Vec::new(), vec![0]);
        for (sample, _) in present.iter().enumerate().filter(|(_, present)| **present) {
            offsets.resize(sample + 1, kept.len() as i64);
            let own = ends[sample]..ends[sample + 1];
            let cells = rows[own.clone()].iter();
            values.extend(cells.flat_map(|row| row.as_array().into_iter().flatten()));
            kept.extend(own);
            offsets.push(kept.len() as i64);
        }
        offsets.resize(present.len() + 1, kept.len() as i64);
        let name = &source["name"];
        let number = |cell: &Value| {
            let missing =
                || format!("the series of the source {name} have an observation without a value");
            cell.as_f64().ok_or_else(missing)
        };
        let values = values.into_iter().map(number);
        let count = source["array"]["shape"][1].as_u64().unwrap_or_default();
        let named = source["channel_names"].as_array().map(|names| {
            let names = names.iter().filter_map(Value::as_str);
            names.map(String::from).collect::<Vec<_>>()
        });
        let times = (!times.is_empty()).then(|| kept.iter().map(|at| number(&times[*at])));
        Ok(Self {
            values: values.collect::<DatasetResult<_>>()?,
            channels: named
                .unwrap_or_else(|| (0..count).map(|at| format!("channel{at}")).collect()),
            times: times.map(Iterator::collect).transpose()?,
            offsets,
            present,
        })
    }
}

/// Write one row of numbers for each sample in place of its series. The samples without a
/// series keep their mark.
pub fn write_table(source: &mut Value, columns: &[String], values: &[f64]) {
    let rows = values.chunks(columns.len().max(1)).collect::<Vec<_>>();
    *source = json!({
        "name": source["name"], "sample_ids": source["sample_ids"],
        "representation_id": "tabular_numeric", "axes": ["sample", "feature"],
        "feature_names": columns, "axis_units": {}, "axis_coordinates": {},
        "array": {"dtype": "float64", "shape": [rows.len(), columns.len()], "values": rows},
        "presence_mask": source["presence_mask"],
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::public_dataset::{join_sources, normalize_dataset};

    fn record() -> Value {
        let numbers = |shape: Value, values: Value| json!({"dtype": "float64", "shape": shape, "values": values});
        json!({
            "schema": "nirs4all.dataset.v2", "schema_version": 2,
            "origin_ids": ["a", "b", "c"], "fold_ids": [null, null, null],
            "dataset": {
                "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "d",
                "sample_ids": ["a", "b", "c"], "groups": null,
                "partitions": {"dtype": "<U5", "shape": [3], "values": ["train", "train", "train"]},
                "y": numbers(json!([3, 1]), json!([[1.0], [2.0], [3.0]])),
                "target_mask": {"dtype": "bool", "shape": [3, 1], "values": [[true], [true], [true]]},
                "target_names": ["y"], "source_alignment": "left",
                "sources": [{
                    "name": "kinetics", "source_kind": "ragged_series", "sample_ids": ["c", "a"],
                    "representation_id": "series_mv", "axes": ["sample", "time", "variable"],
                    "array": numbers(json!([3, 1]), json!([[5.0], [6.0], [1.0]])),
                    "offsets": {"dtype": "int64", "shape": [3], "values": [0, 2, 3]},
                    "time_coordinates": numbers(json!([3]), json!([0.0, 2.0, 0.0])),
                    "channel_names": ["co2"], "time_unit": "s",
                    "presence_mask": {"dtype": "bool", "shape": [2], "values": [true, true]},
                }],
            },
        })
    }

    #[test]
    fn a_table_takes_the_place_of_the_series_and_keeps_the_absent_samples() {
        let mut record = normalize_dataset(&record()).unwrap();
        let source = &mut record["dataset"]["sources"][0];
        assert!(is_series(source));
        let series = PackedSeries::of(source).unwrap();
        let expected = PackedSeries {
            values: vec![1.0, 5.0, 6.0],
            channels: vec!["co2".into()],
            offsets: vec![0, 1, 1, 3],
            present: vec![true, false, true],
            times: Some(vec![0.0, 0.0, 2.0]),
        };
        assert_eq!(series, expected);
        write_table(source, &["co2:mean".into()], &[1.0, 0.0, 5.5]);
        assert!(!is_series(source));
        let error = join_sources(&normalize_dataset(&record).unwrap(), false).unwrap_err();
        assert!(error.contains("has no row for 1 sample(s): b"), "{error}");
        let joined = join_sources(&normalize_dataset(&record).unwrap(), true).unwrap();
        let rows = &joined["dataset"]["sources"][0]["array"]["values"];
        assert_eq!(rows, &json!([[1.0, 1.0], [0.0, 0.0], [5.5, 1.0]]));
        // The hidden observations of an absent sample are no part of the series.
        let mut hidden = self::record();
        hidden["dataset"]["sources"][0]["presence_mask"]["values"][0] = json!(false);
        let hidden = normalize_dataset(&hidden).unwrap();
        let series = PackedSeries::of(&hidden["dataset"]["sources"][0]).unwrap();
        assert_eq!(
            (series.values, series.offsets),
            (vec![1.0], vec![0, 1, 1, 1])
        );
        assert_eq!(series.times, Some(vec![0.0]));
        let mut unknown = self::record();
        unknown["dataset"]["sources"][0]["array"]["values"][0][0] = Value::Null;
        let error = PackedSeries::of(&unknown["dataset"]["sources"][0]).unwrap_err();
        assert!(error.contains("without a value"), "{error}");
    }
}
