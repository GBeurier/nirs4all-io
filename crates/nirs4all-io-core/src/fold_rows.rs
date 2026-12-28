// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Edits of a dataset record that its folds read: its groups, its folds and its test rows, and
//! the target values that teach a cut. The caller decides; these functions write the record.
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};

use crate::dataset_rows::unlabelled_rows;
use crate::public_dataset::{declare_groups, DatasetResult};
use crate::training_record::{leave_out_partition, measured_value, partitions};

/// Keep the groups of a dataset only as a metadata column, which a recipe can name.
pub fn groups_to_metadata(record: &mut Value) {
    let data = &mut record["dataset"];
    let groups = data["groups"]["values"].take();
    data["groups"] = Value::Null;
    if groups.is_array() && data["metadata"]["groups"].is_null() {
        data["metadata"]["groups"] = groups;
    }
}

/// Write the groups of these metadata columns in place of those of the dataset, and give the
/// warnings of [`declare_groups`].
///
/// # Errors
/// Those of [`declare_groups`].
pub fn declare_split_groups(record: &mut Value, columns: &[String]) -> DatasetResult<Vec<String>> {
    groups_to_metadata(record);
    declare_groups(record, columns)
}

/// Each row takes the group of the row that `from` names for it.
pub fn take_groups(record: &mut Value, from: &[usize]) {
    let labels = &mut record["dataset"]["groups"]["values"];
    *labels = from.iter().map(|row| labels[*row].clone()).collect();
}

/// The training rows without a name in the metadata `column`, the one that names the samples, can
/// be scans of one sample: they get one group, as the rows of a named sample stay together. The
/// groups of the dataset, when it has some, decide instead. Gives the warning.
///
/// # Errors
/// Those of [`declare_groups`].
pub fn join_unnamed_samples(
    record: &mut Cow<'_, Value>,
    column: &str,
) -> DatasetResult<Option<String>> {
    let data = &record["dataset"];
    let names = data["metadata"][column].as_array().into_iter().flatten();
    let training = names
        .zip(partitions(record))
        .filter(|(_, part)| *part == "train");
    let training = training.map(|(name, _)| name.is_null()).collect::<Vec<_>>();
    let unnamed = training.iter().filter(|unnamed| **unnamed).count();
    if unnamed == 0 {
        return Ok(None);
    }
    if !data["groups"].is_null() {
        let told = unlabelled_rows(unnamed, training.len(), column);
        return Ok(Some(told + " Each one counts as a sample of its own, and the groups of the dataset decide the folds. Fill in the labels, or remove these rows."));
    }
    let told = declare_groups(record.to_mut(), &[column.to_owned()])?;
    Ok(told.into_iter().next())
}

/// The names of the folds that the dataset declares.
pub fn declared_folds(record: &Value) -> BTreeSet<&str> {
    let labels = record["fold_ids"].as_array().into_iter().flatten();
    labels.filter_map(Value::as_str).collect()
}

/// Take the folds out of the record.
pub fn leave_out_folds(record: &mut Value) {
    let labels = record["fold_ids"].as_array_mut();
    labels
        .into_iter()
        .for_each(|labels| labels.fill(Value::Null));
}

/// The rows `test` become test rows, and the rows `unused` leave the record.
pub fn hold_out(record: &mut Value, test: &BTreeSet<String>, unused: &BTreeSet<String>) {
    let ids = record["dataset"]["sample_ids"].as_array();
    let ids = ids.into_iter().flatten().filter_map(Value::as_str);
    let given = partitions(record).chain(std::iter::repeat("train"));
    let values = ids.zip(given).map(|(id, part)| match part {
        "train" if test.contains(id) => "test",
        "train" if unused.contains(id) => "val",
        part => part,
    });
    let values = values.map(String::from).collect::<Vec<_>>();
    record["dataset"]["partitions"] =
        json!({"dtype": "<U5", "shape": [values.len()], "values": values});
    if !unused.is_empty() {
        leave_out_partition(record, "val");
    }
}

/// The known target values of the rows `taught`, for each target column. With `units_once`, an
/// independent unit gives its target once, whatever its rows.
///
/// # Errors
/// When the rows of one unit have two targets.
pub fn target_values(
    record: &Value,
    taught: &[usize],
    units_once: bool,
) -> DatasetResult<Vec<Vec<f64>>> {
    let data = &record["dataset"];
    let (rows, masks) = (&data["y"]["values"], &data["target_mask"]["values"]);
    let units = data["independent_unit_ids"].as_array();
    let units = units.filter(|_| units_once);
    let width = rows[0].as_array().map_or(1, Vec::len);
    let column = |column: usize| {
        let cell = |row: &Value| row.get(column).unwrap_or(row).clone();
        let mut given = BTreeMap::new();
        let mut values = Vec::new();
        for row in taught {
            let known = cell(&masks[*row]) != Value::Bool(false);
            let value = measured_value(&cell(&rows[*row])).filter(|_| known);
            let Some(value) = value else { continue };
            let unit = units.and_then(|units| units[*row].as_str());
            match unit.and_then(|unit| given.insert(unit, value)) {
                None => values.push(value),
                Some(other) if other == value => {}
                Some(_) => {
                    return Err(format!(
                        "the rows of the independent unit `{}` have two targets, and a unit counts once: give them one",
                        unit.unwrap_or_default()
                    ))
                }
            }
        }
        Ok(values)
    };
    (0..width).map(column).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> Value {
        json!({"fold_ids": ["f", "g", null, null], "dataset": {
            "sample_ids": ["a", "b", "c", "d"],
            "partitions": {"dtype": "<U5", "shape": [4], "values": ["train", "train", "train", "test"]},
            "groups": null,
            "metadata": {"plant": ["p", null, null, null]},
            "y": {"shape": [4, 2], "values": [[1.0, 5.0], [2.0, 6.0], [2.0, 7.0], [3.0, 8.0]]},
            "target_mask": {"shape": [4, 2], "values": [[true, true], [true, false], [true, true], [true, true]]},
            "independent_unit_ids": ["u", "v", "v", "w"],
        }})
    }

    #[test]
    fn training_rows_without_a_sample_name_are_one_group_when_the_dataset_has_none() {
        let mut data = Cow::Owned(record());
        let told = join_unnamed_samples(&mut data, "plant").unwrap().unwrap();
        assert!(
            told.starts_with("2 of 3 training rows have no label in 'plant'"),
            "{told}"
        );
        assert!(told.contains("one block"), "{told}");
        let labels = json!([
            "p",
            "train rows without plant",
            "train rows without plant",
            "test rows without plant"
        ]);
        assert_eq!(data["dataset"]["groups"]["values"], labels);
        // Now the dataset has groups, which decide.
        let told = join_unnamed_samples(&mut data, "plant").unwrap().unwrap();
        assert!(told.contains("a sample of its own"), "{told}");
        assert_eq!(data["dataset"]["groups"]["values"], labels);
        assert_eq!(join_unnamed_samples(&mut data, "other"), Ok(None));
    }

    #[test]
    fn groups_move_to_other_rows_and_to_the_metadata() {
        let mut data = record();
        data["dataset"]["groups"] = json!({"values": ["x", "y", "z", "w"]});
        take_groups(&mut data, &[0, 0, 2, 3]);
        groups_to_metadata(&mut data);
        assert_eq!(data["dataset"]["groups"], Value::Null);
        let labels = json!(["x", "x", "z", "w"]);
        assert_eq!(data["dataset"]["metadata"]["groups"], labels);
        assert_eq!(declared_folds(&data), BTreeSet::from(["f", "g"]));
        leave_out_folds(&mut data);
        assert!(declared_folds(&data).is_empty());
    }

    #[test]
    fn held_out_rows_are_test_rows_and_unused_rows_leave() {
        let set = |id: &str| BTreeSet::from([id.to_string()]);
        let mut data = record();
        hold_out(&mut data, &set("b"), &set("a"));
        let data = &data["dataset"];
        assert_eq!(data["sample_ids"], json!(["b", "c", "d"]));
        assert_eq!(
            data["partitions"]["values"],
            json!(["test", "train", "test"])
        );
    }

    #[test]
    fn a_unit_gives_its_known_target_once() {
        let data = record();
        let every = target_values(&data, &[0, 1, 2], false).unwrap();
        assert_eq!(every, [vec![1.0, 2.0, 2.0], vec![5.0, 7.0]]);
        let once = target_values(&data, &[0, 1, 2], true).unwrap();
        assert_eq!(once, [vec![1.0, 2.0], vec![5.0, 7.0]]);
        let mut two = record();
        two["dataset"]["y"]["values"][2][0] = json!(9.0);
        let refused = target_values(&two, &[1, 2], true).unwrap_err();
        assert!(refused.contains("the independent unit `v`"), "{refused}");
    }
}
