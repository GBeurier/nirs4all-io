// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What a run must know of the rows to keep the rows of a sample, a group or a unit together.
use std::collections::BTreeMap;

use dag_ml_data_core::{
    Codes, CoordinatorRelation, CoordinatorRelationSet, GroupId, ObservationId, Shared,
    DECLARED_ORIGIN_KEY, INDEPENDENT_UNIT_KEY, NONE,
};
use serde_json::Value;

use super::check::CheckedDataset;
use super::check_rows::group_codes;
use super::types::*;

impl CheckedDataset {
    /// One relation for each row, in the order of the dataset: its group, its sample, its unit, its
    /// partition and the row that it copies. It is made once.
    pub fn relations(&self) -> &Shared<CoordinatorRelationSet> {
        let made = &self.0.relations;
        made.get_or_init(|| relations(&self.rows).into())
    }
}

fn relations(rows: &Rows) -> CoordinatorRelationSet {
    let groups = rows.groups.as_ref().map(group_codes);
    let block = groups.as_ref().or(rows.units.as_ref());
    // DAG-ML joins the rows of such a sample beside their groups.
    let declares_origins = block.is_some_and(|block| hides_origins(block, rows));
    let record = |row: usize| {
        let name = &rows.names[row];
        let origin = rows.origin(row);
        let group = text(&groups, row);
        let unit = text(&rows.units, row);
        let labels = [
            ("origin_id", Some(origin)),
            ("group_id", group),
            (INDEPENDENT_UNIT_KEY, unit),
            (DECLARED_ORIGIN_KEY, declares_origins.then_some(origin)),
        ];
        let labels = labels.into_iter();
        let labels = labels.filter_map(|(key, text)| Some((key.to_owned(), Value::from(text?))));
        let copied = rows.copied(row);
        CoordinatorRelation {
            rep_id: text(&rows.repetitions, row).map(str::to_owned),
            group_id: Some(valid(GroupId::new(group.or(unit).unwrap_or(origin)))),
            origin_sample_id: copied.map(|place| rows.names[place].clone()),
            is_augmented: copied.is_some(),
            metadata: labels.collect::<BTreeMap<_, _>>(),
            tags: vec![format!("partition:{}", rows.partition(row))],
            ..CoordinatorRelation::new(valid(ObservationId::new(name.as_str())), name.clone())
        }
    };
    CoordinatorRelationSet {
        records: (0..rows.len()).map(record).collect(),
    }
}

fn text(codes: &Option<Codes>, row: usize) -> Option<&str> {
    codes.as_ref()?.text(row)
}

/// The check of the dataset read each name with the rule of DMD.
fn valid<T, E: std::fmt::Debug>(name: std::result::Result<T, E>) -> T {
    name.expect("a checked dataset has valid names")
}

/// Whether the rows of a sample are in several of these groups.
fn hides_origins(groups: &Codes, rows: &Rows) -> bool {
    let Some(origins) = &rows.origins else {
        return false;
    };
    let mut first = vec![NONE; origins.words().len()];
    let mut pairs = origins.rows().iter().zip(groups.rows());
    pairs.any(|(origin, group)| {
        let first = &mut first[*origin as usize];
        if *first == NONE {
            *first = *group;
        }
        *first != *group
    })
}

#[cfg(test)]
mod tests {
    use super::super::testing::{codes, rows};
    use super::*;

    /// The group of each relation, and one of its labels.
    fn labels(data: Dataset, key: &str) -> Vec<(String, Option<String>)> {
        let data = data.check().unwrap();
        let relations = data.relations();
        relations.validate().unwrap();
        let record = |record: &CoordinatorRelation| {
            let label = record.metadata.get(key).and_then(Value::as_str);
            let group = record.group_id.as_ref().unwrap();
            (group.to_string(), label.map(str::to_owned))
        };
        relations.records.iter().map(record).collect()
    }

    fn pairs(cells: &[(&str, Option<&str>)]) -> Vec<(String, Option<String>)> {
        let cells = cells.iter();
        cells
            .map(|(group, label)| (group.to_string(), label.map(str::to_owned)))
            .collect()
    }

    #[test]
    fn a_row_has_its_name_its_partition_and_its_own_sample() {
        let data = rows(&["b", "a"], &["train", "test"]).check().unwrap();
        let records = &data.relations().records;
        assert_eq!(records[0].sample_id.as_str(), "b");
        assert_eq!(records[0].observation_id.as_str(), "b");
        assert_eq!(records[0].group_id.as_ref().unwrap().as_str(), "b");
        assert_eq!(records[0].metadata.len(), 1);
        assert_eq!(records[0].metadata["origin_id"], "b");
        assert_eq!(records[1].tags, ["partition:test"]);
        assert_eq!(records[1].rep_id, None);
        assert!(!records[1].is_augmented && !records[1].excluded);
        assert!(data.relations().same(data.clone().relations()));
    }

    #[test]
    fn repeated_origins_travel_with_declared_groups_or_units() {
        let data = || {
            let mut data = rows(&["s1", "s2", "s3", "s4"], &["train"; 4]);
            data.rows.origins = Some(codes(&["leaf1", "leaf1", "leaf2", "leaf2"]));
            data
        };
        let apart = codes(&["g1", "g2", "g3", "g4"]);
        let declared = pairs(&[
            ("g1", Some("leaf1")),
            ("g2", Some("leaf1")),
            ("g3", Some("leaf2")),
            ("g4", Some("leaf2")),
        ]);
        let mut groups = data();
        groups.rows.groups = Some(Column::Text(apart.clone()));
        assert_eq!(labels(groups, DECLARED_ORIGIN_KEY), declared);
        let mut units = data();
        units.rows.units = Some(apart.clone());
        assert_eq!(labels(units, DECLARED_ORIGIN_KEY), declared);

        // Nothing is added when the origins are the groups, or when each one stays in one group.
        let of_origins = [
            ("leaf1", None),
            ("leaf1", None),
            ("leaf2", None),
            ("leaf2", None),
        ];
        assert_eq!(labels(data(), DECLARED_ORIGIN_KEY), pairs(&of_origins));
        let mut whole = data();
        whole.rows.groups = Some(Column::Text(codes(&["g"; 4])));
        assert_eq!(labels(whole, DECLARED_ORIGIN_KEY), pairs(&[("g", None); 4]));
        let mut own = rows(&["s1", "s2"], &["train"; 2]);
        own.rows.groups = Some(Column::Text(codes(&["g", "h"])));
        let own = labels(own, DECLARED_ORIGIN_KEY);
        assert_eq!(own, pairs(&[("g", None), ("h", None)]));
    }

    #[test]
    fn a_group_comes_before_a_unit_and_a_number_has_its_json_text() {
        let mut data = rows(&["a", "b"], &["train"; 2]);
        data.rows.units = Some(codes(&["u", "u"]));
        data.rows.repetitions = Some(codes(&["1", "2"]));
        data.rows.groups = Some(Column::Numbers(vec![2.0, 2.0].into(), true));
        let unit = pairs(&[("2", Some("u")), ("2", Some("u"))]);
        assert_eq!(labels(data.clone(), INDEPENDENT_UNIT_KEY), unit);
        data.rows.groups = Some(Column::of_numbers(vec![2.0, 2.0]));
        let group = pairs(&[("2.0", Some("2.0")), ("2.0", Some("2.0"))]);
        assert_eq!(labels(data.clone(), "group_id"), group);
        let data = data.check().unwrap();
        assert_eq!(data.relations().records[1].rep_id.as_deref(), Some("2"));
    }

    #[test]
    fn a_copy_has_the_row_that_it_copies() {
        let mut data = rows(&["a", "b", "c"], &["train"; 3]);
        data.rows.origins = Some(codes(&["a", "b", "a"]));
        data.rows.copies = Some([NONE, NONE, 0].into());
        let data = data.check().unwrap();
        let records = &data.relations().records;
        let origin = |row: usize| records[row].origin_sample_id.as_ref();
        assert_eq!((origin(0), origin(2).unwrap().as_str()), (None, "a"));
        assert!(records[2].is_augmented && !records[0].is_augmented);
    }
}
