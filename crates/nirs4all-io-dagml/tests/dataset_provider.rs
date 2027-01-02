// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What DAG-ML receives of a checked dataset: the relations of `PackageProvider` for the same rows,
//! and the numbers of the rows that it asks for.

use std::collections::BTreeMap;
use std::sync::Arc;

use dag_ml_data::{
    Codes, CoordinatorRelationSet, Matrix, NameList, SampleId, DECLARED_ORIGIN_KEY,
    INDEPENDENT_UNIT_KEY, NONE,
};
use nirs4all_io_core::dataset::{
    sample_names, Axis, CheckedDataset, Column, Dataset, NamesFrom, Places, Representation, Rows,
    Source, Target, Task, Values,
};
use nirs4all_io_core::public_dataset::run_dataset_package;
use nirs4all_io_dagml::{DatasetProvider, PackageProvider, ReadSources};
use serde_json::{json, Value};

type Labels = Option<Vec<Option<&'static str>>>;

/// The labels of some rows, for the record and for the typed dataset.
#[derive(Clone)]
struct Case {
    names: Vec<&'static str>,
    partitions: Vec<&'static str>,
    origins: Labels,
    folds: Labels,
    groups: Labels,
    units: Labels,
    repetitions: Labels,
    copies: Labels,
    y: Vec<Option<f64>>,
}

fn all<const N: usize>(labels: [&'static str; N]) -> Labels {
    Some(labels.map(Some).to_vec())
}

impl Case {
    /// Training rows without a label.
    fn of<const N: usize>(names: [&'static str; N]) -> Self {
        Self {
            names: names.to_vec(),
            partitions: vec!["train"; N],
            origins: None,
            folds: None,
            groups: None,
            units: None,
            repetitions: None,
            copies: None,
            y: (0..N).map(|row| Some(row as f64)).collect(),
        }
    }

    /// s1 and s2 share a group, s2 and s3 an origin, s3 and s4 a unit; s5 is alone.
    fn chain() -> Self {
        Self {
            origins: all(["leaf1", "leaf2", "leaf2", "leaf3", "leaf4"]),
            groups: all(["g1", "g1", "g2", "g3", "g4"]),
            units: all(["u1", "u2", "u3", "u3", "u4"]),
            repetitions: all(["1", "1", "1", "2", "1"]),
            ..Self::of(["s1", "s2", "s3", "s4", "s5"])
        }
    }

    fn x(&self) -> Vec<f64> {
        (0..self.names.len()).map(|row| row as f64 + 0.5).collect()
    }

    fn record(&self) -> Value {
        let rows = self.names.len();
        let array =
            |dtype: &str, values: Value| json!({"dtype": dtype, "shape": [rows], "values": values});
        let origin = |row: usize| {
            self.origins
                .as_ref()
                .map_or(self.names[row], |all| all[row].unwrap())
        };
        let x = self.x().into_iter().map(|cell| [cell]).collect::<Vec<_>>();
        let seen = self.y.iter().map(Option::is_some).collect::<Vec<_>>();
        let mut dataset = json!({
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "relations",
            "sample_ids": self.names,
            "sources": [{"name": "nir", "sample_ids": self.names, "representation_id": "tabular_numeric",
                "axes": ["sample", "feature"], "feature_names": null, "axis_units": {}, "axis_coordinates": {},
                "array": {"dtype": "float64", "shape": [rows, 1], "values": x}}],
            "y": array("float64", json!(self.y)),
            "target_mask": array("bool", json!(seen)),
            "groups": self.groups.as_ref().map(|groups| array("<U8", json!(groups))),
            "partitions": array("<U7", json!(self.partitions))
        });
        if let Some(units) = &self.units {
            dataset["independent_unit_ids"] = json!(units);
        }
        if let Some(repetitions) = &self.repetitions {
            dataset["repetition_ids"] = json!(repetitions);
        }
        let mut record = json!({
            "schema": "nirs4all.dataset.v2", "schema_version": 2,
            "origin_ids": (0..rows).map(origin).collect::<Vec<_>>(),
            "fold_ids": self.folds.clone().unwrap_or(vec![None; rows]),
            "dataset": dataset
        });
        if let Some(copies) = &self.copies {
            record["copy_of"] = json!(copies);
        }
        record
    }

    fn dataset(&self) -> CheckedDataset {
        let codes = |labels: &Labels| labels.clone().map(Codes::of);
        let place = |name: &str| self.names.iter().position(|one| *one == name).unwrap() as u32;
        let names = sample_names(self.names.iter().copied()).unwrap();
        let rows = Rows {
            origins: codes(&self.origins),
            folds: codes(&self.folds),
            groups: codes(&self.groups).map(Column::Text),
            units: codes(&self.units),
            repetitions: codes(&self.repetitions),
            copies: self
                .copies
                .as_ref()
                .map(|rows| rows.iter().map(|row| row.map_or(NONE, place)).collect()),
            ..Rows::new(names, Codes::of(self.partitions.iter().map(Some)))
        };
        let mut data = Dataset::new("relations", rows, vec![table("nir", self.x(), 1)]);
        data.target = Some(numbers(&["y"], [self.y.clone()]));
        data.check().unwrap()
    }
}

/// A numeric table with lines of `width` cells.
fn table(name: &str, cells: Vec<f64>, width: usize) -> Source {
    let rows = cells.len() / width;
    let lines = Matrix::new(cells, rows).unwrap();
    let values = Values::Numbers(lines.into());
    let axes = [Axis::new("feature", width)];
    Source::new(name, Representation::NumericTable, values, axes)
}

fn numbers<const N: usize>(names: &[&str; N], columns: [Vec<Option<f64>>; N]) -> Target {
    let column = |cells: Vec<Option<f64>>| {
        let cells = cells.into_iter().map(|cell| cell.unwrap_or(f64::NAN));
        Column::of_numbers(cells.collect::<Vec<_>>())
    };
    Target {
        columns: columns.map(column).into(),
        names: names.iter().map(|name| Arc::from(*name)).collect(),
        names_from: NamesFrom::User,
    }
}

fn read(name: &str, places: &[usize], presence: bool) -> ReadSources {
    ReadSources {
        name: name.into(),
        places: places.to_vec(),
        presence,
    }
}

fn provider(data: &CheckedDataset) -> DatasetProvider {
    DatasetProvider::new(data, &read("nir", &[0], false), None).unwrap()
}

/// Everything that a relation says of a row, by the name of the row.
fn relations(set: &CoordinatorRelationSet) -> BTreeMap<String, Value> {
    let row = |row: &dag_ml_data::CoordinatorRelation| {
        let said = json!({
            "observation": row.observation_id, "group": row.group_id, "repetition": row.rep_id,
            "copied": row.origin_sample_id, "copy": row.is_augmented, "excluded": row.excluded,
            "level": row.unit_level, "unit": row.metadata.get(INDEPENDENT_UNIT_KEY),
            "origin": row.metadata.get(DECLARED_ORIGIN_KEY), "tags": row.tags,
        });
        (row.sample_id.to_string(), said)
    };
    set.records.iter().map(row).collect()
}

/// The relations of the typed dataset are those of the package, in the order of the rows.
fn check_relations(case: &Case) -> DatasetProvider {
    let package = run_dataset_package(&case.record(), "nir").unwrap();
    let before = PackageProvider::from_built_source(&package, "nir").unwrap();
    let before = before.envelope().coordinator_relations.clone().unwrap();
    let after = provider(&case.dataset());
    assert_eq!(relations(after.relations()), relations(&before));
    assert_eq!(
        after.relations().split_blocks().unwrap(),
        before.split_blocks().unwrap()
    );
    let order = after.relations().records.iter();
    let order = order.map(|row| row.sample_id.as_str());
    assert_eq!(order.collect::<Vec<_>>(), case.names);
    after
}

#[test]
fn groups_units_and_origins_are_those_of_the_package() {
    let groups = all(["g1", "g2", "g3", "g4"]);
    let whole = all(["g1", "g1", "g1", "g1"]);
    let units = all(["u1", "u2", "u3", "u4"]);
    let origins = all(["leaf1", "leaf1", "leaf2", "leaf2"]);
    for groups in [None, groups, whole] {
        for units in [None, units.clone()] {
            for origins in [None, origins.clone()] {
                check_relations(&Case {
                    groups: groups.clone(),
                    units: units.clone(),
                    origins,
                    ..Case::of(["s4", "s1", "s3", "s2"])
                });
            }
        }
    }
}

#[test]
fn linked_rows_are_one_block_and_have_the_folds_of_the_package() {
    check_relations(&Case::chain());
    let folds = all(["a", "a", "a", "a", "b"]);
    check_relations(&Case {
        folds,
        ..Case::chain()
    });
}

#[test]
fn partitions_are_those_of_the_package() {
    for held_out in ["test", "predict", "val"] {
        check_relations(&Case {
            partitions: vec!["train", "train", "train", "train", held_out],
            ..Case::chain()
        });
    }
}

#[test]
fn a_copy_is_an_augmented_row_of_the_row_that_it_copies() {
    let mut case = Case {
        copies: Some(vec![None, Some("s3"), None, None, None]),
        ..Case::chain()
    };
    case.y[1] = case.y[2];
    let provider = check_relations(&case);
    let row = &provider.relations().records[1];
    assert!(row.is_augmented);
    assert_eq!(row.origin_sample_id.as_ref().unwrap().as_str(), "s3");
}

#[test]
fn a_row_without_a_target_stays_and_says_so() {
    let mut case = Case::chain();
    case.y[3] = None;
    let provider = check_relations(&case);
    assert_eq!(provider.relations().records.len(), 5);
    let y = provider.targets(&[2, 3]);
    assert_eq!(y[0], [2.0]);
    assert!(y[1][0].is_nan());
}

#[test]
fn the_envelope_shares_the_relations_and_binds_one_numeric_table() {
    let data = Case::chain().dataset();
    let provider = provider(&data);
    let envelope = provider.envelope();
    let bound = envelope.coordinator_relations.as_ref().unwrap();
    assert!(bound.same(data.relations()) && bound.same(provider.relations()));
    assert_eq!(
        envelope.relation_fingerprint,
        Some(data.relations().fingerprint().unwrap())
    );
    assert_eq!(
        envelope.plan.output_representation.as_str(),
        "tabular_numeric"
    );
    let step = &envelope.plan.steps[0];
    assert_eq!(step.source_id.as_ref().unwrap().as_str(), "nir");
    assert!(envelope.metadata.is_empty());
}

#[test]
fn each_fingerprint_follows_its_own_part_of_the_dataset() {
    let data = Case::chain().dataset();
    let parts = |provider: &DatasetProvider| {
        let envelope = provider.envelope().clone();
        [
            Some(envelope.schema_fingerprint),
            envelope.relation_fingerprint,
            envelope.data_content_fingerprint,
            envelope.target_content_fingerprint,
        ]
    };
    let same = |one: &DatasetProvider, other: &DatasetProvider| {
        let (one, other) = (parts(one), parts(other));
        [0, 1, 2, 3].map(|part| one[part] == other[part])
    };
    let first = provider(&data);
    assert_eq!(same(&first, &provider(&data)), [true; 4]);

    let mut case = Case::chain();
    case.y[0] = Some(7.0);
    assert_eq!(
        same(&first, &provider(&case.dataset())),
        [true, true, true, false]
    );

    let mut other = (*data).clone();
    other.sources = vec![table("nir", vec![9.0, 1.5, 2.5, 3.5, 4.5], 1)];
    let other = other.check().unwrap();
    assert_eq!(same(&first, &provider(&other)), [true, true, false, true]);

    // The same numbers in another order in memory are the same features.
    let mut other = (*data).clone();
    let mut moved = table("nir", vec![4.5, 3.5, 2.5, 1.5, 0.5], 1);
    moved.places = Places::At([4, 3, 2, 1, 0].into());
    other.sources = vec![moved];
    let other = other.check().unwrap();
    assert_eq!(same(&first, &provider(&other)), [true; 4]);

    let operands = DatasetProvider::new(&data, &read("nir", &[0], false), Some(&[1; 32])).unwrap();
    assert_eq!(same(&first, &operands), [true, true, false, true]);
    let presence = DatasetProvider::new(&data, &read("nir", &[0], true), None).unwrap();
    assert_eq!(same(&first, &presence), [false, true, false, true]);
}

#[test]
fn only_the_asked_rows_are_gathered() {
    let data = Case::chain().dataset();
    let provider = provider(&data);
    assert_eq!(provider.features(&[4, 0]).unwrap(), vec![[4.5], [0.5]]);
    // Rows that follow each other are those of the user, without a copy.
    let Values::Numbers(given) = &data.sources[0].values else {
        unreachable!("the source is a table of numbers");
    };
    let features = provider.features(&[1, 2, 3]).unwrap();
    assert_eq!(features, vec![[1.5], [2.5], [3.5]]);
    assert!(std::ptr::eq(
        features.values().as_ptr(),
        given.line(1).as_ptr()
    ));
}

#[test]
fn sources_stand_side_by_side_and_say_which_rows_they_have() {
    let mut data = (*Case::of(["a", "b", "c"]).dataset()).clone();
    let mut other = table("other", vec![10.0, 11.0, 30.0, 31.0], 2);
    other.places = Places::At([0, NONE, 1].into());
    data.sources.push(other);
    let data = data.check().unwrap();
    let joined = |presence| DatasetProvider::new(&data, &read("joined", &[0, 1], presence), None);
    assert_eq!(
        joined(true).unwrap().features(&[1, 2]).unwrap(),
        vec![[1.5, 1.0, 0.0, 0.0, 0.0], [2.5, 1.0, 30.0, 31.0, 1.0]]
    );
    assert_eq!(
        joined(false).unwrap().features(&[2]).unwrap(),
        vec![[2.5, 30.0, 31.0]]
    );
    // One source of the dataset can be read alone.
    let other = DatasetProvider::new(&data, &read("other", &[1], false), None).unwrap();
    assert_eq!(other.features(&[0]).unwrap(), vec![[10.0, 11.0]]);
}

#[test]
fn several_targets_keep_their_order_and_a_class_has_a_number() {
    let mut data = (*Case::of(["a", "b", "c", "d"]).dataset()).clone();
    data.target = Some(numbers(
        &["protein", "moisture"],
        [
            vec![Some(1.0), None, Some(3.0), Some(4.0)],
            vec![Some(5.0), Some(6.0), Some(7.0), None],
        ],
    ));
    let y = provider(&data.clone().check().unwrap()).targets(&[2, 0]);
    assert_eq!(y, vec![[3.0, 7.0], [1.0, 5.0]]);

    // The classes of the training rows come first, in the order of their texts.
    data.rows.partitions = Codes::of(["test", "train", "train", "train"].map(Some));
    data.task = Some(Task::Classification);
    data.target = Some(Target {
        columns: vec![Column::of_texts([
            Some("apple"),
            Some("wheat"),
            None,
            Some("barley"),
        ])],
        names: vec!["grain".into()],
        names_from: NamesFrom::User,
    });
    let y = provider(&data.check().unwrap()).targets(&[0, 1, 2, 3]);
    assert_eq!([y[0][0], y[1][0], y[3][0]], [2.0, 1.0, 0.0]);
    assert!(y[2][0].is_nan());
}

#[test]
fn a_dataset_without_targets_has_no_target_fingerprint() {
    let mut data = (*Case::of(["a", "b"]).dataset()).clone();
    data.target = None;
    let provider = provider(&data.check().unwrap());
    assert_eq!(provider.envelope().target_content_fingerprint, None);
    let y = provider.targets(&[0, 1]);
    assert_eq!((y.len(), y.width()), (2, 0));
}

#[test]
fn rows_are_found_by_their_names() {
    let data = Case::chain().dataset();
    // The dataset has some names of a longer list.
    let names = data.rows.names.at([4, 2, 0]);
    let rows = Rows::new(names, Codes::of(["train"; 3].map(Some)));
    let some = Dataset::new("some", rows, vec![table("nir", vec![1.0, 2.0, 3.0], 1)]);
    let provider = provider(&some.check().unwrap());
    let ids =
        |names: &[&str]| -> NameList<SampleId> { sample_names(names.iter().copied()).unwrap() };
    assert_eq!(provider.rows(&ids(&["s1", "s5"])), Ok(vec![2, 0]));
    for unknown in ["s2", "s9"] {
        assert_eq!(
            provider.rows(&ids(&["s1", unknown])),
            Err(format!("`{unknown}` is not a row of the dataset"))
        );
    }
}

#[test]
fn the_name_of_the_matrix_is_an_identifier() {
    let data = Case::of(["a", "b"]).dataset();
    let refused = DatasetProvider::new(&data, &read("my source", &[0], false), None);
    let Err(error) = refused else {
        panic!("the name has a space");
    };
    assert_eq!(error, "cannot emit dag-ml-data: source id 'my source' is not a dag-ml identifier (ASCII alphanumeric plus _-. only, max 128 bytes)");
}
