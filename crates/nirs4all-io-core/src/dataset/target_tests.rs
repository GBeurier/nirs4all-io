// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use serde_json::Value;

use super::super::testing::{codes, rows, target};
use super::*;

fn owned(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| (*name).to_owned()).collect()
}

/// Two unnamed targets, or targets with these names.
fn names(names: &[&str], counted: bool) -> TargetNames {
    TargetNames {
        names: owned(names),
        width: if names.is_empty() { 2 } else { names.len() },
        counted,
    }
}

fn numbers(cells: &[f64]) -> Column {
    Column::of_numbers(cells.to_vec())
}

fn classes(cells: &[f64]) -> Column {
    Column::Numbers(cells.to_vec().into(), true)
}

/// Rows `a`, `b` and so on, where only the last one is not a training row.
fn data(columns: Vec<Column>) -> CheckedDataset {
    let count = columns[0].len();
    let mut partitions = vec!["train"; count];
    partitions[count - 1] = "test";
    let mut data = rows(&["a", "b", "c", "d"][..count], &partitions);
    data.target = target(columns);
    data.check().unwrap()
}

fn declared(columns: Vec<Column>, task: Task) -> Result<(Vec<Column>, Vec<String>)> {
    let mut warnings = Vec::new();
    let learned = data(columns).with_task(task, &mut warnings)?;
    assert_eq!(learned.task, Some(task));
    Ok((learned.target.clone().unwrap().columns, warnings))
}

#[test]
fn a_task_learns_the_measured_values_or_the_classes() {
    let y = vec![28.0, 29.0, 28.0, 31.0];
    let (learned, _) = declared(vec![numbers(&y)], Task::Regression).unwrap();
    assert_eq!(learned, [numbers(&y)]);
    let (learned, _) = declared(vec![numbers(&y)], Task::Classification).unwrap();
    assert_eq!(learned, [classes(&y)]);
    let measured = declared(
        vec![numbers(&[1.25, 2.5, 3.125, 4.0625])],
        Task::Classification,
    );
    assert!(measured.unwrap_err().contains("measured values"));
}

#[test]
fn a_regression_learns_numbers_beside_the_numbers_of_names() {
    // `a` is only in the test row, so it comes after the names of the training rows.
    let y = vec![
        Column::Text(codes(&["28.5", "29", "n/a", "31"])),
        Column::Text(codes(&["low", "high", "low", "a"])),
    ];
    let (learned, warnings) = declared(y, Task::Regression).unwrap();
    let expected = [
        numbers(&[28.5, 29.0, f64::NAN, 31.0]),
        numbers(&[1.0, 0.0, 1.0, 2.0]),
    ];
    assert_eq!(learned, expected);
    assert!(warnings[0].contains("the first one is `n/a` of the sample `c`"));
    assert!(warnings[1].contains("class names (high, low, a)"));
}

#[test]
fn a_number_with_a_comma_is_not_a_class() {
    let y = Column::Text(codes(&["1,5", "2,5"]));
    let refused = declared(vec![y], Task::Regression).unwrap_err();
    assert!(refused.contains("such as '1,5'"), "{refused}");
}

#[test]
fn the_values_say_which_task_they_look_like() {
    let tasks = |cells: Column| {
        let data = data(vec![cells]);
        let target = data.undeclared_task().unwrap();
        (
            target.tasks()[0],
            target.is_numeric(),
            target.can_be_classes(),
        )
    };
    let text = |cells: &[&str]| Column::Text(codes(cells));
    assert_eq!(
        tasks(numbers(&[0.0, 1.0, 1.0, 0.0])),
        ("binary", true, true)
    );
    assert_eq!(
        tasks(numbers(&[0.5, 1.25, 3.5, 2.75])),
        ("regression", true, false)
    );
    assert_eq!(tasks(text(&["p", "q", "", "p"])), ("binary", false, true));
    assert_eq!(
        tasks(text(&["p", "q", "r", "p"])),
        ("multiclass", false, true)
    );
    // A text with a comma is a number that nobody declared.
    assert_eq!(tasks(text(&["1,5", "2.5"])), ("regression", false, true));
    let done = data(vec![numbers(&[1.5, 2.5])]);
    let done = done.with_task(Task::Regression, &mut vec![]).unwrap();
    assert!(done.undeclared_task().is_none());
}

#[test]
fn a_value_on_a_point_is_in_the_class_above_it() {
    let one = data(vec![numbers(&[1.0, 2.0, f64::NAN, 3.5])]);
    let cut = one.cut_targets(&[vec![2.0, 3.0]], &[], &mut vec![]);
    let cut = cut.unwrap();
    assert_eq!(cut.task, Some(Task::Classification));
    let found = &cut.target.as_ref().unwrap().columns;
    assert_eq!(*found, [classes(&[0.0, 1.0, f64::NAN, 2.0])]);
    assert!(cut.cut_targets(&[vec![2.0]], &[], &mut vec![]).is_err());
    let two = data(vec![numbers(&[1.0, 2.0]), numbers(&[1.0, 9.0])]);
    let mut two = two.target.clone().unwrap();
    two.names_from = NamesFrom::Nobody;
    let cut = two.cut(&[vec![2.0], vec![1.0, 5.0]], &[], &mut vec![]);
    let expected = [classes(&[0.0, 1.0]), classes(&[1.0, 2.0])];
    assert_eq!(cut.unwrap().columns, expected);
}

#[test]
fn the_cut_of_a_target_follows_its_name() {
    let points = [vec![11.0], vec![189.0]];
    let learned = owned(&["low", "high"]);
    let cut = |names: &[&str], cells: Vec<Column>| {
        let mut target = target(cells).unwrap();
        target.names = names.iter().map(|name| Name::from(*name)).collect();
        let cut = target.cut(&points, &learned, &mut vec![]);
        cut.map(|target| target.columns)
    };
    let text = |cell: &str| Column::Text(codes(&[cell]));
    let of = |cells: &[f64]| cells.iter().map(|cell| classes(&[*cell])).collect();
    let found = cut(&["low", "high"], vec![text("12"), numbers(&[188.0])]);
    assert_eq!(found, Ok(of(&[1.0, 0.0])));
    let found = cut(&["high", "low"], vec![text("188"), numbers(&[12.0])]);
    assert_eq!(found, Ok(of(&[0.0, 1.0])));
    let found = cut(
        &["high", "other", "low"],
        vec![numbers(&[190.0]), numbers(&[5.5]), numbers(&[12.0])],
    );
    assert_eq!(
        found,
        Ok(vec![classes(&[1.0]), numbers(&[5.5]), classes(&[1.0])])
    );
    assert_eq!(cut(&["high"], vec![numbers(&[188.0])]), Ok(of(&[0.0])));
    let refused = cut(&["high"], vec![text("much")]).unwrap_err();
    assert!(
        refused.contains("the target `high` has `much`"),
        "{refused}"
    );
}

#[test]
fn only_a_positional_match_of_several_targets_warns() {
    let named = names(&["oil", "ash"], false);
    let mut warnings = Vec::new();
    for counted in [false, true] {
        let given = names(&[], counted);
        named.places_in(&given, &mut warnings).unwrap();
    }
    assert_eq!(warnings, ["the training targets are oil, ash and the new targets have no names: columns are read by position"]);
    warnings.clear();
    let unnamed = names(&[], false);
    unnamed.places_in(&named, &mut warnings).unwrap();
    assert_eq!(warnings, ["the training targets have no names and the new targets are oil, ash: columns are read by position"]);
    warnings.clear();
    let (one, alone) = (names(&["oil"], false), TargetNames::new(vec![], 1).unwrap());
    one.places_in(&alone, &mut warnings).unwrap();
    alone.places_in(&one, &mut warnings).unwrap();
    unnamed.places_in(&unnamed, &mut warnings).unwrap();
    assert!(warnings.is_empty());
}

#[test]
fn target_column_rules() {
    type Case<'a> = (&'a [&'a str], &'a [&'a str], Option<&'a [usize]>);
    let cases: &[Case] = &[
        (&["a", "b"], &["a", "b"], Some(&[0, 1])),
        (&["a", "b"], &["b", "a"], Some(&[1, 0])),
        (&["a", "b"], &["b", "a", "c"], Some(&[1, 0])),
        (&["a", "b"], &["a"], None),
        (&["a", "b"], &["c", "d"], None),
        (&["protein"], &["moisture"], None),
        (&["y"], &["moisture"], None),
        (&["0", "1"], &["1", "2"], None),
        (&["y0", "y1"], &["y1", "other"], None),
        (&["a", "y0"], &["y0", "y1"], None),
        (&["a", "y0"], &["y0", "a"], Some(&[1, 0])),
        (&[], &["1", "0"], Some(&[1, 0])),
        (&[], &["y1", "y0"], Some(&[1, 0])),
        (&[], &["V2", "V1"], Some(&[1, 0])),
        (&[], &["01", "00"], Some(&[0, 1])),
        (&[], &["y1", "column_1"], Some(&[0, 1])),
        (&[], &["1", "column_1"], Some(&[0, 1])),
        (&[], &["2", "1"], Some(&[0, 1])),
        (&[], &["a", "b"], Some(&[0, 1])),
        (&[], &["1", "0", "2"], None),
        (&["1", "0"], &[], Some(&[0, 1])),
        (&["y1", "y0"], &[], Some(&[0, 1])),
        (&[], &[], Some(&[0, 1])),
    ];
    for &(train, new, expected) in cases {
        let found = names(train, false).places_in(&names(new, false), &mut vec![]);
        assert_eq!(found.ok().as_deref(), expected, "{train:?}, {new:?}");
    }
    let one = TargetNames::new(vec![], 1).unwrap();
    assert!(names(&[], false).places_in(&one, &mut vec![]).is_err());
}

/// The numbers that a reader shows for columns without names say which column is which.
#[test]
fn counted_and_bare_targets() {
    let of = |names: &[&str], counted| TargetNames {
        names: owned(names),
        width: 3,
        counted,
    };
    let straight = [0, 1, 2];
    for labels in [["2", "0", "1"], ["y2", "y0", "y1"], ["V3", "V1", "V2"]] {
        let other = ["a", "b", "c"];
        for (trained, new, counted, order, warns) in [
            (&labels[..], &[][..], true, [2, 0, 1], false),
            (&labels, &[], false, straight, true),
            (&[], &labels, false, [1, 2, 0], false),
            (&other, &[], true, straight, true),
            (&other, &[], false, straight, true),
            (&[], &other, false, straight, true),
            (&[], &[], true, straight, false),
        ] {
            let mut told = vec![];
            let found = of(trained, false).places_in(&of(new, counted), &mut told);
            assert_eq!(found.unwrap(), order);
            assert_eq!(!told.is_empty(), warns);
        }
    }
}

#[test]
fn names_are_one_for_each_target() {
    assert!(TargetNames::new(owned(&["a", "b"]), 2).is_ok());
    assert!(TargetNames::new(vec![], 2).is_ok());
    for wrong in [&["a"][..], &["a", "a"]] {
        let refused = TargetNames::new(owned(wrong), 2).unwrap_err();
        assert!(refused.starts_with("2 targets need one name each, got ["));
    }
}

#[test]
fn a_dataset_takes_the_targets_of_a_training() {
    let data = data(vec![numbers(&[1.0, 2.0]), numbers(&[3.0, 4.0])]);
    let mut told = Vec::new();
    let one = data.with_targets_like(&names(&["y1"], false), &mut told);
    let one = one.unwrap();
    assert_eq!(one.target_names(), names(&["y1"], false));
    let target = one.target.as_ref().unwrap();
    assert_eq!(target.columns, [numbers(&[3.0, 4.0])]);
    let bare = data.with_targets_like(&names(&[], false), &mut told);
    let bare = bare.unwrap();
    assert_eq!(bare.target_names(), names(&[], false));
    assert!(told.is_empty());
}

#[test]
fn a_unit_gives_its_known_target_once() {
    let mut data = rows(&["a", "b", "c", "d"], &["train", "train", "train", "test"]);
    data.rows.units = Some(codes(&["u", "v", "v", "w"]));
    data.target = target(vec![
        numbers(&[1.0, 2.0, 2.0, 3.0]),
        numbers(&[5.0, f64::NAN, 7.0, 8.0]),
    ]);
    let every = data.known_targets(&[0, 1, 2], false).unwrap();
    assert_eq!(every, [vec![1.0, 2.0, 2.0], vec![5.0, 7.0]]);
    let once = data.known_targets(&[0, 1, 2], true).unwrap();
    assert_eq!(once, [vec![1.0, 2.0], vec![5.0, 7.0]]);
    assert_eq!(data.rows_without_target(), [1]);
    assert_eq!(data.target.as_ref().unwrap().known(), [2, 1, 2, 2]);
    data.target = target(vec![numbers(&[1.0, 2.0, 9.0, 3.0])]);
    let refused = data.known_targets(&[1, 2], true).unwrap_err();
    assert!(refused.contains("the independent unit `v`"), "{refused}");
    data.target = None;
    assert!(data.rows_without_target().is_empty());
}

/// The names of the training rows come first, in the order that Python gives them too.
#[test]
fn text_classes_share_one_codebook() {
    let fixture = include_str!("../../../../tests/fixtures/public-text-classes.json");
    let fixture: Value = serde_json::from_str(fixture).unwrap();
    let record = &fixture["record"]["dataset"];
    fn texts(list: &Value) -> Vec<&str> {
        let list = list.as_array().unwrap().iter();
        list.map(|text| text.as_str().unwrap()).collect()
    }
    let parts = texts(&record["partitions"]["values"]);
    let labels = texts(&record["y"]["values"]).into_iter();
    let seen = record["target_mask"]["values"].as_array().unwrap();
    let labels = labels.zip(seen);
    let labels = labels.map(|(label, seen)| (*seen == true).then_some(label));
    let mut data = rows(&texts(&record["sample_ids"]), &parts);
    data.target = target(vec![Column::of_texts(labels)]);
    data.task = Some(Task::Classification);
    let learned = data.check().unwrap().classes();
    let [column] = learned.columns.as_slice() else {
        panic!("one target")
    };
    let names = column.names.as_ref().unwrap();
    let names = names.iter().map(|name| &**name);
    assert_eq!(names.collect::<Vec<_>>(), texts(&fixture["classes"]));
    for part in ["train", "test"] {
        let codes = column.numbers.iter().zip(&parts);
        let codes = codes.filter(|(_, of)| **of == part);
        let codes = codes.map(|(code, _)| (!code.is_nan()).then_some(*code as i64));
        let codes = codes.collect::<Vec<_>>();
        assert_eq!(json!(codes), fixture["codes"][part]);
    }
}

#[test]
fn decimal_class_labels_become_whole_numbers_or_text() {
    let written = |cells: &[f64]| {
        let labels = target(vec![numbers(cells)]).unwrap().with_class_labels();
        labels.map(|target| target.columns[0].clone())
    };
    assert_eq!(written(&[1.0, 0.0]), Ok(classes(&[1.0, 0.0])));
    let text = Column::Text(codes(&["1.5", "0.0"]));
    assert_eq!(written(&[1.5, 0.0]), Ok(text));
    assert_eq!(written(&[f64::NAN, 2.0]), Ok(classes(&[f64::NAN, 2.0])));
    let refused = written(&[9_007_199_254_740_994.0]).unwrap_err();
    assert!(refused.starts_with("A class label beyond 2**53"));
}
