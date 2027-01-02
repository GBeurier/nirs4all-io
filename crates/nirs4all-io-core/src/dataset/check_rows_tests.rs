// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::super::testing::{codes, rows, target};
use super::*;

/// Four training rows after a change, and what the check says.
fn refused(change: impl FnOnce(&mut Dataset)) -> String {
    let mut data = rows(&["a", "b", "c", "d"], &["train"; 4]);
    change(&mut data);
    data.check().unwrap_err()
}

/// As [`refused`], with these partitions.
fn refused_in(partitions: &[&str], change: impl FnOnce(&mut Dataset)) -> String {
    refused(|data| {
        data.rows.partitions = codes(partitions);
        change(data);
    })
}

#[test]
fn each_row_has_one_name_and_a_partition() {
    let twice = rows(&["a", "b", "a"], &["train"; 3]);
    assert_eq!(twice.check().unwrap_err(), "Duplicate identities: 'a'");
    assert_eq!(
        refused_in(&["train"; 3], |_| {}),
        "Partition shape mismatch"
    );
    for part in ["valid", ""] {
        let parts = ["train", "train", "train", part];
        assert_eq!(refused_in(&parts, |_| {}), "Invalid partition");
    }
}

#[test]
fn labels_have_one_name_for_each_row() {
    let alignment = "Origin/fold alignment mismatch";
    let short = codes(&["x"]);
    assert_eq!(
        refused(|data| data.rows.origins = Some(short.clone())),
        alignment
    );
    assert_eq!(
        refused(|data| data.rows.folds = Some(short.clone())),
        alignment
    );
    let blank = codes(&["0", " ", "0", "0"]);
    assert_eq!(refused(|data| data.rows.folds = Some(blank)), alignment);
    let long = "x".repeat(129);
    let error = refused(|data| data.rows.origins = Some(codes(&["a", long.as_str(), "c", "d"])));
    assert!(error.starts_with("origin id \"xxx"), "{error}");

    let units = |cells: &[&str]| {
        let cells = codes(cells);
        refused(|data| data.rows.units = Some(cells))
    };
    assert_eq!(units(&["u"]), "independent_unit_ids shape mismatch");
    assert_eq!(
        units(&["u", "", "v", "w"]),
        "independent_unit_ids: Nonempty string identities required, got null"
    );
    assert_eq!(
        units(&["u", " ", "v", "w"]),
        "independent_unit_ids: Nonempty string identities required, got \" \""
    );
    assert_eq!(
        refused(|data| data.rows.repetitions = Some(codes(&["1", "2", "3", "4"]))),
        "repetition_ids require independent_unit_ids"
    );
    let short = refused(|data| {
        data.rows.units = Some(codes(&["u", "v", "w", "x"]));
        data.rows.repetitions = Some(codes(&["1"]));
    });
    assert_eq!(short, "repetition_ids shape mismatch");
}

#[test]
fn a_group_is_a_text_or_a_finite_number() {
    let groups = |cells: Column| refused(|data| data.rows.groups = Some(cells));
    assert_eq!(groups(Column::Text(codes(&["g"]))), "Group shape mismatch");
    let infinite = Column::of_numbers(vec![1.0, 2.0, f64::INFINITY, 3.0]);
    for cells in [
        infinite,
        Column::of_bools([Some(true); 4]),
        Column::Text(codes(&["g", " ", "g", "g"])),
    ] {
        assert_eq!(groups(cells), LOST_GROUP);
    }
    let large = Column::Numbers(vec![9_007_199_254_740_992.0; 4].into(), true);
    assert_eq!(groups(large), "The group values have integers above 2**53 - 1, which a number of 64 bits can round. Write names of classes, groups or samples as text");
}

#[test]
fn a_sample_a_group_and_a_unit_are_in_one_fold() {
    let folds = |change: fn(&mut Rows)| {
        refused(|data| {
            data.rows.folds = Some(codes(&["0", "0", "1", "1"]));
            change(&mut data.rows);
        })
    };
    assert_eq!(
        folds(|rows| rows.origins = Some(codes(&["a", "b", "a", "d"]))),
        "An origin cannot cross partitions or folds"
    );
    // A row without a declared origin is its own.
    assert_eq!(
        folds(|rows| rows.origins = Some(codes(&["", "b", "a", "d"]))),
        "An origin cannot cross partitions or folds"
    );
    let group = "A group/independent unit cannot cross partitions or folds";
    assert_eq!(
        folds(|rows| rows.groups = Some(Column::Text(codes(&["x", "y", "x", "z"])))),
        group
    );
    assert_eq!(
        folds(|rows| rows.groups = Some(Column::of_numbers(vec![1.0, 2.0, 1.0, 3.0]))),
        group
    );
    assert_eq!(
        folds(|rows| {
            rows.units = Some(codes(&["u", "v", "u", "w"]));
            rows.repetitions = Some(codes(&["1", "1", "2", "1"]));
        }),
        "An independent unit cannot cross partitions or folds: 'u'"
    );
    assert_eq!(
        folds(|rows| rows.folds = Some(codes(&["0", "0", "1", ""]))),
        "Every training row must declare a fold when CV folds are supplied"
    );
}

#[test]
fn a_sample_and_a_unit_are_in_one_partition() {
    let parts = ["train", "train", "val", "test"];
    assert_eq!(
        refused_in(&parts, |data| data.rows.folds =
            Some(codes(&["0", "0", "", "0"]))),
        "Only training samples can declare folds"
    );
    assert_eq!(
        refused_in(&parts, |data| data.rows.origins =
            Some(codes(&["a", "b", "c", "a"]))),
        "An origin cannot cross partitions or folds"
    );
    assert_eq!(
        refused_in(&parts, |data| {
            data.rows.units = Some(codes(&["u", "v", "w", "u"]));
            data.rows.repetitions = Some(codes(&["1", "1", "1", "2"]));
        }),
        "An independent unit cannot cross partitions or folds: 'u'"
    );
    // The run divides the validation rows itself.
    let mut data = rows(&["a", "b"], &["train", "val"]);
    data.rows.origins = Some(codes(&["a", "a"]));
    data.check().unwrap();
    let apart = ["train", "train", "test", "predict"];
    let origins = codes(&["a", "b", "c", "c"]);
    assert_eq!(
        refused_in(&apart, |data| data.rows.origins = Some(origins)),
        "An origin cannot cross partitions or folds"
    );
}

#[test]
fn a_group_with_test_rows_is_accepted_with_a_warning() {
    let warnings = |groups: [&str; 4]| {
        let mut data = rows(&["a", "b", "c", "d"], &["train", "train", "train", "test"]);
        data.rows.folds = Some(codes(&["0", "0", "1", ""]));
        data.rows.groups = Some(Column::Text(codes(&groups)));
        data.check().unwrap().warnings().to_vec()
    };
    assert_eq!(warnings(["x", "x", "y", "x"]), ["1 group(s) are in both the training and the test partition. The folds keep each group together, but the test score measures new samples of known groups, not new groups."]);
    assert!(warnings(["x", "x", "y", "z"]).is_empty());
}

#[test]
fn rows_without_a_group_are_one_block_for_each_partition() {
    let mut data = rows(&["a", "b", "c", "d"], &["train", "train", "val", "test"]);
    data.rows.groups = Some(Column::of_numbers(vec![2.0, f64::NAN, f64::NAN, f64::NAN]));
    let data = data.check().unwrap();
    let train = "train rows without groups";
    let groups = codes(&["2", train, train, "test rows without groups"]);
    assert_eq!(data.rows.groups, Some(Column::Text(groups)));
    assert_eq!(data.warnings(), ["1 of 2 training rows have no label in 'groups', so their sample or group is unknown. The folds keep them together as one block, but can separate them from labelled rows of the same sample or group. Fill in the labels, or remove these rows."]);

    let mut data = rows(&["a", "b"], &["train", "test"]);
    data.rows.groups = Some(Column::Text(codes(&["g", ""])));
    assert!(data.check().unwrap().warnings().is_empty());
}

#[test]
fn labels_that_say_nothing_are_left_out() {
    let mut data = rows(&["a", "b"], &["train"; 2]);
    data.rows.origins = Some(codes(&["a", "b"]));
    data.rows.folds = Some(codes(&["", ""]));
    data.rows.copies = Some([NONE, NONE].into());
    let data = data.check().unwrap();
    assert!(data.rows.origins.is_none() && data.rows.folds.is_none());
    assert!(data.rows.copies.is_none());
}

#[test]
fn a_repeated_unit_names_its_repetitions() {
    let repeated = "Repeated units need distinct repetition_ids";
    let units = || Some(codes(&["u", "u", "v", "w"]));
    assert_eq!(refused(|data| data.rows.units = units()), repeated);
    let error = refused(|data| {
        data.rows.units = units();
        data.rows.repetitions = Some(codes(&["1", "1", "1", "1"]));
    });
    assert_eq!(error, repeated);
    // A copy is not another measurement.
    let mut data = rows(&["a", "b"], &["train"; 2]);
    data.rows.units = Some(codes(&["u", "u"]));
    data.rows.origins = Some(codes(&["a", "a"]));
    data.rows.copies = Some([NONE, 0].into());
    data.check().unwrap();
}

#[test]
fn a_copy_trains_with_the_row_that_it_copies() {
    // `c` is a copy of `a`.
    let copy = |partitions: [&str; 4], change: fn(&mut Dataset)| {
        refused_in(&partitions, |data| {
            data.rows.origins = Some(codes(&["a", "b", "a", "d"]));
            data.rows.copies = Some([NONE, NONE, 0, NONE].into());
            data.target = target(vec![Column::of_numbers(vec![1.0, 2.0, 1.0, 4.0])]);
            change(data);
        })
    };
    let train = ["train"; 4];
    assert_eq!(
        copy(train, |data| data.rows.copies = Some([NONE].into())),
        "copy_of needs one sample ID or null for each sample"
    );
    assert_eq!(
        copy(train, |data| data.rows.copies = Some([NONE, NONE, 9, NONE].into())),
        "`c` is a copy of `9`, which is not a sample of the dataset: a copy can only train a model with a measured row"
    );
    assert_eq!(
        copy(train, |data| data.rows.copies =
            Some([NONE, 0, 1, NONE].into())),
        "`b` is a copy of `a` and has another origin"
    );
    assert_eq!(
        copy(train, |data| data.rows.copies = Some([2, NONE, 0, NONE].into())),
        "`a` is a copy of `c`, which is a copy too: a copy can only train a model with the row that was measured"
    );
    assert_eq!(
        copy(["test", "train", "test", "train"], |_| {}),
        "`c` is a copy of `a`, and a copy can only train a model: `c` is in the partition `test`"
    );
    assert_eq!(
        copy(train, |data| data.rows.folds =
            Some(codes(&["0", "0", "1", "1"]))),
        "`c` is a copy of `a` and has another fold: write the fold of the row"
    );
    for cells in [
        Column::of_numbers(vec![1.0, 2.0, 9.0, 4.0]),
        Column::of_numbers(vec![1.0, 2.0, f64::NAN, 4.0]),
    ] {
        let error = refused(|data| {
            data.rows.origins = Some(codes(&["a", "b", "a", "d"]));
            data.rows.copies = Some([NONE, NONE, 0, NONE].into());
            data.target = target(vec![cells]);
        });
        assert_eq!(error, "`c` is a copy of `a` and has another target");
    }
}

#[test]
fn a_listed_fold_has_training_rows_on_separate_sides() {
    let fold = |train: &[u32], validation: &[u32]| {
        vec![ListedFold {
            id: "fold0".into(),
            train: train.into(),
            validation: validation.into(),
            repetition: 0,
        }]
    };
    let parts = ["train", "train", "val", "test"];
    assert_eq!(
        refused_in(&parts, |data| data.listed_folds = fold(&[0, 77], &[1, 78])),
        "The fold 0 attached to the dataset has 2 rows that the dataset does not have, as 77: write the names of its samples, or their numbers when they have no names."
    );
    assert_eq!(
        refused_in(&parts, |data| data.listed_folds = fold(&[0, 3], &[1])),
        "The fold 0 attached to the dataset has 1 rows of the partition `test` or `predict`, as d. A fold has training rows only."
    );
    let origin = "An origin cannot cross partitions or folds";
    assert_eq!(
        refused_in(&parts, |data| data.listed_folds = fold(&[0, 1], &[1])),
        origin
    );
    assert_eq!(
        refused(|data| {
            data.rows.origins = Some(codes(&["a", "b", "a", "d"]));
            data.listed_folds = fold(&[0, 1], &[2, 3]);
        }),
        origin
    );
    assert_eq!(
        refused(|data| {
            data.rows.units = Some(codes(&["u", "v", "u", "w"]));
            data.rows.repetitions = Some(codes(&["1", "1", "2", "1"]));
            data.listed_folds = fold(&[0, 1], &[2, 3]);
        }),
        "An independent unit cannot cross partitions or folds: 'u'"
    );
    let mut data = rows(&["a", "b", "c"], &["train"; 3]);
    data.listed_folds = fold(&[0], &[1, 2]);
    data.check().unwrap();
}

#[test]
fn a_parent_has_a_place_for_each_row() {
    let error = refused(|data| {
        data.parent = Some(Parent {
            numbers: [0; 32],
            rows: [ParentRow::Place(0)].into(),
        });
    });
    assert_eq!(error, "The parent needs one place for each row");
}

#[test]
fn training_rows_without_a_target_stay() {
    let mut data = rows(&["a", "b"], &["train"; 2]);
    data.target = target(vec![Column::of_numbers(vec![1.0, f64::NAN])]);
    let data = data.check().unwrap();
    assert_eq!(data.len(), 2);
    assert!(!data.target.as_ref().unwrap().columns[0].has(1));
}
