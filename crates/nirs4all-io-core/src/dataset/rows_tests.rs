// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use dag_ml_data_core::Matrix;

use super::super::testing::{codes, rows, table, target};
use super::*;

const PARTS: [&str; 4] = ["train", "train", "train", "test"];

fn data() -> Dataset {
    let mut data = rows(&["a", "b", "c", "d"], &PARTS);
    let plants = Column::Text(codes(&["p", "", "", ""]));
    data.metadata.insert("plant".into(), plants);
    data
}

fn texts(cells: &[&str]) -> Column {
    Column::Text(codes(cells))
}

fn names(data: &Dataset) -> Vec<&str> {
    data.rows.names.iter().map(SampleName::as_str).collect()
}

fn partitions(data: &Dataset) -> Vec<&str> {
    (0..data.len())
        .map(|row| data.rows.partition(row))
        .collect()
}

fn owned(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| (*name).to_owned()).collect()
}

/// The address of the first block of numbers.
fn address(data: &Dataset) -> *const f64 {
    let Values::Numbers(parts) = &data.sources[0].values else {
        panic!("a table of numbers")
    };
    assert_eq!(parts.blocks().len(), 1);
    parts.blocks()[0].values().as_ptr()
}

#[test]
fn a_change_of_the_rows_copies_no_number() {
    let mut data = data();
    data.rows.folds = Some(codes(&["f", "g", "g", ""]));
    data.target = target(vec![Column::of_numbers(vec![1.0, 2.0, 3.0, 4.0])]);
    let data = data.check().unwrap();
    let block = address(&data);
    for changed in [
        data.select(&[3, 0, 2]),
        data.part(&[1, 0]),
        data.without_folds(),
        data.hold_out(&[0], &[2]),
        data.with_partition("test", "predict"),
        data.without_partition("test"),
        data.with_one_partition("predict"),
        data.groups_as_metadata(),
    ] {
        assert_eq!(address(&changed.unwrap()), block);
    }
    let part = data.select(&[3, 0, 2]).unwrap();
    let source = &part.sources[0];
    let lines = (0..3).map(|row| source.line(row)).collect::<Vec<_>>();
    assert_eq!(lines, [Some(3), Some(0), Some(2)]);
    let learned = part.target.as_ref().unwrap().columns[0].cells();
    let learned = learned.map(|cell| cell.measured()).collect::<Vec<_>>();
    assert_eq!(learned, [Some(4.0), Some(1.0), Some(3.0)]);
    assert_eq!(names(&part), ["d", "a", "c"]);
}

#[test]
fn training_rows_without_a_sample_name_are_one_group_when_the_dataset_has_none() {
    let data = data().check().unwrap();
    let mut told = Vec::new();
    let named = data.with_samples_of_column("plant", &mut told).unwrap();
    let start = "2 of 3 training rows have no label in 'plant'";
    assert!(told[0].starts_with(start), "{told:?}");
    assert!(told[0].contains("one block"), "{told:?}");
    let unknown = "train rows without plant";
    let labels = texts(&["p", unknown, unknown, "test rows without plant"]);
    assert_eq!(named.rows.groups, Some(labels.clone()));
    // Now the dataset has groups, which decide.
    let named = named.with_samples_of_column("plant", &mut told).unwrap();
    assert!(told[1].contains("a sample of its own"), "{told:?}");
    assert_eq!(named.rows.groups, Some(labels));
    let other = data.with_samples_of_column("other", &mut told).unwrap();
    assert_eq!((other.rows.groups.is_none(), told.len()), (true, 2));
}

#[test]
fn groups_move_to_other_rows_and_to_the_metadata() {
    let mut data = data();
    data.rows.groups = Some(texts(&["x", "y", "z", "w"]));
    data.rows.folds = Some(codes(&["f", "f", "g", ""]));
    let data = data.check().unwrap();
    let moved = data.with_groups(&[0, 0, 2, 3]).unwrap();
    let moved = moved.groups_as_metadata().unwrap();
    assert!(moved.rows.groups.is_none());
    assert_eq!(moved.metadata["groups"], texts(&["x", "x", "z", "w"]));
    assert!(moved.rows.folds.is_some());
    assert!(moved.without_folds().unwrap().rows.folds.is_none());
    // A column that the user wrote stays, and can be the groups of a split.
    let mut told = Vec::new();
    let split = moved.with_split_groups(&owned(&["groups"]), &mut told);
    assert_eq!(
        split.unwrap().rows.groups,
        Some(texts(&["x", "x", "z", "w"]))
    );
    assert!(told.is_empty());
}

#[test]
fn held_out_rows_are_test_rows_and_unused_rows_leave() {
    let mut data = data();
    // The rows `a` and `b` are scans of one sample: no dataset has one in `train` and one in `test`.
    data.rows.origins = Some(codes(&["s", "s", "c", "d"]));
    data.listed_folds = vec![ListedFold {
        id: "f".into(),
        train: [0, 1].into(),
        validation: [2].into(),
        repetition: 0,
    }];
    let data = data.check().unwrap();
    let held = data.hold_out(&[1], &[0]).unwrap();
    assert_eq!(names(&held), ["b", "c", "d"]);
    assert_eq!(partitions(&held), ["test", "train", "test"]);
    let fold = &held.listed_folds[0];
    assert_eq!((&*fold.train, &*fold.validation), (&[][..], &[1][..]));
    let mut data = Dataset::clone(&data);
    data.listed_folds.clear();
    data.rows.folds = Some(codes(&["f", "f", "g", ""]));
    let data = data.check().unwrap();
    let held = data.hold_out(&[0, 1], &[3]).unwrap();
    assert_eq!(partitions(&held), ["test", "test", "train", "test"]);
    let folds = held.rows.folds.as_ref().unwrap();
    assert_eq!((folds.text(0), folds.text(2)), (None, Some("g")));
    // One scan alone would put the sample on both sides.
    assert!(data.hold_out(&[0], &[]).is_err());
}

#[test]
fn metadata_columns_declare_the_groups() {
    let mut data = data();
    data.metadata = [
        ("plant", texts(&["p1", "p1", "p2", "p2"])),
        (
            "year",
            Column::of_numbers(vec![2024.0, 2025.0, 2024.0, 2024.0]),
        ),
        ("plot", texts(&["1", "2", "", "3"])),
    ]
    .map(|(name, cells)| (name.to_owned(), cells))
    .into_iter()
    .collect();
    let mut one = data.clone();
    one.declare_groups(&owned(&["year"])).unwrap();
    let years = texts(&["2024", "2025", "2024", "2024"]);
    assert_eq!(one.rows.groups, Some(years));
    let error = one.declare_groups(&owned(&["plant"])).unwrap_err();
    assert!(error.contains("other groups"), "{error}");
    let mut two = data.clone();
    two.declare_groups(&owned(&["plant", "year"])).unwrap();
    let groups = two.rows.groups.clone().unwrap();
    assert_eq!(groups.cell(0), Cell::Text(r#"["p1","2024"]"#.into()));
    assert_eq!(groups.cell(2), groups.cell(3));
    two.check().unwrap();
    // Nobody knows the group of a row without a value.
    let mut gap = data.clone();
    let told = gap.declare_groups(&owned(&["plot"])).unwrap();
    let start = "1 of 3 training rows have no label in 'plot'";
    assert!(told[0].starts_with(start), "{told:?}");
    let labels = texts(&["1", "2", "train rows without plot", "3"]);
    assert_eq!(gap.rows.groups, Some(labels));
    // The same groups under other names stay as the dataset has them.
    data.rows.groups = Some(texts(&["a", "a", "b", "b"]));
    data.declare_groups(&owned(&["plant"])).unwrap();
    assert_eq!(data.rows.groups, Some(texts(&["a", "a", "b", "b"])));
    let error = data.declare_groups(&owned(&["tree"])).unwrap_err();
    assert!(
        error.contains("no column `tree`; it has: `plant`, `"),
        "{error}"
    );
}

#[test]
fn the_rows_without_a_name_are_known() {
    let mut data = data();
    assert!(data.rows.unnamed_rows().is_empty());
    data.rows.unnamed = Unnamed::Some([1, 3].into());
    assert_eq!(data.rows.unnamed_rows(), [1, 3]);
    data.rows.unnamed = Unnamed::All;
    assert_eq!(data.rows.unnamed_rows(), [0, 1, 2, 3]);
    // Another row says that its sample is `a`, so a user gave this name.
    data.rows.origins = Some(codes(&["a", "a", "c", "d"]));
    assert_eq!(data.rows.unnamed_rows(), [1, 2, 3]);
    // A copy has the number of the row that it copies.
    data.rows.copies = Some([NONE, 0, NONE, NONE].into());
    assert_eq!(data.rows.unnamed_rows(), [0, 1, 2, 3]);
    assert_eq!(data.rows.places(["d", "z", "a"]), [3, NONE, 0]);
}

#[test]
fn a_copy_needs_the_row_that_it_copies() {
    let mut data = data();
    data.rows.origins = Some(codes(&["a", "b", "a", "d"]));
    data.rows.copies = Some([NONE, NONE, 0, NONE].into());
    let data = data.check().unwrap();
    let moved = data.select(&[2, 3, 0]).unwrap();
    assert_eq!(moved.rows.copied(0), Some(2));
    let error = data.select(&[1, 2]).unwrap_err();
    assert!(
        error.starts_with("`c` is a copy of `a`, which is not a sample of the dataset"),
        "{error}"
    );
}

fn places(rows: &[u32]) -> Vec<ParentRow> {
    rows.iter().copied().map(ParentRow::Place).collect()
}

/// The rows of a dataset are the same with other names, metadata and partitions, and others with
/// other targets. A part of it says which ones it has, whatever it changed of them.
#[test]
fn a_part_tells_which_rows_of_which_dataset_it_has() {
    let with_target = |first: f64| {
        let mut data = data();
        data.target = target(vec![Column::of_numbers(vec![first, 2.0, 3.0, 4.0])]);
        data
    };
    let whole = with_target(1.0).check().unwrap();
    let own = whole.parent();
    assert_eq!(*own.rows, *places(&[0, 1, 2, 3]));
    let mut same = with_target(1.0);
    same.name = "other".into();
    same.metadata.clear();
    assert_eq!(same.check().unwrap().parent(), own);
    let other = with_target(-7.0).check().unwrap();
    assert_ne!(other.parent().numbers, own.numbers);
    assert_eq!(other.parent().shared(&own), 0);

    let parent = whole.parent_of_rows(&owned(&["c", "a", "apart"]));
    let apart = ParentRow::Name("apart".into());
    assert_eq!(*parent.rows, [places(&[2, 0]), vec![apart]].concat());
    assert_eq!(parent.numbers, own.numbers);
    assert_eq!(parent.shared(&own), 2);
    // A part of this part has the places of the first dataset.
    let part = whole.part(&[3, 1, 0]).unwrap();
    let part = part.select(&[2, 0]).unwrap();
    assert_eq!(*part.parent().rows, *places(&[0, 3]));
    assert_eq!(part.parent().numbers, own.numbers);
    assert_eq!(part.identity(), whole.select(&[0, 3]).unwrap().identity());
}

/// The rows leave every field, also a source without some rows and series of other lengths.
#[test]
fn the_rows_of_a_partition_leave_the_dataset() {
    let mut data = rows(&["a", "b", "c"], &["train", "val", "test"]);
    data.target = target(vec![Column::of_numbers(vec![1.0, 2.0, 3.0])]);
    data.metadata.insert("site".into(), texts(&["x", "y", "z"]));
    data.rows.unnamed = Unnamed::Some([1, 2].into());
    data.parent = Some(Parent {
        numbers: [1; 32],
        rows: [2, 1, 0].map(ParentRow::Place).into(),
    });
    let points = Matrix::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], 5).unwrap();
    let series = Values::Series(Series {
        points: points.into(),
        offsets: [0, 2, 3, 5].into(),
        times: None,
    });
    let axes = [Axis::new("time", 0), Axis::new("variable", 1)];
    data.sources = vec![
        Source {
            places: Places::At([1, 0, NONE].into()),
            ..table("some", vec![20.0, 10.0], 1)
        },
        Source::new("series", Representation::Series, series, axes),
    ];
    let data = data.check().unwrap();
    let left = data.without_partition("val").unwrap();
    let left = left.with_partition("test", "train").unwrap();
    assert_eq!(names(&left), ["a", "c"]);
    assert_eq!(partitions(&left), ["train", "train"]);
    assert_eq!(left.rows.unnamed, Unnamed::Some([1].into()));
    let parent = left.parent.as_ref().unwrap();
    assert_eq!(*parent.rows, [2, 0].map(ParentRow::Place));
    let y = &left.target.as_ref().unwrap().columns[0];
    assert_eq!(*y, Column::of_numbers(vec![1.0, 3.0]));
    assert_eq!(left.metadata["site"], texts(&["x", "z"]));
    let [some, series] = left.sources.as_slice() else {
        panic!("two sources")
    };
    assert_eq!((some.line(0), some.line(1)), (Some(1), None));
    let Values::Series(points) = &series.values else {
        panic!("series")
    };
    let observations = |row| points.observations(series.line(row).unwrap());
    assert_eq!((observations(0), observations(1)), (0..2, 3..5));
    let sizes = data.rows.partition_sizes();
    let sizes = sizes.iter().map(|(part, size)| (&**part, *size));
    let expected = [("train", 1), ("val", 1), ("test", 1)];
    assert_eq!(sizes.collect::<Vec<_>>(), expected);
}

#[test]
fn displayed_numbers_survive_selection_without_changing_identity() {
    let counted = |counted: bool| {
        let mut data = rows(&["a", "b"], &["train"; 2]);
        let mut target = target(vec![Column::of_numbers(vec![1.0, 3.0])]).unwrap();
        target.names_from = match counted {
            true => NamesFrom::Counted,
            false => NamesFrom::Nobody,
        };
        data.target = Some(target);
        data.sources[0].counted = counted;
        data.check().unwrap()
    };
    let data = counted(true);
    assert_eq!(data.identity(), counted(false).identity());
    let part = data.select(&[1]).unwrap();
    assert!(part.sources[0].counted);
    let target = part.target.as_ref().unwrap();
    assert_eq!(target.names_from, NamesFrom::Counted);
}
