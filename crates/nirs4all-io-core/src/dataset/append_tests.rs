// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use dag_ml_data_core::Matrix;

use super::super::testing::{codes, table};
use super::*;

/// Training rows with two bands at these wavelengths.
fn cohort(ids: &[&str], wavelengths: [f64; 2], x: Vec<f64>) -> Dataset {
    let axis = Axis {
        unit: Some("nm".into()),
        places: Some(Column::of_numbers(wavelengths.to_vec())),
        ..Axis::new("wavelength", 2)
    };
    let values = Values::Numbers(Matrix::new(x, ids.len()).unwrap().into());
    let source = Source::new("nir", Representation::Signal, values, [axis]);
    let partitions = codes(&vec!["train"; ids.len()]);
    let names = sample_names(ids.iter().copied()).unwrap();
    Dataset::new("d", Rows::new(names, partitions), vec![source])
}

/// One or more rows with the same numbers.
fn bare(ids: &[&str]) -> Dataset {
    cohort(ids, [1000.0, 1100.0], [1.0, 2.0].repeat(ids.len()))
}

fn named(names: &[&str], columns: Vec<Column>, names_from: NamesFrom) -> Option<Target> {
    Some(Target {
        names: names.iter().map(|name| Name::from(*name)).collect(),
        columns,
        names_from,
    })
}

fn number(cell: f64) -> Column {
    Column::of_numbers(vec![cell])
}

fn texts(cells: &[&str]) -> Column {
    Column::Text(codes(cells))
}

/// The measured targets of a row.
fn learned(data: &Dataset, row: usize) -> Vec<Option<f64>> {
    let target = data.target.as_ref().unwrap();
    let cells = target.columns.iter().map(|cells| cells.cell(row));
    cells.map(|cell| cell.measured()).collect()
}

fn names(data: &Dataset) -> Vec<&str> {
    data.rows.names.iter().map(SampleName::as_str).collect()
}

/// The cells of a source for a row.
fn cells(data: &Dataset, row: usize) -> &[f64] {
    let Values::Numbers(parts) = &data.sources[0].values else {
        panic!("numbers")
    };
    parts.line(data.sources[0].line(row).unwrap())
}

fn append(
    data: &CheckedDataset,
    more: Dataset,
    label: &str,
) -> Result<(CheckedDataset, Appended, Vec<String>)> {
    let mut warnings = Vec::new();
    let more = more.check().unwrap();
    let (data, appended) = data.append(&more, "train", label, &mut warnings)?;
    Ok((data, appended, warnings))
}

#[test]
fn an_addition_of_rows_copies_no_block_of_numbers() {
    let one = bare(&["a", "b", "c"]).check().unwrap();
    let one = one.select(&[2, 0]).unwrap();
    let other = bare(&["d"]).check().unwrap();
    let (both, added) = one.append(&other, "test", "test", &mut vec![]).unwrap();
    let blocks = |data: &Dataset| {
        let Values::Numbers(parts) = &data.sources[0].values else {
            panic!("numbers")
        };
        let blocks = parts.blocks().iter();
        blocks
            .map(|block| block.values().as_ptr())
            .collect::<Vec<_>>()
    };
    assert_eq!(blocks(&both), [blocks(&one), blocks(&other)].concat());
    assert_eq!(added.rows, 2..3);
    assert_eq!(names(&both), ["c", "a", "d"]);
    let lines = (0..3).map(|row| both.sources[0].line(row));
    assert_eq!(lines.collect::<Vec<_>>(), [Some(2), Some(0), Some(3)]);
    assert_eq!(both.rows.partition(2), "test");
}

#[test]
fn declared_and_unnamed_targets_stay_distinct() {
    let row = |id: &str, names: &[&str]| {
        let mut data = bare(&[id]);
        let columns = vec![number(1.25), number(101.25)];
        data.target = match names {
            [] => named(&["y0", "y1"], columns, NamesFrom::Nobody),
            names => named(names, columns, NamesFrom::User),
        };
        data
    };
    let straight = [Some(1.25), Some(101.25)];
    let data = row("train", &["b", "a"]).check().unwrap();
    let (data, ..) = append(&data, row("test", &[]), "test").unwrap();
    assert_eq!(learned(&data, 1), straight);
    // The names of this training are the numbers of its columns, in another order.
    let data = row("train", &["y1", "y0"]).check().unwrap();
    let (data, _, warnings) = append(&data, row("test", &[]), "test").unwrap();
    assert!(warnings[0].contains("y1, y0"));
    assert_eq!(learned(&data, 1), straight);
    let (data, ..) = append(&data, row("named", &["y0", "y1"]), "test").unwrap();
    assert_eq!(learned(&data, 2), [Some(101.25), Some(1.25)]);
}

#[test]
fn test_targets_and_empty_cells_follow_the_training_names() {
    let row = |id: &str, names: &[&str], first: f64| {
        let mut data = bare(&[id]);
        let columns = vec![number(first), number(101.25)];
        data.target = named(names, columns, NamesFrom::User);
        data
    };
    let data = row("train", &["a", "b"], 1.25).check().unwrap();
    let test = row("test", &["b", "a"], f64::NAN);
    let (data, ..) = append(&data, test, "test").unwrap();
    assert_eq!(learned(&data, 1), [Some(101.25), None]);
    let other = row("other", &["b", "c"], 1.25);
    let error = append(&data, other, "test").unwrap_err();
    assert!(
        error.starts_with("`test`: the dataset has no target a. Given [\"b\", \"c\"]"),
        "{error}"
    );
    let error = append(&data, bare(&["none"]), "test").unwrap_err();
    assert_eq!(
        error,
        "`test`: The new targets have 0 columns, and the first ones have 2"
    );
}

#[test]
fn a_join_keeps_the_numbers_of_each_row() {
    let reversed = |ids: &[&str], x: Vec<f64>| {
        let mut data = cohort(ids, [1000.0, 1100.0], x);
        data.sources[0].places = Places::At([1, 0].into());
        data
    };
    let train = reversed(&["a", "b"], vec![2.0, 2.0, 1.0, 1.0]);
    let train = train.check().unwrap();
    let test = reversed(&["c", "d"], vec![4.0, 4.0, 3.0, 3.0]);
    let (both, ..) = append(&train, test, "test").unwrap();
    for row in 0..4 {
        assert_eq!(cells(&both, row), [row as f64 + 1.0; 2]);
    }
}

#[test]
fn a_join_checks_a_single_named_source() {
    let train = bare(&["a"]).check().unwrap();
    let mut test = bare(&["b"]);
    test.sources[0].name = "mir".into();
    let error = append(&train, test.clone(), "test").unwrap_err();
    assert_eq!(
        error,
        "`test`: The sources [\"mir\"] do not match [\"nir\"]"
    );
    // Nobody named this source.
    test.sources[0].name = "spectra".into();
    let (both, ..) = append(&train, test.clone(), "test").unwrap();
    assert_eq!(*both.sources[0].name, *"nir");
    test.sources[0] = table("nir", vec![1.0, 2.0, 3.0], 3);
    assert!(append(&train, test, "test").is_err());
}

#[test]
fn score_rows_can_give_measured_targets_as_text() {
    let row = |name: &str, y: Column| {
        let mut data = bare(&[name]);
        data.target = named(&["y"], vec![y], NamesFrom::Nobody);
        data
    };
    let data = row("train", number(1.25)).check().unwrap();
    let held = row("held", texts(&[" 2.75 "]));
    let (data, ..) = append(&data, held, "score").unwrap();
    let y = &data.target.as_ref().unwrap().columns[0];
    assert_eq!(*y, Column::of_numbers(vec![1.25, 2.75]));
    let word = append(&data, row("other", texts(&["wheat"])), "score");
    assert_eq!(
        word.unwrap_err(),
        "`score`: its target differs from that of the dataset"
    );
}

#[test]
fn the_rows_of_a_classification_have_labels_of_classes() {
    let row = |name: &str, y: Column, task: Option<Task>| {
        let mut data = bare(&[name]);
        data.target = named(&["y"], vec![y], NamesFrom::Nobody);
        data.task = task;
        data
    };
    let classes = |cells: &[f64]| Column::Numbers(cells.to_vec().into(), true);
    let task = Some(Task::Classification);
    let data = row("train", classes(&[1.0]), task).check().unwrap();
    let (both, ..) = append(&data, row("held", number(2.0), None), "score").unwrap();
    let y = &both.target.as_ref().unwrap().columns[0];
    assert_eq!(*y, classes(&[1.0, 2.0]));
    assert!(append(&data, row("held", texts(&["2"]), None), "score").is_err());
}

#[test]
fn new_rows_take_the_bands_and_the_columns_of_the_dataset() {
    let mut data = cohort(&["a", "b"], [1000.0, 1100.0], vec![1.0, 2.0, 3.0, 4.0]);
    data.target = named(
        &["y"],
        vec![Column::of_numbers(vec![1.0, 2.0])],
        NamesFrom::Nobody,
    );
    data.metadata.insert("site".into(), texts(&["x", "y"]));
    let data = data.check().unwrap();
    let mut more = cohort(&["s0"], [1100.0, 1000.0], vec![6.0, 5.0]);
    more.target = named(&["y"], vec![number(3.0)], NamesFrom::Nobody);
    more.rows.groups = Some(texts(&["g"]));
    more.metadata.insert("lot".into(), number(7.0));
    more.rows.unnamed = Unnamed::All;
    let (found, added, _) = append(&data, more.clone(), "score").unwrap();
    assert_eq!(names(&found), ["a", "b", "score:s0"]);
    assert!(added.moved.is_empty());
    assert_eq!(cells(&found, 2), [5.0, 6.0]);
    let y = &found.target.as_ref().unwrap().columns[0];
    assert_eq!(*y, Column::of_numbers(vec![1.0, 2.0, 3.0]));
    let groups = texts(&["sample a", "sample b", "g"]);
    assert_eq!(found.rows.groups, Some(groups));
    assert_eq!(found.metadata["site"], texts(&["x", "y", ""]));
    let lots = Column::of_numbers(vec![f64::NAN, f64::NAN, 7.0]);
    assert_eq!(found.metadata["lot"], lots);
    assert_eq!(found.rows.unnamed, Unnamed::Some([2].into()));
    assert_eq!(found.rows.origin(2), "score:s0");
    // A user who writes `s0` names a sample, whatever this name looks like.
    more.rows.unnamed = Unnamed::None;
    let (own, ..) = append(&found, more.clone(), "score").unwrap();
    assert_eq!(names(&own)[3], "s0");
    let error = append(&own, more.clone(), "score").unwrap_err();
    assert_eq!(error, "`score`: the row `s0` is also in the dataset");
    more.rows.names = sample_names(["a"]).unwrap();
    let error = append(&found, more, "winner").unwrap_err();
    assert_eq!(error, "`winner`: the row `a` is also in the dataset");
}

#[test]
fn a_declared_name_stays_and_a_number_makes_room_for_it() {
    // User names that look like row numbers are still names.
    for first in ["s0", "lot0"] {
        let data = bare(&[first, "b", "c"]).check().unwrap();
        let error = append(&data, bare(&[first, "b"]), "score").unwrap_err();
        let expected = format!("`score`: the row `{first}` is also in the dataset");
        assert_eq!(error, expected);
    }
    let mut unnamed = bare(&["s0", "s1", "s2"]);
    unnamed.rows.unnamed = Unnamed::All;
    unnamed.rows.units = Some(codes(&["u", "u", "u"]));
    unnamed.rows.repetitions = Some(codes(&["s0", "s1", "s2"]));
    let own = unnamed.clone().check().unwrap();

    let (data, added, _) = append(&own, bare(&["s1", "a"]), "score").unwrap();
    assert_eq!(added.rows, 3..5);
    let moved = added.moved.iter().collect::<Vec<_>>();
    assert_eq!(moved, [(&"s1".to_owned(), &"dataset:s1".to_owned())]);
    let every = ["s0", "dataset:s1", "s2", "s1", "a"];
    assert_eq!(names(&data), every);
    let origins = (0..5).map(|row| data.rows.origin(row));
    assert!(origins.eq(every));
    assert_eq!(data.rows.unnamed, Unnamed::Some([0, 1, 2].into()));
    let repetitions = data.rows.repetitions.as_ref().unwrap();
    assert_eq!(repetitions.text(1), Some("dataset:s1"));
    assert_eq!(repetitions.text(3), Some("sample s1"));

    // The new rows make room too.
    let data = bare(&["score:s1", "b"]).check().unwrap();
    let (data, added, _) = append(&data, unnamed, "score").unwrap();
    let new = ["score:score:s0", "score:score:s1", "score:score:s2"];
    assert_eq!(names(&data)[added.rows], new);
    assert!(added.moved.is_empty());

    // Beside declared names, a number that both have is refused.
    let mut chosen = bare(&["s1"]);
    chosen.rows.unnamed = Unnamed::Some([0].into());
    let error = append(&own, chosen, "score").unwrap_err();
    assert_eq!(error, "`score`: the row `s1` is also in the dataset");
}

/// Nobody joins two rows of two datasets because both have the number 0.
#[test]
fn a_sample_known_by_its_number_follows_its_row() {
    let numbered = |ids: &[&str]| {
        let mut data = bare(ids);
        data.rows.unnamed = Unnamed::All;
        data
    };
    let data = numbered(&["s0", "s1"]).check().unwrap();
    let mut more = numbered(&["s0", "s1", "s2"]);
    more.rows.origins = Some(codes(&["s0", "leaf", "leaf"]));
    let (both, ..) = append(&data, more, "score").unwrap();
    let origins = (0..5).map(|row| both.rows.origin(row));
    let expected = ["s0", "s1", "score:s0", "leaf", "leaf"];
    assert_eq!(origins.collect::<Vec<_>>(), expected);
}

/// The series and the columns of texts follow those of the dataset.
#[test]
fn series_and_tables_are_joined() {
    let series = |id: &str, points: Vec<f64>| {
        let count = points.len();
        let times = (0..count).map(|time| time as f64);
        let values = Values::Series(Series {
            points: Matrix::new(points, count).unwrap().into(),
            offsets: [0, count as u64].into(),
            times: Some(times.collect::<Vec<_>>().into()),
        });
        let axes = [Axis::new("time", 0), Axis::new("variable", 1)];
        let mut data = bare(&[id]);
        let lots = Values::Table([texts(&[id])].into());
        data.sources = vec![
            Source::new("series", Representation::Series, values, axes),
            Source::new(
                "lots",
                Representation::MixedTable,
                lots,
                [Axis::new("column", 1)],
            ),
        ];
        data
    };
    let data = series("a", vec![1.0, 2.0]).check().unwrap();
    let (both, ..) = append(&data, series("b", vec![3.0, 4.0, 5.0]), "test").unwrap();
    let Values::Series(joined) = &both.sources[0].values else {
        panic!("series")
    };
    assert_eq!(*joined.offsets, [0, 2, 5]);
    assert_eq!(joined.observations(1), 2..5);
    assert_eq!(joined.points.line(2), [3.0]);
    assert_eq!(joined.times.as_ref().unwrap()[2..], [0.0, 1.0, 2.0]);
    let Values::Table(columns) = &both.sources[1].values else {
        panic!("table")
    };
    assert_eq!(columns[0], texts(&["a", "b"]));
}
