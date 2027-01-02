// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use dag_ml_data_core::frame::Column as Cells;
use serde_json::json;

use super::*;
use crate::dataset_item::given_arrays;

const NAN: f64 = f64::NAN;

/// Four rows of three bands and of two properties, in row order.
const NIR: [f64; 12] = [0.1, 0.2, 0.3, 1.1, 1.2, 1.3, 2.1, NAN, 2.3, 3.1, 3.2, -0.0];
const SOIL: [f64; 8] = [5.0, 50.0, 6.0, 60.0, 7.0, 70.0, 8.0, 80.0];

/// The same numbers with the first axis first.
fn by_column(cells: &[f64], width: usize) -> Vec<f64> {
    let columns = (0..width).map(|at| cells.iter().skip(at).step_by(width));
    columns.flatten().copied().collect()
}

fn array(name: &'static str, cells: &[f64], width: usize, order: Order) -> Array<'static> {
    let numbers = match order {
        Order::Row => cells.to_vec(),
        Order::Column => by_column(cells, width),
    };
    Array {
        name: name.into(),
        shape: vec![cells.len() / width, width],
        order,
        numbers: Some(numbers.into()),
    }
}

fn arrays(order: Order) -> Vec<Array<'static>> {
    vec![array("nir", &NIR, 3, order), array("soil", &SOIL, 2, order)]
}

fn texts(cells: &[&'static str]) -> Cells<'static> {
    let codes = Codes::of(cells.iter().map(|cell| (!cell.is_empty()).then_some(*cell)));
    let words = codes.words().iter().map(|word| word.to_string().into());
    Cells::Text {
        values: words.collect(),
        codes: codes.rows().to_vec().into(),
    }
}

fn numbers(cells: &[f64]) -> Cells<'static> {
    Cells::F64(cells.to_vec().into())
}

fn wholes(cells: &[f64]) -> Cells<'static> {
    Cells::Int(cells.to_vec().into())
}

/// A frame with one table of rows.
fn frame(
    record: Value,
    columns: Vec<(&'static str, Cells<'static>)>,
    arrays: Vec<Array<'static>>,
) -> Frame<'static> {
    let columns = columns.into_iter();
    let columns = columns.map(|(name, cells)| (Cow::from(name), cells));
    let table = Table {
        name: "rows".into(),
        rows: 4,
        notes: Cow::default(),
        columns: columns.collect(),
    };
    Frame {
        record: Cow::Owned(record),
        tables: vec![table],
        arrays,
        ..Frame::default()
    }
}

fn nir() -> Value {
    json!({"name": "nir", "unit": "nm", "headers": [1000, 1002.5, 1005], "signal": "absorbance"})
}

/// The rows of a field trial, as a host declares them in a frame.
fn trial(order: Order) -> Frame<'static> {
    let mut nir = nir();
    nir["values"] = json!({"array": 0});
    let soil = json!({"name": "soil", "values": {"array": 1}, "columns": ["pH", "clay"]});
    let record = json!({
        "rows": {
            "name": "trial", "groups": "plot", "task_type": "regression",
            "metadata": {"plot": null, "site": ["x", "x", "y", null], "depth": null},
            "folds": [[["a"], ["b"]]],
        },
        "sources": [nir, soil],
    });
    let columns = vec![
        ("row.name", texts(&["a", "b", "c", "d"])),
        ("row.partition", texts(&["train", "train", "train", "test"])),
        ("target.protein", numbers(&[1.5, 2.0, NAN, 3.5])),
        ("metadata.depth", wholes(&[10.0, 20.0, NAN, 40.0])),
        ("metadata.plot", texts(&["p1", "p2", "", "p3"])),
    ];
    frame(record, columns, arrays(order))
}

/// The same rows in JSON.
fn trial_in_json() -> Dataset {
    let soil = json!({"name": "soil", "columns": ["pH", "clay"]});
    let rows = json!({
        "name": "trial", "groups": "plot", "task_type": "regression",
        "sample_ids": ["a", "b", "c", "d"], "partitions": ["train", "train", "train", "test"],
        "targets": [[1.5, 2, null, 3.5]], "target_names": ["protein"],
        "metadata": {
            "plot": ["p1", "p2", null, "p3"], "site": ["x", "x", "y", null],
            "depth": [10, 20, null, 40],
        },
        "folds": [[["a"], ["b"]]],
        "sources": [nir(), soil],
    });
    let matrix = |cells: &[f64], width: usize| {
        let cell = |cell: &f64| (!cell.is_nan()).then_some(*cell);
        let rows = cells.chunks(width);
        let rows = rows.map(|row| row.iter().map(cell).collect());
        rows.collect()
    };
    let matrices = vec![matrix(&NIR, 3), matrix(&SOIL, 2)];
    let rows = given_arrays(rows.as_object().unwrap().clone(), matrices).unwrap();
    rows.build().unwrap().dataset
}

fn read(frame: Frame<'_>) -> Dataset {
    Dataset::from_frame(frame, Vec::new()).unwrap().dataset
}

fn refused(frame: Frame<'_>) -> String {
    Dataset::from_frame(frame, Vec::new()).unwrap_err()
}

#[test]
fn json_arrays_and_frames_in_both_orders_give_one_dataset() {
    let json = trial_in_json().check().unwrap();
    let row = read(trial(Order::Row)).check().unwrap();
    // R and Octave write their arrays in column order.
    let bytes = trial(Order::Column).write();
    let column = read(Frame::read(&bytes).unwrap()).check().unwrap();
    for (way, data) in [("row order", &row), ("column order", &column)] {
        assert_eq!(data.identity(), json.identity(), "{way}");
        assert_eq!(data.item(), json.item(), "{way}");
    }
    let order = row.metadata.keys().collect::<Vec<_>>();
    assert_eq!(order, ["plot", "site", "depth"]);
    assert_eq!(row.sources[0].signal, Some(SignalType::Absorbance));
    assert_eq!(row.listed_folds.len(), 1);
}

#[test]
fn the_numbers_of_a_host_are_read_where_they_are() {
    let lent = [Numbers::from(NIR.to_vec()), SOIL.to_vec().into()];
    let places = lent.clone().map(|cells| cells.as_ptr());
    let mut given = trial(Order::Row);
    given
        .arrays
        .iter_mut()
        .for_each(|array| array.numbers = None);
    let data = Dataset::from_frame(given.clone(), lent.map(Some).to_vec()).unwrap();
    let data = data.dataset.check().unwrap();
    for (source, place) in data.sources.iter().zip(places) {
        let read = source.matrix(&[0, 1, 2, 3]).unwrap();
        assert_eq!(read.values().as_ptr(), place);
    }
    assert_eq!(data.identity(), trial_in_json().check().unwrap().identity());

    let told = Dataset::from_frame(given.clone(), vec![None]).unwrap_err();
    assert_eq!(told, "the frame has 2 arrays, and 1 are lent");
    // A host can keep them: the rows have the shapes.
    let rows = GivenRows::from_frame(given, Vec::new()).unwrap();
    assert!(rows.sources.iter().all(|source| source.numbers.is_none()));
    assert_eq!(rows.sources[1].about.shape, (4, 2));
}

#[test]
fn an_answer_can_be_read_again() {
    let data = trial_in_json().check().unwrap();
    let bytes = data.frame().frame().write();
    let answer = Frame::read(&bytes).unwrap();
    assert_eq!(answer.record["kind"], "dataset");
    assert_eq!(answer.record["dataset"]["schema"], "nirs4all.dataset.v4");
    let names = answer.tables.iter().map(|table| &*table.name);
    assert!(names.eq(["rows", "fold.0.train", "fold.0.validation"]));
    let again = read(answer).check().unwrap();
    assert_eq!(again.item(), data.item());

    // The cells are not copied for the frame.
    let answer = data.frame();
    let answer = answer.frame();
    let Values::Numbers(soil) = &data.sources[1].values else {
        panic!("a table of numbers")
    };
    let written = answer.arrays[1].numbers.as_ref().unwrap();
    assert_eq!(written.as_ptr(), soil.blocks()[0].values().as_ptr());
}

#[test]
fn a_copy_has_the_cells_of_its_row() {
    let columns = vec![
        ("row.copy_of", wholes(&[NAN, NAN, NAN, 1.0])),
        ("row.group", wholes(&[7.0, 8.0, 8.0, 9.0])),
        ("target.", texts(&["u", "v", "u", "other"])),
        ("metadata.lot", texts(&["a", "b", "c", "other"])),
    ];
    let soil = || vec![array("soil", &SOIL, 2, Order::Row)];
    let data = read(frame(json!({}), columns, soil()));
    assert_eq!(data.rows.names[3].as_str(), "s1:copy0");
    assert_eq!(data.rows.copied(3), Some(1));
    let text = |column: &Column| column.cell(3).text().unwrap();
    let target = data.target.as_ref().unwrap();
    assert_eq!(text(&target.columns[0]), "v");
    assert_eq!(text(&data.metadata["lot"]), "b");
    assert_eq!(text(data.rows.groups.as_ref().unwrap()), "8");
    // Nobody named this target.
    assert_eq!(
        (&*target.names[0], target.names_from),
        ("y", NamesFrom::Nobody)
    );
    data.check().unwrap();

    for (cells, told) in [
        ([NAN, 0.0, NAN, 1.0], "Copies must follow the measured rows"),
        (
            [NAN, NAN, NAN, 9.0],
            "`row.copy_of` has the number of the row",
        ),
    ] {
        let columns = vec![("row.copy_of", wholes(&cells))];
        let refused = refused(frame(json!({}), columns, soil()));
        assert!(refused.starts_with(told), "{refused}");
    }
}

#[test]
fn the_labels_of_the_rows_are_columns() {
    let columns = vec![
        ("row.name", wholes(&[1.0, 2.0, 3.0, 4.0])),
        ("row.fold", texts(&["f0", "f0", "f1", "f1"])),
        ("row.origin", texts(&["A", "A", "B", "C"])),
        ("row.unit", texts(&["ua", "ua", "ub", "uc"])),
        ("row.repetition", wholes(&[1.0, 2.0, 1.0, 1.0])),
    ];
    let soil = array("soil", &SOIL, 2, Order::Row);
    let data = read(frame(Value::Null, columns, vec![soil]));
    let data = data.check().unwrap();
    let rows = &data.rows;
    assert_eq!((rows.names[3].as_str(), rows.origin(1)), ("4", "A"));
    let last = |codes: &Option<Codes>| codes.as_ref().unwrap().text(3).unwrap().to_owned();
    assert_eq!(last(&rows.folds), "f1");
    assert_eq!(last(&rows.units), "uc");
    assert_eq!(last(&rows.repetitions), "1");
    // Without `sources`, each array is one.
    assert_eq!(&*data.sources[0].name, "spectra");
}

#[test]
fn a_refusal_names_what_is_wrong() {
    let soil = || vec![array("soil", &SOIL, 2, Order::Row)];
    let record = json!({"sources": [{"name": "nir", "values": {"array": 1}}]});
    let cells = || numbers(&[0.0; 4]);
    let cube = Array {
        shape: vec![2, 2, 2],
        ..soil().remove(0)
    };
    let cut = Array {
        shape: vec![3, 2],
        ..soil().remove(0)
    };
    for (given, told) in [
        (frame(record, vec![], soil()), "a source needs its array"),
        (
            frame(json!({}), vec![("row.colour", cells())], soil()),
            "the rows have no column `row.colour`",
        ),
        (
            frame(json!({}), vec![("colour", cells())], soil()),
            "the rows have no column `colour`",
        ),
        (
            frame(
                json!({}),
                vec![("row.name", cells()), ("row.name", cells())],
                soil(),
            ),
            "the frame has two columns `row.name`",
        ),
        (
            frame(json!({}), vec![], arrays(Order::Column)),
            "the array `nir` is not in row order",
        ),
        (
            frame(json!({}), vec![], vec![cube]),
            "the matrix 0 has 3 axes: a table has rows and columns",
        ),
        (
            frame(json!({}), vec![], vec![cut]),
            "the array `soil` has not the numbers of its shape [3, 2]",
        ),
        (
            frame(json!({"rows": {"colour": "red"}}), vec![], soil()),
            "the declared rows: unknown field `colour`",
        ),
    ] {
        let refused = refused(given);
        assert!(refused.starts_with(told), "{refused}");
    }
}
