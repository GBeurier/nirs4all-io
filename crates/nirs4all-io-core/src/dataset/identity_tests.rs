// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::sync::Arc;

use dag_ml_data_core::{Matrix, NONE};

use super::super::testing::{codes, rows, table, target};
use super::*;

const NAN: f64 = f64::NAN;

fn hex(digest: Digest) -> String {
    digest.map(|byte| format!("{byte:02x}")).concat()
}

/// The example that every language has.
fn demo() -> Dataset {
    let mut data = rows(&["a", "b"], &["train", "test"]);
    data.name = "demo".into();
    let axis = Axis {
        unit: Some("nm".into()),
        places: Some(Column::of_numbers(vec![1000.0, 1002.0])),
        ..Axis::new("wavelength", 2)
    };
    let cells = Matrix::new(vec![1.0, -0.0, NAN, 2.5], 2).unwrap();
    let values = Values::Numbers(cells.into());
    data.sources = vec![Source::new("nir", Representation::Signal, values, [axis])];
    data.target = Some(Target {
        columns: vec![Column::of_numbers(vec![0.5, NAN])],
        names: vec!["y".into()],
        names_from: NamesFrom::User,
    });
    let site = [Cell::Text("x".into()), Cell::Number(2.0, true)];
    let site = Column::Mixed(Arc::new(site));
    data.metadata.insert("site".into(), site);
    data
}

#[test]
fn the_example_has_the_digests_of_the_other_languages() {
    let data = demo().check().unwrap();
    let Values::Numbers(parts) = &data.sources[0].values else {
        panic!("the source has numbers");
    };
    let block = block_digest(2, 2, |hash| hash.numbers(parts.blocks()[0].values()));
    let digests = [
        block,
        data.source_digest(0),
        data.numbers_identity(),
        data.identity(),
    ];
    assert_eq!(
        digests.map(hex),
        [
            "085c74d85dbf4d97131af080b86fd1fd7d3a31f7d99d1e8d4a9988dfb9389c3d",
            "4c8457b38a14adb62180dba518b2cb954058e52db6dc9f7aa1ca5d36730a5516",
            "d5ac2a74ecf7de838275ac6f53af767d4afd7bc12efd9dd233847ecb36869fd7",
            "a5af796615063909c7b57bc730c0458f5abc039bca9c94aaa443ea97370725ba",
        ]
    );
}

#[test]
fn numbers_in_any_layout_have_one_identity() {
    let whole = table("x", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2);
    // The same rows in two blocks, in another order, with a line that no row has.
    let first = Matrix::new(vec![9.0, 9.0, 5.0, 6.0], 2).unwrap();
    let last = Matrix::new(vec![1.0, 2.0, 3.0, 4.0], 2).unwrap();
    let mut parts = whole.clone();
    parts.values = Values::Numbers(Parts::new([first, last]));
    parts.places = Places::of(vec![2, 3, 1]);
    assert_eq!(whole.digest(), parts.digest());

    // An absent row is zero, and it is not a row of zeros.
    let mut absent = whole.clone();
    absent.places = Places::of(vec![0, NONE, 2]);
    let mut other = table("x", vec![1.0, 2.0, 7.0, 7.0, 5.0, 6.0], 2);
    other.places = absent.places.clone();
    let zeros = table("x", vec![1.0, 2.0, 0.0, 0.0, 5.0, 6.0], 2);
    assert_eq!(absent.digest(), other.digest());
    assert_ne!(absent.digest(), zeros.digest());
}

#[test]
fn series_in_any_layout_have_one_identity() {
    let series = |points: Vec<f64>, offsets: &[u64], times: Vec<f64>, places| {
        let points = Matrix::new(points, times.len()).unwrap();
        let values = Values::Series(Series {
            points: points.into(),
            offsets: offsets.into(),
            times: Some(times.into()),
        });
        let axes = [Axis::new("time", 0), Axis::new("variable", 1)];
        let mut source = Source::new("s", Representation::Series, values, axes);
        source.places = places;
        source.digest()
    };
    let one = series(
        vec![1.0, 2.0, 3.0],
        &[0, 2, 3],
        vec![0.0, 1.0, 0.0],
        Places::Same,
    );
    let other = series(
        vec![3.0, 8.0, 1.0, 2.0],
        &[0, 1, 2, 4],
        vec![0.0, 5.0, 0.0, 1.0],
        Places::of(vec![2, 0]),
    );
    assert_eq!(one, other);
    let absent = series(vec![1.0], &[0, 1, 1], vec![0.0], Places::of(vec![0, NONE]));
    let empty = series(vec![1.0], &[0, 1, 1], vec![0.0], Places::Same);
    assert_ne!(absent, empty);
}

#[test]
fn a_column_has_the_digest_of_its_cells() {
    let text = |text: &str| Cell::Text(text.into());
    let mixed = |cells: Vec<Cell>| Column::Mixed(cells.into()).digest();
    let numbers = Column::of_numbers(vec![1.0, NAN]);
    let whole = Column::Numbers(vec![1.0, NAN].into(), true);
    assert_eq!(numbers.digest(), whole.digest());
    let cells = vec![Cell::Number(1.0, true), Cell::None];
    assert_eq!(numbers.digest(), mixed(cells));
    let bools = Column::of_bools([Some(true), None]);
    assert_eq!(bools.digest(), mixed(vec![Cell::Bool(true), Cell::None]));
    assert_ne!(bools.digest(), numbers.digest());

    // Words that no row has, and their order, say nothing.
    let texts = Codes::new(["c", "b", "a"], [2, NONE, 1, 2]).unwrap();
    assert_eq!(
        Column::Text(texts).digest(),
        Column::Text(codes(&["a", "", "b", "a"])).digest()
    );
    let cells = vec![text("a"), Cell::None, text("b"), text("a")];
    let texts = codes(&["a", "", "b", "a"]);
    assert_eq!(Column::Text(texts).digest(), mixed(cells));

    // Without a value, a column has no kind.
    let empty = Column::of_numbers(vec![NAN]).digest();
    assert_eq!(empty, Column::Text(codes(&[""])).digest());
    assert_eq!(empty, mixed(vec![Cell::None]));
}

#[test]
fn the_identity_changes_with_what_the_dataset_says() {
    let digest = |data: Dataset| data.check().unwrap().identity();
    let plain = digest(demo());
    let changes: [fn(&mut Dataset); 7] = [
        |data| data.name = "other".into(),
        |data| data.rows.partitions = codes(&["test", "test"]),
        |data| data.rows.folds = Some(codes(&["0", ""])),
        |data| data.rows.origins = Some(codes(&["a", "z"])),
        |data| data.rows.groups = Some(Column::Text(codes(&["g", "h"]))),
        |data| data.task = Some(Task::Regression),
        |data| data.sources[0].features = Some([Name::from("p"), Name::from("q")].into()),
    ];
    for (number, change) in changes.into_iter().enumerate() {
        let mut data = demo();
        change(&mut data);
        assert_ne!(digest(data), plain, "change {number}");
    }

    let notes: [fn(&mut Dataset); 5] = [
        |data| data.rows.unnamed = Unnamed::All,
        |data| data.sources[0].counted = true,
        |data| data.declared.groups = Some("site".into()),
        |data| data.rows.origins = Some(codes(&["a", "b"])),
        |data| data.rows.folds = Some(codes(&["", ""])),
    ];
    for (number, note) in notes.into_iter().enumerate() {
        let mut data = demo();
        note(&mut data);
        assert_eq!(digest(data), plain, "note {number}");
    }

    let columns = |names: [&str; 2]| {
        let mut data = demo();
        for name in names {
            let cells = Column::Text(codes(&["v", "w"]));
            data.metadata.insert(name.into(), cells);
        }
        digest(data)
    };
    assert_eq!(columns(["p", "q"]), columns(["q", "p"]));
}

#[test]
fn a_change_of_the_rows_keeps_the_digests_of_the_sources() {
    let mut data = rows(&["a", "b"], &["train", "train"]);
    data.sources.push(table("z", vec![5.0, 6.0], 1));
    data.target = target(vec![Column::of_numbers(vec![1.0, 2.0])]);
    let data = data.check().unwrap();
    let digests = [0, 1].map(|source| data.source_digest(source));
    let mut other = (*data).clone();
    other.rows.partitions = codes(&["train", "test"]);
    other.sources[1] = table("z", vec![5.0, 7.0], 1);
    let other = data.changed(other).unwrap();
    assert_eq!(other.0.digests[0].get(), Some(&digests[0]));
    assert_eq!(other.0.digests[1].get(), None);
    assert_ne!(other.numbers_identity(), data.numbers_identity());
}
