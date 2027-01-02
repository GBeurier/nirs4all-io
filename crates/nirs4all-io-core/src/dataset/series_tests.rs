// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::super::testing::rows;
use super::super::{matrix_of, CheckedDataset};
use super::*;

/// The line 0 has two observations, and the line 1 has one.
fn kinetics(places: Vec<u32>, points: [f64; 3]) -> Source {
    let series = Series {
        points: Matrix::new(points.to_vec(), 3).unwrap().into(),
        offsets: [0, 2, 3].into(),
        times: Some(vec![0.0, 2.0, 0.0].into()),
    };
    let time = Axis {
        unit: Some("s".into()),
        ..Axis::new("time", 0)
    };
    let axes = [time, Axis::new("variable", 1)];
    let values = Values::Series(series);
    Source {
        places: Places::of(places),
        features: Some([Name::from("co2")].into()),
        ..Source::new("kinetics", Representation::Series, values, axes)
    }
}

/// The samples `a`, `b` and `c`, where `b` has no series.
fn dataset(source: Source) -> CheckedDataset {
    let mut data = rows(&["a", "b", "c"], &["train"; 3]);
    data.sources = vec![source];
    data.check().unwrap()
}

const NONE: u32 = dag_ml_data_core::NONE;

#[test]
fn a_table_takes_the_place_of_the_series_and_keeps_the_absent_samples() {
    let data = dataset(kinetics(vec![1, NONE, 0], [5.0, 6.0, 1.0]));
    let source = &data.sources[0];
    assert!(source.is_series());
    let series = source.series().unwrap();
    assert_eq!(series.values, [[1.0], [5.0], [6.0]]);
    assert_eq!(series.channels, [Name::from("co2")]);
    assert_eq!(series.offsets, [0, 1, 1, 3]);
    assert_eq!(series.present, [true, false, true]);
    assert_eq!(&series.times.unwrap()[..], [0.0, 0.0, 2.0]);
    assert_eq!(series.unit.as_deref(), Some("s"));
    let refused = source.matrix(&[0]).unwrap_err();
    assert_eq!(refused, "the source \"kinetics\" has series of different lengths; name the source to read with `source_id`, or use a multimodal pipeline");

    let means = Matrix::new(vec![1.0, 0.0, 5.5], 3).unwrap();
    let table = source.as_table(vec!["co2:mean".into()], means).unwrap();
    let data = data.with_source(0, table).unwrap();
    let source = &data.sources[0];
    assert!(!source.is_series());
    let error = source.incomplete(&data.rows.names).unwrap();
    assert!(error.contains("has no row for 1 sample(s): b"), "{error}");
    let joined = matrix_of(&[source], true, &[0, 1, 2]).unwrap();
    assert_eq!(joined, [[1.0, 1.0], [0.0, 0.0], [5.5, 1.0]]);
}

#[test]
fn the_observations_that_no_row_has_are_left_out() {
    // The first line has an observation without a value.
    let source = kinetics(vec![1, NONE, NONE], [f64::NAN, 6.0, 1.0]);
    let series = source.series().unwrap();
    assert_eq!(series.values, [[1.0]]);
    assert_eq!(series.offsets, [0, 1, 1, 1]);
    assert_eq!(&series.times.unwrap()[..], [0.0]);
    let none = kinetics(vec![NONE], [1.0; 3]).series().unwrap();
    assert_eq!((none.values.len(), none.offsets), (0, vec![0, 0]));
    let error = kinetics(vec![1, NONE, 0], [f64::NAN, 6.0, 1.0]).series();
    let error = error.unwrap_err();
    assert!(error.contains("without a value"), "{error}");
}

#[test]
fn series_that_follow_each_other_are_shared() {
    let mut source = kinetics(vec![0, 1], [5.0, 6.0, 1.0]);
    source.features = None;
    let Values::Series(own) = &source.values else {
        panic!("a series");
    };
    let series = source.series().unwrap();
    assert!(std::ptr::eq(
        series.values.values(),
        own.points.blocks()[0].values()
    ));
    assert_eq!(series.channels, [Name::from("channel0")]);
}
