// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use serde_json::json;

use super::super::testing::table;
use super::*;

/// Two spectra of two bands.
fn spectra(places: Column) -> Source {
    let axis = Axis {
        unit: Some("nm".into()),
        places: Some(places),
        ..Axis::new("wavelength", 2)
    };
    let values = Matrix::new(vec![1.0, 2.0, 3.0, 4.0], 2).unwrap();
    let values = Values::Numbers(values.into());
    Source::new("nir", Representation::Signal, values, [axis])
}

fn read(written: Value) -> SourceSchema {
    serde_json::from_value(written).unwrap()
}

#[test]
fn a_schema_is_written_and_read_again() {
    let whole = Column::Numbers(vec![1000.0, 1100.0].into(), true);
    let schema = spectra(whole).schema();
    let written = serde_json::to_value(&schema).unwrap();
    let expected = json!({
        "name": "nir", "representation_id": "signal_1d", "axes": ["sample", "wavelength"],
        "shape": [null, 2], "dtype": "float64", "feature_names": null, "counted": false,
        "axis_units": {"wavelength": "nm"}, "axis_coordinates": {"wavelength": [1000, 1100]},
    });
    assert_eq!(written, expected);
    let again = read(written);
    assert!(again.accepts(&schema) && schema.accepts(&again));
    assert_eq!(serde_json::to_value(&again).unwrap(), expected);
}

#[test]
fn a_host_can_leave_out_what_it_does_not_know() {
    let schema = read(json!({
        "name": "x", "shape": [3, 2], "axes": ["sample", "feature"], "unread": true,
        "axis_units": {"feature": null}, "axis_coordinates": null,
    }));
    assert!(schema.accepts(&table("x", vec![0.0; 4], 2).schema()));
    assert_eq!(schema.columns(), Some(2));
    let refused = json!({"name": "x", "shape": [3, 1], "axes": ["sample", "feature"], "axis_coordinates": {"feature": [true]}});
    let refused = serde_json::from_value::<SourceSchema>(refused).unwrap_err();
    assert!(refused.to_string().contains("cannot mix"), "{refused}");
}

#[test]
fn new_sources_have_the_form_of_the_training() {
    let nm = |places: [f64; 2]| spectra(Column::of_numbers(places.to_vec()));
    let saved = [nm([1000.0, 1100.0]).schema()];
    let same = spectra(Column::Numbers(vec![1000.0, 1100.0].into(), true));
    compatible_schemas(&[same.schema()], &saved).unwrap();
    let refused = |source: &Source| compatible_schemas(&[source.schema()], &saved).unwrap_err();
    let differs = "Source nir schema differs (shape, dtype, axes, units, coordinates or columns)";
    assert_eq!(refused(&nm([1000.0, 1101.0])), differs);
    let mut other = nm([1000.0, 1100.0]);
    other.features = Some(["a", "b"].map(Name::from).into());
    assert_eq!(refused(&other), differs);
    assert_eq!(refused(&table("nir", vec![1.0; 4], 2)), differs);
    other.name = "mir".into();
    assert_eq!(refused(&other), "Source schema names differ");
    assert_eq!(
        compatible_schemas(&[], &saved).unwrap_err(),
        "Source schema names differ"
    );
    // A model that read words also reads numbers, and not the other way.
    let numbers = table("x", vec![1.0; 2], 1).schema();
    let words = SourceSchema {
        words: true,
        ..numbers.clone()
    };
    assert!(words.accepts(&numbers) && !numbers.accepts(&words));
}

#[test]
fn a_label_that_one_side_lacks_is_not_compared() {
    let trained = spectra(Column::of_numbers(vec![1000.0, 1100.0])).schema();
    trained.check_labels(&trained).unwrap();
    trained.check_labels(&trained.without_labels()).unwrap();
    trained.without_labels().check_labels(&trained).unwrap();
    let moved = spectra(Column::of_numbers(vec![1000.0, 1200.0])).schema();
    assert_eq!(
        trained.check_labels(&moved).unwrap_err(),
        "the coordinates of the source `nir` differ from those of the training"
    );
    let mut axes = trained.axes.to_vec();
    axes[0].unit = Some("cm-1".into());
    let other = SourceSchema {
        axes: axes.into(),
        ..trained.clone()
    };
    let refused = trained.check_labels(&other).unwrap_err();
    assert!(refused.starts_with("the units of"), "{refused}");
}

#[test]
fn a_schema_gives_sources() {
    let schema = spectra(Column::of_numbers(vec![1000.0, 1100.0])).schema();
    let numbers = Matrix::new(vec![5.0, 6.0], 1).unwrap();
    let source = schema.source(numbers.clone()).unwrap();
    assert!(schema.accepts(&source.schema()));
    assert_eq!(source.matrix(&[0]).unwrap(), numbers);
    assert!(schema
        .source(Matrix::new(vec![1.0; 3], 1).unwrap())
        .is_err());
    let zeros = schema.zeros(3).unwrap();
    assert_eq!((zeros.rows(), zeros.len()), (3, 1));
    assert_eq!(zeros.matrix(&[0, 1, 2]).unwrap(), [[0.0; 2]; 3]);
    let words = SourceSchema {
        words: true,
        ..schema
    };
    assert!(words.zeros(3).is_none());
}
