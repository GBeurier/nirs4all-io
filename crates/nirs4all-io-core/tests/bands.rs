//! New rows take the bands of a training: by coordinate, by name, or by position. Every cell of a
//! column holds the number of its band in `NM`, so the values show which columns were read.
use nirs4all_io_core::bands::{take_training_bands, training_columns};
use nirs4all_io_core::public_dataset::{normalize_dataset, public_source_schema};
use serde_json::{json, Value};

const NM: [&str; 5] = ["1000", "1100", "1200", "1300", "1400"];

/// A normalized record with one table of numbers whose columns are `bands`.
fn record(bands: &[usize], features: Value) -> Value {
    let mut source = json!({
        "name": "nir", "sample_ids": ["a", "b"], "representation_id": "tabular_numeric",
        "axes": ["sample", "feature"], "feature_names": null, "axis_units": {},
        "axis_coordinates": {},
        "array": {"dtype": "int64", "shape": [2, bands.len()], "values": [bands, bands]},
    });
    for (key, value) in features.as_object().unwrap() {
        source[key] = value.clone();
    }
    normalize_dataset(&json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ["a", "b"],
        "fold_ids": [null, null],
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "bands",
            "sample_ids": ["a", "b"], "sources": [source], "y": null, "groups": null,
            "partitions": {"dtype": "<U7", "shape": [2], "values": ["predict", "predict"]},
        },
    }))
    .unwrap()
}

fn named(names: &[&str], bands: &[usize]) -> Value {
    let names = bands.iter().map(|band| names[*band]).collect::<Vec<_>>();
    record(bands, json!({"feature_names": names}))
}

fn at(coordinates: &[f64], unit: Value, bands: &[usize]) -> Value {
    let coordinates = bands.iter().map(|b| coordinates[*b]).collect::<Vec<_>>();
    record(
        bands,
        json!({"axis_coordinates": {"feature": coordinates}, "axis_units": {"feature": unit}}),
    )
}

/// The first row of `new` with the bands of `trained`, and the warnings.
fn read(new: &Value, trained: &Value) -> Result<(Value, Vec<String>), String> {
    let schema = public_source_schema(trained, "nir").unwrap();
    let mut new = new.clone();
    let warnings = take_training_bands(&mut new["dataset"]["sources"][0], &schema)?;
    let new = normalize_dataset(&new).unwrap();
    if !schema["feature_names"].is_null() || schema["axis_coordinates"]["feature"].is_array() {
        assert_eq!(public_source_schema(&new, "nir").unwrap(), schema);
    }
    let row = new["dataset"]["sources"][0]["array"]["values"][0].clone();
    Ok((row, warnings))
}

const ALL: [usize; 5] = [0, 1, 2, 3, 4];
const TURNED: [usize; 5] = [4, 3, 2, 1, 0];
const SHUFFLED: [usize; 5] = [2, 0, 4, 1, 3];

#[test]
fn columns_are_found_by_name_or_coordinate() {
    let axis = [1000.0, 1100.0, 1200.0, 1300.0, 1400.0];
    let decimals = ["1000.0", "1100.0", "1200.0", "1300.0", "1400.0"];
    let letters = ["a", "b", "c", "d", "e"];
    let trained = [
        named(&NM, &ALL),
        at(&axis, json!("nm"), &ALL),
        at(&axis, Value::Null, &ALL),
    ];
    for trained in &trained {
        for order in [ALL, TURNED, SHUFFLED] {
            for new in [
                named(&NM, &order),
                named(&decimals, &order),
                at(&axis, json!("nm"), &order),
                at(&axis, Value::Null, &order),
            ] {
                assert_eq!(read(&new, trained).unwrap(), (json!(ALL), vec![]));
            }
        }
    }
    let new = named(&letters, &SHUFFLED);
    let found = read(&new, &named(&letters, &ALL)).unwrap();
    assert_eq!(found, (json!(ALL), vec![]));
    // `X1000` is what R writes for a column named 1000.
    let prefixed = ["X1000", "X1100", "X1200", "X1300", "X1400"];
    for order in [ALL, TURNED, SHUFFLED] {
        for (new, trained) in [(&NM, &prefixed), (&prefixed, &NM)] {
            let found = read(&named(new, &order), &named(trained, &ALL)).unwrap();
            assert_eq!(found, (json!(ALL), vec![]));
        }
        // The names of the new rows are the coordinates of the training, which has other names.
        let coordinates = json!({"feature": axis});
        let trained = json!({"feature_names": letters, "axis_coordinates": coordinates});
        let found = read(&named(&NM, &order), &record(&ALL, trained)).unwrap();
        assert_eq!(found, (json!(ALL), vec![]));
    }
}

#[test]
fn additional_bands_are_left_out_with_a_warning() {
    let (row, warnings) = read(&named(&NM, &TURNED), &named(&NM, &[0, 2, 4])).unwrap();
    assert_eq!(row, json!([0, 2, 4]));
    assert_eq!(
        warnings,
        ["2 column(s) of the source `nir` are left out, because the training data does not have them: 1300, 1100"]
    );
}

#[test]
fn a_missing_or_other_band_is_refused_by_name() {
    let refused = |new: &Value, trained: &Value, text: &str| {
        let error = read(new, trained).unwrap_err();
        assert!(error.contains(text), "{error}");
    };
    let trained = named(&NM, &ALL);
    refused(
        &named(&NM, &[0, 1, 3, 4]),
        &trained,
        "the source `nir` lacks 1 band(s) of the training data: 1200; the nearest band to 1200 is 1100",
    );
    refused(
        &named(&NM, &[0, 3]),
        &trained,
        "lacks 3 band(s) of the training data: 1100, 1200, 1400;",
    );
    let other = ["1000", "1100", "1250", "1300", "1400"];
    let text = "lacks 1 band(s) of the training data: 1200; the nearest band to 1200 is 1250";
    refused(&named(&other, &ALL), &trained, text);
    // Also with another number of columns, and half a step away for each band.
    refused(&named(&other, &ALL), &named(&NM, &[0, 1, 2, 4]), text);
    let half = ["1050", "1150", "1250", "1350", "1450"];
    refused(&named(&half, &ALL), &trained, "lacks 5 band(s)");
    // Each side holds a band of its own: 1200 has another place, and is not missing.
    let own = named(&NM, &[0, 2, 3, 4]);
    refused(
        &own,
        &named(&NM, &[0, 1, 2, 4]),
        "1 band(s) of the training data: 1100;",
    );
    let tabular = named(&["protein", "fat"], &[0, 1]);
    let ash = named(&["protein", "ash"], &[0, 1]);
    refused(&ash, &tabular, "lacks 1 band(s) of the training data: fat.");
    let counted = named(&["f0", "f1", "f2"], &[0, 1, 2]);
    let other = named(&["g0", "f1", "f2"], &[0, 1, 2]);
    refused(
        &other,
        &counted,
        "lacks 1 band(s) of the training data: f0.",
    );
}

#[test]
fn units_must_agree() {
    let axis = [1000.0, 1100.0];
    let trained = at(&axis, json!("nm"), &[0, 1]);
    let error = read(&at(&axis, json!("cm-1"), &[0, 1]), &trained).unwrap_err();
    assert!(
        error.contains("are in cm-1, and those of the training data in nm"),
        "{error}"
    );
}

#[test]
fn other_names_for_the_same_bands_are_read_by_position_with_a_warning() {
    let fine = ["3999.64", "3997.71", "3995.78", "3993.85", "3991.93"];
    let counts = |from: usize| {
        (from..from + 5)
            .map(|i| format!("V{i}"))
            .collect::<Vec<_>>()
    };
    let [zero, one] = [counts(0), counts(1)];
    let zero = zero.iter().map(String::as_str).collect::<Vec<_>>();
    let one = one.iter().map(String::as_str).collect::<Vec<_>>();
    let words = ["a", "b", "c", "d", "e"];
    for (trained, new) in [
        (&fine[..], &["4000", "3998", "3996", "3994", "3992"][..]),
        (&fine, &["3999", "3997", "3995", "3993", "3991"]),
        (&NM, &words),
        (&NM, &["1", "2", "3", "4", "5"]),
        (&zero, &one),
    ] {
        let (row, warnings) = read(&named(new, &ALL), &named(trained, &ALL)).unwrap();
        assert_eq!(row, json!(ALL));
        let text = format!(
            "for example `{}` and `{}`: columns are read by position",
            new[0], trained[0]
        );
        assert!(
            warnings.len() == 1 && warnings[0].contains(&text),
            "{warnings:?}"
        );
    }
}

#[test]
fn columns_without_a_label_are_read_by_position() {
    let bare = |bands: &[usize]| record(bands, json!({}));
    let (row, warnings) = read(&bare(&ALL), &named(&NM, &ALL)).unwrap();
    assert_eq!(row, json!(ALL));
    assert!(
        warnings[0].starts_with("cannot check the bands of `nir`"),
        "{warnings:?}"
    );
    // The training has no names: the order of the new columns cannot be checked.
    let axis = [1000.0, 1100.0, 1200.0, 1300.0, 1400.0];
    for new in [named(&NM, &TURNED), at(&axis, json!("nm"), &TURNED)] {
        let (row, warnings) = read(&new, &bare(&ALL)).unwrap();
        assert_eq!(row, json!(TURNED));
        assert!(
            warnings[0].contains("the columns of the training data have no names"),
            "{warnings:?}"
        );
    }
    for new in [bare(&ALL), named(&["x0", "x1", "x2", "x3", "x4"], &ALL)] {
        assert_eq!(read(&new, &bare(&ALL)).unwrap(), (json!(ALL), vec![]));
    }
    // Names that count the columns leave the coordinates of the new rows.
    let schema = |record: &Value| public_source_schema(record, "nir").unwrap();
    let mut new = at(&[1000.0, 1100.0], json!("nm"), &[0, 1])["dataset"]["sources"][0].take();
    let before = new.clone();
    let counted = schema(&named(&["f0", "f1"], &[0, 1]));
    assert_eq!(take_training_bands(&mut new, &counted).unwrap().len(), 1);
    assert_eq!(new, before);
    // Another number of columns stays, for the reader to refuse.
    let trained = schema(&named(&NM, &ALL));
    let columns = training_columns(&schema(&bare(&[0, 1])), &trained).unwrap();
    assert_eq!(columns, (vec![0, 1], vec![]));
    let mut short = bare(&[0, 1])["dataset"]["sources"][0].take();
    let before = short.clone();
    take_training_bands(&mut short, &trained).unwrap();
    assert_eq!(short, before);
}

/// A spectrum with its wavelengths, and the bands of a picture.
#[test]
fn other_forms_of_a_source_have_bands_too() {
    let spectrum = |order: &[usize]| {
        let coordinates = order.iter().map(|b| 1000 + 100 * b).collect::<Vec<_>>();
        record(
            order,
            json!({"representation_id": "signal_1d", "axes": ["sample", "wavelength"],
                "axis_units": {"wavelength": "nm"}, "axis_coordinates": {"wavelength": coordinates}}),
        )
    };
    for trained in [spectrum(&ALL), named(&NM, &ALL)] {
        for new in [spectrum(&TURNED), named(&NM, &SHUFFLED)] {
            assert_eq!(read(&new, &trained).unwrap(), (json!(ALL), vec![]));
        }
    }
    let image = |order: &[usize]| {
        let sample = json!([[order, order]]);
        record(
            order,
            json!({"representation_id": "multispectral_image",
                "axes": ["sample", "height", "width", "band"],
                "axis_coordinates": {"band": order},
                "array": {"dtype": "int64", "shape": [2, 1, 2, order.len()], "values": [sample, sample]}}),
        )
    };
    let (sample, warnings) = read(&image(&SHUFFLED), &image(&[0, 1, 3])).unwrap();
    assert_eq!(sample, json!([[[0, 1, 3], [0, 1, 3]]]));
    assert_eq!(warnings.len(), 1);
}
