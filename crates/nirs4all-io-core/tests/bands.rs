//! New rows take the bands of a training: by coordinate, by name, or by position. Every cell of a
//! column holds the number of its band in `NM`, so the values show which columns were read.
use nirs4all_io_core::bands::{
    band_positions, bands_in, in_unit, partition_columns, take_training_bands, titles_unit,
    training_columns, unchecked_bands, undeclared_positions, FileBands,
};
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
    let warnings = take_training_bands(&mut new["dataset"]["sources"][0], &schema, false)?;
    let new = normalize_dataset(&new).unwrap();
    assert_eq!(public_source_schema(&new, "nir").unwrap(), schema);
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
fn the_numbers_of_the_training_are_read_in_its_unit() {
    let axis = [5000.0, 4000.0];
    let trained = at(&axis, json!("cm-1"), &[0, 1]);
    let new = at(&axis, json!("nm"), &[1, 0]);
    let schema = public_source_schema(&trained, "nir").unwrap();
    let given = public_source_schema(&new, "nir").unwrap();
    let (columns, warnings) = training_columns(&given, &schema).unwrap();
    assert_eq!(columns, [1, 0]);
    assert!(
        warnings[0].contains("they are read in cm-1, and not in nm"),
        "{warnings:?}"
    );
}

#[test]
fn other_names_for_the_same_bands_are_read_by_position_with_a_warning() {
    let fine = ["3999.64", "3997.71", "3995.78", "3993.85", "3991.93"];
    let words = ["a", "b", "c", "d", "e"];
    for (trained, new) in [
        (&fine[..], &["4000", "3998", "3996", "3994", "3992"][..]),
        (&fine, &["3999", "3997", "3995", "3993", "3991"]),
        (&NM, &words),
        (&NM, &["1", "2", "3", "4", "5"]),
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
    assert_eq!(
        read(&bare(&ALL), &bare(&ALL)).unwrap(),
        (json!(ALL), vec![])
    );
    let mut scans = at(&[1000.0, 1100.0], json!("nm"), &[0, 1])["dataset"]["sources"][0].take();
    let before = scans.clone();
    let training = public_source_schema(&bare(&[0, 1]), "nir").unwrap();
    take_training_bands(&mut scans, &training, true).unwrap();
    assert_eq!(scans, before);
    let named_columns = named(&["x0", "x1", "x2", "x3", "x4"], &ALL);
    let schema = |record: &Value| public_source_schema(record, "nir").unwrap();
    assert!(unchecked_bands("nir", &schema(&named_columns)).is_some());
    assert_eq!(read(&named_columns, &bare(&ALL)).unwrap().1.len(), 1);
    let trained = schema(&named(&NM, &ALL));
    assert!(training_columns(&schema(&bare(&[0, 1])), &trained).is_err());
    assert!(read(&named(&["1", "2"], &[0, 1]), &named(&["0", "1"], &[0, 1])).is_err());
    assert_eq!(
        read(&named(&["0", "1"], &[1, 0]), &bare(&[0, 1]))
            .unwrap()
            .0,
        json!([0, 1])
    );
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

fn file(names: &[&str], removed: &[usize]) -> FileBands {
    FileBands {
        names: names.iter().map(|name| name.to_string()).collect(),
        named: true,
        counted: false,
        unit: None,
        removed: removed.to_vec(),
    }
}

fn unnamed(removed: &[usize]) -> FileBands {
    let places = ["0", "1", "2", "3", "4"];
    FileBands {
        named: false,
        ..file(&places, removed)
    }
}

#[test]
fn a_test_file_gives_the_bands_of_the_training_file() {
    let without = |gap: usize| NM.iter().enumerate().filter(move |(at, _)| *at != gap);
    let short = without(3).map(|(_, name)| *name).collect::<Vec<_>>();
    let turned = NM.iter().rev().copied().collect::<Vec<_>>();
    let texts = NM.map(|name| format!("X{name}"));
    let texts = texts.each_ref().map(String::as_str);
    // The training, the other file, the columns that are read, and whether a warning says something.
    let read = [
        (file(&NM, &[]), file(&NM, &[]), vec![0, 1, 2, 3, 4], false),
        (
            file(&NM, &[]),
            file(&turned, &[]),
            vec![4, 3, 2, 1, 0],
            false,
        ),
        (file(&NM, &[3]), file(&NM, &[3]), vec![0, 1, 2, 3], false),
        (file(&NM, &[3]), file(&NM, &[]), vec![0, 1, 2, 4], false),
        (file(&NM, &[3]), file(&turned, &[]), vec![4, 3, 2, 0], false),
        (file(&NM, &[3]), file(&short, &[]), vec![0, 1, 2, 3], false),
        (
            unnamed(&[]),
            file(&["1", "0", "2", "3", "4"], &[]),
            vec![1, 0, 2, 3, 4],
            false,
        ),
        (unnamed(&[3]), unnamed(&[]), vec![0, 1, 2, 4], false),
        (unnamed(&[3]), unnamed(&[3]), vec![0, 1, 2, 3], false),
        (file(&NM, &[3]), file(&texts, &[3]), vec![0, 1, 2, 3], false),
        (
            file(&NM, &[3]),
            file(&["1", "2", "3", "4", "5"], &[3]),
            vec![0, 1, 2, 3],
            true,
        ),
        (unnamed(&[3]), file(&short, &[]), vec![0, 1, 2, 3], true),
        (file(&NM, &[]), unnamed(&[]), vec![0, 1, 2, 3, 4], true),
    ];
    for (trained, given, expected, warns) in read {
        let (columns, warnings) = partition_columns(&trained, &given, "test_x").unwrap();
        assert_eq!(columns, expected, "{trained:?} {given:?}");
        assert_eq!(warnings.is_empty(), !warns, "{warnings:?}");
    }
    let lacks = "lacks bands of the training data, because its na_policy removed them: 1100.";
    let refused = [
        (file(&NM, &[3]), file(&NM, &[1]), lacks),
        (file(&NM, &[]), file(&NM, &[1]), lacks),
        (unnamed(&[3]), unnamed(&[1]), "removed them: column 2."),
        (
            file(&NM, &[]),
            file(&short, &[]),
            "lacks 1 band(s) of the training data: 1300",
        ),
        (
            file(&NM, &[]),
            file(&["1050", "1150", "1250", "1350", "1450"], &[]),
            "lacks",
        ),
        (
            unnamed(&[]),
            file(&short, &[]),
            "has 4 columns and the training data has 5",
        ),
    ];
    for (trained, given, message) in refused {
        let error = partition_columns(&trained, &given, "test_x").unwrap_err();
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn bands_are_given_in_a_declared_unit() {
    let labels = ["1000", "2000_nm", "4e3 nm"].map(String::from);
    assert_eq!(
        bands_in(&labels, "nm", "nm").unwrap(),
        [1000.0, 2000.0, 4000.0]
    );
    assert_eq!(
        bands_in(&labels, "nm", "cm-1").unwrap(),
        [10000.0, 5000.0, 2500.0]
    );
    assert_eq!(bands_in(&labels, "none", "nm").unwrap(), [0.0, 1.0, 2.0]);
    let waves = [10000.0, 4000.0];
    assert_eq!(in_unit(&waves, "cm-1", "nm").unwrap(), [1000.0, 2500.0]);
    assert_eq!(in_unit(&waves, "cm-1", "um").unwrap(), [1.0, 2.5]);
    assert_eq!(in_unit(&[1.0, 2.5], "um", "cm-1").unwrap(), waves);
    assert_eq!(in_unit(&waves, "cm-1", "cm-1").unwrap(), waves);
    assert!(in_unit(&waves, "cm-1", "eV").is_none() && in_unit(&waves, "eV", "eV").is_none());
    assert_eq!(
        band_positions(&["4000 cm-1", "-2"].map(String::from)),
        Some(vec![4000.0, -2.0])
    );
    assert_eq!(band_positions(&["feature_852_nm".to_string()]), None);
    // Counted from 0 or 1, in any order and with the gap that a target leaves.
    // One column in four counts them too.
    for labels in [
        &["0", "1", "2"][..],
        &["2", "1"],
        &["0", "1", "3"],
        &["0"],
        &["1", "5", "9"],
        &["10", "6", "2"],
    ] {
        let labels = labels.iter().map(|l| l.to_string()).collect::<Vec<_>>();
        assert_eq!(undeclared_positions(&labels), None, "{labels:?}");
        assert!(band_positions(&labels).is_some());
    }
    let waves = ["1000", "1002"].map(String::from);
    assert_eq!(undeclared_positions(&waves), Some(vec![1000.0, 1002.0]));
    for (labels, unit) in [
        (["1000", "1002"], Some("nm")),
        (["5000 cm-1", "4000 cm⁻¹"], Some("cm-1")),
        (["1 nm", "2_nm"], Some("nm")),
        (["1.1 µm", "1.2 um"], None),
        (["1000 nm", "1002"], None),
        (["1", "2"], None),
        (["1000", "ash"], None),
    ] {
        assert_eq!(titles_unit(&labels.map(String::from)), unit, "{labels:?}");
    }
    for (labels, unit, message) in [
        (["1000", "1100"], "text", "declare `header_unit`"),
        (["1000", "0"], "cm-1", "above zero"),
        (["1000", "x"], "nm", "not numbers in nm"),
    ] {
        let error = bands_in(&labels.map(String::from), unit, "nm").unwrap_err();
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn the_message_keeps_the_labels_of_the_table() {
    let trained = named(&["V2", "V1"], &[0, 1]);
    let new = named(&["0", "1"], &[0, 1]);
    let error = read(&new, &trained).unwrap_err();
    assert!(error.contains("training data: V2"), "{error}");
    assert!(error.contains(r#"expected ["V2", "V1"]"#), "{error}");
}
