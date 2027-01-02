// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A declared format option is applied or refused, never ignored.

use std::io::Write;

use nirs4all_io::core::materialize::loaders::read_table_bytes;
use nirs4all_io::core::spec::dataset_spec::LoadingParams;
use nirs4all_io::core::spec::{normalize_to_spec_dict, DatasetSpec};
use nirs4all_io::materialize::assemble;
use serde_json::{json, Value};

/// Assemble one text or ZIP source with the given `params.format`.
fn load(input: &str, format: Value) -> Result<Vec<String>, String> {
    load_params(input, json!({"delimiter": ";", "format": format}))
}

/// Assemble one text or ZIP source with the given `params`.
fn load_params(input: &str, params: Value) -> Result<Vec<String>, String> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("b.csv"), "c;d;e\n5;6;7\n8;9;10\n").unwrap();
    let mut archive =
        zip::ZipWriter::new(std::fs::File::create(dir.path().join("two.zip")).unwrap());
    for (name, text) in [
        ("a.csv", "a;b\n1;2\n3;4\n"),
        ("b.csv", "c;d;e\n5;6;7\n8;9;10\n"),
    ] {
        archive
            .start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        archive.write_all(text.as_bytes()).unwrap();
    }
    archive.finish().unwrap();
    let spec = normalize_to_spec_dict(&json!({
        "sources": [{"id": "x", "role": "features", "input": input, "params": params}],
    }))
    .unwrap();
    let spec = DatasetSpec::from_value(&spec).map_err(|error| error.to_string())?;
    assemble(&spec, dir.path())
        .map(|data| data.blocks["train"].feature_headers[0].clone())
        .map_err(|error| error.to_string())
}

#[test]
fn an_option_the_text_reader_does_not_apply_is_refused() {
    for (input, option, value) in [
        ("b.csv", "columns", json!(["d"])),
        ("b.csv", "usecols", json!(["misspelt"])),
        ("b.csv", "usecols", json!([3])),
        ("b.csv", "skiprows", json!([-1])),
        ("b.csv", "nrows", json!(-1)),
    ] {
        let error = load(input, json!({ option: value })).expect_err(option);
        assert!(error.contains(option), "{option}: {error}");
    }
}

/// The SDK writes `member` beside the other parameters.
#[test]
fn a_member_named_beside_the_parameters_is_read() {
    let named = |member: &str| load_params("two.zip", json!({"delimiter": ";", "member": member}));
    assert_eq!(named("a.csv").unwrap(), ["a", "b"]);
    assert_eq!(named("b.csv").unwrap(), ["c", "d", "e"]);
    let error = named("misspelt.csv").unwrap_err();
    assert!(error.contains("has no member 'misspelt.csv'"), "{error}");
}

#[test]
fn an_option_that_changes_nothing_is_accepted() {
    for format in [
        json!({"usecols": null, "member": null}),
        json!({"sheet_name": 0, "key": "X", "variable": "X"}),
        json!({"skiprows": 0}),
        json!({"usecols": ["c", "d", "e"]}),
        json!({"columns": [0, 1, 2]}),
        json!({"member": "b.csv"}),
    ] {
        assert_eq!(load("b.csv", format).unwrap(), ["c", "d", "e"]);
    }
    assert_eq!(
        load("two.zip", json!({"member": "a.csv"})).unwrap(),
        ["a", "b"]
    );
}

/// `usecols` keeps the order of the file; `index_col` leaves its columns out.
#[test]
fn the_rows_and_columns_of_a_text_table_are_chosen() {
    for (option, value, columns) in [
        ("usecols", json!(["d"]), vec!["d"]),
        ("usecols", json!([1, 0]), vec!["c", "d"]),
        ("index_col", json!(0), vec!["d", "e"]),
        ("index_col", json!("d"), vec!["c", "e"]),
        ("index_col", json!(false), vec!["c", "d", "e"]),
        ("nrows", json!(1), vec!["c", "d", "e"]),
    ] {
        assert_eq!(load("b.csv", json!({ option: value })).unwrap(), columns);
        let beside = json!({"delimiter": ";", option: value});
        assert_eq!(load_params("b.csv", beside).unwrap(), columns);
    }
    let read = |text: &str, params: Value| {
        let params = LoadingParams::from_value(Some(&params)).unwrap();
        read_table_bytes(text.as_bytes(), &params).map(|table| (table.column_names(), table.n_rows))
    };
    let names = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
    let titled = "Moisture 2026\r\n\r\n1000,1002,1004\r\n1,2,3\r\n4,5,6\r\n7,8,9\r\n";
    let table = read(titled, json!({"delimiter": ",", "skiprows": 2, "nrows": 2}));
    assert_eq!(table.unwrap(), (names(&["1000", "1002", "1004"]), 2));
    let error = read(
        &titled.replacen("\r\n\r\n", "\r\n", 1),
        json!({"delimiter": ","}),
    );
    assert!(error.unwrap_err().message.contains("skiprows: 1"));
}

/// Without an axis, numbers in the first row are a sample, unless they count columns.
#[test]
fn header_unit_none_reads_a_first_row_of_numbers_as_a_sample() {
    let rows = |text: &str| {
        let params = json!({"delimiter": ",", "header_unit": "none"});
        read_table_bytes(
            text.as_bytes(),
            &LoadingParams::from_value(Some(&params)).unwrap(),
        )
        .unwrap()
        .n_rows
    };
    assert_eq!(rows("0.51,0.52,0.57\n0.41,0.42,0.47\n"), 2);
    // Samples whose steps are equal at the last decimal.
    assert_eq!(rows("0.41,0.42,0.44\n0.43,0.44,0.45\n"), 2);
    assert_eq!(rows("0.41,0.42,0.43\n"), 1);
    // Bands among the values.
    assert_eq!(rows("3.86,7.72,11.57,15.43\n14.08,8.11,6.17,5.30\n"), 1);
    assert_eq!(rows("0,1,2\n0.41,0.42,0.47\n"), 1);
    assert_eq!(rows("1,2,3\n1.41,1.42,2.47\n"), 1);
    // Wavelengths that are rounded to one decimal.
    assert_eq!(rows("1000.1,1000.4,1000.8\n0.41,0.42,0.47\n"), 1);
    assert_eq!(rows("a,b,c\n0.41,0.42,0.47\n"), 1);
}

/// Targets and metadata beside spectra without an axis have no header row either.
#[test]
fn header_unit_none_of_the_spectra_holds_for_the_files_beside_them() {
    let folder = tempfile::tempdir().unwrap();
    let write = |name: &str, text: &str| {
        let path = folder.path().join(name);
        std::fs::write(&path, text).unwrap();
        path.to_str().unwrap().to_owned()
    };
    let x = write("x.csv", "0.51,0.52,0.57\n0.41,0.42,0.47\n0.31,0.33,0.38\n");
    let bands = write("b.csv", "1000,1010,1020\n1,2,4\n2,3,5\n3,4,6\n");
    let warned = std::cell::Cell::new(0);
    let rows = |x: &str, y: &str, options: Value| {
        let config = json!({"train_x": x, "train_y": y, "global_params": {"delimiter": ","}, "train_x_params": {"header_unit": "none"}, "train_y_params": options});
        let spec = nirs4all_io_core::spec::normalize::normalize_to_spec_dict(&config).unwrap();
        let spec = nirs4all_io_core::spec::DatasetSpec::from_value(&spec).unwrap();
        nirs4all_io::materialize::assemble(&spec, folder.path())
            .map(|dataset| {
                let by_count = |text: &&String| text.contains("because the spectra have 3 rows");
                warned.set(warned.get() + dataset.warnings.iter().filter(by_count).count());
                dataset.blocks["train"].n_samples
            })
            .map_err(|error| error.message)
    };
    let numbers = write("n.csv", "29.5\n30.1\n31.7\n");
    let classes = write("c.csv", "low\nhigh\nlow\n");
    let pandas = write("p.csv", "0\n29.5\n30.1\n31.7\n");
    let named = write("h.csv", "protein\n29.5\n30.1\n31.7\n");
    for y in [&numbers, &classes, &pandas, &named] {
        assert_eq!(rows(&x, y, json!({})), Ok(3), "{y}");
    }
    for y in [&numbers, &pandas, &named] {
        assert_eq!(rows(&bands, y, json!({})), Ok(3), "{y}");
    }
    // The class names once, and the `0` of pandas beside each file of spectra.
    assert_eq!(warned.take(), 3);
    // A row more is a measured value, and a declared header row is obeyed.
    let longer = write("l.csv", "28.5\n29.5\n30.1\n31.7\n");
    assert!(rows(&bands, &longer, json!({}))
        .unwrap_err()
        .contains("not row-aligned"));
    assert!(rows(&x, &numbers, json!({"has_header": true}))
        .unwrap_err()
        .contains("not row-aligned"));
}

/// The options of a table act beside the parameters as they do in `format`.
#[test]
fn an_option_beside_the_parameters_is_never_left_out() {
    let beside = |input: &str, option: &str, value: &Value| {
        load_params(input, json!({"delimiter": ";", option: value}))
    };
    for (option, value) in [
        ("columns", json!(["d"])),
        ("na_filter", json!(false)),
        ("delimitre", json!(",")),
    ] {
        let error = beside("b.csv", option, &value).expect_err(option);
        assert!(
            error.contains(option) && error.contains("support"),
            "{error}"
        );
        if !["na_filter", "delimitre"].contains(&option) {
            let error = load("b.csv", json!({ option: value })).expect_err(option);
            assert!(
                error.contains(option) && error.contains("support"),
                "{error}"
            );
        }
    }
    for (option, value) in [
        ("usecols", json!(["c", "d", "e"])),
        ("skiprows", json!(0)),
        ("nrows", json!(null)),
        ("header", json!(0)),
        ("na_filter", json!(true)),
        ("categorical_mode", json!("auto")),
        ("sheet_name", json!(0)),
    ] {
        let read = beside("b.csv", option, &value);
        assert_eq!(read.unwrap(), ["c", "d", "e"], "{option}");
    }
}

#[test]
fn the_header_flag_is_never_read_as_its_opposite() {
    let headers = |params: Value| {
        let mut params = params;
        params["delimiter"] = json!(";");
        load_params("b.csv", params)
    };
    for key in ["has_header", "header"] {
        for flag in [json!(true), json!("true"), json!("Yes"), json!("on")] {
            assert_eq!(headers(json!({ key: flag })).unwrap(), ["c", "d", "e"]);
        }
        for flag in [json!("maybe"), json!(-1), json!(0.0), json!("0"), json!([])] {
            let error = headers(json!({ key: flag })).unwrap_err();
            assert!(error.contains(&format!("params.{key}")), "{error}");
        }
        for flag in [json!(false), json!("False"), json!("no"), json!("off")] {
            // The names of the columns are the first sample, which is not a number.
            let read = headers(json!({ key: flag }));
            assert_ne!(
                read,
                Ok(vec!["c".into(), "d".into(), "e".into()]),
                "{read:?}"
            );
        }
    }
    assert!(headers(json!({"has_header": 2})).is_err());
    let declared = |params: Value| LoadingParams::from_value(Some(&params)).unwrap().has_header;
    assert_eq!(declared(json!({"header": null})), Some(false));
    assert_eq!(declared(json!({"format": {"header": null}})), Some(false));
    assert_eq!(declared(json!({"has_header": null})), None);
    let zero = LoadingParams::from_value(Some(&json!({"has_header": 0}))).unwrap();
    let one = LoadingParams::from_value(Some(&json!({"has_header": 1}))).unwrap();
    assert_eq!((zero.has_header, one.has_header), (Some(false), Some(true)));
}

/// A number in `header` is the row with the names, among the rows that are read.
#[test]
fn a_header_further_down_leaves_out_the_rows_above_it() {
    for params in [
        json!({"header": 1}),
        json!({"format": {"header": 1}}),
        json!({"header": 1, "has_header": true, "skiprows": null}),
        json!({"skiprows": 1}),
    ] {
        let read = load_params("b.csv", {
            let mut params = params.clone();
            params["delimiter"] = json!(";");
            params
        });
        // The first row that is read is `5;6;7`, and it is declared as the names.
        assert_eq!(read.unwrap(), ["5", "6", "7"], "{params}");
        let read = LoadingParams::from_value(Some(&params)).unwrap();
        assert_eq!(read.format.values["skiprows"], json!(1), "{params}");
    }
    let read = LoadingParams::from_value(Some(&json!({"header": 2, "skiprows": 3}))).unwrap();
    assert_eq!(
        (read.has_header, &read.format.values["skiprows"]),
        (Some(true), &json!(5))
    );
    for params in [
        json!({"has_header": false, "header": 0}),
        json!({"has_header": true, "header": null}),
        json!({"has_header": false, "format": {"header": 2}}),
    ] {
        let refused = LoadingParams::from_value(Some(&params))
            .unwrap_err()
            .to_string();
        assert!(
            refused.contains("opposite things about the header row"),
            "{refused}"
        );
    }
}
