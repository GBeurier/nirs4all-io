// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The spectral unit that inference proposes for a file without a declared unit.
//!
//! Expected units come from the physical ranges: near infrared is 780 to
//! 2500 nm, that is 12800 to 4000 cm-1, and mid infrared is 4000 to 400 cm-1.

use nirs4all_io::core::spec::{normalize_to_spec_dict, DatasetSpec};
use nirs4all_io::infer::infer_path;
use nirs4all_io::materialize::assemble;
use serde_json::{json, Value};

fn grid(start: i32, stop: i32, step: i32) -> Vec<String> {
    let count = (stop - start) / step + 1;
    (0..count).map(|i| (start + i * step).to_string()).collect()
}

/// Eight absorbance-like rows, distinct per cell, under the given header.
fn table(header: &[String], decimal: char) -> String {
    let mut text = header.join(";") + "\n";
    for row in 0..8 {
        let cells: Vec<String> = (0..header.len())
            .map(|column| {
                let value = 0.3 + 0.01 * f64::from(row) + 0.001 * column as f64;
                format!("{value:.4}").replace('.', &decimal.to_string())
            })
            .collect();
        text += &(cells.join(";") + "\n");
    }
    text
}

/// Infer `Xcal.csv`, assemble the inferred specification, and return the
/// proposed unit, the proposed axis, and the assembled unit and header.
fn infer(header: &[String], decimal: char) -> (Value, Option<Value>, String, Vec<String>) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("Xcal.csv"), table(header, decimal)).unwrap();
    let plan = infer_path(dir.path().to_str().unwrap(), &Default::default()).unwrap();
    let axis = plan.axis.clone();
    let spec = plan.resolved_spec.unwrap();
    let unit = spec.to_value()["sources"][0]["params"]["header_unit"].clone();
    let block = &assemble(&spec, dir.path()).unwrap().blocks["train"];
    (
        unit,
        axis,
        block.header_units[0].clone(),
        block.feature_headers[0].clone(),
    )
}

#[test]
fn a_numeric_axis_gets_the_unit_of_its_range_in_both_directions() {
    for (start, stop, step, unit) in [
        (1100, 2480, 20, "nm"),
        (350, 2500, 50, "nm"),
        (780, 2780, 20, "nm"),
        (2600, 3000, 20, "cm-1"),
        (4000, 12500, 100, "cm-1"),
        (4000, 14900, 100, "cm-1"),
        (400, 4000, 40, "cm-1"),
        (650, 4000, 50, "cm-1"),
    ] {
        let ascending = grid(start, stop, step);
        let descending: Vec<String> = ascending.iter().rev().cloned().collect();
        for header in [ascending, descending] {
            let (proposed, axis, assembled, headers) = infer(&header, '.');
            assert_eq!(proposed, json!(unit), "{start} to {stop}");
            assert_eq!(assembled, unit, "{start} to {stop}");
            // The file order is kept: an axis is never sorted.
            assert_eq!(headers, header);
            let axis = axis.unwrap();
            assert_eq!(axis["unit"], json!(unit), "{start} to {stop}");
            assert_eq!(axis["n"], json!(header.len()));
            assert_eq!(axis["range"], json!([f64::from(start), f64::from(stop)]));
        }
    }
}

#[test]
fn a_text_column_beside_the_spectra_does_not_change_their_unit() {
    for (start, stop, step, unit) in [
        (1100, 2480, 20, "nm"),
        (4000, 12500, 100, "cm-1"),
        (400, 4000, 40, "cm-1"),
    ] {
        let mut header = grid(start, stop, step);
        header.push("protein".into());
        let (proposed, _, assembled, _) = infer(&header, '.');
        assert_eq!(proposed, json!(unit), "{start} to {stop}");
        assert_eq!(assembled, unit, "{start} to {stop}");
    }
}

#[test]
fn a_decimal_comma_axis_keeps_its_unit() {
    for (start, step, unit) in [(1100, 10, "nm"), (4000, 50, "cm-1")] {
        let header: Vec<String> = (0..60).map(|i| format!("{},5", start + i * step)).collect();
        let (proposed, axis, assembled, headers) = infer(&header, ',');
        assert_eq!(proposed, json!(unit));
        assert_eq!(assembled, unit);
        let numbers: Vec<String> = header.iter().map(|h| h.replace(',', ".")).collect();
        assert_eq!(headers, numbers);
        assert_eq!(axis.unwrap()["unit"], json!(unit));
    }
}

#[test]
fn a_written_unit_is_used_whatever_the_range() {
    for (start, stop, step, unit) in [
        (1000, 1950, 50, "nm"),
        (4000, 5000, 50, "nm"),
        (1000, 1950, 50, "cm-1"),
        (700, 990, 10, "cm-1"),
        (400, 4000, 40, "cm-1"),
    ] {
        let header: Vec<String> = grid(start, stop, step)
            .into_iter()
            .map(|value| value + unit)
            .collect();
        let (proposed, _, assembled, _) = infer(&header, '.');
        assert_eq!(proposed, json!(unit), "{start} to {stop} {unit}");
        assert_eq!(assembled, unit);
    }
}

/// A configuration that names the file does not guess, but it reads the unit in the names.
#[test]
fn a_configured_file_reads_the_unit_that_its_names_write() {
    let dir = tempfile::tempdir().unwrap();
    let read = |header: &[&str], unit: Option<&str>| {
        let header = header
            .iter()
            .map(|name| name.to_string())
            .collect::<Vec<_>>();
        std::fs::write(dir.path().join("x.csv"), table(&header, '.')).unwrap();
        let mut config = json!({"train_x": dir.path().join("x.csv")});
        if let Some(unit) = unit {
            config["train_x_params"] = json!({"header_unit": unit});
        }
        let spec = normalize_to_spec_dict(&config).unwrap();
        let spec = DatasetSpec::from_value(&spec).unwrap();
        let block = assemble(&spec, dir.path()).unwrap().blocks["train"].clone();
        (
            block.header_units[0].clone(),
            block.feature_axes[0][0]["unit"].clone(),
        )
    };
    let written = ["5000 cm-1", "4000 cm-1", "2500 cm-1"];
    assert_eq!(read(&written, None), ("cm-1".into(), json!("cm-1")));
    assert_eq!(read(&written, Some("text")), ("text".into(), json!("text")));
    for names in [["5000", "4000", "2500"], ["5000 cm-1", "4000 nm", "2500"]] {
        assert_eq!(read(&names, None), ("text".into(), Value::Null));
    }
}

#[test]
fn headers_that_are_not_a_spectral_axis_get_no_unit() {
    let names: Vec<String> = (0..20).map(|i| format!("f_{i}")).collect();
    // Micrometres are not one of the two supported units.
    let micrometres: Vec<String> = (0..20)
        .map(|i| format!("{:.2}", 1.1 + 0.05 * f64::from(i)))
        .collect();
    for header in [names, grid(0, 19, 1), micrometres] {
        let (proposed, axis, assembled, _) = infer(&header, '.');
        assert_eq!(proposed, Value::Null, "{header:?}");
        assert!(axis.is_none(), "{header:?}");
        assert_eq!(assembled, "text");
    }
}

#[test]
fn a_declared_unit_wins_over_the_range() {
    // A Raman shift of 700 to 1700 cm-1 looks like a wavelength in nm.
    let header = grid(700, 1700, 20);
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("Xcal.csv"), table(&header, '.')).unwrap();
    let path = dir.path().to_str().unwrap().to_owned();
    let undeclared = infer_path(&path, &Default::default()).unwrap();
    let source = &undeclared.resolved_spec.unwrap().to_value()["sources"][0];
    assert_eq!(source["params"]["header_unit"], json!("nm"));

    let options = nirs4all_io::core::infer::InferOptions {
        file_params: [("Xcal.csv".into(), json!({"header_unit": "cm-1"}))]
            .into_iter()
            .collect(),
        ..Default::default()
    };
    let spec = infer_path(&path, &options).unwrap().resolved_spec.unwrap();
    let block = &assemble(&spec, dir.path()).unwrap().blocks["train"];
    assert_eq!(block.header_units, ["cm-1"]);
}
