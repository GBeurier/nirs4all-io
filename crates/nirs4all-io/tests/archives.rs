// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Tables in tar archives, in `.xz` files and in workbooks of Excel 97 to 2003. The archives
//! were written by the standard library of Python 3 (`tarfile`, `lzma`).

use std::io::Write;
use std::path::{Path, PathBuf};

use nirs4all_io::core::materialize::frame::{Cell, Frame};
use nirs4all_io::core::spec::dataset_spec::LoadingParams;
use nirs4all_io::materialize::loaders::read_table_with_limits;
use nirs4all_io::materialize::{read_table, LoadLimits};
use serde_json::{json, Value};

fn fixture(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/archives");
    folder.join(name)
}

fn params(more: Value) -> LoadingParams {
    let mut params = json!({"delimiter": ";"});
    params
        .as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    LoadingParams::from_value(Some(&params)).unwrap()
}

fn numbers(frame: &Frame) -> Vec<Vec<f64>> {
    let columns = frame.columns.iter();
    columns
        .map(|column| column.values.iter().map(Cell::to_numeric).collect())
        .collect()
}

#[test]
fn a_table_is_read_from_a_tar_archive_and_from_an_xz_file() {
    for name in [
        "one.tar",
        "gnu_long_name.tar.gz",
        "posix_long_name.tar.xz",
        "spectra.csv.xz",
    ] {
        let frame = read_table(&fixture(name), &params(json!({}))).unwrap();
        assert_eq!(frame.column_names(), ["1000", "1005", "protein"], "{name}");
        let expected = [[0.4, 0.41], [1.3, 1.31], [12.5, 8.3]];
        assert_eq!(numbers(&frame), expected, "{name}");
    }
}

#[test]
fn an_archive_of_two_tables_asks_for_the_one_to_read() {
    let two = fixture("two.tar");
    let error = read_table(&two, &params(json!({}))).unwrap_err().message;
    assert!(
        error.contains("'a.csv', 'b.csv'") && error.contains("'member'"),
        "{error}"
    );
    for member in [json!("b.csv"), json!(2)] {
        let params = params(json!({"format": {"member": member}}));
        let frame = read_table(&two, &params).unwrap();
        assert_eq!(numbers(&frame)[2], [12.5, 8.3]);
    }
}

#[test]
fn a_file_that_cannot_be_read_says_what_to_do() {
    let refused = |path: &Path, limits: LoadLimits| {
        let read = read_table_with_limits(path, &params(json!({})), limits);
        read.unwrap_err().message
    };
    let error = refused(&fixture("two.tar.bz2"), LoadLimits::default());
    assert!(error.contains("bunzip2"), "{error}");
    let folder = tempfile::tempdir().unwrap();
    let whole = std::fs::read(fixture("one.tar")).unwrap();
    let short = folder.path().join("short.tar");
    std::fs::write(&short, &whole[..2060]).unwrap();
    let error = refused(&short, LoadLimits::default());
    assert!(error.contains("ends in the middle of a file"), "{error}");
    let other = folder.path().join("other.tar");
    std::fs::write(&other, vec![7; 2048]).unwrap();
    let error = refused(&other, LoadLimits::default());
    assert!(error.contains("not one of a tar archive"), "{error}");
    let limits = LoadLimits {
        max_decoded_file_bytes: 20,
        ..LoadLimits::default()
    };
    let error = refused(&fixture("spectra.csv.xz"), limits);
    assert!(error.contains("load limit exceeded"), "{error}");
}

/// One record of a workbook: its type, the length of its content and its content.
fn record(kind: u16, content: &[u8]) -> Vec<u8> {
    let length = content.len() as u16;
    [&kind.to_le_bytes(), &length.to_le_bytes(), content].concat()
}

/// The place of a cell and its format.
fn place(row: u16, column: u16, format: u16) -> Vec<u8> {
    [row, column, format].map(u16::to_le_bytes).concat()
}

fn number(row: u16, column: u16, format: u16, value: f64) -> Vec<u8> {
    record(
        0x0203,
        &[place(row, column, format), value.to_le_bytes().to_vec()].concat(),
    )
}

fn label(row: u16, column: u16, text: &str) -> Vec<u8> {
    let length = (text.len() as u16).to_le_bytes();
    let cell = [&place(row, column, 0)[..], &length, &[0], text.as_bytes()];
    record(0x0204, &cell.concat())
}

/// A workbook of the version BIFF8 with these records in its sheets, after the public
/// specification MS-XLS. The second cell format is a date.
fn workbook(path: &Path, sheets: &[(&str, Vec<Vec<u8>>)]) {
    let start = |kind: u16| {
        let content = [0x0600, kind, 0x0dbb, 0x07cc]
            .map(u16::to_le_bytes)
            .concat();
        record(0x0809, &[content, vec![0; 8]].concat())
    };
    let end = record(0x000a, &[]);
    let format = |id: u16| {
        record(
            0x00e0,
            &[[0, id].map(u16::to_le_bytes).concat(), vec![0; 16]].concat(),
        )
    };
    let head = [start(0x0005), format(0), format(22)].concat();
    let names = sheets.iter().map(|(name, _)| 4 + 8 + name.len());
    let mut at = head.len() + names.sum::<usize>() + end.len();
    let (mut index, mut content) = (Vec::new(), Vec::new());
    for (name, cells) in sheets {
        let sheet = [start(0x0010), cells.concat(), end.clone()].concat();
        let own = [
            &(at as u32).to_le_bytes()[..],
            &[0, 0, name.len() as u8, 0],
            name.as_bytes(),
        ];
        index.extend(record(0x0085, &own.concat()));
        at += sheet.len();
        content.extend(sheet);
    }
    let mut file = cfb::create(path).unwrap();
    let mut stream = file.create_stream("/Workbook").unwrap();
    stream
        .write_all(&[head, index, end, content].concat())
        .unwrap();
}

#[test]
fn a_workbook_of_excel_97_is_read_as_a_newer_one() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("spectra.xls");
    let spectra = vec![
        number(0, 0, 0, 1000.0),
        number(0, 1, 0, 1002.5),
        label(0, 2, "site"),
        number(1, 0, 0, 0.1),
        number(1, 1, 0, 0.2),
        label(1, 2, "north"),
        number(2, 0, 0, 0.3),
        // The cell of the third row and second column is empty.
        label(2, 2, "south"),
    ];
    let days = vec![
        label(0, 0, "day"),
        label(0, 1, "count"),
        number(1, 0, 1, 45294.5),
        number(1, 1, 0, 3.0),
    ];
    workbook(&path, &[("spectra", spectra), ("days", days)]);
    let frame = read_table(&path, &params(json!({"na": {"policy": "ignore"}}))).unwrap();
    assert_eq!(frame.column_names(), ["1000", "1002.5", "site"]);
    assert_eq!(numbers(&frame)[0], [0.1, 0.3]);
    let second = &numbers(&frame)[1];
    assert!(second[0] == 0.2 && second[1].is_nan());
    assert_eq!(frame.columns[2].values[1], Cell::Str("south".into()));
    let days = read_table(&path, &params(json!({"format": {"sheet_name": "days"}}))).unwrap();
    assert_eq!(
        days.columns[0].values,
        [Cell::Str("2024-01-03 12:00:00".into())]
    );
    assert_eq!(days.columns[1].values, [Cell::Int(3)]);
}
