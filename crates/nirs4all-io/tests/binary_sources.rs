// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! A binary container is never read as delimited text.
//!
//! NumPy, NPZ and MATLAB files hold no delimiters. Reading them as text gave
//! one feature with missing values and no error.

use nirs4all_io::core::spec::{normalize_to_spec_dict, DatasetSpec};
use nirs4all_io::materialize::{assemble, read_table};
use serde_json::json;

/// `numpy.save` output for `[[1., 2., 3.], [4., 5., 6.]]`.
fn npy() -> Vec<u8> {
    let mut header = b"{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3), }".to_vec();
    while !(10 + header.len() + 1).is_multiple_of(64) {
        header.push(b' ');
    }
    header.push(b'\n');
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend((header.len() as u16).to_le_bytes());
    bytes.extend(header);
    for value in 1..=6 {
        bytes.extend(f64::from(value).to_le_bytes());
    }
    bytes
}

/// The 128-byte header of a MATLAB 5 file, then an empty matrix element.
fn mat() -> Vec<u8> {
    let mut bytes = b"MATLAB 5.0 MAT-file, Platform: GLNXA64".to_vec();
    bytes.resize(124, b' ');
    bytes.extend([0x00, 0x01, b'I', b'M']);
    bytes.extend(14_u32.to_le_bytes());
    bytes.extend(0_u32.to_le_bytes());
    bytes
}

/// A ZIP local file header, which starts every `.npz` archive.
fn npz() -> Vec<u8> {
    let mut bytes = b"PK\x03\x04\x14\x00\x00\x00\x00\x00".to_vec();
    bytes.resize(30, 0);
    bytes.extend(b"X.npy");
    bytes.extend(npy());
    bytes
}

#[test]
fn numpy_and_matlab_files_are_refused_instead_of_read_as_text() {
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes) in [("X.npy", npy()), ("X.npz", npz()), ("X.mat", mat())] {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();

        let error = read_table(&path, &Default::default())
            .expect_err(name)
            .to_string();
        assert!(error.contains("binary"), "{name}: {error}");
        assert!(error.contains(name), "{name}: {error}");

        // A declared delimiter does not turn the container into a table.
        for params in [json!({}), json!({"delimiter": ","})] {
            let spec = normalize_to_spec_dict(&json!({
                "sources": [{"id": "x", "role": "features", "input": name, "params": params}],
            }))
            .unwrap();
            let error = assemble(&DatasetSpec::from_value(&spec).unwrap(), dir.path())
                .expect_err(name)
                .to_string();
            assert!(error.contains("binary"), "{name}: {error}");
            assert!(error.contains(name), "{name}: {error}");
        }
    }
}

/// `key` and `variable` name an array for a host that decodes the file. IO does
/// not look the name up, so a right and a wrong name give the same refusal.
#[test]
fn naming_an_array_does_not_open_a_binary_file() {
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes) in [("X.npy", npy()), ("X.npz", npz()), ("X.mat", mat())] {
        std::fs::write(dir.path().join(name), bytes).unwrap();
        for option in ["key", "variable"] {
            for array in ["X", "absent"] {
                let spec = normalize_to_spec_dict(&json!({
                    "train_x": name, "global_params": {option: array},
                }))
                .unwrap();
                let error = assemble(&DatasetSpec::from_value(&spec).unwrap(), dir.path())
                    .expect_err(name)
                    .to_string();
                assert!(
                    error.contains("binary") && error.contains(name),
                    "{name}, {option}={array}: {error}"
                );
            }
        }
    }
}

#[test]
fn a_nul_inside_a_text_cell_does_not_make_the_file_binary() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("note.csv");
    std::fs::write(&path, b"1000;note\n1;a\0b\n3;c\n").unwrap();
    let frame = read_table(&path, &Default::default()).unwrap();
    assert_eq!(frame.numeric_column_f64("1000"), [1., 3.]);
}

#[test]
fn latin1_text_is_still_a_table() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("latin1.csv");
    std::fs::write(&path, b"prot\xe9ine;eau\n1.5;2\n").unwrap();
    let frame = read_table(&path, &Default::default()).unwrap();
    let names: Vec<_> = frame.columns.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["prot\u{e9}ine", "eau"]);
    assert_eq!(frame.n_rows, 1);
}
