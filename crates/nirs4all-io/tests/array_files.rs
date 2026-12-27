// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! NumPy and MATLAB files are read as arrays, and no other binary file as text.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use nirs4all_io::api::{load_assembled_with_limits, Input};
use nirs4all_io::core::infer::memory::{infer_named_bytes, NamedBytes};
use nirs4all_io::core::infer::InferOptions;
use nirs4all_io::core::spec::{normalize_to_spec_dict, DatasetSpec};
use nirs4all_io::infer::infer_path;
use nirs4all_io::materialize::{assemble, read_table, AssembledDataset, LoadLimits};
use serde_json::{json, Value};

/// A NumPy file with the content that `numpy.save` gives it.
fn npy(descr: &str, shape: &str, content: &[u8]) -> Vec<u8> {
    let header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}\n");
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend((header.len() as u16).to_le_bytes());
    bytes.extend(header.as_bytes());
    bytes.extend(content);
    bytes
}

fn numbers(shape: &str, values: &[f64]) -> Vec<u8> {
    let content: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    npy("<f8", shape, &content)
}

/// `[[1, 2, 3], [4, 5, 6.5]]`.
fn matrix() -> Vec<u8> {
    numbers("(2, 3)", &[1., 2., 3., 4., 5., 6.5])
}

fn npz(arrays: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut archive = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, content) in arrays {
        let options = zip::write::SimpleFileOptions::default();
        archive.start_file(format!("{name}.npy"), options).unwrap();
        archive.write_all(content).unwrap();
    }
    archive.finish().unwrap().into_inner()
}

/// A MATLAB 4 file, whose matrices are stored column by column.
fn mat(arrays: &[(&str, [i32; 2], &[f64])]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for (name, [rows, columns], values) in arrays {
        for field in [0, *rows, *columns, 0, name.len() as i32 + 1] {
            bytes.extend(field.to_le_bytes());
        }
        bytes.extend(name.as_bytes());
        bytes.push(0);
        bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    }
    bytes
}

fn folder(files: &[(&str, Vec<u8>)]) -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    for (name, bytes) in files {
        std::fs::write(folder.path().join(name), bytes).unwrap();
    }
    folder
}

fn read(config: Value, folder: &Path) -> Result<AssembledDataset, String> {
    let spec = DatasetSpec::from_value(&normalize_to_spec_dict(&config).unwrap()).unwrap();
    assemble(&spec, folder).map_err(|error| error.to_string())
}

fn read_path(path: &Path) -> Result<AssembledDataset, String> {
    let input = Input::Path(path.to_string_lossy().into_owned());
    load_assembled_with_limits(&input, None, None, LoadLimits::default())
        .map_err(|error| error.to_string())
}

/// The spectra and the targets of the training.
fn training(data: &AssembledDataset) -> (Vec<f64>, Option<Vec<f64>>) {
    let block = &data.blocks["train"];
    (
        block.x[0].data.clone(),
        block.y.as_ref().map(|y| y.data.clone()),
    )
}

#[test]
fn sources_choose_the_arrays_of_one_file() {
    let folder = folder(&[
        (
            "a.npz",
            npz(&[("X", matrix()), ("y", numbers("(2,)", &[0.1, 0.2]))]),
        ),
        (
            "a.mat",
            mat(&[
                ("X", [2, 3], &[1., 4., 2., 5., 3., 6.5]),
                ("y", [2, 1], &[0.1, 0.2]),
            ]),
        ),
    ]);
    for (file, option) in [("a.npz", "key"), ("a.mat", "variable")] {
        let config = |x: &str| {
            json!({
                "train_x": file, "train_x_params": {option: x},
                "train_y": file, "train_y_params": {option: "y"},
            })
        };
        let data = read(config("X"), folder.path()).unwrap();
        assert_eq!(
            training(&data),
            (vec![1., 2., 3., 4., 5., 6.5], Some(vec![0.1, 0.2]))
        );
        assert_eq!(data.blocks["train"].header_units, ["index"]);
        assert!(data.warnings.is_empty(), "{:?}", data.warnings);

        let error = read(config("absent"), folder.path()).unwrap_err();
        let choice = format!(
            "{file} has no array 'absent': X, y. Name the one to read with the loading parameter '{option}'"
        );
        assert!(error.contains(&choice), "{error}");
        let error = read(json!({"train_x": file}), folder.path()).unwrap_err();
        let choice = format!(
            "{file} holds several arrays: X, y. Name the one to read with the loading parameter '{option}'"
        );
        assert!(error.contains(&choice), "{error}");
    }
}

#[test]
fn a_matlab_row_gives_one_target_for_each_sample() {
    let folder = folder(&[
        ("X.mat", mat(&[("X", [2, 3], &[1., 4., 2., 5., 3., 6.5])])),
        ("y.mat", mat(&[("y", [1, 2], &[0.1, 0.2])])),
        ("y.npy", numbers("(1, 2)", &[0.1, 0.2])),
    ]);
    let config = |y: &str| json!({"train_x": "X.mat", "train_y": y});
    let data = read(config("y.mat"), folder.path()).unwrap();
    let expected = (vec![1., 2., 3., 4., 5., 6.5], Some(vec![0.1, 0.2]));
    assert_eq!(training(&data), expected);
    // NumPy has arrays of one dimension: there, one row is one sample.
    let error = read(config("y.npy"), folder.path()).unwrap_err();
    assert!(error.contains("(1 rows) is not row-aligned"), "{error}");
}

#[test]
fn a_folder_and_a_list_name_array_files_like_text_files() {
    let folder = folder(&[
        ("Xcal.npy", matrix()),
        ("Ycal.npy", numbers("(2,)", &[0.1, 0.2])),
    ]);
    let expected = (vec![1., 2., 3., 4., 5., 6.5], Some(vec![0.1, 0.2]));
    assert_eq!(training(&read_path(folder.path()).unwrap()), expected);
    let names = ["Xcal.npy", "Ycal.npy"];
    let paths = names.map(|name| folder.path().join(name).to_string_lossy().into_owned());
    let input = Input::Paths(paths.to_vec());
    let data = load_assembled_with_limits(&input, None, None, LoadLimits::default()).unwrap();
    assert_eq!(training(&data), expected);

    let plan = infer_path(&folder.path().to_string_lossy(), &InferOptions::default()).unwrap();
    let spec = plan.resolved_spec.unwrap().to_value();
    let roles: BTreeMap<&str, &str> = spec["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|source| {
            let name = Path::new(source["input"].as_str().unwrap()).file_name();
            (
                name.unwrap().to_str().unwrap(),
                source["role"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        roles,
        BTreeMap::from([("Xcal.npy", "features"), ("Ycal.npy", "targets")])
    );
    assert_eq!(plan.task_type.unwrap().value, "regression");
}

#[test]
fn a_matrix_alone_is_a_source_and_a_vector_alone_needs_a_configuration() {
    let folder = folder(&[
        ("matrix.npy", matrix()),
        ("vector.npy", numbers("(3,)", &[1., 2., 3.])),
        (
            "both.npz",
            npz(&[("X", matrix()), ("y", numbers("(2,)", &[0.1, 0.2]))]),
        ),
    ]);
    let path = |name: &str| folder.path().join(name);
    let infer = |name: &str| infer_path(&path(name).to_string_lossy(), &InferOptions::default());

    let data = read_path(&path("matrix.npy")).unwrap();
    let block = data.blocks.values().next().unwrap();
    assert_eq!(block.x[0].data, [1., 2., 3., 4., 5., 6.5]);
    assert!(block.y.is_none());
    let spec = infer("matrix.npy").unwrap().resolved_spec.unwrap();
    assert_eq!(spec.to_value()["sources"][0]["role"], "features");
    let data = assemble(&spec, folder.path()).unwrap();
    assert_eq!(data.blocks.values().next().unwrap().x[0].n_cols, 3);
    // A browser gives the bytes of the file.
    let named = NamedBytes {
        name: "matrix.npy".into(),
        bytes: matrix(),
    };
    let plan = infer_named_bytes(&[named], &InferOptions::default()).unwrap();
    let source = plan.resolved_spec.unwrap().to_value()["sources"][0].clone();
    assert_eq!(
        (&source["role"], &source["columns"]),
        (
            &json!("features"),
            &spec.to_value()["sources"][0]["columns"]
        )
    );

    for (name, reason) in [
        ("vector.npy", "one dimension"),
        ("both.npz", "several arrays: X, y"),
    ] {
        let error = read_path(&path(name)).unwrap_err();
        assert!(error.contains(name) && error.contains(reason), "{error}");
        let error = infer(name).unwrap_err().to_string();
        assert!(error.contains(name) && error.contains(reason), "{error}");
    }
    let data = read(json!({"train_x": "vector.npy"}), folder.path()).unwrap();
    assert_eq!(training(&data).0, [1., 2., 3.]);
}

#[test]
fn an_array_of_texts_is_a_column_of_text_cells() {
    let folder = folder(&[(
        "a.npz",
        npz(&[
            ("X", matrix()),
            ("y", npy("|S4", "(2,)", b"low\0high")),
            ("gap", npy("|S4", "(2,)", b"low\0\0\0\0\0")),
        ]),
    )]);
    let config = |y: &str| {
        json!({
            "train_x": "a.npz", "train_x_params": {"key": "X"},
            "train_y": "a.npz", "train_y_params": {"key": y},
        })
    };
    let written = |text: &str| {
        std::fs::write(folder.path().join("y.csv"), text).unwrap();
        let config = json!({
            "train_x": "a.npz", "train_x_params": {"key": "X"},
            "train_y": "y.csv", "train_y_params": {"has_header": false},
        });
        read(config, folder.path())
    };
    let (data, table) = (
        read(config("y"), folder.path()).unwrap(),
        written("low\nhigh\n").unwrap(),
    );
    assert_eq!(training(&data), training(&table));
    assert_eq!(data.task_type, table.task_type);
    // An empty text is a missing cell, as in a text file.
    let data = read(config("gap"), folder.path()).unwrap();
    let targets = data.blocks["train"].y.as_ref().unwrap();
    assert_eq!(targets.validity, [true, false]);
    let error = read(
        json!({"train_y": "a.npz", "train_x": "a.npz"}),
        folder.path(),
    )
    .unwrap_err();
    assert!(error.contains("several arrays: X, y, gap"), "{error}");
}

#[test]
fn what_is_no_table_is_refused_with_its_name() {
    let above = ((1_i64 << 53) + 1).to_le_bytes();
    let folder = folder(&[
        ("objects.npy", npy("|O", "(1,)", &[])),
        ("complex.npy", npy("<c16", "(1, 1)", &[0; 16])),
        ("above.npy", npy("<i8", "(1, 1)", &above)),
        ("cube.npy", numbers("(1, 1, 2)", &[1., 2.])),
        ("infinite.npy", numbers("(1, 1)", &[f64::INFINITY])),
        ("gap.npy", numbers("(1, 2)", &[1., f64::NAN])),
        ("damaged.npy", b"no array".to_vec()),
        ("damaged.npz", b"no array".to_vec()),
        ("damaged.mat", vec![0; 30]),
        (
            "notes.npz",
            npz(&[("X", matrix()), ("t", npy("<c16", "(1,)", &[0; 16]))]),
        ),
    ]);
    for (name, reason) in [
        ("objects.npy", "|O is not read"),
        ("complex.npy", "complex numbers"),
        ("above.npy", "9007199254740993"),
        ("cube.npy", "one or two dimensions, not 3"),
        ("infinite.npy", "infinite"),
        ("gap.npy", "NA values detected"),
        ("damaged.npy", "NumPy"),
        ("damaged.npz", "NPZ"),
        ("damaged.mat", "damaged"),
    ] {
        let error = read(json!({"train_x": name}), folder.path()).unwrap_err();
        assert!(error.contains(reason), "{name}: {error}");
        assert!(name == "gap.npy" || error.contains(name), "{name}: {error}");
    }
    // The only array that can be read is the choice, and the other one says why it is not.
    let data = read(json!({"train_x": "notes.npz"}), folder.path()).unwrap();
    assert_eq!(data.blocks["train"].x[0].n_cols, 3);
    let chosen = json!({"train_x": "notes.npz", "train_x_params": {"key": "t"}});
    let error = read(chosen, folder.path()).unwrap_err();
    assert!(
        error.contains("array 't'") && error.contains("complex"),
        "{error}"
    );
}

#[test]
fn the_limits_of_the_host_bound_the_arrays() {
    let zeros = vec![0.0; 40_000];
    let folder = folder(&[("a.npz", npz(&[("X", numbers("(200, 200)", &zeros))]))]);
    let input = Input::Path(folder.path().join("a.npz").to_string_lossy().into_owned());
    let bounded =
        |limits: LoadLimits| load_assembled_with_limits(&input, None, None, limits).map(|_| ());
    bounded(LoadLimits::default()).unwrap();
    for (limits, label) in [
        (
            LoadLimits {
                max_decoded_file_bytes: 100_000,
                ..LoadLimits::default()
            },
            "decoded",
        ),
        (
            LoadLimits {
                max_columns: 199,
                ..LoadLimits::default()
            },
            "columns",
        ),
    ] {
        let error = bounded(limits).unwrap_err().to_string();
        assert!(
            error.contains("load limit exceeded") && error.contains(label),
            "{error}"
        );
    }
}

/// Another container with the extension of a text file.
#[test]
fn a_binary_file_is_not_read_as_text() {
    let folder = folder(&[("X.csv", matrix())]);
    let error = read_table(&folder.path().join("X.csv"), &Default::default()).unwrap_err();
    assert!(error.to_string().contains("binary"), "{error}");
    let error = read(
        json!({"train_x": "X.csv", "train_x_params": {"delimiter": ","}}),
        folder.path(),
    )
    .unwrap_err();
    assert!(
        error.contains("binary") && error.contains("X.csv"),
        "{error}"
    );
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
