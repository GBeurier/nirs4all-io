// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later

use nirs4all_io::materialize::{read_envi_cube_region, CubeWindow, EnviCubeDType, LoadLimits};

const HEADER: &str = "ENVI
file type = ENVI Standard
samples = 3
lines = 2
bands = 2
interleave = bip
data type = 4
byte order = 0
data ignore value = -9999
bbl = {1, 0}
data gain values = {2, 3}
data offset values = {100, 200}
reflectance scale factor = 10000
wavelength = {710, 700}
wavelength units = Nanometers
map info = {UTM, 1, 1, 500000, 4600000, 10, 10, 31, North, WGS-84, units=Meters}
data file = pixels.bin
";

#[test]
fn region_preserves_exact_storage_wavelength_order_and_missing_voxels() {
    let dir = tempfile::tempdir().unwrap();
    let hdr = dir.path().join("scene.hdr");
    let data = dir.path().join("pixels.bin");
    std::fs::write(&hdr, HEADER).unwrap();
    let values = [
        8.0_f32, 9.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 0.0, -9999.0, -0.0, 2.5,
    ];
    std::fs::write(
        data,
        values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();

    let window = CubeWindow::new(1, Some(2), 1, Some(3));
    let cube = read_envi_cube_region(&hdr, window.clone(), LoadLimits::default()).unwrap();
    assert_eq!(cube.shape, [1, 2, 2]);
    assert_eq!(cube.origin, [1, 1]);
    assert_eq!(cube.dtype, EnviCubeDType::F32);
    assert_eq!(
        cube.values,
        [0.0_f32, 0.0, -0.0, 2.5]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(cube.validity, [1, 0, 1, 1]);
    assert_eq!(cube.rows.values, [1.0]);
    assert_eq!(cube.columns.values, [1.0, 2.0]);
    assert_eq!(cube.bands.values, [710.0, 700.0]);
    assert_eq!(cube.bands.unit, "nm");
    assert_eq!(cube.metadata["envi"]["data_type"], 4);
    assert_eq!(cube.metadata["envi"]["bbl"], serde_json::json!([1, 0]));
    assert!(cube.metadata["envi"]["map_info_parsed"].is_object());
    let calibration = &cube.metadata["io_envi_calibration"];
    assert_eq!(
        calibration["data_gain_values"],
        serde_json::json!([2.0, 3.0])
    );
    assert_eq!(
        calibration["data_offset_values"],
        serde_json::json!([100.0, 200.0])
    );
    assert_eq!(calibration["reflectance_scale_factor"], 10_000.0);
    assert_eq!(cube.provenance.format, "envi-standard-cube");
    assert_eq!(cube.provenance.sources.len(), 2);

    let limits = LoadLimits {
        max_cells: 3,
        ..LoadLimits::default()
    };
    assert!(read_envi_cube_region(&hdr, window, limits)
        .unwrap_err()
        .message
        .contains("load limit exceeded"));
    assert!(read_envi_cube_region(
        &hdr,
        CubeWindow::new(1, Some(3), 0, None),
        LoadLimits::default()
    )
    .unwrap_err()
    .message
    .contains("row window 1..3 is outside 0..2"));
}

#[test]
fn region_masks_integer_ignore_value_independently_of_band_quality() {
    let dir = tempfile::tempdir().unwrap();
    let hdr = dir.path().join("ignored.hdr");
    std::fs::write(&hdr, include_bytes!("fixtures/envi-integer-ignore.hdr")).unwrap();
    std::fs::write(dir.path().join("ignored.dat"), [0, 255, 42, 7]).unwrap();

    let cube = read_envi_cube_region(
        &hdr,
        CubeWindow::new(0, Some(1), 0, Some(2)),
        LoadLimits::default(),
    )
    .unwrap();
    assert_eq!(cube.dtype, EnviCubeDType::U8);
    assert_eq!(cube.shape, [1, 2, 2]);
    assert_eq!(cube.values, [0, 0, 42, 7]);
    assert_eq!(cube.validity, [1, 0, 1, 1]);
    assert_eq!(cube.metadata["envi"]["data_ignore_value"], 255);
    assert_eq!(cube.metadata["envi"]["bbl"], serde_json::json!([1, 0]));
}

#[test]
fn region_refuses_nonrepresentable_i64_voxels() {
    let dir = tempfile::tempdir().unwrap();
    let hdr = dir.path().join("scene.hdr");
    std::fs::write(&hdr, HEADER.replace("data type = 4", "data type = 14")).unwrap();
    std::fs::write(
        dir.path().join("pixels.bin"),
        [9_007_199_254_740_993_i64; 12]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let error = read_envi_cube_region(
        &hdr,
        CubeWindow::new(0, None, 0, None),
        LoadLimits::default(),
    )
    .unwrap_err();
    assert!(
        error
            .message
            .contains("cannot be represented exactly as f64"),
        "unexpected ENVI refusal: {}",
        error.message
    );
}

#[test]
fn region_refuses_invalid_missing_sentinel_and_outside_companion() {
    let dir = tempfile::tempdir().unwrap();
    let scene = dir.path().join("scene");
    std::fs::create_dir(&scene).unwrap();
    let hdr = scene.join("scene.hdr");
    std::fs::write(&hdr, HEADER.replace("pixels.bin", "../pixels.bin")).unwrap();
    std::fs::write(dir.path().join("pixels.bin"), [0; 48]).unwrap();
    let read = || {
        read_envi_cube_region(
            &hdr,
            CubeWindow::new(0, None, 0, None),
            LoadLimits::default(),
        )
    };
    assert!(read()
        .unwrap_err()
        .message
        .contains("inside the header directory"));
    std::fs::write(&hdr, HEADER.replace("-9999", "invalid")).unwrap();
    std::fs::write(scene.join("pixels.bin"), [0; 48]).unwrap();
    assert!(read()
        .unwrap_err()
        .message
        .contains("data ignore value is invalid"));
}
