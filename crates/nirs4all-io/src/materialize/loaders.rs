// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Tabular loaders — the facade's file-reading entry (ports the IO half of
//! `materialize/loaders.py`).
//!
//! The pure CSV-from-bytes decoder, NA policy, dtype inference and param merge
//! moved into `nirs4all-io-core` so the WASM binding can reach them. This module
//! keeps only the filesystem side: read a file, transparently decompress
//! `.gz`/`.zip`, then delegate to the shared core decoder. A single decoder thus
//! backs both the native (path) and the in-memory paths (D-R4).

use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
use arrow_array::types::{
    ArrowPrimitiveType, ArrowTemporalType, Date32Type, Date64Type, Float32Type, Float64Type,
    Int16Type, Int32Type, Int64Type, Int8Type, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt16Type, UInt32Type, UInt64Type, UInt8Type,
};
#[cfg(not(target_arch = "wasm32"))]
use arrow_array::{
    cast::AsArray, Array, BooleanArray, LargeStringArray, PrimitiveArray, RecordBatchReader,
    StringArray, StringViewArray,
};
#[cfg(not(target_arch = "wasm32"))]
use arrow_schema::{DataType, TimeUnit};
use nirs4all_formats::{
    builtin_probes, decode_xlsx_cells, probe_bytes, read_arrays, ArrayFile, ArrayFormat,
    ArrayValues, XlsxCellValue, XlsxDecodeError, XLSX_CELLS_OPERATION, XLSX_CELLS_VERSION,
};
#[cfg(not(target_arch = "wasm32"))]
use nirs4all_io_core::infer::table::{ColDtype, NumericKind};
use nirs4all_io_core::materialize::arrays::array_table;
use nirs4all_io_core::materialize::assemble::frame_with_params;
use nirs4all_io_core::materialize::envi::{envi_table_refusal, ENVI_CUBE_FORMAT};
#[cfg(not(target_arch = "wasm32"))]
use nirs4all_io_core::materialize::filters::{filter_columns, filtered_rows};
#[cfg(not(target_arch = "wasm32"))]
use nirs4all_io_core::materialize::join::concat_samples_with_limits;
#[cfg(not(target_arch = "wasm32"))]
use nirs4all_io_core::materialize::loaders::{apply_na_policy, refuse_unapplied_options};
use nirs4all_io_core::materialize::loaders::{
    read_sheet, read_table_bytes_with_limits, Sheet, SheetCell,
};
use nirs4all_io_core::spec::dataset_spec::LoadingParams;
use nirs4all_io_core::spec::SpecError;
#[cfg(not(target_arch = "wasm32"))]
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
#[cfg(not(target_arch = "wasm32"))]
use parquet::arrow::ProjectionMask;
use serde_json::Value;

use super::archive::is_archive;
pub(crate) use super::archive::is_packed;
#[cfg(not(target_arch = "wasm32"))]
use super::frame::Column;
use super::frame::{Cell, Frame};
use super::limits::{limit_error, LoadLimits, ReadBudget};

pub use nirs4all_io_core::materialize::loaders::{effective_params, LoadedTable};

fn check_envi_header(path: &Path, header: &Path, bytes: &[u8]) -> Result<(), SpecError> {
    if builtin_probes(bytes, header)
        .iter()
        .any(|candidate| candidate.format == ENVI_CUBE_FORMAT)
    {
        return Err(SpecError::new(envi_table_refusal(&path.to_string_lossy())));
    }
    Ok(())
}

/// Content of a file that is no archive, for the decoder of its extension.
pub(crate) fn read_source_bytes(
    path: &Path,
    budget: &mut ReadBudget,
) -> Result<Vec<u8>, SpecError> {
    if is_spreadsheet_path(path) || is_parquet_path(path) || is_array_path(path) {
        return budget.read_raw(path);
    }
    read_tabular_source_bytes(path, budget)
}

/// Read a tabular candidate, consulting the Formats registry for ENVI headers
/// before a binary payload can fall through to the delimited reader.
fn read_tabular_source_bytes(path: &Path, budget: &mut ReadBudget) -> Result<Vec<u8>, SpecError> {
    let ext = path.extension().and_then(|ext| ext.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("dat") || ext.eq_ignore_ascii_case("img") {
        for extension in ["hdr", "HDR"] {
            let header = path.with_extension(extension);
            match std::fs::metadata(&header) {
                Ok(metadata) if metadata.is_file() => {
                    let bytes = budget.read_raw(&header)?;
                    check_envi_header(path, &header, &bytes)?;
                    break;
                }
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(SpecError::new(format!(
                        "cannot inspect potential ENVI header '{}': {error}",
                        header.display()
                    )));
                }
            }
        }
    }
    let bytes = budget.read(path)?;
    check_tabular_bytes(path, &bytes)?;
    Ok(bytes)
}

/// Refuse a header that the delimited reader would take for a table.
fn check_tabular_bytes(path: &Path, bytes: &[u8]) -> Result<(), SpecError> {
    let ext = path.extension().and_then(|ext| ext.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("hdr") {
        check_envi_header(path, path, bytes)?;
    }
    Ok(())
}

pub(super) fn jcamp(path: &Path, bytes: &[u8]) -> bool {
    let ext = path.extension().and_then(|ext| ext.to_str()).unwrap_or("");
    ["dx", "jdx", "jcamp"]
        .iter()
        .any(|candidate| ext.eq_ignore_ascii_case(candidate))
        && probe_bytes(path, bytes)
            .iter()
            .any(|candidate| candidate.format == "jcamp-dx")
}

/// The member of an archive that `params` names, or the only one that can be
/// the data: its path (the archive, then the member) and its content. The caller
/// decodes it by its own extension.
pub(crate) fn read_archive_member(
    path: &Path,
    raw: &[u8],
    member: Option<&Value>,
    password: Option<&str>,
    budget: &mut ReadBudget,
) -> Result<(PathBuf, Vec<u8>), SpecError> {
    let (name, bytes) = budget.archive_member(path, raw, member, password)?;
    let entry = path.join(name);
    check_tabular_bytes(&entry, &bytes)?;
    Ok((entry, bytes))
}

/// The password of a `.zip` file. Nothing writes it in a message or in a dataset.
pub(crate) fn archive_password(params: &LoadingParams) -> Result<Option<String>, SpecError> {
    match params.format.values.get("password") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(password)) => Ok(Some(password.clone())),
        Some(Value::Number(password)) => Ok(Some(password.to_string())),
        Some(_) => Err(SpecError::new("loading.format.password must be a text")),
    }
}

pub(crate) fn is_parquet_path(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("parquet" | "pq")
    )
}

/// Spreadsheet workbooks read like the Python loader: `.xlsx`, `.xlsm`, `.xls`.
pub(crate) fn is_spreadsheet_path(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("xlsx" | "xlsm" | "xls")
    )
}

/// NumPy and MATLAB files: `.npy`, `.npz`, `.mat`.
pub(crate) fn is_array_path(path: &Path) -> bool {
    ArrayFormat::of(path).is_some()
}

/// The arrays of a NumPy or MATLAB file, which Formats decodes.
pub(crate) fn decode_arrays(
    path: &Path,
    raw: &[u8],
    budget: &mut ReadBudget,
) -> Result<ArrayFile, SpecError> {
    let file = read_arrays(path, raw, budget.decoded_allowance()).map_err(|error| {
        let reason = match error {
            nirs4all_formats::Error::InvalidRecord(reason) => reason,
            other => other.to_string(),
        };
        SpecError::new(format!("{}: {reason}", path.display()))
    })?;
    let size = |values: &ArrayValues| match values {
        ArrayValues::Numbers(numbers) => size_of_val(numbers.values.as_slice()),
        ArrayValues::Texts(texts) => texts
            .iter()
            .map(|text| size_of_val(text) + text.len())
            .sum(),
    };
    let values = file.arrays.iter().flat_map(|array| &array.values);
    budget.charge_decoded(values.map(|values| size(values) as u64).sum())?;
    Ok(file)
}

fn is_xls(path: &Path) -> bool {
    let extension = path.extension().and_then(|ext| ext.to_str());
    extension.is_some_and(|ext| ext.eq_ignore_ascii_case("xls"))
}

/// The sheets of a workbook of Excel 97 to 2003. A number without decimals is an integer, as in
/// a `.xlsx` file, and a date is its text.
fn decode_xls(
    path: &Path,
    raw: &[u8],
    budget: &mut ReadBudget,
) -> Result<Vec<Sheet<SheetCell>>, SpecError> {
    use calamine::{Data, Reader, Xls};
    let failed = |error: calamine::XlsError| {
        SpecError::new(format!(
            "spreadsheet read failed for {}: {error}",
            path.display()
        ))
    };
    let mut workbook: Xls<_> = Xls::new(std::io::Cursor::new(raw)).map_err(failed)?;
    let mut sheets = Vec::new();
    for name in workbook.sheet_names() {
        let cells = workbook.worksheet_range(&name).map_err(failed)?;
        let Some((height, width)) = cells.end().map(|(row, col)| (row + 1, col + 1)) else {
            sheets.push((name, Vec::new()));
            continue;
        };
        // An empty cell takes the memory of a full one.
        budget.charge_decoded(u64::from(height) * u64::from(width))?;
        let mut rows = vec![vec![SheetCell::Cell(Cell::Na); width as usize]; height as usize];
        let (top, left) = cells.start().unwrap_or_default();
        for (row, col, cell) in cells.used_cells() {
            let (row, col) = (row + top as usize, col + left as usize);
            rows[row][col] = match cell {
                Data::Int(value) => SheetCell::IntegerLexeme(value.to_string()),
                Data::Float(value) if value.fract() == 0.0 && value.abs() < 1e15 => {
                    SheetCell::IntegerLexeme(format!("{value}"))
                }
                Data::Float(value) => SheetCell::Cell(Cell::Float(*value)),
                Data::String(text) | Data::DateTimeIso(text) | Data::DurationIso(text) => {
                    SheetCell::Cell(Cell::Str(text.clone()))
                }
                Data::Bool(value) => SheetCell::Cell(Cell::Bool(*value)),
                Data::DateTime(date) => SheetCell::Cell(match date.as_datetime() {
                    Some(date) => Cell::Str(date.to_string()),
                    None => Cell::Float(date.as_f64()),
                }),
                Data::Error(_) | Data::Empty => SheetCell::Cell(Cell::Na),
            };
        }
        sheets.push((name, rows));
    }
    Ok(sheets)
}

/// Decode physical cells through Formats, retaining IO's sparse-grid guard.
pub(crate) fn decode_workbook(
    path: &Path,
    raw: &[u8],
    budget: &mut ReadBudget,
) -> Result<Vec<Sheet<SheetCell>>, SpecError> {
    if is_xls(path) {
        return decode_xls(path, raw, budget);
    }
    let workbook =
        decode_xlsx_cells(raw, &path.to_string_lossy(), budget.xlsx_limits()).map_err(|error| {
            match error {
                XlsxDecodeError::Limit { label, maximum } => limit_error(label, maximum),
                error => SpecError::new(format!(
                    "spreadsheet read failed for {}: {error}",
                    path.display()
                )),
            }
        })?;
    check_xlsx_profile(path, &workbook.operation, workbook.version)?;
    let decoded = workbook.usage.archive_decoded_bytes;
    let total = workbook
        .usage
        .total_decoded_bytes()
        .ok_or_else(|| limit_error("decoded bytes overflow", budget.decoded_allowance()))?;
    budget.charge_decoded(total)?;
    let mut sheets = Vec::with_capacity(workbook.sheets.len());
    for sheet in workbook.sheets {
        let Some(extent) = sheet.used_extent else {
            sheets.push((sheet.name, Vec::new()));
            continue;
        };
        let (height, width) = (extent.height, extent.width);
        if height.saturating_mul(width) > decoded {
            return Err(SpecError::new(format!(
                "worksheet '{}' spans {height} x {width} cells, more than the {decoded} bytes it was decoded from; refusing a sparse sheet that would amplify memory", sheet.name
            )));
        }
        let mut rows = vec![vec![SheetCell::Cell(Cell::Na); width as usize]; height as usize];
        for cell in sheet.cells {
            let (row, col) = cell.position;
            if u64::from(row) >= height || u64::from(col) >= width {
                continue;
            }
            rows[row as usize][col as usize] = project_xlsx_cell(cell.value);
        }
        sheets.push((sheet.name, rows));
    }
    Ok(sheets)
}

fn project_xlsx_cell(value: XlsxCellValue) -> SheetCell {
    match value {
        XlsxCellValue::IntegerLexeme { token } => SheetCell::IntegerLexeme(token),
        XlsxCellValue::Float64 { bits, token } => SheetCell::Float64 { bits, token },
        XlsxCellValue::Text(text) => SheetCell::Cell(Cell::Str(text)),
        XlsxCellValue::Bool(value) => SheetCell::Cell(Cell::Bool(value)),
        XlsxCellValue::Empty | XlsxCellValue::Error(_) => SheetCell::Cell(Cell::Na),
        XlsxCellValue::Date {
            serial_bits,
            token,
            rendered,
            ..
        } => {
            if let Some(text) = rendered {
                return SheetCell::Cell(Cell::Str(text));
            }
            let serial = f64::from_bits(serial_bits);
            let digits = token.strip_prefix(['+', '-']).unwrap_or(&token);
            if serial.abs() >= 9_007_199_254_740_992.0
                && !digits.is_empty()
                && digits.bytes().all(|byte| byte.is_ascii_digit())
            {
                // An unavailable date rendering cannot make a rounded serial
                // authoritative over its physical integer token.
                SheetCell::IntegerLexeme(token)
            } else {
                SheetCell::Cell(Cell::Float(serial))
            }
        }
    }
}

fn check_xlsx_profile(path: &Path, operation: &str, version: u32) -> Result<(), SpecError> {
    if operation != XLSX_CELLS_OPERATION || version != XLSX_CELLS_VERSION {
        return Err(SpecError::new(format!(
            "spreadsheet read failed for {}: unsupported typed-cell operation or version",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod xlsx_profile_tests {
    use super::*;

    #[test]
    fn date_mapping_uses_rendering_or_original_serial_bits() {
        use nirs4all_formats::XlsxDateKind;
        let date = |rendered| XlsxCellValue::Date {
            kind: XlsxDateKind::DateTime,
            serial_bits: (-0.0_f64).to_bits(),
            token: "-0".into(),
            epoch_1904: true,
            rendered,
        };
        assert!(
            matches!(project_xlsx_cell(date(Some("1904-01-01 00:00:00".into()))), SheetCell::Cell(Cell::Str(value)) if value == "1904-01-01 00:00:00")
        );
        assert!(
            matches!(project_xlsx_cell(date(None)), SheetCell::Cell(Cell::Float(value)) if value.to_bits() == (-0.0_f64).to_bits())
        );
        assert!(matches!(
            project_xlsx_cell(XlsxCellValue::Error("#N/A".into())),
            SheetCell::Cell(Cell::Na)
        ));
    }

    #[test]
    fn rejects_unknown_operation_and_version_before_mapping() {
        let path = Path::new("profile.xlsx");
        assert!(check_xlsx_profile(path, XLSX_CELLS_OPERATION, XLSX_CELLS_VERSION).is_ok());
        for (operation, version) in [
            ("unknown", XLSX_CELLS_VERSION),
            (XLSX_CELLS_OPERATION, XLSX_CELLS_VERSION + 1),
        ] {
            let error = check_xlsx_profile(path, operation, version).unwrap_err();
            assert!(error
                .message
                .contains("profile.xlsx: unsupported typed-cell operation or version"));
        }
    }

    #[test]
    fn workbook_budget_is_cumulative_and_charged_once() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spectra_refs.xlsx");
        let bytes = std::fs::read(&path).unwrap();
        let workbook = decode_xlsx_cells(
            &bytes,
            "spectra_refs.xlsx",
            nirs4all_formats::XlsxDecodeLimits::unlimited(),
        )
        .unwrap();
        let decoded = workbook.usage.total_decoded_bytes().unwrap();
        let limits = LoadLimits {
            max_files: 2,
            max_file_bytes: bytes.len() as u64,
            max_total_bytes: 2 * bytes.len() as u64,
            max_decoded_file_bytes: decoded,
            max_decoded_total_bytes: 2 * decoded,
            ..LoadLimits::default()
        };
        let read = |budget: &mut ReadBudget| {
            let raw = budget.read_raw(&path)?;
            decode_workbook(&path, &raw, budget)
        };
        let mut budget = ReadBudget::new(limits).unwrap();
        read(&mut budget).unwrap();
        read(&mut budget).unwrap();
        assert!(read(&mut budget).unwrap_err().message.contains("max_files"));
        for constrained in [
            LoadLimits {
                max_total_bytes: 2 * bytes.len() as u64 - 1,
                ..limits
            },
            LoadLimits {
                max_decoded_total_bytes: 2 * decoded - 1,
                ..limits
            },
        ] {
            let mut budget = ReadBudget::new(constrained).unwrap();
            read(&mut budget).unwrap();
            assert!(read(&mut budget).is_err());
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parquet_header_unit(params: &LoadingParams) -> String {
    params
        .header_unit
        .map(|unit| unit.value().to_string())
        .unwrap_or_else(|| "text".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn parquet_requested_columns(params: &LoadingParams) -> Result<Option<Vec<String>>, SpecError> {
    match params.format.values.get("columns") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) => Ok(Some(vec![name.clone()])),
        Some(Value::Array(values)) => values
            .iter()
            .map(|value| {
                value.as_str().map(str::to_string).ok_or_else(|| {
                    SpecError::new(
                        "parquet loading.format.columns must be a string or a list of strings",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
        Some(_) => Err(SpecError::new(
            "parquet loading.format.columns must be a string or a list of strings",
        )),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn unsupported_parquet_type(name: &str, data_type: &DataType) -> SpecError {
    SpecError::new(format!(
        "parquet column '{name}' has unsupported type {data_type}; supported types are bool, signed/unsigned integers within i64 range, float32/float64, utf8 strings, dates, timestamps, categories of these, and null"
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn downcast_array<'a, T: 'static>(name: &str, array: &'a dyn Array) -> Result<&'a T, SpecError> {
    array.as_any().downcast_ref::<T>().ok_or_else(|| {
        SpecError::new(format!(
            "parquet column '{name}' reported type {} but Arrow array downcast failed",
            array.data_type()
        ))
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn append_integer_cells<T>(
    name: &str,
    array: &dyn Array,
    cells: &mut Vec<Cell>,
) -> Result<(), SpecError>
where
    T: ArrowPrimitiveType,
    T::Native: TryInto<i64> + Copy + std::fmt::Display,
{
    let array = downcast_array::<PrimitiveArray<T>>(name, array)?;
    for row in 0..array.len() {
        if array.is_null(row) {
            cells.push(Cell::Na);
        } else {
            let raw = array.value(row);
            let value = raw.try_into().map_err(|_| {
                SpecError::new(format!(
                    "parquet column '{name}' contains integer value {raw} outside i64 range"
                ))
            })?;
            cells.push(Cell::Int(value));
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn append_float_cells<T>(
    name: &str,
    array: &dyn Array,
    cells: &mut Vec<Cell>,
) -> Result<(), SpecError>
where
    T: ArrowPrimitiveType,
    T::Native: Into<f64> + Copy,
{
    let array = downcast_array::<PrimitiveArray<T>>(name, array)?;
    for row in 0..array.len() {
        cells.push(if array.is_null(row) {
            Cell::Float(f64::NAN)
        } else {
            Cell::Float(array.value(row).into())
        });
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn append_bool_cells(
    name: &str,
    array: &dyn Array,
    cells: &mut Vec<Cell>,
) -> Result<(), SpecError> {
    let array = downcast_array::<BooleanArray>(name, array)?;
    for row in 0..array.len() {
        cells.push(if array.is_null(row) {
            Cell::Na
        } else {
            Cell::Bool(array.value(row))
        });
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn append_string_array<F>(
    array_len: usize,
    is_null: impl Fn(usize) -> bool,
    value: F,
    cells: &mut Vec<Cell>,
) where
    F: Fn(usize) -> String,
{
    for row in 0..array_len {
        cells.push(if is_null(row) {
            Cell::Na
        } else {
            Cell::Str(value(row))
        });
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn append_array_cells(
    name: &str,
    array: &dyn Array,
    cells: &mut Vec<Cell>,
) -> Result<(), SpecError> {
    match array.data_type() {
        DataType::Null => {
            cells.extend(std::iter::repeat_n(Cell::Na, array.len()));
            Ok(())
        }
        DataType::Boolean => append_bool_cells(name, array, cells),
        DataType::Int8 => append_integer_cells::<Int8Type>(name, array, cells),
        DataType::Int16 => append_integer_cells::<Int16Type>(name, array, cells),
        DataType::Int32 => append_integer_cells::<Int32Type>(name, array, cells),
        DataType::Int64 => append_integer_cells::<Int64Type>(name, array, cells),
        DataType::UInt8 => append_integer_cells::<UInt8Type>(name, array, cells),
        DataType::UInt16 => append_integer_cells::<UInt16Type>(name, array, cells),
        DataType::UInt32 => append_integer_cells::<UInt32Type>(name, array, cells),
        DataType::UInt64 => append_integer_cells::<UInt64Type>(name, array, cells),
        DataType::Float32 => append_float_cells::<Float32Type>(name, array, cells),
        DataType::Float64 => append_float_cells::<Float64Type>(name, array, cells),
        DataType::Utf8 => {
            let array = downcast_array::<StringArray>(name, array)?;
            append_string_array(
                array.len(),
                |row| array.is_null(row),
                |row| array.value(row).to_string(),
                cells,
            );
            Ok(())
        }
        DataType::LargeUtf8 => {
            let array = downcast_array::<LargeStringArray>(name, array)?;
            append_string_array(
                array.len(),
                |row| array.is_null(row),
                |row| array.value(row).to_string(),
                cells,
            );
            Ok(())
        }
        DataType::Utf8View => {
            let array = downcast_array::<StringViewArray>(name, array)?;
            append_string_array(
                array.len(),
                |row| array.is_null(row),
                |row| array.value(row).to_string(),
                cells,
            );
            Ok(())
        }
        // A pandas `category` or an R factor: the cells are its labels.
        DataType::Dictionary(_, _) => {
            let dictionary = array.as_any_dictionary();
            let mut labels = Vec::with_capacity(dictionary.values().len());
            append_array_cells(name, dictionary.values().as_ref(), &mut labels)?;
            let keys = dictionary.normalized_keys().into_iter().enumerate();
            cells.extend(keys.map(|(row, key)| {
                let label = labels.get(key).filter(|_| !array.is_null(row));
                label.cloned().unwrap_or(Cell::Na)
            }));
            Ok(())
        }
        DataType::Date32 => append_date_cells::<Date32Type>(name, array, cells),
        DataType::Date64 => append_date_cells::<Date64Type>(name, array, cells),
        DataType::Timestamp(TimeUnit::Second, _) => {
            append_date_cells::<TimestampSecondType>(name, array, cells)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            append_date_cells::<TimestampMillisecondType>(name, array, cells)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            append_date_cells::<TimestampMicrosecondType>(name, array, cells)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            append_date_cells::<TimestampNanosecondType>(name, array, cells)
        }
        other => Err(unsupported_parquet_type(name, other)),
    }
}

/// Dates as texts, as in a workbook: `2024-01-31 00:00:00`. The time of a column with a time zone
/// is the one of UTC.
#[cfg(not(target_arch = "wasm32"))]
fn append_date_cells<T>(
    name: &str,
    array: &dyn Array,
    cells: &mut Vec<Cell>,
) -> Result<(), SpecError>
where
    T: ArrowTemporalType,
    i64: From<T::Native>,
{
    let array = downcast_array::<PrimitiveArray<T>>(name, array)?;
    for row in 0..array.len() {
        let date = array.value_as_datetime(row).filter(|_| !array.is_null(row));
        cells.push(match date {
            Some(date) => Cell::Str(date.to_string()),
            None if array.is_null(row) => Cell::Na,
            None => {
                return Err(SpecError::new(format!(
                    "parquet column '{name}' has a date out of range on row {row}"
                )))
            }
        });
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn column_from_parquet_cells(
    name: &str,
    data_type: &DataType,
    cells: Vec<Cell>,
) -> Result<Column, SpecError> {
    if let DataType::Dictionary(_, labels) = data_type {
        let mut column = column_from_parquet_cells(name, labels, cells)?;
        column.source_dtype = Some("category".into());
        return Ok(column);
    }
    let mut column = match data_type {
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Null
        | DataType::Date32
        | DataType::Date64
        | DataType::Timestamp(_, _) => {
            // Preserve loaded text/null cells without applying numeric NA promotion.
            let mut column = Column::from_cells(name, Vec::new());
            column.values = cells;
            column.dtype = ColDtype::String;
            column.numeric_kind = NumericKind::NonNumeric;
            Ok(column)
        }
        DataType::Boolean => Ok(Column::from_cells(name, cells)),
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float32
        | DataType::Float64 => Ok(Column::from_cells(name, cells)),
        other => Err(unsupported_parquet_type(name, other)),
    }?;
    column.source_dtype = Some(
        match data_type {
            DataType::Float32 => "float32",
            DataType::Float64 => "float64",
            DataType::Int8 => "int8",
            DataType::Int16 => "int16",
            DataType::Int32 => "int32",
            DataType::Int64 => "int64",
            DataType::UInt8 => "uint8",
            DataType::UInt16 => "uint16",
            DataType::UInt32 => "uint32",
            DataType::UInt64 => "uint64",
            DataType::Boolean => "bool",
            _ => "object",
        }
        .to_owned(),
    );
    Ok(column)
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_parquet(
    path: &Path,
    raw: Vec<u8>,
    params: &LoadingParams,
    budget: &mut ReadBudget,
) -> Result<Frame, SpecError> {
    let mut builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(raw))
        .map_err(|e| SpecError::new(format!("parquet open failed for {}: {e}", path.display())))?;

    let requested = parquet_requested_columns(params)?.or_else(|| {
        // pandas stores the row names of a table without a name for them in such a column.
        let names = builder.schema().fields().iter().map(|field| field.name());
        let (index, data): (Vec<_>, Vec<_>) =
            names.partition(|name| name.starts_with("__index_level_"));
        let hidden = !index.is_empty() && !data.is_empty();
        hidden.then(|| data.into_iter().cloned().collect())
    });
    let chosen = requested.clone();
    let filters = filter_columns(params)?;
    let requested = requested.map(|mut columns| {
        columns.extend(filters);
        let mut seen = std::collections::HashSet::new();
        columns.retain(|column| seen.insert(column.clone()));
        columns
    });
    let rows = u64::try_from(builder.metadata().file_metadata().num_rows())
        .map_err(|_| SpecError::new("negative parquet row count"))?;
    let columns = requested
        .as_ref()
        .map_or(builder.schema().fields().len(), Vec::len) as u64;
    budget.limits.tabular().check_shape(rows, columns)?;
    let mut decoded = 0u64;
    for group in builder.metadata().row_groups() {
        for column in group.columns() {
            if requested.as_ref().is_some_and(|names| {
                !column
                    .column_path()
                    .parts()
                    .first()
                    .is_some_and(|name| names.contains(name))
            }) {
                continue;
            }
            let size = u64::try_from(column.uncompressed_size())
                .map_err(|_| SpecError::new("negative parquet uncompressed size"))?;
            decoded = decoded.checked_add(size).ok_or_else(|| {
                limit_error("parquet decoded bytes overflow", budget.decoded_allowance())
            })?;
            if decoded > budget.decoded_allowance() {
                return Err(limit_error(
                    "parquet decoded bytes",
                    budget.decoded_allowance(),
                ));
            }
        }
    }

    if let Some(columns) = &requested {
        let available: Vec<String> = builder
            .schema()
            .fields()
            .iter()
            .map(|field| field.name().to_string())
            .collect();
        let indices = columns
            .iter()
            .map(|name| {
                available
                    .iter()
                    .position(|field| field == name)
                    .ok_or_else(|| {
                        SpecError::new(format!(
                            "parquet column '{name}' not found in {} (available: {available:?})",
                            path.display()
                        ))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let projection = ProjectionMask::roots(builder.parquet_schema(), indices);
        builder = builder.with_projection(projection);
    }

    let mut reader = builder
        .build()
        .map_err(|e| SpecError::new(format!("parquet read failed for {}: {e}", path.display())))?;
    let schema = reader.schema();
    let fields: Vec<(String, DataType)> = schema
        .fields()
        .iter()
        .map(|field| (field.name().to_string(), field.data_type().clone()))
        .collect();
    let mut cells_by_column: Vec<Vec<Cell>> = fields.iter().map(|_| Vec::new()).collect();
    let mut n_rows = 0usize;
    let mut actual_bytes = 0u64;

    for batch in &mut reader {
        let batch = batch.map_err(|e| {
            SpecError::new(format!("parquet read failed for {}: {e}", path.display()))
        })?;
        if batch.num_columns() != fields.len() {
            return Err(SpecError::new(format!(
                "parquet read failed for {}: expected {} columns, got {}",
                path.display(),
                fields.len(),
                batch.num_columns()
            )));
        }
        n_rows = n_rows
            .checked_add(batch.num_rows())
            .ok_or_else(|| limit_error("parquet rows overflow", budget.limits.max_rows))?;
        budget
            .limits
            .tabular()
            .check_shape(n_rows as u64, fields.len() as u64)?;
        actual_bytes = actual_bytes
            .checked_add(batch.get_array_memory_size() as u64)
            .ok_or_else(|| {
                limit_error("parquet decoded bytes overflow", budget.decoded_allowance())
            })?;
        if actual_bytes > budget.decoded_allowance() {
            return Err(limit_error(
                "parquet decoded bytes",
                budget.decoded_allowance(),
            ));
        }
        for (idx, cells) in cells_by_column.iter_mut().enumerate() {
            append_array_cells(&fields[idx].0, batch.column(idx).as_ref(), cells)?;
        }
    }

    let columns = fields
        .into_iter()
        .zip(cells_by_column)
        .map(|((name, data_type), cells)| column_from_parquet_cells(&name, &data_type, cells))
        .collect::<Result<Vec<_>, _>>()?;
    let mut frame = Frame {
        columns,
        n_rows,
        header_unit: parquet_header_unit(params),
        numbered: false,
        counted: false,
        joined: None,
    };
    if let Some(rows) = filtered_rows(&frame, params)? {
        frame = rows;
    }
    if let Some(columns) = chosen {
        frame = frame.select(&columns);
    }
    refuse_unapplied_options(params, &frame.columns, "Parquet files")?;
    budget.charge_decoded(actual_bytes.max(decoded))?;
    Ok(frame)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn decode_parquet_columns(
    path: &Path,
    raw: Vec<u8>,
    columns: Option<&[String]>,
    budget: &mut ReadBudget,
) -> Result<Frame, SpecError> {
    let mut params = LoadingParams::default();
    if let Some(columns) = columns {
        params.format.values.insert(
            "columns".into(),
            Value::Array(columns.iter().cloned().map(Value::from).collect()),
        );
    }
    decode_parquet(path, raw, &params, budget)
}

/// The Parquet files of a folder and of its subfolders, in the order of their names. As in pyarrow,
/// a name that begins with `_` or `.` holds no data.
#[cfg(not(target_arch = "wasm32"))]
fn parquet_files(folder: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    let mut paths: Vec<PathBuf> = entries.map(|entry| entry.path()).collect();
    paths.retain(|path| {
        let name = path.file_name().unwrap_or_default();
        !name.to_string_lossy().starts_with(['_', '.'])
    });
    paths.sort();
    let files = paths.into_iter().flat_map(|path| {
        if path.is_dir() {
            parquet_files(&path)
        } else {
            Vec::from_iter(is_parquet_path(&path).then_some(path))
        }
    });
    files.collect()
}

/// A name of a partition, where `%20` stands for a space.
#[cfg(not(target_arch = "wasm32"))]
fn partition_text(text: &str) -> String {
    let mut bytes = Vec::new();
    let mut rest = text;
    while let Some((before, after)) = rest.split_once('%') {
        bytes.extend_from_slice(before.as_bytes());
        match after.get(..2).map(|code| u8::from_str_radix(code, 16)) {
            Some(Ok(byte)) => {
                bytes.push(byte);
                rest = &after[2..];
            }
            _ => {
                bytes.push(b'%');
                rest = after;
            }
        }
    }
    bytes.extend_from_slice(rest.as_bytes());
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The table of a folder of Parquet files, or `None` if the path is no such folder. Each subfolder
/// `site=A` gives its value to a column of the rows below it, after the columns of the files.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn decode_parquet_folder(
    folder: &Path,
    columns: Option<&[String]>,
    budget: &mut ReadBudget,
) -> Result<Option<Frame>, SpecError> {
    let files = parquet_files(folder);
    let refused = |detail: String| {
        SpecError::new(format!(
            "folder '{}' of Parquet files: {detail}",
            folder.display()
        ))
    };
    let mut frames: Vec<Frame> = Vec::with_capacity(files.len());
    let mut partitions: Vec<String> = Vec::new();
    for file in &files {
        let inside = file.strip_prefix(folder).unwrap_or(file);
        let names = inside.parent().into_iter().flat_map(Path::iter);
        let names = names.map(|name| name.to_string_lossy());
        let parts: Vec<(String, Option<String>)> = names
            .filter_map(|name| {
                let (column, value) = name.split_once('=')?;
                let given = value != "__HIVE_DEFAULT_PARTITION__";
                Some((partition_text(column), given.then(|| partition_text(value))))
            })
            .collect();
        partitions = parts.iter().map(|(column, _)| column.clone()).collect();
        let stored = columns.map(|columns| {
            let columns = columns.iter().filter(|name| !partitions.contains(name));
            columns.cloned().collect::<Vec<_>>()
        });
        let raw = budget.read_raw(file)?;
        let mut frame = decode_parquet_columns(file, raw, stored.as_deref(), budget)?;
        for (column, value) in parts {
            if frame.has_column(&column) {
                return Err(refused(format!("'{column}' is a column and a subfolder")));
            }
            let cells = std::iter::repeat_n(value, frame.n_rows);
            frame.columns.push(Column::text(&column, cells));
        }
        let first = frames.first().unwrap_or(&frame);
        if first.column_names() != frame.column_names() {
            return Err(refused(format!(
                "'{}' has the columns {:?}, and '{}' has {:?}",
                files[0].display(),
                first.column_names(),
                file.display(),
                frame.column_names()
            )));
        }
        frames.push(frame);
    }
    if frames.is_empty() {
        return Ok(None);
    }
    let names = vec![String::new(); frames.len()];
    let limits = Some(budget.limits.tabular());
    let (mut table, _, _) = concat_samples_with_limits(&frames, &names, limits)?;
    for column in &mut table.columns {
        if partitions.contains(&column.name) {
            // `01` is a name, and `1` a number.
            let number = |cell: &Cell| match cell {
                Cell::Str(text) => {
                    let number = text.parse::<i64>().ok()?;
                    (number.to_string() == *text).then_some(Cell::Int(number))
                }
                cell => Some(cell.clone()),
            };
            let numbers: Option<Vec<Cell>> = column.values.iter().map(number).collect();
            if let Some(numbers) = numbers {
                *column = Column::from_cells(&column.name, numbers);
            }
        }
    }
    Ok(Some(table))
}

/// Without a reader of Parquet, no folder is a table.
#[cfg(target_arch = "wasm32")]
pub(crate) fn decode_parquet_folder(
    _folder: &Path,
    _columns: Option<&[String]>,
    _budget: &mut ReadBudget,
) -> Result<Option<Frame>, SpecError> {
    Ok(None)
}

/// Read a tabular file into a [`Frame`]: a spreadsheet worksheet, a Parquet
/// table, or bytes (+ gzip/zip) run through the shared core CSV decoder.
/// numpy/vendor readers land with the broader load path; until then other
/// extensions fall back to CSV (nirs4all's own fallback).
pub fn read_table(path: &Path, params: &LoadingParams) -> Result<Frame, SpecError> {
    read_table_with_limits(path, params, LoadLimits::default())
}

/// The bytes of a table and the path that names its format: those of the member of an archive.
pub(crate) fn table_bytes(
    path: &Path,
    params: &LoadingParams,
    budget: &mut ReadBudget,
) -> Result<(PathBuf, Vec<u8>), SpecError> {
    if !is_archive(path) {
        return Ok((path.to_path_buf(), read_source_bytes(path, budget)?));
    }
    let raw = budget.read_archive(path)?;
    let member = params.format.values.get("member");
    let password = archive_password(params)?;
    read_archive_member(path, &raw, member, password.as_deref(), budget)
}

/// Read one table with explicit host budgets (including gzip/ZIP/Parquet).
pub fn read_table_with_limits(
    path: &Path,
    params: &LoadingParams,
    limits: LoadLimits,
) -> Result<Frame, SpecError> {
    let mut budget = ReadBudget::new(limits)?;
    let (path, bytes) = table_bytes(path, params, &mut budget)?;
    if jcamp(&path, &bytes) {
        return Err(SpecError::new(format!(
            "JCAMP-DX spectrum '{}' requires the decoded-record path; read it with nirs4all-formats and supply the named records",
            path.display()
        )));
    }
    if is_spreadsheet_path(&path) {
        let sheets = decode_workbook(&path, &bytes, &mut budget)?;
        return read_sheet(&sheets, params, Some(limits.tabular()));
    }
    #[cfg(not(target_arch = "wasm32"))]
    if is_parquet_path(&path) {
        let frame = decode_parquet(&path, bytes, params, &mut budget)?;
        return apply_na_policy(&frame, &params.na);
    }
    if is_array_path(&path) {
        let file = decode_arrays(&path, &bytes, &mut budget)?;
        let table = array_table(
            &file,
            &path.to_string_lossy(),
            params,
            false,
            Some(limits.tabular()),
        )?;
        return frame_with_params(&table, params);
    }
    read_table_bytes_with_limits(&bytes, params, limits.tabular())
        .map_err(|e| SpecError::new(format!("{} in {}", e.message, path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{ArrayRef, Float64Array, Int64Array, StringArray, Time32SecondArray};
    use arrow_schema::{Field, Schema};
    use nirs4all_io_core::infer::table::NumericKind;
    use nirs4all_io_core::spec::dataset_spec::NaConfig;
    use nirs4all_io_core::spec::enums::{FillMethod, NaPolicy};
    use parquet::arrow::arrow_writer::ArrowWriter;
    use std::io::Write;
    use std::sync::Arc;

    fn write(dir: &Path, name: &str, content: &str) -> std::path::PathBuf {
        let p = dir.join(name);
        std::fs::File::create(&p)
            .unwrap()
            .write_all(content.as_bytes())
            .unwrap();
        p
    }

    fn write_parquet(path: &Path, batch: arrow_array::RecordBatch) {
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    #[test]
    fn reads_combined_float_columns() {
        let tmp = tempfile::tempdir().unwrap();
        let mut text = String::from("1000;1005;protein\n");
        for y in ["12.5", "8.3", "15.1"] {
            text.push_str(&format!("0.40;1.30;{y}\n"));
        }
        let p = write(tmp.path(), "data.csv", &text);
        let params = LoadingParams {
            delimiter: Some(";".into()),
            has_header: Some(true),
            ..Default::default()
        };
        let t = read_table(&p, &params).unwrap();
        assert_eq!(t.column_names(), vec!["1000", "1005", "protein"]);
        assert_eq!(t.dtype_labels(), vec!["numeric", "numeric", "numeric"]);
        let prof = t.to_table_profile();
        assert_eq!(prof.column("1000").unwrap().nunique_with_na, 1);
        assert!(prof.column("protein").unwrap().is_unique);
        assert!(prof.column("protein").unwrap().is_float_dtype());
        assert_eq!(t.numeric_column_f64("protein"), vec![12.5, 8.3, 15.1]);
    }

    #[test]
    fn int_column_stays_nonfloat() {
        let tmp = tempfile::tempdir().unwrap();
        let p = write(tmp.path(), "ids.csv", "id;v\n1;0.5\n2;0.6\n");
        let params = LoadingParams {
            delimiter: Some(";".into()),
            has_header: Some(true),
            ..Default::default()
        };
        let prof = read_table(&p, &params).unwrap().to_table_profile();
        let idc = prof.column("id").unwrap();
        assert_eq!(idc.numeric_kind, NumericKind::NonFloatNumeric);
        assert!(!idc.is_float_dtype());
        assert!(idc.is_numeric_dtype());
        assert_eq!(idc.str_values, vec!["1", "2"]);
    }

    #[test]
    fn reads_gzip_csv() {
        use flate2::write::GzEncoder;
        use flate2::Compression;
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("X.csv.gz");
        let mut enc = GzEncoder::new(std::fs::File::create(&p).unwrap(), Compression::default());
        enc.write_all(b"1000;1005\n0.4;1.3\n0.5;1.2\n").unwrap();
        enc.finish().unwrap();
        let params = LoadingParams {
            delimiter: Some(";".into()),
            has_header: Some(true),
            ..Default::default()
        };
        let t = read_table(&p, &params).unwrap();
        assert_eq!(t.column_names(), vec!["1000", "1005"]);
        assert_eq!(t.n_rows, 2);
        assert_eq!(t.numeric_column_f64("1000"), vec![0.4, 0.5]);
    }

    #[test]
    fn reads_parquet_basic_scalar_columns() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("data.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("flag", DataType::Boolean, false),
            Field::new("id", DataType::Int64, false),
            Field::new("y", DataType::Float64, false),
            Field::new("label", DataType::Utf8, false),
        ]));
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(BooleanArray::from(vec![true, false, true])) as ArrayRef,
                Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                Arc::new(Float64Array::from(vec![1.5, 2.5, 3.25])) as ArrayRef,
                Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef,
            ],
        )
        .unwrap();
        write_parquet(&p, batch);

        let table = read_table(&p, &LoadingParams::default()).unwrap();

        assert_eq!(table.column_names(), vec!["flag", "id", "y", "label"]);
        assert_eq!(
            table.dtype_labels(),
            vec!["bool", "numeric", "numeric", "string"]
        );
        assert_eq!(table.str_column("flag"), vec!["True", "False", "True"]);
        let flag = table.numeric_column_f64("flag");
        assert_eq!(flag[0], 1.0);
        assert_eq!(flag[1], 0.0);
        assert_eq!(flag[2], 1.0);
        assert_eq!(table.numeric_column_f64("id"), vec![1.0, 2.0, 3.0]);
        assert_eq!(table.numeric_column_f64("y"), vec![1.5, 2.5, 3.25]);
        assert_eq!(table.str_column("label"), vec!["a", "b", "c"]);
    }

    #[test]
    fn reads_real_zstd_parquet_without_changing_scalar_rows() {
        use parquet::basic::{Compression, ZstdLevel};
        use parquet::file::properties::WriterProperties;
        use parquet::file::reader::{FileReader, SerializedFileReader};
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("safe-zstd.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("y", DataType::Float64, false)]));
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![Arc::new(Float64Array::from(vec![1.5, 2.5, 3.25])) as ArrayRef],
        )
        .unwrap();
        let properties = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::default()))
            .build();
        let mut writer = ArrowWriter::try_new(
            std::fs::File::create(&path).unwrap(),
            batch.schema(),
            Some(properties),
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let reader = SerializedFileReader::new(std::fs::File::open(&path).unwrap()).unwrap();
        for group in reader.metadata().row_groups() {
            for column in group.columns() {
                assert!(matches!(column.compression(), Compression::ZSTD(_)));
            }
        }
        let frame = read_table(&path, &LoadingParams::default()).unwrap();
        assert_eq!(frame.numeric_column_f64("y"), vec![1.5, 2.5, 3.25]);
    }

    #[test]
    fn the_row_names_of_pandas_are_not_a_column() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("X.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("1000", DataType::Float64, false),
            Field::new("__index_level_0__", DataType::Utf8, false),
        ]));
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Float64Array::from(vec![0.5, 1.5])) as ArrayRef,
                Arc::new(StringArray::from(vec!["s0", "s1"])) as ArrayRef,
            ],
        )
        .unwrap();
        write_parquet(&path, batch);
        let frame = read_table(&path, &LoadingParams::default()).unwrap();
        assert_eq!(frame.column_names(), ["1000"]);
    }

    #[test]
    fn reads_parquet_projected_columns_in_requested_order() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("data.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("label", DataType::Utf8, false),
        ]));
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
            ],
        )
        .unwrap();
        write_parquet(&p, batch);
        let mut params = LoadingParams::default();
        params
            .format
            .values
            .insert("columns".into(), serde_json::json!(["label", "id"]));

        let table = read_table(&p, &params).unwrap();

        assert_eq!(table.column_names(), vec!["label", "id"]);
        assert_eq!(table.str_column("label"), vec!["a", "b"]);
        assert_eq!(table.numeric_column_f64("id"), vec![1.0, 2.0]);
    }

    #[test]
    fn reads_parquet_nullable_columns_with_na_policy() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("data.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Float64, false),
            Field::new("b", DataType::Float64, true),
        ]));
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Float64Array::from(vec![Some(1.0), Some(2.0)])) as ArrayRef,
                Arc::new(Float64Array::from(vec![None, Some(3.0)])) as ArrayRef,
            ],
        )
        .unwrap();
        write_parquet(&p, batch);

        let mut params = LoadingParams {
            na: NaConfig {
                policy: NaPolicy::Replace,
                fill_method: Some(FillMethod::Value),
                fill_value: serde_json::json!(7.0),
                ..Default::default()
            },
            ..Default::default()
        };
        let replaced = read_table(&p, &params).unwrap();
        assert_eq!(replaced.numeric_column_f64("b"), vec![7.0, 3.0]);

        params.na = NaConfig {
            policy: NaPolicy::RemoveSample,
            ..Default::default()
        };
        let filtered = read_table(&p, &params).unwrap();
        assert_eq!(filtered.n_rows, 1);
        assert_eq!(filtered.numeric_column_f64("a"), vec![2.0]);
    }

    #[test]
    fn unsupported_parquet_type_errors_explicitly() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("times.parquet");
        let time = DataType::Time32(TimeUnit::Second);
        let schema = Arc::new(Schema::new(vec![Field::new("time", time, false)]));
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![Arc::new(Time32SecondArray::from(vec![1, 2])) as ArrayRef],
        )
        .unwrap();
        write_parquet(&p, batch);

        let err = read_table(&p, &LoadingParams::default()).unwrap_err();

        assert!(err
            .message
            .contains("parquet column 'time' has unsupported type Time32"));
    }
}
