// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Host-selected resource budgets, deliberately separate from DatasetSpec.

use std::io::Read;
use std::path::Path;

use nirs4all_io_core::materialize::TabularReadLimits;
use nirs4all_io_core::spec::SpecError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use zip::result::ZipError;

use super::archive::{is_archive, is_bzip2, is_gzip, is_xz, is_zip, select_entry, tar_files};

/// Compatibility-oriented ceilings, not a promise that the host has enough RAM.
/// Application hosts should tighten them; trusted batch hosts may raise each
/// field or explicitly select [`Self::unlimited`]. Never read limits from data.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoadLimits {
    pub max_file_bytes: u64,
    pub max_total_bytes: u64,
    pub max_decoded_file_bytes: u64,
    pub max_decoded_total_bytes: u64,
    pub max_files: u64,
    pub max_record_bytes: u64,
    pub max_field_bytes: u64,
    pub max_rows: u64,
    pub max_columns: u64,
    pub max_cells: u64,
}

impl Default for LoadLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 2 << 30,
            max_total_bytes: 8 << 30,
            max_decoded_file_bytes: 4 << 30,
            max_decoded_total_bytes: 16 << 30,
            max_files: 100_000,
            max_record_bytes: 64 << 20,
            max_field_bytes: 16 << 20,
            max_rows: 10_000_000,
            max_columns: 1_000_000,
            max_cells: 1 << 30,
        }
    }
}

impl LoadLimits {
    /// Explicit opt-out for trusted inputs; integer overflow checks still apply.
    pub const fn unlimited() -> Self {
        Self {
            max_file_bytes: u64::MAX,
            max_total_bytes: u64::MAX,
            max_decoded_file_bytes: u64::MAX,
            max_decoded_total_bytes: u64::MAX,
            max_files: u64::MAX,
            max_record_bytes: u64::MAX,
            max_field_bytes: u64::MAX,
            max_rows: u64::MAX,
            max_columns: u64::MAX,
            max_cells: u64::MAX,
        }
    }

    /// Parse a host options object, or the explicit string `"unlimited"`.
    pub fn from_value(value: &serde_json::Value) -> Result<Self, SpecError> {
        let limits = if value.as_str() == Some("unlimited") {
            Self::unlimited()
        } else {
            serde_json::from_value(value.clone())
                .map_err(|error| SpecError::new(format!("invalid load limits: {error}")))?
        };
        limits.validate()?;
        Ok(limits)
    }

    pub fn validate(self) -> Result<(), SpecError> {
        if [
            self.max_file_bytes,
            self.max_total_bytes,
            self.max_decoded_file_bytes,
            self.max_decoded_total_bytes,
            self.max_files,
            self.max_record_bytes,
            self.max_field_bytes,
            self.max_rows,
            self.max_columns,
            self.max_cells,
        ]
        .contains(&0)
        {
            return Err(SpecError::new("load limits must be greater than zero"));
        }
        Ok(())
    }

    /// Admit all the host's tables before it copies the first buffer.
    pub fn check_table_shapes(self, shapes: &[(u64, u64)]) -> Result<(), SpecError> {
        if shapes.len() as u64 > self.max_files {
            return Err(limit_error("memory sources", self.max_files));
        }
        let mut left = self.max_cells;
        for &(rows, width) in shapes {
            self.tabular().check_shape(rows, width)?;
            left = left
                .checked_sub(rows * width)
                .ok_or_else(|| limit_error("memory cells", self.max_cells))?;
        }
        Ok(())
    }

    /// The largest field, record, table and total decoded sizes so far.
    pub fn check_table_bytes(
        self,
        field: u64,
        record: u64,
        table: u64,
        total: u64,
    ) -> Result<(), SpecError> {
        for (size, maximum, label) in [
            (field, self.max_field_bytes, "memory field"),
            (record, self.max_record_bytes, "memory record"),
            (table, self.max_decoded_file_bytes, "memory source"),
            (total, self.max_decoded_total_bytes, "memory payload"),
        ] {
            if size > maximum {
                return Err(limit_error(label, maximum));
            }
        }
        Ok(())
    }

    pub fn tabular(self) -> TabularReadLimits {
        TabularReadLimits::new(
            self.max_record_bytes,
            self.max_field_bytes,
            self.max_rows,
            self.max_columns,
            self.max_cells,
        )
    }
}

/// One accounting scope for config, source/variation, index and fold reads.
pub(crate) struct ReadBudget {
    pub limits: LoadLimits,
    pub supplied: std::sync::Arc<std::collections::HashMap<std::path::PathBuf, Vec<u8>>>,
    total: u64,
    decoded: u64,
    files: u64,
}

impl ReadBudget {
    pub fn new(limits: LoadLimits) -> Result<Self, SpecError> {
        limits.validate()?;
        Ok(Self {
            limits,
            supplied: Default::default(),
            total: 0,
            decoded: 0,
            files: 0,
        })
    }

    pub fn read_raw(&mut self, path: &Path) -> Result<Vec<u8>, SpecError> {
        self.read_raw_with_allowance(path, u64::MAX)
    }

    fn read_raw_with_allowance(
        &mut self,
        path: &Path,
        additional: u64,
    ) -> Result<Vec<u8>, SpecError> {
        // A browser has only the bytes that it gives. Emscripten (WebR) has files.
        let no_files = cfg!(target_arch = "wasm32") && !cfg!(target_os = "emscripten");
        if !self.supplied.is_empty() || no_files {
            let supplied = self.supplied.clone();
            let bytes = supplied
                .get(path)
                .ok_or_else(|| SpecError::new(format!("there is no file `{}`", path.display())))?;
            self.charge_supplied_file(bytes.len() as u64)?;
            return Ok(bytes.clone());
        }
        self.read_bounded_file(path, additional, || std::fs::File::open(path))
    }

    pub(super) fn read_bounded_file(
        &mut self,
        path: &Path,
        additional: u64,
        open: impl FnOnce() -> std::io::Result<std::fs::File>,
    ) -> Result<Vec<u8>, SpecError> {
        let (file, allowance, _) = self.open_bounded_file(path, additional, open)?;
        let bytes = read_bounded(file, allowance, "file/total bytes")?;
        self.total += bytes.len() as u64;
        self.files += 1;
        Ok(bytes)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn open_range_file(
        &mut self,
        path: &Path,
        open: impl FnOnce() -> std::io::Result<std::fs::File>,
    ) -> Result<std::fs::File, SpecError> {
        let (file, _, len) = self.open_bounded_file(path, u64::MAX, open)?;
        self.files += 1;
        self.total += len;
        Ok(file)
    }

    pub(crate) fn charge_supplied_file(&mut self, len: u64) -> Result<(), SpecError> {
        if self.files >= self.limits.max_files {
            return Err(limit_error("max_files", self.limits.max_files));
        }
        let allowance = self
            .limits
            .max_file_bytes
            .min(self.limits.max_total_bytes.saturating_sub(self.total));
        if len > allowance {
            return Err(limit_error("file/total bytes", allowance));
        }
        self.files += 1;
        self.total += len;
        Ok(())
    }

    fn open_bounded_file(
        &self,
        path: &Path,
        additional: u64,
        open: impl FnOnce() -> std::io::Result<std::fs::File>,
    ) -> Result<(std::fs::File, u64, u64), SpecError> {
        if self.files >= self.limits.max_files {
            return Err(limit_error("max_files", self.limits.max_files));
        }
        let file = open()
            .map_err(|e| SpecError::new(format!("file not found: {} ({e})", path.display())))?;
        let metadata = file
            .metadata()
            .map_err(|e| SpecError::new(format!("cannot inspect {}: {e}", path.display())))?;
        if !metadata.is_file() {
            return Err(SpecError::new(format!(
                "input is not a regular file: {}",
                path.display()
            )));
        }
        let allowance = self
            .limits
            .max_file_bytes
            .min(self.limits.max_total_bytes.saturating_sub(self.total))
            .min(additional);
        if metadata.len() > allowance {
            return Err(limit_error("file/total bytes", allowance));
        }
        Ok((file, allowance, metadata.len()))
    }

    pub fn decoded_allowance(&self) -> u64 {
        self.limits.max_decoded_file_bytes.min(
            self.limits
                .max_decoded_total_bytes
                .saturating_sub(self.decoded),
        )
    }

    pub fn xlsx_limits(&self) -> nirs4all_formats::XlsxDecodeLimits {
        nirs4all_formats::XlsxDecodeLimits {
            max_decoded_file_bytes: self.limits.max_decoded_file_bytes,
            decoded_allowance: self.decoded_allowance(),
        }
    }

    pub fn charge_decoded(&mut self, bytes: u64) -> Result<(), SpecError> {
        if bytes > self.decoded_allowance() {
            return Err(limit_error(
                "decoded file/total bytes",
                self.decoded_allowance(),
            ));
        }
        self.decoded = self.decoded.checked_add(bytes).ok_or_else(|| {
            limit_error(
                "decoded bytes overflow",
                self.limits.max_decoded_total_bytes,
            )
        })?;
        Ok(())
    }

    pub fn read(&mut self, path: &Path) -> Result<Vec<u8>, SpecError> {
        if is_archive(path) {
            let raw = self.read_archive(path)?;
            return Ok(self.archive_member(path, &raw, None, None)?.1);
        }
        let bytes = self.read_decompressed(path)?;
        self.charge_decoded(bytes.len() as u64)?;
        Ok(bytes)
    }

    /// The content of an archive, for [`archive_member`](Self::archive_member).
    pub fn read_archive(&mut self, path: &Path) -> Result<Vec<u8>, SpecError> {
        if is_zip(path) {
            return self.read_raw(path);
        }
        self.read_decompressed(path)
    }

    fn read_decompressed(&mut self, path: &Path) -> Result<Vec<u8>, SpecError> {
        let compressed = is_gzip(path) || is_bzip2(path) || is_xz(path);
        let raw = self.read_raw_with_allowance(
            path,
            if compressed {
                u64::MAX
            } else {
                self.decoded_allowance()
            },
        )?;
        if is_gzip(path) {
            let content = flate2::read::GzDecoder::new(raw.as_slice());
            return read_bounded(content, self.decoded_allowance(), "gzip decoded bytes");
        }
        if is_bzip2(path) {
            let content = bzip2::read::MultiBzDecoder::new(raw.as_slice());
            return read_bounded(content, self.decoded_allowance(), "bzip2 decoded bytes");
        }
        if is_xz(path) {
            return self.unpack_xz(path, &raw);
        }
        Ok(raw)
    }

    fn unpack_xz(&self, path: &Path, raw: &[u8]) -> Result<Vec<u8>, SpecError> {
        let mut bytes = Bounded {
            bytes: Vec::new(),
            maximum: self.decoded_allowance(),
            full: false,
        };
        let unpacked = lzma_rs::xz_decompress(&mut std::io::Cursor::new(raw), &mut bytes);
        if bytes.full {
            return Err(limit_error("xz decoded bytes", bytes.maximum));
        }
        unpacked.map_err(|error| {
            SpecError::new(format!("xz read failed for {}: {error:?}", path.display()))
        })?;
        Ok(bytes.bytes)
    }

    /// Name and content of the entry of an archive that `member` names, or of
    /// the only one that can be the data. `raw` is the archive that
    /// [`read_archive`](Self::read_archive) read from `path`.
    pub fn archive_member(
        &mut self,
        path: &Path,
        raw: &[u8],
        member: Option<&Value>,
        password: Option<&str>,
    ) -> Result<(String, Vec<u8>), SpecError> {
        if !is_zip(path) {
            let (mut names, contents): (Vec<_>, Vec<_>) = tar_files(path, raw)?.into_iter().unzip();
            let index = select_entry(path, &names, member)?;
            self.charge_decoded(contents[index].len() as u64)?;
            return Ok((names.swap_remove(index), contents[index].to_vec()));
        }
        let mut archive = zip::ZipArchive::new(std::io::Cursor::new(raw))
            .map_err(|e| SpecError::new(format!("zip open failed for {}: {e}", path.display())))?;
        let mut names: Vec<String> = archive
            .file_names()
            .map(|name| name.map(Into::into))
            .collect::<Result<_, _>>()
            .map_err(|e| SpecError::new(format!("zip open failed for {}: {e}", path.display())))?;
        let index = select_entry(path, &names, member)?;
        let entry = match password {
            Some(password) => archive.by_index_decrypt(index, password.as_bytes()),
            None => archive.by_index(index),
        };
        let entry = entry.map_err(|error| {
            let path = path.display();
            SpecError::new(match error {
                ZipError::UnsupportedArchive(ZipError::PASSWORD_REQUIRED) => {
                    format!("'{path}' is protected: declare the loading parameter `password`")
                }
                ZipError::UnsupportedArchive(reason) if reason.starts_with("AES") => {
                    format!("'{path}' has the AES protection, which is not read: extract it first")
                }
                ZipError::InvalidPassword => format!("the `password` does not open '{path}'"),
                error => format!("zip entry read failed for {path}: {error}"),
            })
        })?;
        if entry.size() > self.decoded_allowance() {
            return Err(limit_error("zip decoded bytes", self.decoded_allowance()));
        }
        let encrypted = entry.encrypted();
        let bytes = read_bounded(entry, self.decoded_allowance(), "zip decoded bytes").map_err(
            // The check of the format lets one wrong password in 256 begin to read.
            |error| match encrypted && !error.message.starts_with("load limit") {
                true => SpecError::new(format!(
                    "the `password` does not open '{}', or the file is damaged",
                    path.display()
                )),
                false => error,
            },
        )?;
        self.charge_decoded(bytes.len() as u64)?;
        Ok((names.swap_remove(index), bytes))
    }
}

/// The output of a decompression, up to a length.
struct Bounded {
    bytes: Vec<u8>,
    maximum: u64,
    full: bool,
}

impl std::io::Write for Bounded {
    fn write(&mut self, more: &[u8]) -> std::io::Result<usize> {
        self.full |= (self.bytes.len() + more.len()) as u64 > self.maximum;
        if self.full {
            return Err(std::io::Error::other(
                "the content is longer than the limit",
            ));
        }
        self.bytes
            .try_reserve(more.len())
            .map_err(std::io::Error::other)?;
        self.bytes.extend_from_slice(more);
        Ok(more.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) fn limit_error(label: &str, maximum: u64) -> SpecError {
    SpecError::new(format!("load limit exceeded: {label} (maximum {maximum}); raise host limits explicitly for trusted larger inputs"))
}

/// Read only up to the allowed payload plus one byte; reserve in small fallible
/// increments rather than trusting a declared size or allocating the ceiling.
fn read_bounded(reader: impl Read, maximum: u64, label: &str) -> Result<Vec<u8>, SpecError> {
    let mut reader = reader.take(maximum.saturating_add(1));
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let count = reader
            .read(&mut chunk)
            .map_err(|e| SpecError::new(format!("{label} read failed: {e}")))?;
        if count == 0 {
            break;
        }
        let next = bytes
            .len()
            .checked_add(count)
            .ok_or_else(|| limit_error(label, maximum))?;
        if next as u64 > maximum {
            return Err(limit_error(label, maximum));
        }
        bytes
            .try_reserve(count)
            .map_err(|e| SpecError::new(format!("input allocation failed: {e}")))?;
        bytes.extend_from_slice(&chunk[..count]);
    }
    Ok(bytes)
}
