// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Public API: `to_spec` (ports `api.py`'s `to_spec`).
//!
//! `to_spec` normalizes any non-in-memory input into a `(DatasetSpec, base_dir)`
//! pair: a spec dict (alias-normalized), a JSON or YAML config file, a directory
//! (convention-matched), a single file, or a file list (absolute inputs).
//! `load` (materialize → SpectroDataset) lands with the materialize path.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
use cap_std::ambient_authority;
#[cfg(not(target_arch = "wasm32"))]
use cap_std::fs::Dir;
use nirs4all_io_core::conventions::{assignments_to_spec_dict, match_items, resolve_profiles};
use nirs4all_io_core::infer::describe::proposed_decimal as proposed_decimal_bytes;
use nirs4all_io_core::infer::identity::{configure_generated_keys, refuse_generated_identity};
use nirs4all_io_core::infer::plan::DatasetPlan;
use nirs4all_io_core::materialize::loaders::{
    undeclared_delimiter, DelimiterVerdict, DELIMITER_SAMPLE_BYTES,
};
use nirs4all_io_core::materialize::InMemorySource;
#[cfg(not(target_arch = "wasm32"))]
use nirs4all_io_core::materialize::{
    assemble_in_memory_with_tabular_limits, parse_fold_str, SourcePayload, TabularReadLimits,
};
use nirs4all_io_core::spec::dataset_spec::LoadingParams;
use nirs4all_io_core::spec::normalize::{apply_key_aliases, canonical_key, complete_folder_spec};
use nirs4all_io_core::spec::{
    normalize_to_spec_dict, role_tagged_config_to_spec, validate_spec, DatasetSpec, SpecError,
};
#[cfg(not(target_arch = "wasm32"))]
use same_file::Handle;
use serde_json::{json, Value};

use crate::materialize::assemble::assemble_with_budget;
#[cfg(not(target_arch = "wasm32"))]
use crate::materialize::fold_file_format;
use crate::materialize::limits::ReadBudget;
use crate::materialize::AssembledDataset;
pub use crate::materialize::LoadLimits;
use crate::read_dataset::{absolute, configuration, configuration_suffix};
use crate::resolve::resolve_path;

const DEFAULT_CONVENTIONS: &[&str] = &["nirs4all-classic"];

/// Per-file and aggregate byte budgets for the product-facing role adapter.
pub const MAX_ROLE_TAGGED_FILE_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_ROLE_TAGGED_TOTAL_BYTES: u64 = 512 * 1024 * 1024;

/// Host-selected read budgets for role-tagged dataset materialization.
///
/// Custom limits can only tighten the compatibility defaults. This keeps the
/// adapter bounded even when a host constructs the limits from user-facing
/// configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoleTaggedReadLimits {
    max_file_bytes: u64,
    max_total_bytes: u64,
    max_record_bytes: u64,
    max_field_bytes: u64,
    max_rows: u64,
    max_columns: u64,
    max_cells: u64,
}

impl RoleTaggedReadLimits {
    /// Build tighter read budgets for a product host.
    pub fn new(
        max_file_bytes: u64,
        max_total_bytes: u64,
        max_record_bytes: u64,
        max_field_bytes: u64,
        max_rows: u64,
        max_columns: u64,
        max_cells: u64,
    ) -> Result<Self, SpecError> {
        if [
            max_file_bytes,
            max_total_bytes,
            max_record_bytes,
            max_field_bytes,
            max_rows,
            max_columns,
            max_cells,
        ]
        .contains(&0)
        {
            return Err(SpecError::new(
                "role-tagged read limits must be greater than zero",
            ));
        }
        if max_file_bytes > max_total_bytes {
            return Err(SpecError::new(
                "role-tagged per-file read limit cannot exceed the aggregate limit",
            ));
        }
        if max_file_bytes > MAX_ROLE_TAGGED_FILE_BYTES
            || max_total_bytes > MAX_ROLE_TAGGED_TOTAL_BYTES
        {
            return Err(SpecError::new(format!(
                "role-tagged read limits cannot exceed the compatibility ceilings of {MAX_ROLE_TAGGED_FILE_BYTES} bytes per file and {MAX_ROLE_TAGGED_TOTAL_BYTES} bytes total"
            )));
        }
        if max_record_bytes > max_file_bytes || max_field_bytes > max_record_bytes {
            return Err(SpecError::new(
                "role-tagged field limit must not exceed the record limit, and the record limit must not exceed the file limit",
            ));
        }
        Ok(Self {
            max_file_bytes,
            max_total_bytes,
            max_record_bytes,
            max_field_bytes,
            max_rows,
            max_columns,
            max_cells,
        })
    }

    /// Maximum bytes accepted from one opened file handle.
    pub const fn max_file_bytes(self) -> u64 {
        self.max_file_bytes
    }

    /// Maximum bytes accepted across all opened file handles.
    pub const fn max_total_bytes(self) -> u64 {
        self.max_total_bytes
    }

    pub const fn max_record_bytes(self) -> u64 {
        self.max_record_bytes
    }

    pub const fn max_field_bytes(self) -> u64 {
        self.max_field_bytes
    }

    pub const fn max_rows(self) -> u64 {
        self.max_rows
    }

    pub const fn max_columns(self) -> u64 {
        self.max_columns
    }

    pub const fn max_cells(self) -> u64 {
        self.max_cells
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn tabular(self) -> TabularReadLimits {
        TabularReadLimits::new(
            self.max_record_bytes,
            self.max_field_bytes,
            self.max_rows,
            self.max_columns,
            self.max_cells,
        )
    }
}

impl Default for RoleTaggedReadLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: MAX_ROLE_TAGGED_FILE_BYTES,
            max_total_bytes: MAX_ROLE_TAGGED_TOTAL_BYTES,
            max_record_bytes: u64::MAX,
            max_field_bytes: u64::MAX,
            max_rows: u64::MAX,
            max_columns: u64::MAX,
            max_cells: u64::MAX,
        }
    }
}

/// A non-in-memory input form for `to_spec`.
pub enum Input {
    /// A spec/config dict (alias-normalized).
    Spec(Value),
    /// A path: directory, single file, or `.json`/`.yaml` config file.
    Path(String),
    /// A file whose relative references use the supplied folder.
    PathBeside(String, PathBuf),
    /// A file list / globs (resolved to absolute inputs).
    Paths(Vec<String>),
}

fn file_stem(name: &str) -> String {
    match name.rfind('.') {
        Some(idx) if idx > 0 => name[..idx].to_string(),
        _ => name.to_string(),
    }
}

fn conv_refs(conventions: Option<&[String]>) -> Vec<String> {
    match conventions {
        Some(c) if !c.is_empty() => c.to_vec(),
        _ => DEFAULT_CONVENTIONS.iter().map(|s| s.to_string()).collect(),
    }
}

/// Normalize an input into a `(DatasetSpec, base_dir)` pair.
pub fn to_spec(
    input: &Input,
    conventions: Option<&[String]>,
    name: Option<&str>,
) -> Result<(DatasetSpec, PathBuf), SpecError> {
    to_spec_with_budget(
        input,
        conventions,
        name,
        &mut ReadBudget::new(LoadLimits::default())?,
    )
}

/// The folder that a configuration names instead of files.
fn folder_of(config: &Value) -> Option<String> {
    let config = apply_key_aliases(config.as_object()?);
    let folder = config
        .get("folder")
        .filter(|_| !config.contains_key("sources"));
    Some(folder?.as_str()?.to_string())
}

/// [`to_spec`] of a configuration file that the caller has read from `base`: a
/// relative `folder` is beside that file.
pub fn to_spec_beside(
    config: &Value,
    base: &Path,
    conventions: Option<&[String]>,
    name: Option<&str>,
) -> Result<DatasetSpec, SpecError> {
    let budget = &mut ReadBudget::new(LoadLimits::default())?;
    let (spec, _) = if folder_of(config).is_some() {
        folder_spec(config, base, conventions, name, budget)?
    } else {
        to_spec_with_budget(&Input::Spec(config.clone()), conventions, name, budget)?
    };
    Ok(spec)
}

/// Scan the folder of a configuration, then apply the other keys. The paths of the
/// result have the folder in them.
fn folder_spec(
    config: &Value,
    base: &Path,
    conventions: Option<&[String]>,
    name: Option<&str>,
    budget: &mut ReadBudget,
) -> Result<(DatasetSpec, PathBuf), SpecError> {
    let config = apply_key_aliases(config.as_object().expect("a mapping"));
    let folder = base.join(config["folder"].as_str().unwrap_or_default());
    if !folder.is_dir() {
        return Err(SpecError::new(format!(
            "folder '{}' does not exist",
            folder.display()
        )));
    }
    let (spec, folder) = to_spec_path(&folder.to_string_lossy(), None, conventions, name, budget)?;
    let mut spec = spec.to_value();
    let inside = |file: &str| Value::from(folder.join(file).to_string_lossy());
    for source in spec["sources"].as_array_mut().into_iter().flatten() {
        match &mut source["input"] {
            Value::Array(files) => files
                .iter_mut()
                .for_each(|file| *file = inside(file.as_str().unwrap_or_default())),
            file => *file = inside(file.as_str().unwrap_or_default()),
        }
    }
    if let Some(file) = spec["folds"]["file"].as_str().map(inside) {
        spec["folds"]["file"] = file;
    }
    complete_folder_spec(&mut spec, &config)?;
    if let Some(name) = name {
        spec["name"] = name.into();
    }
    Ok((DatasetSpec::from_value(&spec)?, PathBuf::from(".")))
}

pub(crate) fn to_spec_with_budget(
    input: &Input,
    conventions: Option<&[String]>,
    name: Option<&str>,
    budget: &mut ReadBudget,
) -> Result<(DatasetSpec, PathBuf), SpecError> {
    if budget.supplied.is_empty() {
        admit_automatic_input(input, budget.limits)?;
    }
    match input {
        Input::Spec(v) if folder_of(v).is_some() => {
            folder_spec(v, Path::new("."), conventions, name, budget)
        }
        Input::Spec(v) => {
            let mut spec = DatasetSpec::from_value(&normalize_to_spec_dict(v)?)?;
            if let Some(n) = name {
                spec.name = Some(n.to_string());
            }
            Ok((spec, PathBuf::from(".")))
        }
        Input::Path(p) => to_spec_path(p, None, conventions, name, budget),
        Input::PathBeside(p, base) => to_spec_path(p, Some(base), conventions, name, budget),
        Input::Paths(ps) => to_spec_paths(ps, conventions, name, budget),
    }
}

/// Materialize `input` into a target-agnostic [`AssembledDataset`]
/// (`load(..., target="assembled")`). The `SpectroDataset` target is a
/// binding-only adapter and lands with the bindings.
pub fn load_assembled(
    input: &Input,
    conventions: Option<&[String]>,
    name: Option<&str>,
) -> Result<AssembledDataset, SpecError> {
    load_assembled_with_limits(input, conventions, name, LoadLimits::default())
}

/// Materialize using explicit host budgets, shared by all file reads in a load.
pub fn load_assembled_with_limits(
    input: &Input,
    conventions: Option<&[String]>,
    name: Option<&str>,
    limits: LoadLimits,
) -> Result<AssembledDataset, SpecError> {
    let mut budget = ReadBudget::new(limits)?;
    let (spec, base) = checked_spec(input, conventions, name, &mut budget)?;
    assemble_with_budget(&spec, &base, &mut budget)
}

/// Materialize an input and package it using one read budget and storage policy.
pub fn load_package_with_limits_and_storage(
    input: &Input,
    conventions: Option<&[String]>,
    name: Option<&str>,
    limits: LoadLimits,
    options: &nirs4all_io_core::materialize::NumericStorageOptions,
) -> Result<nirs4all_io_core::materialize::DatasetPackage, SpecError> {
    load_package_with_tables(input, conventions, name, limits, options, vec![])
}

/// As [`load_package_with_limits_and_storage`], with tables that the host already
/// holds. An input with the name of one of them reads the table and no file.
pub fn load_package_with_tables(
    input: &Input,
    conventions: Option<&[String]>,
    name: Option<&str>,
    limits: LoadLimits,
    options: &nirs4all_io_core::materialize::NumericStorageOptions,
    tables: Vec<InMemorySource>,
) -> Result<nirs4all_io_core::materialize::DatasetPackage, SpecError> {
    let mut budget = ReadBudget::new(limits)?;
    let (spec, base) = checked_spec(input, conventions, name, &mut budget)?;
    package_of(&spec, &base, &mut budget, options, tables)
}

fn checked_spec(
    input: &Input,
    conventions: Option<&[String]>,
    name: Option<&str>,
    budget: &mut ReadBudget,
) -> Result<(DatasetSpec, PathBuf), SpecError> {
    let (spec, base) = to_spec_with_budget(input, conventions, name, budget)?;
    validate_spec(&spec)?;
    check_generated_identity(input, &spec, &base, budget.limits)?;
    Ok((spec, base))
}

fn package_of(
    spec: &DatasetSpec,
    base: &Path,
    budget: &mut ReadBudget,
    options: &nirs4all_io_core::materialize::NumericStorageOptions,
    tables: Vec<InMemorySource>,
) -> Result<nirs4all_io_core::materialize::DatasetPackage, SpecError> {
    let mut read = spec.clone();
    keep_missing_cells(&mut read, &tables);
    crate::materialize::assemble::package_with_budget_and_storage(
        &read, base, budget, options, tables,
    )
}

/// Keep the missing cells of the tables in memory, unless the configuration declares a policy.
/// Their name is `<key>`.
pub(crate) fn keep_missing_cells(spec: &mut DatasetSpec, tables: &[InMemorySource]) {
    use nirs4all_io_core::spec::enums::NaPolicy;

    if spec.params.na.policy != NaPolicy::Auto {
        return;
    }
    let names = tables.iter().map(|table| table.name.as_str());
    let names = names
        .filter(|name| name.starts_with('<'))
        .collect::<Vec<_>>();
    let is_table = |input: &Value| names.iter().any(|name| input == name);
    for source in &mut spec.sources {
        let given = source
            .input
            .as_array()
            .map_or(is_table(&source.input), |all| all.iter().any(is_table));
        if given && source.params.na.policy == NaPolicy::Auto {
            source.params.na.policy = NaPolicy::Ignore;
        }
    }
}

/// The rows of a dataset and one matrix for each source, from files, a configuration or
/// `tables` of the host. [`DatasetRows::record`] then gives their record.
///
/// The policy for missing values of a source decides what a text among its numbers is. Without
/// a policy, or with `abort`, a text among the spectra is refused. `abort` refuses it among the targets
/// too.
///
/// The sources of a configuration with `repetitions` have their own table of scans: see
/// [`Repetitions`](nirs4all_io_core::source_scans::Repetitions).
///
/// [`DatasetRows::record`]: nirs4all_io_core::dataset_rows::DatasetRows::record
pub fn load_rows(
    input: &Input,
    conventions: Option<&[String]>,
    name: Option<&str>,
    limits: LoadLimits,
    tables: Vec<InMemorySource>,
) -> Result<nirs4all_io_core::file_rows::FileRows, SpecError> {
    let mut budget = ReadBudget::new(limits)?;
    let (spec, base) = checked_spec(input, conventions, name, &mut budget)?;
    read_rows(&spec, &base, &mut budget, tables)
}

/// The rows of a specification: see [`load_rows`].
pub(crate) fn read_rows(
    spec: &DatasetSpec,
    base: &Path,
    budget: &mut ReadBudget,
    tables: Vec<InMemorySource>,
) -> Result<nirs4all_io_core::file_rows::FileRows, SpecError> {
    use nirs4all_io_core::spec::dataset_spec::SourceSpec;
    use nirs4all_io_core::spec::enums::{NaPolicy, Role};

    if let Some(how) = &spec.repetitions {
        return crate::scans::load_scans(spec, how, base, budget, tables);
    }
    // Every value of a record is a number of 64 bits.
    let options = nirs4all_io_core::materialize::NumericStorageOptions {
        features: Some(nirs4all_io_core::NumericStorage::Float64),
        ..Default::default()
    };
    let package = package_of(spec, base, budget, &options, tables)?;
    let policy = |source: &SourceSpec| {
        nirs4all_io_core::materialize::effective_params(&spec.params, &source.params)
            .na
            .policy
    };
    for source in &spec.sources {
        let found = package.findings.get(&source.id);
        let cell = found.map(|found| &found["text_in_features"]);
        let Some(cell) = cell.filter(|cell| !cell.is_null()) else {
            continue;
        };
        if matches!(policy(source), NaPolicy::Auto | NaPolicy::Abort) {
            // `5,125` is a number with a decimal comma.
            let text = cell["text"].as_str().unwrap_or_default().trim();
            let comma =
                text.matches(',').count() == 1 && text.replace(',', ".").parse::<f64>().is_ok();
            let comma = if comma {
                " If the comma is the decimal mark, declare decimal_separator: ','."
            } else {
                ""
            };
            return Err(SpecError::new(format!(
                "{} has text among the spectra: column {}, row {}: {}.{comma} Remove this column, name it {}, name it as the target, or declare an na_policy that reads text as a missing value.",
                nirs4all_io_core::pyfmt::py_str_scalar(&source.input),
                nirs4all_io_core::pyfmt::py_repr(&cell["column"]),
                cell["row"].as_u64().unwrap_or_default() + 1,
                nirs4all_io_core::pyfmt::py_repr(&cell["text"]),
                nirs4all_io_core::materialize::assemble::METADATA_KEYS,
            )));
        }
    }
    let mut read = nirs4all_io_core::file_rows::file_rows(&package).map_err(SpecError::new)?;
    let targets = |source: &&SourceSpec| {
        source.role == Role::Targets || source.columns.iter().any(|one| one.role == Role::Targets)
    };
    let mut targets = spec.sources.iter().filter(targets);
    read.rows.refuse_missing = targets.any(|source| policy(source) == NaPolicy::Abort);
    read.warnings.splice(..0, package.warnings);
    Ok(read)
}

/// Adapt Studio's existing role-tagged `config.files` object to the official
/// [`DatasetSpec`]. This is a strict input adapter, not a persistent schema.
pub fn to_spec_role_tagged(config: &Value, name: Option<&str>) -> Result<DatasetSpec, SpecError> {
    let mut spec = role_tagged_config_to_spec(config)?;
    if let Some(name) = name {
        if name.trim().is_empty() || name.trim() != name || name.len() > 256 {
            return Err(SpecError::new(
                "role-tagged config: dataset name must be 1..=256 bytes with no surrounding whitespace",
            ));
        }
        spec.name = Some(name.to_string());
    }
    Ok(spec)
}

#[cfg(not(target_arch = "wasm32"))]
fn role_err(message: impl Into<String>) -> SpecError {
    SpecError::new(format!("role-tagged config: {}", message.into()))
}

#[cfg(not(target_arch = "wasm32"))]
fn reject_compressed(path: &str, field: &str) -> Result<(), SpecError> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".gz") || lower.ends_with(".zip") {
        return Err(role_err(format!(
            "{field}: compressed .gz/.zip inputs are not supported by the bounded role-tagged adapter"
        )));
    }
    Ok(())
}

/// Capability-rooted reader. `cap_std::fs::Dir` resolves every relative open
/// beneath an already-open directory handle, including under concurrent
/// symlink replacement. Bytes are then read from that same file handle; the
/// checked path is never reopened by the scientific loader.
#[cfg(not(target_arch = "wasm32"))]
struct ConfinedReader {
    root: Dir,
    root_path: PathBuf,
    limits: RoleTaggedReadLimits,
    identities: Vec<Handle>,
    total_bytes: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl ConfinedReader {
    fn new(dataset_root: &Path, limits: RoleTaggedReadLimits) -> Result<Self, SpecError> {
        let root_path = std::fs::canonicalize(dataset_root)
            .map_err(|error| role_err(format!("cannot resolve dataset_root: {error}")))?;
        if !root_path.is_dir() {
            return Err(role_err("dataset_root is not a directory"));
        }
        let root = Dir::open_ambient_dir(&root_path, ambient_authority())
            .map_err(|error| role_err(format!("cannot open dataset_root: {error}")))?;
        Ok(Self {
            root,
            root_path,
            limits,
            identities: Vec::new(),
            total_bytes: 0,
        })
    }

    fn relative_path(&self, raw: &str, field: &str) -> Result<PathBuf, SpecError> {
        let path = Path::new(raw);
        // Windows canonicalization expands DOS 8.3 aliases and verbatim prefixes.
        // Resolve both operands the same way before checking containment. Only
        // the capability-rooted relative open below reads bytes, so a symlink
        // replacement cannot make this preliminary path check escape the root.
        #[cfg(windows)]
        let canonical_path;
        #[cfg(windows)]
        let path = if path.is_absolute() {
            canonical_path = std::fs::canonicalize(path)
                .map_err(|error| role_err(format!("cannot resolve {field}: {error}")))?;
            canonical_path.as_path()
        } else {
            path
        };
        let relative = if path.is_absolute() {
            path.strip_prefix(&self.root_path)
                .map_err(|_| role_err(format!("{field}: absolute path is outside dataset_root")))?
        } else {
            path
        };
        if relative.as_os_str().is_empty() {
            return Err(role_err(format!("{field}: path resolves to dataset_root")));
        }
        Ok(relative.to_path_buf())
    }

    fn read(&mut self, raw: &str, field: &str) -> Result<Vec<u8>, SpecError> {
        self.read_with_after_open(raw, field, || {})
    }

    fn read_with_after_open<F>(
        &mut self,
        raw: &str,
        field: &str,
        after_open: F,
    ) -> Result<Vec<u8>, SpecError>
    where
        F: FnOnce(),
    {
        reject_compressed(raw, field)?;
        let relative = self.relative_path(raw, field)?;
        let cap_file = self
            .root
            .open(&relative)
            .map_err(|error| role_err(format!("cannot securely open {field} {raw:?}: {error}")))?;
        let mut file = cap_file.into_std();
        let metadata = file
            .metadata()
            .map_err(|error| role_err(format!("cannot inspect {field} {raw:?}: {error}")))?;
        if !metadata.is_file() {
            return Err(role_err(format!("{field} {raw:?} is not a regular file")));
        }
        if metadata.len() > self.limits.max_file_bytes {
            return Err(role_err(format!(
                "{field} {raw:?} exceeds the {}-byte file budget",
                self.limits.max_file_bytes
            )));
        }
        let remaining_total = self
            .limits
            .max_total_bytes
            .checked_sub(self.total_bytes)
            .ok_or_else(|| role_err("aggregate byte budget is already exhausted"))?;
        if metadata.len() > remaining_total {
            return Err(role_err(format!(
                "inputs exceed the {}-byte aggregate budget",
                self.limits.max_total_bytes
            )));
        }
        let identity = Handle::from_file(
            file.try_clone()
                .map_err(|error| role_err(format!("cannot clone {field} handle: {error}")))?,
        )
        .map_err(|error| role_err(format!("cannot identify {field} {raw:?}: {error}")))?;
        if self.identities.iter().any(|seen| seen == &identity) {
            return Err(role_err(format!(
                "{field} {raw:?} resolves to a file already used by this config"
            )));
        }

        // Tests swap the directory entry here. Reading continues from `file`,
        // proving there is no check-then-reopen window.
        after_open();

        let read_budget = self.limits.max_file_bytes.min(remaining_total);
        let mut bytes =
            Vec::with_capacity(metadata.len().min(read_budget).min(1024 * 1024) as usize);
        file.by_ref()
            .take(read_budget + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| role_err(format!("cannot read {field} {raw:?}: {error}")))?;
        if bytes.len() as u64 > self.limits.max_file_bytes {
            return Err(role_err(format!(
                "{field} {raw:?} grew beyond the {}-byte file budget while reading",
                self.limits.max_file_bytes
            )));
        }
        if bytes.len() as u64 > remaining_total {
            return Err(role_err(format!(
                "inputs exceed the {}-byte aggregate budget while reading",
                self.limits.max_total_bytes
            )));
        }
        let actual_total = self.total_bytes + bytes.len() as u64;
        self.total_bytes = actual_total;
        self.identities.push(identity);
        Ok(bytes)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn fold_format(path: &str, configured: &str) -> Result<String, SpecError> {
    if !configured.is_empty() && configured != "auto" {
        return Ok(configured.to_string());
    }
    fold_file_format(Path::new(path))
        .map(str::to_string)
        .ok_or_else(|| role_err(format!("cannot infer fold-file format from {path:?}")))
}

/// Materialize a role-tagged config through the existing fs-free scientific
/// loader after every source and fold file has been securely opened and read
/// under `dataset_root` with explicit byte budgets.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_role_tagged_assembled(
    config: &Value,
    dataset_root: &Path,
    name: Option<&str>,
) -> Result<AssembledDataset, SpecError> {
    load_role_tagged_assembled_with_limits(
        config,
        dataset_root,
        name,
        RoleTaggedReadLimits::default(),
    )
}

/// Materialize a role-tagged config with host-selected read budgets.
///
/// All sources and fold files are opened relative to the same capability root
/// as [`load_role_tagged_assembled`]. File metadata is checked before buffer
/// allocation, and reads are capped at the smaller remaining budget plus one
/// byte so concurrent file growth cannot bypass either limit.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_role_tagged_assembled_with_limits(
    config: &Value,
    dataset_root: &Path,
    name: Option<&str>,
    limits: RoleTaggedReadLimits,
) -> Result<AssembledDataset, SpecError> {
    let spec = to_spec_role_tagged(config, name)?;
    let mut reader = ConfinedReader::new(dataset_root, limits)?;
    let mut sources = Vec::with_capacity(spec.sources.len());
    for source in &spec.sources {
        let raw = source
            .input
            .as_str()
            .ok_or_else(|| role_err(format!("source {:?} input is not a path", source.id)))?;
        sources.push(InMemorySource {
            name: raw.to_string(),
            payload: SourcePayload::Bytes(reader.read(raw, &format!("source {:?}", source.id))?),
        });
    }

    let fold_file = if let Some(folds) = &spec.folds {
        if let Some(raw) = folds.file.as_deref().filter(|path| !path.is_empty()) {
            let bytes = reader.read(raw, "folds.file")?;
            let text =
                std::str::from_utf8(&bytes).map_err(|_| role_err("folds.file must be UTF-8"))?;
            Some(parse_fold_str(
                text,
                &fold_format(raw, folds.format.value())?,
            )?)
        } else {
            None
        }
    } else {
        None
    };

    assemble_in_memory_with_tabular_limits(
        &spec,
        &sources,
        &HashMap::new(),
        fold_file.as_ref(),
        Some(limits.tabular()),
    )
}

fn to_spec_path(
    p: &str,
    base: Option<&Path>,
    conventions: Option<&[String]>,
    name: Option<&str>,
    budget: &mut ReadBudget,
) -> Result<(DatasetSpec, PathBuf), SpecError> {
    let path = Path::new(p);
    let suffix = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_lowercase);
    if let Some(raw) = configuration(path, budget)? {
        let base = base.or_else(|| path.parent()).unwrap_or(Path::new("."));
        let (mut spec, folder) = if folder_of(&raw).is_some() {
            folder_spec(&raw, &absolute(base)?, conventions, name, budget)?
        } else {
            (
                DatasetSpec::from_value(&normalize_to_spec_dict(&raw)?)?,
                base.to_owned(),
            )
        };
        let named = raw
            .as_object()
            .unwrap()
            .keys()
            .any(|key| canonical_key(key) == Some("name"));
        spec.name = name
            .map(String::from)
            .or_else(|| spec.name.take().filter(|s| !s.is_empty() && named))
            .or_else(|| path.file_stem().map(|s| s.to_string_lossy().into_owned()));
        return Ok((spec, folder));
    }
    if path.is_dir() {
        let dir_name = name.map(String::from).unwrap_or_else(|| {
            path.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        });
        let spec = spec_from_directory(p, conventions, &dir_name, budget.limits)?;
        return Ok((spec, path.to_path_buf()));
    }
    if budget.supplied.contains_key(path) || path.is_file() {
        let base_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let spec_name = name
            .map(String::from)
            .unwrap_or_else(|| file_stem(&base_name));
        let mut spec = DatasetSpec::from_value(&json!({
            "name": spec_name,
            "sources": [{"id": "data", "role": "features", "input": base_name}],
        }))?;
        if matches!(suffix.as_deref(), Some("csv" | "tsv" | "txt")) {
            let prefix = if let Some(bytes) = budget.supplied.get(path) {
                &bytes[..bytes.len().min(DELIMITER_SAMPLE_BYTES)]
            } else {
                check_discovery_file(path, budget.limits)?;
                &dialect_prefix(path)?[..]
            };
            spec.sources[0].params.delimiter = match undeclared_delimiter(prefix) {
                DelimiterVerdict::Detected(delimiter) => Some((delimiter as char).to_string()),
                _ => None,
            };
            if spec.sources[0]
                .params
                .decimal_separator
                .as_deref()
                .is_none_or(str::is_empty)
            {
                spec.sources[0].params.decimal_separator =
                    proposed_decimal_bytes(prefix, &spec.sources[0].params);
            }
        }
        refuse_lone_vector(path, &LoadingParams::default(), budget)?;
        let base = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        return Ok((spec, base));
    }
    Err(SpecError::new(format!("there is no file `{p}`")))
}

/// Refuse a NumPy or MATLAB file that is the whole dataset and gives one dimension: its numbers
/// are samples of one value, or one spectrum. A configuration tells which.
pub(crate) fn refuse_lone_vector(
    path: &Path,
    params: &LoadingParams,
    discovery: &ReadBudget,
) -> Result<(), SpecError> {
    use crate::materialize::loaders::{decode_arrays, is_array_path, read_source_bytes};
    if !is_array_path(path) {
        return Ok(());
    }
    let mut budget = ReadBudget::new(discovery.limits)?;
    budget.supplied = discovery.supplied.clone();
    let bytes = read_source_bytes(path, &mut budget)?;
    let file = decode_arrays(path, &bytes, &mut budget)?;
    let name = path.display().to_string();
    if nirs4all_io_core::materialize::arrays::is_vector(&file, &name, params)? {
        return Err(SpecError::new(format!(
            "{name} holds one dimension, samples of one value or one spectrum: name it in a \
             configuration, such as train_y for targets, or save a matrix with one row per sample"
        )));
    }
    Ok(())
}

// Narrow prefix proposals do not charge ReadBudget: max_files counts actual
// materialization reads, not the automatic configuration of a file reference.
fn dialect_prefix(path: &Path) -> Result<Vec<u8>, SpecError> {
    let file = std::fs::File::open(path)
        .map_err(|e| SpecError::new(format!("cannot sample {}: {e}", path.display())))?;
    let mut bytes = Vec::new();
    file.take(DELIMITER_SAMPLE_BYTES as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| SpecError::new(format!("cannot sample {}: {e}", path.display())))?;
    Ok(bytes)
}

fn propose_source_delimiters(
    spec: &mut Value,
    refs: &crate::resolve::FileReferences,
    samples: &HashMap<String, Vec<u8>>,
) -> Result<(), SpecError> {
    if let Some(sources) = spec["sources"].as_array_mut() {
        for source in sources {
            let inputs: Vec<String> = match &source["input"] {
                Value::String(s) => vec![s.clone()],
                Value::Array(items) => items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect(),
                _ => Vec::new(),
            };
            if source["params"]["delimiter"]
                .as_str()
                .is_none_or(|s| s.is_empty())
            {
                let mut proposals = Vec::new();
                for input in &inputs {
                    let item = &refs[input];
                    proposals.push(
                        if matches!(item.extension.as_deref(), Some(".csv" | ".tsv" | ".txt")) {
                            match undeclared_delimiter(&samples[input]) {
                                DelimiterVerdict::Detected(d) => Some((d as char).to_string()),
                                _ => None,
                            }
                        } else {
                            None
                        },
                    );
                }
                if let Some(Some(delimiter)) = proposals.first() {
                    if proposals
                        .iter()
                        .all(|value| value.as_ref() == Some(delimiter))
                    {
                        if source.get("params").is_none() {
                            source["params"] = json!({});
                        }
                        source["params"]["delimiter"] = Value::from(delimiter.clone());
                    }
                }
            }
            if inputs.len() == 1
                && matches!(
                    refs[&inputs[0]].extension.as_deref(),
                    Some(".csv" | ".tsv" | ".txt")
                )
            {
                let params = LoadingParams::from_value(source.get("params"))?;
                if params
                    .decimal_separator
                    .as_deref()
                    .is_none_or(str::is_empty)
                {
                    if let Some(decimal) = proposed_decimal_bytes(&samples[&inputs[0]], &params) {
                        if source.get("params").is_none() {
                            source["params"] = json!({});
                        }
                        source["params"]["decimal_separator"] = json!(decimal);
                    }
                }
            }
        }
    }
    Ok(())
}

fn spec_from_directory(
    p: &str,
    conventions: Option<&[String]>,
    name: &str,
    limits: LoadLimits,
) -> Result<DatasetSpec, SpecError> {
    let iset = resolve_path(p, false)?;
    let conv = conv_refs(conventions);
    let conv_ref: Vec<&str> = conv.iter().map(String::as_str).collect();
    let profiles = resolve_profiles(&conv_ref)?;
    let result = match_items(&iset.names(), &profiles, None, None);
    if let Some(conflict) = &result.held_out_conflict {
        return Err(SpecError::new(conflict.clone()));
    }
    let mut spec_dict = assignments_to_spec_dict(&result, name)?;
    let refs = crate::resolve::used_file_references(&iset, &spec_dict)?;
    let samples = discovery_samples(&spec_dict, &refs, &ReadBudget::new(limits)?)?;
    propose_source_delimiters(&mut spec_dict, &refs, &samples)?;
    check_discovery_tables(&spec_dict, &samples, limits)?;
    configure_generated_keys(
        &mut spec_dict,
        &mut DatasetPlan::default(),
        |source| sample_inputs(source, &samples),
        false,
    );
    let has_sources = spec_dict
        .get("sources")
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty());
    if !has_sources {
        let unmatched = nirs4all_io_core::pyfmt::py_repr(&Value::Array(
            result
                .unmatched
                .iter()
                .map(|s| Value::from(s.clone()))
                .collect(),
        ));
        return Err(SpecError::new(format!(
            "no dataset files recognized in {p} with conventions {conv:?}; unmatched: {unmatched}. Use names such as Xcal.csv, Ycal.csv, Xtest.csv or folds.csv, or give each file a role in a dataset configuration."
        )));
    }
    DatasetSpec::from_value(&spec_dict)
}

fn to_spec_paths(
    paths: &[String],
    conventions: Option<&[String]>,
    name: Option<&str>,
    budget: &ReadBudget,
) -> Result<(DatasetSpec, PathBuf), SpecError> {
    let limits = budget.limits;
    let iset = crate::resolve::resolve_paths(paths, &budget.supplied)?;
    if let Some(missing) = iset.origin.get("missing") {
        return Err(SpecError::new(format!(
            "No file found for {missing}. Check the paths in the list."
        )));
    }
    let conv = conv_refs(conventions);
    let conv_ref: Vec<&str> = conv.iter().map(String::as_str).collect();
    let profiles = resolve_profiles(&conv_ref)?;
    let mut names = iset.names();
    names.sort();
    names.dedup();
    let result = match_items(&names, &profiles, None, None);
    if let Some(conflict) = &result.held_out_conflict {
        return Err(SpecError::new(conflict.clone()));
    }
    for file in &result.unmatched {
        // A pattern can also pick up unrelated files, just like a folder.
        if paths
            .iter()
            .any(|path| Path::new(path).file_name() == Some(file.as_ref()))
        {
            return Err(SpecError::new(format!(
                "No role found for `{file}`. Use names such as Xcal.csv, Ycal.csv, Xtest.csv or folds.csv, or give each file a role in a dataset configuration."
            )));
        }
    }
    let mut spec_dict = assignments_to_spec_dict(&result, name.unwrap_or("dataset"))?;
    let refs = crate::resolve::used_file_references(&iset, &spec_dict)?;
    let samples = discovery_samples(&spec_dict, &refs, budget)?;
    propose_source_delimiters(&mut spec_dict, &refs, &samples)?;
    check_discovery_tables(&spec_dict, &samples, limits)?;
    configure_generated_keys(
        &mut spec_dict,
        &mut DatasetPlan::default(),
        |source| sample_inputs(source, &samples),
        false,
    );
    crate::resolve::absolutize_file_references(&mut spec_dict, &refs);
    Ok((DatasetSpec::from_value(&spec_dict)?, PathBuf::from(".")))
}

#[cfg(all(test, unix))]
mod role_tagged_secure_open_tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;

    #[test]
    fn directory_entry_swap_after_open_cannot_change_the_bytes_read() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let input = root.path().join("X.csv");
        fs::write(&input, b"original").unwrap();
        let attacker = outside.path().join("attacker.csv");
        fs::write(&attacker, b"attacker").unwrap();

        let limits = RoleTaggedReadLimits::new(16, 32, 16, 16, 16, 16, 256).unwrap();
        let mut reader = ConfinedReader::new(root.path(), limits).unwrap();
        let bytes = reader
            .read_with_after_open("X.csv", "test source", || {
                fs::rename(&input, root.path().join("opened.csv")).unwrap();
                symlink(&attacker, &input).unwrap();
            })
            .unwrap();

        assert_eq!(bytes, b"original");
        assert_eq!(fs::read(&input).unwrap(), b"attacker");
    }
}

fn sample_inputs(source: &Value, samples: &HashMap<String, Vec<u8>>) -> Option<Vec<Vec<u8>>> {
    let names: Vec<&str> = match &source["input"] {
        Value::String(input) => vec![input],
        Value::Array(inputs) => inputs.iter().filter_map(Value::as_str).collect(),
        _ => return None,
    };
    names
        .into_iter()
        .map(|name| samples.get(name).cloned())
        .collect()
}

fn check_discovery_file(path: &Path, limits: LoadLimits) -> Result<u64, SpecError> {
    let size = std::fs::metadata(path)
        .map_err(|e| SpecError::new(e.to_string()))?
        .len();
    if size > limits.max_file_bytes
        || size > limits.max_total_bytes
        || size > limits.max_decoded_file_bytes
    {
        return Err(SpecError::new(format!(
            "load limit exceeded before discovery: file/total bytes in {}",
            path.display()
        )));
    }
    Ok(size)
}

fn discovery_samples(
    spec: &Value,
    refs: &crate::resolve::FileReferences,
    budget: &ReadBudget,
) -> Result<HashMap<String, Vec<u8>>, SpecError> {
    let limits = budget.limits;
    let mut samples = HashMap::new();
    let mut total = 0u64;
    let mut physical = HashMap::new();
    for source in spec["sources"].as_array().into_iter().flatten() {
        let names: Vec<&str> = match &source["input"] {
            Value::String(input) => vec![input],
            Value::Array(inputs) => inputs.iter().filter_map(Value::as_str).collect(),
            _ => continue,
        };
        for name in names {
            let item = &refs[name];
            if !matches!(item.extension.as_deref(), Some(".csv" | ".tsv" | ".txt")) {
                continue;
            }
            if !physical.contains_key(&item.identity) {
                let path = Path::new(&item.identity);
                if let Some(bytes) = budget.supplied.get(path) {
                    samples.insert(
                        name.to_owned(),
                        bytes[..bytes.len().min(DELIMITER_SAMPLE_BYTES)].to_vec(),
                    );
                    continue;
                }
                let size = check_discovery_file(path, limits)?;
                total = total
                    .checked_add(size)
                    .ok_or_else(|| SpecError::new("discovery bytes overflow"))?;
                if total > limits.max_total_bytes
                    || total > limits.max_decoded_total_bytes
                    || physical.len() as u64 >= limits.max_files
                {
                    return Err(SpecError::new(
                        "load limit exceeded before discovery: total bytes/files",
                    ));
                }
                physical.insert(item.identity.clone(), dialect_prefix(path)?);
            }
            samples.insert(name.to_string(), physical[&item.identity].clone());
        }
    }
    Ok(samples)
}

fn check_generated_identity(
    input: &Input,
    spec: &DatasetSpec,
    base: &Path,
    limits: LoadLimits,
) -> Result<(), SpecError> {
    match input {
        Input::Spec(config) if folder_of(config).is_none() => return Ok(()),
        Input::Path(path) | Input::PathBeside(path, _)
            if configuration_suffix(Path::new(path)).is_some() =>
        {
            return Ok(())
        }
        _ => {}
    }
    if spec.to_value()["sample_index"]["by"] != "id" {
        return Ok(());
    }
    let value = spec.to_value();
    let mut paths = Vec::new();
    for source in value["sources"].as_array().into_iter().flatten() {
        match &source["input"] {
            Value::String(path) => paths.push(base.join(path).to_string_lossy().to_string()),
            Value::Array(inputs) => {
                for path in inputs.iter().filter_map(Value::as_str) {
                    paths.push(base.join(path).to_string_lossy().to_string());
                }
            }
            _ => {}
        }
    }
    let iset = crate::resolve::resolve_list(&paths, false)?;
    let refs = crate::resolve::used_file_references(&iset, &value)?;
    let samples = discovery_samples(&value, &refs, &ReadBudget::new(limits)?)?;
    refuse_generated_identity(spec, |source| sample_inputs(source, &samples))
}

fn check_discovery_tables(
    spec: &Value,
    samples: &HashMap<String, Vec<u8>>,
    limits: LoadLimits,
) -> Result<(), SpecError> {
    use nirs4all_io_core::materialize::loaders::{discovery_prefix, read_table_bytes_with_limits};
    use nirs4all_io_core::spec::enums::NaPolicy;
    for source in spec["sources"].as_array().into_iter().flatten() {
        let Some(inputs) = sample_inputs(source, samples) else {
            continue;
        };
        let mut params = LoadingParams::from_value(source.get("params"))?;
        params.na.policy = NaPolicy::Ignore;
        for bytes in inputs {
            let Some((prefix, params)) = discovery_prefix(&bytes, &params) else {
                continue;
            };
            if let Err(error) = read_table_bytes_with_limits(&prefix, &params, limits.tabular()) {
                // Structural/identity uncertainty stays provisional. Resource
                // errors must propagate before any complete source is read.
                if error.message.contains("load limit exceeded") {
                    return Err(error);
                }
            }
        }
    }
    Ok(())
}

// Resolution intentionally hashes file contents for provenance. Admit its
// inventory by metadata before that existing full hash read, not just before
// the new bounded table discovery. This never chooses roles, ids or joins.
fn admit_automatic_input(input: &Input, limits: LoadLimits) -> Result<(), SpecError> {
    let raw: Vec<String> = match input {
        Input::Spec(_) => return Ok(()),
        Input::Path(path) | Input::PathBeside(path, _)
            if configuration_suffix(Path::new(path)).is_some() =>
        {
            return Ok(())
        }
        Input::Path(path) | Input::PathBeside(path, _) if Path::new(path).is_dir() => {
            vec![format!(
                "{}/*",
                crate::resolve::escape_glob_base(Path::new(path))
            )]
        }
        Input::Path(path) | Input::PathBeside(path, _) => vec![path.clone()],
        Input::Paths(paths) => paths.clone(),
    };
    let mut total = 0u64;
    let mut files = 0u64;
    for raw in raw {
        let paths: Vec<PathBuf> = if Path::new(&raw).is_file() {
            vec![PathBuf::from(&raw)]
        } else {
            match glob::glob(&raw) {
                Ok(entries) => entries
                    .filter_map(Result::ok)
                    .filter(|p| p.is_file())
                    .collect(),
                Err(_) => Vec::new(),
            }
        };
        for path in paths {
            let size = std::fs::metadata(&path)
                .map_err(|e| SpecError::new(e.to_string()))?
                .len();
            total = total
                .checked_add(size)
                .ok_or_else(|| SpecError::new("discovery bytes overflow"))?;
            files += 1;
            if size > limits.max_file_bytes
                || total > limits.max_total_bytes
                || files > limits.max_files
            {
                return Err(SpecError::new(format!(
                    "load limit exceeded before discovery/resolution: file/total bytes/files in {}",
                    path.display()
                )));
            }
        }
    }
    Ok(())
}
