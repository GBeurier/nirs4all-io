// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The typed dataset of a request. The numbers of the files go in their blocks without a text or a
//! JSON value for a cell.
use std::path::Path;

use nirs4all_io_core::dataset::{Built, Dataset, GivenRows};
use nirs4all_io_core::dataset_item::{declare_over_files, given_arrays};
use nirs4all_io_core::file_rows::given_files;
use nirs4all_io_core::materialize::{
    assemble::METADATA_KEYS, effective_params, DatasetPackage, InMemorySource,
    NumericStorageOptions,
};
use nirs4all_io_core::pyfmt::{py_repr, py_str_scalar};
use nirs4all_io_core::row_settings::Declared;
use nirs4all_io_core::spec::dataset_spec::SourceSpec;
use nirs4all_io_core::spec::enums::{NaPolicy, Role};
use nirs4all_io_core::spec::{validate_spec, DatasetSpec, SpecError};
use nirs4all_io_core::NumericStorage;

use super::{
    check_arrays, count_by_position, declared_signal, describe_with_budget, paired_sources,
    record_of, signal_name, take_tables, DatasetRequest, Result,
};
use crate::api::{keep_missing_cells, LoadLimits};
use crate::materialize::assemble::package_with_budget_and_storage;
use crate::materialize::limits::ReadBudget;
use crate::scans::load_scans;

/// The dataset of a request, and what its user must know: a written record, files or arrays.
///
/// # Errors
/// When the files or the arrays give no dataset with paired rows.
pub fn build_dataset(mut request: DatasetRequest) -> Result<Built> {
    if let Some(record) = record_of(&request)? {
        return Dataset::from_record(&record).map_err(SpecError::new);
    }
    let tables = take_tables(&mut request)?;
    let (rows, mut warnings) = given_rows(request, tables, LoadLimits::unlimited())?;
    let built = rows.build().map_err(SpecError::new)?;
    warnings.extend(built.warnings);
    Ok(Built {
        dataset: built.dataset,
        warnings,
    })
}

/// The rows of a request with their numbers, before the rules of a dataset, and the warnings. An
/// input with the name of one of `tables`, which the host holds, reads this table and no file.
///
/// # Errors
/// As [`build_dataset`].
pub fn given_rows(
    request: DatasetRequest,
    tables: Vec<InMemorySource>,
    limits: LoadLimits,
) -> Result<(GivenRows, Vec<String>)> {
    let signal = declared_signal(&request)?;
    let (mut rows, warnings) = if request.input.is_none() {
        check_arrays(&request)?;
        let rows = given_arrays(request.rows, request.matrices).map_err(SpecError::new)?;
        (rows, Vec::new())
    } else {
        rows_of_files(request, tables, limits)?
    };
    for source in &mut rows.sources {
        let own = &mut source.about.signal;
        if signal.is_some() {
            own.clone_from(&signal);
        } else if let Some(own) = own {
            *own = signal_name(own)?;
        }
    }
    Ok((rows, warnings))
}

fn rows_of_files(
    request: DatasetRequest,
    tables: Vec<InMemorySource>,
    limits: LoadLimits,
) -> Result<(GivenRows, Vec<String>)> {
    let names = tables.iter().map(|table| table.name.clone());
    let names = names.collect::<Vec<_>>();
    let mut budget = request.budget(limits)?;
    let (request, mut warnings) = describe_with_budget(request, &names, &mut budget)?;
    let input = request.input.unwrap_or_default();
    let spec = DatasetSpec::from_value(&input)?;
    validate_spec(&spec)?;
    let (mut rows, found) = read_files(&spec, &mut budget, tables)?;
    warnings.extend(found);
    declare_over_files(&mut rows, request.rows).map_err(SpecError::new)?;
    warnings.extend(rows.settle());
    if count_by_position(&input) > 1 {
        let how = rows.aggregate.as_ref().and_then(Declared::given);
        let column = how.map(|how| how.column.as_str());
        warnings.extend(paired_sources(column, rows.sources.len(), &rows.name));
    }
    Ok((rows, warnings))
}

/// The rows of a specification with absolute paths.
fn read_files(
    spec: &DatasetSpec,
    budget: &mut ReadBudget,
    tables: Vec<InMemorySource>,
) -> Result<(GivenRows, Vec<String>)> {
    let base = Path::new("");
    if let Some(how) = &spec.repetitions {
        let read = load_scans(spec, how, base, budget, tables)?;
        return read.given().map_err(SpecError::new);
    }
    let mut read = spec.clone();
    keep_missing_cells(&mut read, &tables);
    let options = NumericStorageOptions {
        features: Some(NumericStorage::Float64),
        ..Default::default()
    };
    let mut package = package_with_budget_and_storage(&read, base, budget, &options, tables)?;
    refuse_text(spec, &package)?;
    let mut warnings = std::mem::take(&mut package.warnings);
    let (mut rows, found) = given_files(package).map_err(SpecError::new)?;
    warnings.extend(found);
    let targets = |source: &&SourceSpec| {
        source.role == Role::Targets || source.columns.iter().any(|one| one.role == Role::Targets)
    };
    let mut targets = spec.sources.iter().filter(targets);
    rows.refuse_missing = targets.any(|source| policy(spec, source) == NaPolicy::Abort);
    Ok((rows, warnings))
}

fn policy(spec: &DatasetSpec, source: &SourceSpec) -> NaPolicy {
    effective_params(&spec.params, &source.params).na.policy
}

/// Refuse a text among the spectra, unless the user declares a policy that reads it as a missing value.
fn refuse_text(spec: &DatasetSpec, package: &DatasetPackage) -> Result<()> {
    for source in &spec.sources {
        let found = package.findings.get(&source.id);
        let cell = found.map(|found| &found["text_in_features"]);
        let Some(cell) = cell.filter(|cell| !cell.is_null()) else {
            continue;
        };
        if !matches!(policy(spec, source), NaPolicy::Auto | NaPolicy::Abort) {
            continue;
        }
        // `5,125` is a number with a decimal comma.
        let text = cell["text"].as_str().unwrap_or_default().trim();
        let comma = text.matches(',').count() == 1 && text.replace(',', ".").parse::<f64>().is_ok();
        let comma = match comma {
            true => " If the comma is the decimal mark, declare decimal_separator: ','.",
            false => "",
        };
        return Err(SpecError::new(format!(
            "{} has text among the spectra: column {}, row {}: {}.{comma} Remove this column, name it {METADATA_KEYS}, name it as the target, or declare an na_policy that reads text as a missing value.",
            py_str_scalar(&source.input),
            py_repr(&cell["column"]),
            cell["row"].as_u64().unwrap_or_default() + 1,
            py_repr(&cell["text"]),
        )));
    }
    Ok(())
}
