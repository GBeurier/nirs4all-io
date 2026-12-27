// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The files of a configuration with scans: each source is read alone, then joined by sample.
use std::path::Path;

use nirs4all_io_core::file_rows::FileRows;
use nirs4all_io_core::materialize::InMemorySource;
use nirs4all_io_core::scan_rows::{join_scans, SampleTable, ScanTable};
use nirs4all_io_core::source_scans::Repetitions;
use nirs4all_io_core::spec::enums::TaskType;
use nirs4all_io_core::spec::scans::{name_columns, owner};
use nirs4all_io_core::spec::{DatasetSpec, SpecError};
use serde_json::Value;

use crate::api::{keep_missing_cells, read_rows};
use crate::materialize::assemble::metadata_with_budget;
use crate::materialize::limits::ReadBudget;

/// Whether an input of the specification is this table of the host.
fn reads(spec: &DatasetSpec, table: &InMemorySource) -> bool {
    spec.sources.iter().any(|source| match &source.input {
        Value::Array(names) => names.iter().any(|name| *name == table.name),
        name => *name == table.name,
    })
}

/// The rows of a specification whose `repetitions` say `how` its scans are joined.
pub(crate) fn load_scans(
    spec: &DatasetSpec,
    how: &Value,
    base: &Path,
    budget: &mut ReadBudget,
    mut tables: Vec<InMemorySource>,
) -> Result<FileRows, SpecError> {
    let how = Repetitions::read(how).map_err(SpecError::new)?;
    let mut parts = Vec::<(&str, &str)>::new();
    for source in &spec.sources {
        let part = owner(&source.id).ok_or_else(|| {
            SpecError::new("repetitions: a specification with scans comes from a configuration whose `sources` name `train_x` and `test_x`")
        })?;
        if !parts.contains(&part) {
            parts.push(part);
        }
    }
    let (mut scans, mut targets, mut metadata) = (Vec::new(), Vec::new(), Vec::new());
    for (form, name) in parts {
        let mut alone = spec.clone();
        alone.repetitions = None;
        alone
            .sources
            .retain(|source| owner(&source.id) == Some((form, name)));
        let mut names = name_columns(&alone.sources[0]).into_iter();
        let sample = names.next().unwrap_or_default();
        if form == "scans" {
            let (own, others) = tables.into_iter().partition(|table| reads(&alone, table));
            tables = others;
            let (source, repetition) = (name.to_string(), names.next());
            let read = read_rows(&alone, base, budget, own)?;
            scans.push(ScanTable {
                source,
                sample,
                repetition,
                read,
            });
            continue;
        }
        for source in &alone.sources {
            let mut one = alone.clone();
            one.sources = vec![source.clone()];
            let (own, others) = tables.into_iter().partition(|table| reads(&one, table));
            tables = others;
            keep_missing_cells(&mut one, &own);
            let read = metadata_with_budget(&one, base, budget, own)?;
            let file = nirs4all_io_core::pyfmt::py_str_scalar(&source.input);
            let table = SampleTable::read(&read, &name_columns(source)[0], &file);
            let table = table.map_err(|reason| SpecError::new(format!("repetitions: {reason}")))?;
            match form {
                "targets" => targets.push(table),
                _ => metadata.push(table),
            }
        }
    }
    let task = (spec.task_type != TaskType::Auto).then(|| spec.task_type.value().to_string());
    let name = spec.name.as_deref().unwrap_or("dataset");
    join_scans(&how, name, task, scans, &targets, &metadata).map_err(SpecError::new)
}
