// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What a user declares about the rows: the targets, the folds, and the columns that say what
//! belongs together.
use serde_json::{json, Value};

use super::columns::joined;
use super::message::{column_of, is_large, read, Message};
use super::DatasetView;
use crate::dataset::bands::{band_positions, bands_in};
use crate::dataset::given::{GivenFold, GivenGroups};
use crate::dataset::target::TargetNames;
use crate::dataset::types::*;
use crate::dataset_rows::{task_name, LARGE_LABEL};
use crate::row_settings::Declared;
use crate::spec::enums::HeaderUnit;
use crate::targets::ReadTargets;

/// The fields that say how to read another field.
const ABOUT_SIGNAL: [&str; 4] = ["src", "forced", "threshold", "confidence"];

impl Message {
    /// The number of the source that the message is about.
    pub(super) fn source(&self) -> Result<usize> {
        match &self["src"] {
            Value::Null => Ok(0),
            number => read(number.clone()),
        }
    }

    /// The folds: `folds` has the name of each one, or null, and the lists `fold.<number>.train`
    /// and `fold.<number>.validation` have its rows. `fold_repetitions` has the number of its
    /// cross-validation, from 0, for the folds of several ones.
    pub(super) fn folds(&self) -> Result<Vec<GivenFold>> {
        let names = self.read::<Vec<Option<String>>>("folds")?;
        let repetitions = self.read::<Option<Vec<u32>>>("fold_repetitions")?;
        let repetitions = repetitions.unwrap_or_else(|| vec![0; names.len()]);
        if repetitions.len() != names.len() {
            return Err(format!(
                "`fold_repetitions` has {} numbers for {} folds",
                repetitions.len(),
                names.len()
            ));
        }
        let folds = names.into_iter().enumerate().map(|(number, id)| {
            let rows = |side: &str| {
                let name = format!("fold.{number}.{side}");
                let rows = self.column(&name);
                rows.ok_or_else(|| format!("The fold {number} needs its rows in `{name}`"))
            };
            Ok(GivenFold {
                id,
                train: rows("train")?,
                validation: rows("validation")?,
                repetition: repetitions[number],
            })
        });
        folds.collect()
    }
}

impl DatasetView {
    pub(super) fn set_folds(&mut self, options: &Message) -> Result<()> {
        self.rows.folds = options.folds()?;
        self.rows.fold_ids = None;
        self.rows.folds_by_row = false;
        Ok(())
    }

    /// Refuse the name of a column that is not in the metadata.
    fn check_column(&self, name: Option<&str>, what: &str) -> Result<()> {
        match name {
            Some(name) if !self.rows.metadata.contains_key(name) => {
                Err(format!("Unknown metadata column '{name}' for {what}"))
            }
            _ => Ok(()),
        }
    }

    pub(super) fn declare(&mut self, options: &Message) -> Result<Message> {
        let before = self.rows.sample_column().cloned();
        let given = options.record.as_object().into_iter().flatten();
        for (key, value) in given {
            self.declare_one(key, value.clone(), options)?;
        }
        for (name, cells) in &options.columns {
            match name.as_str() {
                "groups" => self.set_groups(Some(GivenGroups::Rows(cells.clone()))),
                name if name == "fold_repetitions" || name.starts_with("fold.") => {}
                name => return Err(format!("Unknown dataset declaration '{name}'")),
            }
        }
        if self.rows.sample_ids.is_none() && self.originals() > 0 {
            self.name_rows()?;
        }
        if self.rows.sample_column() != before.as_ref() {
            self.rows.origin_ids = None;
        }
        self.label(self.originals())?;
        let metadata = &self.rows.metadata;
        let missing = options["repetition"].as_str();
        let missing =
            missing.filter(|name| self.metadata_rows() > 0 && !metadata.contains_key(*name));
        let warning = missing.map(|name| {
            let columns = metadata.keys().collect::<Vec<_>>();
            format!(
                "Repetition column '{name}' not found in metadata. Available columns: {columns:?}"
            )
        });
        let about_targets = ["task_type", "refuse_missing"];
        let about_targets = about_targets
            .iter()
            .any(|key| options.record.get(key).is_some());
        if !about_targets {
            return Ok(json!({ "warning": warning }).into());
        }
        let read = self.read_again(options)?;
        let warning = read.as_ref().and_then(|read| read.warning.clone());
        let answer = json!({"order": null, "warning": warning, "earlier": null});
        Ok(with_targets(answer.into(), read))
    }

    fn declare_one(&mut self, key: &str, mut value: Value, options: &Message) -> Result<()> {
        match key {
            "name" => self.rows.name = read(value)?,
            "target_names" => {
                let names = read::<Vec<String>>(value)?;
                let names = TargetNames::new(names, self.rows.targets.len())?;
                self.rows.target_names = names.names;
            }
            "folds" => self.set_folds(options)?,
            key if ABOUT_SIGNAL.contains(&key)
                || key == "fold_repetitions"
                || key.starts_with("fold.") => {}
            "identity" => {
                for (role, column) in value.as_object().into_iter().flatten() {
                    self.check_column(column.as_str(), &format!("identity role {role}"))?;
                }
                if value.get("group_id").is_some() {
                    self.set_groups(None);
                }
                if value.get("sample_id").is_some() || value.get("observation_id").is_some() {
                    self.rows.origin_ids = None;
                    self.rows.sample_ids = None;
                }
                self.rows.identity = read(value)?;
            }
            "groups" => {
                self.check_column(value.as_str(), "the groups")?;
                self.set_groups(match &value {
                    Value::Null => None,
                    Value::Array(cells) => Some(GivenGroups::Rows(column_of(cells))),
                    name => Some(GivenGroups::Column(read(name.clone())?)),
                });
            }
            "independent_unit_ids" => {
                self.check_column(value.as_str(), "the independent units")?;
                self.rows.unit_ids = None;
                self.rows.repetition_ids = None;
                self.rows.independent_unit_ids = read(value)?;
            }
            "repetition" => {
                self.rows.origin_ids = None;
                self.rows.repetition = read(value)?;
            }
            "aggregate" => self.set_aggregate(value, false)?,
            "aggregate_fields" => {
                let before = self.rows.aggregate.as_ref().and_then(Declared::given);
                let mut how = json!(before.cloned().unwrap_or_default());
                for (name, cell) in value.as_object_mut().ok_or("Give aggregate settings")? {
                    how[name] = cell.take();
                }
                let unnamed = how["column"].is_null() || how["column"] == "";
                let usual = how["method"].is_null() && how["exclude_outliers"] != true;
                let how = match how["column"] == false {
                    true => json!(false),
                    false if unnamed && usual => Value::Null,
                    false => how,
                };
                self.set_aggregate(how, true)?;
            }
            "signal_type" | "header_unit" => {
                let src = options.source()?;
                self.source(src)?;
                let label = value.as_str().ok_or("Give the name as text")?;
                match key {
                    "header_unit" => self.set_unit(src, label)?,
                    _ => self.set_signal(src, label, options)?,
                }
            }
            "refuse_missing" => self.rows.refuse_missing = read(value)?,
            "task_type" => {
                let task = match task_name(value.as_str().unwrap_or_default())? {
                    "classification" if self.detected == Some("binary") => "binary",
                    "classification" => "multiclass",
                    task => task,
                };
                self.rows.task_type = Some(task.into());
                self.detected = Some(task);
            }
            "target" | "targets" | "target_dtype" | "sample_ids" | "metadata" | "partitions"
            | "wavelengths" | "feature_names" | "unit" => return Err(
                "This dataset already holds its target, its names, its partitions and its metadata"
                    .into(),
            ),
            _ => return Err(format!("Unknown dataset declaration '{key}'")),
        }
        Ok(())
    }

    fn set_groups(&mut self, groups: Option<GivenGroups>) {
        self.rows.group_ids = None;
        self.rows.groups = groups;
    }

    /// `fields` is for some settings among others that the user declared before.
    fn set_aggregate(&mut self, mut how: Value, fields: bool) -> Result<()> {
        let other = how["threshold"].as_f64().is_some_and(|x| x != 0.95);
        if how["exclude_outliers"] == true && other {
            return Err(format!(
                "The threshold {} is not supported: the scores per sample always use 0.95",
                how["threshold"]
            ));
        }
        if let Some(fields) = how.as_object_mut() {
            fields.remove("threshold");
        }
        let method = how["method"].as_str().filter(|_| how["column"].is_string());
        let method = method.map(str::to_owned);
        self.rows.aggregate = read(how).map_err(|error| match method {
            Some(method) if fields => {
                format!("Invalid aggregation method: {method}. Must be one of ('mean', 'median', 'vote')")
            }
            _ => error,
        })?;
        Ok(())
    }

    fn set_unit(&mut self, src: usize, label: &str) -> Result<()> {
        let unit = HeaderUnit::coerce_str(label, "header_unit").map_err(|error| error.message)?;
        let source = &mut self.rows.sources[src].about;
        if source.headers.is_none() {
            return Err(format!("The header unit '{}' needs headers", unit.value()));
        }
        source.unit = Some(unit.value().into());
        Ok(())
    }

    fn set_signal(&mut self, src: usize, label: &str, options: &Message) -> Result<()> {
        // A detection that is not sure says nothing.
        let sure = options["confidence"].as_f64().unwrap_or(1.0) >= 0.5;
        let label = if sure { label } else { "unknown" };
        let signal = SignalType::coerce_str(label, "signal_type").map_err(|error| error.message)?;
        self.rows.sources[src].about.signal = Some(signal.value().into());
        self.forced[src] = options["forced"] != false;
        Ok(())
    }

    /// The bands of a source in `unit`, or as they are written.
    pub(super) fn bands(&self, src: usize, unit: Option<&str>) -> Result<Vec<f64>> {
        let source = self.source(src)?;
        let names = source.headers.as_ref().ok_or_else(|| {
            format!("The columns of source {src} have no headers: give headers and header_unit with the samples")
        })?;
        let Some(unit) = unit else {
            let positions = band_positions(names);
            return positions.ok_or_else(|| format!("The headers of source {src} are not numbers"));
        };
        let own = source.unit.as_deref().unwrap_or_default();
        let bands = bands_in(names, own, unit);
        bands.map_err(|why| format!("Source {src} of dataset '{}': {why}", self.rows.name))
    }

    /// Add the lists `target.<number>`, one for each target. `target_names` has their names.
    pub(super) fn add_targets(&mut self, options: &Message) -> Result<Message> {
        let listed = options.record.as_object().into_iter().flatten();
        let mut listed = listed.filter(|(name, _)| name.starts_with("target."));
        let large = |cells: &Value| {
            cells
                .as_array()
                .is_some_and(|cells| cells.iter().any(is_large))
        };
        if listed.any(|(_, cells)| large(cells)) {
            return Err(LARGE_LABEL.into());
        }
        let columns = options.numbered("target.");
        let names = options.read::<Option<Vec<String>>>("target_names")?;
        let mut names = TargetNames::new(names.unwrap_or_default(), columns.len())?;
        names.counted = options["counted_targets"] == true;
        let before = self.target_rows();
        let rows = &mut self.rows;
        let (mut order, mut warnings) = (None, Vec::new());
        if rows.targets.is_empty() && rows.target_names.is_empty() {
            rows.counted_targets = names.counted;
            rows.target_names = names.names;
            rows.targets = columns;
        } else {
            let wanted = TargetNames {
                names: rows.target_names.clone(),
                width: rows.target_names.len().max(rows.targets.len()),
                counted: false,
            };
            let places = wanted.places_in(&names, &mut warnings)?;
            rows.targets
                .resize_with(wanted.width, || Column::of_numbers(Vec::<f64>::new()));
            for (own, at) in rows.targets.iter_mut().zip(&places) {
                *own = joined(own, &columns[*at]);
            }
            order = Some(places);
        }
        let read = self.read_again(options)?;
        warnings.extend(read.as_ref().and_then(|read| read.warning.clone()));
        let warning = (!warnings.is_empty()).then(|| warnings.join("\n"));
        let earlier = self.earlier("targets", before, self.target_rows());
        let answer = json!({"order": order, "warning": warning, "earlier": earlier});
        Ok(with_targets(answer.into(), read))
    }

    /// Read the targets after a change, and the task that they show.
    fn read_again(&mut self, options: &Message) -> Result<Option<ReadTargets>> {
        let read = self.targets()?;
        if let Some(read) = &read {
            self.detected = Some(read.task);
        }
        if options["forced"] == false {
            self.rows.task_type = None;
        }
        Ok(read)
    }
}

/// The answer with the targets as numbers, in the columns `target.<number>`.
fn with_targets(answer: Message, read: Option<ReadTargets>) -> Message {
    let columns = read.into_iter().flat_map(|read| read.columns).enumerate();
    columns.fold(answer, |answer, (number, cells)| {
        answer.with(format!("target.{number}"), Column::of_numbers(cells))
    })
}
