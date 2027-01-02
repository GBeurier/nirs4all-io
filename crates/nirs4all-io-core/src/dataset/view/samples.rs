// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! New rows: samples, and copies of samples that a model trains on.
use std::collections::{HashMap, HashSet};

use dag_ml_data_core::{Codes, NONE};
use serde_json::{json, Value};

use super::columns::followed_by_none;
use super::labels::texts_of;
use super::message::{repeated, Message};
use super::{cells_of, DatasetView};
use crate::dataset::append::joined_codes;
use crate::dataset::bands::training_columns;
use crate::dataset::given::{row_names, GivenGroups, GivenPartitions, GivenRows, GivenSource};
use crate::dataset::source_schema::SourceSchema;
use crate::dataset::types::*;
use crate::dataset_item::rows_of_shapes;
use crate::dataset_view::copy_name;

/// What a host says of the columns of new matrices.
const COLUMNS: [&str; 4] = ["sources", "wavelengths", "feature_names", "unit"];

/// What the columns of these sources are.
fn schemas(sources: &[GivenSource]) -> Result<Vec<SourceSchema>> {
    let rows = GivenRows {
        sources: sources.to_vec(),
        ..GivenRows::default()
    };
    let sources = rows.typed_sources(std::iter::empty())?;
    Ok(sources.iter().map(Source::schema).collect())
}

fn names_of(sources: &[GivenSource]) -> Vec<&String> {
    let names = sources.iter().map(|source| source.about.name.as_ref());
    names.flatten().collect()
}

/// The sources after the new rows, and where the host finds the columns of each one.
struct Matched {
    sources: Vec<GivenSource>,
    /// For each source, the number of its new matrix and the columns to take, or null for all.
    order: Vec<Value>,
    warnings: Vec<String>,
}

/// The partitions and the names of the new rows, and the rows that they copy.
struct NewRows {
    partitions: Codes,
    names: Option<Codes>,
    originals: Vec<u32>,
}

impl Message {
    /// A text for all the rows, or one for each.
    fn partitions(&self, count: usize) -> Result<Codes> {
        let one = |name: &str| repeated(&Cell::Text(name.into()), count).texts();
        let parts = match (&self["partition"], self.column("partition")) {
            (_, Some(Column::Text(parts))) => parts,
            (Value::String(name), None) => one(name),
            (Value::Null, None) => one("train"),
            (_, Some(none)) if none.is_empty() => none.texts(),
            _ => return Err("Give the partition of each sample as text".into()),
        };
        match parts.rows().contains(&NONE) {
            true => Err("Give the partition of each sample as text".into()),
            false => Ok(parts),
        }
    }

    fn sample_names(&self) -> Result<Option<Codes>> {
        let Some(names) = self.column("sample") else {
            return match self["sample"].is_null() {
                true => Ok(None),
                false => Err("Give the sample ids as a list".into()),
            };
        };
        let names = row_names(&names)?;
        match names.rows().contains(&NONE) {
            true => Err("sample_ids must be text or whole numbers".into()),
            false => Ok(Some(names)),
        }
    }

    /// The number of copies of each of the `rows` selected rows.
    fn copy_counts(&self, rows: usize) -> Result<Vec<usize>> {
        let counts = match (self.column("count"), &self["count"]) {
            (Some(counts), _) => counts,
            (None, Value::Null) => return Ok(vec![1; rows]),
            (None, count) => repeated(&super::message::cell_of(count), rows),
        };
        let number = |cell: Cell| match cell {
            Cell::Number(number, _) if number >= 0.0 && number.fract() == 0.0 => {
                Ok(number as usize)
            }
            _ => Err("The number of copies of a row is a whole number".to_owned()),
        };
        let counts = counts.cells().map(number).collect::<Result<Vec<_>>>()?;
        match counts.len() == rows {
            true => Ok(counts),
            false => Err(format!(
                "count must have one number for each of the {rows} selected rows"
            )),
        }
    }
}

impl DatasetView {
    /// The names of the matrices, when the host has others than the dataset.
    pub(super) fn current_names<'a>(&self, options: &'a Message) -> Result<&'a [Value]> {
        let names = options["current_names"].as_array();
        let names = names.map_or(&[][..], Vec::as_slice);
        let count = self.rows.sources.len();
        if !names.is_empty() && names.len() != count {
            return Err(format!("{count} sources need one name each, got {names:?}"));
        }
        Ok(names)
    }

    /// Find each source of the dataset in the new matrices, and its columns in those of the matrix.
    fn match_sources(
        &self,
        options: &Message,
        shapes: &[(usize, usize)],
        copies: bool,
    ) -> Result<Matched> {
        let fields = COLUMNS.into_iter();
        let fields =
            fields.filter_map(|key| Some((key.to_owned(), options.record.get(key)?.clone())));
        let incoming = rows_of_shapes(fields.collect(), shapes)?.sources;
        let incoming = incoming.into_iter().map(|about| GivenSource {
            about,
            numbers: None,
        });
        let incoming = incoming.collect::<Vec<_>>();
        let mut sources = self.rows.sources.clone();
        for (source, name) in sources.iter_mut().zip(self.current_names(options)?) {
            source.about.name = super::message::read(name.clone())?;
        }
        if sources.is_empty() && !copies {
            sources.clone_from(&incoming);
            for source in &mut sources {
                source.about.absent.clear();
            }
        }
        if sources.len() != incoming.len() {
            return Err(format!(
                "Expected {} sources {:?}, got {} {:?}",
                sources.len(),
                names_of(&sources),
                incoming.len(),
                names_of(&incoming)
            ));
        }
        let (given, trained) = (schemas(&incoming)?, schemas(&self.rows.sources)?);
        let mut named = sources.iter().chain(&incoming);
        let named = named.all(|source| source.about.name.is_some());
        let places = incoming.iter().map(|source| source.about.name.as_deref());
        let mut places = places.zip(0..).collect::<HashMap<_, usize>>();
        let (start, count) = (self.len(), shapes[0].0);
        let (mut order, mut warnings) = (Vec::new(), Vec::new());
        let mut lines = Vec::new();
        for (number, source) in sources.iter().enumerate() {
            let at = match named {
                true => places
                    .remove(&source.about.name.as_deref())
                    .ok_or_else(|| {
                        format!(
                            "The sources {:?} do not match {:?}",
                            names_of(&incoming),
                            names_of(&sources)
                        )
                    })?,
                false => number,
            };
            let (columns, told) =
                training_columns(&given[at], trained.get(number).unwrap_or(&given[at]))?;
            warnings.extend(told);
            let width = incoming[at].about.shape.1;
            let columns = (!columns.iter().copied().eq(0..width)).then_some(columns);
            order.push(json!({"source": at, "columns": columns}));
            lines.push(at);
        }
        for (source, at) in sources.iter_mut().zip(lines) {
            let absent = incoming[at].about.absent.iter();
            source.about.absent.extend(absent.map(|row| start + row));
            source.about.shape.0 = start + count;
        }
        Ok(Matched {
            sources,
            order,
            warnings,
        })
    }

    /// The copies that the host made of the selected rows.
    fn copied_rows(
        &self,
        options: &Message,
        shapes: &[(usize, usize)],
        sources: &[GivenSource],
    ) -> Result<NewRows> {
        let selected = self.positions(&options.selector(), false, false)?;
        let counts = options.copy_counts(selected.len())?;
        let total = counts
            .iter()
            .try_fold(0_usize, |sum, n| sum.checked_add(*n));
        let total = total.ok_or("Too many copies")?;
        if total != shapes[0].0 {
            let expected = sources.iter().map(|source| (total, source.about.shape.1));
            return Err(format!(
                "The copies of {} rows have the shapes {:?}, and not {shapes:?}",
                selected.len(),
                expected.collect::<Vec<_>>()
            ));
        }
        let originals = selected.iter().zip(counts);
        let originals = originals.flat_map(|(row, n)| std::iter::repeat_n(*row as u32, n));
        let originals = originals.collect::<Vec<_>>();
        Ok(NewRows {
            partitions: self.parts().at(&originals),
            names: None,
            originals,
        })
    }

    /// The names of new rows that the user does not name, where no row of `known` has them.
    fn free_names(&self, rows: &NewRows, count: usize, known: &HashSet<Name>) -> Codes {
        let start = self.len();
        if let (Some(names), false) = (&self.rows.sample_ids, rows.originals.is_empty()) {
            let copies = (self.rows.copies.len()..).zip(&rows.originals);
            return Codes::of(copies.map(|(number, row)| {
                let row = names.text(*row as usize).unwrap_or_default();
                Some(copy_name(row, number))
            }));
        }
        let numbers = (start..).map(|row| format!("s{row}"));
        let mut free = numbers.filter(|name| !known.contains(name.as_str()));
        let numbered = start == 0 || self.rows.numbered_rows;
        let name = |row: usize| {
            let own = row.to_string();
            match numbered || known.contains(own.as_str()) {
                true => free.next(),
                false => Some(own),
            }
        };
        Codes::of((start..start + count).map(name))
    }

    pub(super) fn add_samples(&mut self, options: &Message, copies: bool) -> Result<Message> {
        let known = ["shapes", "sample", "partition", "current_names", "selector"];
        let fields = options.record.as_object().into_iter().flatten();
        let fields = fields.map(|(name, _)| name).chain(options.columns.keys());
        let mut fields = fields.map(String::as_str);
        let other = fields.find(|name| !known.contains(name) && !COLUMNS.contains(name));
        if let (Some(key), false) = (other, copies) {
            return Err(format!("`add_samples` reads the indexes 'partition' and 'sample', and not '{key}'. Give other columns with `add_metadata`."));
        }
        let shapes = options.read::<Vec<(usize, usize)>>("shapes")?;
        let count = shapes.first().ok_or("Give at least one source")?.0;
        if shapes.iter().any(|shape| shape.0 != count) {
            return Err(format!(
                "All feature sources must have the same sample count, got {:?}",
                shapes.iter().map(|shape| shape.0).collect::<Vec<_>>()
            ));
        }
        let matched = self.match_sources(options, &shapes, copies)?;
        let rows = if copies {
            self.copied_rows(options, &shapes, &matched.sources)?
        } else if !self.rows.copies.is_empty() {
            return Err("Add all the samples before `augment_samples`".into());
        } else {
            NewRows {
                partitions: options.partitions(count)?,
                names: options.sample_names()?,
                originals: Vec::new(),
            }
        };
        let known = texts_of(&self.ids().texts()).into_iter().flatten();
        let mut known = known.collect::<HashSet<_>>();
        let names = rows.names.clone();
        let names = names.unwrap_or_else(|| self.free_names(&rows, count, &known));
        let partitions = rows.partitions.rows().len();
        if partitions != count || names.rows().len() != count {
            return Err(format!(
                "{count} samples need one partition and one sample id each, got {partitions} and {}",
                names.rows().len()
            ));
        }
        let mut new = names.rows().iter();
        if !new.all(|code| known.insert(names.words()[*code as usize].clone())) {
            return Err("A sample id stands on several rows. Give each row its own id, and name the repetitions with `set_repetition`.".into());
        }

        let start = self.len();
        self.rows.sources = matched.sources;
        self.append_labels(&rows, &names, options)?;
        let mut warnings = matched.warnings;
        let labelled = self.rows.origin_ids.is_some();
        let repeats = labelled && self.samples_before(start) < start;
        if !copies && repeats && self.rows.sample_column().is_none() {
            warnings.push("No metadata column says which scans are of one sample, so each new row is a sample of its own. Declare `repetition` with the name of that column first.".into());
        }
        let warning = (!warnings.is_empty()).then(|| warnings.join("\n"));
        let rows = (start..start + count).collect::<Vec<_>>();
        let answer = Message::from(json!({"order": matched.order, "warning": warning}));
        Ok(answer.with("sample", cells_of(&self.ids(), &rows)))
    }

    /// Put the new rows after the others.
    fn append_labels(&mut self, new: &NewRows, names: &Codes, options: &Message) -> Result<()> {
        let (start, count) = (self.len(), names.rows().len());
        let implicit = new.names.is_none();
        let copies = !new.originals.is_empty();
        if start == 0 {
            self.positions_as_ids = implicit;
        }
        let partitions = joined_codes(self.parts(), &new.partitions);
        let rows = &mut self.rows;
        rows.numbered_rows = implicit && (start == 0 || rows.numbered_rows);
        if !implicit {
            self.named = start + count;
        }
        rows.sample_ids = Some(match &rows.sample_ids {
            Some(known) => joined_codes(known, names),
            None => names.clone(),
        });
        self.forced.resize(rows.sources.len(), false);
        rows.partitions = GivenPartitions::Named(partitions);
        if let (Some(GivenGroups::Rows(groups)), false) = (&mut rows.groups, copies) {
            if groups.len() == start {
                *groups = followed_by_none(groups, count);
            }
        }
        if let Some(repetitions) = &mut rows.repetition_ids {
            *repetitions = joined_codes(repetitions, names);
        }
        if let Some(folds) = &mut rows.fold_ids {
            let more = match copies {
                true => folds.at(&new.originals),
                false => Codes::of(vec![None::<&str>; count]),
            };
            *folds = joined_codes(folds, &more);
        }
        // The copies that came with the dataset have no mark.
        self.augmentations
            .resize(rows.copies.len(), Name::default());
        rows.copies.extend(&new.originals);
        let marked = options["augmentation"].as_str().unwrap_or_default();
        self.augmentations.resize(rows.copies.len(), marked.into());
        self.complete_tags();
        if start == 0 && implicit && !self.rows.metadata.is_empty() {
            self.rows.sample_ids = None;
            self.name_rows()?;
        }
        self.label(self.originals().min(start))
    }
}
