// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Which rows a dataset has, and what keeps them together: partitions, folds, groups and the dataset
//! that they come from. A change gives another checked dataset, which shares the numbers.
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use dag_ml_data_core::{Codes, NONE};
use indexmap::IndexMap;
use serde_json::json;

use super::check::{first_rows, CheckedDataset};
use super::check_rows::group_codes;
use super::given_labels::block_labels;
use super::types::*;
use crate::dataset_rows::unlabelled_rows;

impl Rows {
    /// The rows of a partition, in their order.
    pub fn of_partition(&self, partition: &str) -> Vec<u32> {
        let Some(wanted) = self.partitions.word(partition) else {
            return Vec::new();
        };
        let parts = (0..).zip(self.partitions.rows());
        let parts = parts.filter(|(_, part)| **part == wanted);
        parts.map(|(row, _)| row).collect()
    }

    /// The number of rows of each partition, in the order of their first rows.
    pub fn partition_sizes(&self) -> IndexMap<Name, usize> {
        let parts = &self.partitions;
        let mut sizes = vec![0; parts.words().len()];
        for part in parts.rows().iter().filter(|part| **part != NONE) {
            sizes[*part as usize] += 1;
        }
        let words = parts.words().iter().zip(sizes).zip(first_rows(parts));
        let mut words = words.filter(|((_, size), _)| *size > 0).collect::<Vec<_>>();
        words.sort_by_key(|(_, first)| *first);
        let sizes = words.into_iter();
        sizes
            .map(|((word, size), _)| (Arc::clone(word), size))
            .collect()
    }

    /// The row of each name, or [`NONE`] for a name that no row has.
    pub fn places<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> Vec<u32> {
        let rows = self.names.iter().map(SampleName::as_str).zip(0..);
        let rows = rows.collect::<HashMap<_, u32>>();
        let place = |name: &'a str| rows.get(name).copied().unwrap_or(NONE);
        names.into_iter().map(place).collect()
    }

    /// The rows whose names nobody gave. An origin that another row declares is a sample that the
    /// user named, also under such a name.
    pub fn unnamed_rows(&self) -> Vec<u32> {
        let mut unnamed = match &self.unnamed {
            Unnamed::None => return Vec::new(),
            Unnamed::All => vec![true; self.len()],
            Unnamed::Some(rows) => marked(rows, self.len()),
        };
        if let Some(origins) = &self.origins {
            let named = self.places(origins.words().iter().map(|word| &**word));
            for (row, origin) in (0..).zip(origins.rows()) {
                let place = named.get(*origin as usize).copied().unwrap_or(NONE);
                if place != NONE
                    && place != row
                    && self.copied(row as usize) != Some(place as usize)
                {
                    unnamed[place as usize] = false;
                }
            }
        }
        (0..)
            .zip(unnamed)
            .filter_map(|(row, unnamed)| unnamed.then_some(row))
            .collect()
    }
}

/// Whether each row is in the list.
fn marked(rows: &[u32], count: usize) -> Vec<bool> {
    let mut marks = vec![false; count];
    for row in rows {
        marks[*row as usize] = true;
    }
    marks
}

/// The rows that are not `left` out.
fn kept(left: &[bool]) -> Vec<u32> {
    let kept = (0..).zip(left).filter(|(_, left)| !**left);
    kept.map(|(row, _)| row).collect()
}

/// These codes, with `text` for the chosen rows.
fn with_text(codes: &Codes, text: &str, chosen: impl Fn(usize) -> bool) -> Codes {
    let mut words = codes.words().to_vec();
    let code = codes.word(text).unwrap_or_else(|| {
        words.push(text.into());
        words.len() as u32 - 1
    });
    let rows = codes.rows().iter().enumerate();
    let rows = rows.map(|(row, own)| if chosen(row) { code } else { *own });
    Codes::new(words, rows.collect::<Vec<_>>()).expect("the new text is there once")
}

/// The folds after a change of the rows: `place` gives the new place of a row, or [`NONE`].
fn folds_at(folds: &[ListedFold], place: impl Fn(u32) -> u32) -> Vec<ListedFold> {
    let at = |rows: &[u32]| {
        let places = rows.iter().map(|row| place(*row));
        let places = places.filter(|place| *place != NONE);
        places.collect::<Arc<[u32]>>()
    };
    let fold = |fold: &ListedFold| ListedFold {
        id: Arc::clone(&fold.id),
        train: at(&fold.train),
        validation: at(&fold.validation),
        repetition: fold.repetition,
    };
    folds.iter().map(fold).collect()
}

/// One label for each combination of the labels of a row.
fn combined(labels: &[Codes], rows: usize) -> Codes {
    if let [labels] = labels {
        return labels.clone();
    }
    let (mut words, mut known) = (Vec::new(), HashMap::new());
    let code = |row: usize| {
        let codes = labels.iter().map(|labels| labels.rows()[row]);
        *known.entry(codes.collect::<Vec<_>>()).or_insert_with(|| {
            let texts = labels.iter().map(|labels| labels.text(row));
            words.push(json!(texts.collect::<Vec<_>>()).to_string());
            words.len() as u32 - 1
        })
    };
    let codes = (0..rows).map(code).collect::<Vec<_>>();
    Codes::new(words, codes).expect("two combinations have two texts")
}

/// Whether both put the same rows together, whatever their texts.
fn same_blocks(one: &[u32], other: &[u32]) -> bool {
    let count = |codes: &[u32]| codes.iter().collect::<HashSet<_>>().len();
    let pairs = one.iter().zip(other).collect::<HashSet<_>>().len();
    count(one) == pairs && count(other) == pairs
}

impl Dataset {
    /// These rows, in this order. The places in the sources change, and not their numbers.
    fn at(&self, rows: &[u32]) -> Result<Self> {
        let mut places = vec![NONE; self.len()];
        for (new, old) in (0..).zip(rows) {
            places[*old as usize] = new;
        }
        let own = &self.rows;
        let codes = |codes: &Option<Codes>| codes.as_ref().map(|codes| codes.at(rows));
        let copies = own.copies.as_ref().map(|copies| {
            let copied = |row: &u32| match copies[*row as usize] {
                NONE => Ok(NONE),
                place if places[place as usize] != NONE => Ok(places[place as usize]),
                place => Err(format!("`{}` is a copy of `{}`, which is not a sample of the dataset: a copy can only train a model with a measured row", own.names[*row as usize], own.names[place as usize])),
            };
            rows.iter().map(copied).collect::<Result<Arc<[u32]>>>()
        });
        let unnamed = match &own.unnamed {
            Unnamed::Some(unnamed) => {
                let unnamed = unnamed.iter().map(|row| places[*row as usize]);
                Unnamed::Some(unnamed.filter(|place| *place != NONE).collect())
            }
            every => every.clone(),
        };
        let sources = self.sources.iter().map(|source| Source {
            places: source.places.at(rows),
            ..source.clone()
        });
        let target = self.target.as_ref().map(|target| Target {
            columns: target.columns.iter().map(|cells| cells.at(rows)).collect(),
            ..target.clone()
        });
        let metadata = self.metadata.iter();
        Ok(Self {
            rows: Rows {
                names: own.names.at(rows.iter().map(|row| *row as usize)),
                unnamed,
                origins: codes(&own.origins),
                partitions: own.partitions.at(rows),
                folds: codes(&own.folds),
                groups: own.groups.as_ref().map(|groups| groups.at(rows)),
                units: codes(&own.units),
                repetitions: codes(&own.repetitions),
                copies: copies.transpose()?,
            },
            sources: sources.collect(),
            target,
            metadata: metadata
                .map(|(name, cells)| (name.clone(), cells.at(rows)))
                .collect(),
            listed_folds: folds_at(&self.listed_folds, |row| places[row as usize]),
            parent: self.parent.as_ref().map(|parent| parent.at(rows)),
            name: self.name.clone(),
            task: self.task,
            scans: self.scans.clone(),
            declared: self.declared.clone(),
            domains: self.domains.clone(),
        })
    }

    /// Write the groups of these metadata columns. With several columns, a group is a combination of
    /// their values. Groups that the dataset already has must be the same ones, and stay. Gives the
    /// warnings for the training rows without a value.
    ///
    /// # Errors
    /// When a column is missing, or when the dataset has other groups.
    pub fn declare_groups(&mut self, columns: &[String]) -> Result<Vec<String>> {
        let (mut labels, mut warnings) = (Vec::new(), Vec::new());
        for column in columns {
            let cells = self.metadata.get(column).ok_or_else(|| {
                let known = self.metadata.keys().map(|name| format!("`{name}`"));
                let known = known.collect::<Vec<_>>().join(", ");
                format!("the metadata of the dataset has no column `{column}`; it has: {known}")
            })?;
            let (own, warning) = block_labels(cells, column, &self.rows.partitions, None);
            labels.push(own);
            warnings.extend(warning);
        }
        let labels = combined(&labels, self.len());
        match &self.rows.groups {
            None => self.rows.groups = Some(Column::Text(labels)),
            Some(groups) if same_blocks(group_codes(groups).rows(), labels.rows()) => {}
            Some(_) => {
                return Err(
                    "the dataset has other groups than those of these columns; keep one of them"
                        .into(),
                )
            }
        }
        Ok(warnings)
    }

    /// Keep the groups only as a metadata column, which a recipe can name.
    fn move_groups(&mut self) {
        if let Some(groups) = self.rows.groups.take() {
            self.metadata.entry("groups".into()).or_insert(groups);
        }
    }

    fn leave_folds(&mut self) {
        self.rows.folds = None;
        self.listed_folds.clear();
    }
}

impl CheckedDataset {
    /// These rows, in this order.
    ///
    /// # Errors
    /// When a copy is there without the row that it copies, and those of [`Dataset::check`].
    pub fn select(&self, rows: &[u32]) -> Result<Self> {
        if rows.iter().copied().eq(0..self.len() as u32) {
            return Ok(self.clone());
        }
        self.changed(self.at(rows)?)
    }

    /// These rows as a part of this dataset: [`CheckedDataset::parent`] then says where they are in
    /// it.
    ///
    /// # Errors
    /// Those of [`CheckedDataset::select`].
    pub fn part(&self, rows: &[u32]) -> Result<Self> {
        let mut data = self.at(rows)?;
        data.parent = Some(self.parent().at(rows));
        self.changed(data)
    }

    /// The dataset that these rows come from. A dataset that is no part of another one is its own.
    pub fn parent(&self) -> Parent {
        self.parent.clone().unwrap_or_else(|| Parent {
            numbers: self.numbers_identity(),
            rows: (0..self.len() as u32).map(ParentRow::Place).collect(),
        })
    }

    /// The parent of the rows with these names. A name that no row has is its own place.
    pub fn parent_of_rows(&self, names: &[String]) -> Parent {
        let parent = self.parent();
        let places = self.rows.places(names.iter().map(String::as_str));
        let row = |(place, name): (&u32, &String)| match *place {
            NONE => ParentRow::Name(name.as_str().into()),
            place => parent.rows[place as usize].clone(),
        };
        Parent {
            rows: places.iter().zip(names).map(row).collect(),
            ..parent
        }
    }

    /// The rows of the partition `from` are in the partition `to`.
    ///
    /// # Errors
    /// Those of [`Dataset::check`].
    pub fn with_partition(&self, from: &str, to: &str) -> Result<Self> {
        let parts = &self.rows.partitions;
        let Some(from) = parts.word(from) else {
            return Ok(self.clone());
        };
        let mut data = Dataset::clone(self);
        data.rows.partitions = with_text(parts, to, |row| parts.rows()[row] == from);
        self.changed(data)
    }

    /// Every row is in this partition, and no row is in a fold.
    ///
    /// # Errors
    /// Those of [`Dataset::check`].
    pub fn with_one_partition(&self, partition: &str) -> Result<Self> {
        let mut data = Dataset::clone(self);
        data.rows.partitions = with_text(&self.rows.partitions, partition, |_| true);
        data.leave_folds();
        self.changed(data)
    }

    /// The dataset without the rows of a partition.
    ///
    /// # Errors
    /// Those of [`CheckedDataset::select`].
    pub fn without_partition(&self, partition: &str) -> Result<Self> {
        let left = marked(&self.rows.of_partition(partition), self.len());
        self.select(&kept(&left))
    }

    /// The dataset without its folds.
    ///
    /// # Errors
    /// Those of [`Dataset::check`].
    pub fn without_folds(&self) -> Result<Self> {
        let mut data = Dataset::clone(self);
        data.leave_folds();
        self.changed(data)
    }

    /// The training rows among `test` become test rows, which are in no fold. Those among `unused`
    /// leave the dataset.
    ///
    /// # Errors
    /// Those of [`CheckedDataset::select`].
    pub fn hold_out(&self, test: &[u32], unused: &[u32]) -> Result<Self> {
        let parts = &self.rows.partitions;
        let train = parts.word("train");
        let trains = |row: usize| Some(parts.rows()[row]) == train;
        let [tested, mut left] = [test, unused].map(|rows| marked(rows, self.len()));
        for (row, left) in left.iter_mut().enumerate() {
            *left = *left && trains(row) && !tested[row];
        }
        let held = |row: usize| tested[row] && trains(row);
        let mut data = Dataset::clone(self);
        data.rows.partitions = with_text(parts, "test", held);
        data.rows.folds = self.rows.folds.as_ref().map(|folds| {
            let codes = folds.rows().iter().enumerate();
            let codes = codes.map(|(row, fold)| if held(row) { NONE } else { *fold });
            let codes = codes.collect::<Vec<_>>();
            Codes::new(folds.words().iter().cloned(), codes)
                .expect("the words are those of a column")
        });
        data.listed_folds = folds_at(&self.listed_folds, |row| {
            if held(row as usize) {
                NONE
            } else {
                row
            }
        });
        if left.contains(&true) {
            data = data.at(&kept(&left))?;
        }
        self.changed(data)
    }

    /// The dataset whose groups are only the metadata column `groups`, which a recipe can name. A
    /// column with this name stays as it is.
    ///
    /// # Errors
    /// Those of [`Dataset::check`].
    pub fn groups_as_metadata(&self) -> Result<Self> {
        let mut data = Dataset::clone(self);
        data.move_groups();
        self.changed(data)
    }

    /// The dataset with the groups of these metadata columns in place of its own, which become
    /// metadata.
    ///
    /// # Errors
    /// Those of [`Dataset::declare_groups`].
    pub fn with_split_groups(
        &self,
        columns: &[String],
        warnings: &mut Vec<String>,
    ) -> Result<Self> {
        let mut data = Dataset::clone(self);
        data.move_groups();
        warnings.extend(data.declare_groups(columns)?);
        self.changed(data)
    }

    /// Each row takes the group of the row that `from` has for it. A dataset without groups stays as
    /// it is.
    ///
    /// # Errors
    /// Those of [`Dataset::check`].
    pub fn with_groups(&self, from: &[usize]) -> Result<Self> {
        let Some(groups) = &self.rows.groups else {
            return Ok(self.clone());
        };
        let rows = from.iter().map(|row| *row as u32).collect::<Vec<_>>();
        let mut data = Dataset::clone(self);
        data.rows.groups = Some(groups.at(&rows));
        self.changed(data)
    }

    /// The training rows without a name in the metadata `column`, the one that names the samples, can
    /// be scans of one sample: they get one group, as the rows of a named sample stay together. The
    /// groups of the dataset, when it has some, decide instead.
    ///
    /// # Errors
    /// Those of [`Dataset::declare_groups`].
    pub fn with_samples_of_column(&self, column: &str, warnings: &mut Vec<String>) -> Result<Self> {
        let Some(names) = self.metadata.get(column) else {
            return Ok(self.clone());
        };
        let training = self.rows.of_partition("train");
        let unnamed = training.iter().filter(|row| !names.has(**row as usize));
        let unnamed = unnamed.count();
        if unnamed == 0 {
            return Ok(self.clone());
        }
        if self.rows.groups.is_some() {
            let told = unlabelled_rows(unnamed, training.len(), column);
            warnings.push(told + " Each one counts as a sample of its own, and the groups of the dataset decide the folds. Fill in the labels, or remove these rows.");
            return Ok(self.clone());
        }
        let mut data = Dataset::clone(self);
        warnings.extend(data.declare_groups(&[column.to_owned()])?);
        self.changed(data)
    }
}

impl Parent {
    /// The places of these rows of a part.
    fn at(&self, rows: &[u32]) -> Self {
        let places = rows.iter().map(|row| self.rows[*row as usize].clone());
        Self {
            numbers: self.numbers,
            rows: places.collect(),
        }
    }

    /// The number of rows that both have.
    pub fn shared(&self, other: &Self) -> usize {
        if self.numbers != other.numbers {
            return 0;
        }
        fn places(parent: &Parent) -> HashSet<(u32, &str)> {
            let places = parent.rows.iter().map(|row| match row {
                ParentRow::Place(place) => (*place, ""),
                ParentRow::Name(name) => (NONE, &**name),
            });
            places.collect()
        }
        places(self).intersection(&places(other)).count()
    }
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
