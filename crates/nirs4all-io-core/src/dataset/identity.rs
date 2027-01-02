// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The content identity: what a dataset says, in the same bytes for every language. How the numbers
//! are laid out in memory does not change it.
use dag_ml_data_core::{digest, Codes, ContentHasher};

use super::check::CheckedDataset;
use super::types::*;

/// The name of this definition in a file.
pub const CONTENT_PROFILE: &str = "nirs4all.io.dataset-content.v2";

impl CheckedDataset {
    /// The identity of the whole dataset: its numbers, its labels and its names.
    pub fn identity(&self) -> Digest {
        *self.0.whole.get_or_init(|| self.whole_digest())
    }

    /// The identity of its sources and targets.
    pub fn numbers_identity(&self) -> Digest {
        *self.0.numbers.get_or_init(|| {
            digest("nirs4all.dataset-numbers.1", |hash| {
                hash.count(self.sources.len());
                for source in 0..self.sources.len() {
                    hash.bytes(&self.source_digest(source));
                }
                let target = self.target.as_ref();
                // A target that is named before it is measured has no number.
                let measured = target.filter(|target| !target.columns.is_empty());
                hash.opt(measured, |hash, target| {
                    hash.count(target.columns.len());
                    for cells in &target.columns {
                        hash.bytes(&cells.digest());
                    }
                });
            })
        })
    }

    /// The digest of one source: see [`Source::digest`]. It is made once.
    pub fn source_digest(&self, source: usize) -> Digest {
        *self.0.digests[source].get_or_init(|| self.sources[source].digest())
    }

    fn whole_digest(&self) -> Digest {
        let rows = &self.rows;
        digest("nirs4all.dataset.1", |hash| {
            hash.bytes(&self.numbers_identity());
            hash.text(&self.name);
            let names = rows.names.iter().map(|name| Some(name.as_str()));
            hash.opt(Some(Codes::of(names)), labels);
            hash.opt(rows.origins.clone(), labels);
            hash.opt(Some(rows.partitions.clone()), labels);
            hash.opt(rows.folds.clone(), labels);
            hash.opt(rows.groups.as_ref(), |hash, groups| {
                hash.bytes(&groups.digest());
            });
            hash.opt(rows.units.clone(), labels);
            hash.opt(rows.repetitions.clone(), labels);
            hash.opt(rows.copies.as_ref(), |hash, copies| {
                copies.iter().for_each(|row| hash.u32(*row));
            });
            hash.bytes(&[match self.task {
                None => 0,
                Some(Task::Regression) => 1,
                Some(Task::Classification) => 2,
            }]);
            hash.opt(self.target.as_ref(), |hash, target| {
                hash.texts(target.names.iter().map(|name| &**name));
            });
            hash.count(self.sources.len());
            for source in &self.sources {
                head(hash, source);
            }
            let mut metadata = self.metadata.iter().collect::<Vec<_>>();
            metadata.sort_by_key(|(name, _)| *name);
            hash.count(metadata.len());
            for (name, cells) in metadata {
                hash.text(name);
                hash.bytes(&cells.digest());
            }
        })
    }
}

fn labels(hash: &mut ContentHasher, codes: Codes) {
    hash.bytes(&Column::Text(codes).digest());
}

/// What a source says of its axes and features.
fn head(hash: &mut ContentHasher, source: &Source) {
    hash.text(&source.name);
    hash.text(source.representation.text());
    hash.count(source.axes.len());
    for axis in source.axes.iter() {
        hash.text(&axis.name);
        hash.opt(axis.unit.as_deref(), ContentHasher::text);
        hash.opt(axis.places.as_ref(), |hash, places| {
            hash.bytes(&places.digest());
        });
    }
    hash.opt(source.features.as_ref(), |hash, features| {
        hash.texts(features.iter().map(|name| &**name));
    });
}

impl Column {
    /// The digest of the cells. A column of one kind has the same digest whatever holds it, and a
    /// whole number has the digest of the decimal one.
    pub fn digest(&self) -> Digest {
        cells_digest(self, (0..self.len()).map(Some))
    }
}

/// The digest of the cells at these places. A row without a place has no value.
fn cells_digest(
    column: &Column,
    places: impl ExactSizeIterator<Item = Option<usize>> + Clone,
) -> Digest {
    let cells = places.map(|place| place.map_or(Cell::None, |place| column.cell(place)));
    let mut kinds = [false; 5];
    cells.clone().for_each(|cell| kinds[kind(&cell)] = true);
    let mut kinds = (1..5).filter(|kind| kinds[*kind]);
    let kind = match (kinds.next(), kinds.next()) {
        (None, _) => 0,
        (Some(only), None) => only as u8,
        _ => 4,
    };
    digest("nirs4all.column.1", |hash| {
        hash.bytes(&[kind]);
        hash.count(cells.len());
        match kind {
            0 => {}
            1 => cells.for_each(|cell| match cell {
                Cell::Number(number, _) => hash.f64(number),
                _ => hash.f64(f64::NAN),
            }),
            2 => cells.for_each(|cell| match cell {
                Cell::Bool(cell) => hash.bytes(&[u8::from(cell)]),
                _ => hash.bytes(&[NO_BOOL]),
            }),
            3 => {
                let texts = Codes::of(cells.map(|cell| match cell {
                    Cell::Text(text) => Some(text),
                    _ => None,
                }));
                hash.texts(texts.words().iter().map(|word| &**word));
                texts.rows().iter().for_each(|code| hash.u32(*code));
            }
            _ => cells.for_each(|cell| mixed(hash, &cell)),
        }
    })
}

/// 0 for a cell without a value, 1 for a number, 2 for true or false, 3 for a text.
fn kind(cell: &Cell) -> usize {
    match cell {
        Cell::None => 0,
        Cell::Number(..) => 1,
        Cell::Bool(_) => 2,
        Cell::Text(_) => 3,
    }
}

fn mixed(hash: &mut ContentHasher, cell: &Cell) {
    hash.bytes(&[kind(cell) as u8]);
    match cell {
        Cell::None => {}
        Cell::Number(number, _) => hash.f64(*number),
        Cell::Bool(cell) => hash.bytes(&[u8::from(*cell)]),
        Cell::Text(text) => hash.text(text),
    }
}

/// The digest of rows of numbers, which `write` gives one after the other.
fn block_digest(rows: usize, width: usize, write: impl FnOnce(&mut ContentHasher)) -> Digest {
    digest("nirs4all.numbers.1", |hash| {
        hash.count(rows);
        hash.count(width);
        write(hash);
    })
}

impl Source {
    /// The digest of the values, and of the rows that have some, in the order of the dataset.
    pub fn digest(&self) -> Digest {
        let lines = (0..self.rows()).map(|row| self.line(row));
        digest("nirs4all.source.1", |hash| {
            hash.bytes(&[match self.values {
                Values::Numbers(_) => 1,
                Values::Series(_) => 2,
                Values::Table(_) => 3,
            }]);
            let absent = lines.clone().any(|line| line.is_none());
            hash.opt(absent.then_some(lines.clone()), |hash, lines| {
                lines.for_each(|line| hash.bytes(&[u8::from(line.is_some())]));
            });
            match &self.values {
                Values::Numbers(parts) => {
                    hash.count(self.axes.len());
                    self.axes.iter().for_each(|axis| hash.count(axis.size));
                    let width = self.axes.iter().map(|axis| axis.size).product();
                    let zeros = vec![0.0; width];
                    let block = block_digest(lines.len(), width, |hash| {
                        for line in lines {
                            hash.numbers(line.map_or(&zeros[..], |line| parts.line(line)));
                        }
                    });
                    hash.bytes(&block);
                }
                Values::Series(series) => write_series(hash, series, self.axes[1].size, lines),
                Values::Table(columns) => {
                    hash.count(columns.len());
                    for cells in columns.iter() {
                        hash.bytes(&cells_digest(cells, lines.clone()));
                    }
                }
            }
        })
    }
}

/// The offsets, the observations and their times. A row without a series has no observation.
fn write_series(
    hash: &mut ContentHasher,
    series: &Series,
    channels: usize,
    lines: impl Iterator<Item = Option<usize>> + Clone,
) {
    let spans = lines.map(|line| line.map_or(0..0, |line| series.observations(line)));
    let mut points = 0;
    hash.count(points);
    for span in spans.clone() {
        points += span.len();
        hash.count(points);
    }
    let block = block_digest(points, channels, |hash| {
        for point in spans.clone().flatten() {
            hash.numbers(series.points.line(point));
        }
    });
    hash.bytes(&block);
    hash.opt(series.times.as_ref(), |hash, times| {
        let block = block_digest(points, 1, |hash| {
            for span in spans {
                hash.numbers(&times[span]);
            }
        });
        hash.bytes(&block);
    });
}

#[cfg(test)]
#[path = "identity_tests.rs"]
mod tests;
