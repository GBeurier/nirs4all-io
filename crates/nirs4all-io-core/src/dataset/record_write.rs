// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The writer of the form `nirs4all.dataset.v4`. The cells go in the text, or beside it for a frame.
use dag_ml_data_core::{Codes, Numbers};
use serde_json::{json, Map, Value};

use super::check::CheckedDataset;
use super::record::{SCHEMA, VERSION};
use super::types::*;

impl CheckedDataset {
    /// The written form of the dataset, which [`Dataset::from_record`] reads.
    pub fn record(&self) -> Value {
        record(self, &mut Beside::default())
    }

    /// The written form in `dataset`, with the folds, the scans, the signals and the rows apart beside
    /// it. [`Dataset::from_item`] reads it.
    pub fn item(&self) -> Value {
        item(self, &mut Beside::default())
    }
}

/// The cells that a frame has beside the text of a dataset. In JSON there are none.
#[derive(Default)]
pub(super) struct Beside {
    /// Whether the cells go here, and not in the text.
    pub apart: bool,
    pub columns: Vec<(String, Column)>,
    pub arrays: Vec<(String, Vec<usize>, Numbers)>,
}

/// Cells under each other as `shape` says.
fn nested(cells: &mut impl Iterator<Item = Value>, shape: &[usize]) -> Value {
    match shape.split_first() {
        None => cells.next().unwrap_or_default(),
        Some((size, shape)) => (0..*size).map(|_| nested(cells, shape)).collect(),
    }
}

fn array(dtype: &str, shape: &[usize], mut cells: impl Iterator<Item = Value>) -> Value {
    json!({"dtype": dtype, "shape": shape, "values": nested(&mut cells, shape)})
}

/// The type of an array with these columns.
fn dtype(columns: &[Column]) -> String {
    let every = |is: fn(&Column) -> bool| columns.iter().all(is);
    if every(|cells| matches!(cells, Column::Numbers(_, true))) {
        return "int64".into();
    }
    if every(|cells| matches!(cells, Column::Numbers(..))) {
        return "float64".into();
    }
    if every(|cells| matches!(cells, Column::Bools(_))) {
        return "bool".into();
    }
    let words = columns.iter().map(|cells| match cells {
        Column::Text(cells) => Some(cells.words()),
        _ => None,
    });
    let Some(words) = words.collect::<Option<Vec<_>>>() else {
        return "object".into();
    };
    let lengths = words.into_iter().flatten().map(|word| word.chars().count());
    format!("<U{}", lengths.max().unwrap_or(0).max(1))
}

impl Beside {
    /// Put a column beside the text, unless its cells are of several kinds.
    fn apart(&mut self, name: &str, cells: &Column) -> Option<Value> {
        if !self.apart || matches!(cells, Column::Mixed(_)) {
            return None;
        }
        self.columns.push((name.into(), cells.clone()));
        Some(json!({ "column": name }))
    }

    /// One cell for each row.
    fn column(&mut self, name: &str, cells: &Column) -> Value {
        let apart = self.apart(name, cells);
        apart.unwrap_or_else(|| cells.cells().map(|cell| cell.json()).collect())
    }

    fn labels(&mut self, name: &str, labels: &Codes) -> Value {
        self.column(name, &Column::Text(labels.clone()))
    }

    /// One cell for each row, with its type.
    fn vector(&mut self, name: &str, cells: &Column) -> Value {
        let apart = self.apart(name, cells);
        apart.unwrap_or_else(|| {
            let dtype = dtype(std::slice::from_ref(cells));
            array(
                &dtype,
                &[cells.len()],
                cells.cells().map(|cell| cell.json()),
            )
        })
    }

    /// The cells of some columns at these rows. An absent row has no value.
    fn table(
        &mut self,
        columns: &[(String, Column)],
        dtype: &str,
        shape: &[usize],
        places: impl Iterator<Item = Option<usize>>,
    ) -> Value {
        if self.apart {
            let columns = columns.iter().map(|(name, cells)| self.column(name, cells));
            return json!({ "columns": columns.collect::<Vec<_>>() });
        }
        let cells = places.flat_map(|place| {
            let cells = columns.iter().map(move |(_, cells)| cells);
            cells.map(move |cells| place.map_or(Value::Null, |place| cells.cell(place).json()))
        });
        array(dtype, shape, cells)
    }

    fn numbers(&mut self, name: String, shape: Vec<usize>, numbers: Numbers) -> Value {
        if self.apart {
            self.arrays.push((name, shape, numbers));
            return json!({"array": self.arrays.len() - 1});
        }
        array("float64", &shape, numbers.iter().map(|cell| json!(cell)))
    }

    /// Rows by their names, or by their numbers in a frame.
    fn rows(&mut self, name: &str, rows: &[u32], names: &Rows) -> Value {
        if self.apart {
            let rows = rows.iter().map(|row| match *row {
                dag_ml_data_core::NONE => f64::NAN,
                row => f64::from(row),
            });
            let rows = Column::Numbers(rows.collect::<Vec<_>>().into(), true);
            return self.column(name, &rows);
        }
        let name = |row: &u32| names.names.get(*row as usize).map(SampleName::as_str);
        rows.iter().map(name).collect()
    }
}

fn codes<'a>(texts: impl Iterator<Item = &'a str>) -> Codes {
    Codes::of(texts.map(Some))
}

pub(super) fn record(data: &Dataset, out: &mut Beside) -> Value {
    let rows = &data.rows;
    let names = codes(rows.names.iter().map(SampleName::as_str));
    let sample_ids = out.labels("row.name", &names);
    let mut raw = Map::new();
    raw.insert("name".into(), json!(data.name));
    raw.insert("sample_ids".into(), sample_ids.clone());
    raw.insert("source_alignment".into(), json!("left"));
    let sources = data.sources.iter();
    let sources = sources.map(|made| source("source", made, &sample_ids, out));
    raw.insert("sources".into(), sources.collect());
    let (y, target_names) = match &data.target {
        None => (Value::Null, Value::Null),
        Some(target) => (
            targets(target, data.len(), out),
            target.names.iter().map(|name| json!(**name)).collect(),
        ),
    };
    raw.insert("y".into(), y);
    raw.insert("target_names".into(), target_names);
    let from = data.target.as_ref().map(|target| target.names_from);
    if matches!(from, Some(NamesFrom::Nobody | NamesFrom::Counted)) {
        raw.insert("unnamed_targets".into(), json!(true));
    }
    if from == Some(NamesFrom::Counted) {
        raw.insert("counted_targets".into(), json!(true));
    }
    raw.insert("task_type".into(), json!(data.task.map(Task::text)));
    let groups = rows.groups.as_ref();
    let groups = groups.map(|groups| out.vector("row.group", groups));
    raw.insert("groups".into(), groups.unwrap_or_default());
    let partitions = Column::Text(rows.partitions.clone());
    raw.insert(
        "partitions".into(),
        out.vector("row.partition", &partitions),
    );
    if let Some(units) = &rows.units {
        raw.insert("independent_unit_ids".into(), out.labels("row.unit", units));
    }
    if let Some(names) = &rows.repetitions {
        raw.insert("repetition_ids".into(), out.labels("row.repetition", names));
    }
    if !data.metadata.is_empty() {
        let columns = data.metadata.iter().map(|(name, cells)| {
            let cells = out.column(&format!("metadata.{name}"), cells);
            (name.clone(), cells)
        });
        raw.insert("metadata".into(), columns.collect::<Map<_, _>>().into());
    }

    let mut record = Map::new();
    record.insert("schema".into(), json!(SCHEMA));
    record.insert("schema_version".into(), json!(VERSION));
    record.insert("dataset".into(), raw.into());
    let origins = match &rows.origins {
        Some(origins) => out.labels("row.origin", origins),
        None => sample_ids,
    };
    record.insert("origin_ids".into(), origins);
    let folds = rows.folds.clone();
    let folds = folds.unwrap_or_else(|| Codes::of(vec![None::<&str>; rows.len()]));
    record.insert("fold_ids".into(), out.labels("row.fold", &folds));
    if let Some(copies) = &rows.copies {
        record.insert("copy_of".into(), out.rows("row.copy_of", copies, rows));
    }
    match &rows.unnamed {
        Unnamed::None => {}
        Unnamed::All => _ = record.insert("numbered_rows".into(), json!(true)),
        Unnamed::Some(unnamed) => {
            let unnamed = out.rows("row.unnamed", unnamed, rows);
            record.insert("numbered_rows".into(), unnamed);
        }
    }
    let declared = data.declared.given();
    let declared = declared.map(|(what, column)| (what.to_owned(), json!(column)));
    let declared = declared.collect::<Map<_, _>>();
    if !declared.is_empty() {
        record.insert("declared_columns".into(), declared.into());
    }
    if let Some(parent) = &data.parent {
        let numbers = parent.numbers.iter().map(|byte| format!("{byte:02x}"));
        let places = parent.rows.iter().map(|row| match row {
            ParentRow::Place(place) => Cell::Number(f64::from(*place), true),
            ParentRow::Name(name) => Cell::Text(name.clone()),
        });
        let places = places.collect::<Vec<_>>();
        let whole = |cell: &Cell| match cell {
            Cell::Number(place, _) => Some(*place),
            _ => None,
        };
        let places = match places.iter().map(whole).collect::<Option<Vec<_>>>() {
            Some(places) => Column::Numbers(places.into(), true),
            None => Column::Mixed(places.into()),
        };
        record.insert(
            "parent".into(),
            json!({"dataset": numbers.collect::<String>(), "rows": out.column("row.parent", &places)}),
        );
    }
    record.into()
}

fn targets(target: &Target, rows: usize, out: &mut Beside) -> Value {
    let named = target.names.iter().zip(&target.columns);
    let named = named.map(|(name, cells)| (format!("target.{name}"), cells.clone()));
    let named = named.collect::<Vec<_>>();
    let shape = match named.len() {
        0 => return Value::Null,
        1 => vec![rows],
        width => vec![rows, width],
    };
    out.table(&named, &dtype(&target.columns), &shape, (0..rows).map(Some))
}

/// A source with one line for each row of the dataset. An absent row has zeros, or empty cells.
fn source(prefix: &str, made: &Source, sample_ids: &Value, out: &mut Beside) -> Value {
    let rows = made.rows();
    let prefix = format!("{prefix}.{}", made.name);
    let present = Column::of_bools((0..rows).map(|row| Some(made.line(row).is_some())));
    let presence = out.vector(&format!("{prefix}.presence"), &present);
    if let Values::Series(series) = &made.values {
        return ragged(&prefix, made, series, sample_ids, presence, out);
    }
    let sizes = made.axes.iter().map(|axis| axis.size);
    let shape = [rows].into_iter().chain(sizes).collect::<Vec<_>>();
    let array = match &made.values {
        Values::Table(columns) => {
            let columns = columns.iter().enumerate();
            let every = (0..rows).map(|row| made.line(row));
            let columns = columns.map(|(at, cells)| {
                let cells = match out.apart {
                    true => aligned(cells, made),
                    false => cells.clone(),
                };
                (format!("{prefix}.{at}"), cells)
            });
            let columns = columns.collect::<Vec<_>>();
            if made.representation == Representation::Text {
                text(&columns, &shape, every, out)
            } else {
                out.table(&columns, "object", &shape, every)
            }
        }
        _ => {
            let every = (0..rows as u32).collect::<Vec<_>>();
            let numbers = made.matrix(&every);
            let numbers = numbers.expect("a source that is no series has a matrix");
            out.numbers(prefix, shape, numbers.into_numbers())
        }
    };
    let axes = made.axes.iter();
    let units = axes.clone().filter_map(|axis| {
        let unit = axis.unit.as_ref()?;
        Some((axis.name.to_string(), json!(**unit)))
    });
    let places = axes.clone().filter_map(|axis| {
        let places = axis.places.as_ref()?;
        let places = places.cells().map(|cell| cell.json()).collect();
        Some((axis.name.to_string(), places))
    });
    let axes = ["sample"].into_iter().chain(axes.map(|axis| &*axis.name));
    let mut source = json!({
        "name": *made.name,
        "sample_ids": sample_ids,
        "representation_id": made.representation.text(),
        "axes": axes.collect::<Vec<_>>(),
        "feature_names": features(made),
        "axis_units": units.collect::<Map<_, _>>(),
        "axis_coordinates": places.collect::<Map<_, _>>(),
        "array": array,
        "presence_mask": presence,
    });
    if made.counted {
        source["counted"] = json!(true);
    }
    source
}

fn features(source: &Source) -> Value {
    match &source.features {
        Some(names) => names.iter().map(|name| json!(**name)).collect(),
        None => Value::Null,
    }
}

/// The cells of the rows of the dataset.
fn aligned(cells: &Column, source: &Source) -> Column {
    let line = |row| {
        source
            .line(row)
            .map_or(dag_ml_data_core::NONE, |line| line as u32)
    };
    super::source::cells_at(cells, &(0..source.rows()).map(line).collect::<Vec<_>>())
}

/// Texts have a type without empty cells: an absent row has an empty text.
fn text(
    columns: &[(String, Column)],
    shape: &[usize],
    places: impl Iterator<Item = Option<usize>>,
    out: &mut Beside,
) -> Value {
    if out.apart {
        return out.table(columns, "", shape, places);
    }
    let (_, cells) = &columns[0];
    let texts = places.map(|place| match place.map(|place| cells.cell(place)) {
        Some(Cell::Text(text)) => json!(*text),
        _ => json!(""),
    });
    array(&dtype(std::slice::from_ref(cells)), shape, texts)
}

fn ragged(
    prefix: &str,
    made: &Source,
    series: &Series,
    sample_ids: &Value,
    presence: Value,
    out: &mut Beside,
) -> Value {
    let rows = made.rows();
    let spans = (0..rows).map(|row| made.line(row));
    let spans = spans.map(|line| line.map_or(0..0, |line| series.observations(line)));
    let ends = spans.clone().scan(0, |end, span| {
        *end += span.len();
        Some(*end as f64)
    });
    let offsets = [0.0].into_iter().chain(ends).collect::<Vec<_>>();
    let count = offsets[rows] as usize;
    let width = made.axes[1].size;
    let same = rows == series.len() && (0..rows).all(|row| made.line(row) == Some(row));
    let whole = same.then(|| series.points.shared(0..count)).flatten();
    let (points, times) = match whole {
        Some(points) => (points.into_numbers(), series.times.clone()),
        None => {
            let mut points = Vec::with_capacity(count * width);
            for span in spans.clone() {
                series.points.copy(span, &mut points);
            }
            let times = series.times.as_ref().map(|times| {
                let times = spans.flat_map(|span| times[span].iter().copied());
                times.collect::<Vec<_>>().into()
            });
            (points.into(), times)
        }
    };
    let offsets = match out.apart {
        true => out.numbers(format!("{prefix}.offsets"), vec![rows + 1], offsets.into()),
        false => {
            let offsets = offsets.iter().map(|offset| json!(*offset as u64));
            array("int64", &[rows + 1], offsets)
        }
    };
    let times = times.map(|times| out.numbers(format!("{prefix}.times"), vec![count], times));
    json!({
        "source_kind": "ragged_series",
        "name": *made.name,
        "sample_ids": sample_ids,
        "representation_id": made.representation.text(),
        "axes": ["sample", "time", "variable"],
        "array": out.numbers(prefix.into(), vec![count, width], points),
        "offsets": offsets,
        "time_coordinates": times,
        "channel_names": features(made),
        "time_unit": made.axes[0].unit.as_deref(),
        "presence_mask": presence,
    })
}

pub(super) fn item(data: &Dataset, out: &mut Beside) -> Value {
    let mut item = Map::from_iter([("dataset".to_owned(), record(data, out))]);
    if !data.listed_folds.is_empty() {
        let folds = data.listed_folds.iter().enumerate().map(|(at, fold)| {
            let mut written = json!({
                "fold_id": *fold.id,
                "train_sample_ids": out.rows(&format!("fold.{at}.train"), &fold.train, &data.rows),
                "validation_sample_ids": out.rows(&format!("fold.{at}.validation"), &fold.validation, &data.rows),
            });
            if fold.repetition > 0 {
                written["metadata"] = json!({"repetition": fold.repetition});
            }
            written
        });
        item.insert("folds".into(), folds.collect());
    }
    if let Some(repetition) = &data.scans.repetition {
        item.insert("repetition".into(), json!(repetition));
    }
    if let Some(how) = &data.scans.aggregate {
        item.insert(
            "aggregate".into(),
            json!({
                "column": how.column,
                "method": how.method.value(),
                "exclude_outliers": how.exclude_outliers,
            }),
        );
    }
    let signal = |made: &Source| Some((made.name.to_string(), json!(made.signal?.value())));
    let signals = data.sources.iter().filter_map(signal);
    let signals = signals.collect::<Map<_, _>>();
    if !signals.is_empty() {
        item.insert("signals".into(), signals.into());
    }
    if !data.domains.is_empty() {
        let domains = data.domains.iter().map(|(name, apart)| {
            let prefix = format!("domain.{name}");
            let names = codes(apart.names.iter().map(|name| &**name));
            let names = out.labels(&format!("{prefix}.name"), &names);
            let sources = apart.sources.iter();
            let sources = sources.map(|made| source(&prefix, made, &names, out));
            let sources = sources.collect::<Value>();
            let written = json!({
                "mode": apart.mode.text(),
                "sources": sources,
                "origins": out.labels(&format!("{prefix}.origin"), &apart.origins),
                "names": names,
            });
            (name.clone(), written)
        });
        let domains = domains.collect::<Map<_, _>>();
        item.insert("operands".into(), json!({ "domains": domains }));
    }
    item.into()
}
