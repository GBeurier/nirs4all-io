// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The written form of a dataset, `nirs4all.dataset.v4`: a null is a missing value in every array of
//! numbers, and a target that was not measured.
use std::collections::HashMap;

use dag_ml_data_core::{Codes, NameList, NONE};
use indexmap::IndexMap;
use serde_json::{json, Value};

use super::record_cells::{closed, distinct_strings, strings, Blocks};
use super::record_source::WrittenSource;
use super::scans::{Repetitions, ScanTable};
use super::types::*;
use crate::public_dataset::default_targets;
use crate::row_settings::aggregate_fields;

pub(super) const SCHEMA: &str = "nirs4all.dataset.v4";
pub(super) const VERSION: u64 = 4;
const EARLIER: [&str; 3] = [
    "nirs4all.dataset.v1",
    "nirs4all.dataset.v2",
    "nirs4all.dataset.v3",
];

const COHORT: &[&str] = &["name", "sample_ids", "sources", "y", "groups", "partitions"];
const COHORT_OPTIONAL: &[&str] = &[
    "unnamed_targets",
    "counted_targets",
    "target_names",
    "target_mask",
    "task_type",
    "source_alignment",
    "independent_unit_ids",
    "repetition_ids",
    "metadata",
    "repetitions",
];

impl Dataset {
    /// Read the written form.
    ///
    /// # Errors
    /// When it is not `nirs4all.dataset.v4`, or when a member has another type or shape.
    pub fn from_record(record: &Value) -> Result<Built> {
        read_record(record, &Blocks::default())
    }

    /// Read the written form in `dataset` with what lies beside it for a run: `folds`, `repetition`,
    /// `aggregate`, `signals` and the `domains` of `operands`. The caller reads the other members.
    ///
    /// # Errors
    /// Those of [`Dataset::from_record`].
    pub fn from_item(item: &Value) -> Result<Built> {
        read_item(item, &Blocks::default())
    }
}

/// The text of a member, or none for a null.
fn text<'a>(value: &'a Value, label: &str) -> Result<Option<&'a str>> {
    match value {
        Value::Null => Ok(None),
        Value::String(text) => Ok(Some(text)),
        other => Err(format!("`{label}` is a text, got {other}")),
    }
}

fn is_given(value: Option<&Value>) -> Option<&Value> {
    value.filter(|value| !value.is_null())
}

/// Names that the dataset has, and the row of each one.
type RowsByName<'a> = HashMap<&'a str, u32>;

pub(super) fn read_record(record: &Value, blocks: &Blocks) -> Result<Built> {
    let schema = record["schema"].as_str();
    if schema.is_some_and(|schema| EARLIER.contains(&schema)) {
        return Err(
            "This dataset was written by an earlier version of nirs4all: load the data again"
                .into(),
        );
    }
    if schema != Some(SCHEMA) || record["schema_version"] != VERSION {
        return Err("Unsupported public dataset schema".into());
    }
    let required = [
        "schema",
        "schema_version",
        "dataset",
        "origin_ids",
        "fold_ids",
    ];
    let optional = ["copy_of", "numbered_rows", "declared_columns", "parent"];
    closed(record, &required, &optional)?;
    let raw = &record["dataset"];
    closed(raw, COHORT, COHORT_OPTIONAL)?;
    let name = raw["name"].as_str().filter(|name| !name.trim().is_empty());
    let name = name.ok_or("Unsupported multimodal dataset schema/name")?;
    let ids = blocks.labels(&raw["sample_ids"], false)?;
    let count = ids.rows().len();
    let ids = (0..count).map(|row| ids.text(row).unwrap_or_default());
    let names = sample_names(ids)?;
    let places = names.iter().map(SampleName::as_str).zip(0..);
    let places = places.collect::<RowsByName>();

    let partitions = blocks.vector(&raw["partitions"], count)?;
    let partitions = partitions.ok_or("Partition shape mismatch")?;
    let mut rows = Rows::new(names.clone(), partitions.texts());
    rows.unnamed = read_unnamed(&record["numbered_rows"], &places, blocks)?;
    rows.origins = Some(blocks.labels(&record["origin_ids"], false)?);
    rows.folds = Some(blocks.labels(&record["fold_ids"], true)?);
    rows.copies = is_given(record.get("copy_of"))
        .map(|copies| read_copies(copies, &names, &places, blocks))
        .transpose()?;
    if let Some(groups) = is_given(raw.get("groups")) {
        let groups = blocks.vector(groups, count)?;
        rows.groups = Some(without_blanks(groups.ok_or("Group shape mismatch")?));
    }
    let labels = |key: &str| {
        let labels = is_given(raw.get(key)).map(|labels| blocks.labels(labels, false));
        labels.transpose().map_err(|why| format!("{key}: {why}"))
    };
    rows.units = labels("independent_unit_ids")?;
    rows.repetitions = labels("repetition_ids")?;

    let mut data = Dataset::new(name, rows, Vec::new());
    let task = raw.get("task_type").unwrap_or(&Value::Null);
    data.task = text(task, "task_type")?.map(Task::parse).transpose()?;
    data.target = read_target(raw, count, blocks)?;
    if let Some(metadata) = is_given(raw.get("metadata")) {
        let columns = metadata.as_object();
        let columns = columns.ok_or("metadata must be an object with at least one named column")?;
        for (name, cells) in columns {
            let cells = blocks.column(cells, "metadata")?;
            data.metadata.insert(name.clone(), cells);
        }
    }
    data.declared = read_declared(&record["declared_columns"])?;
    data.parent = is_given(record.get("parent"))
        .map(|parent| read_parent(parent, blocks))
        .transpose()?;

    let strict = match raw.get("source_alignment").map(Value::as_str) {
        None | Some(Some("strict")) => true,
        Some(Some("left")) => false,
        _ => return Err("source_alignment must be strict or left".into()),
    };
    let sources = raw["sources"].as_array().ok_or("Sources array required")?;
    let how = is_given(raw.get("repetitions"));
    let how = how.map(Repetitions::read).transpose()?;
    let sources = sources.iter();
    let sources = sources.map(|source| WrittenSource::read(source, blocks, how.is_some()));
    let Some(how) = &how else {
        let sources = sources.map(|source| source?.aligned(&names, strict));
        data.sources = sources.collect::<Result<_>>()?;
        return Ok(Built {
            dataset: data,
            warnings: Vec::new(),
        });
    };
    let tables = sources.map(|source| {
        let (source, samples, names) = source?.with_own_rows();
        Ok(ScanTable {
            source,
            samples,
            names,
        })
    });
    data.join_scans(how, &tables.collect::<Result<Vec<_>>>()?)
}

fn read_unnamed(value: &Value, places: &RowsByName<'_>, blocks: &Blocks) -> Result<Unnamed> {
    let rows = match value {
        Value::Bool(true) => return Ok(Unnamed::All),
        Value::Null | Value::Bool(false) => return Ok(Unnamed::None),
        names => match read_rows(names, places.len(), blocks)? {
            Some(rows) => rows,
            None => {
                let names = distinct_strings(names)?;
                let rows = names.iter().filter_map(|name| places.get(name).copied());
                rows.collect()
            }
        },
    };
    Ok(match rows.is_empty() {
        true => Unnamed::None,
        false => Unnamed::Some(rows.into()),
    })
}

/// Rows of the dataset by their numbers, as a column of a frame has them. None for names.
fn read_rows(value: &Value, count: usize, blocks: &Blocks) -> Result<Option<Vec<u32>>> {
    let Some(Column::Numbers(cells, _)) = blocks.named(value)? else {
        return Ok(None);
    };
    let row = |cell: &f64| {
        let known = cell.fract() == 0.0 && (0.0..count as f64).contains(cell);
        match known || cell.is_nan() {
            true => Ok(if known { *cell as u32 } else { NONE }),
            false => Err(format!("{value} has the row {cell} of {count} rows")),
        }
    };
    cells.iter().map(row).collect::<Result<_>>().map(Some)
}

fn read_copies(
    copies: &Value,
    names: &NameList<SampleName>,
    places: &RowsByName<'_>,
    blocks: &Blocks,
) -> Result<std::sync::Arc<[u32]>> {
    let needs = "copy_of needs one sample ID or null for each sample";
    if let Some(rows) = read_rows(copies, names.len(), blocks)? {
        return Ok(rows.into());
    }
    let copies = blocks.labels(copies, true).map_err(|_| needs)?;
    if copies.rows().len() != names.len() {
        return Err(needs.into());
    }
    let words = copies
        .words()
        .iter()
        .map(|word| places.get(&**word).copied());
    let words = words.collect::<Vec<_>>();
    let place = |(row, code): (usize, &u32)| {
        if *code == NONE {
            return Ok(NONE);
        }
        words[*code as usize].ok_or_else(|| {
            let copied = copies.text(row).unwrap_or_default();
            format!("`{}` is a copy of `{copied}`, which is not a sample of the dataset: a copy can only train a model with a measured row", names[row])
        })
    };
    copies.rows().iter().enumerate().map(place).collect()
}

/// The groups where a blank text is a row whose group nobody knows.
fn without_blanks(groups: Column) -> Column {
    let blank = |text: &str| text.trim().is_empty();
    match groups {
        Column::Text(cells) => Column::Text(super::given::without_words(&cells, blank)),
        Column::Mixed(cells) => {
            let cells = cells.iter().map(|cell| match cell {
                Cell::Text(text) if blank(text) => Cell::None,
                cell => cell.clone(),
            });
            Column::Mixed(cells.collect())
        }
        cells => cells,
    }
}

/// The cells of a column where `keep` is true. The others have no value.
fn masked(cells: &Column, keep: impl Fn(usize) -> bool) -> Column {
    let lines = (0..cells.len()).map(|row| if keep(row) { row as u32 } else { NONE });
    super::source::cells_at(cells, &lines.collect::<Vec<_>>())
}

fn read_target(raw: &Value, count: usize, blocks: &Blocks) -> Result<Option<Target>> {
    let names = is_given(raw.get("target_names")).map(distinct_strings);
    let names = names
        .transpose()
        .map_err(|why| format!("target_names: {why}"))?;
    let mask = is_given(raw.get("target_mask"));
    let Some(y) = is_given(raw.get("y")) else {
        if mask.is_some() {
            return Err("target_mask must be None when y is absent".into());
        }
        // The user can name the outputs before they are measured.
        let names = names.filter(|names| !names.is_empty());
        return Ok(names.map(|names| Target {
            columns: Vec::new(),
            names: names.into_iter().map(Name::from).collect(),
            names_from: NamesFrom::User,
        }));
    };
    let (shape, _, mut columns) = blocks.table(y)?;
    if shape[0] != count || shape.len() > 2 || shape.get(1) == Some(&0) {
        return Err(
            "Target shape mismatch: y needs one row per sample and at least one target".into(),
        );
    }
    if let Some(mask) = mask {
        let mask = blocks.mask(mask, &shape)?.ok_or("Target mask mismatch")?;
        let width = columns.len();
        for (at, cells) in columns.iter_mut().enumerate() {
            let known = |row: usize| mask[row * width + at];
            if (0..count).any(|row| known(row) && !cells.has(row)) {
                return Err(
                    "target_mask marks a missing or non-finite label as observed (True)".into(),
                );
            }
            if !(0..count).all(known) {
                *cells = masked(cells, known);
            }
        }
    }
    let nobody = names.is_none() || raw.get("unnamed_targets") == Some(&json!(true));
    let names_from = match nobody {
        false => NamesFrom::User,
        true if raw.get("counted_targets") == Some(&json!(true)) => NamesFrom::Counted,
        true => NamesFrom::Nobody,
    };
    let names = match names {
        Some(names) => names.into_iter().map(Name::from).collect(),
        None => default_targets(columns.len())
            .into_iter()
            .map(Name::from)
            .collect(),
    };
    Ok(Some(Target {
        columns,
        names,
        names_from,
    }))
}

fn read_declared(value: &Value) -> Result<DeclaredColumns> {
    if value.is_null() {
        return Ok(DeclaredColumns::default());
    }
    let keys = [
        "repetition",
        "sample_id",
        "observation_id",
        "groups",
        "independent_unit_ids",
    ];
    closed(value, &[], &keys)?;
    let column = |key: &str| match value.get(key) {
        None => Ok(None),
        Some(Value::String(name)) => Ok(Some(name.clone())),
        Some(name) => Err(format!("No metadata column {name} in the dataset")),
    };
    Ok(DeclaredColumns {
        repetition: column("repetition")?,
        sample_id: column("sample_id")?,
        observation_id: column("observation_id")?,
        groups: column("groups")?,
        independent_unit_ids: column("independent_unit_ids")?,
    })
}

fn read_parent(value: &Value, blocks: &Blocks) -> Result<Parent> {
    closed(value, &["dataset", "rows"], &[])?;
    let wrong = "The parent needs the 64 hexadecimal digits of a dataset, and one place or name for each row";
    let numbers = value["dataset"].as_str().and_then(read_digest);
    let row = |row: Cell| match row {
        Cell::Text(name) => Some(ParentRow::Name(name)),
        Cell::Number(place, _)
            if place.fract() == 0.0 && (0.0..f64::from(NONE)).contains(&place) =>
        {
            Some(ParentRow::Place(place as u32))
        }
        _ => None,
    };
    let rows = blocks.column(&value["rows"], "parent").map_err(|_| wrong)?;
    let rows = rows.cells().map(row).collect::<Option<_>>();
    Ok(Parent {
        numbers: numbers.ok_or(wrong)?,
        rows: rows.ok_or(wrong)?,
    })
}

fn read_digest(text: &str) -> Option<Digest> {
    let digits = text.chars().map(|digit| digit.to_digit(16));
    let digits = digits.collect::<Option<Vec<_>>>()?;
    let bytes = digits.chunks(2).map(|pair| match pair {
        [high, low] => Some((high * 16 + low) as u8),
        _ => None,
    });
    bytes.collect::<Option<Vec<_>>>()?.try_into().ok()
}

pub(super) fn read_item(item: &Value, blocks: &Blocks) -> Result<Built> {
    let mut built = read_record(&item["dataset"], blocks)?;
    let data = &mut built.dataset;
    if let Some(domains) = is_given(item.get("operands").and_then(|all| all.get("domains"))) {
        let domains = domains.as_object().ok_or("`domains` is an object")?;
        let domains = domains.iter().map(|(name, domain)| {
            let domain = read_domain(name, domain, &data.sources, blocks)?;
            Ok((name.clone(), domain))
        });
        data.domains = domains.collect::<Result<IndexMap<_, _>>>()?;
    }
    if let Some(signals) = is_given(item.get("signals")) {
        for (name, signal) in signals.as_object().ok_or("`signals` is an object")? {
            let signal = SignalType::coerce_str(signal.as_str().unwrap_or_default(), "signals");
            let signal = signal.map_err(|error| error.message)?;
            let apart = data.domains.values_mut();
            let apart = apart.flat_map(|domain| domain.sources.iter_mut());
            let sources = data.sources.iter_mut().chain(apart);
            for source in sources.filter(|source| *source.name == **name) {
                source.signal = Some(signal).filter(|signal| *signal != SignalType::Auto);
            }
        }
    }
    let repetition = item.get("repetition").unwrap_or(&Value::Null);
    data.scans.repetition = text(repetition, "repetition")?.map(str::to_owned);
    data.scans.aggregate = is_given(item.get("aggregate"))
        .map(|aggregate| read_aggregate(aggregate, data.task))
        .transpose()?
        .flatten();
    if let Some(folds) = is_given(item.get("folds")) {
        let folds = folds.as_array().ok_or("`folds` is a list")?;
        let places = data.rows.names.iter().map(SampleName::as_str).zip(0..);
        let places = places.collect::<RowsByName>();
        let folds = folds.iter().enumerate();
        let folds = folds.map(|(number, fold)| read_fold(number, fold, &places, blocks));
        data.listed_folds = folds.collect::<Result<_>>()?;
    }
    Ok(built)
}

/// The number of the cross-validation that a fold is a part of, from its metadata `repetition`.
pub(crate) fn fold_repetition(metadata: Option<&Value>) -> Result<u32> {
    let Some(metadata) = is_given(metadata) else {
        return Ok(0);
    };
    closed(metadata, &[], &["repetition"])?;
    let Some(number) = is_given(metadata.get("repetition")) else {
        return Ok(0);
    };
    let read = number
        .as_u64()
        .and_then(|number| u32::try_from(number).ok());
    read.ok_or_else(|| format!("The `repetition` of a fold is the number of its cross-validation, 0 for the first one, and not {number}"))
}

fn read_fold(
    number: usize,
    fold: &Value,
    places: &RowsByName<'_>,
    blocks: &Blocks,
) -> Result<ListedFold> {
    let sides = ["train_sample_ids", "validation_sample_ids"];
    closed(fold, &sides, &["fold_id", "metadata"])?;
    let repetition = fold_repetition(fold.get("metadata"))?;
    let id = text(fold.get("fold_id").unwrap_or(&Value::Null), "fold_id")?;
    let id = id.map_or_else(|| format!("fold{number}"), str::to_owned);
    let count = places.len();
    let rows = sides.map(|side| read_rows(&fold[side], count, blocks));
    if let [Ok(Some(train)), Ok(Some(validation))] = rows {
        return Ok(ListedFold {
            id: id.into(),
            train: train.into(),
            validation: validation.into(),
            repetition,
        });
    }
    let side = |key: &str| blocks.labels(&fold[key], false);
    let [train, validation] = [side(sides[0])?, side(sides[1])?];
    let lost = |codes: &Codes| {
        let words = codes.words().iter();
        let lost = words.filter(|word| !places.contains_key(&***word));
        lost.map(|word| word.to_string()).collect::<Vec<_>>()
    };
    let mut names = lost(&train);
    names.extend(lost(&validation));
    if let Some(first) = names.first() {
        let count = names.iter().collect::<std::collections::HashSet<_>>().len();
        return Err(format!("The fold {number} attached to the dataset has {count} rows that the dataset does not have, as {first}: write the names of its samples, or their numbers when they have no names."));
    }
    let rows = |codes: &Codes| {
        let words = codes.words().iter().map(|word| places[&**word]);
        let words = words.collect::<Vec<_>>();
        let rows = codes.rows().iter().map(|code| words[*code as usize]);
        rows.collect()
    };
    Ok(ListedFold {
        id: id.into(),
        train: rows(&train),
        validation: rows(&validation),
        repetition,
    })
}

fn read_aggregate(value: &Value, task: Option<Task>) -> Result<Option<Aggregate>> {
    let Some(fields) = aggregate_fields(value.clone())? else {
        return Ok(None);
    };
    closed(
        &Value::Object(fields.clone()),
        &["column"],
        &["method", "exclude_outliers"],
    )?;
    let usual = match task {
        Some(Task::Classification) => "vote",
        _ => "mean",
    };
    let method = fields.get("method").and_then(Value::as_str);
    let method = AggregateMethod::coerce_str(method.unwrap_or(usual), "aggregate.method");
    Ok(Some(Aggregate {
        column: fields["column"].as_str().unwrap_or_default().to_owned(),
        method: method.map_err(|error| error.message)?,
        exclude_outliers: fields.get("exclude_outliers") == Some(&json!(true)),
    }))
}

/// The rows of a domain. They have their own `sources`, or in `rows` the cells of each row by its
/// name: under `feature_ids`, or under the columns of the sources of the dataset side by side.
fn read_domain(name: &str, domain: &Value, like: &[Source], blocks: &Blocks) -> Result<Domain> {
    let fields = ["mode", "origins", "sources", "names", "rows", "feature_ids"];
    closed(domain, &[], &fields)?;
    let mode = match domain.get("mode") {
        None => DomainMode::Independent,
        Some(mode) => DomainMode::parse(mode.as_str().unwrap_or_default())?,
    };
    let wrong = || format!("invalid reference domain `{name}`");
    if let Some(names) = domain.get("names") {
        let rows = blocks.labels(names, false)?;
        let rows = (0..rows.rows().len()).filter_map(|row| rows.text(row));
        let rows = rows.collect::<Vec<_>>();
        let names = sample_names(rows.iter().copied())?;
        let sources = domain.get("sources").and_then(Value::as_array);
        let sources = sources.ok_or_else(wrong)?.iter();
        let sources = sources
            .map(|source| WrittenSource::read(source, blocks, false)?.aligned(&names, false));
        return Ok(Domain {
            mode,
            sources: sources.collect::<Result<_>>()?,
            origins: blocks.labels(&domain["origins"], false)?,
            names: rows.into_iter().map(Name::from).collect(),
        });
    }
    let rows = domain.get("rows").and_then(Value::as_object);
    let rows = rows.ok_or_else(wrong)?;
    let cell = |cell: &Value| match cell {
        Value::Null => Some(f64::NAN),
        cell => cell.as_f64(),
    };
    let lines = rows
        .values()
        .map(|row| row.as_array()?.iter().map(cell).collect());
    let lines = lines.collect::<Option<Vec<Vec<f64>>>>().ok_or_else(wrong)?;
    let origin = |row: &String| {
        let origin = domain.get("origins").and_then(|origins| origins.get(row));
        origin
            .map_or(Some(&**row), Value::as_str)
            .map(str::to_owned)
    };
    let origins = rows.keys().map(|row| origin(row).map(Some));
    let origins = origins.collect::<Option<Vec<_>>>().ok_or_else(wrong)?;
    let features = domain.get("feature_ids").map(strings).transpose()?;
    let features = features.filter(|features| !features.is_empty());
    let like = match features {
        None => like.to_vec(),
        Some(features) => {
            let source = like
                .first()
                .map_or("x".into(), |source| source.name.clone());
            let axes = [Axis::new("feature", features.len())];
            let none = Values::Numbers(Parts::new([]));
            vec![Source {
                features: Some(features.into_iter().map(Name::from).collect()),
                ..Source::new(source, Representation::NumericTable, none, axes)
            }]
        }
    };
    let widths = like
        .iter()
        .map(Source::columns)
        .collect::<Result<Vec<_>>>()?;
    let width = widths.iter().sum::<usize>();
    if lines.iter().any(|line| line.len() != width) {
        return Err(wrong());
    }
    let mut start = 0;
    let sources = like.into_iter().zip(widths).map(|(source, width)| {
        let cells = lines.iter().flat_map(|line| &line[start..start + width]);
        let cells = cells.copied().collect::<Vec<_>>();
        start += width;
        let cells = super::source::matrix_from(cells, lines.len(), width);
        Source {
            values: super::source::values_of(source.representation, cells),
            places: Places::Same,
            ..source
        }
    });
    Ok(Domain {
        mode,
        sources: sources.collect(),
        names: rows.keys().map(|name| name.as_str().into()).collect(),
        origins: Codes::of(origins),
    })
}

#[cfg(test)]
#[path = "record_tests.rs"]
mod tests;
