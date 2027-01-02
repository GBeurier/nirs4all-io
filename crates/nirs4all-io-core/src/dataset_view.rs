// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Read and edit the rows of a dataset while the host keeps the matrices.
use crate::bands::{band_positions, bands_in, training_columns};
use crate::dataset_item::rows_of_shapes;
use crate::dataset_rows::{
    check_paired, metadata_column, DatasetRows, Groups, Partitions, RowSource,
};
use crate::public_dataset::{metadata_text, DECLARED_COLUMNS, NUMBERED};
use crate::pyfmt::{nanmean, nanstd, py_repr, py_str_scalar};
use crate::row_settings::Declared;
use crate::spec::enums::{HeaderUnit, SignalType};
use crate::targets::ReadTargets;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

type Result<T> = std::result::Result<T, String>;
const INDEX: [&str; 4] = ["sample", "partition", "origin", "augmentation"];

/// Only the declarations in `rows` go to a run. Marks belong to the view.
#[derive(Default, Clone, Serialize, Deserialize)]
pub struct DatasetView {
    rows: DatasetRows,
    tags: IndexMap<String, Vec<Value>>,
    augmentations: Vec<String>,
    forced: Vec<bool>,
    detected: Option<String>,
    // The first row whose name may still come from add_metadata.
    named: usize,
    // A view filled by add_samples uses row numbers until the rows have names.
    positions_as_ids: bool,
    // A temporary text cell can turn the whole column into text. Keep the original cells for later edits.
    original_cells: HashMap<String, Vec<Value>>,
}

fn read<T: serde::de::DeserializeOwned>(value: Value) -> Result<T> {
    serde_json::from_value(value).map_err(|error| error.to_string())
}

/// The name of a copy of a row, as in the record: `number` counts the copies of the dataset.
pub(crate) fn copy_name(row: &str, number: usize) -> String {
    format!("{row}:copy{number}")
}

fn list(value: &Value) -> &[Value] {
    value
        .as_array()
        .map_or_else(|| std::slice::from_ref(value), Vec::as_slice)
}

fn comparison(text: &str) -> Option<impl Fn(f64) -> bool> {
    let number = |s: &str| s.trim().parse::<f64>().ok().filter(|v| v.is_finite());
    let text = text.trim();
    let (low, high, exclude) = if let Some((a, b)) = text.split_once("..") {
        if a.is_empty() && b.is_empty() {
            return None;
        }
        (
            if a.is_empty() {
                f64::NEG_INFINITY
            } else {
                number(a)?
            },
            if b.is_empty() {
                f64::INFINITY
            } else {
                number(b)?
            },
            false,
        )
    } else {
        let op = ["<=", ">=", "==", "!=", "<>", "<", ">", "="]
            .into_iter()
            .find(|op| text.starts_with(op))?;
        let n = number(&text[op.len()..])?;
        match op {
            "<=" => (f64::NEG_INFINITY, n, false),
            ">=" => (n, f64::INFINITY, false),
            "<" => (n, f64::INFINITY, true),
            ">" => (f64::NEG_INFINITY, n, true),
            _ => (n, n, matches!(op, "!=" | "<>")),
        }
    };
    Some(move |x| (low <= x && x <= high) != exclude)
}

fn equal(a: &Value, b: &Value) -> bool {
    a == b
        || (a.is_number()
            && b.is_number()
            && (a.is_f64() || b.is_f64())
            && a.as_f64() == b.as_f64())
}

/// Select rows, copies included, in the order of a normalized public dataset record.
pub fn row_mask(record: &Value, selector: &Value) -> Result<Vec<bool>> {
    if !selector.is_object() {
        return Err("give a selector with partition, sample or metadata columns".into());
    }
    let rows = record_rows(record)?;
    let view = DatasetView {
        rows,
        ..DatasetView::default()
    };
    let mut keep = vec![false; view.originals()];
    for row in view.positions(selector, false, false)? {
        keep[row] = true;
    }
    Ok(keep)
}

fn record_rows(record: &Value) -> Result<DatasetRows> {
    let data = &record["dataset"];
    Ok(DatasetRows {
        sample_ids: read(data["sample_ids"].clone())?,
        partitions: read(data["partitions"]["values"].clone())?,
        metadata: data["metadata"].as_object().cloned().unwrap_or_default(),
        ..DatasetRows::default()
    })
}

impl DatasetView {
    /// Recover the declarations of a normalized table saved without its view.
    pub fn from_record(record: &Value) -> Result<Self> {
        let data = &record["dataset"];
        let mut rows = record_rows(record)?;
        rows.name = read(data["name"].clone())?;
        rows.task_type = read(data["task_type"].clone())?;
        let columns = &record[DECLARED_COLUMNS];
        rows.numbered_rows = record[NUMBERED] == true;
        rows.groups = read(columns["groups"].clone())?;
        rows.repetition = read(columns["repetition"].clone())?;
        rows.identity.sample_id = read(columns["sample_id"].clone())?;
        rows.identity.observation_id = read(columns["observation_id"].clone())?;
        rows.independent_unit_ids = read(columns["independent_unit_ids"].clone())?;
        rows.group_ids = read(data["groups"]["values"].clone())?;
        rows.origin_ids = read(record["origin_ids"].clone())?;
        rows.unit_ids = read(data["independent_unit_ids"].clone())?;
        rows.repetition_ids = read(data["repetition_ids"].clone())?;
        rows.fold_ids = read(record["fold_ids"].clone())?;
        let mut measured = rows.sample_ids.as_ref().unwrap().len();
        if let Some(copies) = record["copy_of"].as_array() {
            let ids: Vec<String> = read(data["sample_ids"].clone())?;
            measured = copies.iter().take_while(|v| v.is_null()).count();
            let originals: Vec<String> = read(json!(copies[measured..]))
                .map_err(|_| "Copies must follow the measured rows")?;
            rows.copies = crate::public_dataset::selected_rows(&ids[..measured], &originals)?;
            for cells in rows.metadata.values_mut().filter_map(Value::as_array_mut) {
                cells.truncate(measured);
            }
        }
        for source in data["sources"].as_array().into_iter().flatten() {
            let axis = source["axis_coordinates"]
                .get("feature")
                .unwrap_or(&source["feature_names"]);
            let texts = |names: &Vec<Value>| names.iter().map(py_str_scalar).collect();
            let headers = axis.as_array().map(texts);
            let mask = source["presence_mask"]["values"]
                .as_array()
                .into_iter()
                .flatten();
            rows.sources.push(RowSource {
                name: read(source["name"].clone())?,
                shape: read(source["array"]["shape"].clone())?,
                headers,
                counted: source["counted"] == true,
                unit: read(source["axis_units"]["feature"].clone())?,
                absent: mask
                    .enumerate()
                    .filter_map(|(i, v)| (v == false).then_some(i))
                    .collect(),
                ..Default::default()
            });
        }
        let (names, width) = crate::training_record::target_labels(data);
        rows.target_names = names;
        rows.counted_targets = data["counted_targets"] == true;
        rows.target_dtype = read(data["y"]["dtype"].clone())?;
        rows.targets = vec![Vec::new(); width];
        let values = data["y"]["values"].as_array().into_iter().flatten();
        for (i, row) in values.take(measured).enumerate() {
            let mask = list(&data["target_mask"]["values"][i]);
            for (j, cell) in list(row).iter().enumerate() {
                let missing = mask.get(j).is_some_and(|v| v == false);
                rows.targets[j].push(if missing { Value::Null } else { cell.clone() });
            }
        }
        Self::new(rows).map(|(view, _)| view)
    }

    /// Place the rows once. The caller applies the returned order to its matrices.
    pub fn new(mut rows: DatasetRows) -> Result<(Self, Option<Vec<usize>>)> {
        let order = rows.place()?;
        let mut view = Self {
            forced: vec![false; rows.sources.len()],
            rows,
            ..Self::default()
        };
        let n = view.parts().len();
        for src in &mut view.rows.sources {
            src.shape.0 = n;
        }
        for (name, value) in std::mem::take(&mut view.rows.metadata) {
            let Value::Array(cells) = value else {
                return Err("A metadata column is a list of cells".into());
            };
            view.set_column(name, cells);
        }
        view.name_rows()?;
        if !view.rows.numbered_rows {
            view.named = view.originals();
        }
        view.labels(view.originals())?;
        view.detected = view.targets()?.map(|found| found.task.into());
        Ok((view, order))
    }

    pub fn declared(&self) -> &DatasetRows {
        &self.rows
    }

    fn parts(&self) -> &[String] {
        match &self.rows.partitions {
            Partitions::Named(names) => names,
            _ => &[],
        }
    }

    fn originals(&self) -> usize {
        self.parts().len().saturating_sub(self.rows.copies.len())
    }

    fn origin(&self, row: usize) -> usize {
        if row < self.originals() {
            row
        } else {
            self.rows.copies[row - self.originals()]
        }
    }

    fn name_rows(&mut self) -> Result<()> {
        let n = self.originals();
        let r = &mut self.rows;
        let (names, _) = r.names(&mut r.metadata.clone(), n)?;
        if let Some(ids) = &mut r.sample_ids {
            for (id, name) in ids.iter_mut().zip(names.unwrap()) {
                *id = name.into();
            }
        } else {
            r.identity.sample_id = r.sample_name_column().cloned();
            r.numbered_rows = names.is_none();
            let mut ids = names.unwrap_or_else(|| crate::public_dataset::row_numbers(n));
            for (i, &row) in r.copies.iter().enumerate() {
                ids.push(copy_name(&ids[row], i));
            }
            r.sample_ids = Some(ids.into_iter().map(Value::from).collect());
        }
        Ok(())
    }

    fn id(&self, row: usize) -> Value {
        if self.positions_as_ids && self.rows.numbered_rows {
            json!(row)
        } else {
            self.rows.sample_ids.as_ref().unwrap()[row].clone()
        }
    }

    fn labels(&mut self, start: usize) -> Result<()> {
        let n = self.originals();
        let r = &mut self.rows;
        if r.sample_column()
            .is_some_and(|c| !r.metadata.contains_key(c))
        {
            return Ok(());
        }
        let Some(ids) = &r.sample_ids else {
            return Ok(());
        };
        let ids = ids.iter().map(py_str_scalar).collect::<Vec<_>>();
        r.label_rows(start, &ids[..n])?;
        if r.independent_unit_ids.is_some() && r.repetition_ids.is_none() {
            r.repetition_ids = Some(ids);
        }
        Ok(())
    }

    fn places(&self, ids: &Value) -> Result<Vec<usize>> {
        let names = (0..self.parts().len()).map(|i| py_str_scalar(&self.id(i)));
        let known: HashMap<_, _> = names.zip(0..).collect();
        list(ids)
            .iter()
            .map(|id| {
                known
                    .get(&py_str_scalar(id))
                    .copied()
                    .ok_or_else(|| format!("The dataset has no sample {}", py_repr(id)))
            })
            .collect()
    }

    fn column(&self, key: &str) -> Result<&[Value]> {
        if self.rows.metadata.is_empty() {
            return Err("No metadata available".into());
        }
        crate::dataset_rows::column(&self.rows.metadata, key)
    }

    /// Rows in input order. Index and tag reads match a copy itself. Matrix reads
    /// include copies of selected originals and can also name a copy directly.
    pub fn positions(
        &self,
        selector: &Value,
        include_augmented: bool,
        individual: bool,
    ) -> Result<Vec<usize>> {
        let n = if individual || include_augmented {
            self.parts().len()
        } else {
            self.originals()
        };
        let mut rows: Vec<_> = (0..n).collect();
        for (key, wanted) in selector.as_object().into_iter().flatten() {
            let values = list(wanted);
            match key.as_str() {
                "sample" => {
                    let selected: HashSet<_> = self.places(wanted)?.into_iter().collect();
                    rows.retain(|i| {
                        selected.contains(i) || !individual && selected.contains(&self.origin(*i))
                    });
                }
                "partition" => {
                    if wanted != "all" {
                        let parts = self.parts();
                        rows.retain(|&i| values.iter().any(|name| name == &parts[i]));
                    }
                }
                _ => {
                    let (cells, tag) = self.selector_column(key)?;
                    let compare = wanted
                        .as_str()
                        .and_then(comparison)
                        .filter(|_| cells.iter().all(|c| c.is_null() || c.is_number()));
                    rows.retain(|&i| {
                        let row = if !individual || !tag {
                            self.origin(i)
                        } else {
                            i
                        };
                        let cell = cells.get(row).unwrap_or(&Value::Null);
                        match &compare {
                            Some(compare) => cell.as_f64().is_some_and(compare),
                            None => values.iter().any(|v| equal(v, cell)),
                        }
                    })
                }
            }
        }
        Ok(rows)
    }

    fn selector_column(&self, key: &str) -> Result<(&[Value], bool)> {
        match self.tags.get(key) {
            Some(cells) => Ok((cells, true)),
            None => self.column(key).map(|cells| (cells, false)).map_err(|_| {
                format!(
                    "Unknown selector '{key}'. Select by partition, sample, tag or metadata column"
                )
            }),
        }
    }

    /// Indices into the matrix, the metadata table or the targets.
    pub fn indices(&self, kind: &str, options: &Value) -> Result<Vec<usize>> {
        if kind == "places" {
            return self.places(&options["sample"]);
        }
        let selector = &options["selector"];
        let mut filters;
        let selector = if kind == "y" && matches!(selector["y"].as_str(), Some("raw" | "numeric")) {
            filters = selector.clone();
            filters.as_object_mut().unwrap().remove("y");
            &filters
        } else {
            selector
        };
        let mut rows = self.positions(selector, options["include_augmented"] != false, false)?;
        if kind == "y" || kind == "metadata" {
            if !self.rows.copies.is_empty() {
                for row in &mut rows {
                    *row = self.origin(*row);
                }
            }
            if kind == "y" {
                let count = self.rows.targets.first().map_or(0, Vec::len);
                if count > self.originals() {
                    check_paired(count, "targets", &self.parts()[..self.originals()])?;
                }
                rows.retain(|&i| i < count);
            }
        }
        Ok(rows)
    }

    fn index(&self, col: &str, rows: &[usize]) -> Result<Value> {
        if !INDEX.contains(&col) {
            return Err(format!(
                "Unknown index column '{col}': read one of {INDEX:?}"
            ));
        }
        Ok(rows
            .iter()
            .map(|&i| match col {
                "sample" => self.id(i),
                "partition" => json!(self.parts()[i]),
                "origin" => self.id(self.origin(i)),
                _ => json!(i
                    .checked_sub(self.originals())
                    .and_then(|at| self.augmentations.get(at))),
            })
            .collect())
    }

    fn targets(&self) -> Result<Option<ReadTargets>> {
        self.rows.read_targets(&self.parts()[..self.originals()])
    }

    fn summary(&self) -> Result<Value> {
        let r = &self.rows;
        let mut parts = IndexMap::<&str, usize>::new();
        for part in &self.parts()[..self.originals()] {
            *parts.entry(part).or_default() += 1;
        }
        let classes = self.targets()?.map(|read| {
            read.columns[0]
                .iter()
                .filter(|x| !x.is_nan())
                .map(|&x| (x + 0.).to_bits())
                .collect::<HashSet<_>>()
                .len()
        });
        let widths = r.sources.iter().map(|s| s.shape.1).collect::<Vec<_>>();
        let how = r.aggregate.as_ref().and_then(Declared::given);
        let repetition = r.sample_column();
        let aggregate = match &r.aggregate {
            Some(Declared::Refused) => None,
            _ => how
                .map(|h| &h.column)
                .filter(|c| !c.is_empty())
                .or_else(|| r.repetition.as_ref().and_then(Declared::given)),
        };
        let features = if widths.len() == 1 {
            json!(widths[0])
        } else {
            json!(widths)
        };
        Ok(json!({
            "name": r.name, "target_names": r.target_labels(), "num_samples": self.parts().len(), "partitions": parts,
            "copies": r.copies.len(), "n_sources": r.sources.len(),
            "num_features": features, "sources": r.sources, "num_targets": r.targets.len(),
            "task_type": r.task_type.as_ref().or(self.detected.as_ref()),
            "task_type_declared": r.task_type.is_some(), "num_classes": classes,
            "metadata_columns": r.metadata.keys().collect::<Vec<_>>(),
            "tags": self.tags.keys().collect::<Vec<_>>(), "folds": r.folds,
            "groups_column": r.group_column(), "independent_unit_ids": r.independent_unit_ids,
            "identity": r.identity, "repetition": repetition, "aggregate": aggregate,
            "settings": {
                "task_type": r.task_type, "aggregate": r.aggregate, "repetition": r.repetition
            }
        }))
    }

    fn repetitions(&self) -> Result<Value> {
        let mut groups = IndexMap::new();
        if let Some(column) = self.rows.sample_column() {
            let cells = self.column(column)?;
            let labels = self.rows.origin_ids.as_deref().unwrap_or_default();
            for (i, key) in labels.iter().take(self.originals()).enumerate() {
                let (_, rows) = groups.entry(key).or_insert_with(|| {
                    let cell = cells
                        .get(i)
                        .filter(|v| metadata_text(v).as_ref() == Some(key));
                    (cell.cloned().unwrap_or_else(|| json!(key)), Vec::new())
                });
                rows.push(i);
            }
        }
        let groups: Vec<_> = groups.into_values().collect();
        let sizes = groups.iter().map(|(_, rows)| rows.len());
        let min = sizes.clone().min().unwrap_or(0);
        let max = sizes.clone().max().unwrap_or(0);
        let counts: Vec<_> = sizes.map(|size| size as f64).collect();
        Ok(
            json!({"groups":groups,"stats":{"n_groups":groups.len(),"min":min,"max":max,"is_variable":min!=max,
            "mean":nanmean(&counts).unwrap_or(0.),"std":nanstd(&counts).unwrap_or(0.)}}),
        )
    }

    fn numeric(&self, options: &Value) -> Result<Value> {
        let name = options["column"].as_str().ok_or("Give a metadata column")?;
        let method = options["method"].as_str().unwrap_or("label");
        if !matches!(method, "label" | "onehot") {
            return Err(format!("Unknown method: {method}. Use 'label' or 'onehot'"));
        }
        let cells = self.column(name)?;
        let rows = self.indices("metadata", options)?;
        let cell = |i: usize| cells.get(i).unwrap_or(&Value::Null);
        if method == "label" && cells.iter().all(|v| v.is_number() || v.is_null()) {
            return Ok(
                json!({"values":rows.into_iter().map(cell).collect::<Vec<_>>(),"how":{"method":"numeric"}}),
            );
        }
        let mut classes = (0..self.originals()).map(cell).collect::<Vec<_>>();
        classes.sort_by(|a, b| match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => x.total_cmp(&y),
            _ => a
                .is_null()
                .cmp(&b.is_null())
                .then_with(|| py_str_scalar(a).cmp(&py_str_scalar(b))),
        });
        classes.dedup();
        let positions: HashMap<_, _> = classes.iter().copied().zip(0..).collect();
        let values: Value = rows
            .into_iter()
            .map(|row| {
                let place = positions[cell(row)];
                if method == "label" {
                    json!(place)
                } else {
                    (0..classes.len())
                        .map(|i| json!(usize::from(i == place)))
                        .collect()
                }
            })
            .collect();
        Ok(json!({"values":values,"how":{"method":method,"classes":classes}}))
    }

    fn current_names<'a>(&self, options: &'a Value) -> Result<&'a [Value]> {
        let names = options["current_names"]
            .as_array()
            .map_or(&[][..], Vec::as_slice);
        let count = self.rows.sources.len();
        if !names.is_empty() && names.len() != count {
            return Err(format!("{count} sources need one name each, got {names:?}"));
        }
        Ok(names)
    }

    fn source(&self, number: usize) -> Result<&RowSource> {
        self.rows.sources.get(number).ok_or_else(|| {
            format!(
                "The dataset has {} sources, and no source {number}",
                self.rows.sources.len()
            )
        })
    }

    /// Ask about the rows or columns without reading a matrix.
    pub fn ask(&self, operation: &str, options: &Value) -> Result<Value> {
        let name = options["name"].as_str().unwrap_or_default();
        let src = source_number(options)?;
        let selected = || self.positions(&options["selector"], true, true);
        match operation {
            "places" => Ok(json!(self.indices(operation, options)?)),
            "measured_rows" => self.measured_rows(options),
            "selected_record" => {
                let selected = self.measured_rows(options)?;
                let mut record = options["record"].clone();
                record["parent"] = crate::public_dataset::row_parent(&record)?;
                let original = selected
                    .get("original_ids")
                    .unwrap_or(&selected["sample_ids"]);
                let known: Vec<String> = read(original.clone())?;
                let keep = row_mask(&record, &json!({"sample":known}))?;
                crate::training_record::keep_rows(&mut record, &keep);
                record.as_object_mut().unwrap().remove("copy_of");
                if selected.get("original_ids").is_some() {
                    let names: Vec<Value> = read(selected["sample_ids"].clone())?;
                    if names.len() != known.len() {
                        return Err(format!("{} rows need one sample id each", known.len()));
                    }
                    let names = known.iter().cloned().zip(names.iter().map(py_str_scalar));
                    crate::training_record::rename_rows(&mut record, &names.collect());
                    record.as_object_mut().unwrap().remove("numbered_rows");
                }
                let groups = options.get("groups").or_else(|| selected.get("groups"));
                if let Some(values) = groups {
                    record["dataset"]["groups"] =
                        json!({"dtype":"object","shape":[known.len()],"values":values});
                }
                if let Some(columns) = options.get("metadata").or_else(|| selected.get("metadata"))
                {
                    let data = record["dataset"].as_object_mut().unwrap();
                    data.remove("metadata");
                    if columns != &json!({}) {
                        data.insert("metadata".into(), columns.clone());
                    }
                }
                let fields = record.as_object_mut().unwrap();
                if let Some(mut declared) = fields.remove(DECLARED_COLUMNS) {
                    if groups.is_some() {
                        declared.as_object_mut().unwrap().remove("groups");
                    }
                    crate::dataset_rows::keep_columns(&mut record, declared);
                }
                Ok(record)
            }
            "rows" => {
                let rows = self.indices("x", options)?;
                let mut table = json!({"position":rows});
                for key in INDEX {
                    table[key] = self.index(key, &rows)?;
                }
                Ok(table)
            }
            "source_name" => Ok(self
                .current_names(options)?
                .get(src)
                .cloned()
                .unwrap_or_default()),
            "selector_cells" => {
                if name == "partition" {
                    return Ok(json!({"values": self.parts()}));
                }
                let (cells, tag) = self.selector_column(name)?;
                let present = cells.iter().enumerate().filter(|(_, cell)| !cell.is_null());
                if tag {
                    Ok(json!({"values": present.map(|(_, cell)| cell).collect::<Vec<_>>()}))
                } else {
                    // A host can keep dates and other typed metadata in its own table.
                    Ok(json!({"positions": present.map(|(i, _)| i).collect::<Vec<_>>()}))
                }
            }
            "index_column" => self.index(name, &selected()?),
            "get_tag" => {
                let tag = self
                    .tags
                    .get(name)
                    .ok_or_else(|| format!("Unknown tag '{name}'"))?;
                Ok(selected()?.iter().map(|&i| tag[i].clone()).collect())
            }
            "metadata" => {
                let rows = self.indices(operation, options)?;
                let mut table = Map::new();
                for (key, cells) in &self.rows.metadata {
                    table.insert(
                        key.clone(),
                        rows.iter().map(|&i| cells[i].clone()).collect(),
                    );
                }
                Ok(table.into())
            }
            "metadata_numeric" => self.numeric(options),
            "y" => {
                let rows = self.indices(operation, options)?;
                let raw = options["selector"]["y"] == "raw";
                let targets = if raw { None } else { self.targets()? };
                Ok(rows
                    .into_iter()
                    .map(|i| match &targets {
                        None => self
                            .rows
                            .targets
                            .iter()
                            .map(|col| col[i].clone())
                            .collect::<Value>(),
                        Some(read) => read.columns.iter().map(|col| json!(col[i])).collect(),
                    })
                    .collect())
            }
            "source" => Ok(json!(self.source(src)?)),
            "signal" => {
                let source = self.source(src)?;
                let forced = self.forced[src];
                let signal = source.signal.as_deref().unwrap_or("auto");
                let detect = options["redetect"] == true
                    || (!forced && (signal == "auto" || options["detect"] == true));
                if !detect {
                    return Ok(
                        json!({"signal":signal,"detect":false,"confidence":1.0,"reason":"User-specified"}),
                    );
                }
                let position = self.positions(&json!({"partition":"train"}), true, false)?;
                if position.is_empty() || source.shape.1 == 0 {
                    return Ok(empty_signal());
                }
                let bands =
                    band_positions(source.headers.as_deref().unwrap_or_default()).filter(|v| {
                        !v.is_empty() && matches!(source.unit.as_deref(), Some("nm" | "cm-1"))
                    });
                let unit = if bands.is_some() {
                    source.unit.as_deref().unwrap_or("nm")
                } else {
                    "nm"
                };
                Ok(
                    json!({"detect":true,"position":position,"bands":bands,"unit":unit,"cols":source.shape.1}),
                )
            }
            "bands" => {
                let source = self.source(src)?;
                let names = source.headers.as_ref().ok_or_else(|| {
                    format!("The columns of source {src} have no headers: give headers and header_unit with the samples")
                })?;
                let bands = match options["unit"].as_str() {
                    None => band_positions(names)
                        .ok_or_else(|| format!("The headers of source {src} are not numbers"))?,
                    Some(unit) => bands_in(names, source.unit.as_deref().unwrap_or(""), unit)
                        .map_err(|e| {
                            format!("Source {src} of dataset '{}': {e}", self.rows.name)
                        })?,
                };
                Ok(json!(bands))
            }
            "summary" => self.summary(),
            "repetitions" => self.repetitions(),
            "copies" => Ok(json!(self.rows.copies)),
            "check_row_counts" => {
                let parts = &self.parts()[..self.originals()];
                check_paired(
                    self.rows.targets.first().map_or(0, Vec::len),
                    "targets",
                    parts,
                )?;
                check_paired(self.metadata_len(), "metadata", parts)?;
                Ok(Value::Null)
            }
            _ => Err(format!("Unknown dataset question '{operation}'")),
        }
    }

    /// The rows to score, with their original names for the link to the training set.
    fn measured_rows(&self, options: &Value) -> Result<Value> {
        let positions = self.positions(&options["selector"], false, false)?;
        let numbered = self.rows.numbered_rows;
        let names = self.rows.sample_ids.as_deref().unwrap_or_default();
        let chosen = positions.iter().map(|&i| &names[i]).collect::<Vec<_>>();
        let mut result = json!({"position":positions,"sample_ids":chosen,"numbered_rows":numbered});
        let column = |key| -> Result<Value> {
            let cells = self.column(key)?;
            Ok(positions
                .iter()
                .map(|&i| cells.get(i).cloned().unwrap_or_default())
                .collect())
        };
        let ids = match options.get("sample_ids").filter(|v| !v.is_null()) {
            Some(ids) => Some(ids.clone()),
            None => options["sample_id_column"]
                .as_str()
                .map(column)
                .transpose()?,
        };
        if let Some(ids) = ids {
            result["original_ids"] = result["sample_ids"].take();
            result["sample_ids"] = ids;
            result["numbered_rows"] = false.into();
        }
        if let Some(name) = options["group_column"].as_str() {
            result["groups"] = column(name)?;
        }
        if let Some(columns) = options["metadata_columns"].as_array() {
            result["metadata"] = json!({});
            for name in columns {
                let key = name
                    .as_str()
                    .ok_or("give the name of each metadata column")?;
                result["metadata"][key] = column(key)?;
            }
        }
        Ok(result)
    }

    fn add_samples(&mut self, options: &Value, copies: bool) -> Result<Value> {
        let fields = ["sources", "wavelengths", "feature_names", "unit"];
        if !copies {
            for (key, _) in options.as_object().into_iter().flatten() {
                let key = key.as_str();
                if !fields.contains(&key)
                    && !matches!(
                        key,
                        "shapes" | "sample" | "partition" | "current_names" | "selector"
                    )
                {
                    return Err(format!("`add_samples` reads the indexes 'partition' and 'sample', and not '{key}'. Give other columns with `add_metadata`."));
                }
            }
        }
        let shapes: Vec<(usize, usize)> = read(options["shapes"].clone())?;
        let count = shapes.first().ok_or("Give at least one source")?.0;
        let start = self.parts().len();
        if shapes.iter().any(|s| s.0 != count) {
            return Err(format!(
                "All feature sources must have the same sample count, got {:?}",
                shapes.iter().map(|s| s.0).collect::<Vec<_>>()
            ));
        }
        let fields = fields
            .into_iter()
            .filter_map(|key| options.get(key).map(|value| (key.into(), value.clone())))
            .collect();
        let rows = rows_of_shapes(fields, &shapes)?;
        let given = rows.source_bands();
        let incoming = rows.sources;
        let mut sources = self.rows.sources.clone();
        // A host can supply the names of its matrices separately, as Python's source_name does.
        for (source, name) in sources.iter_mut().zip(self.current_names(options)?) {
            source.name = read(name.clone())?;
        }
        if sources.is_empty() && !copies {
            sources.clone_from(&incoming);
        }
        let names = |sources: &[RowSource]| {
            sources
                .iter()
                .filter_map(|s| s.name.clone())
                .collect::<Vec<_>>()
        };
        let original = names(&sources);
        let trained = self.rows.source_bands();
        if sources.len() != incoming.len() {
            return Err(format!(
                "Expected {} sources {original:?}, got {} {:?}",
                sources.len(),
                incoming.len(),
                names(&incoming)
            ));
        }
        let mut order = Vec::new();
        let mut warnings = Vec::new();
        let named = sources.iter().chain(&incoming).all(|s| s.name.is_some());
        let mut places: HashMap<_, _> = incoming
            .iter()
            .enumerate()
            .map(|(i, s)| (&s.name, i))
            .collect();
        for (i, source) in sources.iter().enumerate() {
            let at = if named {
                places.remove(&source.name).ok_or_else(|| {
                    format!(
                        "The sources {:?} do not match {original:?}",
                        names(&incoming)
                    )
                })?
            } else {
                i
            };
            let new = &incoming[at];
            let (indices, told) =
                training_columns(&given[at], trained.get(i).unwrap_or(&given[at]))?;
            warnings.extend(told);
            let columns = (!indices.iter().copied().eq(0..new.shape.1)).then_some(indices);
            order.push(json!({"source":at,"columns":columns}));
        }
        let mut origins = vec![];
        let (parts, ids) = if copies {
            let selected = self.positions(&options["selector"], false, false)?;
            let counts = match &options["count"] {
                Value::Null => vec![1; selected.len()],
                Value::Number(_) => vec![read::<usize>(options["count"].clone())?; selected.len()],
                other => read(other.clone())?,
            };
            if counts.len() != selected.len() {
                return Err(format!(
                    "count must have one number for each of the {} selected rows",
                    selected.len()
                ));
            }
            let total = counts
                .iter()
                .try_fold(0usize, |sum, n| sum.checked_add(*n))
                .ok_or("Too many copies")?;
            if total != count {
                let expected = sources
                    .iter()
                    .map(|s| (total, s.shape.1))
                    .collect::<Vec<_>>();
                return Err(format!(
                    "The copies of {} rows have the shapes {expected:?}, and not {shapes:?}",
                    selected.len()
                ));
            }
            for (row, n) in selected.into_iter().zip(counts) {
                origins.extend(std::iter::repeat_n(row, n));
            }
            (
                origins.iter().map(|&i| self.parts()[i].clone()).collect(),
                None,
            )
        } else {
            if !self.rows.copies.is_empty() {
                return Err("Add all the samples before `augment_samples`".into());
            }
            let parts = match &options["partition"] {
                Value::String(name) => vec![name.clone(); count],
                Value::Null => vec!["train".into(); count],
                names => read::<Vec<String>>(names.clone())?,
            };
            (
                parts,
                read::<Option<Vec<Value>>>(options["sample"].clone())?,
            )
        };
        let implicit = ids.is_none();
        let mut known: HashSet<_> = (0..start).map(|i| py_str_scalar(&self.id(i))).collect();
        let old = self.rows.sample_ids.as_deref().unwrap_or_default();
        let new = if let Some(ids) = ids {
            let names = ids.iter().map(crate::dataset_rows::sample_name);
            names
                .map(|v| v.map(Value::from))
                .collect::<Result<Vec<_>>>()?
        } else if copies {
            let numbered = (self.rows.copies.len()..).zip(&origins);
            let name = |(i, &row)| copy_name(&py_str_scalar(&old[row]), i).into();
            numbered.map(name).collect()
        } else {
            let numbers = (start..).map(|i| format!("s{i}"));
            let mut free = numbers.filter(|name| !known.contains(name));
            let numbered = start == 0 || self.rows.numbered_rows;
            (start..start + count)
                .map(|i| {
                    let id = i.to_string();
                    if numbered || known.contains(&id) {
                        free.next().unwrap().into()
                    } else {
                        id.into()
                    }
                })
                .collect()
        };
        if parts.len() != count || new.len() != count {
            return Err(format!(
                "{count} samples need one partition and one sample id each, got {} and {}",
                parts.len(),
                new.len()
            ));
        }
        if !new.iter().all(|id| known.insert(py_str_scalar(id))) {
            return Err("A sample id stands on several rows. Give each row its own id, and name the repetitions with `set_repetition`.".into());
        }
        for s in &mut sources {
            s.shape.0 = start + count;
        }
        if start == 0 {
            self.positions_as_ids = implicit;
        }
        self.rows.numbered_rows = implicit && (start == 0 || self.rows.numbered_rows);
        if !implicit {
            self.named = start + count;
        }
        self.rows
            .sample_ids
            .get_or_insert_with(Vec::new)
            .extend(new);
        self.forced.resize(sources.len(), false);
        self.rows.sources = sources;
        match &mut self.rows.partitions {
            Partitions::Named(names) => names.extend(parts),
            _ => self.rows.partitions = Partitions::Named(parts),
        }
        for tag in self.tags.values_mut() {
            tag.resize(start + count, Value::Null);
        }
        if let Some(Groups::Rows(groups)) = &mut self.rows.groups {
            if !copies && groups.len() == start {
                groups.resize(start + count, Value::Null);
            }
        }
        let new = &self.rows.sample_ids.as_ref().unwrap()[start..];
        if let Some(ids) = &mut self.rows.repetition_ids {
            ids.extend(new.iter().map(py_str_scalar));
        }
        if let Some(folds) = &mut self.rows.fold_ids {
            for &row in &origins {
                folds.push(folds[row].clone());
            }
            folds.resize(start + count, None);
        }
        self.rows.copies.extend(origins);
        if copies {
            self.augmentations.resize(
                self.rows.copies.len(),
                options["augmentation"].as_str().unwrap_or_default().into(),
            );
        }
        if start == 0 && implicit && !self.rows.metadata.is_empty() {
            self.rows.sample_ids = None;
            self.name_rows()?;
        }
        self.labels(self.originals().min(start))?;
        let labels = self.rows.origin_ids.iter().flatten().take(start);
        let known = labels.clone().collect::<HashSet<_>>().len();
        if !copies && known < start.min(labels.count()) && self.rows.sample_column().is_none() {
            warnings.push("No metadata column says which scans are of one sample, so each new row is a sample of its own. Declare `repetition` with the name of that column first.".into());
        }
        let new = (start..start + count)
            .map(|i| self.id(i))
            .collect::<Vec<_>>();
        let warning = (!warnings.is_empty()).then(|| warnings.join("\n"));
        Ok(json!({"order":order,"sample":new,"warning":warning}))
    }

    fn metadata_len(&self) -> usize {
        self.rows
            .metadata
            .values()
            .next()
            .and_then(Value::as_array)
            .map_or(0, Vec::len)
    }

    fn earlier(&self, what: &str, before: usize, after: usize) -> Option<String> {
        let parts = &self.parts()[..self.originals()];
        let part = parts.get(before)?;
        let last = parts.last()?;
        let first = parts.iter().position(|p| p == last)?;
        (before > 0 && part != last && after <= first).then(|| {
            format!("The {} rows of {what} belong to the partition '{part}', which had samples without {what}, \
                     and not to '{last}', the last samples added. Add the rows of each partition in the order of the samples.", after - before)
        })
    }

    fn set_column(&mut self, name: String, cells: Vec<Value>) {
        let column = metadata_column(&cells);
        if column != cells {
            self.original_cells.insert(name.clone(), cells);
        } else {
            self.original_cells.remove(&name);
        }
        self.rows.metadata.insert(name, column.into());
    }

    fn metadata(&mut self, operation: &str, options: Value) -> Result<Value> {
        let before = self.metadata_len();
        let name = options["column"].as_str().unwrap_or_default();
        if operation == "add_metadata" {
            let mut columns: IndexMap<String, Vec<Value>> = read(options["columns"].clone())?;
            let n = columns.values().next().map_or(0, Vec::len);
            if columns.values().any(|col| col.len() != n) {
                return Err("Metadata columns need the same number of rows".into());
            }
            for key in columns.keys() {
                self.rows
                    .metadata
                    .entry(key)
                    .or_insert_with(|| Value::Array(vec![Value::Null; before]));
            }
            for (key, col) in std::mem::take(&mut self.rows.metadata) {
                let Value::Array(cells) = col else {
                    unreachable!("metadata columns are arrays")
                };
                let mut cells = self.original_cells.remove(&key).unwrap_or(cells);
                if let Some(more) = columns.shift_remove(&key) {
                    cells.extend(more);
                }
                cells.resize(before + n, Value::Null);
                self.set_column(key, cells);
            }
            let start = before.max(self.named);
            let r = &mut self.rows;
            if start == 0 && r.numbered_rows {
                r.sample_ids = None;
                self.name_rows()?;
            } else if start < before + n {
                let identity = &r.identity;
                let sample = identity.sample_id.as_ref().filter(|_| !r.numbered_rows);
                if let Some(name) = identity.observation_id.as_ref().or(sample) {
                    let ids = r.sample_ids.as_mut().unwrap();
                    let mut known: HashSet<_> = ids[..start].iter().map(py_str_scalar).collect();
                    let cells = r.metadata[name].as_array().unwrap();
                    for i in start..cells.len().min(ids.len()) {
                        if let Some(id) =
                            metadata_text(&cells[i]).filter(|id| known.insert(id.clone()))
                        {
                            ids[i] = id.clone().into();
                            if let Some(repetitions) = &mut r.repetition_ids {
                                repetitions[i] = id;
                            }
                        }
                    }
                }
            }
            let from = if before == 0 { start } else { before };
            if from < self.originals() {
                self.labels(from)?;
            }
            return Ok(
                json!({"columns":self.rows.metadata,"warning":self.earlier("metadata",before,before+n)}),
            );
        }
        let values: Vec<Value> = read(options["values"].clone())?;
        let mut positions = vec![];
        let cells = if operation == "add_metadata_column" {
            if before == 0 {
                return Err("No metadata available. Add metadata first.".into());
            }
            if self.rows.metadata.contains_key(name) {
                return Err(format!("Column '{name}' already exists"));
            }
            if values.len() != before {
                return Err(format!(
                    "Values length {} != metadata rows {before}",
                    values.len()
                ));
            }
            values
        } else {
            let mut cells = self
                .original_cells
                .get(name)
                .map_or(self.column(name)?, Vec::as_slice)
                .to_vec();
            positions = self.indices("metadata", &options)?;
            if values.len() != positions.len() {
                return Err(format!(
                    "Length mismatch: {} rows and {} values",
                    positions.len(),
                    values.len()
                ));
            }
            for (&i, value) in positions.iter().zip(values) {
                *cells.get_mut(i).ok_or("This sample has no metadata")? = value;
            }
            cells
        };
        self.set_column(name.into(), cells);
        self.rows.forget_labels(name);
        self.labels(self.originals())?;
        Ok(json!({"column":self.rows.metadata[name],"position":positions}))
    }

    fn declare(&mut self, mut options: Value) -> Result<()> {
        let src = source_number(&options)?;
        let forced = options["forced"] != false;
        let confidence = options["confidence"].as_f64().unwrap_or(1.0);
        for (key, value) in options.as_object_mut().ok_or("Give declarations by name")? {
            match key.as_str() {
                "name" => self.rows.name = read(value.take())?,
                "target_names" => {
                    self.rows.target_names = read(value.take())?;
                    crate::dataset_rows::check_target_names(&self.rows.target_names,self.rows.targets.len())?;
                }
                "folds" => self.rows.set_folds(read(value.take())?),
                "src" | "forced" | "threshold" | "confidence" => (),
                "identity" => {
                    for (role, col) in value.as_object().into_iter().flatten() {
                        if let Some(name) = col
                            .as_str()
                            .filter(|s| !self.rows.metadata.contains_key(*s))
                        {
                            return Err(format!(
                                "Unknown metadata column '{name}' for identity role {role}"
                            ));
                        }
                    }
                    if value.get("group_id").is_some() {
                        self.rows.groups = None;
                        self.rows.group_ids = None;
                    }
                    if value.get("sample_id").is_some() || value.get("observation_id").is_some() {
                        self.rows.origin_ids = None;
                        self.rows.sample_ids = None;
                    }
                    self.rows.identity = read(value.take())?;
                }
                "groups" | "independent_unit_ids" => {
                    if let Some(name) = value
                        .as_str()
                        .filter(|s| !self.rows.metadata.contains_key(*s))
                    {
                        let what = if key == "groups" {
                            "groups"
                        } else {
                            "independent units"
                        };
                        return Err(format!("Unknown metadata column '{name}' for the {what}"));
                    }
                    if key == "groups" {
                        self.rows.group_ids = None;
                        self.rows.groups = read(value.take())?
                    } else {
                        self.rows.unit_ids = None;
                        self.rows.repetition_ids = None;
                        self.rows.independent_unit_ids = read(value.take())?
                    }
                }
                "repetition" => {
                    self.rows.origin_ids = None;
                    self.rows.repetition = read(value.take())?;
                }
                "aggregate" | "aggregate_fields" => {
                    if key == "aggregate_fields" {
                        let mut how = json!(self
                            .rows
                            .aggregate
                            .as_ref()
                            .and_then(Declared::given)
                            .cloned()
                            .unwrap_or_default());
                        for (name, cell) in
                            value.as_object_mut().ok_or("Give aggregate settings")?
                        {
                            how[name] = cell.take();
                        }
                        *value = if how["column"] == false {
                            json!(false)
                        } else if (how["column"].is_null() || how["column"] == "")
                            && how["method"].is_null()
                            && how["exclude_outliers"] != true
                        {
                            Value::Null
                        } else {
                            how
                        };
                    }

                    if value["exclude_outliers"] == true
                        && value["threshold"].as_f64().is_some_and(|x| x != 0.95)
                    {
                        return Err(format!("The threshold {} is not supported: the scores per sample always use 0.95",value["threshold"]));
                    }
                    if let Some(fields) = value.as_object_mut() {
                        fields.remove("threshold");
                    }
                    let named = value["column"].is_string();
                    let method = value["method"].as_str().filter(|_| named);
                    let method = method.map(str::to_owned);
                    self.rows.aggregate = read(value.take()).map_err(|error| match method {
                        Some(method) if key == "aggregate_fields" => {
                            format!("Invalid aggregation method: {method}. Must be one of ('mean', 'median', 'vote')")
                        }
                        _ => error,
                    })?;
                }
                "signal_type" | "header_unit" => {
                    self.source(src)?;
                    let label = value.as_str().ok_or("Give the name as text")?;
                    if key == "header_unit" {
                        let unit =
                            HeaderUnit::coerce_str(label, "header_unit").map_err(|e| e.message)?;
                        set_unit(&mut self.rows.sources[src], unit.value())?;
                    } else {
                        let signal =
                            SignalType::coerce_str(known_signal(label, confidence), "signal_type")
                                .map_err(|e| e.message)?;
                        self.rows.sources[src].signal = Some(signal.value().into());
                        self.forced[src] = forced;
                    }
                }
                "refuse_missing" => self.rows.refuse_missing = read(value.take())?,
                "task_type" => {
                    let task = match crate::dataset_rows::task_name(value.as_str().unwrap_or_default())? {
                        "classification" if self.detected.as_deref() == Some("binary") => "binary",
                        "classification" => "multiclass",
                        task => task,
                    };
                    self.rows.task_type = Some(task.into());
                    self.detected = Some(task.into());
                }
                "target" | "targets" | "target_dtype" | "sample_ids" | "metadata" | "partitions" | "wavelengths" | "feature_names" | "unit" => return Err("This dataset already holds its target, its names, its partitions and its metadata".into()),
                _ => return Err(format!("Unknown dataset declaration '{key}'")),
            }
        }
        Ok(())
    }

    /// Edit declarations and return the changed table or the ids of new copies.
    pub fn change(&mut self, operation: &str, mut options: Value) -> Result<Value> {
        match operation {
            "add_samples" | "augment_samples" => {
                self.add_samples(&options, operation == "augment_samples")
            }
            "add_metadata" | "add_metadata_column" | "update_metadata" => {
                self.metadata(operation, options)
            }
            "set_tag" => {
                let name = options["name"].as_str().ok_or("Give the name of the tag")?;
                if INDEX.contains(&name) || self.rows.metadata.contains_key(name) {
                    return Err(format!("The dataset already has a column '{name}'"));
                }
                let rows = self.places(&options["sample"])?;
                let values = match &options["values"] {
                    Value::Array(values) => values.clone(),
                    v => vec![v.clone(); rows.len()],
                };
                if rows.len() != values.len() {
                    return Err(format!(
                        "{} rows and {} values of the tag '{name}'",
                        rows.len(),
                        values.len()
                    ));
                }
                let n = self.parts().len();
                let tag = self
                    .tags
                    .entry(name.into())
                    .or_insert_with(|| vec![Value::Null; n]);
                for (i, v) in rows.into_iter().zip(values) {
                    tag[i] = v;
                }
                Ok(Value::Null)
            }
            "remove_tag" => {
                let name = options["name"].as_str().unwrap_or_default();
                match self.tags.shift_remove(name) {
                    Some(_) => Ok(Value::Null),
                    None => Err(format!("Unknown tag '{name}'")),
                }
            }
            "set_folds" => {
                self.rows.set_folds(read(options["folds"].take())?);
                Ok(Value::Null)
            }
            "declare" | "add_targets" => {
                let before = self.rows.targets.first().map_or(0, Vec::len);
                let mut next = self.clone();
                let mut order = None;
                let mut warnings = Vec::new();
                if operation == "declare" {
                    next.declare(options.clone())?;
                    if next.rows.sample_ids.is_none() && next.originals() > 0 {
                        next.name_rows()?;
                    }
                    if next.rows.sample_column() != self.rows.sample_column() {
                        next.rows.origin_ids = None;
                    }
                    let missing = options["repetition"].as_str().filter(|c| {
                        next.metadata_len() > 0 && !next.rows.metadata.contains_key(*c)
                    });
                    next.labels(next.originals())?;
                    let warning = missing.map(|c| {
                        let columns = next.rows.metadata.keys().collect::<Vec<_>>();
                        format!("Repetition column '{c}' not found in metadata. Available columns: {columns:?}")
                    });
                    if options.get("task_type").is_none() && options.get("refuse_missing").is_none()
                    {
                        *self = next;
                        return Ok(json!({"warning":warning}));
                    }
                } else {
                    let mut columns: Vec<Vec<Value>> = read(options["columns"].take())?;
                    let names = read::<Option<Vec<String>>>(options["target_names"].take())?
                        .unwrap_or_default();
                    crate::dataset_rows::check_target_names(&names, columns.len())?;
                    let counted = options["counted_targets"] == true;
                    let rows = &mut next.rows;
                    if rows.targets.is_empty() && rows.target_names.is_empty() {
                        rows.counted_targets = counted;
                        rows.target_names = names;
                        rows.targets = columns;
                    } else {
                        let width = rows.target_names.len().max(rows.targets.len());
                        let indices = crate::training_record::target_columns(
                            &rows.target_names,
                            width,
                            &names,
                            columns.len(),
                            counted,
                            &mut warnings,
                        )?;
                        rows.targets.resize_with(width, Vec::new);
                        for (old, &at) in rows.targets.iter_mut().zip(&indices) {
                            old.append(&mut columns[at]);
                        }
                        order = Some(indices);
                    }
                }
                let targets = next.targets()?;
                if let Some(found) = &targets {
                    next.detected = Some(found.task.into());
                }
                if options["forced"] == false {
                    next.rows.task_type = None;
                }
                warnings.extend(targets.as_ref().and_then(|v| v.warning.clone()));
                let warning = (!warnings.is_empty()).then(|| warnings.join("\n"));
                let earlier = next
                    .earlier(
                        "targets",
                        before,
                        next.rows.targets.first().map_or(0, Vec::len),
                    )
                    .filter(|_| operation == "add_targets");
                *self = next;
                Ok(
                    json!({"order":order,"values":targets.as_ref().map(|v|&v.columns),"warning":warning,"earlier":earlier}),
                )
            }
            _ => Err(format!("Unknown dataset change '{operation}'")),
        }
    }
}

fn source_number(options: &Value) -> Result<usize> {
    options.get("src").map_or(Ok(0), |n| read(n.clone()))
}

fn known_signal(label: &str, confidence: f64) -> &str {
    if confidence >= 0.5 {
        label
    } else {
        "unknown"
    }
}

fn set_unit(src: &mut RowSource, unit: &str) -> Result<()> {
    if src.headers.is_none() {
        return Err(format!("The header unit '{unit}' needs headers"));
    }
    src.unit = Some(unit.into());
    Ok(())
}

/// A host without a persistent Rust object retains the exact text of the view.
/// Questions return only the answer. Edits replace the view, never the spectra.
pub fn dataset_view(mut request: Value) -> Result<Value> {
    let state = request["view"].as_str().ok_or("Give the dataset view")?;
    let mut view: DatasetView = serde_json::from_str(state).map_err(|e| e.to_string())?;
    let options = request["options"].take();
    if let Some(change) = request["change"].as_str() {
        let result = view.change(change, options)?;
        let mut answer = json!({"view":json!(view).to_string(),"warning":result["warning"],"earlier":result["earlier"]});
        if let Some(order) = result.get("order") {
            answer["order"] = order.clone();
        }
        // A host with synchronous record access needs the template before it returns.
        // A partial edit (such as rows awaiting their targets) can still be completed.
        if request["record"] == true {
            match view.rows.record() {
                Ok(made) => {
                    answer["record"] = Value::String(made.item["dataset"].to_string());
                    answer["rows"] = json!(made.rows);
                }
                Err(message) => answer["error"] = message.into(),
            }
        }
        Ok(answer)
    } else {
        let operation = request["ask"]
            .as_str()
            .ok_or("Give a dataset question or change")?;
        let answer = match operation {
            "declared" => Value::String(json!(view.rows).to_string()),
            "summary" => {
                let mut summary = view.summary()?;
                summary["repetitions"] = view.repetitions()?;
                summary
            }
            _ => view.ask(operation, &options)?,
        };
        Ok(json!({"answer":answer}))
    }
}

fn empty_signal() -> Value {
    json!({"signal":"unknown","detect":false,"confidence":0.0,"reason":"Empty data"})
}

/// Arguments of the Methods procedure for the selected training spectra.
pub fn signal_request(info: &Value) -> Value {
    let ids = info["position"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|i| i.to_string())
        .collect::<Vec<_>>();
    if info["cols"] == 0 || info["rows"] == 0 {
        return empty_signal();
    }
    let threshold = info["confidence_threshold"].as_f64().unwrap_or(0.7);
    json!({
        "sample_ids": ids, "cols": info["cols"], "axis": info["bands"],
        "operation": {
            "method_id": "utilities.signal_type_detector",
            "params": {"include_reason": true, "confidence_threshold": threshold, "wavelength_unit": info["unit"]}
        }
    })
}

const SIGNALS: [&str; 6] = [
    "unknown",
    "absorbance",
    "reflectance",
    "reflectance%",
    "transmittance",
    "transmittance%",
];

/// The signal reported by the Methods detector.
pub fn signal_result(outputs: &Value) -> Result<Value> {
    let field = |key: &str| {
        outputs
            .as_array()
            .into_iter()
            .flatten()
            .find(|field| field["name"] == key)
            .ok_or_else(|| format!("The signal detector returned no {key}"))
    };
    let code = field("signal_type")?["value"]
        .as_f64()
        .ok_or("Expected a numeric signal type")? as usize;
    let confidence = field("confidence")?["value"]
        .as_f64()
        .ok_or("Expected a numeric confidence")?;
    let reason = &field("reason")?["values"][0];
    // Methods has no code for it, and answers `unknown` with this reason.
    let preprocessed = reason
        .as_str()
        .is_some_and(|text| text.starts_with("Data appears preprocessed"));
    let signal = if preprocessed {
        SignalType::Preprocessed.value()
    } else {
        *SIGNALS.get(code).ok_or("Unknown signal type")?
    };
    Ok(json!({"signal":signal,"confidence":confidence,"reason":reason}))
}
