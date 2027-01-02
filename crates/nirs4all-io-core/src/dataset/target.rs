// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What the models learn: which target is which, measured values or classes, and the cut of measured
//! values into classes.
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use dag_ml_data_core::{Codes, Numbers, NONE};
use serde_json::json;

use super::bands::unnamed_columns;
use super::check::{first_rows, CheckedDataset};
use super::types::*;
use crate::infer::detect_task_type;
use crate::infer::detectors::TASK_THRESHOLD;
use crate::public_dataset::default_targets;
use crate::pyfmt::py_float_repr;

/// The names that say which target is which.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TargetNames {
    /// Empty when nobody named the targets.
    pub names: Vec<String>,
    /// The number of targets.
    pub width: usize,
    /// Nobody named them, and the user has them by their numbers.
    pub counted: bool,
}

impl TargetNames {
    /// # Errors
    /// When the names repeat, or are not as many as the targets.
    pub fn new(names: Vec<String>, width: usize) -> Result<Self> {
        let different = names.iter().collect::<BTreeSet<_>>().len();
        if width > 0 && !names.is_empty() && (names.len() != width || different != width) {
            return Err(format!(
                "{width} targets need one name each, got {}",
                json!(names)
            ));
        }
        Ok(Self {
            names,
            width,
            counted: false,
        })
    }

    /// The column of each of these targets among the targets `given`. Only names can choose some of
    /// the columns. Without names on one side, the columns are read by position.
    ///
    /// # Errors
    /// When a target is missing, or when the numbers of targets differ without names.
    pub fn places_in(&self, given: &Self, warnings: &mut Vec<String>) -> Result<Vec<usize>> {
        let (wanted, new) = (&self.names, &given.names);
        if !wanted.is_empty() && !new.is_empty() {
            let find = |name: &String| {
                new.iter().position(|known| known == name).ok_or_else(|| {
                    format!("the dataset has no target {name}. Given {new:?}, expected {wanted:?}")
                })
            };
            return wanted.iter().map(find).collect();
        }
        if self.width != given.width {
            return Err(format!(
                "The new targets have {} columns, and the first ones have {}",
                given.width, self.width
            ));
        }
        let notice = match (self.width, wanted.is_empty(), new.is_empty()) {
            (2.., false, true) => Some(format!(
                "the training targets are {} and the new targets have no names: columns are read by position",
                wanted.join(", ")
            )),
            (2.., true, false) => Some(format!(
                "the training targets have no names and the new targets are {}: columns are read by position",
                new.join(", ")
            )),
            _ => None,
        };
        let (columns, told) = unnamed_columns(wanted, new, given.counted, self.width, notice);
        for warning in told {
            if !warnings.contains(&warning) {
                warnings.push(warning);
            }
        }
        Ok(columns)
    }
}

/// The number that a text writes, when it is a finite one.
fn number(text: &str) -> Option<f64> {
    let number = text.trim().parse::<f64>();
    number.ok().filter(|number| number.is_finite())
}

impl Cell {
    /// The measured value of a target: a number, or a text that writes one.
    pub fn measured(&self) -> Option<f64> {
        match self {
            Self::Number(cell, _) => Some(*cell),
            Self::Text(text) => number(text),
            Self::None | Self::Bool(_) => None,
        }
    }
}

impl Column {
    /// The measured value of each cell, as [`Cell::measured`] gives it, or NaN.
    pub fn measured(&self) -> Numbers {
        let measured = match self {
            Self::Numbers(cells, _) => return cells.clone(),
            Self::Text(cells) => {
                let words = cells.words().iter();
                let words = words.map(|word| number(word).unwrap_or(f64::NAN));
                numbers_of(cells, &words.collect::<Vec<_>>())
            }
            _ => {
                let cells = self.cells().map(|cell| cell.measured());
                cells.map(|cell| cell.unwrap_or(f64::NAN)).collect()
            }
        };
        measured.into()
    }
}

/// The number of the word of each row, or NaN for a row without text.
fn numbers_of(cells: &Codes, of_words: &[f64]) -> Vec<f64> {
    let number = |code: &u32| of_words.get(*code as usize).copied();
    let numbers = cells.rows().iter().map(number);
    numbers.map(|number| number.unwrap_or(f64::NAN)).collect()
}

/// The text of each number. Each different number has its text made once.
fn texts_of(cells: &[f64], text: impl Fn(f64) -> String) -> Codes {
    let (mut words, mut known) = (Vec::new(), HashMap::new());
    let code = |cell: &f64| {
        if cell.is_nan() {
            return NONE;
        }
        *known.entry(cell.to_bits()).or_insert_with(|| {
            words.push(text(*cell));
            words.len() as u32 - 1
        })
    };
    let rows = cells.iter().map(code).collect::<Vec<_>>();
    Codes::new(words, rows).expect("two numbers have two texts")
}

impl Target {
    pub fn labels(&self) -> TargetNames {
        let named = self.names_from == NamesFrom::User;
        let names = self.names.iter().filter(|_| named);
        TargetNames {
            names: names.map(|name| name.to_string()).collect(),
            width: self.columns.len(),
            counted: self.names_from == NamesFrom::Counted,
        }
    }

    /// The column of each target of `wanted`.
    ///
    /// # Errors
    /// Those of [`TargetNames::places_in`].
    pub fn order(&self, wanted: &TargetNames, warnings: &mut Vec<String>) -> Result<Vec<usize>> {
        wanted.places_in(&self.labels(), warnings)
    }

    /// The targets of a training, in its order and with its names.
    ///
    /// # Errors
    /// Those of [`TargetNames::places_in`].
    pub fn like(&self, wanted: &TargetNames, warnings: &mut Vec<String>) -> Result<Self> {
        let order = self.order(wanted, warnings)?;
        let (names, names_from) = match (wanted.names.is_empty(), self.names_from) {
            (false, _) => (wanted.names.clone(), NamesFrom::User),
            (true, NamesFrom::Counted) => (default_targets(wanted.width), NamesFrom::Counted),
            (true, _) => (default_targets(wanted.width), NamesFrom::Nobody),
        };
        Ok(Self {
            columns: order.iter().map(|at| self.columns[*at].clone()).collect(),
            names: names.into_iter().map(Name::from).collect(),
            names_from,
        })
    }

    /// The number of targets that each row has.
    pub fn known(&self) -> Vec<usize> {
        let rows = self.columns.first().map_or(0, Column::len);
        let known = |row: usize| self.columns.iter().filter(|cells| cells.has(row)).count();
        (0..rows).map(known).collect()
    }

    /// Cut the measured values into classes. The class of a value is the number of points that are
    /// not above it. `points` rise, with one list for every target or one for each of the targets
    /// `learned`, whose order can be another one than here. Without `learned`, the places say which
    /// list is the one of a target. A target that was not learned keeps its values.
    ///
    /// # Errors
    /// Without a list of points, when a learned target is missing, or when a text is no number.
    pub fn cut(
        &self,
        points: &[Vec<f64>],
        learned: &[String],
        warnings: &mut Vec<String>,
    ) -> Result<Self> {
        let every = points.first().ok_or("the cut of the target has no point")?;
        let own = self.labels();
        let trained = TargetNames {
            names: learned.to_vec(),
            width: points.len(),
            counted: false,
        };
        // A model can predict just one of the targets cut by the recipe.
        let cuts = if learned.is_empty() && points.len() == 1 {
            (0..own.width).map(|at| (at, every)).collect::<Vec<_>>()
        } else if !own.names.is_empty() && own.names.len() < learned.len() {
            let lists = own.places_in(&trained, warnings)?;
            let lists = lists.into_iter().map(|at| &points[at]);
            lists.enumerate().collect()
        } else {
            let columns = trained.places_in(&own, warnings)?;
            columns.into_iter().zip(points.iter().cycle()).collect()
        };
        let mut target = self.clone();
        for (at, points) in cuts {
            target.columns[at] = cut_cells(&self.names[at], &self.columns[at], points)?;
        }
        Ok(target)
    }

    /// The targets of a classification whose labels are decimal numbers: whole numbers, or their
    /// text.
    ///
    /// # Errors
    /// When 64 bits can round a label.
    pub fn with_class_labels(&self) -> Result<Self> {
        let labels = |cells: &Column| {
            let Column::Numbers(numbers, false) = cells else {
                return Ok(cells.clone());
            };
            if !is_whole(numbers) {
                return Ok(Column::Text(texts_of(numbers, py_float_repr)));
            }
            if numbers.iter().any(|cell| cell.abs() > LARGEST_WHOLE) {
                return Err("A class label beyond 2**53 loses digits in a 64-bit number. Give the labels as text, and measured values as float.".to_owned());
            }
            Ok(Column::Numbers(numbers.clone(), true))
        };
        let columns = self.columns.iter().map(labels).collect::<Result<_>>()?;
        Ok(Self {
            columns,
            ..self.clone()
        })
    }

    /// The measured values of a regression. A column of names has the numbers of its names.
    fn quantities(&self, rows: &Rows, warnings: &mut Vec<String>) -> Result<Self> {
        let columns = self.names.iter().zip(&self.columns);
        let columns = columns.map(|(name, cells)| match cells {
            Column::Text(texts) => quantities(name, texts, rows, warnings),
            cells => Ok(Column::Numbers(cells.measured(), false)),
        });
        let columns = columns.collect::<Result<_>>()?;
        Ok(Self {
            columns,
            ..self.clone()
        })
    }

    /// The classes of a classification.
    fn labels_of_classes(&self) -> Result<Self> {
        let task = UndeclaredTask(self);
        if !task.can_be_classes() {
            return Err("the target has measured values, not classes".into());
        }
        let numbers = task.is_whole() && task.is_numeric();
        let labels = |cells: &Column| match cells {
            cells if numbers => Column::Numbers(cells.measured(), true),
            Column::Text(_) => cells.clone(),
            cells => Column::Text(texts_of(&cells.measured(), |cell| cell.to_string())),
        };
        Ok(Self {
            columns: self.columns.iter().map(labels).collect(),
            ..self.clone()
        })
    }
}

fn is_whole(cells: &[f64]) -> bool {
    let mut cells = cells.iter();
    cells.all(|cell| cell.is_nan() || cell.fract() == 0.0)
}

fn cut_cells(name: &str, cells: &Column, points: &[f64]) -> Result<Column> {
    let measured = cells.measured();
    let lost = |row: &usize| measured[*row].is_nan() && cells.has(*row);
    if let Some(row) = (0..cells.len()).find(lost) {
        return Err(format!(
            "the target `{name}` has `{}`, which is no number to cut into classes",
            cells.cell(row).text().unwrap_or_default()
        ));
    }
    let class = |cell: &f64| match cell.is_nan() {
        true => f64::NAN,
        false => points.partition_point(|point| point <= cell) as f64,
    };
    let classes = measured.iter().map(class).collect::<Vec<_>>();
    Ok(Column::Numbers(classes.into(), true))
}

/// The measured values that the texts write. Names have their numbers, in their order.
fn quantities(
    name: &str,
    cells: &Codes,
    rows: &Rows,
    warnings: &mut Vec<String>,
) -> Result<Column> {
    let numbers = cells.words().iter().map(|word| number(word));
    let numbers = numbers.collect::<Vec<_>>();
    let is_word = |code: &u32| numbers.get(*code as usize) == Some(&None);
    let codes = || cells.rows().iter();
    let Some(first) = codes().position(is_word) else {
        return Ok(Column::of_numbers(Column::Text(cells.clone()).measured()));
    };
    let shown = cells.text(first).unwrap_or_default();
    let (words, known) = (
        codes().filter(|code| is_word(code)).count(),
        codes().filter(|code| **code != NONE).count(),
    );
    if words < known {
        warnings.push(format!(
            "the target `{name}` has {words} cells that are no number, the first one is `{shown}` of the sample `{}`: they count as missing",
            rows.names[first]
        ));
        return Ok(Column::of_numbers(Column::Text(cells.clone()).measured()));
    }
    let (classes, numbers) = numbered(cells, rows);
    let joined = |text: &Name| {
        let digits = text.chars().filter(|c| !matches!(c, ' ' | ','));
        digits.collect::<String>().parse::<f64>().is_ok()
    };
    if classes.iter().all(joined) {
        return Err(format!(
            "the values of the target `{name}` are numbers with a comma or a space, such as '{shown}', and would be read as class names. Write a decimal point and no thousands separator, as in 1234.5"
        ));
    }
    let shown = classes[..classes.len().min(3)].join(", ");
    let more = if classes.len() > 3 { ", ..." } else { "" };
    warnings.push(format!(
        "the target `{name}` has class names ({shown}{more}) and the model is a regressor. It learns the numbers of the names, 0, 1, 2..., as quantities, and the scores are errors on these numbers. For a classification, use a classifier: for PLS-DA, PLSDA of n4m.roles"
    ));
    Ok(Column::of_numbers(numbers))
}

/// The names of the classes, and the number of the class of each row. The names of the training rows
/// come first, then the others. Each part is in the order of its characters, so that the order of the
/// rows and the language of the host have no effect.
fn numbered(cells: &Codes, rows: &Rows) -> (Vec<Name>, Numbers) {
    let words = cells.words();
    let train = rows.partitions.word("train");
    // None for a name that no row has, and whether a training row has it.
    let mut trained = vec![None; words.len()];
    for (code, part) in cells.rows().iter().zip(rows.partitions.rows()) {
        if let Some(trained) = trained.get_mut(*code as usize) {
            *trained = Some(*trained == Some(true) || Some(*part) == train);
        }
    }
    let used = trained.iter().enumerate();
    let used = used.filter_map(|(word, trained)| Some((word, (*trained)?)));
    let mut classes = used.collect::<Vec<_>>();
    classes.sort_by_key(|(word, trained)| (!trained, &words[*word]));
    let mut of_words = vec![f64::NAN; words.len()];
    for (number, (word, _)) in classes.iter().enumerate() {
        of_words[*word] = number as f64;
    }
    let names = classes.iter().map(|(word, _)| Arc::clone(&words[*word]));
    (names.collect(), numbers_of(cells, &of_words).into())
}

/// The numbers that the models learn, one column for each target.
#[derive(Clone, Debug, Default)]
pub struct Classes {
    pub columns: Vec<ClassColumn>,
}

#[derive(Clone, Debug)]
pub struct ClassColumn {
    /// One number for each row: a measured value, or the number of a class. NaN is a row without
    /// this target.
    pub numbers: Numbers,
    /// The name of each class, for a target of texts.
    pub names: Option<Arc<[Name]>>,
}

/// The target of a dataset that does not say what the models learn.
#[derive(Clone, Copy)]
pub struct UndeclaredTask<'a>(&'a Target);

impl UndeclaredTask<'_> {
    /// The task that the values of each target look like: `regression`, `binary` or `multiclass`.
    pub fn tasks(&self) -> Vec<&'static str> {
        self.0.columns.iter().map(task_of).collect()
    }

    /// Whether no cell is a text.
    pub fn is_numeric(&self) -> bool {
        let empty = |cells: &Codes| cells.rows().iter().all(|code| *code == NONE);
        let mut columns = self.0.columns.iter();
        columns.all(|cells| match cells {
            Column::Text(cells) => empty(cells),
            _ => true,
        })
    }

    /// Whether the numbers can be those of classes: they are whole, or they look like classes.
    pub fn can_be_classes(&self) -> bool {
        self.is_whole() || !self.is_numeric() || !self.tasks().contains(&"regression")
    }

    fn is_whole(&self) -> bool {
        let mut columns = self.0.columns.iter();
        columns.all(|cells| is_whole(&cells.measured()))
    }
}

fn task_of(cells: &Column) -> &'static str {
    if let Column::Text(texts) = cells {
        let words = texts.words().iter().zip(first_rows(texts));
        let words = words.filter(|(_, row)| *row != NONE).map(|(word, _)| word);
        let words = words.collect::<Vec<_>>();
        // A number with a comma is no name: nobody said what its comma is.
        let is_name = |word: &&Name| {
            let pointed = word.trim().replace(',', ".");
            number(word).is_none() && pointed.parse::<f64>().is_err()
        };
        if words.iter().any(is_name) {
            return match words.len() {
                2 => "binary",
                _ => "multiclass",
            };
        }
    }
    detect_task_type(&cells.measured(), TASK_THRESHOLD).0
}

impl Dataset {
    /// The names of its targets. A dataset without targets has none.
    pub fn target_names(&self) -> TargetNames {
        self.target.as_ref().map(Target::labels).unwrap_or_default()
    }

    /// The rows that lack one of the targets. None when the dataset has no target.
    pub fn rows_without_target(&self) -> Vec<u32> {
        let Some(target) = &self.target else {
            return Vec::new();
        };
        let known = (0..).zip(target.known());
        let lacking = known.filter(|(_, known)| *known < target.columns.len());
        lacking.map(|(row, _)| row).collect()
    }

    /// The measured values of the rows `taught`, for each target. With `units_once`, an independent
    /// unit gives its target once, whatever its rows.
    ///
    /// # Errors
    /// When the rows of one unit have two targets.
    pub fn known_targets(&self, taught: &[u32], units_once: bool) -> Result<Vec<Vec<f64>>> {
        let units = self.rows.units.as_ref().filter(|_| units_once);
        let column = |cells: &Column| {
            let measured = cells.measured();
            let mut given = vec![f64::NAN; units.map_or(0, |units| units.words().len())];
            let mut values = Vec::new();
            for row in taught.iter().map(|row| *row as usize) {
                let value = measured[row];
                if value.is_nan() {
                    continue;
                }
                if let Some(units) = units {
                    let known = &mut given[units.rows()[row] as usize];
                    if *known == value {
                        continue;
                    }
                    if !known.is_nan() {
                        return Err(format!(
                            "the rows of the independent unit `{}` have two targets, and a unit counts once: give them one",
                            units.text(row).unwrap_or_default()
                        ));
                    }
                    *known = value;
                }
                values.push(value);
            }
            Ok(values)
        };
        let columns = self.target.iter().flat_map(|target| &target.columns);
        columns.map(column).collect()
    }

    /// The numbers that the models learn. The classes with names have the numbers of their names:
    /// first those of the training rows, then the others.
    pub fn classes(&self) -> Classes {
        let columns = self.target.iter().flat_map(|target| &target.columns);
        let columns = columns.map(|cells| match cells {
            Column::Text(texts) => {
                let (names, numbers) = numbered(texts, &self.rows);
                ClassColumn {
                    numbers,
                    names: Some(names.into()),
                }
            }
            cells => ClassColumn {
                numbers: cells.measured(),
                names: None,
            },
        });
        Classes {
            columns: columns.collect(),
        }
    }

    /// The target, when nobody said whether it is measured or made of classes.
    pub fn undeclared_task(&self) -> Option<UndeclaredTask<'_>> {
        let target = self.target.as_ref().filter(|_| self.task.is_none());
        target.map(UndeclaredTask)
    }
}

impl CheckedDataset {
    /// The dataset with the targets of a training, in its order and with its names.
    ///
    /// # Errors
    /// Those of [`TargetNames::places_in`].
    pub fn with_targets_like(
        &self,
        wanted: &TargetNames,
        warnings: &mut Vec<String>,
    ) -> Result<Self> {
        let Some(target) = &self.target else {
            wanted.places_in(&TargetNames::default(), warnings)?;
            return Ok(self.clone());
        };
        self.with_target(target.like(wanted, warnings)?, self.task)
    }

    /// The dataset of a classification, with its measured target cut into classes: see
    /// [`Target::cut`]. A dataset without targets stays as it is.
    ///
    /// # Errors
    /// When the target already has classes, and those of [`Target::cut`].
    pub fn cut_targets(
        &self,
        points: &[Vec<f64>],
        learned: &[String],
        warnings: &mut Vec<String>,
    ) -> Result<Self> {
        if self.task == Some(Task::Classification) {
            return Err("the target of the dataset already has classes".into());
        }
        let Some(target) = &self.target else {
            return Ok(self.clone());
        };
        let target = target.cut(points, learned, warnings)?;
        self.with_target(target, Some(Task::Classification))
    }

    /// The dataset of this task, with the target that its models learn: the measured values, or the
    /// classes.
    ///
    /// # Errors
    /// For a classification, when the target has measured values. For a regression, when its texts
    /// are numbers with a comma or a space.
    pub fn with_task(&self, task: Task, warnings: &mut Vec<String>) -> Result<Self> {
        let Some(target) = &self.target else {
            let mut data = Dataset::clone(self);
            data.task = Some(task);
            return self.changed(data);
        };
        let target = match task {
            Task::Regression => target.quantities(&self.rows, warnings)?,
            Task::Classification => target.labels_of_classes()?,
        };
        self.with_target(target, Some(task))
    }

    fn with_target(&self, target: Target, task: Option<Task>) -> Result<Self> {
        let mut data = Dataset::clone(self);
        (data.target, data.task) = (Some(target), task);
        self.changed(data)
    }
}

#[cfg(test)]
#[path = "target_tests.rs"]
mod tests;
