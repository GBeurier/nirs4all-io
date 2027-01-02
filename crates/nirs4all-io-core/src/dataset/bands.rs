// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! New rows take the bands of a training.
//!
//! A model reads its columns by position, and the number of columns does not show which bands
//! they hold. The training decides the bands: the columns of other rows are found by their
//! coordinates or names, and by position only when one side has neither.
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use dag_ml_data_core::Matrix;

use super::source::matrix_from;
use super::source_schema::SourceSchema;
use super::types::*;

/// What to check when columns are read by position.
const BY_POSITION: &str =
    "columns are read by position, so check that each column holds the same band";

/// The last axis of a source when it has bands: columns, variables or channels, and not the width
/// of a picture.
fn band_axis(of: &SourceSchema) -> Option<&Axis> {
    of.axes.last().filter(|axis| *axis.name != *"width")
}

/// The labels of the bands of one side as text. `1000.0` is `1000`.
struct Labels {
    positions: Option<Vec<String>>,
    names: Option<Vec<String>>,
}

impl Labels {
    fn of(source: &SourceSchema, axis: &Axis) -> Self {
        let text = |cell: Cell| match cell {
            Cell::Number(number, _) => number.to_string(),
            cell => cell.text().unwrap_or_default(),
        };
        let positions = axis.places.as_ref().filter(|places| !places.is_empty());
        let names = source.features.as_ref().filter(|names| !names.is_empty());
        Self {
            positions: positions.map(|places| places.cells().map(text).collect()),
            names: names.map(|names| names.iter().map(|name| name.to_string()).collect()),
        }
    }

    fn first(&self) -> Option<&Vec<String>> {
        self.positions.as_ref().or(self.names.as_ref())
    }
}

fn number(label: &str) -> Option<f64> {
    let number = label.trim().parse::<f64>().ok();
    number.filter(|number| number.is_finite())
}

fn numbers(labels: &[String]) -> Option<Vec<f64>> {
    labels.iter().map(|label| number(label)).collect()
}

/// One text for each band: `1000` and `1000.0` are the same one.
fn key(label: &str) -> String {
    number(label).map_or_else(|| label.to_owned(), |number| (number + 0.0).to_string())
}

/// The labels as numbers, without the text that starts each of them: `X1000, X1100` is
/// `1000, 1100`.
fn without_prefix(labels: &[String]) -> Option<Vec<String>> {
    let prefix = labels[0].trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    let bare = |label: &String| {
        let bare = label.strip_prefix(prefix)?;
        let whole = bare.starts_with(|c: char| c.is_ascii_digit()) && number(bare).is_some();
        whole.then(|| bare.to_owned())
    };
    let bare = labels.iter().map(bare).collect::<Option<Vec<_>>>();
    bare.filter(|_| !prefix.is_empty())
}

/// Two lists of labels in one form: when one side writes `1000` and the other one `X1000`, both
/// are numbers.
fn in_one_form(new: &[String], old: &[String]) -> (Vec<String>, Vec<String>) {
    let form = |labels: &[String], other: &[String]| {
        let bare = numbers(other).and_then(|_| without_prefix(labels));
        bare.unwrap_or_else(|| labels.to_vec())
    };
    (form(new, old), form(old, new))
}

/// Whether both sides name at least one band in the same way.
fn share_a_band((new, old): &(Vec<String>, Vec<String>)) -> bool {
    let new = new.iter().map(|label| key(label)).collect::<BTreeSet<_>>();
    old.iter().any(|label| new.contains(&key(label)))
}

/// Whether `new` has all the bands of `old`.
fn same_bands(new: &[String], old: &[String]) -> bool {
    let (new, old) = in_one_form(new, old);
    let new = new.iter().map(|label| key(label)).collect::<BTreeSet<_>>();
    old.iter().all(|label| new.contains(&key(label)))
}

/// Whether two files name at least one column in the same way: `1000`, `1000.0` and `X1000` are one.
pub(crate) fn share_names(new: &[String], old: &[String]) -> bool {
    !new.is_empty() && !old.is_empty() && share_a_band(&in_one_form(new, old))
}

/// The places whose numbers lie half a step of the trained axis or more apart.
fn half_a_step_apart(given: &[f64], trained: &[f64]) -> Vec<usize> {
    let step = |a: usize| match (trained.get(a), trained.get(a + 1)) {
        (Some(a), Some(b)) => (b - a).abs(),
        _ => f64::INFINITY,
    };
    let apart = |place: &usize| {
        let before = place.checked_sub(1).map_or(f64::INFINITY, step);
        let limit = before.min(step(*place)) * (0.5 - 1e-9);
        let distance = (given[*place] - trained[*place]).abs();
        distance > 0.0 && distance >= limit
    };
    (0..trained.len()).filter(apart).collect()
}

/// The first five names, for a message.
pub(crate) fn listed(bands: &[&str]) -> String {
    let more = if bands.len() > 5 { " and more" } else { "" };
    let shown = &bands[..bands.len().min(5)];
    format!("{}{more}", shown.join(", "))
}

/// Match a complete permutation of the numbers displayed for unnamed columns.
pub(crate) fn displayed_columns(names: &[String]) -> Option<Vec<usize>> {
    let (prefix, first) = match names.first()?.as_bytes().first()? {
        b'V' => ("V", 1),
        b'y' => ("y", 0),
        _ => ("", 0),
    };
    let places = names.iter().zip(0..).collect::<HashMap<_, _>>();
    (first..first + names.len())
        .map(|i| places.get(&format!("{prefix}{i}")).copied())
        .collect()
}

/// At least one table has no names. A reader can still show the column numbers.
/// A permutation on the training side needs the inverse of the lookup on the new side.
pub(crate) fn unnamed_columns(
    wanted: &[String],
    given: &[String],
    counted: bool,
    width: usize,
    notice: Option<String>,
) -> (Vec<usize>, Vec<String>) {
    if let Some(order) = displayed_columns(given) {
        return (order, vec![]);
    }
    let mut columns = (0..width).collect::<Vec<_>>();
    if let Some(order) = displayed_columns(wanted).filter(|order| counted && *order != columns) {
        for (number, place) in order.into_iter().enumerate() {
            columns[place] = number;
        }
        return (columns, vec![]);
    }
    (columns, notice.into_iter().collect())
}

/// Warn when the new columns have no names to compare with the training.
pub fn unchecked_bands(source: &str, trained: &SourceSchema) -> Option<String> {
    let axis = band_axis(trained)?;
    (trained.features.is_some() || axis.places.is_some()).then(|| {
        format!("cannot check the bands of `{source}`, whose columns have no names: {BY_POSITION}")
    })
}

/// The columns of `given` that hold the bands of `trained`, in their order, and what the user
/// has to know.
///
/// Coordinates or names say which band a column holds. When one side has neither, or when the
/// two sides write other names for as many columns, the columns are read by position, with a
/// warning. Reading by position requires the same width.
/// Coordinates are compared first, then names, then the coordinates of one side with the names of
/// the other one.
///
/// # Errors
/// When a band of the training is missing, when a column of numbers lies half a band step or
/// more from its band, or when the two sides have other units and other numbers.
pub fn training_columns(
    given: &SourceSchema,
    trained: &SourceSchema,
) -> Result<(Vec<usize>, Vec<String>)> {
    let columns = (0..given.axes.last().map_or(1, |axis| axis.size)).collect::<Vec<_>>();
    let (Some(axis), Some(trained_axis)) = (band_axis(given), band_axis(trained)) else {
        return Ok((columns, Vec::new()));
    };
    let source = &given.name;
    let new = Labels::of(given, axis);
    let old = Labels::of(trained, trained_axis);
    if let (Some(new_unit), Some(old_unit)) = (&axis.unit, &trained_axis.unit) {
        if new_unit != old_unit {
            let same = new.first().zip(old.first());
            let same = same.is_some_and(|(new, old)| same_bands(new, old));
            // Titles without a unit were read in nanometres.
            if **new_unit != *"nm" || !same {
                return Err(format!(
                    "the bands of the source `{source}` are in {new_unit}, and those of the training data in {old_unit}: give them in {old_unit}"
                ));
            }
            let read = in_band_unit(given, trained_axis.unit.clone());
            let (columns, mut warnings) = training_columns(&read, trained)?;
            warnings.insert(0, format!(
                "the bands of the source `{source}` have the numbers of the training data, which are in {old_unit}: they are read in {old_unit}, and not in {new_unit}"
            ));
            return Ok((columns, warnings));
        }
    }
    let same_width = columns.len() == trained_axis.size;
    let Some(compared) = Compared::of(source, &new, &old) else {
        if !same_width {
            return Err(format!("the source `{source}` has {} columns and the training data has {}, without a name that says which ones are the same", columns.len(), trained_axis.size));
        }
        let notice = match (old.first(), new.first()) {
            (Some(_), _) => unchecked_bands(source, trained),
            (None, None) => None,
            (None, Some(_)) => Some(format!(
                "cannot check the bands of `{source}`, because the columns of the training data have no names: {BY_POSITION}"
            )),
        };
        return Ok(unnamed_columns(
            old.names.as_deref().unwrap_or_default(),
            new.names.as_deref().unwrap_or_default(),
            given.counted,
            columns.len(),
            notice,
        ));
    };
    let (found, mut missing, twice) = compared.places();
    if missing.is_empty() && !twice {
        if let Labels {
            positions: Some(_),
            names: Some(new),
        } = &new
        {
            if let Labels {
                positions: Some(_),
                names: Some(old),
            } = &old
            {
                let mut pairs = found.iter().map(|column| &new[*column]).zip(old);
                if let Some((new, old)) = pairs.find(|(new, old)| key(new) != key(old)) {
                    return Err(format!(
                        "the names of the columns of the source `{source}` differ from those of the training at the same coordinate, for example `{new}` and `{old}`"
                    ));
                }
            }
        }
        let warning = compared.left_out(&found);
        return Ok((found, Vec::from_iter(warning)));
    }
    if same_width {
        let only_names = new.positions.is_none() || old.positions.is_none();
        match compared.apart(missing, only_names) {
            Ok(()) => return Ok((columns, Vec::from_iter(compared.other_names()))),
            Err(apart) => missing = apart,
        }
    }
    Err(compared.refusal(&missing))
}

/// The same source with another unit for its bands.
fn in_band_unit(source: &SourceSchema, unit: Option<Name>) -> SourceSchema {
    let mut axes = source.axes.to_vec();
    if let Some(axis) = axes.last_mut() {
        axis.unit = unit;
    }
    SourceSchema {
        axes: axes.into(),
        ..source.clone()
    }
}

/// The labels that say which bands the new columns and those of the training hold.
struct Compared<'a> {
    source: &'a str,
    /// As they are written, for the messages.
    given: &'a [String],
    trained: &'a [String],
    /// In one form.
    new: Vec<String>,
    old: Vec<String>,
}

impl<'a> Compared<'a> {
    fn of(source: &'a str, new: &'a Labels, old: &'a Labels) -> Option<Self> {
        let [here, there] = [new, old].map(|side| side.positions.as_deref());
        let [names, trained_names] = [new, old].map(|side| side.names.as_deref());
        // On a tie prefer the two sets of names.
        let pairs = match here.zip(there) {
            Some(pair) => [None, Some(pair)],
            None => [
                here.zip(trained_names).or(names.zip(there)),
                names.zip(trained_names),
            ],
        };
        let pairs = pairs.into_iter().flatten();
        let pairs = pairs.map(|(new, old)| ((new, old), in_one_form(new, old)));
        let ((given, trained), (new, old)) =
            pairs.max_by_key(|(_, labels)| share_a_band(labels))?;
        Some(Self {
            source,
            given,
            trained,
            new,
            old,
        })
    }

    /// The column of each band of the training, the bands without a column, and whether two
    /// columns have one name.
    fn places(&self) -> (Vec<usize>, Vec<usize>, bool) {
        let mut places: HashMap<_, _> = self.new.iter().map(|name| key(name)).zip(0..).collect();
        let (mut found, mut missing) = (Vec::new(), Vec::new());
        for (index, label) in self.old.iter().enumerate() {
            match places.remove(&key(label)) {
                Some(at) => found.push(at),
                None => missing.push(index),
            }
        }
        let twice = found.len() + places.len() != self.new.len();
        (found, missing, twice)
    }

    /// The warning for the columns that the training does not have.
    fn left_out(&self, found: &[usize]) -> Option<String> {
        let mut is_left = vec![true; self.given.len()];
        found.iter().for_each(|at| is_left[*at] = false);
        let left = self.given.iter().zip(is_left).filter(|(_, left)| *left);
        let left = left.map(|(label, _)| label.as_str()).collect::<Vec<_>>();
        (!left.is_empty()).then(|| {
            format!(
                "{} column(s) of the source `{}` are left out, because the training data does not have them: {}",
                left.len(),
                self.source,
                listed(&left)
            )
        })
    }

    /// Whether as many columns can be read by position: every number is near its band, or the
    /// two sides count or name them in their own way. Otherwise, the bands that are missing.
    fn apart(&self, missing: Vec<usize>, only_names: bool) -> std::result::Result<(), Vec<usize>> {
        let nothing_shared = missing.len() == self.old.len();
        let counts = || {
            let mut sides = [&self.new, &self.old].into_iter();
            only_names && sides.any(|labels| undeclared_positions(labels).is_none())
        };
        let axes = (numbers(&self.new), numbers(&self.old));
        let by_position = match &axes {
            (Some(new), Some(trained)) if !counts() => {
                let apart = half_a_step_apart(new, trained);
                if apart.is_empty() {
                    return Ok(());
                }
                // A band that moved to another column is not missing.
                let absent = apart.into_iter().filter(|at| missing.contains(at));
                let absent = absent.collect::<Vec<_>>();
                return Err(if absent.is_empty() { missing } else { absent });
            }
            (Some(_), Some(_)) => nothing_shared,
            (new, trained) => nothing_shared && new.is_some() != trained.is_some(),
        };
        if by_position {
            Ok(())
        } else {
            Err(missing)
        }
    }

    /// The warning for columns that are read by position under other names.
    fn other_names(&self) -> Option<String> {
        let mut pairs = self.given.iter().zip(self.trained);
        let (new, old) = pairs.find(|(new, old)| key(new) != key(old))?;
        Some(format!(
            "the names of the bands of the source `{}` differ from those of the training data, for example `{new}` and `{old}`: {BY_POSITION}",
            self.source
        ))
    }

    /// Why the columns cannot be read.
    fn refusal(&self, missing: &[usize]) -> String {
        let Self {
            source,
            given,
            trained,
            ..
        } = self;
        let Some(first) = missing.first() else {
            return format!(
                "two columns of the source `{source}` or of the training data have the same name: give each band once"
            );
        };
        let axes = numbers(&self.new).zip(numbers(&self.old));
        let nearest = axes.and_then(|(axis, bands)| {
            let near = |at: &usize| (axis[*at] - bands[*first]).abs();
            let at = (0..axis.len()).min_by(|a, b| near(a).total_cmp(&near(b)))?;
            let (band, nearest) = (&trained[*first], &given[at]);
            Some(format!("; the nearest band to {band} is {nearest}"))
        });
        let missing = missing.iter().map(|at| trained[*at].as_str());
        let missing = missing.collect::<Vec<_>>();
        format!(
            "the source `{source}` lacks {} band(s) of the training data: {}{}. Given {given:?}, expected {trained:?}. If a file has no row of band names, declare that it has no header (`has_header: false`)",
            missing.len(),
            listed(&missing),
            nearest.unwrap_or_default()
        )
    }
}

/// The columns of a source in the file of a partition, before a policy for missing values removed some.
#[derive(Debug, Clone, Default)]
pub struct FileBands {
    pub names: Vec<String>,
    /// Whether the file names its columns. Without a row of names, `names` only counts them.
    pub named: bool,
    pub counted: bool,
    /// The unit that the user or the file declared.
    pub unit: Option<String>,
    /// The places of the removed columns.
    pub removed: Vec<usize>,
}

impl FileBands {
    pub(crate) fn labels(&self) -> &[String] {
        if self.named {
            &self.names
        } else {
            &[]
        }
    }

    fn kept(&self) -> Vec<usize> {
        let places = 0..self.names.len();
        places.filter(|at| !self.removed.contains(at)).collect()
    }

    fn schema(&self, source: &str, columns: &[usize]) -> SourceSchema {
        let names = columns.iter().map(|at| Name::from(&*self.names[*at]));
        let unit = self.unit.as_deref();
        let unit = unit.filter(|unit| matches!(*unit, "nm" | "cm-1"));
        SourceSchema {
            name: source.into(),
            representation: Representation::NumericTable,
            axes: [Axis {
                unit: unit.map(Name::from),
                ..Axis::new("feature", columns.len())
            }]
            .into(),
            features: self.named.then(|| names.collect()),
            counted: self.counted,
            words: false,
        }
    }
}

/// The columns of a validation or test file that hold the bands of the training file, in their order,
/// and what the user has to know. They are counted among the columns that are left in the file.
///
/// The rule is the one of [`training_columns`]. Files with as many columns are compared before the
/// policy for missing values, so columns without a name keep their places.
///
/// # Errors
/// Those of [`training_columns`], and when the policy removed a band of the training from the file.
pub fn partition_columns(
    trained: &FileBands,
    given: &FileBands,
    source: &str,
) -> Result<(Vec<usize>, Vec<String>)> {
    let every = (0..given.names.len()).collect::<Vec<_>>();
    let kept = trained.kept();
    let same_width = trained.names.len() == given.names.len();
    let compared = if same_width { &every } else { &kept };
    let (mut columns, warnings) = training_columns(
        &given.schema(source, &every),
        &trained.schema(source, compared),
    )?;
    if same_width {
        columns = kept.iter().map(|at| columns[*at]).collect();
    }
    let removed = columns.iter().filter(|at| given.removed.contains(at));
    let name = |at: &usize| match given.named {
        true => given.names[*at].clone(),
        false => format!("column {}", at + 1),
    };
    let removed = removed.map(name).collect::<Vec<_>>();
    if !removed.is_empty() {
        let removed = removed.iter().map(String::as_str).collect::<Vec<_>>();
        return Err(format!(
            "the source `{source}` lacks bands of the training data, because its na_policy removed them: {}. Use another na_policy, for example 'remove_sample' or 'replace', or remove these bands from the training data too",
            listed(&removed)
        ));
    }
    let left = given.kept();
    let places = columns
        .iter()
        .map(|at| left.binary_search(at).unwrap_or_default());
    Ok((places.collect(), warnings))
}

/// The numbers of labels such as `1000`, `852.78_nm` or `4000 cm-1`, or `None` when one is no number.
pub fn band_positions(labels: &[String]) -> Option<Vec<f64>> {
    let position = |label: &String| Some(written_band(label)?.0);
    let found = labels.iter().map(position).collect::<Option<Vec<_>>>();
    found.filter(|found| !found.is_empty())
}

/// The number of a label and the unit written after it.
fn written_band(label: &str) -> Option<(f64, Option<&'static str>)> {
    const UNITS: [(&str, &str); 7] = [
        ("nm", "nm"),
        ("µm", "um"),
        ("μm", "um"),
        ("um", "um"),
        ("cm-1", "cm-1"),
        ("cm1", "cm-1"),
        ("cm⁻¹", "cm-1"),
    ];
    let text = label.trim().to_lowercase();
    let written = |(suffix, unit): &(&str, &'static str)| Some((text.strip_suffix(suffix)?, *unit));
    let (text, unit) = match UNITS.iter().find_map(written) {
        Some((text, unit)) => (text, Some(unit)),
        None => (text.as_str(), None),
    };
    let text = text.trim_end();
    let position = number(text.strip_suffix(['_', '-']).unwrap_or(text))?;
    Some((position, unit))
}

/// The unit that all these names write after their number, as in `5000 cm-1`.
pub fn written_unit(labels: &[String]) -> Option<&'static str> {
    let mut units = labels.iter().map(|label| written_band(label)?.1);
    let unit = units.next()??;
    (unit != "um" && units.all(|other| other == Some(unit))).then_some(unit)
}

/// The positions in the names of columns whose unit nobody declared. Whole numbers from 0 or 1 count
/// the columns, as in a table that pandas wrote, with a gap where a target was: they are only names.
/// So are those of one column in four, such as 1, 5, 9.
pub fn undeclared_positions(labels: &[String]) -> Option<Vec<f64>> {
    let found = band_positions(labels)?;
    let mut sorted = found.clone();
    sorted.sort_by(f64::total_cmp);
    let (least, most) = (sorted[0], sorted[sorted.len() - 1]);
    let mut steps = sorted.windows(2).map(|pair| pair[1] - pair[0]);
    let step = steps.next().unwrap_or_default();
    let thinned = (0.0..step.min(100.0)).contains(&least) && steps.all(|other| other == step);
    let counts = ((least == 0.0 || least == 1.0) && most < 2.0 * found.len() as f64 || thinned)
        && found.iter().all(|position| position.fract() == 0.0);
    (!counts).then_some(found)
}

/// The bands of a source in `wanted`, `nm` or `cm-1`. Columns that the user declared without an axis
/// (`none` or `index`) are counted from 0.
///
/// # Errors
/// When `unit` is not the one of an axis, and when a label is not a number above zero.
pub fn bands_in(labels: &[String], unit: &str, wanted: &str) -> Result<Vec<f64>> {
    if matches!(unit, "none" | "index") {
        return Ok((0..labels.len()).map(|column| column as f64).collect());
    }
    if !matches!(unit, "nm" | "cm-1") {
        return Err(format!(
            "the unit of the bands is not declared, so they cannot be given in {wanted}: declare `header_unit`, \"nm\" for wavelengths or \"cm-1\" for wavenumbers"
        ));
    }
    let bands = band_positions(labels);
    let bands = bands.ok_or_else(|| format!("the names of the bands are not numbers in {unit}"))?;
    if bands.iter().any(|band| *band <= 0.0) {
        return Err(format!("the bands in {unit} must be above zero"));
    }
    in_unit(&bands, unit, wanted).ok_or_else(|| format!("bands cannot be given in {wanted}"))
}

/// The positions of an axis in another unit: `nm`, `um` or `cm-1`. None for another unit.
pub fn in_unit(positions: &[f64], unit: &str, wanted: &str) -> Option<Vec<f64>> {
    let nm = |unit: &str, position: f64| match unit {
        "nm" => Some(position),
        "um" => Some(position * 1e3),
        "cm-1" => Some(1e7 / position),
        _ => None,
    };
    let positions = positions.iter().map(|position| match wanted {
        _ if unit == wanted => nm(unit, *position).and(Some(*position)),
        "um" => Some(nm(unit, *position)? / 1e3),
        _ => nm(wanted, nm(unit, *position)?), // The way back from nm is the same.
    });
    positions.collect()
}

/// These columns of a block whose last axis has `count` of them.
fn take_columns(block: &Matrix, columns: &[usize], count: usize) -> Matrix {
    let follow = columns.windows(2).all(|pair| pair[1] == pair[0] + 1);
    let mut cells = Vec::with_capacity(block.values().len() / count * columns.len());
    for bands in block.values().chunks_exact(count) {
        match columns.first() {
            Some(first) if follow => cells.extend_from_slice(&bands[*first..first + columns.len()]),
            _ => cells.extend(columns.iter().map(|column| bands[*column])),
        }
    }
    matrix_from(cells, block.len(), block.width() / count * columns.len())
}

impl Source {
    /// Take the bands of a training: its columns in its order, with its names, unit and
    /// coordinates. Gives the warnings of [`training_columns`].
    ///
    /// A spectrum and a table of numbers are the same matrix, and take the form of the training.
    /// For display, keep the labels of the new rows when the training had none.
    ///
    /// # Errors
    /// Those of [`training_columns`]. The source is then unchanged.
    pub fn take_training_bands(
        &mut self,
        trained: &SourceSchema,
        display: bool,
    ) -> Result<Vec<String>> {
        let is_series = matches!(self.values, Values::Series(_));
        if is_series || self.axes.len() != trained.axes.len() {
            return Ok(Vec::new());
        }
        let given = self.schema();
        let (columns, warnings) = training_columns(&given, trained)?;
        let (Some(axis), Some(trained_axis)) = (band_axis(&given), band_axis(trained)) else {
            return Ok(warnings);
        };
        let same_places = columns.iter().copied().eq(0..axis.size);
        // When the training has no labels, an explanation still knows the axis of these rows.
        let unnamed = trained_axis.places.is_none() && trained.features.is_none();
        if display && same_places && unnamed {
            return Ok(warnings);
        }
        if !same_places {
            self.values = match &self.values {
                Values::Numbers(parts) => {
                    let blocks = parts.blocks().iter();
                    let blocks = blocks.map(|block| take_columns(block, &columns, axis.size));
                    Values::Numbers(Parts::new(blocks.collect::<Vec<_>>()))
                }
                Values::Table(table) => {
                    Values::Table(columns.iter().map(|at| table[*at].clone()).collect())
                }
                Values::Series(_) => unreachable!("a series keeps its channels"),
            };
        }
        let is_matrix = |is: Representation| {
            matches!(is, Representation::Signal | Representation::NumericTable)
        };
        if is_matrix(self.representation) && is_matrix(trained.representation) {
            self.representation = trained.representation;
            self.axes = Arc::clone(&trained.axes);
        } else {
            let mut axes = self.axes.to_vec();
            if let Some(axis) = axes.last_mut() {
                axis.size = columns.len();
                axis.unit = trained_axis.unit.clone();
                axis.places = trained_axis.places.clone();
            }
            self.axes = axes.into();
        }
        self.features = trained.features.clone();
        Ok(warnings)
    }
}

#[cfg(test)]
#[path = "bands_tests.rs"]
mod tests;
