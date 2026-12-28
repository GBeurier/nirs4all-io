// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! New rows take the bands of a training.
//!
//! A model reads its columns by position, and the number of columns does not show which bands
//! they hold. The training decides the bands: the columns of other rows are found by their
//! coordinates or names, and by position only when one side has neither.
use std::collections::{BTreeSet, HashMap};

use serde_json::{json, Value};

use crate::public_dataset::DatasetResult;

/// What to check when columns are read by position.
const BY_POSITION: &str =
    "columns are read by position, so check that each column holds the same band";

/// The last axis of a source, or of its schema, when it has bands: columns, variables or
/// channels, and not the width of a picture.
fn band_axis(of: &Value) -> Option<&str> {
    let axis = of["axes"].as_array()?.get(1..)?.last()?.as_str()?;
    (axis != "width").then_some(axis)
}

/// The number of bands of a source or of its schema.
fn width(of: &Value) -> usize {
    let shape = of.get("shape").unwrap_or(&of["array"]["shape"]);
    let last = shape.as_array().and_then(|shape| shape.last());
    last.and_then(Value::as_u64).unwrap_or_default() as usize
}

/// The labels of a list as text. `1000.0` is `1000`.
fn texts(labels: &Value) -> Option<Vec<String>> {
    let text = |label: &Value| match label.as_f64() {
        Some(number) => number.to_string(),
        None => label.as_str().unwrap_or_default().to_owned(),
    };
    let labels = labels.as_array().filter(|labels| !labels.is_empty())?;
    Some(labels.iter().map(text).collect())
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

/// Whether the labels only count the columns, from 0 or from 1: `1, 2, 3` or `V0, V1, V2`.
fn counted(labels: &[String]) -> bool {
    let prefix = labels[0].trim_end_matches(|c: char| c.is_ascii_digit());
    let from = |start: usize| {
        let mut places = labels.iter().zip(start..);
        places.all(|(label, place)| label.strip_prefix(prefix) == Some(&place.to_string()))
    };
    from(0) || from(1)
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

fn listed(bands: &[&str]) -> String {
    let more = if bands.len() > 5 { " and more" } else { "" };
    let shown = &bands[..bands.len().min(5)];
    format!("{}{more}", shown.join(", "))
}

/// What to say about the rows of `source`, whose columns have no label, when the training with the
/// `public_source_schema` `trained` has bands. Labels that count the columns name no band.
pub fn unchecked_bands(source: &str, trained: &Value) -> Option<String> {
    let coordinates = band_axis(trained).and_then(|axis| texts(&trained["axis_coordinates"][axis]));
    let names = texts(&trained["feature_names"]);
    let mut labels = [coordinates, names].into_iter().flatten();
    labels.any(|labels| !counted(&labels)).then(|| {
        format!("cannot check the bands of `{source}`, whose columns have no names: {BY_POSITION}")
    })
}

/// The columns of `given` that hold the bands of `trained`, in their order, and what the user
/// has to know. Both are sources of a normalized record, or their `public_source_schema`.
///
/// Coordinates or names say which band a column holds. When one side has neither, or when the
/// two sides write other names for as many columns, the columns are read by position, with a
/// warning. Without any label to compare, another number of columns is left to the caller.
/// Coordinates are compared first, then names, then the coordinates of one side with the names of
/// the other one.
///
/// # Errors
/// When a band of the training is missing, when a column of numbers lies half a band step or
/// more from its band, and when the two sides declare other units.
pub fn training_columns(
    given: &Value,
    trained: &Value,
) -> DatasetResult<(Vec<usize>, Vec<String>)> {
    let columns = (0..width(given)).collect::<Vec<_>>();
    let (Some(axis), Some(trained_axis)) = (band_axis(given), band_axis(trained)) else {
        return Ok((columns, Vec::new()));
    };
    let source = given["name"].as_str().unwrap_or_default();
    let units = [
        &given["axis_units"][axis],
        &trained["axis_units"][trained_axis],
    ];
    let positions = [
        texts(&given["axis_coordinates"][axis]),
        texts(&trained["axis_coordinates"][trained_axis]),
    ];
    if let [Value::String(new), Value::String(old)] = units {
        if new != old {
            return Err(format!(
                "the bands of the source `{source}` are in {new}, and those of the training data in {old}: give them in {old}"
            ));
        }
    }
    let names = [
        texts(&given["feature_names"]),
        texts(&trained["feature_names"]),
    ];
    let same_width = columns.len() == width(trained);
    let pairs = match (&positions, &names) {
        ([Some(new), Some(old)], _) => vec![in_one_form(new, old)],
        ([new_at, old_at], [new_names, old_names]) => {
            let pairs = [
                (new_names, old_names),
                (new_at, old_names),
                (new_names, old_at),
            ];
            let both = |(new, old): (&Option<Vec<_>>, &Option<Vec<_>>)| {
                Some(in_one_form(new.as_ref()?, old.as_ref()?))
            };
            pairs.into_iter().filter_map(both).collect()
        }
    };
    let Some((new, old)) = pairs
        .iter()
        .find(|pair| share_a_band(pair))
        .or(pairs.first())
    else {
        let nothing_trained = positions[1].is_none() && names[1].is_none();
        let counts = names[0].as_ref().is_none_or(|names| counted(names));
        let notice = match nothing_trained {
            _ if !same_width => None,
            false => unchecked_bands(source, trained),
            true if positions[0].is_none() && counts => None,
            true => Some(format!(
                "cannot check the bands of `{source}`, because the columns of the training data have no names: {BY_POSITION}"
            )),
        };
        return Ok((columns, Vec::from_iter(notice)));
    };
    let new_keys = new.iter().map(|label| key(label)).collect::<Vec<_>>();
    let places: HashMap<_, _> = new_keys.iter().zip(0..).collect();
    let found = old.iter().map(|label| places.get(&key(label)).copied());
    let found = found.collect::<Vec<Option<usize>>>();
    let missing = old.iter().zip(&found).filter(|(_, found)| found.is_none());
    let mut missing = missing.map(|(label, _)| label.as_str()).collect::<Vec<_>>();
    let distinct = found.iter().collect::<BTreeSet<_>>().len();
    let one_each = places.len() == new.len() && distinct == old.len();
    if let (true, Some(columns)) = (one_each, found.into_iter().collect::<Option<Vec<_>>>()) {
        if let ([Some(_), Some(_)], [Some(new), Some(old)]) = (&positions, &names) {
            let mut pairs = columns.iter().map(|column| &new[*column]).zip(old);
            if let Some((new, old)) = pairs.find(|(new, old)| key(new) != key(old)) {
                return Err(format!(
                    "the names of the columns of the source `{source}` differ from those of the training at the same coordinate, for example `{new}` and `{old}`"
                ));
            }
        }
        let used = columns.iter().copied().collect::<BTreeSet<_>>();
        let left = new.iter().enumerate().filter(|(at, _)| !used.contains(at));
        let left = left.map(|(_, label)| label.as_str()).collect::<Vec<_>>();
        let warning = format!(
            "{} column(s) of the source `{source}` are left out, because the training data does not have them: {}",
            left.len(),
            listed(&left)
        );
        let warnings = Vec::from_iter((!left.is_empty()).then_some(warning));
        return Ok((columns, warnings));
    }
    let axes = numbers(new).zip(numbers(old));
    if same_width {
        let nothing_shared = missing.len() == old.len();
        let counts = [new, old].map(|labels| counted(labels));
        let by_position = match &axes {
            _ if counts == [true; 2] || counts.contains(&true) && nothing_shared => true,
            Some((new, trained)) => {
                let apart = half_a_step_apart(new, trained);
                let named = apart.iter().map(|at| old[*at].as_str());
                // A band that moved to another column is not missing.
                let absent = named.filter(|label| missing.contains(label));
                let absent = absent.collect::<Vec<_>>();
                if !absent.is_empty() {
                    missing = absent;
                }
                apart.is_empty()
            }
            // One side has numbers and the other one words.
            None => nothing_shared && numbers(new).is_some() != numbers(old).is_some(),
        };
        if by_position {
            let mut pairs = new.iter().zip(old);
            let other = pairs.find(|(new, old)| key(new) != key(old));
            let warning = other.map(|(new, old)| {
                format!(
                    "the names of the bands of the source `{source}` differ from those of the training data, for example `{new}` and `{old}`: {BY_POSITION}"
                )
            });
            return Ok((columns, Vec::from_iter(warning)));
        }
    }
    if missing.is_empty() {
        return Err(format!(
            "two columns of the source `{source}` or of the training data have the same name: give each band once"
        ));
    }
    let nearest = axes.map_or_else(String::new, |(axis, _)| {
        let band = number(missing[0]).unwrap_or_default();
        let near = |at: &&f64| (**at - band).abs();
        let near = axis.iter().min_by(|a, b| near(a).total_cmp(&near(b)));
        let near = near.copied().unwrap_or_default();
        format!("; the nearest band to {} is {near}", missing[0])
    });
    Err(format!(
        "the source `{source}` lacks {} band(s) of the training data: {}{nearest}. Given {new:?}, expected {old:?}. If a file has no row of band names, declare that it has no header (`has_header: false`)",
        missing.len(),
        listed(&missing)
    ))
}

/// The columns of a source in the file of a partition, before a policy for missing values removed some.
#[derive(Debug, Clone, Default)]
pub struct FileBands {
    pub names: Vec<String>,
    /// Whether the file names its columns. Without a row of names, `names` only counts them.
    pub named: bool,
    /// The unit that the user or the file declared.
    pub unit: Option<String>,
    /// The places of the removed columns.
    pub removed: Vec<usize>,
}

impl FileBands {
    fn kept(&self) -> Vec<usize> {
        let places = 0..self.names.len();
        places.filter(|at| !self.removed.contains(at)).collect()
    }

    /// The `public_source_schema` of these columns.
    fn schema(&self, source: &str, columns: &[usize]) -> Value {
        let names = columns.iter().map(|at| &self.names[*at]);
        let unit = self.unit.as_deref();
        let unit = unit.filter(|unit| matches!(*unit, "nm" | "cm-1"));
        json!({
            "name": source, "axes": ["sample", "feature"], "shape": [null, columns.len()],
            "feature_names": self.named.then(|| names.collect::<Vec<_>>()),
            "axis_units": unit.map_or(json!({}), |unit| json!({"feature": unit})), "axis_coordinates": {},
        })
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
) -> DatasetResult<(Vec<usize>, Vec<String>)> {
    let every = (0..given.names.len()).collect::<Vec<_>>();
    let kept = trained.kept();
    let same_width = trained.names.len() == given.names.len();
    let compared = if same_width { &every } else { &kept };
    let (mut columns, warnings) = training_columns(
        &given.schema(source, &every),
        &trained.schema(source, compared),
    )?;
    if columns.len() != compared.len() {
        return Err(format!(
            "the source `{source}` has {} columns and the training data has {}, without a name that says which ones are the same",
            columns.len(), kept.len()
        ));
    }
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
    let position = |label: &String| {
        let text = label.trim().to_lowercase();
        let units = ["nm", "µm", "μm", "um", "cm-1", "cm1", "cm⁻¹"];
        let text = units
            .iter()
            .find_map(|unit| text.strip_suffix(unit))
            .unwrap_or(&text);
        let text = text.trim_end();
        number(text.strip_suffix(['_', '-']).unwrap_or(text))
    };
    labels
        .iter()
        .map(position)
        .collect::<Option<Vec<_>>>()
        .filter(|found| !found.is_empty())
}

/// The positions in the names of columns whose unit nobody declared. Whole numbers from 0 or 1 count
/// the columns, as in a table that pandas wrote, with a gap where a target was: they are only names.
pub fn undeclared_positions(labels: &[String]) -> Option<Vec<f64>> {
    let found = band_positions(labels)?;
    let least = found.iter().copied().fold(f64::INFINITY, f64::min);
    let most = found.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let counts = (least == 0.0 || least == 1.0)
        && most < 2.0 * found.len() as f64
        && found.iter().all(|position| position.fract() == 0.0);
    (!counts).then_some(found)
}

/// The bands of a source in `wanted`, `nm` or `cm-1`. Columns that the user declared without an axis
/// (`none` or `index`) are counted from 0.
///
/// # Errors
/// When `unit` is not the one of an axis, and when a label is not a number above zero.
pub fn bands_in(labels: &[String], unit: &str, wanted: &str) -> DatasetResult<Vec<f64>> {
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

/// Keep `columns` of the last axis, in this order.
fn take_columns(values: &mut Value, axes_before: usize, columns: &[usize]) {
    let Some(cells) = values.as_array_mut() else {
        return;
    };
    if axes_before > 0 {
        for part in cells {
            take_columns(part, axes_before - 1, columns);
        }
        return;
    }
    let kept = columns.iter().map(|column| cells[*column].take()).collect();
    *cells = kept;
}

/// Give a source of a normalized record the bands of a training, whose `public_source_schema` is
/// `schema`: its columns in its order, with its names, unit and coordinates. Returns the warnings of
/// [`training_columns`]. A source with another number of columns and no labels stays as it is.
///
/// A spectrum and a table of numbers are the same matrix, and take the form of the training.
///
/// # Errors
/// Those of [`training_columns`]. The source is then unchanged.
pub fn take_training_bands(source: &mut Value, schema: &Value) -> DatasetResult<Vec<String>> {
    let rank = |of: &Value| of["axes"].as_array().map_or(0, Vec::len);
    if source["source_kind"] == "ragged_series" || rank(source) != rank(schema) {
        return Ok(Vec::new());
    }
    let (columns, warnings) = training_columns(source, schema)?;
    let Some(trained_axis) = band_axis(schema) else {
        return Ok(warnings);
    };
    let coordinates = &schema["axis_coordinates"][trained_axis];
    let labelled = !coordinates.is_null() || !schema["feature_names"].is_null();
    if columns.len() != width(schema) || !labelled {
        return Ok(warnings);
    }
    let axis = band_axis(source).unwrap_or(trained_axis).to_owned();
    let same_places = columns.iter().copied().eq(0..width(source));
    // Names that only count the columns say less than the coordinates of the source.
    let only_counts = coordinates.is_null()
        && texts(&schema["feature_names"]).is_some_and(|names| counted(&names));
    if same_places && only_counts && source["axis_coordinates"][&axis].is_array() {
        return Ok(warnings);
    }
    if !same_places {
        take_columns(&mut source["array"]["values"], rank(schema) - 1, &columns);
        source["array"]["shape"][rank(schema) - 1] = json!(columns.len());
    }
    let matrix = |of: &Value| {
        let form = of["representation_id"].as_str();
        matches!(form, Some("signal_1d" | "tabular_numeric"))
    };
    let own_axis = match matrix(source) && matrix(schema) {
        true => trained_axis,
        false => &axis,
    };
    let trained = [
        ("axis_units", &schema["axis_units"][trained_axis]),
        ("axis_coordinates", coordinates),
    ];
    for (key, value) in trained {
        if let Some(fields) = source[key].as_object_mut() {
            fields.remove(&axis);
            if !value.is_null() {
                fields.insert(own_axis.to_owned(), value.clone());
            }
        }
    }
    source["feature_names"] = schema["feature_names"].clone();
    if own_axis != axis {
        source["representation_id"] = schema["representation_id"].clone();
        source["axes"] = schema["axes"].clone();
    }
    Ok(warnings)
}
