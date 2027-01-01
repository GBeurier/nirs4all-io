// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Fixed-size raw dataset transport. Identity alignment belongs to IO.
use crate::dataset_rows::block_labels;
use crate::multimodal_import::shared_group_warning;
use serde::{Serialize, Serializer};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Compiled IO-owned vocabulary for caller-composed dataset contracts.
pub const OWNER_ID: &str = "nirs4all-io";
pub const PUBLIC_RECORD_CONTENT_TYPES: &[(&str, u32)] =
    &[("nirs4all.dataset.v1", 1), ("nirs4all.dataset.v2", 2)];
/// Explicit opt-in record for packed per-measurement validity.
pub const MASKED_RAGGED_DATASET_TYPE: (&str, u32) = ("nirs4all.dataset.v3", 3);
/// Raw byte identity and normalized whole-content identity are distinct profiles;
/// these constants do not certify any language binding's executed capabilities.
pub const CONTENT_IDENTITY_PROFILES: &[&str] = &["sha256.raw.v1", "nirs4all.io.dataset-content.v1"];

pub type DatasetResult<T> = Result<T, String>;
fn fail<T>(label: &str) -> DatasetResult<T> {
    Err(label.to_owned())
}
pub const MULTIMODAL_TYPE: (&str, u32) = ("nirs4all.multimodal-dataset", 1);
pub const MULTIMODAL_NAME: &str = "multimodal";
pub const DEFAULT_ALIGNMENT: &str = "strict";
pub const DEFAULT_PRESENT: bool = true;
pub const SERIES_REPRESENTATION: &str = "series_mv";
pub const SERIES_AXES: &[&str] = &["sample", "time", "variable"];
pub const MIXED_TABLES: &[&str] = &["tabular_mixed", "sample_metadata"];
pub const MULTIMODAL_FIELDS: &[&str] = &[
    "schema",
    "schema_version",
    "name",
    "sample_ids",
    "sources",
    "y",
    "groups",
    "partitions",
];
/// The names of these targets were assigned by IO for display.
pub const UNNAMED_TARGETS: &str = "unnamed_targets";
pub const MULTIMODAL_OPTIONAL: &[&str] = &[
    UNNAMED_TARGETS,
    "counted_targets",
    "target_names",
    "target_mask",
    "task_type",
    "source_alignment",
    "independent_unit_ids",
    "repetition_ids",
    "metadata",
];
pub const DENSE_SOURCE_FIELDS: &[&str] = &[
    "name",
    "sample_ids",
    "representation_id",
    "axes",
    "feature_names",
    "axis_units",
    "axis_coordinates",
    "array",
];
pub const RAGGED_SOURCE_FIELDS: &[&str] = &[
    "source_kind",
    "name",
    "sample_ids",
    "representation_id",
    "axes",
    "array",
    "offsets",
    "time_coordinates",
    "channel_names",
    "time_unit",
    "presence_mask",
];

fn closed(value: &Value, required: &[&str], optional: &[&str]) -> DatasetResult<()> {
    let object = value.as_object().ok_or("Expected object")?;
    if required.iter().any(|key| !object.contains_key(*key))
        || object
            .keys()
            .any(|key| !required.contains(&key.as_str()) && !optional.contains(&key.as_str()))
    {
        return fail("Invalid dataset fields");
    }
    Ok(())
}
pub fn strings(value: &Value, unique: bool) -> DatasetResult<Vec<String>> {
    let mut seen = BTreeSet::new();
    value
        .as_array()
        .ok_or("Expected identity array")?
        .iter()
        .map(|v| {
            let s = v
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("Nonempty string identities required, got {v}"))?;
            if unique && !seen.insert(s.to_owned()) {
                return Err(format!("Duplicate identities: '{s}'"));
            }
            Ok(s.to_owned())
        })
        .collect()
}
/// Names that IO writes itself in the relation of a row, beside each `io.*`.
const RESERVED_METADATA: &[&str] = &[
    "origin_id",
    "input_origin_id",
    "group_id",
    "independent_unit_id",
    "repetition_id",
    "partition",
    "fold_id",
];
/// Whether a metadata column has a name that a record keeps for its own columns.
pub fn is_reserved(name: &str) -> bool {
    name.starts_with("io.") || RESERVED_METADATA.contains(&name)
}
/// The names of rows that nobody named: their numbers `s0`, `s1`. The record says so in
/// [`NUMBERED`], because a user can choose the same names.
pub fn row_numbers(rows: usize) -> Vec<String> {
    (0..rows).map(|row| format!("s{row}")).collect()
}
/// The member of a record that says which of its names nobody gave: `true` for all of them, or
/// their list beside rows that have a name. It is not in the content identity of the dataset.
pub const NUMBERED: &str = "numbered_rows";
/// Metadata columns that supply the labels of edited rows. Only the labels enter the content identity.
pub const DECLARED_COLUMNS: &str = "declared_columns";
/// The member of a record with some rows of another dataset: what [`row_parent`] says of them.
pub const PARENT: &str = "parent";
/// Which rows a record has: the identity of the `dataset` that they come from, by its spectra and its
/// targets, and the place of each row there, in `rows`. A dataset that is no part of another one is its
/// own. Two rows are the same when both agree, or when the user gave them one name.
pub fn row_parent(record: &Value) -> DatasetResult<Value> {
    use sha2::{Digest, Sha256};
    if record[PARENT].is_object() {
        return Ok(record[PARENT].clone());
    }
    let record = normalize_dataset(record)?;
    let data = &record["dataset"];
    let cells = |array: &Value| array["values"].clone();
    let source =
        |source: &Value| ["array", "offsets", "presence_mask"].map(|part| cells(&source[part]));
    let sources = data["sources"].as_array().into_iter().flatten();
    let sources = sources.map(source).collect::<Vec<_>>();
    let content = json!([sources, cells(&data["y"]), cells(&data["target_mask"])]);
    let content = Sha256::digest(canonical_content_bytes(&content)?);
    let rows = data["sample_ids"].as_array().map_or(0, Vec::len);
    let rows = (0..rows).collect::<Vec<_>>();
    Ok(json!({"dataset": format!("{content:x}"), "rows": rows}))
}
/// The [`PARENT`] of a record with the rows of this one that have these names. A row that this record
/// leaves apart has its name for a place.
pub fn parent_of_rows(record: &Value, names: &[String]) -> DatasetResult<Value> {
    let mut parent = row_parent(record)?;
    let ids = record["dataset"]["sample_ids"].as_array();
    let ids = ids.into_iter().flatten().filter_map(Value::as_str);
    let places = parent["rows"].as_array().into_iter().flatten().cloned();
    let places = ids.zip(places).collect::<BTreeMap<_, _>>();
    let place = |name: &String| places.get(name.as_str()).cloned();
    let rows = names.iter().map(|name| place(name).unwrap_or(json!(name)));
    parent["rows"] = rows.collect();
    Ok(parent)
}
/// The names of a record that nobody gave. They say nothing outside its dataset. An origin that
/// another row declares is a sample that the user named, also under such a name.
pub fn unnamed_rows(record: &Value) -> BTreeSet<String> {
    let list = |names: &Value| names.as_array().cloned().unwrap_or_default();
    let ids = list(&record["dataset"]["sample_ids"]);
    let mut unnamed = match &record[NUMBERED] {
        Value::Bool(true) => ids.clone(),
        names => list(names),
    };
    let copies = list(&record["copy_of"]).into_iter();
    let copies = copies.chain(std::iter::repeat(Value::Null));
    let rows = list(&record["origin_ids"]).into_iter().zip(ids).zip(copies);
    let declared = rows.filter(|((origin, own), copied)| origin != own && origin != copied);
    let declared = declared.map(|((origin, _), _)| origin.to_string());
    let declared = declared.collect::<BTreeSet<_>>();
    unnamed.retain(|name| !declared.contains(&name.to_string()));
    let unnamed = unnamed.iter().filter_map(Value::as_str);
    unnamed.map(String::from).collect()
}
/// Write the names of the record that nobody gave.
pub(crate) fn mark_unnamed(record: &mut Value, unnamed: &BTreeSet<String>) {
    record[NUMBERED] = json!(unnamed);
    if let (true, Some(fields)) = (unnamed.is_empty(), record.as_object_mut()) {
        fields.remove(NUMBERED);
    }
}
/// The names of the `rows` of a table: the values of the first of the columns `identity` that
/// has another one in each row, else none. The columns that a record cannot hold leave
/// `metadata`, and the second answer has their names.
pub fn name_samples(
    metadata: &mut Map<String, Value>,
    identity: &[String],
    rows: usize,
) -> (Option<Vec<String>>, Vec<String>) {
    let names = identity.iter().find_map(|column| {
        let cells = metadata.get(column)?.as_array()?.iter().map(metadata_text);
        let cells = cells.collect::<Option<Vec<_>>>()?;
        let known = cells.iter().filter(|name| !name.trim().is_empty());
        (cells.len() == rows && known.collect::<BTreeSet<_>>().len() == rows).then_some(cells)
    });
    let reserved = metadata.keys().filter(|name| is_reserved(name)).cloned();
    let reserved = reserved.collect::<Vec<_>>();
    metadata.retain(|name, _| !reserved.contains(name));
    (names, reserved)
}
/// Check the metadata columns of a cohort: one text, number, boolean or null for each sample.
pub fn validate_metadata(value: &Value, samples: usize) -> DatasetResult<()> {
    let columns = value
        .as_object()
        .filter(|columns| !columns.is_empty())
        .ok_or("metadata must be an object with at least one named column")?;
    for (name, cells) in columns {
        if name.trim().is_empty() {
            return fail("metadata column names must be non-empty");
        }
        if is_reserved(name) {
            return fail(&format!(
                "metadata column '{name}' has a reserved name; rename the column"
            ));
        }
        let cells = cells.as_array().filter(|cells| cells.len() == samples);
        let cells = cells.ok_or_else(|| {
            format!("metadata column '{name}' needs one value for each of the {samples} samples")
        })?;
        let known = |cell: &Value| match cell {
            Value::String(text) => !text.trim().is_empty(),
            Value::Array(_) | Value::Object(_) => false,
            _ => true,
        };
        if !cells.iter().all(known) {
            return fail(&format!(
                "metadata column '{name}' accepts text, numbers, booleans or null; an empty text is null"
            ));
        }
    }
    Ok(())
}
/// The text of a metadata cell, which names a group; none for null. A number has the shortest
/// text that gives it back, and `2` and `2.0` are one number: `2`.
pub fn metadata_text(cell: &Value) -> Option<String> {
    match cell {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => {
            let whole = number.as_f64().filter(|value| value.fract() == 0.0);
            match whole.filter(|value| number.is_f64() && value.abs() < 9_007_199_254_740_992.0) {
                Some(value) => Some((value as i64).to_string()),
                None => Some(number.to_string()),
            }
        }
        other => Some(other.to_string()),
    }
}
/// The metadata of one sample of a normalized dataset object, as text or null.
pub fn metadata_row(raw: &Value, index: usize) -> impl Iterator<Item = (String, Value)> + '_ {
    let columns = raw["metadata"].as_object().into_iter().flatten();
    columns.map(move |(name, cells)| (name.clone(), json!(metadata_text(&cells[index]))))
}
fn dimensions(value: &Value) -> DatasetResult<Vec<usize>> {
    let shape = value.as_array().ok_or("Shape array required")?;
    if shape.is_empty() || shape.len() > 8 {
        return fail("Invalid tensor rank");
    }
    let result: Vec<usize> = shape
        .iter()
        .map(|x| {
            x.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| "Shape must contain nonnegative integers".to_owned())
        })
        .collect::<Result<_, _>>()?;
    result
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .ok_or("Shape size overflows usize")?;
    Ok(result)
}
fn cell(value: &Value, dtype: &str) -> DatasetResult<()> {
    cell_with_storage(
        value,
        dtype,
        if dtype == "float32" {
            crate::materialize::NumericStorage::Float32
        } else {
            crate::materialize::NumericStorage::Float64
        },
    )
}
fn cell_with_storage(
    value: &Value,
    dtype: &str,
    storage: crate::materialize::NumericStorage,
) -> DatasetResult<()> {
    let valid = match dtype {
        "object" => value.is_null() || value.is_boolean() || value.is_string() || value.is_number(),
        "bool" => value.is_boolean(),
        "float64" => value.as_f64().is_some_and(f64::is_finite),
        "float32" => value
            .as_f64()
            .is_some_and(|x| x.is_finite() && (x as f32).is_finite()),
        "int64" => value.as_i64().is_some(),
        "uint64" => value.as_u64().is_some(),
        "int32" => value.as_i64().is_some_and(|x| i32::try_from(x).is_ok()),
        "uint32" => value.as_u64().is_some_and(|x| u32::try_from(x).is_ok()),
        "int16" => value.as_i64().is_some_and(|x| i16::try_from(x).is_ok()),
        "uint16" => value.as_u64().is_some_and(|x| u16::try_from(x).is_ok()),
        "int8" => value.as_i64().is_some_and(|x| i8::try_from(x).is_ok()),
        "uint8" => value.as_u64().is_some_and(|x| u8::try_from(x).is_ok()),
        _ if dtype.starts_with("<U") => dtype[2..]
            .parse::<usize>()
            .ok()
            .zip(value.as_str())
            .is_some_and(|(n, s)| s.chars().count() <= n),
        _ => false,
    };
    if dtype == "object"
        && (value
            .as_i64()
            .is_some_and(|x| x.unsigned_abs() > 9_007_199_254_740_991)
            || value.as_u64().is_some_and(|x| x > 9_007_199_254_740_991))
    {
        return fail("Integer precision exceeds portable JSON range");
    }
    if dtype == "object"
        && value
            .as_f64()
            .is_some_and(|x| x.fract() == 0.0 && x.abs() > 9_007_199_254_740_991.0)
    {
        return fail("Object numeric integers must be exactly representable in JavaScript");
    }
    if dtype != "object" && value.is_number() {
        storage.json_number(value, Some(dtype))?;
    }
    if !valid {
        return fail("Array scalar incompatible with dtype (finite fixed-size transport required)");
    }
    Ok(())
}
fn nested(
    value: &Value,
    shape: &[usize],
    dtype: &str,
    storage: crate::materialize::NumericStorage,
    missing: bool,
) -> DatasetResult<()> {
    if shape.is_empty() {
        if missing && value.is_null() && dtype.starts_with("float") {
            return Ok(());
        }
        return cell_with_storage(value, dtype, storage);
    }
    let rows = value
        .as_array()
        .ok_or("Rectangular nested values required")?;
    if rows.len() != shape[0] {
        return fail("Array shape differs from values");
    }
    for row in rows {
        nested(row, &shape[1..], dtype, storage, missing)?;
    }
    Ok(())
}
fn array(value: &Value) -> DatasetResult<Vec<usize>> {
    array_with_storage(value, None, false)
}
/// The shape of the cells of a source. `null` is a missing cell of a float array.
fn source_array(
    value: &Value,
    storage: Option<crate::materialize::NumericStorage>,
) -> DatasetResult<Vec<usize>> {
    array_with_storage(value, storage, true)
}
fn array_with_storage(
    value: &Value,
    storage: Option<crate::materialize::NumericStorage>,
    missing: bool,
) -> DatasetResult<Vec<usize>> {
    closed(value, &["dtype", "shape", "values"], &[])?;
    let shape = dimensions(&value["shape"])?;
    let dtype = value["dtype"].as_str().ok_or("Dtype string required")?;
    // Check dtype even for an empty array.
    let probe = if dtype == "object" {
        Value::Null
    } else if dtype == "bool" {
        json!(false)
    } else if dtype.starts_with("<U") {
        json!("")
    } else {
        json!(0)
    };
    cell(&probe, dtype)?;
    nested(
        &value["values"],
        &shape,
        dtype,
        storage.unwrap_or(if dtype == "float32" {
            crate::materialize::NumericStorage::Float32
        } else {
            crate::materialize::NumericStorage::Float64
        }),
        missing,
    )?;
    Ok(shape)
}
fn round_storage(array: &mut Value) -> DatasetResult<()> {
    fn round(value: &mut Value, dtype: crate::materialize::NumericStorage) -> DatasetResult<()> {
        if let Some(rows) = value.as_array_mut() {
            for row in rows {
                round(row, dtype)?;
            }
        } else if !value.is_null() {
            // Source validation precedes this normalization. Preserve original
            // scalars in owner_dataset_record, but expose the actual declared
            // float bits in the normalized source record.
            *value = json!(dtype.json_number(
                value,
                Some(match dtype {
                    crate::materialize::NumericStorage::Float32 => "float32",
                    crate::materialize::NumericStorage::Float64 => "float64",
                })
            )?);
        }
        Ok(())
    }
    let dtype = match array["dtype"].as_str() {
        Some("float32") => Some(crate::materialize::NumericStorage::Float32),
        Some("float64") => Some(crate::materialize::NumericStorage::Float64),
        _ => None,
    };
    if let Some(dtype) = dtype {
        round(&mut array["values"], dtype)?;
    }
    Ok(())
}

fn axes(
    representation: &str,
) -> DatasetResult<(&'static [&'static str], &'static str, &'static str)> {
    Ok(match representation {
        "signal_1d" => (&["sample", "wavelength"], "dense_signal", "nirs"),
        "tabular_numeric" => (&["sample", "feature"], "table", "tabular"),
        "tabular_mixed" => (&["sample", "column"], "table", "tabular"),
        "sample_metadata" => (&["sample", "field"], "metadata", "metadata"),
        "gray_image" => (&["sample", "height", "width"], "gray_image", "image"),
        "rgb_image" => (
            &["sample", "height", "width", "channel"],
            "image_rgb",
            "image",
        ),
        "mc_image" => (
            &["sample", "height", "width", "channel"],
            "multichannel_image",
            "image",
        ),
        "multispectral_image" => (
            &["sample", "height", "width", "band"],
            "multichannel_image",
            "image",
        ),
        "text_raw" => (&["sample"], "text", "text"),
        "cube_hwb" => (
            &["sample", "height", "width", "band"],
            "hyperspectral_cube",
            "hyperspectral",
        ),
        "variant_matrix" | "dosage_matrix" => {
            (&["sample", "variant"], "genotype_matrix", "genotype")
        }
        SERIES_REPRESENTATION => (SERIES_AXES, "time_series", "time_series"),
        _ => return fail("Unsupported fixed-size representation"),
    })
}
/// Row positions in a host buffer. A missing position means an absent modality.
fn aligned_rows(
    source: &[String],
    ids: &[String],
    strict: bool,
) -> DatasetResult<Vec<Option<usize>>> {
    let places = source.iter().zip(0..).collect::<BTreeMap<_, _>>();
    let rows: Vec<_> = ids.iter().map(|id| places.get(id).copied()).collect();
    if rows.iter().flatten().count() != source.len() || strict && source.len() != ids.len() {
        let expected = ids.iter().collect::<BTreeSet<_>>();
        let actual = source.iter().collect::<BTreeSet<_>>();
        return Err(format!(
            "Source identity alignment mismatch: missing={:?}, extra={:?}",
            expected.difference(&actual).collect::<Vec<_>>(),
            actual.difference(&expected).collect::<Vec<_>>()
        ));
    }
    Ok(rows)
}

pub fn selected_rows(source: &[String], ids: &[String]) -> DatasetResult<Vec<usize>> {
    let places = source.iter().zip(0..).collect::<BTreeMap<_, _>>();
    if places.len() != source.len() {
        return fail("Source contains duplicate sample IDs");
    }
    ids.iter()
        .map(|id| {
            places
                .get(id)
                .copied()
                .ok_or_else(|| format!("Unknown sample IDs in selection: {id}"))
        })
        .collect()
}

fn tensor_axes(source: &Value, shape: &[usize]) -> DatasetResult<&'static [&'static str]> {
    let repr = source["representation_id"]
        .as_str()
        .ok_or("Representation required")?;
    let (semantic_axes, _, _) = axes(repr)?;
    if !source["axes"].is_null() && strings(&source["axes"], true)? != semantic_axes {
        return Err(format!("{repr} requires axes {semantic_axes:?}"));
    }
    if shape.len() != semantic_axes.len()
        || shape[1..].contains(&0)
        || (repr == "rgb_image" && shape.last() != Some(&3))
    {
        return Err(format!("{repr} requires rank {} with non-empty axes and rgb_image requires exactly three channels", semantic_axes.len()));
    }
    let dtype = source["array"]["dtype"]
        .as_str()
        .ok_or("Dtype required")?
        .to_owned();
    if (repr == "variant_matrix" && dtype != "int8")
        || (repr == "dosage_matrix" && dtype != "float32")
    {
        return fail("Marker calls require int8 and dosages require float32");
    }
    if repr == "text_raw" {
        if !dtype.starts_with("<U") {
            return fail("Raw text requires a Unicode string vector");
        }
    } else if !MIXED_TABLES.contains(&repr) && (dtype == "object" || dtype.starts_with("<U")) {
        return fail("Numeric representation requires numeric dtype");
    }
    if !source["feature_names"].is_null()
        && (shape.len() != 2 || strings(&source["feature_names"], true)?.len() != shape[1])
    {
        return fail("Feature names mismatch");
    }
    for (axis, unit) in source["axis_units"]
        .as_object()
        .ok_or("Axis units object required")?
    {
        if axis == "sample"
            || !semantic_axes.contains(&axis.as_str())
            || (!unit.is_null() && unit.as_str().is_none_or(|s| s.trim().is_empty()))
        {
            return fail("Invalid axis unit");
        }
    }
    for (axis, coordinates) in source["axis_coordinates"]
        .as_object()
        .ok_or("Coordinates object required")?
    {
        let index = semantic_axes
            .iter()
            .position(|x| *x == axis)
            .filter(|i| *i > 0)
            .ok_or("Invalid coordinate axis")?;
        let coords = coordinates.as_array().ok_or("Coordinates array required")?;
        if coords.iter().any(Value::is_string) && coords.iter().any(|value| !value.is_string()) {
            return fail("Coordinates cannot mix numeric and string labels");
        }

        if coords.iter().any(|value| {
            value.as_f64().is_some_and(|number| {
                number.fract() == 0.0 && number.abs() > 9_007_199_254_740_991.0
            })
        }) {
            return fail("Axis coordinates must be exactly representable in JavaScript");
        }
        if coords.len() != shape[index]
            || coords.iter().any(|v| {
                !(v.as_str().is_some_and(|s| !s.trim().is_empty())
                    || v.as_f64().is_some_and(f64::is_finite))
            })
        {
            return Err(format!("Coordinate values/length mismatch on axis {axis}"));
        }
        let mut seen = BTreeSet::new();
        let twice = coords.iter().position(|v| !seen.insert(metadata_text(v)));
        if let Some(at) = twice {
            return Err(format!(
                "two columns are at {} on the axis `{axis}`: give each one its own position",
                coords[at]
            ));
        }
        if axis == "time" || axis == "wavelength" || (repr == "cube_hwb" && axis == "band") {
            let numbers: Vec<f64> = coords
                .iter()
                .map(|x| {
                    x.as_f64().ok_or_else(|| {
                        "Coordinates on time/wavelength axes must be numeric".to_owned()
                    })
                })
                .collect::<Result<_, _>>()?;
            let increasing = numbers.windows(2).all(|w| w[1] > w[0]);
            if !increasing && (axis == "time" || !numbers.windows(2).all(|w| w[1] < w[0])) {
                return Err(format!(
                    "Coordinates must be strictly monotonic on axis {axis}"
                ));
            }
        }
    }

    Ok(semantic_axes)
}
pub fn tensor_layout(source: &Value) -> DatasetResult<Value> {
    let shape = dimensions(&source["array"]["shape"])?;
    let names = tensor_axes(source, &shape)?;
    if source["rows"] != shape[0] {
        return fail("Source rows differ from sample IDs");
    }
    if !source["repetition_ids"].is_null() {
        check_labels(&source["repetition_ids"], "source repetition_ids", shape[0])?;
    }
    Ok(json!(names))
}

pub fn check_offsets(offsets: &[usize], points: usize) -> DatasetResult<()> {
    if offsets.first() != Some(&0)
        || offsets.last() != Some(&points)
        || offsets.windows(2).any(|pair| pair[1] < pair[0])
    {
        return fail("Ragged offsets must start at zero, increase and end at packed length");
    }

    Ok(())
}
pub fn check_times(offsets: &[usize], times: &[f64]) -> DatasetResult<()> {
    if offsets.last() != Some(&times.len()) || times.iter().any(|x| !x.is_finite()) {
        return fail("Ragged time_coordinates must be finite and match packed length");
    }
    if offsets.windows(2).any(|pair| {
        times
            .get(pair[0]..pair[1])
            .is_none_or(|slice| slice.windows(2).any(|times| times[1] <= times[0]))
    }) {
        return fail("Ragged time_coordinates must strictly increase within each sample");
    }

    Ok(())
}
pub fn ragged_channels(
    offsets: &[usize],
    presence: &[Value],
    channels: usize,
    names: &Value,
    unit: &Value,
    nonfinite_points: &[usize],
) -> DatasetResult<()> {
    if presence.len() + 1 != offsets.len() {
        return fail("Ragged offsets must provide exactly one series per source sample ID");
    }
    if presence
        .iter()
        .enumerate()
        .any(|(index, present)| present == true && offsets[index] == offsets[index + 1])
    {
        return fail(
            "Each present series needs at least one point between its packed point offsets",
        );
    }
    if !names.is_null() && strings(names, true)?.len() != channels {
        return fail("Ragged channel_names mismatch");
    }
    if !unit.is_null() && unit.as_str().is_none_or(|unit| unit.trim().is_empty()) {
        return fail("Invalid ragged time_unit");
    }

    for point in nonfinite_points {
        let series = offsets[1..].partition_point(|end| end <= point);
        if presence.get(series) == Some(&Value::Bool(true)) {
            return fail("Present ragged series values must be finite; per-cell missingness is not supported");
        }
    }
    Ok(())
}

/// A host fills unobserved cells without sending the source matrix to IO.
pub fn missing_cell(dtype: &str, target: bool) -> Value {
    if dtype == "object" && !target {
        Value::Null
    } else if dtype == "bool" {
        json!(false)
    } else if dtype.starts_with("<U") {
        json!("")
    } else if target && dtype.starts_with("float") {
        json!(0.0)
    } else {
        json!(0)
    }
}

fn placeholder(shape: &[usize], dtype: &str) -> Value {
    if shape.is_empty() {
        return missing_cell(dtype, false);
    }
    Value::Array(
        (0..shape[0])
            .map(|_| placeholder(&shape[1..], dtype))
            .collect(),
    )
}

pub(crate) fn normalize_ragged(
    source: &mut Value,
    ids: &[String],
    strict: bool,
    masked_ragged: bool,
) -> DatasetResult<()> {
    closed(
        source,
        RAGGED_SOURCE_FIELDS,
        if masked_ragged {
            &["value_validity"]
        } else {
            &[]
        },
    )?;
    if source["representation_id"] != SERIES_REPRESENTATION || source["axes"] != json!(SERIES_AXES)
    {
        return fail("Invalid ragged representation or axes");
    }
    let source_ids = strings(&source["sample_ids"], true)?;
    let positions = aligned_rows(&source_ids, ids, strict)?;
    let validity = if masked_ragged {
        let validity = source
            .as_object_mut()
            .expect("closed source is an object")
            .remove("value_validity")
            .ok_or("Masked ragged sources require value_validity")?;
        canonicalize_missing_ragged_values(&mut source["array"], &validity)?;
        Some(validity)
    } else {
        None
    };
    let shape = array(&source["array"])?;
    if shape.len() != 2
        || shape[1] == 0
        || source["array"]["dtype"] == "object"
        || source["array"]["dtype"].as_str().unwrap().starts_with("<U")
    {
        return fail("Ragged packed values require numeric matrix channels");
    }
    round_storage(&mut source["array"])?;
    if array(&source["offsets"])? != vec![source_ids.len() + 1]
        || source["offsets"]["dtype"] != "int64"
    {
        return fail("Ragged offsets must be an int64 sample boundary vector");
    }
    let offsets: Vec<usize> = source["offsets"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| "Invalid ragged offset".to_owned())
        })
        .collect::<Result<_, _>>()?;
    check_offsets(&offsets, shape[0])?;
    if array(&source["presence_mask"])? != vec![source_ids.len()]
        || source["presence_mask"]["dtype"] != "bool"
    {
        return fail("Invalid ragged presence mask");
    }
    let presence = source["presence_mask"]["values"].as_array().unwrap();
    ragged_channels(
        &offsets,
        presence,
        shape[1],
        &source["channel_names"],
        &source["time_unit"],
        &[],
    )?;
    let times = if source["time_coordinates"].is_null() {
        None
    } else {
        if array(&source["time_coordinates"])? != vec![shape[0]]
            || source["time_coordinates"]["dtype"] == "object"
            || source["time_coordinates"]["dtype"] == "bool"
            || source["time_coordinates"]["dtype"]
                .as_str()
                .unwrap()
                .starts_with("<U")
        {
            return fail("Ragged time coordinates must match packed length");
        }
        round_storage(&mut source["time_coordinates"])?;
        let times: Vec<f64> = source["time_coordinates"]["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| {
                value
                    .as_f64()
                    .ok_or_else(|| "Numeric ragged times required".to_owned())
            })
            .collect::<Result<_, _>>()?;
        check_times(&offsets, &times)?;
        Some(
            source["time_coordinates"]["values"]
                .as_array()
                .unwrap()
                .clone(),
        )
    };
    let rows = source["array"]["values"].as_array().unwrap();
    let mask = source["presence_mask"]["values"].as_array().unwrap();
    let mut packed = Vec::new();
    let mut aligned_offsets = vec![0usize];
    let mut aligned_times = Vec::new();
    let mut aligned_validity = Vec::new();
    let mut present = Vec::new();
    for position in positions {
        if let Some(index) = position {
            packed.extend_from_slice(&rows[offsets[index]..offsets[index + 1]]);
            if let Some(times) = &times {
                aligned_times.extend_from_slice(&times[offsets[index]..offsets[index + 1]]);
            }
            if let Some(validity) = &validity {
                let points = validity["values"]
                    .as_array()
                    .expect("validated packed validity");
                aligned_validity.extend_from_slice(&points[offsets[index]..offsets[index + 1]]);
            }
            present.push(mask[index].clone());
        } else {
            present.push(json!(false));
        }
        aligned_offsets.push(packed.len());
    }
    source["array"]["shape"][0] = json!(packed.len());
    source["array"]["values"] = json!(packed);
    if let Some(mut validity) = validity {
        validity["shape"][0] = json!(packed.len());
        validity["values"] = json!(aligned_validity);
        source["value_validity"] = validity;
    }
    source["offsets"]["shape"] = json!([ids.len() + 1]);
    source["offsets"]["values"] = json!(aligned_offsets);
    if times.is_some() {
        source["time_coordinates"]["shape"] = json!([aligned_times.len()]);
        source["time_coordinates"]["values"] = json!(aligned_times);
    }
    source["sample_ids"] = json!(ids);
    source["presence_mask"] = json!({"dtype":"bool", "shape":[ids.len()], "values":present});
    Ok(())
}

fn canonicalize_missing_ragged_values(packed: &mut Value, validity: &Value) -> DatasetResult<()> {
    closed(packed, &["dtype", "shape", "values"], &[])?;
    let shape = dimensions(&packed["shape"])?;
    if shape.len() != 2 || shape[1] == 0 || validity["dtype"] != "bool" || array(validity)? != shape
    {
        return fail("Ragged value_validity must be a bool array matching packed value shape");
    }
    let dtype = packed["dtype"]
        .as_str()
        .ok_or("Ragged packed dtype required")?;
    if !(dtype.starts_with("float") || dtype.starts_with("int") || dtype.starts_with("uint")) {
        return fail("Masked ragged packed values require a numeric dtype");
    }
    let zero = if dtype.starts_with("float") {
        json!(0.0)
    } else {
        json!(0)
    };
    let rows = packed["values"]
        .as_array_mut()
        .ok_or("Rectangular packed values required")?;
    if rows.len() != shape[0] {
        return fail("Packed values differ from declared shape");
    }
    for (row, mask) in rows.iter_mut().zip(validity["values"].as_array().unwrap()) {
        let cells = row
            .as_array_mut()
            .ok_or("Rectangular packed values required")?;
        if cells.len() != shape[1] {
            return fail("Packed values differ from declared shape");
        }
        for (cell, observed) in cells.iter_mut().zip(mask.as_array().unwrap()) {
            if observed == false {
                if !cell.is_null() && !cell.as_f64().is_some_and(f64::is_finite) {
                    return fail(
                        "Missing ragged values require null or a finite numeric placeholder",
                    );
                }
                *cell = zero.clone();
            }
        }
    }
    Ok(())
}

fn normalize_masked_targets(
    values: &mut Value,
    mask: &Value,
    shape: &[usize],
    dtype: &str,
    storage: Option<crate::materialize::NumericStorage>,
) -> DatasetResult<()> {
    if shape.is_empty() {
        if mask == &json!(false) {
            let text = dtype.starts_with("<U");
            if !values.is_null()
                && !values.is_boolean()
                && !values.as_f64().is_some_and(f64::is_finite)
                && !(values.is_string() && (text || dtype == "object"))
            {
                return fail("Masked target storage requires null or finite numeric values");
            }
            *values = missing_cell(dtype, true);
        } else {
            cell_with_storage(
                values,
                dtype,
                storage.unwrap_or(if dtype == "float32" {
                    crate::materialize::NumericStorage::Float32
                } else {
                    crate::materialize::NumericStorage::Float64
                }),
            )?;
        }
        return Ok(());
    }
    let rows = values
        .as_array_mut()
        .ok_or("Rectangular target values required")?;
    let masks = mask.as_array().ok_or("Rectangular target mask required")?;
    if rows.len() != shape[0] || masks.len() != shape[0] {
        return fail("Target shape differs from values/mask");
    }
    for (row, observed) in rows.iter_mut().zip(masks) {
        normalize_masked_targets(row, observed, &shape[1..], dtype, storage)?;
    }
    Ok(())
}

/// Validate and align a common raw dataset. No parsing, splitting or fitting.
pub fn normalize_dataset(value: &Value) -> DatasetResult<Value> {
    normalize_dataset_with_storage(value, &Default::default())
}

/// Validate and align the version 3 packed series record and its measurement masks.
pub fn normalize_masked_ragged_dataset(value: &Value) -> DatasetResult<Value> {
    normalize_dataset_record(value.clone(), &Default::default(), true)
}

fn normalize_dataset_with_storage(
    value: &Value,
    options: &crate::materialize::NumericStorageOptions,
) -> DatasetResult<Value> {
    normalize_dataset_record(value.clone(), options, false)
}

fn normalize_dataset_record(
    mut out: Value,
    options: &crate::materialize::NumericStorageOptions,
    masked_ragged: bool,
) -> DatasetResult<Value> {
    crate::source_scans::join_record(&mut out)?;
    closed(
        &out,
        &[
            "schema",
            "schema_version",
            "dataset",
            "origin_ids",
            "fold_ids",
        ],
        &["copy_of", NUMBERED, DECLARED_COLUMNS, PARENT],
    )?;
    if let Some(columns) = out.get(DECLARED_COLUMNS) {
        closed(
            columns,
            &[],
            &[
                "repetition",
                "sample_id",
                "observation_id",
                "groups",
                "independent_unit_ids",
            ],
        )?;
        for name in columns.as_object().unwrap().values() {
            if name
                .as_str()
                .is_none_or(|name| out["dataset"]["metadata"].get(name).is_none())
            {
                return Err(format!("No metadata column {name} in the dataset"));
            }
        }
    }
    if !out[PARENT].is_null() {
        closed(&out[PARENT], &["dataset", "rows"], &[])?;
    }
    match &out[NUMBERED] {
        Value::Bool(true) => {}
        Value::Null | Value::Bool(false) => _ = out.as_object_mut().unwrap().remove(NUMBERED),
        names => _ = strings(names, true)?,
    }
    let supported = if masked_ragged {
        std::slice::from_ref(&MASKED_RAGGED_DATASET_TYPE)
    } else {
        PUBLIC_RECORD_CONTENT_TYPES
    };
    let content_type = supported
        .iter()
        .find(|(schema, version)| {
            out["schema"].as_str() == Some(*schema)
                && out["schema_version"].as_u64() == Some(u64::from(*version))
        })
        .ok_or("Unsupported public dataset schema")?;
    let supports_ragged = content_type.1 >= 2;
    let raw = &mut out["dataset"];
    closed(raw, MULTIMODAL_FIELDS, MULTIMODAL_OPTIONAL)?;
    if raw["schema"] != MULTIMODAL_TYPE.0
        || raw["schema_version"] != MULTIMODAL_TYPE.1
        || raw["name"].as_str().is_none_or(|s| s.trim().is_empty())
    {
        return fail("Unsupported multimodal dataset schema/name");
    }
    let ids = strings(&raw["sample_ids"], true)?;
    let strict = strict_alignment(raw)?;
    raw["source_alignment"] = json!(if strict { "strict" } else { "left" });
    let sources = raw["sources"]
        .as_array_mut()
        .ok_or("Sources array required")?;
    if sources.is_empty() {
        return fail("Named sources required");
    }
    let mut names = BTreeSet::new();
    let mut ragged_found = false;
    for source in sources {
        if source["source_kind"] == "ragged_series" {
            if !supports_ragged {
                return fail("Ragged sources require public dataset v2");
            }
            let name = source["name"]
                .as_str()
                .filter(|name| !name.trim().is_empty())
                .ok_or("Ragged source name required")?;
            if !names.insert(name.to_owned()) {
                return fail("Duplicate source names");
            }
            normalize_ragged(source, &ids, strict, masked_ragged)?;
            ragged_found = true;
            continue;
        }
        closed(source, DENSE_SOURCE_FIELDS, &["presence_mask", "counted"])?;
        let name = source["name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or("Source name required")?;
        if !names.insert(name.to_owned()) {
            return fail("Duplicate source names");
        }
        let source_dtype = source["array"]["dtype"]
            .as_str()
            .ok_or("Source dtype required")?;
        let selected = if source_dtype.starts_with("float") || source_dtype.contains("int") {
            Some(
                crate::materialize::PrecisionRecord::select(Some(source_dtype), options.features)?
                    .dtype,
            )
        } else {
            None
        };
        let shape = source_array(&source["array"], selected)?;
        round_storage(&mut source["array"])?;
        if source["axes"].is_null() {
            return fail("Semantic axes differ from representation");
        }
        tensor_axes(source, &shape)?;
        let dtype = source["array"]["dtype"].as_str().unwrap().to_owned();
        let source_ids = strings(&source["sample_ids"], true)?;
        if shape[0] != source_ids.len() {
            return fail("Source identity alignment mismatch");
        }
        let positions = aligned_rows(&source_ids, &ids, strict)?;
        source["axis_units"]
            .as_object_mut()
            .unwrap()
            .retain(|_, unit| !unit.is_null());
        let mask = match source.get("presence_mask") {
            Some(v) => {
                if array(v)? != vec![source_ids.len()] || v["dtype"] != "bool" {
                    return fail("Invalid source presence mask");
                }
                v["values"].as_array().unwrap().clone()
            }
            None => vec![json!(true); source_ids.len()],
        };
        let rows = source["array"]["values"].as_array_mut().unwrap();

        let mut aligned = Vec::new();
        let mut present = Vec::new();
        for position in positions {
            if let Some(index) = position {
                aligned.push(rows[index].take());
                present.push(mask[index].clone());
            } else {
                aligned.push(placeholder(&shape[1..], &dtype));
                present.push(json!(false));
            }
        }
        source["array"]["shape"][0] = json!(ids.len());
        source["array"]["values"] = Value::Array(aligned);
        source["sample_ids"] = json!(ids);
        source["presence_mask"] = json!({"dtype":"bool","shape":[ids.len()],"values":present});
    }
    if masked_ragged && !ragged_found {
        return fail("Masked ragged dataset requires at least one ragged source");
    }
    if array(&raw["partitions"])? != vec![ids.len()] {
        return fail("Partition shape mismatch");
    }
    let partitions = partitions(&raw["partitions"]["values"], ids.len())?;
    if let Some((groups, _)) = crate::dataset_rows::complete_groups(raw) {
        raw["groups"] = groups;
    }
    if !raw["groups"].is_null() && array(&raw["groups"])? != vec![ids.len()] {
        return fail("Group shape mismatch");
    }
    if !raw["groups"].is_null() {
        round_storage(&mut raw["groups"])?;
    }
    if !raw["y"].is_null() {
        if supports_ragged && raw.get("target_mask").is_some_and(|mask| !mask.is_null()) {
            let shape = dimensions(&raw["y"]["shape"])?;
            if array(&raw["target_mask"])? != shape || raw["target_mask"]["dtype"] != "bool" {
                return fail("Target mask mismatch");
            }
            let dtype = raw["y"]["dtype"]
                .as_str()
                .ok_or("Target dtype required")?
                .to_owned();
            let mask = raw["target_mask"]["values"].clone();
            normalize_masked_targets(
                &mut raw["y"]["values"],
                &mask,
                &shape,
                &dtype,
                options.targets,
            )?;
        }
        let dtype = raw["y"]["dtype"].as_str().ok_or("Target dtype required")?;
        if !(dtype.starts_with("float") || dtype.contains("int")) && options.targets.is_some() {
            return fail("Numeric precision request for string targets is unsupported");
        }
        let selected = if dtype.starts_with("float") || dtype.contains("int") {
            Some(crate::materialize::PrecisionRecord::select(Some(dtype), options.targets)?.dtype)
        } else {
            None
        };
        let shape = array_with_storage(&raw["y"], selected, false)?;
        round_storage(&mut raw["y"])?;
        if raw.get("target_mask").is_none_or(Value::is_null) {
            raw["target_mask"] = json!({"dtype":"bool","shape":shape,"values":mask_true(&shape)});
        } else if array(&raw["target_mask"])? != shape || raw["target_mask"]["dtype"] != "bool" {
            return fail("Target mask mismatch");
        }
    } else if raw.get("target_mask").is_some_and(|v| !v.is_null()) {
        return fail("target_mask must be None when y is absent");
    }
    target_names(raw, ids.len())?;
    if raw.get("task_type").is_none() {
        raw["task_type"] = Value::Null;
    }
    if raw["task_type"] == "classification" && raw["y"]["dtype"] == "int64" {
        let mut labels = Vec::new();
        flatten(&raw["y"]["values"], &mut labels);
        for label in labels {
            crate::materialize::numeric::validate_label(
                label
                    .as_i64()
                    .ok_or("Classification integer label required")?,
                options
                    .targets
                    .unwrap_or(crate::materialize::NumericStorage::Float64),
            )?;
        }
    }
    if raw.get("target_mask").is_none() {
        raw["target_mask"] = Value::Null;
    }
    check_annotations(raw, ids.len())?;
    check_membership(&mut out, &ids, &partitions)?;
    Ok(out)
}

fn strict_alignment(raw: &Value) -> DatasetResult<bool> {
    match raw.get("source_alignment") {
        None => Ok(true),
        Some(value) if value == DEFAULT_ALIGNMENT => Ok(true),
        Some(value) if value == "left" => Ok(false),
        _ => fail("source_alignment must be strict or left"),
    }
}

/// A declaration has no feature cells. Return the positions to read from each buffer.
pub fn cohort_layout(value: &Value) -> DatasetResult<Value> {
    let mut raw = value.clone();
    let ids = strings(&raw["sample_ids"], true)?;
    if raw["name"]
        .as_str()
        .is_none_or(|name| name.trim().is_empty())
    {
        return fail("Dataset name must be a non-empty string");
    }
    let strict = strict_alignment(&raw)?;
    let sources = raw["sources"]
        .as_object()
        .filter(|s| !s.is_empty())
        .ok_or("At least one named source is required")?;
    let mut rows = Map::new();
    for (name, source) in sources {
        if name.trim().is_empty() {
            return fail("Source names must be non-empty strings");
        }
        let names = strings(source, true).map_err(|_|format!(
            "Source {name} contains duplicate sample IDs: say how its scans are joined, for example repetitions={{'join': 'mean'}}"
        ))?;
        if names != ids {
            rows.insert(name.clone(), json!(aligned_rows(&names, &ids, strict)?));
        }
    }
    let parts = if raw["partitions"].is_null() {
        vec!["train".to_owned(); ids.len()]
    } else {
        partitions(&raw["partitions"], ids.len())?
    };
    if !raw["groups"].is_null() {
        let groups = raw["groups"]["values"]
            .as_array()
            .filter(|g| g.len() == ids.len())
            .ok_or("groups must have one group ID per dataset sample ID")?;
        if groups
            .iter()
            .any(|g| !g.is_number() && g.as_str().is_none_or(|s| s.trim().is_empty()))
        {
            return fail("Group IDs must be non-empty strings or finite numbers");
        }
    }
    check_annotations(&raw, ids.len())?;
    if raw.get("independent_unit_ids").is_some() {
        check_units(
            &raw,
            &ids,
            &parts,
            &vec![Value::Null; ids.len()],
            &BTreeSet::new(),
        )?;
    }
    target_names(&mut raw, ids.len())?;
    let mask = &raw["target_mask"];
    let missing = &raw["missing"];
    if raw["y"].is_null() && !mask.is_null() {
        return fail("target_mask must be None when y is absent");
    }
    if !raw["y"].is_null() {
        if !mask.is_null()
            && (mask["dtype"] != "bool"
                || mask["shape"] != raw["y"]["shape"]
                || array(mask).is_err())
        {
            return fail("target_mask must have boolean dtype and exactly y.shape");
        }
        if let Some(places) = missing.as_array().filter(|m| !m.is_empty()) {
            if mask.is_null() {
                return fail(
                    "An explicit target_mask is required when y contains None or non-finite labels",
                );
            }
            let mut observed = Vec::new();
            flatten(&mask["values"], &mut observed);
            if places.iter().any(|i| {
                i.as_u64()
                    .and_then(|i| observed.get(i as usize))
                    .is_none_or(|v| v != false)
            }) {
                return fail("target_mask marks a missing or non-finite label as observed (True)");
            }
        }
    }
    Ok(json!({"rows":rows,"partitions":parts,"target_names":raw["target_names"]}))
}

/// A host reports the extremes of an array before writing any of its cells to JSON.
pub fn check_storage(
    label: &str,
    largest_integer: f64,
    infinite: usize,
    missing: bool,
) -> DatasetResult<()> {
    if label == "source" {
        crate::dataset_item::check_infinite(infinite)?;
    } else if infinite > 0 || missing {
        return Err(format!(
            "Public dataset transport requires finite {label} values"
        ));
    }
    if largest_integer > 9_007_199_254_740_991.0 {
        return Err(format!("The {label} values have integers above 2**53 - 1, which a number of 64 bits can round. Write names of classes, groups or samples as text"));
    }
    Ok(())
}

/// Construct the public envelope from row annotations. Targets are needed only to verify copies.
pub fn dataset_envelope(value: &Value) -> DatasetResult<Value> {
    let raw = &value["dataset"];
    let ids = strings(&raw["sample_ids"], true)?;
    let parts = partitions(&raw["partitions"], ids.len())?;
    let mut envelope = value.clone();
    for key in ["independent_unit_ids", "repetition_ids"] {
        if raw[key]
            .as_array()
            .is_some_and(|labels| labels.len() != ids.len())
        {
            return fail("Experimental unit label shape mismatch");
        }
    }
    let (schema, version) =
        PUBLIC_RECORD_CONTENT_TYPES[usize::from(raw["ragged"] == true || raw["masked"] == true)];
    envelope["schema"] = json!(schema);
    envelope["schema_version"] = json!(version);
    if value["origin_ids"].is_null() {
        envelope["origin_ids"] = ids
            .iter()
            .enumerate()
            .map(|(i, id)| json!(value["copy_of"][i].as_str().unwrap_or(id)))
            .collect();
    }
    if value["fold_ids"].is_null() {
        envelope["fold_ids"] = json!(vec![Value::Null; ids.len()]);
    }
    if value["copy_of"].is_null() {
        envelope.as_object_mut().unwrap().remove("copy_of");
    }
    check_membership(&mut envelope, &ids, &parts)?;
    envelope.as_object_mut().unwrap().remove("dataset");
    Ok(envelope)
}

/// Describe a dense or packed tensor. A replay schema leaves sample count unbound.
pub fn tensor_descriptor(source: &Value, schema: bool) -> DatasetResult<Value> {
    let repr = source["representation_id"]
        .as_str()
        .ok_or("Representation required")?;
    let (names, type_id, modality) = axes(repr)?;
    let mut shape = source["array"]["shape"]
        .as_array()
        .filter(|s| s.len() == names.len())
        .ok_or("Source rank mismatch")?
        .clone();
    if schema {
        shape[0] = Value::Null;
    }
    let dtype = &source["array"]["dtype"];
    let ragged = source.get("time_coordinates").is_some();
    let native_axes:Vec<_>=names.iter().enumerate().map(|(i,axis)|json!({
        "name":axis,"kind":match *axis {"column"|"field"|"variable"=>"feature","band" if repr=="cube_hwb"=>"wavelength","band"=>"channel",s=>s},
        "unit":source["axis_units"][*axis],"size":shape[i],"variable":ragged && i==1
    })).collect();
    let mut descriptor = json!({"source_id":source["name"],"representation_id":repr,"type_id":type_id,"modality":modality,
        "axes":names,"shape":shape,"dtype":dtype,"feature_names":source["feature_names"],"axis_units":source["axis_units"],
        "axis_coordinates":source["axis_coordinates"],"native_representation":{
            "id":repr,"type_id":type_id,"rank":names.len(),"axes":native_axes,"container":if ragged{"ragged_array"}else{"ndarray"},
            "dtype":if dtype=="object"||dtype.as_str().is_some_and(|s|s.starts_with("<U")||s.starts_with("|S")){&Value::Null}else{dtype},
            "sparse":false,"ragged":ragged}});
    if repr == "text_raw" {
        let native = &mut descriptor["native_representation"];
        native["container"] = json!("list");
        native["dtype"] = json!("string");
        native["ragged"] = json!(true);
    }
    if ragged {
        descriptor["time_coordinates"] = source["time_coordinates"].as_str().map_or(
            Value::Null,
            |dtype| json!({"dtype":dtype,"ordering":"strictly_increasing_per_sample"}),
        );
    }
    Ok(descriptor)
}

pub(crate) fn default_targets(width: usize) -> Vec<String> {
    match width {
        1 => vec!["y".into()],
        _ => (0..width).map(|i| format!("y{i}")).collect(),
    }
}

/// Whether the targets of a raw or normalized table have only their positions for names.
pub fn unnamed_targets(raw: &Value) -> bool {
    raw[UNNAMED_TARGETS] == true || (raw["target_names"].is_null() && !raw["y"].is_null())
}

fn target_names(raw: &mut Value, size: usize) -> DatasetResult<()> {
    if !raw["task_type"].is_null()
        && raw["task_type"] != "regression"
        && raw["task_type"] != "classification"
    {
        return fail("Unsupported task_type");
    }
    if raw["target_names"].is_null() {
        let width = raw["y"]["shape"][1].as_u64().unwrap_or(1) as usize;
        if unnamed_targets(raw) {
            raw[UNNAMED_TARGETS] = json!(true);
        }
        raw["target_names"] = json!(default_targets(if raw["y"].is_null() { 0 } else { width }));
    }
    let targets =
        strings(&raw["target_names"], true).map_err(|why| format!("target_names: {why}"))?;
    if !raw["y"].is_null() {
        let shape = dimensions(&raw["y"]["shape"])?;
        if shape[0] != size || shape.len() > 2 || (shape.len() == 2 && shape[1] == 0) {
            return fail(
                "Target shape mismatch: y needs one row per sample and at least one target",
            );
        }
        if targets.len() != *shape.get(1).unwrap_or(&1) {
            return fail("target_names mismatch");
        }
    }

    Ok(())
}

fn check_labels(value: &Value, label: &str, size: usize) -> DatasetResult<()> {
    let names = strings(value, false).map_err(|why| format!("{label}: {why}"))?;
    if names.len() != size || names.iter().any(|id| id.contains('\0')) {
        return Err(format!("{label} shape mismatch"));
    }
    Ok(())
}

fn check_annotations(raw: &Value, size: usize) -> DatasetResult<()> {
    if raw.get("repetition_ids").is_some() && raw.get("independent_unit_ids").is_none() {
        return fail("repetition_ids require independent_unit_ids");
    }
    for labels in ["independent_unit_ids", "repetition_ids"] {
        if let Some(v) = raw.get(labels) {
            check_labels(v, labels, size)?;
        }
    }
    if let Some(metadata) = raw.get("metadata") {
        validate_metadata(metadata, size)?;
    }

    Ok(())
}

fn partitions(values: &Value, size: usize) -> DatasetResult<Vec<String>> {
    let partitions = strings(values, false)?;
    if partitions
        .iter()
        .any(|p| !["train", "test", "val", "predict"].contains(&p.as_str()))
    {
        return fail("Invalid partition");
    }

    if partitions.len() != size {
        return fail("Partition shape mismatch");
    }
    Ok(partitions)
}

fn check_membership(out: &mut Value, ids: &[String], partitions: &[String]) -> DatasetResult<()> {
    let origins = strings(&out["origin_ids"], false)?;
    let folds = out["fold_ids"]
        .as_array()
        .ok_or("fold_ids array required")?;
    if origins.len() != ids.len()
        || folds.len() != ids.len()
        || folds
            .iter()
            .any(|f| !f.is_null() && f.as_str().is_none_or(|s| s.trim().is_empty()))
    {
        return fail("Origin/fold alignment mismatch");
    }
    let copies = check_copies(out, ids, &origins, partitions)?;
    let mut membership = BTreeMap::new();
    for i in 0..ids.len() {
        if partitions[i] != "train" && !folds[i].is_null() {
            return fail("Only training samples can declare folds");
        }
        let state = (side(&partitions[i]), folds[i].clone());
        if membership
            .insert(origins[i].clone(), state.clone())
            .is_some_and(|old| old != state)
        {
            return fail("An origin cannot cross partitions or folds");
        }
    }
    check_units(&out["dataset"], ids, partitions, folds, &copies)?;
    if copies.is_empty() {
        out.as_object_mut().unwrap().remove("copy_of");
    }

    Ok(())
}

// The run decides what the validation rows are. It refuses a training part without the
// other rows of an origin, so an origin can have rows in both here.
fn side(partition: &str) -> &str {
    match partition {
        "val" => "train",
        other => other,
    }
}

fn check_units(
    raw: &Value,
    ids: &[String],
    partitions: &[String],
    folds: &[Value],
    copies: &BTreeSet<String>,
) -> DatasetResult<()> {
    for label in ["groups", "independent_unit_ids"] {
        let values = if label == "groups" {
            raw[label]["values"].as_array()
        } else {
            raw[label].as_array()
        };
        if let Some(values) = values {
            let mut units = BTreeMap::new();
            for (i, unit) in values.iter().enumerate() {
                // A group can also have rows outside the training data.
                if label == "groups" && partitions[i] != "train" {
                    continue;
                }
                let state = (side(&partitions[i]), folds[i].clone());
                if units
                    .insert(unit.to_string(), state.clone())
                    .is_some_and(|old| old != state)
                {
                    if label == "independent_unit_ids" {
                        return Err(format!(
                            "An independent unit cannot cross partitions or folds: '{}'",
                            unit.as_str().unwrap()
                        ));
                    }
                    return fail("A group/independent unit cannot cross partitions or folds");
                }
            }
        }
    }
    if let Some(units) = raw["independent_unit_ids"].as_array() {
        let repetitions = raw["repetition_ids"].as_array();
        let mut seen = BTreeSet::new();
        for (i, unit) in units.iter().enumerate() {
            if copies.contains(&ids[i]) {
                continue;
            }
            let rep = repetitions.map(|r| r[i].clone()).unwrap_or(Value::Null);
            if !seen.insert((unit.to_string(), rep.to_string())) {
                return fail("Repeated units need distinct repetition_ids");
            }
        }
    }
    Ok(())
}

/// The rows of a normalized record that are copies, each with the row that it copies.
pub fn copied_rows(normalized: &Value) -> BTreeMap<&str, &str> {
    let rows = normalized["copy_of"].as_array().into_iter().flatten();
    let ids = normalized["dataset"]["sample_ids"].as_array();
    let rows = ids.into_iter().flatten().zip(rows);
    rows.filter_map(|(id, row)| Some((id.as_str()?, row.as_str()?)))
        .collect()
}
/// A copy trains with the row that it copies and has its target. It is never validated or tested.
fn check_copies(
    out: &Value,
    ids: &[String],
    origins: &[String],
    partitions: &[String],
) -> DatasetResult<BTreeSet<String>> {
    let Some(rows) = out.get("copy_of") else {
        return Ok(BTreeSet::new());
    };
    let rows = rows.as_array().filter(|rows| rows.len() == ids.len());
    let rows = rows.ok_or("copy_of needs one sample ID or null for each sample")?;
    let places = ids.iter().map(String::as_str).zip(0..);
    let places = places.collect::<BTreeMap<_, usize>>();
    let raw = &out["dataset"];
    let mut copies = BTreeSet::new();
    for (i, row) in rows.iter().enumerate().filter(|(_, row)| !row.is_null()) {
        let id = &ids[i];
        let copied = row.as_str().ok_or("copy_of needs sample IDs or null")?;
        let place = places.get(copied).copied();
        let place = place.ok_or_else(|| {
            format!("`{id}` is a copy of `{copied}`, which is not a sample of the dataset: a copy can only train a model with a measured row")
        })?;
        if !rows[place].is_null() {
            return Err(format!("`{id}` is a copy of `{copied}`, which is a copy too: a copy can only train a model with the row that was measured"));
        }
        if let Some(row) = [i, place]
            .into_iter()
            .find(|row| partitions[*row] != "train")
        {
            return Err(format!(
                "`{id}` is a copy of `{copied}`, and a copy can only train a model: `{}` is in the partition `{}`",
                ids[row], partitions[row]
            ));
        }
        if origins[i] != origins[place] {
            return Err(format!(
                "`{id}` is a copy of `{copied}` and has another origin"
            ));
        }
        if out["fold_ids"][i] != out["fold_ids"][place] {
            return Err(format!(
                "`{id}` is a copy of `{copied}` and has another fold: write the fold of the row"
            ));
        }
        for field in ["y", "target_mask"] {
            let values = &raw[field]["values"];
            if values.is_array() && values[i] != values[place] {
                return Err(format!(
                    "`{id}` is a copy of `{copied}` and has another target"
                ));
            }
        }
        copies.insert(id.clone());
    }
    Ok(copies)
}
/// Whether an origin spans several values of `group_id`, which carries the
/// groups or units. Such an origin still forbids separating its samples, so
/// projections pass it on as `io.origin_id`, which DAG-ML joins with the group.
pub fn group_hides_origins(normalized: &Value) -> bool {
    let raw = &normalized["dataset"];
    let groups = raw["groups"]["values"]
        .as_array()
        .or(raw["independent_unit_ids"].as_array());
    let (Some(groups), Some(origins)) = (groups, normalized["origin_ids"].as_array()) else {
        return false;
    };
    let mut first = BTreeMap::new();
    origins
        .iter()
        .zip(groups)
        .any(|(origin, group)| *first.entry(origin.as_str()).or_insert(group) != group)
}
/// The samples of a normalized dataset object without a value for one of its targets.
pub fn samples_without_target(raw: &Value) -> Vec<&str> {
    let masks = raw["target_mask"]["values"]
        .as_array()
        .into_iter()
        .flatten();
    let samples = raw["sample_ids"].as_array().into_iter().flatten();
    let hidden = samples.zip(masks).filter(|(_, mask)| !complete_mask(mask));
    hidden.filter_map(|(id, _)| id.as_str()).collect()
}
fn complete_mask(value: &Value) -> bool {
    value.as_bool().unwrap_or_else(|| {
        value
            .as_array()
            .is_some_and(|rows| rows.iter().all(complete_mask))
    })
}
/// Write the groups of the metadata `columns` in a record. With several columns, a group is a
/// combination of their values. Groups that the record already has must be the same ones.
///
/// The rows without a value follow the rule of [`block_labels`], which gives a text for the user.
pub fn declare_groups(record: &mut Value, columns: &[String]) -> DatasetResult<Vec<String>> {
    let data = &mut record["dataset"];
    let names = data["sample_ids"].as_array().cloned().unwrap_or_default();
    let parts = data["partitions"]["values"].as_array();
    let part = |row: usize| parts.and_then(|parts| parts.get(row)?.as_str());
    let parts = (0..names.len()).map(|row| part(row).unwrap_or("all"));
    let parts = parts.collect::<Vec<_>>();
    let mut labels = vec![Vec::new(); names.len()];
    let mut warnings = Vec::new();
    for column in columns {
        let values = data["metadata"][column].as_array();
        let values = values.filter(|values| values.len() == names.len());
        let values = values.ok_or_else(|| {
            let known = data["metadata"].as_object().into_iter().flatten();
            let known = known.map(|(name, _)| format!("`{name}`"));
            let known = known.collect::<Vec<_>>().join(", ");
            format!("the metadata of the dataset has no column `{column}`; it has: {known}")
        })?;
        let texts = values.iter().map(|value| {
            let text = metadata_text(value).filter(|text| !text.trim().is_empty());
            json!(text)
        });
        let (own, warning) = block_labels(&texts.collect::<Vec<_>>(), column, &parts, None);
        for (label, own) in labels.iter_mut().zip(own) {
            label.push(own);
        }
        warnings.extend(warning);
    }
    let labels = labels.into_iter().map(|mut label| match label.len() {
        1 => label.remove(0),
        _ => json!(label).to_string(),
    });
    let labels = labels.collect::<Vec<_>>();
    if let Some(declared) = data["groups"]["values"].as_array() {
        let declared = declared.iter().map(Value::to_string).collect::<Vec<_>>();
        let pairs = declared.iter().zip(&labels).collect::<BTreeSet<_>>();
        let known = declared.iter().collect::<BTreeSet<_>>().len();
        let named = labels.iter().collect::<BTreeSet<_>>().len();
        if known != pairs.len() || named != pairs.len() {
            return fail(
                "the dataset has other groups than those of these columns; keep one of them",
            );
        }
        return Ok(warnings);
    }
    let width = labels.iter().map(|label| label.chars().count()).max();
    data["groups"] = json!({
        "dtype": format!("<U{}", width.unwrap_or_default()),
        "shape": [labels.len()],
        "values": labels,
    });
    Ok(warnings)
}
fn mask_true(shape: &[usize]) -> Value {
    if shape.is_empty() {
        json!(DEFAULT_PRESENT)
    } else {
        Value::Array((0..shape[0]).map(|_| mask_true(&shape[1..])).collect())
    }
}

/// Project U07 raw sources and exact cohort-independent encoder contracts.
pub fn u07_sources(value: &Value) -> DatasetResult<Value> {
    u07_blocks(&normalize_dataset(value)?["dataset"])
}

fn u07_blocks(raw: &Value) -> DatasetResult<Value> {
    let sources = raw["sources"].as_array().unwrap();
    let order = ["nir", "image", "series", "metadata"];
    let reprs = ["signal_1d", "rgb_image", "series_mv", "tabular_mixed"];
    if sources.len() != 4
        || raw["source_alignment"] != "strict"
        || sources
            .iter()
            .any(|source| source["source_kind"] == "ragged_series")
    {
        return fail("U07 requires four ordered strictly aligned sources");
    }
    let mut schemas = serde_json::Map::new();
    let mut blocks = serde_json::Map::new();
    for (i, source) in sources.iter().enumerate() {
        if source["name"] != order[i]
            || source["representation_id"] != reprs[i]
            || source["presence_mask"]["values"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v != true)
        {
            return fail("U07 source name, representation or missing input mismatch");
        }
        let shape = dimensions(&source["array"]["shape"])?;
        let dtype = source["array"]["dtype"].as_str().unwrap();
        if i < 3 && !["float32", "float64"].contains(&dtype) {
            return fail("U07 tensors need float32/float64");
        }
        if i == 3
            && (shape[1..] != [2]
                || source["feature_names"]
                    .as_array()
                    .is_none_or(|n| n.len() != 2))
        {
            return fail("U07 metadata needs named numeric and category columns");
        }
        let descriptor = tensor_descriptor(source, true)?;
        let schema = canonical_source_schema(
            &json!({"representation_id":reprs[i],"input_shape":shape[1..],"dtype":dtype,"identity":serde_json::to_string(&descriptor).map_err(|e| e.to_string())?}),
        )?;
        let mut entry = json!({"sample_ids":raw["sample_ids"],"descriptor":schema,"shape":shape});
        if i == 3 {
            for row in source["array"]["values"].as_array().unwrap() {
                if metadata_number(&row[0]).is_err() || !row[1].is_string() {
                    return fail("U07 metadata requires finite numeric and string category cells");
                }
            }
            entry["rows"] = source["array"]["values"].clone();
        } else {
            let mut data = Vec::new();
            flatten(&source["array"]["values"], &mut data);
            entry["data"] = json!(data);
        }
        schemas.insert(order[i].to_owned(), schema);
        blocks.insert(order[i].to_owned(), entry);
    }
    Ok(json!({"sample_ids":raw["sample_ids"],"source_schemas":schemas,"sources":blocks}))
}
fn flatten(value: &Value, out: &mut Vec<Value>) {
    if let Some(rows) = value.as_array() {
        for row in rows {
            flatten(row, out);
        }
    } else {
        out.push(value.clone());
    }
}

// Stream the identity tags over borrowed values. Only explicit tree callers
// need a second JSON tree, which can be much larger than the input spectra.
struct Tagged<'a>(&'a Value);
struct TaggedArray<'a>(&'a [Value]);

impl Serialize for TaggedArray<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(Tagged))
    }
}

impl Serialize for Tagged<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Value::Null => ["null"].serialize(serializer),
            Value::Bool(value) => ("bool", value).serialize(serializer),
            Value::String(value) => ("string", value).serialize(serializer),
            Value::Number(value) => {
                let number = value
                    .as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| serde::ser::Error::custom("Content numbers must be finite"))?;
                let bits = if number == 0.0 { 0 } else { number.to_bits() };
                ("number", format_args!("{bits:016x}")).serialize(serializer)
            }
            Value::Array(values) => ("array", TaggedArray(values)).serialize(serializer),
            Value::Object(values) => {
                let mut fields: Vec<_> = values.iter().map(|(k, v)| (k, Tagged(v))).collect();
                fields.sort_unstable_by_key(|(key, _)| *key);
                ("object", fields).serialize(serializer)
            }
        }
    }
}

/// Owner raw-content contract: tagged JSON tree with binary64 numeric tokens.
pub fn canonical_content_tree(value: &Value) -> DatasetResult<Value> {
    serde_json::to_value(Tagged(value)).map_err(|error| error.to_string())
}

pub fn canonical_content_bytes(value: &Value) -> DatasetResult<Vec<u8>> {
    serde_json::to_vec(&Tagged(value)).map_err(|error| error.to_string())
}

pub fn metadata_number(value: &Value) -> DatasetResult<f64> {
    let number = if let Some(text) = value.as_str() {
        let text = text.trim_matches(|c: char| {
            matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{000b}' | '\u{000c}')
        });
        static DECIMAL: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        if !DECIMAL
            .get_or_init(|| {
                regex::Regex::new(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
                    .expect("constant decimal grammar")
            })
            .is_match(text)
        {
            return fail("Metadata numeric column requires finite decimal numbers");
        }
        crate::materialize::NumericStorage::Float64.decimal(text)?
    } else {
        crate::materialize::numeric::exact_json_number_f64(value).map_err(|why| {
            format!("Metadata numeric column requires finite decimal numbers: {why}")
        })?
    };
    if !number.is_finite() {
        return fail("Metadata numeric column requires finite decimal numbers");
    }
    Ok(number)
}

pub fn dataset_content_bytes(value: &Value) -> DatasetResult<Vec<u8>> {
    dataset_content_bytes_normalized(normalize_dataset(value)?)
}

fn dataset_content_bytes_normalized(normalized: Value) -> DatasetResult<Vec<u8>> {
    canonical_content_bytes(&logical_content(normalized)?)
}
pub fn dataset_content_record(value: &Value) -> DatasetResult<Value> {
    logical_content(normalize_dataset(value)?)
}
fn logical_content(mut normalized: Value) -> DatasetResult<Value> {
    normalized
        .as_object_mut()
        .unwrap()
        .retain(|key, _| !matches!(key.as_str(), NUMBERED | DECLARED_COLUMNS | PARENT));
    let raw = &mut normalized["dataset"];
    raw.as_object_mut().unwrap().remove(UNNAMED_TARGETS);
    raw.as_object_mut().unwrap().remove("counted_targets");
    let u07 = raw["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|source| source["name"].as_str().unwrap())
        .collect::<Vec<_>>()
        == vec!["nir", "image", "series", "metadata"];
    for source in raw["sources"].as_array_mut().unwrap() {
        source.as_object_mut().unwrap().remove("counted");
        if source["representation_id"] == "tabular_mixed" {
            source["array"]["dtype"] = json!("object");
            if u07 {
                let present = source["presence_mask"]["values"].clone();
                let rows = source["array"]["values"].as_array_mut().unwrap();
                for (at, row) in rows.iter_mut().enumerate() {
                    // The empty cells of a sample without the table are no numbers.
                    if present[at] != false {
                        row[0] = json!(metadata_number(&row[0])?);
                    }
                }
            }
        }
    }
    for field in ["partitions", "groups", "y"] {
        let mut cells = Vec::new();
        flatten(&raw[field]["values"], &mut cells);
        if (raw[field]["dtype"] == "object" && cells.iter().all(Value::is_string))
            || raw[field]["dtype"]
                .as_str()
                .is_some_and(|dtype| dtype.starts_with("<U"))
        {
            raw[field]["dtype"] = json!("string");
        }
    }
    Ok(normalized)
}

/// Content identities for a fit, including the target and row annotations separately.
pub fn dataset_identity_facts(value: &Value) -> DatasetResult<Value> {
    use sha2::{Digest, Sha256};
    let record = dataset_content_record(value)?;
    let raw = &record["dataset"];
    let target = json!({"namespace":"nirs4all.io.target-content.v1","sample_ids":raw["sample_ids"],"target_names":raw["target_names"],
        "task_type":raw["task_type"],"y":raw["y"],"target_mask":raw["target_mask"]});
    let mut manifest = json!({"namespace":"nirs4all.io.sample-manifest.v1","origin_ids":record["origin_ids"],"fold_ids":record["fold_ids"]});
    for field in [
        "sample_ids",
        "groups",
        "partitions",
        "independent_unit_ids",
        "repetition_ids",
    ] {
        manifest[field] = raw[field].clone();
    }
    if let Some(columns) = raw.get("metadata") {
        manifest["metadata"] = columns.clone();
    }
    let sources = raw["sources"].as_array().unwrap();
    let width: Option<u64> = sources
        .iter()
        .map(|s| {
            let shape = s["array"]["shape"].as_array()?;
            if s["source_kind"] == "ragged_series" || shape.len() != 2 {
                None
            } else {
                shape[1].as_u64()
            }
        })
        .sum();
    let mut counts = BTreeMap::new();
    for part in raw["partitions"]["values"].as_array().unwrap() {
        *counts.entry(part.as_str().unwrap()).or_insert(0usize) += 1;
    }
    let digest = |data: &Value| {
        canonical_content_bytes(data).map(|bytes| format!("{:x}", Sha256::digest(bytes)))
    };
    Ok(
        json!({"dataset_fingerprint":digest(&record)?,"content_profile":CONTENT_IDENTITY_PROFILES[1],
        "target_fingerprint":digest(&target)?,"sample_manifest_fingerprint":digest(&manifest)?,
        "n_samples":raw["sample_ids"].as_array().unwrap().len(),"n_features":width,"task_type":raw["task_type"],
        "target_names":raw["target_names"],"source_ids":sources.iter().map(|s|&s["name"]).collect::<Vec<_>>(),"partition_counts":counts}),
    )
}

pub fn canonical_source_schema(schema: &Value) -> DatasetResult<Value> {
    let mut value = schema.clone();
    let mut descriptor: Value = serde_json::from_str(
        value["identity"]
            .as_str()
            .ok_or("Invalid source schema identity")?,
    )
    .map_err(|error| error.to_string())?;
    descriptor
        .as_object_mut()
        .and_then(|object| object.get_mut("axis_units"))
        .and_then(Value::as_object_mut)
        .ok_or("Source axis units required")?
        .retain(|_, value| !value.is_null());
    if value["representation_id"] == "tabular_mixed" {
        value["dtype"] = json!("object");
        descriptor["dtype"] = json!("object");
    }
    value["identity"] = json!(crate::canonical_json::canonical_json_compact(&descriptor)
        .map_err(|error| error.to_string())?);
    Ok(value)
}

pub fn compatible_source_schemas(current: &Value, saved: &Value) -> DatasetResult<Value> {
    let current = current
        .as_object()
        .ok_or("Source schemas object required")?;
    let saved_map = saved.as_object().ok_or("Source schemas object required")?;
    if current.len() != saved_map.len() {
        return fail("Source schema names differ");
    }
    for (name, schema) in current {
        let other = saved_map.get(name).ok_or("Source schema names differ")?;
        let mut a = canonical_source_schema(schema)?;
        let mut b = canonical_source_schema(other)?;
        for value in [&mut a, &mut b] {
            value["identity"] = serde_json::from_str(value["identity"].as_str().unwrap())
                .map_err(|error| error.to_string())?;
        }
        if canonical_content_bytes(&a)? != canonical_content_bytes(&b)? {
            return fail(&format!(
                "Source {name} schema differs (shape, dtype, axes, units, coordinates or columns)"
            ));
        }
    }
    Ok(saved.clone())
}

fn runtime_group_ids(raw: &Value) -> DatasetResult<Option<Vec<String>>> {
    if raw["groups"].is_null() {
        return Ok(None);
    }
    strings(&raw["groups"]["values"], false)
        .map(Some)
        .map_err(|_| "Multimodal replay group IDs must be nonempty strings".into())
}

/// Target-free raw cohort and identity records, independent of a trained graph.
/// DAG owns validation/fingerprints of the emitted coordinator relations.
/// This replay profile requires declared group IDs to be nonempty strings,
/// matching native identity contracts without host-specific numeric formatting.
/// Generic IO datasets may still contain numeric group labels.
pub fn multimodal_runtime_input(value: &Value) -> DatasetResult<Value> {
    use sha2::{Digest, Sha256};
    let normalized = normalize_dataset(value)?;
    let raw = &normalized["dataset"];
    if !raw["y"].is_null()
        || raw["partitions"]["values"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p != "predict")
    {
        return fail("Raw replay requires a target-free prediction cohort");
    }
    if raw
        .get("target_names")
        .and_then(Value::as_array)
        .is_some_and(|names| !names.is_empty() && names != &vec![json!("y")])
    {
        return fail("U07 replay requires absent target names or ['y']");
    }
    let group_ids = runtime_group_ids(raw)?;
    let mut output = u07_blocks(raw)?;
    let records: Vec<Value> = raw["sample_ids"].as_array().unwrap().iter().enumerate().map(|(i, id)| {
        let mut metadata: serde_json::Map<String, Value> = metadata_row(raw, i).collect();
        metadata.insert("input_origin_id".into(), normalized["origin_ids"][i].clone());
        for key in ["independent_unit_ids", "repetition_ids"] {
            if let Some(values) = raw.get(key).and_then(Value::as_array) {
                metadata.insert(if key == "independent_unit_ids" { "independent_unit_id" } else { "repetition_id" }.into(), values[i].clone());
            }
        }
        json!({"unit_level":"observation", "unit_id":null, "observation_id":id,"sample_id":id,
            "source_id":null,"rep_id":raw.get("repetition_ids").and_then(Value::as_array).map(|v|v[i].clone()),
            "target_id":"y","group_id":group_ids.as_ref().map(|values|values[i].clone()),
            "origin_sample_id":null,"derived_unit_id":null,"component_observation_ids":[],
            "sample_influence_weight":null,"quality_flag":null,"is_augmented":false,"metadata":metadata})
    }).collect();
    output["source_ids"] = json!(["src0", "src1", "src2", "src3"]);
    output["coordinator_relations"] = json!({"records":records});
    output["data_content_fingerprint"] = json!(format!(
        "{:x}",
        Sha256::digest(dataset_content_bytes_normalized(normalized)?)
    ));
    Ok(output)
}

/// The schema and materialization steps for a coordinator that consumes the replay blocks.
pub fn replay_plan(request: &Value) -> DatasetResult<Value> {
    let name = request["name"].as_str().ok_or("Dataset name required")?;
    let ids = request["sample_ids"]
        .as_array()
        .ok_or("Sample IDs required")?;
    let sources = request["descriptors"]
        .as_array()
        .ok_or("Source descriptors required")?;
    let keys = request["source_ids"]
        .as_array()
        .filter(|keys| keys.len() == sources.len())
        .ok_or("Source ID mismatch")?;
    let mut inputs = Vec::new();
    let mut steps = Vec::new();
    let mut declarations = Vec::new();
    for (key, source) in keys.iter().zip(sources) {
        let key = key.as_str().ok_or("Source ID required")?;
        let output = format!("src:{key}");
        declarations.push(json!({
            "id":key,"name":source["source_id"],"type_id":source["type_id"],"modality":source["modality"],
            "native_representation":source["native_representation"],"sample_key":"sample_id",
            "granularity":"per_sample","schema":{},"tags":{}
        }));
        steps.push(json!({
            "kind":"materialize","source_id":key,"adapter_id":null,"input_representation":null,
            "output_representation":source["representation_id"],"fit_scope":"stateless",
            "requires_user_choice":false,"metadata":{"output":output}
        }));
        inputs.push(output);
    }
    steps.push(json!({
        "kind":"join","source_id":null,"adapter_id":null,"input_representation":null,
        "output_representation":"feature_block_set","fit_scope":"stateless","requires_user_choice":false,
        "metadata":{"inputs":inputs,"output":"port:X"}
    }));
    let target = json!({
        "id":"target_numeric_matrix","type_id":"target","rank":2,
        "axes":[{"name":"sample","kind":"sample","unit":null,"size":ids.len(),"variable":false},
                {"name":"target","kind":"target","unit":null,"size":1,"variable":false}],
        "container":"array","dtype":"float64","sparse":false,"ragged":false
    });
    Ok(json!({
        "schema":{"dataset_id":format!("nirs4all.{name}"),"sample_ids":ids,"sources":declarations,"targets":{"y":target},"metadata":{}},
        "plan":{"id":format!("plan.{name}"),"steps":steps,"output_representation":"feature_block_set","issues":[]}
    }))
}

/// Cohort-independent raw input contract for fitted predictor compatibility.
pub fn public_source_schema(value: &Value, source_id: &str) -> DatasetResult<Value> {
    let normalized = normalize_dataset(value)?;
    public_source_schema_normalized(&normalized, source_id)
}
fn public_source_schema_normalized(normalized: &Value, source_id: &str) -> DatasetResult<Value> {
    let source = normalized["dataset"]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == source_id)
        .ok_or("Unknown selected source")?;
    if source["source_kind"] == "ragged_series" {
        return Ok(
            json!({"name":source_id, "source_kind":"ragged_series", "representation_id":source["representation_id"],
            "axes":source["axes"], "shape":[null,null,source["array"]["shape"][1]], "dtype":source["array"]["dtype"],
            "channel_names":source["channel_names"], "time_unit":source["time_unit"], "time_dtype":source["time_coordinates"]["dtype"]}),
        );
    }
    let mut shape = source["array"]["shape"].clone();
    shape[0] = Value::Null;
    // An omitted unit and an explicit null both mean unknown. Meaningful units
    // (nm, cm-1, ...) remain part of the compatibility contract.
    let units: serde_json::Map<String, Value> = source["axis_units"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, unit)| !unit.is_null())
        .map(|(axis, unit)| (axis.clone(), unit.clone()))
        .collect();
    Ok(
        json!({"name":source_id,"representation_id":source["representation_id"],"axes":source["axes"],"shape":shape,"dtype":source["array"]["dtype"],"feature_names":source["feature_names"],"axis_units":units,"axis_coordinates":source["axis_coordinates"]}),
    )
}

/// Adapt an explicitly selected matrix to the exact F64 execution IR.
/// Historical one-target regression projection; wider matrix targets use the
/// explicit matrix API so an existing caller never silently changes task type.
pub fn dense_dataset_package(
    value: &Value,
    source_id: &str,
) -> DatasetResult<crate::materialize::DatasetPackage> {
    let normalized = normalize_dataset(value)?;
    let raw = &normalized["dataset"];
    if raw["task_type"] == "classification"
        || (!raw["y"].is_null() && dimensions(&raw["y"]["shape"])?.len() != 1)
    {
        return fail("Dense regression requires one numeric target");
    }
    matrix_dataset_package(value, source_id)
}

/// Complete matrix-source projection with ordered numeric target columns.
/// Numeric storage is selected by the owner; classification remains exact in
/// the selected transport and retains the public portable integer cap.
pub fn matrix_dataset_package(
    value: &Value,
    source_id: &str,
) -> DatasetResult<crate::materialize::DatasetPackage> {
    matrix_dataset_package_with_storage(value, source_id, &Default::default())
}

pub fn matrix_dataset_package_with_storage(
    value: &Value,
    source_id: &str,
    options: &crate::materialize::NumericStorageOptions,
) -> DatasetResult<crate::materialize::DatasetPackage> {
    matrix_dataset_package_impl(value, source_id, false, true, options)
}

pub fn dense_dataset_package_with_storage(
    value: &Value,
    source_id: &str,
    options: &crate::materialize::NumericStorageOptions,
) -> DatasetResult<crate::materialize::DatasetPackage> {
    let normalized = normalize_dataset_with_storage(value, options)?;
    let raw = &normalized["dataset"];
    if raw["task_type"] == "classification"
        || (!raw["y"].is_null() && dimensions(&raw["y"]["shape"])?.len() != 1)
    {
        return fail("Dense regression requires one numeric target");
    }
    matrix_dataset_package_with_storage(value, source_id, options)
}

/// Explicit masked projection. Consumers must bind the returned observation
/// mask to native fit/refit/scoring; zero storage at false cells is not truth.
/// Classification matrices retain independent named target columns;
/// consumers must select the corresponding column and mask for each classifier.
pub fn masked_matrix_dataset_package(
    value: &Value,
    source_id: &str,
) -> DatasetResult<(crate::materialize::DatasetPackage, Value)> {
    masked_matrix_dataset_package_with_storage(value, source_id, &Default::default())
}

/// The package of [`masked_matrix_dataset_package`] for a run in this process. Its audit describes
/// the record and the source without their numbers, which the other package holds twice more as
/// JSON. So only `built_projection` reads it: `executed_projection` needs the record and refuses.
pub fn run_dataset_package(
    value: &Value,
    source_id: &str,
) -> DatasetResult<crate::materialize::DatasetPackage> {
    matrix_dataset_package_impl(value, source_id, true, false, &Default::default())
}

pub fn masked_matrix_dataset_package_with_storage(
    value: &Value,
    source_id: &str,
    options: &crate::materialize::NumericStorageOptions,
) -> DatasetResult<(crate::materialize::DatasetPackage, Value)> {
    let package = matrix_dataset_package_impl(value, source_id, true, true, options)?;
    let audit = package
        .audits
        .first()
        .ok_or("Public package identity audit absent")?;
    let mut projection = json!({"sample_ids":audit["input_sample_ids"],"target_names":audit["target_names"],"target_mask":audit["target_mask"]});
    use sha2::{Digest, Sha256};
    projection["mask_content_fingerprint"] = json!(format!(
        "{:x}",
        Sha256::digest(canonical_content_bytes(&projection)?)
    ));
    Ok((package, projection))
}

// This is a precision limitation only after the actual original record has
// passed the same owner validation as the selected execution. Other failures
// must never acquire a not-representable status merely from an error string.
fn integer_record_not_representable(
    value: &Value,
    options: &crate::materialize::NumericStorageOptions,
) -> bool {
    if normalize_dataset_with_storage(value, options).is_err() {
        return false;
    }
    value["dataset"]["sources"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|source| &source["array"])
        .chain(std::iter::once(&value["dataset"]["y"]))
        .filter(|array| {
            array["dtype"]
                .as_str()
                .is_some_and(|dtype| dtype.contains("int"))
        })
        .any(|array| {
            let mut values = Vec::new();
            flatten(&array["values"], &mut values);
            values.iter().any(|value| {
                value
                    .as_i64()
                    .map(i128::from)
                    .or_else(|| value.as_u64().map(i128::from))
                    .is_some_and(|integer| !crate::materialize::numeric::integer_exact_f64(integer))
            })
        })
}

/// Replace the class names in `y` by int64 codes, and return the codebook of each target.
/// The names of the observed training rows come first, then the other names. Each part is
/// in code point order, so the order of the rows and the locale of a host have no effect.
fn encode_text_classes(raw: &mut Value) -> DatasetResult<indexmap::IndexMap<String, Value>> {
    let mut codebooks = indexmap::IndexMap::new();
    let dtype = raw["y"]["dtype"].as_str().unwrap_or_default();
    if !dtype.starts_with("<U") && !["object", "bool"].contains(&dtype) {
        return Ok(codebooks);
    }
    let labels = "Class labels are text or int64. Write true/false as text, or as 0 and 1";
    let mut cells = Vec::new();
    flatten(&raw["y"]["values"], &mut cells);
    if raw["task_type"] != "classification" {
        if cells.iter().any(Value::is_string) {
            return fail("Text targets need task_type: classification");
        }
        return Ok(codebooks);
    }
    if dtype == "bool" {
        return fail(labels);
    }
    let mut observed = Vec::new();
    flatten(&raw["target_mask"]["values"], &mut observed);
    let ids = strings(&raw["sample_ids"], true)?;
    let names = strings(&raw["target_names"], true)?;
    let mut codes = vec![0; cells.len()];
    for (column, name) in names.iter().enumerate() {
        let (mut train, mut other) = (BTreeSet::new(), BTreeSet::new());
        let mut rows = Vec::new();
        for (row, id) in ids.iter().enumerate() {
            let position = row * names.len() + column;
            if observed[position] == json!(false) {
                continue;
            }
            let label = cells[position].as_str().ok_or(labels)?;
            if label.trim().is_empty() {
                return Err(format!("Row {id} has an empty class label. Set target_mask to false if the label is missing"));
            }
            if raw["partitions"]["values"][row] == "train" {
                train.insert(label);
            } else {
                other.insert(label);
            }
            rows.push((position, label));
        }
        let categories: Vec<&str> = train
            .iter()
            .chain(other.difference(&train))
            .copied()
            .collect();
        let code: BTreeMap<_, _> = categories.iter().zip(0_i64..).collect();
        for (position, label) in rows {
            codes[position] = code[&label];
        }
        codebooks.insert(name.clone(), json!({ "categories": categories }));
    }
    raw["y"]["values"] = if dimensions(&raw["y"]["shape"])?.len() == 1 {
        json!(codes)
    } else {
        codes.chunks(names.len()).collect()
    };
    raw["y"]["dtype"] = json!("int64");
    Ok(codebooks)
}

fn matrix_dataset_package_impl(
    value: &Value,
    source_id: &str,
    allow_masked: bool,
    keep_record: bool,
    options: &crate::materialize::NumericStorageOptions,
) -> DatasetResult<crate::materialize::DatasetPackage> {
    use crate::materialize::{
        AssembledDataset, Cell, Column, DatasetPackage, FoldProvenance, Frame, IdentityProvenance,
        Matrix, PartitionBlock,
    };
    use indexmap::IndexMap;
    let mut materialization_input = value.clone();
    if allow_masked
        && !materialization_input["dataset"]["y"].is_null()
        && !materialization_input["dataset"]["target_mask"].is_null()
    {
        let raw = &mut materialization_input["dataset"];
        let shape = dimensions(&raw["y"]["shape"])?;
        if array(&raw["target_mask"])? != shape || raw["target_mask"]["dtype"] != "bool" {
            return fail("Target mask mismatch");
        }
        let dtype = raw["y"]["dtype"]
            .as_str()
            .ok_or("Target dtype required")?
            .to_owned();
        let mask = raw["target_mask"]["values"].clone();
        normalize_masked_targets(
            &mut raw["y"]["values"],
            &mask,
            &shape,
            &dtype,
            options.targets,
        )?;
    }
    let as_given = options.features.is_none()
        && options.targets.is_none()
        && materialization_input["dataset"]["y"] == value["dataset"]["y"];
    let mut normalized = normalize_dataset_record(materialization_input, options, false)?;
    let dataset_content_identity = if as_given {
        content_identity(normalized.clone()).ok()
    } else {
        labelled_dataset_content_identity(value).ok()
    };
    let codebooks = encode_text_classes(&mut normalized["dataset"])?;
    let raw = &normalized["dataset"];
    let source = matrix_source(raw, source_id)?;
    let shape = dimensions(&source["array"]["shape"])?;
    let samples = strings(&raw["sample_ids"], true)?;
    let origins = strings(&normalized["origin_ids"], false)?;
    let copies = copied_rows(&normalized);
    let partitions = strings(&raw["partitions"]["values"], false)?;
    let group_key = if !raw["groups"].is_null() {
        "group_id"
    } else if raw.get("independent_unit_ids").is_some() {
        "independent_unit_id"
    } else {
        "origin_id"
    };
    // `sample_id` is a name for a column of the user.
    let sample_key = "io.sample_id";
    let not_representable =
        dataset_content_identity.is_none() && integer_record_not_representable(value, options);
    let groups = raw["groups"]["values"].as_array().into_iter().flatten();
    let groups: Vec<_> = groups.map(Value::to_string).collect();
    let described = if keep_record {
        source.clone()
    } else {
        let fields = source.as_object().into_iter().flatten();
        let fields = fields.filter(|(name, _)| *name != "array");
        fields.map(|(k, v)| (k.clone(), v.clone())).collect()
    };
    let mut assembled = AssembledDataset {
        name: raw["name"].as_str().unwrap().to_owned(),
        task_type: raw["task_type"].as_str().unwrap_or("regression").to_owned(),
        signal_type: "unknown".to_owned(),
        n_sources: 1,
        blocks: IndexMap::new(),
        folds: vec![],
        fold_provenance: vec![],
        repetition: None,
        identity: IdentityProvenance {
            source_ids: vec![source_id.to_owned()],
            sample_id: Some(sample_key.to_owned()),
            observation_id: Some(sample_key.to_owned()),
            group_id: Some(group_key.to_owned()),
            repetition_id: raw
                .get("repetition_ids")
                .map(|_| "repetition_id".to_owned()),
        },
        aggregate: None,
        warnings: Vec::from_iter(shared_group_warning(&groups, &partitions)),
        findings: Default::default(),
        audits: vec![
            json!({"source":normalized["schema"],"selected_source":source_id,"raw_projection_source":described,"raw_fold_assignments":normalized["fold_ids"],"dataset_content_identity":dataset_content_identity,"input_sample_ids":raw["sample_ids"],"raw_source_schema":public_source_schema_normalized(&normalized,source_id)?,"target_mask":raw["target_mask"],"target_names":raw["target_names"]}),
        ],
    };
    if keep_record {
        assembled.audits[0]["owner_dataset_record"] = value.clone();
    }
    if source["counted"] == true {
        assembled
            .findings
            .insert(source_id.to_owned(), json!({"counted":true}));
    }
    if not_representable {
        assembled.audits[0]["dataset_content_identity_unavailable"] = json!({
            "profile":"nirs4all.io.dataset-content.v1", "reason":"not_representable"
        });
    }
    let y_shape = if raw["y"].is_null() {
        None
    } else {
        Some(dimensions(&raw["y"]["shape"])?)
    };
    if !allow_masked && !raw["y"].is_null() && !complete_mask(&raw["target_mask"]["values"]) {
        return fail("Matrix projection requires observed targets");
    }
    let target_width = y_shape
        .as_ref()
        .map_or(0, |shape| *shape.get(1).unwrap_or(&1));
    if raw["task_type"] == "classification"
        && (y_shape
            .as_ref()
            .is_some_and(|shape| shape.len() != 1 && !allow_masked)
            || (!raw["y"].is_null() && raw["y"]["dtype"] != "int64"))
    {
        return fail("Matrix classification requires one int64 target vector");
    }
    let feature_precision = crate::materialize::PrecisionRecord::select(
        source["array"]["dtype"].as_str(),
        options.features,
    )?;
    let target_precision = if raw["y"].is_null() {
        Default::default()
    } else {
        crate::materialize::PrecisionRecord::select(raw["y"]["dtype"].as_str(), options.targets)?
    };
    let headers = source["feature_names"]
        .as_array()
        .map(|v| v.iter().map(|x| x.as_str().unwrap().to_owned()).collect())
        .or_else(|| {
            source["axis_coordinates"]["wavelength"]
                .as_array()
                .map(|v| {
                    v.iter()
                        .map(|x| {
                            x.as_str()
                                .map(str::to_owned)
                                .unwrap_or_else(|| x.to_string())
                        })
                        .collect()
                })
        })
        .unwrap_or_else(|| (0..shape[1]).map(|i| format!("x{i}")).collect::<Vec<_>>());
    for partition in ["train", "test", "val", "predict"] {
        let positions: Vec<usize> = (0..samples.len())
            .filter(|i| partitions[*i] == partition)
            .collect();
        if positions.is_empty() {
            continue;
        }
        let x = positions
            .iter()
            .flat_map(|i| source["array"]["values"][*i].as_array().unwrap())
            .map(|value| {
                if value.is_null() {
                    return Ok(f64::NAN);
                }
                feature_precision
                    .dtype
                    .json_number(value, feature_precision.source_dtype.as_deref())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let y = if y_shape.is_some() {
            Some(Matrix {
                data: positions
                    .iter()
                    .flat_map(|i| {
                        if y_shape.as_ref().unwrap().len() == 1 {
                            vec![&raw["y"]["values"][*i]]
                        } else {
                            raw["y"]["values"][*i].as_array().unwrap().iter().collect()
                        }
                    })
                    .map(|value| {
                        target_precision
                            .dtype
                            .json_number(value, target_precision.source_dtype.as_deref())
                    })
                    .collect::<Result<_, _>>()?,
                validity: positions
                    .iter()
                    .flat_map(|i| {
                        if y_shape.as_ref().unwrap().len() == 1 {
                            vec![raw["target_mask"]["values"][*i].as_bool().unwrap()]
                        } else {
                            raw["target_mask"]["values"][*i]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|v| v.as_bool().unwrap())
                                .collect()
                        }
                    })
                    .collect(),
                precision: target_precision.clone(),
                n_rows: positions.len(),
                n_cols: target_width,
            })
        } else {
            None
        };
        let mut columns = vec![
            Column::from_cells(
                sample_key,
                positions
                    .iter()
                    .map(|i| Cell::Str(samples[*i].clone()))
                    .collect(),
            ),
            Column::from_cells(
                "origin_id",
                positions
                    .iter()
                    .map(|i| Cell::Str(origins[*i].clone()))
                    .collect(),
            ),
        ];
        for key in ["groups", "independent_unit_ids"] {
            let values = if key == "groups" {
                raw[key]["values"].as_array()
            } else {
                raw[key].as_array()
            };
            if let Some(v) = values {
                columns.push(Column::from_cells(
                    if key == "groups" {
                        "group_id"
                    } else {
                        "independent_unit_id"
                    },
                    positions
                        .iter()
                        .map(|i| {
                            Cell::Str(
                                v[*i]
                                    .as_str()
                                    .map(str::to_owned)
                                    .unwrap_or_else(|| v[*i].to_string()),
                            )
                        })
                        .collect(),
                ));
            }
        }
        if group_hides_origins(&normalized) {
            columns.push(Column::from_cells(
                "io.origin_id",
                positions
                    .iter()
                    .map(|i| Cell::Str(origins[*i].clone()))
                    .collect(),
            ));
        }
        if !copies.is_empty() {
            let row = |i: &usize| copies.get(samples[*i].as_str()).copied();
            columns.push(Column::text(
                "io.copy_of",
                positions.iter().map(|i| row(i).map(str::to_owned)),
            ));
        }
        if let Some(repetitions) = raw["repetition_ids"].as_array() {
            columns.push(Column::from_cells(
                "repetition_id",
                positions
                    .iter()
                    .map(|i| Cell::Str(repetitions[*i].as_str().unwrap().to_owned()))
                    .collect(),
            ));
        }
        let named: BTreeMap<_, _> = raw["metadata"].as_object().into_iter().flatten().collect();
        for (name, cells) in named {
            let texts = positions.iter().map(|i| metadata_text(&cells[*i]));
            columns.push(Column::text(name, texts));
        }
        let metadata = Frame::from_columns(columns, "text");
        assembled.blocks.insert(
            partition.to_owned(),
            PartitionBlock {
                n_samples: positions.len(),
                source_ids: vec![source_id.to_owned()],
                x: vec![Matrix {
                    validity: x.iter().map(|value| !value.is_nan()).collect(),
                    precision:feature_precision.clone(),
                    data: x,
                    n_rows: positions.len(),
                    n_cols: shape[1],
                }],
                feature_headers: vec![headers.clone()],
                feature_names: vec![source["feature_names"].as_array().map(|names|names.iter().map(|v|v.as_str().unwrap().to_owned()).collect())],
                feature_axes: vec![source["axes"].as_array().unwrap().iter().filter(|axis|axis.as_str()!=Some("sample")).map(|axis| { let name=axis.as_str().unwrap();json!({"name":name,"unit":source["axis_units"][name],"coordinates":source["axis_coordinates"][name]}) }).collect()],
                representation_ids: vec![source["representation_id"].as_str().unwrap().to_owned()],
                header_units: vec![source["axis_units"]["wavelength"]
                    .as_str()
                    .unwrap_or("text")
                    .to_owned()],
                signal_types: vec![None],
                processings: vec![vec![]],
                y,
                numbered_targets: raw[UNNAMED_TARGETS] == true,
                counted_targets: raw["counted_targets"] == true,
                y_headers: strings(&raw["target_names"], true)?,
                y_categorical: codebooks.clone(),
                metadata: Some(metadata),
                ..Default::default()
            },
        );
    }
    let train: Vec<usize> = (0..samples.len())
        .filter(|i| partitions[*i] == "train")
        .collect();
    let folds = &normalized["fold_ids"];
    // A copy is in no list: it trains where the row that it copies trains.
    let measured = |i: &usize| !copies.contains_key(samples[*i].as_str());
    let labels: BTreeSet<String> = train
        .iter()
        .filter_map(|i| folds[*i].as_str().map(str::to_owned))
        .collect();
    if !labels.is_empty() && train.iter().any(|i| folds[*i].is_null()) {
        return fail("Every training row must declare a fold when CV folds are supplied");
    }
    for label in labels {
        let validation: Vec<usize> = train
            .iter()
            .copied()
            .filter(|i| folds[*i] == label && measured(i))
            .collect();
        let fitting: Vec<usize> = train
            .iter()
            .copied()
            .filter(|i| folds[*i] != label && measured(i))
            .collect();
        assembled.folds.push((
            train
                .iter()
                .enumerate()
                .filter(|(_, i)| fitting.contains(i))
                .map(|(i, _)| i as i64)
                .collect(),
            train
                .iter()
                .enumerate()
                .filter(|(_, i)| validation.contains(i))
                .map(|(i, _)| i as i64)
                .collect(),
        ));
        assembled.fold_provenance.push(FoldProvenance {
            train_observation_ids: fitting.iter().map(|i| samples[*i].clone()).collect(),
            validation_observation_ids: validation.iter().map(|i| samples[*i].clone()).collect(),
        });
    }
    DatasetPackage::from_assembled_with_storage(&assembled, options)
}

/// Assemble native Methods source projections by identity, never by row order.
/// `presence_encoded` is an explicit producer declaration: missing source rows
/// are refused unless the native recipe encoded their presence. IO adds no
/// values or learned state. The caller must persist and replay this policy.
pub fn projected_matrix_dataset(
    value: &Value,
    projections: &[Value],
) -> DatasetResult<(Value, Value)> {
    use sha2::{Digest, Sha256};
    let mut normalized = normalize_dataset(value)?;
    let raw = &normalized["dataset"];
    let ids = strings(&raw["sample_ids"], true)?;
    let sources = raw["sources"].as_array().unwrap();
    if sources.len() != projections.len() {
        return fail("Projection inventory must match the ordered native source inventory");
    }
    let mut rows = vec![Vec::<Value>::new(); ids.len()];
    let mut features = Vec::new();
    let mut contracts = Vec::new();
    for (source, projection) in sources.iter().zip(projections) {
        closed(
            projection,
            &[
                "source_id",
                "sample_ids",
                "array",
                "feature_names",
                "presence_encoded",
            ],
            &[],
        )?;
        let name = source["name"].as_str().unwrap();
        if projection["source_id"] != name {
            return fail(
                "Projection source order or identity differs from native source inventory",
            );
        }
        let encoded = projection["presence_encoded"]
            .as_bool()
            .ok_or("Projection presence_encoded must be boolean")?;
        if !encoded
            && source["presence_mask"]["values"]
                .as_array()
                .unwrap()
                .iter()
                .any(|present| present != &json!(true))
        {
            return fail("Missing source rows require explicit native presence encoding");
        }
        let projection_ids = strings(&projection["sample_ids"], true)?;
        let places: BTreeMap<_, _> = projection_ids.iter().zip(0_usize..).collect();
        let shape = source_array(&projection["array"], None)?;
        if shape.len() != 2
            || shape[1] == 0
            || shape[0] != ids.len()
            || projection_ids.len() != ids.len()
            || ids.iter().any(|id| !places.contains_key(id))
            || !["float32", "float64"].contains(&projection["array"]["dtype"].as_str().unwrap())
        {
            return fail("Native projection requires a float matrix with exact sample identities");
        }
        let columns = strings(&projection["feature_names"], true)?;
        if columns.len() != shape[1] {
            return fail("Projection feature names differ from matrix width");
        }
        let width = features
            .len()
            .checked_add(columns.len())
            .ok_or("Projected matrix budget exceeded")?;
        if ids.len().checked_mul(width).is_none() {
            return fail("Projected matrix budget exceeded");
        }
        features.extend(columns.iter().map(|column| format!("{name}:{column}")));
        let mut projected = projection["array"].clone();
        round_storage(&mut projected)?;
        for (position, id) in ids.iter().enumerate() {
            let index = places[id];
            rows[position].extend_from_slice(projected["values"][index].as_array().unwrap());
        }
        let mut normalized_projection = projection.clone();
        normalized_projection["array"] = projected;
        contracts.push(json!({"source_id": name, "source_schema": public_source_schema(&normalized,name)?,
            "input_presence_mask": source["presence_mask"], "presence_encoded": encoded,
            "feature_names": columns, "projection_content_fingerprint":format!("{:x}",Sha256::digest(canonical_content_bytes(&normalized_projection)?))}));
    }
    if features.iter().collect::<BTreeSet<_>>().len() != features.len()
        || ids.len().checked_mul(features.len()).is_none()
    {
        return fail("Projected feature inventory repeats names or exceeds matrix budget");
    }
    let provenance = json!({"schema":"nirs4all.native-source-projections.v1", "sample_ids":ids, "source_projections":contracts,
        "input_content_fingerprint":format!("{:x}",Sha256::digest(dataset_content_bytes(&normalized)?))});
    normalized["schema"] = json!("nirs4all.dataset.v2");
    normalized["schema_version"] = json!(2);
    normalized["dataset"]["source_alignment"] = json!("strict");
    normalized["dataset"]["sources"] = json!([{"name":"native_features","sample_ids":ids,"representation_id":"tabular_numeric",
        "axes":["sample","feature"], "feature_names":features, "axis_units":{}, "axis_coordinates":{},
        "array":{"dtype":"float64","shape":[ids.len(),features.len()],"values":rows},
        "presence_mask":{"dtype":"bool","shape":[ids.len()],"values":vec![true;ids.len()]}}]);
    Ok((normalize_dataset(&normalized)?, provenance))
}

/// The number of cells that a source has for each sample.
pub fn source_width(source: &Value) -> DatasetResult<usize> {
    let shape = source["array"]["shape"].as_array();
    match shape.map(Vec::as_slice) {
        Some([_, sample @ ..]) if source["source_kind"] != "ragged_series" => {
            let lengths = sample.iter().filter_map(Value::as_u64);
            Ok(lengths.product::<u64>() as usize)
        }
        _ => Err(format!(
            "the source {} has series of different lengths; name the source to read with `source_id`, or use a multimodal pipeline",
            source["name"]
        )),
    }
}
/// Whether the array of a source, or of its schema, is a table: its cells can be words,
/// booleans or null.
pub fn is_table(source: &Value) -> bool {
    let dtype = source.get("dtype").unwrap_or(&source["array"]["dtype"]);
    dtype
        .as_str()
        .is_some_and(|dtype| !dtype.contains("float") && !dtype.contains("int"))
}
/// The projection of a source that keeps its columns as they are.
pub fn unchanged_projection(source: &Value) -> DatasetResult<Value> {
    let width = source_width(source)?;
    let names = match &source["feature_names"] {
        Value::Null => json!((0..width).map(|i| format!("x{i}")).collect::<Vec<_>>()),
        names => names.clone(),
    };
    Ok(json!({
        "source_id": source["name"], "sample_ids": source["sample_ids"],
        "array": source["array"], "feature_names": names, "presence_encoded": false,
    }))
}
/// The samples without a row in a source of a normalized record.
pub fn absent_samples(source: &Value) -> Vec<&str> {
    let ids = source["sample_ids"].as_array().into_iter().flatten();
    let present = source["presence_mask"]["values"].as_array();
    let absent = ids.zip(present.into_iter().flatten());
    let absent = absent.filter(|(_, present)| **present != true);
    absent.filter_map(|(id, _)| id.as_str()).collect()
}
/// Why a source without a row for some samples cannot give a matrix, or none when it has them.
pub fn incomplete_source(source: &Value) -> Option<String> {
    let absent = absent_samples(source);
    let shown = absent.iter().take(10).copied().collect::<Vec<_>>();
    (!absent.is_empty()).then(|| {
        format!(
            "the source {} has no row for {} sample(s): {}; leave these samples or this source out, or write `missing_source_policy: zero_with_indicator` in the merge of the sources",
            source["name"],
            absent.len(),
            shown.join(", ")
        )
    })
}
/// The sources of a normalized record as one matrix, joined by sample. With `presence`, each
/// source ends with one column, `presence`, which is 1 for the samples that it has and 0 for
/// the others, whose cells are 0. Without it, each sample needs a row in every source.
///
/// The cells of an image or of a series come in one row, where the last axis changes first.
/// A cell of a table that is not a number is 0, and the metadata column `source:column` has
/// its JSON text.
pub fn join_sources(record: &Value, presence: bool) -> DatasetResult<Value> {
    let sources = record["dataset"]["sources"]
        .as_array()
        .ok_or("the dataset has no source")?;
    let mut projections = Vec::with_capacity(sources.len());
    let mut words = serde_json::Map::new();
    for source in sources {
        if let Some(reason) = incomplete_source(source).filter(|_| !presence) {
            return Err(reason);
        }
        let mut projection = unchanged_projection(source)?;
        if is_table(source) {
            take_words(source, &mut projection, &mut words);
        } else if source["array"]["shape"].as_array().map_or(0, Vec::len) > 2 {
            flatten_rows(source, &mut projection)?;
        }
        let dtype = projection["array"]["dtype"].as_str().unwrap_or_default();
        if dtype.contains("int") {
            projection["array"]["dtype"] = json!("float64");
        }
        if presence {
            add_presence(source, &mut projection);
        }
        projections.push(projection);
    }
    let mut joined = projected_matrix_dataset(record, &projections)?.0;
    for (name, cells) in words {
        let metadata = &mut joined["dataset"]["metadata"];
        if metadata.get(&name).is_some() {
            return Err(format!(
                "the metadata column '{name}' has the name of a column of a source; rename it"
            ));
        }
        metadata[name] = cells;
    }
    Ok(joined)
}

/// Move the cells of a table that are not numbers to columns of metadata.
fn take_words(source: &Value, projection: &mut Value, words: &mut serde_json::Map<String, Value>) {
    let names = projection["feature_names"].as_array().cloned();
    let array = &mut projection["array"];
    array["dtype"] = json!("float64");
    let rows = array["values"].as_array_mut().into_iter().flatten();
    let mut texts = vec![Vec::new(); names.as_ref().map_or(0, Vec::len)];
    let present = source["presence_mask"]["values"].as_array();
    for (row, present) in rows.zip(present.into_iter().flatten()) {
        let cells = row.as_array_mut().into_iter().flatten();
        for (cell, texts) in cells.zip(&mut texts) {
            let word = !cell.is_number() && *present == true;
            texts.push(word.then(|| cell.to_string()));
            if !cell.is_number() {
                *cell = json!(0.0);
            }
        }
    }
    for (name, texts) in names.into_iter().flatten().zip(texts) {
        if texts.iter().any(Option::is_some) {
            let source = source["name"].as_str().unwrap_or_default();
            let name = name.as_str().unwrap_or_default();
            words.insert(format!("{source}:{name}"), json!(texts));
        }
    }
}

/// Write each sample of a tensor as one row.
fn flatten_rows(source: &Value, projection: &mut Value) -> DatasetResult<()> {
    let array = &mut projection["array"];
    let samples = array["values"].as_array_mut().into_iter().flatten();
    for sample in samples {
        let mut row = Vec::new();
        flatten(sample, &mut row);
        *sample = json!(row);
    }
    array["shape"] = json!([array["shape"][0], source_width(source)?]);
    Ok(())
}

/// Write the last column of [`join_sources`].
fn add_presence(source: &Value, projection: &mut Value) {
    projection["presence_encoded"] = json!(true);
    let array = &mut projection["array"];
    let present = source["presence_mask"]["values"].as_array();
    let rows = array["values"].as_array_mut().into_iter().flatten();
    for (row, present) in rows.zip(present.into_iter().flatten()) {
        let cells = row.as_array_mut().expect("a matrix has rows");
        if *present != true {
            cells.fill(json!(0.0));
        }
        cells.push(json!(f64::from(*present == true)));
    }
    array["shape"][1] = json!(array["shape"][1].as_u64().unwrap_or_default() + 1);
    let names = projection["feature_names"].as_array_mut();
    names
        .expect("a projection names its columns")
        .push(json!("presence"));
}

/// Label the unchanged tagged-binary64 owner preimage without adding a prefix.
pub fn labelled_dataset_content_bytes(value: &Value) -> DatasetResult<Vec<u8>> {
    dataset_content_bytes(value)
}
pub fn labelled_dataset_content_identity(value: &Value) -> DatasetResult<Value> {
    content_identity(normalize_dataset(value)?)
}

fn content_identity(normalized: Value) -> DatasetResult<Value> {
    use sha2::{Digest, Sha256};
    let bytes = dataset_content_bytes_normalized(normalized)?;
    Ok(
        json!({"profile":"nirs4all.io.dataset-content.v1","algorithm":"sha256","fingerprint":format!("{:x}",Sha256::digest(bytes))}),
    )
}

/// Materialize a fixed-grid spectral result in the input record's apply order.
///
/// The producer supplies one row per sample in the selected `test` or
/// `predict` partition. Join by sample ID and keep IO's row metadata, while
/// replacing the source values and physical wavelength descriptor. Both grids
/// must be ascending and the output grid must stay in the input domain and unit.
/// The returned provenance fingerprints describe the IO records and their
/// row relations. Execution and fitted-state attestation belong to the caller.
pub fn materialize_spectral_projection(
    value: &Value,
    source_id: &str,
    apply_partition: &str,
    projection: &Value,
) -> DatasetResult<(Value, Value)> {
    use sha2::{Digest, Sha256};

    if !matches!(apply_partition, "test" | "predict") {
        return fail("Spectral projection requires a test or predict partition");
    }
    closed(
        projection,
        &[
            "source_id",
            "sample_ids",
            "array",
            "axis_coordinates",
            "axis_unit",
        ],
        &[],
    )?;
    let normalized = normalize_dataset(value)?;
    let raw = &normalized["dataset"];
    let sources = raw["sources"].as_array().unwrap();
    let source = &sources[0];
    if sources.len() != 1
        || source["name"] != source_id
        || projection["source_id"] != source_id
        || source["representation_id"] != "signal_1d"
        || !matches!(
            source["array"]["dtype"].as_str(),
            Some("float32" | "float64")
        )
        || source["presence_mask"]["values"]
            .as_array()
            .unwrap()
            .iter()
            .any(|present| present != true)
    {
        return fail(
            "Spectral projection requires one selected complete floating-point signal source",
        );
    }
    let input_axis = ascending_wavelengths(&source["axis_coordinates"]["wavelength"])?;
    let output_axis = ascending_wavelengths(&projection["axis_coordinates"])?;
    let unit = source["axis_units"]["wavelength"]
        .as_str()
        .ok_or("Input wavelength unit is required")?;
    if projection["axis_unit"] != unit {
        return fail("Spectral projection wavelength unit differs from input");
    }
    if output_axis[0] < input_axis[0] || output_axis.last() > input_axis.last() {
        return fail("Spectral projection wavelengths must stay in the input domain");
    }

    let ids = raw["sample_ids"].as_array().unwrap();
    let cohort: Vec<usize> = raw["partitions"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .filter_map(|(i, partition)| (partition == apply_partition).then_some(i))
        .collect();
    let projection_ids = strings(&projection["sample_ids"], true)?;
    let projected_array = &projection["array"];
    if cohort.is_empty()
        || dimensions(&projected_array["shape"])? != [cohort.len(), output_axis.len()]
        || projection_ids.len() != cohort.len()
        || !matches!(
            projected_array["dtype"].as_str(),
            Some("float32" | "float64")
        )
    {
        return fail("Spectral projection requires a complete floating-point matrix for the apply cohort and grid");
    }
    let projected_rows = projected_array["values"]
        .as_array()
        .filter(|rows| rows.len() == cohort.len())
        .ok_or("Spectral projection row count differs from apply cohort")?;
    if !projected_rows.iter().all(|row| {
        let cells = row.as_array();
        cells.is_some_and(|cells| cells.iter().all(Value::is_number))
    }) {
        return fail("Spectral projection requires a complete floating-point matrix for the apply cohort and grid");
    }
    closed(projected_array, &["dtype", "shape", "values"], &[])?;
    let rows_by_id: BTreeMap<_, _> = projection_ids
        .iter()
        .map(String::as_str)
        .zip(projected_rows)
        .collect();
    let rows = cohort
        .iter()
        .map(|&i| {
            rows_by_id
                .get(ids[i].as_str().unwrap())
                .copied()
                .ok_or("Spectral projection sample IDs differ from apply cohort")
        })
        .collect::<Result<Vec<_>, _>>()?;

    let subset =
        |values: &Value| -> Value { json!(cohort.iter().map(|&i| &values[i]).collect::<Vec<_>>()) };
    let mut output = json!({
        "schema": normalized["schema"],
        "schema_version": normalized["schema_version"],
        "origin_ids": subset(&normalized["origin_ids"]),
        "fold_ids": subset(&normalized["fold_ids"]),
        "dataset": {
            "schema": raw["schema"], "schema_version": raw["schema_version"], "name": raw["name"],
            "source_alignment": "strict", "target_names": raw["target_names"], "task_type": raw["task_type"],
        },
    });
    if let Some(copies) = normalized.get("copy_of") {
        output["copy_of"] = subset(copies);
    }
    for key in [NUMBERED, DECLARED_COLUMNS] {
        if let Some(mark) = normalized.get(key) {
            output[key] = mark.clone();
        }
    }
    let out = &mut output["dataset"];
    for key in [UNNAMED_TARGETS, "counted_targets"] {
        if let Some(mark) = raw.get(key) {
            out[key] = mark.clone();
        }
    }
    for field in ["sample_ids", "independent_unit_ids", "repetition_ids"] {
        if let Some(values) = raw.get(field) {
            out[field] = subset(values);
        }
    }
    if let Some(columns) = raw.get("metadata").and_then(Value::as_object) {
        let column = |(name, cells): (&String, &Value)| (name.clone(), subset(cells));
        out["metadata"] = Value::Object(columns.iter().map(column).collect());
    }
    for field in ["groups", "partitions", "y", "target_mask"] {
        out[field] = if raw[field].is_null() {
            Value::Null
        } else {
            let mut shape = raw[field]["shape"].clone();
            shape[0] = json!(cohort.len());
            json!({"dtype": raw[field]["dtype"], "shape": shape, "values": subset(&raw[field]["values"])})
        };
    }
    out["sources"] = json!([{
        "name": source_id,
        "sample_ids": out["sample_ids"],
        "representation_id": "signal_1d",
        "axes": source["axes"],
        "feature_names": null,
        "axis_units": {"wavelength": unit},
        "axis_coordinates": {"wavelength": projection["axis_coordinates"]},
        "array": {"dtype": projected_array["dtype"], "shape": projected_array["shape"], "values": rows}
    }]);
    let output = normalize_dataset(&output)?;
    let input_schema = public_source_schema_normalized(&normalized, source_id)?;
    let output_schema = public_source_schema_normalized(&output, source_id)?;
    let mut relations = json!({
        "sample_ids": output["dataset"]["sample_ids"],
        "origin_ids": output["origin_ids"],
        "fold_ids": output["fold_ids"],
        "groups": output["dataset"]["groups"],
        "partitions": output["dataset"]["partitions"],
        "independent_unit_ids": output["dataset"]["independent_unit_ids"],
        "repetition_ids": output["dataset"]["repetition_ids"],
    });
    if let Some(metadata) = output["dataset"].get("metadata") {
        relations["metadata"] = metadata.clone();
    }
    if let Some(copies) = output.get("copy_of") {
        relations["copy_of"] = copies.clone();
    }
    let fingerprint = |bytes: Vec<u8>| format!("{:x}", Sha256::digest(bytes));
    let provenance = json!({
        "schema": "nirs4all.spectral-projection.v1",
        "source_id": source_id,
        "apply_partition": apply_partition,
        "input_source_schema": input_schema,
        "output_source_schema": output_schema,
        "input_source_schema_fingerprint": fingerprint(canonical_content_bytes(&input_schema)?),
        "output_source_schema_fingerprint": fingerprint(canonical_content_bytes(&output_schema)?),
        "output_relation_fingerprint": fingerprint(canonical_content_bytes(&relations)?),
        "input_content_fingerprint": fingerprint(dataset_content_bytes_normalized(normalized)?),
        "output_content_fingerprint": fingerprint(dataset_content_bytes_normalized(output.clone())?),
    });
    Ok((output, provenance))
}

fn ascending_wavelengths(value: &Value) -> DatasetResult<Vec<f64>> {
    let coordinates = value
        .as_array()
        .ok_or("Explicit wavelength coordinates are required")?
        .iter()
        .map(|value| {
            value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or("Wavelength coordinates must be finite numbers")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if coordinates.is_empty() || coordinates.windows(2).any(|pair| pair[0] >= pair[1]) {
        return fail("Wavelength coordinates must be strictly ascending");
    }
    Ok(coordinates)
}

fn matrix_source<'a>(raw: &'a Value, source_id: &str) -> DatasetResult<&'a Value> {
    let source = raw["sources"]
        .as_array()
        .unwrap()
        .iter()
        .find(|source| source["name"] == source_id)
        .ok_or("Unknown selected source")?;
    let shape = dimensions(&source["array"]["shape"])?;
    if source["source_kind"] == "ragged_series"
        || shape.len() != 2
        || source["array"]["dtype"] == "object"
        || source["array"]["dtype"].as_str().unwrap().starts_with("<U")
        || source["presence_mask"]["values"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x != true)
    {
        return fail("Dense workflow requires a complete numeric rank-2 source");
    }

    Ok(source)
}

/// Ordered arrays for callers that cannot represent a package's partitions or copies separately.
pub fn matrix_arrays(
    value: &Value,
    source_id: &str,
    vector: bool,
    masked: bool,
) -> DatasetResult<Value> {
    use crate::materialize::{numeric::validate_label, NumericStorage};
    let normalized = normalize_dataset(value)?;
    if normalized.get("copy_of").is_some() {
        return fail("These arrays cannot tell a copy from a measured row. Take the rows that are no copies first");
    }
    let raw = &normalized["dataset"];
    let source = matrix_source(raw, source_id)?;
    let mut x = source["array"]["values"].clone();
    for row in x.as_array_mut().unwrap() {
        for cell in row.as_array_mut().unwrap() {
            let number = cell
                .as_f64()
                .or_else(|| cell.as_bool().map(f64::from))
                .ok_or("Matrix projection requires a complete finite source")?;
            *cell = json!(number);
        }
    }
    let y = &raw["y"];
    let classification = raw["task_type"] == "classification";
    let one = y["shape"].as_array().is_some_and(|shape| shape.len() == 1);
    if vector && (!one || classification) {
        return fail("Dense regression requires one numeric target vector");
    }
    let mask = &raw["target_mask"]["values"];
    let mut targets = y["values"].clone();
    if !y.is_null() {
        if !masked && !complete_mask(mask) {
            return fail("Matrix projection requires observed targets");
        }
        let dtype = y["dtype"].as_str().unwrap();
        if dtype == "object" || dtype.starts_with("<U") {
            return fail("Matrix projection requires finite numeric targets. Train on the dataset record to use text classes");
        }
        if masked {
            normalize_masked_targets(&mut targets, mask, &dimensions(&y["shape"])?, dtype, None)?;
        }
        if classification {
            if dtype != "int64" || !one && !masked {
                return fail("Matrix classification requires one int64 target vector");
            }
            let mut cells = Vec::new();
            flatten(&targets, &mut cells);
            for cell in cells {
                validate_label(cell.as_i64().unwrap(), NumericStorage::Float32)?;
            }
        }
        if one {
            for cell in targets.as_array_mut().unwrap().iter_mut() {
                *cell = if vector {
                    json!(cell
                        .as_f64()
                        .or_else(|| cell.as_bool().map(f64::from))
                        .unwrap())
                } else {
                    json!([cell])
                };
            }
        }
    }
    let mut result = json!({"X":x,"y":targets,"sample_ids":raw["sample_ids"],"partitions":raw["partitions"]["values"],
        "target_names":raw["target_names"],"groups":raw["groups"]["values"],
        "independent_unit_ids":raw["independent_unit_ids"],"repetition_ids":raw["repetition_ids"]});
    if let Some(columns) = raw.get("metadata") {
        result["metadata"] = columns.clone();
    }
    if !vector {
        result["task_type"] = json!(raw["task_type"].as_str().unwrap_or("regression"));
    }
    if masked {
        result["target_mask"] = mask.clone();
    }
    Ok(result)
}

/// Defaults for a named set of arrays supplied without a public envelope. `representations`
/// of the request replaces those of its sources. `axes` has the axes of each source.
pub fn source_defaults(request: &Value) -> DatasetResult<Value> {
    let names = strings(&request["names"], true)?;
    let (mut defaults, mut source_axes) = (Map::new(), Map::new());
    for name in names {
        let representation = match name.as_str() {
            _ if request["representations"][&name].is_string() => {
                request["representations"][&name].as_str().unwrap()
            }
            "spectra" | "nir" => "signal_1d",
            "image" => "rgb_image",
            "series" => SERIES_REPRESENTATION,
            "metadata" => "tabular_mixed",
            _ => "tabular_numeric",
        };
        source_axes.insert(name.clone(), json!(axes(representation)?.0));
        defaults.insert(name, json!(representation));
    }
    let count = request["rows"].as_u64().ok_or("Missing row count")? as usize;
    let partition = if request["labelled"] == true {
        "train"
    } else {
        "predict"
    };
    Ok(json!({"representations":defaults,"axes":source_axes,"partitions":vec![partition;count]}))
}
