// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Identity checks and target selection for one predecoded rectangular
//! spectral projection.
//!
//! The host keeps every numeric value. It attests the shape, type and
//! finiteness of the matrix, axis and numeric target, and supplies the text the
//! policy needs: sample IDs, axis labels and candidate categorical labels.
//! Refusals follow the field order of [`RectangularProjection`].

use serde::{Deserialize, Serialize};

use crate::SpecError;

/// Host description of a decoded projection. A text field whose host value is
/// not one text scalar is sent as `""`; a missing label or ID is sent as null.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RectangularProjection {
    pub matrix: MatrixAttestation,
    /// IDs in row order.
    pub sample_ids: Vec<Option<String>>,
    pub axis: AxisDescriptor,
    pub signal_type: String,
    /// `None` omits the target.
    pub target: Option<TargetRequest>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixAttestation {
    pub rows: usize,
    pub columns: usize,
    /// Two-dimensional, numeric and finite in every cell.
    pub finite: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AxisDescriptor {
    pub coordinates: usize,
    /// Every coordinate is numeric and finite.
    pub finite: bool,
    /// `None` resolves to `"unspecified"`.
    pub kind: Option<String>,
    pub unit: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetRequest {
    pub name: String,
    /// The target column with this name, when there is one.
    pub column: Option<TargetColumn>,
    /// The per-sample metadata field with this name, when metadata exists.
    pub metadata: Option<MetadataLabels>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum TargetColumn {
    Numeric {
        length: usize,
        complete: bool,
        finite: bool,
    },
    Categorical {
        labels: Vec<Option<String>>,
    },
    Unsupported {
        length: usize,
        complete: bool,
    },
}

/// One entry per metadata record, in row order. A label is null when the field
/// is absent, missing or not one text scalar.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetadataLabels {
    pub present: Vec<bool>,
    pub labels: Vec<Option<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RectangularSelection {
    pub axis_kind: String,
    pub target: TargetSelection,
}

/// Where the host reads the target, and how it presents it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetSelection {
    None,
    NumericColumn,
    CategoricalColumn,
    CategoricalMetadata,
}

/// Validate a decoded projection and select its target.
pub fn plan_rectangular_projection(
    projection: &RectangularProjection,
) -> Result<RectangularSelection, SpecError> {
    let matrix = &projection.matrix;
    if matrix.rows == 0 || matrix.columns == 0 || !matrix.finite {
        return Err(SpecError::new(
            "X must be a non-empty finite numeric matrix",
        ));
    }
    let ids = &projection.sample_ids;
    let mut seen = std::collections::HashSet::with_capacity(ids.len());
    if ids.len() != matrix.rows
        || !all_text(ids)
        || !ids.iter().flatten().all(|id| seen.insert(id.as_str()))
    {
        return Err(SpecError::new(
            "formats sample IDs must be unique non-empty strings",
        ));
    }
    let axis = &projection.axis;
    if axis.coordinates != matrix.columns || !axis.finite {
        return Err(SpecError::new(
            "formats spectral axis must contain one finite coordinate per feature",
        ));
    }
    let axis_kind = axis.kind.as_deref().unwrap_or("unspecified");
    if axis_kind.is_empty() || axis.unit.is_empty() || projection.signal_type.is_empty() {
        return Err(SpecError::new(
            "formats axis kind, unit and signal type are required",
        ));
    }
    let target = match &projection.target {
        None => TargetSelection::None,
        Some(request) => select_target(request, matrix.rows)?,
    };
    Ok(RectangularSelection {
        axis_kind: axis_kind.to_owned(),
        target,
    })
}

/// A column wins over metadata, including when the column is then refused.
fn select_target(request: &TargetRequest, rows: usize) -> Result<TargetSelection, SpecError> {
    if request.name.is_empty() {
        return Err(SpecError::new(
            "target must name one numeric or categorical field",
        ));
    }
    let Some(column) = &request.column else {
        return select_metadata(request.metadata.as_ref(), rows);
    };
    let (length, complete) = match column {
        TargetColumn::Numeric {
            length, complete, ..
        }
        | TargetColumn::Unsupported { length, complete } => (*length, *complete),
        TargetColumn::Categorical { labels } => (labels.len(), labels.iter().all(Option::is_some)),
    };
    if length != rows || !complete {
        return Err(SpecError::new(
            "requested formats target must be complete for every sample",
        ));
    }
    match column {
        TargetColumn::Numeric { finite: true, .. } => Ok(TargetSelection::NumericColumn),
        TargetColumn::Numeric { .. } => Err(SpecError::new(
            "requested numeric formats target must be finite for every sample",
        )),
        TargetColumn::Categorical { labels } if all_text(labels) => {
            Ok(TargetSelection::CategoricalColumn)
        }
        TargetColumn::Categorical { .. } => Err(categorical_text_error()),
        TargetColumn::Unsupported { .. } => Err(SpecError::new(
            "requested formats target must be numeric or categorical text",
        )),
    }
}

fn select_metadata(
    metadata: Option<&MetadataLabels>,
    rows: usize,
) -> Result<TargetSelection, SpecError> {
    let Some(metadata) = metadata.filter(|field| {
        field.present.len() == rows && field.present.iter().all(|present| *present)
    }) else {
        return Err(SpecError::new(
            "requested target is not present for every formats sample",
        ));
    };
    if metadata.labels.len() != rows || !all_text(&metadata.labels) {
        return Err(categorical_text_error());
    }
    Ok(TargetSelection::CategoricalMetadata)
}

fn categorical_text_error() -> SpecError {
    SpecError::new("requested categorical formats target must be non-empty text for every sample")
}

/// Every value is present and holds more than spaces, tabs, CR and LF. This is
/// R's `trimws` set; `str::trim` would also strip Unicode whitespace.
fn all_text(values: &[Option<String>]) -> bool {
    values.iter().all(|value| {
        value
            .as_deref()
            .is_some_and(|text| !text.trim_matches([' ', '\t', '\r', '\n']).is_empty())
    })
}
