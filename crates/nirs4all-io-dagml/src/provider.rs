// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! What DAG-ML reads of a checked dataset: the relations of its rows, the envelope that names its
//! content, and the numbers of the rows that it asks for.
use std::collections::BTreeMap;

use dag_ml_data::{
    data_plan_fingerprint, digest, CoordinatorDataPlanEnvelope, CoordinatorRelationSet, DataPlan,
    DataPlanStep, DataPlanStepKind, FitScope, Matrix, RepresentationId, SampleId, Shared, SourceId,
    COORDINATOR_DATA_PLAN_ENVELOPE_SCHEMA_VERSION, NONE, REPRESENTATION_TABULAR_NUMERIC,
};
use nirs4all_io_core::dataset::{
    matrix_of, CheckedDataset, Classes, Dataset, Digest, Result, Source,
};

use crate::{sanitize, DagMlPreflightError};

/// The sources that a run reads as one matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadSources {
    /// What DAG-ML calls the matrix: the name of its only source, or one that no source has.
    pub name: String,
    /// The places of the sources in the dataset, in the order of their columns.
    pub places: Vec<usize>,
    /// Whether each source ends with a column that says which rows it has.
    pub presence: bool,
}

impl ReadSources {
    fn of<'a>(&self, data: &'a Dataset) -> Vec<&'a Source> {
        let places = self.places.iter();
        places.map(|place| &data.sources[*place]).collect()
    }
}

/// A checked dataset for DAG-ML. A row is its place in the dataset. Only
/// [`DatasetProvider::features`] and [`DatasetProvider::targets`] gather numbers.
pub struct DatasetProvider {
    data: CheckedDataset,
    read: ReadSources,
    classes: Classes,
    envelope: CoordinatorDataPlanEnvelope,
    /// The row of each name in the table that holds the names of the dataset, or [`NONE`].
    row_of: Vec<u32>,
}

impl DatasetProvider {
    /// `operands` is the digest of what the steps read beside the dataset.
    ///
    /// # Errors
    /// When the name of the matrix is not an identifier of DAG-ML.
    pub fn new(
        data: &CheckedDataset,
        read: &ReadSources,
        operands: Option<&Digest>,
    ) -> Result<Self> {
        let classes = data.classes();
        let names = &data.rows.names;
        let mut row_of = vec![NONE; names.table().len()];
        for (row, name) in (0..).zip(names) {
            if let Some(at) = names.table().row(name) {
                row_of[at as usize] = row;
            }
        }
        Ok(Self {
            envelope: envelope(data, read, &classes, operands)?,
            data: data.clone(),
            read: read.clone(),
            classes,
            row_of,
        })
    }

    /// The relations of every row, in the order of the dataset.
    pub fn relations(&self) -> &Shared<CoordinatorRelationSet> {
        self.data.relations()
    }

    pub fn envelope(&self) -> &CoordinatorDataPlanEnvelope {
        &self.envelope
    }

    /// The numbers of each target for every row, and the names of its classes.
    pub fn classes(&self) -> &Classes {
        &self.classes
    }

    /// The rows with these names, in this order.
    ///
    /// # Errors
    /// When the dataset has no row with one of the names.
    pub fn rows<'a>(&self, names: impl IntoIterator<Item = &'a SampleId>) -> Result<Vec<u32>> {
        let table = self.data.rows.names.table();
        let row = |name: &SampleId| {
            let row = table.row(name).map(|at| self.row_of[at as usize]);
            let row = row.filter(|row| *row != NONE);
            row.ok_or_else(|| format!("`{name}` is not a row of the dataset"))
        };
        names.into_iter().map(row).collect()
    }

    /// The features of these rows, one line for each. NaN is a missing value, and the cells of a
    /// source that lacks the row are 0.
    ///
    /// # Errors
    /// When a source has no matrix, as series of different lengths.
    pub fn features(&self, rows: &[u32]) -> Result<Matrix> {
        matrix_of(&self.read.of(&self.data), self.read.presence, rows)
    }

    /// The targets of these rows, one line for each. A class is its number, and NaN is a target
    /// that was not measured.
    pub fn targets(&self, rows: &[u32]) -> Matrix {
        let columns = &self.classes.columns;
        let mut cells = Vec::with_capacity(rows.len() * columns.len());
        for row in rows {
            cells.extend(columns.iter().map(|column| column.numbers[*row as usize]));
        }
        Matrix::new(cells, rows.len()).expect("each row has one cell for each target")
    }
}

/// The matrix as one numeric table of DMD, with the identity of each part of its content.
fn envelope(
    data: &CheckedDataset,
    read: &ReadSources,
    classes: &Classes,
    operands: Option<&Digest>,
) -> Result<CoordinatorDataPlanEnvelope> {
    let plan = plan(data, read)?;
    let relations = data.relations();
    let features = digest("nirs4all.features.1", |hash| {
        hash.count(read.places.len());
        for place in &read.places {
            hash.bytes(&data.source_digest(*place));
        }
        hash.bytes(&[u8::from(read.presence)]);
        hash.opt(operands, |hash, operands| hash.bytes(operands));
    });
    let target = data.target.as_ref().map(|target| {
        digest("nirs4all.target.1", |hash| {
            hash.texts(target.names.iter().map(|name| &**name));
            for (cells, column) in target.columns.iter().zip(&classes.columns) {
                hash.bytes(&cells.digest());
                hash.opt(column.names.as_ref(), |hash, names| {
                    hash.texts(names.iter().map(|name| &**name));
                });
            }
        })
    });
    let envelope = CoordinatorDataPlanEnvelope {
        schema_version: COORDINATOR_DATA_PLAN_ENVELOPE_SCHEMA_VERSION,
        schema_fingerprint: hex(&schema(data, read)?),
        plan_fingerprint: data_plan_fingerprint(&plan).map_err(text)?,
        relation_fingerprint: Some(relations.fingerprint().map_err(text)?),
        data_content_fingerprint: Some(hex(&features)),
        target_content_fingerprint: target.as_ref().map(hex),
        plan,
        coordinator_relations: Some(relations.clone()),
        predict_cohort: None,
        metadata: BTreeMap::new(),
    };
    envelope.validate().map_err(text)?;
    Ok(envelope)
}

/// The identity of what the dataset says of its columns. Its rows are in the relations.
fn schema(data: &Dataset, read: &ReadSources) -> Result<Digest> {
    let sources = read.of(data).into_iter();
    let sources = sources.map(|source| serde_json::to_string(&source.schema()));
    let sources = sources
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(text)?;
    Ok(digest("nirs4all.schema.1", |hash| {
        hash.texts(sources.iter().map(String::as_str));
        hash.bytes(&[u8::from(read.presence)]);
        hash.opt(data.task, |hash, task| hash.text(task.text()));
        hash.opt(data.target.as_ref(), |hash, target| {
            hash.texts(target.names.iter().map(|name| &**name));
        });
    }))
}

fn plan(data: &Dataset, read: &ReadSources) -> Result<DataPlan> {
    let source = SourceId::new(&read.name).map_err(|_| {
        text(DagMlPreflightError::InvalidIdentifier {
            kind: "source id",
            value: read.name.clone(),
        })
    })?;
    let table = RepresentationId::new(REPRESENTATION_TABULAR_NUMERIC).map_err(text)?;
    Ok(DataPlan {
        id: sanitize(&format!("{}_plan", data.name), "plan"),
        steps: vec![DataPlanStep {
            kind: DataPlanStepKind::Materialize,
            source_id: Some(source),
            adapter_id: None,
            input_representation: None,
            output_representation: Some(table.clone()),
            fit_scope: FitScope::Stateless,
            requires_user_choice: false,
            metadata: BTreeMap::new(),
        }],
        output_representation: table,
        issues: Vec::new(),
    })
}

fn hex(digest: &Digest) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}
