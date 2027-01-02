// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! One typed dataset for files, arrays and JSON. It is checked once, and every run reads it.
mod append;
mod bands;
mod build;
mod check;
mod check_rows;
mod check_source;
mod from_frame;
mod given;
mod given_folds;
mod given_labels;
mod given_target;
mod identity;
mod metadata;
mod record;
mod record_cells;
mod record_source;
mod record_write;
mod relations;
mod repetitions;
mod rows;
mod scans;
mod series;
mod source;
mod source_schema;
mod target;
#[cfg(test)]
mod testing;
mod types;
mod view;

pub use append::Appended;
pub use bands::{
    band_positions, bands_in, in_unit, partition_columns, training_columns, unchecked_bands,
    undeclared_positions, written_unit, FileBands,
};
pub use check::{align, CheckedDataset};
pub use from_frame::DatasetFrame;
pub(crate) use given::{as_is, one_kind, Read};
pub use given::{GivenFold, GivenGroups, GivenPartitions, GivenRows, GivenSource};
pub use identity::CONTENT_PROFILE;
pub use metadata::{name_samples, Selector};
pub(crate) use record::fold_repetition;
pub use repetitions::{first_scan_name, Reshaped};
pub use scans::{Join, Repetitions, ScanTable, Weight, SAMPLE};
pub use series::PackedSeries;
pub use source::{matrix_of, Joined};
pub use source_schema::{compatible_schemas, SourceSchema};
pub use target::{ClassColumn, Classes, TargetNames, UndeclaredTask};
pub use types::*;
pub use view::{dataset_view, signal_request, signal_result, DatasetView, Message};
