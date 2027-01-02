// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Pure logic for `nirs4all-io`.
//!
//! This crate is deliberately independent of file IO, the readers of
//! `nirs4all-formats`, and `nirs4all`. From Formats it uses only the default-signal
//! rule of `nirs4all-formats-core`. It owns the `DatasetSpec` IR, selectors, the
//! convention system, inference over a neutral `FileDescription`/`TableProfile`
//! interface it does not itself populate, alias normalization, validation, and
//! canonical JSON.
//!
//! The facade crate (`nirs4all-io`) owns all file IO and feeds neutral
//! descriptions into this core (D-R4).

pub mod bands;
pub mod canonical_json;
pub mod conventions;
pub mod dataset;
pub mod dataset_item;
pub mod dataset_rows;
pub mod dataset_view;
pub mod file_rows;
pub mod fold_rows;
pub mod infer;
pub mod materialize;
pub mod multimodal_import;
pub mod provider;
pub mod public_dataset;
pub mod pyfmt;
pub mod rectangular_projection;
pub mod repetitions;
pub mod row_settings;
pub mod scan_rows;
pub mod series;
pub mod source_scans;
pub mod spec;
pub mod targets;
pub mod training_record;
pub mod versions;

pub use spec::SpecError;

pub use canonical_json::{canonical_json, CanonicalJsonError};
pub use materialize::{
    ExecutedProjectionIdentityV1, NumericStorage, NumericStorageOptions, PrecisionRecord,
    ASSEMBLED_DATASET_VERSION, DATASET_PACKAGE_VERSION,
};
pub use versions::{
    CANONICAL_JSON_VERSION, CONVENTION_PROFILE_VERSION, DATASET_SPEC_SCHEMA_VERSION,
};
