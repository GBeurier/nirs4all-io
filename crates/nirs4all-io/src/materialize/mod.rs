// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Materialization — the facade's filesystem entry.
//!
//! The assembly core (frame, join, fold parser, the pure CSV decoder, and the
//! assembler itself) moved into `nirs4all-io-core::materialize` so the WASM
//! binding can reach it. This module keeps the file IO: `read_table` (read +
//! gzip/zip + delegate to the core decoder), `parse_fold_file`, and the
//! `assemble(spec, base_dir)` wrapper that gathers inputs from disk then calls
//! the shared fs-free core. The moved types are re-exported here so downstream
//! (`nirs4all-io-dagml`, capi, cli, python binding) compiles unchanged.

mod archive;
pub mod assemble;
#[cfg(not(target_arch = "wasm32"))]
pub mod envi;
pub mod folds;
pub mod frame;
pub mod hyperspectral;
pub mod join;
pub mod limits;
pub mod loaders;

pub use assemble::{
    assemble, assemble_with_limits, assemble_with_limits_and_storage, assemble_with_storage,
    package_with_limits_and_storage, AssembledDataset, FoldProvenance, IdentityProvenance,
    PartitionBlock, ASSEMBLED_DATASET_VERSION,
};
#[cfg(not(target_arch = "wasm32"))]
pub use envi::{
    read_envi_cube_region, read_envi_regions, CubeWindow, EnviCubeDType, EnviCubeRegion,
    EnviRegionSource, EnviSampleRegion,
};
pub use folds::{fold_file_format, parse_fold_file, Fold, FoldFile, FoldSamples};
pub use frame::{Cell, Column, Frame, Matrix};
pub use hyperspectral::{HyperspectralCubeDType, HyperspectralCubeRegion, HyperspectralProfile};
pub use join::{concat_features, concat_samples, join_tables, merge_by_key, JoinAudit};
pub use limits::LoadLimits;
pub use loaders::{effective_params, read_table, LoadedTable};

pub use nirs4all_io_core::materialize::{
    DatasetPackage, ExecutedProjectionIdentityV1, NumericStorage, NumericStorageOptions,
    PrecisionOrigin, PrecisionRecord, DATASET_PACKAGE_VERSION, EXECUTED_PROJECTION_PROFILE,
};
