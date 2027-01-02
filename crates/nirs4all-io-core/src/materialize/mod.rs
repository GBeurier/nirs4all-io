// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Materialization core: the fs-free assembly layer.
//!
//! The typed frame, relational join engine, fold parser, the pure CSV-from-bytes
//! decoder, and the dataset assembler all live here so they are reachable from
//! the WASM binding (which depends on this pure core only). The facade
//! (`nirs4all-io`) owns the file IO — path resolution, byte reads, gzip/zip
//! decompression, index-file and fold-file reads — and delegates to
//! [`assemble_in_memory`] so a single assembly core backs both paths (D-R4 / D-R7).

pub mod arrays;
pub mod assemble;
pub mod envi;
pub mod envi_region;
pub mod filters;
pub mod folds;
pub mod frame;
mod full_wire;
pub mod hyperspectral;
pub mod join;
pub mod loaders;
pub mod numeric;
pub mod package;
pub mod projection;
mod text_options;
pub use numeric::{NumericStorage, NumericStorageOptions, PrecisionOrigin, PrecisionRecord};
pub use projection::{ExecutedProjectionIdentityV1, EXECUTED_PROJECTION_PROFILE};

pub use assemble::{
    assemble_in_memory, assemble_in_memory_with_storage,
    assemble_in_memory_with_storage_and_tabular_limits, assemble_in_memory_with_tabular_limits,
    read_metadata, AssembledDataset, FoldProvenance, IdentityProvenance, InMemorySource,
    PartitionBlock, SourcePayload, ASSEMBLED_DATASET_VERSION,
};
pub use folds::{parse_fold_str, Fold, FoldFile, FoldSamples};
pub use frame::{Cell, Column, Frame, Matrix};
pub use join::{concat_features, concat_samples, join_tables, merge_by_key, JoinAudit};
pub use loaders::{
    apply_na_policy, effective_params, read_table_bytes, read_table_bytes_with_limits, LoadedTable,
    TabularReadLimits,
};
pub use package::{
    package_in_memory_with_storage_and_tabular_limits, repr_ids, DatasetPackage, FeatureMatrix,
    GenotypeMatrix, MaskBlock, MetadataTable, NdTensor, PackagePartition, PayloadBlock,
    PayloadManifest, PayloadManifestEntry, PayloadStorageKind, RowPositionFallback, SequenceBlock,
    SpectralRecordSet, TargetTable, UriRef, WeightsVector, DATASET_PACKAGE_VERSION,
};

pub(crate) fn portable_input(name: &str) -> bool {
    !name.contains(['\\', ':', '\0'])
        && name
            .split('/')
            .all(|part| !matches!(part, "" | "." | "..") && part.trim() == part)
}
