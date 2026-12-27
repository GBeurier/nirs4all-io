# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""nirs4all-io: assemble arbitrary user inputs into a pipeline dataset.

Pipeline: **Resolve -> Infer -> Configure -> Materialize**.

- ``DatasetSpec``  -- the canonical, serializable configuration IR (Appendix E).
- ``DatasetPlan``  -- a confidence-scored recommendation produced by ``infer``.
- ``infer(input)`` -- inspect any input and propose a ``DatasetPlan``.
- ``load(input)``  -- materialize a spec/plan/input into an assembled dataset (default) or a package.
- ``to_dataset_package(input)`` -- materialize into the v4 target-agnostic package
  (exact F64 execution IR; optional per-role ``features``/``targets``/``weights`` storage requests).

This package is **self-contained**: it never imports ``nirs4all``. The published
wheel builds the ``SpectroDataset`` of the SDK.
"""

from ._version import __version__
from .api import describe_dataset_package, load, to_dataset_package, to_spec
from .infer import DatasetPlan, describe, infer
from .materialize.assemble import AssembledDataset
from .materialize.numeric import NumericContractError, NumericStorageOptions
from .materialize.package import DatasetPackage
from .multimodal import MultimodalDataset, TensorSource
from .provider import DataProvider, ProviderBatches
from .public_package import (
    dense_dataset_package,
    dense_dataset_package_with_storage,
    masked_matrix_dataset_package,
    masked_matrix_dataset_package_with_storage,
    matrix_dataset_package,
    matrix_dataset_package_with_storage,
)
from .ragged import RaggedSeriesBatch, RaggedSeriesSource
from .spec import DatasetSpec, SpecError

__all__ = [
    "__version__",
    "load",
    "infer",
    "to_spec",
    "to_dataset_package",
    "describe_dataset_package",
    "describe",
    "DatasetSpec",
    "DatasetPlan",
    "AssembledDataset",
    "DatasetPackage",
    "NumericContractError",
    "dense_dataset_package",
    "dense_dataset_package_with_storage",
    "masked_matrix_dataset_package",
    "masked_matrix_dataset_package_with_storage",
    "matrix_dataset_package",
    "matrix_dataset_package_with_storage",
    "NumericStorageOptions",
    "MultimodalDataset",
    "TensorSource",
    "DataProvider",
    "ProviderBatches",
    "RaggedSeriesBatch",
    "RaggedSeriesSource",
    "SpecError",
]
