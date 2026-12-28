# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Target-agnostic DatasetPackage surface for the pyo3 binding."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from ._adapter import _decode_targets, _matrix
from ._native import package_summary

__all__ = [
    "DatasetPackage",
    "PayloadManifest",
    "PayloadManifestEntry",
    "PayloadStorageKind",
    "RowPositionFallback",
    "repr_ids",
]


class repr_ids:
    """Representation-id strings shared by the DatasetPackage surfaces."""

    SIGNAL_1D = "signal_1d"
    SIGNAL_WITH_PROCESSINGS = "signal_with_processings"
    FEATURE_BLOCK_SET = "feature_block_set"
    TARGET_NUMERIC = "target_numeric"
    TARGET_CATEGORICAL = "target_categorical"
    TARGET_NUMERIC_MATRIX = "target_numeric_matrix"
    TARGET_CATEGORICAL_MATRIX = "target_categorical_matrix"
    SAMPLE_METADATA = "sample_metadata"
    GRAY_IMAGE = "gray_image"
    RGB_IMAGE = "rgb_image"
    MC_IMAGE = "mc_image"
    MULTISPECTRAL_IMAGE = "multispectral_image"


class PayloadStorageKind(StrEnum):
    """Where a package payload is stored."""

    INLINE = "inline"
    URI = "uri"


@dataclass(frozen=True)
class PayloadManifestEntry:
    """A bytes-free manifest row for one package payload."""

    id: str
    partition: str
    role: str
    payload_kind: str
    representation_id: str | None
    dtype: str
    shape: list[int]
    axes: list[str]
    content_hash: str
    byte_len: int
    storage: PayloadStorageKind = PayloadStorageKind.INLINE
    uri: str | None = None
    codec: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "partition": self.partition,
            "role": self.role,
            "payload_kind": self.payload_kind,
            "representation_id": self.representation_id,
            "dtype": self.dtype,
            "shape": self.shape,
            "axes": self.axes,
            "content_hash": self.content_hash,
            "byte_len": self.byte_len,
            "storage": self.storage.value,
            "uri": self.uri,
            "codec": self.codec,
        }


@dataclass(frozen=True)
class PayloadManifest:
    """A package payload manifest and its root fingerprint."""

    root: str
    entries: list[PayloadManifestEntry]

    def to_dict(self) -> dict[str, Any]:
        return {"root": self.root, "entries": [entry.to_dict() for entry in self.entries]}


@dataclass(frozen=True)
class RowPositionFallback:
    """Whether sample identity fell back to row position."""

    used: bool
    reason: str
    partitions: list[str]
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "used": self.used,
            "reason": self.reason,
            "partitions": self.partitions,
            "fingerprint": self.fingerprint,
        }


@dataclass
class _PartitionBlock:
    n_samples: int
    source_ids: list[str]
    X: list[np.ndarray]
    feature_headers: list[list[str]]
    header_units: list[str]
    signal_types: list[str | None]
    y: np.ndarray | None
    y_headers: list[str]
    y_categorical: dict[str, Any]
    metadata: pd.DataFrame | None
    weights: np.ndarray | None
    weights_header: str | None
    processings: list[list[tuple[str, np.ndarray]]]


@dataclass
class _AssembledDataset:
    name: str
    task_type: str
    signal_type: str
    n_sources: int
    blocks: dict[str, _PartitionBlock]
    folds: list[tuple[list[int], list[int]]]
    fold_provenance: list[dict[str, list[str]]]
    identity: dict[str, Any]
    repetition: str | None
    aggregate: dict[str, Any] | None


class DatasetPackage:
    """Target-agnostic package built from the native full assembled export.

    The pyo3 binding does not reimplement resolving, loading or joining. It asks
    the Rust core for ``assembled_full`` and wraps that result with the same
    public helper names as the Python MVP package API.
    """

    def __init__(self, full: dict[str, Any]) -> None:
        self._summary = package_summary(full)
        self._full = full
        self.name = str(full.get("name") or "dataset")
        self.task_type = str(full.get("task_type") or "auto")
        self.signal_type = str(full.get("signal_type") or "auto")
        self.n_sources = int(full.get("n_sources") or 0)
        self.repetition = full.get("repetition")
        self.aggregate = full.get("aggregate")
        self.folds = [(list(train), list(val)) for train, val in full.get("folds", [])]
        self.fold_provenance = [dict(fold) for fold in full.get("fold_provenance", [])]
        identity = full.get("identity") or {}
        self.identity = dict(identity.get("provenance") or {})
        self.row_position_fallback = RowPositionFallback(**self.to_summary_dict()["identity"]["row_position_fallback"])
        # What the loader saw in the files, by source: removed columns, a text among the spectra, a first row that looks like a sample.
        self.findings: dict[str, dict[str, Any]] = dict(full.get("findings") or {})

    def manifest(self) -> PayloadManifest:
        manifest = self.to_summary_dict()["manifest"]
        entries = [PayloadManifestEntry(**{**row, "storage": PayloadStorageKind(row["storage"])})
                   for row in manifest["entries"]]
        return PayloadManifest(root=manifest["root"], entries=entries)

    def to_summary_dict(self) -> dict[str, Any]:
        return json.loads(self._summary)

    def to_canonical_summary(self) -> str:
        return self._summary

    def to_assembled(self) -> _AssembledDataset:
        blocks = {
            str(partition): _block_from_full(block)
            for partition in self._full["partition_order"]
            for block in [self._full["blocks"][partition]]
        }
        return _AssembledDataset(
            name=self.name,
            task_type=self.task_type,
            signal_type=self.signal_type,
            n_sources=self.n_sources,
            blocks=blocks,
            folds=self.folds,
            fold_provenance=self.fold_provenance,
            identity=self.identity,
            repetition=self.repetition,
            aggregate=self.aggregate,
        )


def _frame(meta: dict[str, Any] | None) -> pd.DataFrame | None:
    if meta is None:
        return None
    if any(len(column["values"]) != meta["n_rows"] for column in meta.get("columns", [])):
        raise ValueError("Package metadata rows differ from declared row count")
    return pd.DataFrame({str(column["name"]): pd.Series(column["values"], dtype=object) for column in meta.get("columns", [])}, index=range(meta["n_rows"]))


def _block_from_full(block: dict[str, Any]) -> _PartitionBlock:
    return _PartitionBlock(
        n_samples=int(block.get("n_samples") or 0),
        source_ids=list(block.get("source_ids") or []),
        X=[_matrix(matrix) for matrix in block.get("x") or []],
        feature_headers=[list(headers) for headers in block.get("feature_headers", [])],
        header_units=list(block.get("header_units", [])),
        signal_types=list(block.get("signal_types", [])),
        y=_decode_targets(block["y"]) if block.get("y") is not None else None,
        y_headers=list(block.get("y_headers", [])),
        y_categorical=dict(block.get("y_categorical") or {}),
        metadata=_frame(block.get("metadata")),
        weights=_matrix(block["weights"]).reshape(-1) if block.get("weights") is not None else None,
        weights_header=block.get("weights_header"),
        processings=[
            [(str(item.get("name")), _matrix(item["matrix"])) for item in source_processings]
            for source_processings in block.get("processings", [])
        ],
    )
