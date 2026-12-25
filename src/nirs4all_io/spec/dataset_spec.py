# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""The canonical, serializable ``DatasetSpec`` IR (Appendix E).

A ``DatasetSpec`` is the single source of truth the materializers consume. It is
JSON/YAML-authorable; on input an alias normalizer (:mod:`nirs4all_io.spec.normalize`)
maps legacy/synonym keys onto these canonical fields, and :mod:`nirs4all_io.spec.validate`
checks structural invariants. Identity (``sample_index``) is kept distinct from
per-source alignment keys (``SourceSpec.key``) and relational join keys (``JoinSpec``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .. import strict_json
from .enums import (
    AggregateMethod,
    Cardinality,
    CategoricalMode,
    Coverage,
    FillMethod,
    FoldFormat,
    HeaderUnit,
    MergeMode,
    Modality,
    NaPolicy,
    Partition,
    PartitionBy,
    Role,
    SampleIndexBy,
    SignalType,
    SourceKind,
    SpecError,
    TaskType,
    UnknownPolicy,
)
from .selectors import Selector, parse_selector

SCHEMA_VERSION = 1


def _get(d: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d:
            return d[k]
    return default


def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None and v != [] and v != {}}


# --------------------------------------------------------------------------- #
# Loading params (A.12 — precedence file > partition > global)                #
# --------------------------------------------------------------------------- #
@dataclass
class NaConfig:
    policy: NaPolicy = NaPolicy.AUTO
    fill_method: FillMethod | None = None
    fill_value: Any = None
    fill_per_column: bool = True  # matches nirs4all NAFillConfig.per_column default

    @classmethod
    def from_dict(cls, d: dict | None) -> NaConfig:
        if not d:
            return cls()
        fill = d.get("fill") or {}
        return cls(
            policy=NaPolicy.coerce(d.get("policy", "auto"), field="na.policy"),
            fill_method=FillMethod.coerce(fill["method"], field="na.fill.method") if fill.get("method") else None,
            fill_value=fill.get("fill_value"),
            fill_per_column=bool(fill.get("per_column", True)),
        )

    @classmethod
    def from_params(cls, params: dict) -> NaConfig:
        """Read ``na``, its short form ``na: <policy>``, or ``na_policy`` with ``na_fill_config``.

        The short forms are SDK names: a value that IO does not apply (``mean``)
        leaves the default policy, which refuses a missing cell.
        """
        na = params.get("na")
        if na is not None and not isinstance(na, str):
            return cls.from_dict(na)
        short = {"policy": na} if na is not None else {"policy": params.get("na_policy"), "fill": params.get("na_fill_config")}
        try:
            return cls.from_dict({name: value for name, value in short.items() if value is not None})
        except SpecError:
            return cls()

    def to_dict(self) -> dict:
        out: dict = {"policy": self.policy.value}
        fill = _drop_none({"method": self.fill_method.value if self.fill_method else None, "fill_value": self.fill_value, "per_column": self.fill_per_column or None})
        if fill:
            out["fill"] = fill
        return out


# Options that choose a part of a file: read in ``format`` and beside it.
_TABLE_KEYS = "sheet_name member usecols columns skiprows key variable allow_pickle"
_LOADING_KEYS = "delimiter decimal_separator decimal has_header header header_unit signal_type encoding na na_policy na_fill_config na_values keep_default_na categorical format"
# Accepted without effect: an SDK option (classes are always encoded), what the inference of decoded records notes, and what the shared ingestion vectors keep.
_INERT_KEYS = "categorical_mode"
_INERT_FORMAT_KEYS = "decoded_records decoded_formats format na_values keep_default_na na_filter"


def _refuse_unknown_keys(scope: str, params: dict, known: str, inert: str) -> None:
    """Refuse a parameter that no reader knows, instead of leaving it out."""
    known = f"{known} {_TABLE_KEYS}"
    for key, value in params.items():
        # every reader looks for missing values, as ``na_filter: true`` asks
        if value is not None and key not in f"{known} {inert}".split() and not (key == "na_filter" and value is True):
            raise SpecError(f"{scope}.{key} is not a supported loading parameter; supported: {known}")


def _header_flag(field: str, value: Any) -> bool | None:
    """Read whether the first row is a header: true or false, 1 or 0, or a YAML word.

    A number in ``header`` is the row of the header, as in pandas: 0 is the first row.
    """
    if value is None or isinstance(value, bool):
        return value
    flags: dict[Any, bool] = {"true": True, "yes": True, "on": True, "false": False, "no": False, "off": False}
    numbers = {0: False, 1: True} if field == "params.has_header" else {0: True}
    flag = numbers.get(value) if isinstance(value, int) else flags.get(value.lower()) if isinstance(value, str) else None
    if flag is None:
        raise SpecError(f"{field}: {value!r} is not supported; declare params.has_header as true (the first row is the header) or false")
    return flag


@dataclass
class FormatParams:
    """Format-specific knobs (sheet, usecols, npz key, archive member, ...)."""

    values: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_params(cls, params: dict) -> FormatParams:
        """Read ``format``; the SDK writes the same options beside it."""
        values = dict(params.get("format") or {})
        for name in _TABLE_KEYS.split():
            if params.get(name) is not None:
                values.setdefault(name, params[name])
        return cls(values=values)

    def to_dict(self) -> dict:
        return dict(self.values)


def _missing_value_tokens(value: Any) -> list[str] | None:
    """Read ``na_values``: one missing-value marker or a list of them; a number is kept as its text."""
    if value is None:
        return None
    markers = value if isinstance(value, list) else [value]
    if any(isinstance(marker, bool) or not isinstance(marker, (str, int, float)) for marker in markers):
        raise SpecError(f"params.na_values must be a text, a number or a list of them, got {value!r}")
    return [str(marker) for marker in markers]


def _optional_bool(value: Any, field: str) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise SpecError(f"{field} must be true or false")
    return value


@dataclass
class LoadingParams:
    delimiter: str | None = None
    decimal_separator: str | None = None
    has_header: bool | None = None
    header_unit: HeaderUnit | None = None
    signal_type: SignalType | None = None
    encoding: str | None = None
    na: NaConfig = field(default_factory=NaConfig)
    na_values: list[str] | None = None  # markers of a missing cell, added to the built-in vocabulary
    keep_default_na: bool | None = None  # False keeps the built-in vocabulary (``NA``, ``null``, ...) as text
    categorical: CategoricalMode | None = None
    format: FormatParams = field(default_factory=FormatParams)

    @classmethod
    def from_dict(cls, d: dict | None) -> LoadingParams:
        if not d:  # also ``[]``: R writes an empty ``list()`` that way
            return cls()
        if isinstance(d, list):
            raise SpecError("params must be a mapping, or a list with one mapping for each feature file")
        _refuse_unknown_keys("params", d, _LOADING_KEYS, _INERT_KEYS)
        fmt = FormatParams.from_params(d)
        _refuse_unknown_keys("params.format", fmt.values, "header signal", _INERT_FORMAT_KEYS)
        flags = [_header_flag("params.has_header", d.get("has_header"))]
        # As in pandas, a null ``header`` declares a file without one.
        flags += [_header_flag(field, block["header"]) or False for field, block in (("params.header", d), ("params.format.header", fmt.values)) if "header" in block]
        return cls(
            delimiter=d.get("delimiter"),
            decimal_separator=_get(d, "decimal_separator", "decimal"),
            has_header=next((flag for flag in flags if flag is not None), None),
            header_unit=HeaderUnit.coerce(d["header_unit"], field="params.header_unit") if d.get("header_unit") is not None else None,
            signal_type=SignalType.coerce(d["signal_type"], field="params.signal_type") if d.get("signal_type") is not None else None,
            encoding=d.get("encoding"),
            na=NaConfig.from_params(d),
            na_values=_missing_value_tokens(d.get("na_values")),
            keep_default_na=_optional_bool(d.get("keep_default_na"), "params.keep_default_na"),
            categorical=CategoricalMode.coerce(d["categorical"], field="params.categorical") if d.get("categorical") is not None else None,
            format=fmt,
        )

    def to_dict(self) -> dict:
        out = _drop_none(
            {
                "delimiter": self.delimiter,
                "decimal_separator": self.decimal_separator,
                "has_header": self.has_header,
                "header_unit": self.header_unit.value if self.header_unit else None,
                "signal_type": self.signal_type.value if self.signal_type else None,
                "encoding": self.encoding,
                "categorical": self.categorical.value if self.categorical else None,
            }
        )
        na = self.na.to_dict()
        if na.get("policy") != "auto" or na.get("fill"):
            out["na"] = na
        if self.na_values is not None:
            out["na_values"] = list(self.na_values)
        if self.keep_default_na is not None:
            out["keep_default_na"] = self.keep_default_na
        fmt = self.format.to_dict()
        if fmt:
            out["format"] = fmt
        return out


# --------------------------------------------------------------------------- #
# Column roles (E.1) and joins (E.2)                                          #
# --------------------------------------------------------------------------- #
def _coerce_column_role(value: Any, *, field: str) -> Role:
    """Coerce a *column* role; ``mixed`` is a source-level role only (Codex)."""
    role = Role.coerce(value, field=field)
    if role is Role.MIXED:
        raise SpecError(f"{field}: 'mixed' is a source-level role, not a column role")
    return role


@dataclass
class ColumnRole:
    role: Role
    select: Selector

    @classmethod
    def from_dict(cls, d: dict) -> ColumnRole:
        if "role" not in d or "select" not in d:
            raise SpecError(f"column-role entry needs 'role' and 'select': {d!r}")
        return cls(role=_coerce_column_role(d["role"], field="columns[].role"), select=parse_selector(d["select"]))

    def to_dict(self) -> dict:
        return {"role": self.role.value, "select": self.select.to_spec()}


def parse_columns(value: Any) -> tuple[list[ColumnRole], bool]:
    """Parse the ``columns`` field. Returns (ordered roles, came_from_map)."""
    if value is None:
        return [], False
    if isinstance(value, list):
        return [ColumnRole.from_dict(item) for item in value], False
    if isinstance(value, dict):
        # map shorthand {role: selector, ...}; only valid when disjoint (validated later)
        roles = [ColumnRole(role=_coerce_column_role(role, field="columns key"), select=parse_selector(sel)) for role, sel in value.items()]
        return roles, True
    raise SpecError(f"'columns' must be a list or a map, got {type(value).__name__}")


@dataclass
class JoinSpec:
    left: str | None
    right: str
    left_on: str | list[str] | None
    right_on: str | list[str] | None
    cardinality: Cardinality = Cardinality.ONE_TO_ONE
    coverage: Coverage = Coverage.COMPLETE

    @classmethod
    def from_dict(cls, d: dict, *, this_source: str | None = None) -> JoinSpec:
        # `how` is an accepted alias for `cardinality` in both forms; the shorthand
        # is detected by `to` only (`{to, on, how}` == {right:to, left_on/right_on:on}).
        cardinality = Cardinality.coerce(d.get("cardinality", d.get("how", "1:1")), field="join.cardinality")
        coverage = Coverage.coerce(d.get("coverage", "complete"), field="join.coverage")
        if "to" in d:
            on = d.get("on")
            return cls(left=d.get("left", this_source), right=d["to"], left_on=d.get("left_on", on), right_on=d.get("right_on", on), cardinality=cardinality, coverage=coverage)
        if "right" not in d:
            raise SpecError(f"join needs 'right' (or shorthand 'to'): {d!r}")
        return cls(left=d.get("left", this_source), right=d["right"], left_on=d.get("left_on"), right_on=d.get("right_on"), cardinality=cardinality, coverage=coverage)

    def to_dict(self) -> dict:
        return _drop_none(
            {
                "left": self.left,
                "right": self.right,
                "left_on": self.left_on,
                "right_on": self.right_on,
                "cardinality": self.cardinality.value,
                "coverage": self.coverage.value,
            }
        )


# --------------------------------------------------------------------------- #
# Source (A.6 multi-source)                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class VariationSpec:
    """A pre-computed preprocessing variant of a feature source.

    The file(s) hold the same samples (in the same row order) as the parent
    source, transformed by an external preprocessing (e.g. SNV, MSC pre-applied
    in a vendor tool). At load time, each variation becomes a named *processing*
    on the parent SpectroDataset source -- i.e. ``ds.add_features(variation_array,
    ["<name>"], source=<src_idx>)``. Variations are not augmentations and not
    repetitions: they are alternative views of the same samples.

    Same column count as the parent feature block (the variation's role-selected
    columns); same row count as the parent source. Joins that reorder the
    parent's rows propagate to variations automatically (rows are tracked by a
    per-source positional index).
    """

    name: str
    input: Any = None  # path | glob | [paths]
    params: LoadingParams = field(default_factory=LoadingParams)

    @classmethod
    def from_dict(cls, d: dict) -> VariationSpec:
        if "name" not in d:
            raise SpecError(f"variation needs a 'name': {d!r}")
        if d.get("input") is None:
            raise SpecError(f"variation '{d['name']}': 'input' is required")
        return cls(name=str(d["name"]), input=d.get("input"), params=LoadingParams.from_dict(d.get("params")))

    def to_dict(self) -> dict:
        out: dict = {"name": self.name, "input": self.input}
        params = self.params.to_dict()
        if params:
            out["params"] = params
        return out


@dataclass
class SourceSpec:
    id: str
    role: Role = Role.FEATURES
    kind: SourceKind = SourceKind.TABLE
    modality: Modality | None = None
    input: Any = None  # path | glob | [paths] | {"array": ...} | {"record_set": ...} | {"spectrodataset": ...}
    merge: MergeMode = MergeMode.NONE
    partition: Partition | None = None
    key: str | list[str] | None = None  # alignment key(s); virtual key e.g. "filename_stem"
    columns: list[ColumnRole] = field(default_factory=list)
    strict_columns: bool = True
    columns_from_map: bool = False
    join: JoinSpec | None = None
    params: LoadingParams = field(default_factory=LoadingParams)
    # Pre-computed preprocessing variants attached to this (feature) source --
    # one named *processing* per variation in the resulting SpectroDataset.
    variations: list[VariationSpec] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> SourceSpec:
        if "id" not in d:
            raise SpecError(f"each source needs an 'id': {d!r}")
        columns, from_map = parse_columns(d.get("columns"))
        join = JoinSpec.from_dict(d["join"], this_source=d["id"]) if d.get("join") else None
        # When per-column roles are declared but no source role is given, the
        # source role is 'mixed' (roles come from columns) -- so a metadata
        # lookup with `columns:[{role:metadata,...}]` does not silently become
        # `features` on round-trip (Codex foundation review).
        default_role = "mixed" if (columns and "role" not in d) else "features"
        return cls(
            id=str(d["id"]),
            role=Role.coerce(d.get("role", default_role), field=f"source[{d['id']}].role"),
            kind=SourceKind.coerce(d.get("kind", "table"), field=f"source[{d['id']}].kind"),
            modality=Modality.coerce(d["modality"], field="modality") if d.get("modality") else None,
            input=d.get("input"),
            merge=MergeMode.coerce(d.get("merge", "none"), field="merge"),
            partition=Partition.coerce(d["partition"], field="partition") if d.get("partition") else None,
            key=d.get("key"),
            columns=columns,
            strict_columns=bool(d.get("strict_columns", True)),
            columns_from_map=from_map,
            join=join,
            params=LoadingParams.from_dict(d.get("params")),
            variations=[VariationSpec.from_dict(v) for v in d.get("variations", [])],
        )

    def to_dict(self) -> dict:
        out: dict = {"id": self.id, "role": self.role.value}
        if self.kind != SourceKind.TABLE:
            out["kind"] = self.kind.value
        if self.modality:
            out["modality"] = self.modality.value
        if self.input is not None:
            out["input"] = self.input
        if self.merge != MergeMode.NONE:
            out["merge"] = self.merge.value
        if self.partition:
            out["partition"] = self.partition.value
        if self.key is not None:
            out["key"] = self.key
        if self.columns:
            if self.columns_from_map:
                out["columns"] = {c.role.value: c.select.to_spec() for c in self.columns}
            else:
                out["columns"] = [c.to_dict() for c in self.columns]
        if not self.strict_columns:
            out["strict_columns"] = False
        if self.join:
            out["join"] = self.join.to_dict()
        params = self.params.to_dict()
        if params:
            out["params"] = params
        if self.variations:
            out["variations"] = [v.to_dict() for v in self.variations]
        return out


# --------------------------------------------------------------------------- #
# Identity, partitions, folds, aggregation, validation                        #
# --------------------------------------------------------------------------- #
def _column_name(value: object, key: str) -> str | None:
    if value is None or isinstance(value, str):
        return value
    raise SpecError(f"{key} must be the name of a column, got {type(value).__name__}")


@dataclass
class SampleIndex:
    by: SampleIndexBy = SampleIndexBy.ROW
    key: str | list[str] | None = None
    observation_id: str | None = None
    repetition_id: str | None = None
    group_id: str | None = None
    # derive `key` by stripping a replicate-suffix regex from another column
    # (e.g. from "filename_stem": mango_001_a -> mango_001) -- vendor replicates.
    derive_from: str | None = None
    derive_pattern: str | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> SampleIndex:
        if not d:
            return cls()
        derive = d.get("derive") or {}
        return cls(
            by=SampleIndexBy.coerce(d.get("by", "row"), field="sample_index.by"),
            key=d.get("key"),
            observation_id=_column_name(d.get("observation_id"), "sample_index.observation_id"),
            repetition_id=_column_name(d.get("repetition_id"), "sample_index.repetition_id"),
            group_id=_column_name(d.get("group_id"), "sample_index.group_id"),
            derive_from=derive.get("from"),
            derive_pattern=derive.get("strip_suffix"),
        )

    def to_dict(self) -> dict:
        out = _drop_none(
            {
                "by": self.by.value,
                "key": self.key,
                "observation_id": self.observation_id,
                "repetition_id": self.repetition_id,
                "group_id": self.group_id,
            }
        )
        if self.derive_from:
            out["derive"] = {"from": self.derive_from, "strip_suffix": self.derive_pattern}
        return out


@dataclass
class PartitionsSpec:
    by: PartitionBy | None = None
    column: str | None = None
    train_values: list[Any] = field(default_factory=list)
    test_values: list[Any] = field(default_factory=list)
    val_values: list[Any] = field(default_factory=list)
    predict_values: list[Any] = field(default_factory=list)
    unknown_policy: UnknownPolicy = UnknownPolicy.TRAIN
    # For `by: index`: row-index lists per partition (deterministic by construction).
    train: Any = None
    test: Any = None
    val: Any = None
    predict: Any = None
    # For `by: index_file`: paths to files containing one row-index per line (CSV/TXT/JSON).
    train_file: str | None = None
    test_file: str | None = None
    val_file: str | None = None
    predict_file: str | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> PartitionsSpec | None:
        if d is None:
            return None
        if not isinstance(d, Mapping):
            raise SpecError("partitions must be a mapping")
        allowed = {"by", "column", "train_values", "test_values", "val_values", "predict_values", "unknown_policy",
                   "train", "test", "val", "predict", "train_file", "test_file", "val_file", "predict_file"}
        unknown = sorted(set(d) - allowed, key=str)
        if unknown:
            raise SpecError(f"partitions: unknown keys {unknown!r}")
        for key in ("train_values", "test_values", "val_values", "predict_values"):
            if key in d and not isinstance(d[key], list):
                raise SpecError(f"partitions.{key} must be an array")
        if not d:
            return None
        by = PartitionBy.coerce(d["by"], field="partitions.by") if d.get("by") else None
        declarations = {
            PartitionBy.COLUMN: {"column", "train_values", "test_values", "val_values", "predict_values", "unknown_policy"},
            PartitionBy.INDEX: {"train", "test", "val", "predict"},
            PartitionBy.INDEX_FILE: {"train_file", "test_file", "val_file", "predict_file"},
        }.get(by or PartitionBy.FILES, set())
        for key, value in d.items():
            if key != "by" and key not in declarations and value is not None and value != "" and value != [] and value != {}:
                raise SpecError(f"partitions.{key} is not applicable to by='{by.value if by else 'absent'}'")
        return cls(
            by=by,
            column=d.get("column"),
            train_values=list(d.get("train_values", [])),
            test_values=list(d.get("test_values", [])),
            val_values=list(d.get("val_values", [])),
            predict_values=list(d.get("predict_values", [])),
            unknown_policy=UnknownPolicy.coerce(d.get("unknown_policy", "train"), field="partitions.unknown_policy"),
            train=d.get("train"),
            test=d.get("test"),
            val=d.get("val"),
            predict=d.get("predict"),
            train_file=d.get("train_file"),
            test_file=d.get("test_file"),
            val_file=d.get("val_file"),
            predict_file=d.get("predict_file"),
        )

    def validate_column_values(self) -> None:
        owners: dict[str, str] = {}
        for name in ("train_values", "test_values", "val_values", "predict_values"):
            for value in getattr(self, name):
                if not isinstance(value, (str, int, float)) or (isinstance(value, float) and not math.isfinite(value)):
                    raise SpecError(f"partitions.{name}: labels must be strings, finite numbers or bools")
                normalized = str(value).lower()
                first = owners.setdefault(normalized, name)
                if first != name:
                    raise SpecError(f"partitions: value {normalized!r} appears in both '{first}' and '{name}'")

    def to_dict(self) -> dict:
        return _drop_none(
            {
                "by": self.by.value if self.by else None,
                "column": self.column,
                "train_values": self.train_values,
                "test_values": self.test_values,
                "val_values": self.val_values,
                "predict_values": self.predict_values,
                "unknown_policy": self.unknown_policy.value if self.unknown_policy != UnknownPolicy.TRAIN else None,
                "train": self.train,
                "test": self.test,
                "val": self.val,
                "predict": self.predict,
                "train_file": self.train_file,
                "test_file": self.test_file,
                "val_file": self.val_file,
                "predict_file": self.predict_file,
            }
        )


@dataclass
class FoldsSpec:
    inline: list[dict[str, Any]] = field(default_factory=list)
    file: str | None = None
    format: FoldFormat = FoldFormat.AUTO
    column: str | None = None

    @classmethod
    def from_dict(cls, d: dict | None) -> FoldsSpec | None:
        if not d:
            return None
        if "inline" in d and not isinstance(d["inline"], list):
            raise SpecError("folds.inline must be an array")
        return cls(
            inline=list(d.get("inline", [])),
            file=d.get("file"),
            format=FoldFormat.coerce(d.get("format", "auto"), field="folds.format"),
            column=d.get("column"),
        )

    def to_dict(self) -> dict:
        out = _drop_none({"inline": self.inline, "file": self.file, "column": self.column})
        if self.file and self.format != FoldFormat.AUTO:
            out["format"] = self.format.value
        return out


def outlier_threshold_number(value: Any) -> float:
    """A PRESENT ``aggregate.outlier_threshold``: a finite JSON number (bool, string, null and nonfinite refuse).

    The one validation seam shared by the typed spec reader and the package wire reader; no range or
    scientific policy is added.
    """
    if type(value) not in (int, float):
        raise SpecError("aggregate.outlier_threshold must be a finite JSON number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise SpecError("aggregate.outlier_threshold must be a finite JSON number")
    return number


@dataclass
class AggregateSpec:
    by: str | None = None
    method: AggregateMethod = AggregateMethod.MEAN
    exclude_outliers: bool = False
    outlier_threshold: float = 0.95

    @classmethod
    def from_dict(cls, d: dict | None) -> AggregateSpec | None:
        if d is None:
            return None  # only an absent/null block is "no aggregation"; an empty object is a present block with the defaults
        if not isinstance(d, dict):
            raise SpecError("aggregate must be an object")
        unknown = [key for key in d if key not in {"by", "method", "exclude_outliers", "outlier_threshold"}]
        if unknown:
            raise SpecError(f"aggregate: unknown key '{unknown[0]}'; write {{\"by\": a column, \"method\": \"mean\"}}")
        return cls(
            by=None if isinstance(d.get("by"), bool) else _column_name(d.get("by"), "aggregate.by"),  # ``true``: by the target value
            method=AggregateMethod.coerce(d.get("method", "mean"), field="aggregate.method"),
            exclude_outliers=bool(d.get("exclude_outliers", False)),
            outlier_threshold=outlier_threshold_number(d["outlier_threshold"]) if "outlier_threshold" in d else 0.95,
        )

    def to_dict(self) -> dict:
        out: dict = {"by": self.by, "method": self.method.value}
        if self.exclude_outliers:
            out["exclude_outliers"] = True
            out["outlier_threshold"] = self.outlier_threshold
        return _drop_none(out)


@dataclass
class ValidationSpec:
    check_file_existence: bool = True
    allow_train_only: bool = True
    allow_test_only: bool = True

    @classmethod
    def from_dict(cls, d: dict | None) -> ValidationSpec:
        if not d:
            return cls()
        return cls(
            check_file_existence=bool(d.get("check_file_existence", True)),
            allow_train_only=bool(d.get("allow_train_only", True)),
            allow_test_only=bool(d.get("allow_test_only", True)),
        )

    def to_dict(self) -> dict:
        out: dict = {}
        if not self.check_file_existence:
            out["check_file_existence"] = False
        if not self.allow_train_only:
            out["allow_train_only"] = False
        if not self.allow_test_only:
            out["allow_test_only"] = False
        return out


# --------------------------------------------------------------------------- #
# Top-level spec                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class DatasetSpec:
    schema_version: int = SCHEMA_VERSION
    name: str | None = None
    description: str | None = None
    task_type: TaskType = TaskType.AUTO
    sample_index: SampleIndex = field(default_factory=SampleIndex)
    signal_type: SignalType = SignalType.AUTO
    conventions: list[str] = field(default_factory=list)
    sources: list[SourceSpec] = field(default_factory=list)
    partitions: PartitionsSpec | None = None
    folds: FoldsSpec | None = None
    aggregate: AggregateSpec | None = None
    repetition: str | None = None
    params: LoadingParams = field(default_factory=LoadingParams)
    validation: ValidationSpec = field(default_factory=ValidationSpec)

    # -- construction ------------------------------------------------------- #
    @classmethod
    def from_dict(cls, d: dict) -> DatasetSpec:
        if not isinstance(d, dict):
            raise SpecError(f"DatasetSpec must be a mapping, got {type(d).__name__}")
        if d.get("partition") is not None:
            raise SpecError("unknown key 'partition': declare the split of a dataset with 'partitions'; a random split belongs to the pipeline")
        return cls(
            schema_version=int(d.get("schema_version", SCHEMA_VERSION)),
            name=d.get("name"),
            description=d.get("description"),
            task_type=TaskType.coerce(d.get("task_type", "auto"), field="task_type"),
            sample_index=SampleIndex.from_dict(d.get("sample_index")),
            signal_type=SignalType.coerce(d.get("signal_type", "auto"), field="signal_type"),
            conventions=list(d.get("conventions", [])),
            sources=[SourceSpec.from_dict(s) for s in d.get("sources", [])],
            partitions=PartitionsSpec.from_dict(d.get("partitions")),
            folds=FoldsSpec.from_dict(d.get("folds")),
            aggregate=AggregateSpec.from_dict(d.get("aggregate")),
            repetition=_column_name(d.get("repetition"), "repetition"),
            params=LoadingParams.from_dict(d.get("params")),
            validation=ValidationSpec.from_dict(d.get("validation")),
        )

    @classmethod
    def from_yaml(cls, source: str | Path) -> DatasetSpec:
        text = Path(source).read_text(encoding="utf-8") if _looks_like_path(source) else str(source)
        return cls.from_dict(strict_json.check_numbers(yaml.safe_load(text)))

    @classmethod
    def from_json(cls, source: str | Path) -> DatasetSpec:
        text = Path(source).read_text(encoding="utf-8") if _looks_like_path(source) else str(source)
        return cls.from_dict(strict_json.loads(text))

    # -- serialization ------------------------------------------------------ #
    def to_dict(self) -> dict:
        out: dict = {"schema_version": self.schema_version}
        if self.name:
            out["name"] = self.name
        if self.description:
            out["description"] = self.description
        if self.task_type != TaskType.AUTO:
            out["task_type"] = self.task_type.value
        si = self.sample_index.to_dict()
        if si != {"by": "row"}:
            out["sample_index"] = si
        if self.signal_type != SignalType.AUTO:
            out["signal_type"] = self.signal_type.value
        if self.conventions:
            out["conventions"] = list(self.conventions)
        out["sources"] = [s.to_dict() for s in self.sources]
        if self.partitions:
            out["partitions"] = self.partitions.to_dict()
        if self.folds:
            out["folds"] = self.folds.to_dict()
        if self.aggregate:
            out["aggregate"] = self.aggregate.to_dict()
        if self.repetition:
            out["repetition"] = self.repetition
        params = self.params.to_dict()
        if params:
            out["params"] = params
        validation = self.validation.to_dict()
        if validation:
            out["validation"] = validation
        return out

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def validate(self) -> DatasetSpec:
        from .validate import validate_spec

        validate_spec(self)
        return self


def _looks_like_path(source: str | Path) -> bool:
    if isinstance(source, Path):
        return True
    return "\n" not in source and len(source) < 4096 and Path(source).exists()
