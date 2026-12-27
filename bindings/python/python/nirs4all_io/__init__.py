# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""nirs4all-io — dataset-assembly bridge (Rust core, pyo3 binding).

The inference surface (:func:`infer` / :func:`to_spec` / :func:`validate`) is
backed by the native extension. ``infer`` / ``to_spec`` accept native inputs — a
path (``str`` or :class:`~pathlib.Path`), a list of files, or a config ``dict`` —
and return ergonomic typed mappings (:class:`DatasetPlan` / :class:`DatasetSpec`)
that subclass ``dict`` (so they stay subscriptable, JSON-serializable, and valid
inputs to :func:`validate` / :func:`load`) while adding a readable ``repr`` and a
few convenience accessors.

:func:`load` wraps the materialized exports: ``target="assembled"`` returns the
structural summary dict; ``target="spectrodataset"`` builds a real nirs4all
``SpectroDataset`` via the lazy adapter (the only nirs4all touch-point).
"""

from __future__ import annotations

import glob
import json
import os
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from ._adapter import fill, fill_new, put_settings, to_spectrodataset
from ._assembled import require_assembled_dataset
from ._native import __version__, assembled_full, band_positions, bands_in, fold_file_format, load_summary, normalize_masked_ragged_dataset_json, normalize_signal_type
from ._native import canonical_keys as _native_canonical_keys
from ._native import declare_settings as _native_declare_settings
from ._native import declared_rows as _native_declared_rows
from ._native import describe_rows as _native_describe_rows
from ._native import detect_target_task as _native_detect_target_task
from ._native import detect_task_type as _native_detect_task_type
from ._native import infer as _native_infer
from ._native import load_rows as _native_load_rows
from ._native import parse_fold_file as _native_parse_fold_file
from ._native import parse_fold_str as _native_parse_fold_str
from ._native import to_spec as _native_to_spec
from ._native import validate as _native_validate
from ._package import (
    DatasetPackage,
    PayloadManifest,
    PayloadManifestEntry,
    PayloadStorageKind,
    RowPositionFallback,
    repr_ids,
)
from .dataset_facade import to_masked_matrix_regression, to_matrix_regression
from .multimodal import MultimodalDataset, TensorSource, metadata_cells
from .provider import DataProvider, ProviderBatches
from .public_dataset import Dataset, dataset
from .ragged import RaggedSeriesBatch, RaggedSeriesSource
from .rows import (
    check_paired,
    class_labels,
    dataset_item,
    header_unit,
    matrices_of,
    metadata_column,
    metadata_columns,
    place_rows,
    row_names,
    sample_column,
    source_bands,
    source_rows,
    target_columns,
)
from .targets import read_targets, target_cells

__all__ = [
    "canonical_keys",
    "detect_target_task",
    "detect_task_type",
    "fold_file_format",
    "infer",
    "parse_fold_file",
    "Dataset",
    "dataset",
    "name_samples",
    "is_row_number",
    "metadata_cells",
    "read_targets",
    "target_cells",
    "band_positions",
    "bands_in",
    "normalize_masked_ragged_dataset_json",
    "to_matrix_regression",
    "projected_matrix_dataset",
    "to_masked_matrix_regression",
    "to_spec",
    "validate",
    "load",
    "load_rows",
    "describe_rows",
    "declare_settings",
    "normalize_signal_type",
    "fill",
    "check_paired",
    "class_labels",
    "dataset_item",
    "header_unit",
    "metadata_column",
    "metadata_columns",
    "place_rows",
    "row_names",
    "sample_column",
    "source_bands",
    "source_rows",
    "target_columns",
    "to_dataset_package",
    "describe_dataset_package",
    "to_spectrodataset",
    "DatasetPlan",
    "DatasetSpec",
    "DatasetPackage",
    "MultimodalDataset",
    "TensorSource",
    "DataProvider",
    "ProviderBatches",
    "RaggedSeriesBatch",
    "RaggedSeriesSource",
    "PayloadManifest",
    "PayloadManifestEntry",
    "PayloadStorageKind",
    "RowPositionFallback",
    "repr_ids",
    "__version__",
]


def _normalize_input(input: Any) -> Any:
    """Coerce ``os.PathLike`` (and lists thereof) to plain ``str`` for the native
    call, which accepts ``str`` paths, ``list[str]`` file lists, and ``dict``
    specs. Mappings and plain strings pass through unchanged."""
    if isinstance(input, os.PathLike):
        return os.fspath(input)
    if isinstance(input, (list, tuple)):
        return [os.fspath(p) if isinstance(p, os.PathLike) else p for p in input]
    return input


def _plain_data(value: Any) -> Any:
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, dict):
        return {str(k): _plain_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_data(item) for item in value]
    return value


def _is_relative_local_ref(value: str) -> bool:
    return not Path(value).is_absolute() and urlparse(value).scheme == ""


def _absolutize_input_ref(value: Any, base_dir: Path) -> Any:
    if isinstance(value, str) and _is_relative_local_ref(value):
        exact = base_dir / value
        if exact.is_file():
            return str(exact.resolve())
        if any(c in value for c in "*?["):
            return str(Path(glob.escape(str(base_dir.resolve()))) / value)
        return str(exact.resolve())
    if isinstance(value, list):
        return [_absolutize_input_ref(item, base_dir) for item in value]
    return value


def _absolutize_dataset_spec_refs(spec: dict[str, Any], base_dir: Path) -> None:
    for source in spec.get("sources", []):
        if not isinstance(source, dict):
            continue
        if "input" in source:
            source["input"] = _absolutize_input_ref(source["input"], base_dir)
        for variation in source.get("variations", []):
            if isinstance(variation, dict) and "input" in variation:
                variation["input"] = _absolutize_input_ref(variation["input"], base_dir)

    partitions = spec.get("partitions")
    if isinstance(partitions, dict):
        for key in ("train_file", "test_file", "val_file", "predict_file"):
            if key in partitions:
                partitions[key] = _absolutize_input_ref(partitions[key], base_dir)

    folds = spec.get("folds")
    if isinstance(folds, dict) and "file" in folds:
        folds["file"] = _absolutize_input_ref(folds["file"], base_dir)


def _adapt_to_io_spec(input: Any, *, base_dir: str | Path | None = None) -> Any:
    if isinstance(input, DatasetPlan):
        input = input.resolved_spec
        if input is None:
            raise ValueError("plan has no resolved_spec")
    adapter = getattr(input, "to_io_spec", None)
    if not callable(adapter):
        raw = input
        explicit_base = Path(base_dir) if base_dir is not None else None
    else:
        raw = adapter()
        explicit_base = Path(base_dir) if base_dir is not None else None
    if callable(adapter) and isinstance(raw, tuple):
        if len(raw) != 2:
            raise ValueError("to_io_spec() must return a spec dict or a (spec, base_dir) pair")
        raw, base = raw
        explicit_base = Path(base_dir or base) if base is not None else explicit_base

    if not isinstance(raw, dict):
        return raw

    if explicit_base is not None:
        # The keys of a configuration, as `train_x`, name files too.
        from ._inputs import name_tables, restore_tables
        named, tables = name_tables(_plain_data(raw))
        spec: dict[str, Any] = _native_to_spec(named, None, None, explicit_base)
        restore_tables(spec, tables)
        _absolutize_dataset_spec_refs(spec, explicit_base)
        return spec
    return _plain_data(raw)


class DatasetSpec(dict):
    """A canonical ``DatasetSpec`` returned by :func:`to_spec`.

    A plain ``dict`` (subscriptable, JSON-serializable, accepted by
    :func:`validate` and :func:`load`) with a readable ``repr`` and shortcut
    accessors for the common top-level fields.
    """

    __slots__ = ()

    @property
    def name(self) -> str | None:
        return self.get("name")

    @property
    def schema_version(self) -> int | None:
        return self.get("schema_version")

    @property
    def sources(self) -> list[dict[str, Any]]:
        return self.get("sources", [])

    def __repr__(self) -> str:
        srcs = self.sources
        head = ", ".join(f"{s.get('id', '?')}:{s.get('role', '?')}" for s in srcs[:4])
        if len(srcs) > 4:
            head += ", ..."
        return f"DatasetSpec(name={self.name!r}, schema_version={self.schema_version}, sources=[{head}])"


class Decision(dict):
    """A native decision with mapping and historical attribute access."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def to_dict(self) -> dict[str, Any]:
        return dict(self)


class DatasetPlan(dict):
    """A scored ``DatasetPlan`` returned by :func:`infer`.

    A plain ``dict`` with a readable ``repr``, a :attr:`resolved_spec` accessor
    (returns a :class:`DatasetSpec`), and :meth:`decisions` for the scored
    inference decisions (structure / signal type / task type / ...).
    """

    __slots__ = ()

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as error:
            raise AttributeError(key) from error
        return Decision(value) if isinstance(value, dict) and {"value", "score", "ambiguous"} <= value.keys() else value

    def to_dict(self) -> dict[str, Any]:
        return dict(self)

    def accept(self, **overrides: Any) -> DatasetSpec:
        """Return a validated copy of the resolved spec with explicit overrides."""
        spec = self.resolved_spec
        if spec is None:
            raise ValueError("plan has no resolved_spec")
        return to_spec({**spec, **overrides})

    @property
    def overall_score(self) -> float | None:
        return self.get("overall_score")

    @property
    def resolved_spec(self) -> DatasetSpec | None:
        """The editable spec produced by inference, as a :class:`DatasetSpec`."""
        value = self.get("resolved_spec")
        return DatasetSpec(value) if isinstance(value, dict) else None

    @property
    def recommendations(self) -> list[str]:
        return self.get("recommendations", [])

    @property
    def warnings(self) -> list[str]:
        return self.get("warnings", [])

    def decisions(self) -> dict[str, dict[str, Any]]:
        """The scored decisions keyed by kind.

        A decision is any top-level field shaped like
        ``{value, score, evidence, alternatives, ambiguous}`` (structure,
        signal_type, task_type, ...)."""
        return {k: v for k, v in self.items() if isinstance(v, dict) and {"value", "score", "ambiguous"} <= v.keys()}

    def __repr__(self) -> str:
        decs = ", ".join(f"{k}={v.get('value')!r}({v.get('score')})" for k, v in self.decisions().items())
        return f"DatasetPlan(overall_score={self.overall_score}, {decs})"


def detect_task_type(y: Any, threshold: float = 0.05) -> tuple[str, float]:
    """Return the IO owner's task token and confidence for numeric observations.

    NumPy flattens convertible input in C order without modifying it. ``None``
    becomes NaN; empty/all-NaN input returns ``("regression", 0.0)``. Conversion
    warnings and errors propagate. The native owner receives an f64 threshold
    without clamping and returns ``regression``, ``binary`` or ``multiclass``.
    This scored pair is distinct from the SDK's ``TaskType`` enum.
    """
    return _native_detect_task_type(np.asarray(y).ravel().astype(float).tolist(), threshold)


def detect_target_task(y: Any) -> tuple[str, float]:
    """Return the task and confidence of targets that can be class names.

    One name makes every cell a class: two classes are ``binary``, any other
    number is ``multiclass``. Text that holds a number is a number. ``None``,
    NaN and blank text are missing. Targets without a name follow
    :func:`detect_task_type`; targets without a value give a confidence of 0.
    """
    values = np.asarray(y).ravel()
    if values.dtype.kind in "iu":
        # The rule counts distinct whole numbers. float64 would join those above 2**53.
        values = np.unique(values, return_inverse=True)[1]
    if values.dtype.kind not in "OUS":
        return detect_task_type(values)
    cells = []
    for value in values.tolist():
        text = None if value is None or value != value or not str(value).strip() else str(value)
        try:
            cells.append((float("nan" if text is None else value), text))
        except ValueError:
            cells.append((float("nan"), text))
    return _native_detect_target_task(cells)


def parse_fold_file(path: str | os.PathLike[str], format: str = "auto") -> list[tuple[list[int], list[int]]]:
    """Read the ``(train, validation)`` row numbers of each fold of a file.

    Args:
        path: A CSV, JSON, YAML or TXT file.
        format: ``csv``, ``json``, ``yaml`` or ``txt``; ``auto`` reads the extension.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the format is unknown or a row number is not an integer.
    """
    if (fold_file_format(path) if format == "auto" else format) in ("yaml", "yml"):
        import yaml

        # The Rust parser has no YAML reader: this package reads YAML, as for a configuration.
        return _native_parse_fold_str(json.dumps(yaml.safe_load(Path(path).read_text(encoding="utf-8"))), "json")
    return _native_parse_fold_file(path, format)


def infer(input: Any, conventions: list[str] | None = None, *, params: dict | None = None,
          file_params: dict[str, dict] | None = None, hints: dict | None = None) -> DatasetPlan:
    """Inspect a data input and return a scored :class:`DatasetPlan`.

    Args:
        input: A path (``str`` or :class:`~pathlib.Path`) or a list of files.
        conventions: Optional convention names; ``None`` uses the default list.
        params: Global loading parameters applied before the first table read.
        file_params: Exact input names mapped to loading parameters overriding params.

    Returns:
        A :class:`DatasetPlan` (a ``dict`` subclass) with ``resolved_spec``,
        the scored decisions, ``recommendations`` and ``warnings``.
    """
    if hints is not None and not isinstance(hints, dict):
        raise TypeError("hints must be a mapping or None")
    if hints:
        raise ValueError("Non-empty inference hints are not implemented; edit the resolved_spec explicitly")
    plan = _native_infer(_normalize_input(input), conventions, params, file_params)
    return DatasetPlan(plan)


def to_spec(input: Any, conventions: list[str] | None = None, name: str | None = None) -> DatasetSpec:
    """Normalize a data input into a canonical :class:`DatasetSpec`.

    Args:
        input: A path (``str`` or :class:`~pathlib.Path`), a list of files, or a
            config ``dict``, which can hold arrays and DataFrames.
        conventions: Optional convention names; ``None`` uses the default list.
        name: Optional dataset name override.

    Returns:
        A :class:`DatasetSpec` (a ``dict`` subclass) that round-trips through
        :func:`validate` and :func:`load`.
    """
    from ._inputs import name_tables, restore_tables, yaml_config
    input, config_base, _ = yaml_config(input)
    native_input = _normalize_input(_adapt_to_io_spec(input))
    named, tables = name_tables(native_input) if isinstance(native_input, dict) else (native_input, {})
    spec = _native_to_spec(named, conventions, name, config_base)
    restore_tables(spec, tables)
    if config_base is not None:
        _absolutize_dataset_spec_refs(spec, config_base)
    return DatasetSpec(spec)


def canonical_keys(config: Any) -> dict[str, str | None]:
    """Return the one name of each root key of a configuration, and ``None`` for a key without effect.

    Example:
        >>> canonical_keys({"Xcal": "X.csv", "colour": "red"})
        {'Xcal': 'train_x', 'colour': None}
    """
    keys = [str(key) for key in config]
    return dict(zip(keys, _native_canonical_keys(keys), strict=True))


def validate(spec: Any) -> None:
    """Validate a ``DatasetSpec`` (a mapping or a JSON string).

    Raises:
        ValueError: if the spec is malformed or fails validation.
    """
    _native_validate(spec)


def _warn_loading(full: dict) -> dict:
    """Emit the messages of the native loader (``coverage: warn``, sources left out)."""
    for message in full.get("warnings") or []:
        warnings.warn(message, UserWarning, stacklevel=3)
    return full


def _native_arguments(input: Any, conventions: list[str] | None, name: str | None, base_dir: str | Path | None, limits: Any) -> tuple[Any, dict[str, Any]]:
    """An input as the native reader takes it, with the arrays and DataFrames that it holds, and the limits."""
    from ._inputs import take_tables, yaml_config
    input, config_base, limits = yaml_config(input, limits)
    native_input = _normalize_input(_adapt_to_io_spec(input, base_dir=base_dir))
    if config_base is not None:
        native_input = _native_to_spec(native_input, conventions, name, base_dir or config_base)
        _absolutize_dataset_spec_refs(native_input, Path(base_dir) if base_dir is not None else config_base)
    elif base_dir is not None and isinstance(native_input, str) and native_input.lower().endswith(".json") and os.path.isfile(native_input):
        native_input = _native_to_spec(native_input, conventions, name)
        _absolutize_dataset_spec_refs(native_input, Path(base_dir))
    options: dict[str, Any] = {} if limits is None else {"limits": limits}
    if isinstance(native_input, dict):
        named, tables = take_tables(native_input)
        if tables:
            native_input = _native_to_spec(named, conventions, name)
            options["tables"] = tables
    return native_input, options


def _request(input: Any, rows: Mapping[str, Any] | None, name: str | None, base_dir: str | Path | None, limits: Any, **fields: Any) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """A request of the Rust function `read_dataset`, the arrays and DataFrames of its input by name, and the limits."""
    from ._inputs import name_tables, named_arrays, yaml_config
    input, own = named_arrays(input)
    rows = {**own, **(rows or {})}
    if isinstance(input, (str, os.PathLike)) and base_dir is not None:
        input = os.path.abspath(input)  # `base_dir` is the folder of the paths in this file.
    input, config_base, limits = yaml_config(input, limits)
    adapted = callable(getattr(input, "to_io_spec", None))
    input = _normalize_input(_adapt_to_io_spec(input, base_dir=base_dir if adapted else None))
    named, tables = name_tables(input) if isinstance(input, dict) else (input, {})
    declared = {key: value for key, value in {**rows, "name": name or rows.get("name")}.items() if value is not None}
    folder = base_dir or config_base
    return {"input": named, "base_dir": None if folder is None else os.fspath(folder), "rows": declared, **fields}, tables, limits


def load_rows(
    input: Any = None,
    *,
    target: str | None = None,
    metadata: str | list[str] | None = None,
    conventions: list[str] | None = None,
    name: str | None = None,
    base_dir: str | Path | None = None,
    signal_type: str | None = None,
    rows: Mapping[str, Any] | None = None,
    matrices: Sequence[np.ndarray] | None = None,
    limits: dict[str, int] | str | None = None,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Read files, a configuration or arrays as the rows of one dataset, with the rules of the Rust function `read_dataset`.

    The rows of files are in the order train, val, test, predict, and each source has the bands of the training.

    Args:
        input: What :func:`load` reads, or arrays by name: `{"X": X, "y": y, "groups": labels, "sample_ids": names, "metadata": columns}`, with
            `target_names` for the columns of `y`, and with the settings of a configuration beside them.
        target: The column of the target when `input` is one table.
        metadata: The columns of metadata of this table, beside `target`.
        conventions: The names of the conventions that scan a folder.
        name: The name of the dataset. By default the declared one, or one from the paths.
        base_dir: The folder of the relative paths of a configuration.
        signal_type: What every source measures, as "absorbance", in place of what the files say.
        rows: What you declare about the rows, with the fields of `nirs4all_io.rows`. They replace what the files say. `repetition`
            and `aggregate` name the same column when you write only one, and False refuses either. Rows with the same
            `sample_id` are scans of one sample in any case.
        matrices: Without `input`, one matrix for each source. They are not copied.
        limits: The limits of :func:`load`.

    Returns:
        What is declared about the rows, and the matrix of each source, in float64 when it comes from `input`. :func:`dataset_item`
        makes the record of a run from both.
    """
    if matrices is not None:
        if any(given is not None for given in (input, target, metadata, conventions, base_dir, signal_type)):
            raise ValueError("write `input` or `matrices`: a dataset has its numbers from files or from arrays, which `rows` describes")
        return _native_declared_rows({**(rows or {}), "name": name or (rows or {}).get("name") or ""}, [np.shape(matrix) for matrix in matrices]), list(matrices)
    from ._inputs import _table, array_payload
    memory = None if isinstance(input, Mapping) else array_payload(input, name, limits)
    arrays = memory[1] if memory else []
    request, named, limits = _request(
        memory[0] if memory else input, rows, name, base_dir, limits, target=target, metadata=metadata, conventions=conventions, signal_type=signal_type,
    )
    tables = arrays + [_table(value, key) for key, value in named.items()]
    read, values, messages = _native_load_rows(request, limits=limits, tables=tables)
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)
    return read, matrices_of(read, values)


def describe_rows(
    input: Any,
    *,
    conventions: list[str] | None = None,
    name: str | None = None,
    base_dir: str | Path | None = None,
    signal_type: str | None = None,
    rows: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Say what an input names, without reading its data. The arguments are those of :func:`load_rows`.

    Returns:
        The arguments of :func:`load_rows` that read the same dataset from any folder: `input`, a specification with absolute paths,
        and `rows`, with the name of the dataset and its settings `task_type`, `repetition` and `aggregate`.
    """
    from ._inputs import is_arrays, restore_tables
    if is_arrays(input) and not isinstance(input, Mapping):
        return {"input": input, "signal_type": signal_type, "rows": {"name": name or "array_dataset", **(rows or {})}}
    request, tables, _ = _request(input, rows, name, base_dir, None, conventions=conventions, signal_type=signal_type)
    spec, declared, messages = _native_describe_rows(request, list(tables))
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)
    restore_tables(spec, tables)
    return {"input": spec, "signal_type": signal_type, "rows": declared}


def declare_settings(dataset: Any, declared: Mapping[str, Any]) -> None:
    """Put the settings that a user declares over those of a `SpectroDataset`, as :func:`load_rows` puts them over those of a configuration.

    Args:
        dataset: A `SpectroDataset`, whose `settings` are `task_type`, `repetition` and `aggregate`.
        declared: Some of these settings, as in the `rows` of :func:`load_rows`. `aggregate` is replaced field by field.
    """
    put_settings(dataset, _native_declare_settings(dataset.settings, dict(declared)))


def load(
    input: Any,
    *,
    target: str = "assembled",
    conventions: list[str] | None = None,
    name: str | None = None,
    base_dir: str | Path | None = None,
    spectro_dataset_cls: type | None = None,
    limits: dict[str, int] | str | None = None,
) -> Any:
    """Materialize ``input``.

    It returns what the files hold: training and test spectra of different widths
    stay different. A ``SpectroDataset`` takes the bands of the training file from each
    of them by their names, and refuses a file that lacks one.

    Args:
        input: A path (``str`` or :class:`~pathlib.Path`), a list of files, or a
            config ``dict``, or a NumPy input. For ``(X, y, split)``, supply one
            ``train``, ``test``, ``val``, or ``predict`` label per row. A config can
            hold arrays and DataFrames where it names files. They keep their missing
            cells, unless the config declares ``na_policy``. NumPy and MATLAB files are
            read as arrays: ``key`` or ``variable`` names one of several.
        target: ``"assembled"`` → the rounded structural summary ``dict``;
            ``"spectrodataset"`` → a nirs4all ``SpectroDataset`` (lazy import).
        conventions: Optional convention names.
        name: Optional dataset name override.
        spectro_dataset_cls: A recording double can be injected here to exercise
            the ``"spectrodataset"`` adapter without nirs4all installed.
        limits: Host read/decompression/shape budgets; omitted fields use defaults.
            ``"unlimited"`` is an explicit trusted-input opt-out.

    Returns:
        The assembled summary ``dict`` or a ``SpectroDataset``.
    """
    if isinstance(input, DatasetPackage):
        if target in {"dataset_package", "package"}:
            return input
        if target == "spectrodataset":
            return to_spectrodataset(input._full, spectro_dataset_cls=spectro_dataset_cls)
        if target == "assembled":
            return input.to_assembled()
    if target == "spectrodataset":
        return fill_new(*load_rows(input, conventions=conventions, name=name, base_dir=base_dir, limits=limits), spectro_dataset_cls)
    from ._inputs import array_payload
    from ._native import assemble_frames
    memory = array_payload(input, name, limits)
    if memory is not None:
        full = assemble_frames(*memory, limits=limits, summary=target == "assembled")
        require_assembled_dataset(full)
        if target == "assembled":
            return full
        if target in {"dataset_package", "package"}:
            return DatasetPackage(full)
        raise ValueError(f"unknown target {target!r}")
    native_input, load_options = _native_arguments(input, conventions, name, base_dir, limits)
    if target == "assembled":
        if "tables" in load_options:
            return DatasetPackage(_warn_loading(assembled_full(native_input, conventions, name, **load_options))).to_assembled()
        summary = load_summary(native_input, conventions, name, **load_options)
        require_assembled_dataset(summary)
        return summary
    if target in {"dataset_package", "package"}:
        return DatasetPackage(_warn_loading(assembled_full(native_input, conventions, name, **load_options)))
    if target in {"dag-ml-data", "dag_ml_data"}:
        raise NotImplementedError(
            "target 'dag-ml-data' is not exposed by the Python pyo3 binding; use the Rust bridge crate "
            "`crates/nirs4all-io-dagml` (`to_dag_ml_data` / `emit-dagml`)"
        )
    raise ValueError(f"unknown target {target!r}; expected 'assembled' | 'spectrodataset' | 'dataset_package' | 'package'")


def to_dataset_package(
    input: Any,
    *,
    conventions: list[str] | None = None,
    base_dir: str | Path | None = None,
    name: str | None = None,
    limits: dict[str, int] | str | None = None,
) -> DatasetPackage:
    """Materialize ``input`` into a target-agnostic :class:`DatasetPackage`."""
    if isinstance(input, DatasetPackage):
        return input
    package = load(input, target="dataset_package", conventions=conventions, base_dir=base_dir, name=name, limits=limits)
    if not isinstance(package, DatasetPackage):
        raise TypeError(f"target 'dataset_package' returned {type(package).__name__}, expected DatasetPackage")
    return package


def describe_dataset_package(
    input: Any,
    *,
    conventions: list[str] | None = None,
    base_dir: str | Path | None = None,
    name: str | None = None,
    canonical: bool = False,
    limits: dict[str, int] | str | None = None,
) -> dict[str, Any] | str:
    """Return a bytes-free package summary for ``input``."""
    package = to_dataset_package(input, conventions=conventions, base_dir=base_dir, name=name, limits=limits)
    return package.to_canonical_summary() if canonical else package.to_summary_dict()


def name_samples(metadata: Mapping[str, Sequence[Any]], identity: Sequence[str], rows: int) -> tuple[list[str], dict[str, list[Any]]]:
    """Name the rows of a table, and leave out the columns that a dataset record cannot hold.

    Args:
        metadata: The metadata columns.
        identity: The columns that can name a row. The first one with another value in each row gives the names.
        rows: The number of rows. Without such a column their names are `s0`, `s1` and so on.

    Returns:
        The names, and the columns of the record. A warning names each column left out: a record writes the
        columns `partition`, `fold_id`, `group_id` and a few others itself.
    """
    from ._native import name_samples as name

    names, reserved = name({column: list(cells) for column, cells in metadata.items()}, list(identity), rows)
    for column in reserved:
        warnings.warn(f"The metadata column `{column}` is left out: the dataset record keeps this name for itself. Rename the column to read it.", UserWarning, stacklevel=2)
    return names, {column: list(cells) for column, cells in metadata.items() if column not in reserved}


def is_row_number(name: str) -> bool:
    """Say whether `name` is the one that `name_samples` gives to a row without a name."""
    from ._native import is_row_number as numbered

    return numbered(name)


def projected_matrix_dataset(record: Any, projections: Any) -> dict[str, Any]:
    """Assemble native Methods projections by identity through native IO."""
    from ._native import projected_matrix_dataset as assemble
    return assemble(record.to_dict() if isinstance(record, Dataset) else record, projections)
