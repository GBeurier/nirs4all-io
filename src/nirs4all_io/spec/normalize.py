# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Alias normalization + legacy-keys -> DatasetSpec conversion (Epic 2.2).

Two responsibilities:

1. ``apply_key_aliases`` — map any accepted synonym (``xtrain``, ``X_cal``,
   ``calibration_features``, ``meta``, ``cv``, ...) onto canonical legacy keys
   (``train_x``/``test_y``/``train_group``/``folds``/...). The synonym map is
   **copied from** ``nirs4all/data/parsers/normalizer.py`` (``_key_alias_map``);
   see COPY_PROVENANCE.md row 2.

2. ``legacy_to_spec_dict`` — the *new* piece: wire those legacy keys into the
   canonical :class:`DatasetSpec` shape (``sources`` + ``partitions`` + ``folds``),
   which nirs4all's runtime never did (it consumed the legacy keys directly).

``normalize_to_spec_dict`` chains them: alias-normalize, then either pass a
``sources``-bearing dict through (already a spec) or convert legacy keys.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from .enums import SpecError

# Canonical "role" buckets keyed by partition. Copied from nirs4all normalizer.py.
_TRAIN_PARTITIONS = ["train", "trn", "cal", "calibration", "fit"]
_VAL_PARTITIONS = ["val", "validation"]
_TEST_PARTITIONS = ["test", "tst", "eval", "holdout", "predict", "inference"]
_FEATURE_ROLES = ["x", "feature", "features", "spectrum", "spectra", "signal", "signals"]
_TARGET_ROLES = ["y", "target", "targets", "label", "labels", "response", "responses"]
_METADATA_ROLES = ["group", "groups", "meta", "metadata", "m", "samplemeta", "samplemetadata"]

# Root-level loading-param keys accepted as a shorthand (A.12/75), folded into params.
_ROOT_PARAM_KEYS = {"delimiter", "decimal_separator", "decimal", "has_header", "header", "header_unit", "na", "na_policy", "na_fill_config", "na_values", "keep_default_na", "na_filter", "categorical", "encoding", "signal_type", "usecols", "index_col", "skiprows", "nrows", "sheet_name", "member", "key", "variable"}

# Root keys that name data. ``sources`` is a complete form of its own; the other keys are read only without it.
_DATA_KEYS = ("sources", "train_x", "val_x", "test_x", "train_y", "val_y", "test_y", "train_group", "val_group", "test_group", "files", "variations", "targets", "metadata")
# Keys of the other forms, with the partition keys that name the same data.
_FORMS = (
    ("sources", _DATA_KEYS[1:]),
    ("files", ("train_x", "val_x", "test_x")),
    ("variations", ("train_x", "val_x", "test_x")),
    ("targets", ("train_y", "val_y", "test_y")),
    ("metadata", ("train_group", "val_group", "test_group")),
)
# Keys that name data in a source of the Python SDK; ``input`` does it here.
_SDK_SOURCE_KEYS = ("files", "train_x", "val_x", "test_x", "train_y", "val_y", "test_y", "train_group", "val_group", "test_group")


def normalize_key(key: Any) -> str:
    """Case/separator-insensitive key: keep alphanumerics, lowercase."""
    return "".join(ch.lower() for ch in str(key) if ch.isalnum())


def _combine_partition_role(partitions: list[str], roles: list[str]) -> list[str]:
    aliases: list[str] = []
    for partition in partitions:
        for role in roles:
            aliases.extend([f"{partition}_{role}", f"{role}_{partition}", f"{partition}{role}", f"{role}{partition}"])
    return aliases


@lru_cache(maxsize=1)
def alias_map() -> dict[str, str]:
    """Mapping of normalized alias -> canonical legacy key (first mapping wins)."""
    aliases_by_key: dict[str, list[str]] = {
        "train_x": _combine_partition_role(_TRAIN_PARTITIONS, _FEATURE_ROLES),
        "val_x": _combine_partition_role(_VAL_PARTITIONS, _FEATURE_ROLES),
        "test_x": _combine_partition_role(_TEST_PARTITIONS, _FEATURE_ROLES),
        "train_y": _combine_partition_role(_TRAIN_PARTITIONS, _TARGET_ROLES),
        "val_y": _combine_partition_role(_VAL_PARTITIONS, _TARGET_ROLES),
        "test_y": _combine_partition_role(_TEST_PARTITIONS, _TARGET_ROLES),
        "train_group": _combine_partition_role(_TRAIN_PARTITIONS, _METADATA_ROLES),
        "val_group": _combine_partition_role(_VAL_PARTITIONS, _METADATA_ROLES),
        "test_group": _combine_partition_role(_TEST_PARTITIONS, _METADATA_ROLES),
        "name": ["dataset_name", "data_name"],
        "description": ["desc", "dataset_description", "data_description"],
        "task_type": ["task", "tasktype", "problem_type", "problemtype", "ml_task", "target_type"],
        "folder": ["dir", "directory", "data_folder", "data_dir", "folder_path", "path"],
        "global_params": [
            "global", "global_config", "global_settings", "global_options",
            "loading_params", "loader_params", "read_params", "io_params",
            "global_loading_params", "global_loading_options", "shared_params",
        ],
        "train_params": _combine_partition_role(_TRAIN_PARTITIONS, ["params", "param", "config", "settings", "options"]),
        "val_params": _combine_partition_role(_VAL_PARTITIONS, ["params", "param", "config", "settings", "options"]),
        "test_params": _combine_partition_role(_TEST_PARTITIONS, ["params", "param", "config", "settings", "options"]),
        "aggregate": ["aggregation", "aggregate_by", "aggregation_by", "group_by", "groupby", "aggregate_column", "aggregation_column"],
        "aggregate_method": ["aggregation_method", "aggregate_mode", "aggregation_mode", "aggregate_strategy", "aggregation_strategy"],
        "aggregate_exclude_outliers": [
            "exclude_outliers", "remove_outliers", "drop_outliers",
            "exclude_outliers_before_aggregation", "remove_outliers_before_aggregation", "aggregation_exclude_outliers",
        ],
        "repetition": ["repetitions", "repeat", "repeat_by", "repetition_column", "repeat_column", "sample_id_column", "sampleidcolumn", "group_column"],
        "folds": ["fold", "cv", "cv_folds", "cross_validation", "cross_validation_folds", "splits", "cv_splits"],
        "files": ["file_list", "data_files", "input_files"],
        "sources": ["source_list", "sensor_sources", "input_sources", "feature_sources", "modalities"],
        "targets": ["target_spec", "targets_spec", "shared_targets", "shared_target", "common_targets"],
        "metadata": ["metadata_spec", "meta_spec", "shared_metadata", "shared_meta", "common_metadata"],
        "variations": ["feature_variations", "data_variations", "preprocessing_variations"],
        "variation_mode": ["variation_strategy", "variation_type", "variation_method"],
        "variation_select": ["selected_variations", "variation_selection", "choose_variations", "chosen_variations"],
    }

    # *_params and *_filter variants of the partitioned x/y/group bases.
    suffix_aliases = {
        "_params": ["params", "param", "config", "configs", "settings", "options"],
        "_filter": ["filter", "filters", "columns", "cols", "indices", "idx", "select", "selection"],
    }
    for base_key in ["train_x", "val_x", "test_x", "train_y", "val_y", "test_y", "train_group", "val_group", "test_group"]:
        base_aliases = list(aliases_by_key.get(base_key, []))
        for suffix, terms in suffix_aliases.items():
            derived: list[str] = []
            for base_alias in base_aliases:
                for term in terms:
                    derived.extend([f"{base_alias}_{term}", f"{base_alias}{term}", f"{term}_{base_alias}", f"{term}{base_alias}"])
            aliases_by_key[f"{base_key}{suffix}"] = derived

    mapping: dict[str, str] = {}
    for canonical_key, aliases in aliases_by_key.items():
        for alias in [canonical_key, *aliases]:
            norm = normalize_key(alias)
            if norm not in mapping:  # first mapping wins
                mapping[norm] = canonical_key
    return mapping


def apply_key_aliases(config: dict[str, Any]) -> dict[str, Any]:
    """Rewrite accepted alias keys to canonical legacy keys (canonical wins, unless empty)."""
    if not isinstance(config, dict):
        return config
    amap = alias_map()
    normalized = dict(config)
    for key, value in list(config.items()):
        mapped = amap.get(normalize_key(key))
        if mapped is None or key == mapped:
            continue
        if mapped not in normalized or (_is_empty(normalized[mapped]) and not _is_empty(value)):
            normalized[mapped] = value
        normalized.pop(key, None)
    return normalized


# --------------------------------------------------------------------------- #
# Legacy keys -> DatasetSpec dict                                             #
# --------------------------------------------------------------------------- #

def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def legacy_to_spec_dict(config: dict[str, Any]) -> dict[str, Any]:
    """Convert an alias-normalized legacy-keyed config into a DatasetSpec dict.

    Handles the runtime-effective subset (Critique C3): separate x/y/group files
    (single or multi-source lists), 1:1 alignment, partitions, folds, global/
    per-partition loading params, ``*_filter`` column selection, and the
    "Y as columns of X" case (``train_y_filter`` without ``train_y``).
    """
    spec: dict[str, Any] = {}
    if config.get("name") is not None:
        spec["name"] = config["name"]
    if config.get("description") is not None:
        spec["description"] = config["description"]
    if config.get("task_type") is not None:
        spec["task_type"] = config["task_type"]
    # kept so that the spec refuses a split that these files cannot follow
    for key in ("partition", "partitions"):
        if config.get(key) is not None:
            spec[key] = config[key]
    # root-level loading params (A.12/75 shorthand) folded into global params;
    # an explicit `global_params` block wins over root keys.
    root_params = {k: config[k] for k in _ROOT_PARAM_KEYS if k in config}
    gp = config.get("global_params")
    global_block: dict[str, Any] = gp if isinstance(gp, dict) else {}
    merged_params = {**root_params, **global_block}
    if merged_params:
        spec["params"] = merged_params
    if config.get("repetition") is not None and config["repetition"] is not False:  # False declares no repetition.
        spec["repetition"] = config["repetition"]
        spec.setdefault("sample_index", {})["repetition_id"] = config["repetition"]

    agg = _aggregate_block(config)
    if agg:
        spec["aggregate"] = agg

    sources: list[dict[str, Any]] = []
    first_feature_id_by_partition: dict[str, str] = {}

    for partition in ("train", "val", "test"):
        x_val = config.get(f"{partition}_x")
        x_filter = config.get(f"{partition}_x_filter")
        shared_params = config.get(f"{partition}_params")
        y_val = config.get(f"{partition}_y")
        y_filter = config.get(f"{partition}_y_filter")
        g_val = config.get(f"{partition}_group")
        g_filter = config.get(f"{partition}_group_filter")

        if x_val is not None:
            x_inputs = _as_list(x_val)
            for i, inp in enumerate(x_inputs):
                sid = f"{partition}_x" if len(x_inputs) == 1 else f"{partition}_x_{i}"
                src: dict[str, Any] = {"id": sid, "role": "features", "input": inp, "partition": partition}
                x_params = _source_params(shared_params, config.get(f"{partition}_x_params"), i, len(x_inputs))
                if x_params:
                    src["params"] = x_params
                # Y carried inside X columns (no separate y file)
                if y_val is None and y_filter is not None:
                    src["role"] = "mixed"
                    src["strict_columns"] = False
                    cols = [{"role": "targets", "select": y_filter}]
                    cols.append({"role": "features", "select": x_filter if x_filter is not None else "rest"})
                    if x_filter is not None:
                        cols.append({"role": "ignore", "select": "rest"})
                    src["columns"] = cols
                elif x_filter is not None:
                    src["role"] = "mixed"
                    src["columns"] = [{"role": "features", "select": x_filter}, {"role": "ignore", "select": "rest"}]
                sources.append(src)
                if i == 0:
                    first_feature_id_by_partition[partition] = sid

        anchor = first_feature_id_by_partition.get(partition)
        if y_val is not None:
            ysrc: dict[str, Any] = {"id": f"{partition}_y", "role": "targets", "input": y_val, "partition": partition}
            params = _source_params(shared_params, config.get(f"{partition}_y_params"), 0, 1)
            if params:
                ysrc["params"] = params
            if y_filter is not None:
                ysrc["columns"] = [{"role": "targets", "select": y_filter}, {"role": "ignore", "select": "rest"}]
                ysrc["role"] = "mixed"
            if anchor:
                ysrc["join"] = {"to": anchor, "how": "1:1"}
            sources.append(ysrc)
        if g_val is not None:
            gsrc: dict[str, Any] = {"id": f"{partition}_m", "role": "metadata", "input": g_val, "partition": partition}
            params = _source_params(shared_params, config.get(f"{partition}_group_params"), 0, 1)
            if params:
                gsrc["params"] = params
            if g_filter is not None:
                gsrc["columns"] = [{"role": "metadata", "select": g_filter}, {"role": "ignore", "select": "rest"}]
                gsrc["role"] = "mixed"
            if anchor:
                gsrc["join"] = {"to": anchor, "how": "1:1"}
            sources.append(gsrc)

    if sources:
        spec["sources"] = sources

    folds = config.get("folds")
    if folds is not None:
        if isinstance(folds, str):
            spec["folds"] = {"file": folds, "format": "auto"}
        elif isinstance(folds, list):
            spec["folds"] = {"inline": folds}
        elif isinstance(folds, dict):
            spec["folds"] = folds

    return spec


def _merge_params(*blocks: Any) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for block in blocks:
        if isinstance(block, dict):
            merged.update(block)
    return merged


def _source_params(shared: Any, own: Any, index: int, count: int) -> Any:
    """Parameters of file ``index`` of ``count``: the partition's, then the file's own.

    ``own`` may be a list with one mapping for each file. Another list is kept as it is, so that the spec refuses it.
    """
    if isinstance(own, list) and len(own) == count:
        own = own[index]
    for block in (shared, own):
        if isinstance(block, list) and block:
            return block
    return _merge_params(shared, own)


def _aggregate_block(config: dict[str, Any]) -> dict[str, Any]:
    aggregate = config.get("aggregate")
    out: dict[str, Any] = dict(aggregate) if isinstance(aggregate, dict) else {} if aggregate is None or aggregate is False else {"by": aggregate}
    if config.get("aggregate_method") is not None:
        out["method"] = config["aggregate_method"]
    if config.get("aggregate_exclude_outliers") is not None:
        out["exclude_outliers"] = bool(config["aggregate_exclude_outliers"])
    return out


def _is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, (str, list, tuple, dict)) and not value)


def _names_data(key: str, value: Any) -> bool:
    """Whether a root key names data.

    ``targets`` and ``metadata`` do so only with the ``path`` of a file: they also hold names of targets and free notes.
    ``sources`` of the Python SDK, without ``input``, are left to the spec, which refuses them.
    """
    if key == "sources":
        return isinstance(value, (list, tuple)) and any(isinstance(item, dict) and not _is_empty(item.get("input")) for item in value)
    if key in ("targets", "metadata"):
        return any(isinstance(item, dict) and not _is_empty(item.get("path")) for item in _as_list(value))
    return not _is_empty(value)


def _named_twice(owner: str, key: Any, others: list[Any], note: str = "") -> SpecError:
    listed = ", ".join(f"'{other}'" for other in others)
    return SpecError(f"{owner} names its data in two ways: '{key}' beside {listed}{note}; keep one of them, because the other would be left out")


def _refuse_data_named_twice(config: dict[str, Any]) -> None:
    """Refuse a configuration that names the same data in two forms, or by a key and its alias: only one of them is read.

    A key that adds to another one (parameters, a filter, folds, names of targets beside spectra) is no second form.
    Targets in a file are not read beside spectra, so they are refused too.
    """
    owner = "the configuration"
    amap = alias_map()
    named: dict[Any, dict[Any, Any]] = {}
    for key, value in config.items():
        canonical = amap.get(normalize_key(key), key)
        if _names_data(canonical, value):
            named.setdefault(canonical, {})[key] = value
    # the spelling that is read for each canonical key
    read = {canonical: canonical if canonical in entries else next(iter(entries)) for canonical, entries in named.items()}
    for key, forms in _FORMS:
        others = [read[other] for other in forms if other in read]
        if key in read and others:
            raise _named_twice(owner, read[key], others)
    spectra = read.get("train_x", read.get("val_x", read.get("test_x")))
    if "targets" in read and spectra is not None:
        raise SpecError(f"{owner} names a file in '{read['targets']}', which is not read beside '{spectra}'; name it in 'train_y', 'val_y' or 'test_y'")
    for key in _DATA_KEYS:
        entries = named.get(key, {})
        others = [other for other, value in entries.items() if other != read[key] and value != entries[read[key]]]
        if others:
            raise _named_twice(owner, read[key], others, f", read as the same key '{key}'")
    for index, source in enumerate(named["sources"][read["sources"]] if "sources" in read else ()):
        if not isinstance(source, dict) or _is_empty(source.get("input")):
            continue
        others = [key for key in _SDK_SOURCE_KEYS if not _is_empty(source.get(key))]
        if others:
            label = f"'{source['id']}'" if isinstance(source.get("id"), str) else index
            raise _named_twice(f"source {label}", "input", others)


def normalize_to_spec_dict(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize any dict config to a canonical DatasetSpec dict.

    - refuses a config that names the same data in two forms;
    - applies the alias map;
    - if the result already declares ``sources``, it is treated as a (mostly)
      canonical spec and returned as-is;
    - otherwise the legacy x/y/group/folds keys are wired into ``sources`` + ``folds``.
    """
    if isinstance(config, dict):
        _refuse_data_named_twice(config)
    aliased = apply_key_aliases(config)
    if "sources" in aliased:
        return aliased
    legacy_keys = {"train_x", "val_x", "test_x", "train_y", "val_y", "test_y", "train_group", "val_group", "test_group", "folds"}
    if any(k in aliased for k in legacy_keys):
        return legacy_to_spec_dict(aliased)
    return aliased
