# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
"""Finite host data providers, explicit assembly and resumable cohort views.

Providers can generate a fixed universe per explicit ``materialize`` call, or
sources for an explicitly requested identity view against a fixed base. They
do not split data, learn transformations, schedule folds, or invoke a framework.
A DAG controller can supply its task seed; standalone callers use the provider's
own seed. Callback code remains in the host and is never loaded from a recipe
or checkpoint.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from math import isfinite
from typing import Any

import numpy as np

from . import _native
from .multimodal import MultimodalDataset, _identities


def _json_copy(value: Any, label: str) -> Any:
    """Validate JSON without silently stringifying keys or non-finite floats."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and isfinite(value):
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError(f"{label} must have string JSON keys")
        return {key: _json_copy(item, label) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_copy(item, label) for item in value]
    raise ValueError(f"{label} must contain only finite JSON values")


def _json_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON mapping")
    result: dict[str, Any] = _json_copy(value, label)
    return result


def _seed(value: int) -> int:
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    return value


def _cohort_fingerprint(cohort: MultimodalDataset) -> str:
    # The typed JSON payload includes values, masks, source order, IDs and axes.
    # Unsupported JSON dtypes fail explicitly rather than losing precision.
    return _native.provider_fingerprint(cohort.to_dict())


def _view_schema_fingerprint(cohort: MultimodalDataset) -> str:
    """Bind source contracts and target layout without binding view cardinality."""
    return _native.view_schema({
        "sources": cohort.schema_descriptors(),
        "source_alignment": cohort.source_alignment,
        "targets": {
            "shape": None if cohort.y is None else list(cohort.y.shape),
            "dtype": None if cohort.y is None else str(cohort.y.dtype),
            "target_names": cohort.target_names, "task_type": cohort.task_type,
        },
    })


class DataProvider:
    """Generate and expose a finite, identity-aligned multimodal cohort.

    ``generate`` is called as ``generate(seed=..., params=..., context=...)``.
    It returns a :class:`MultimodalDataset` or a constructor-field mapping.
    Without ``base``, the mapping must describe a complete cohort. With an
    explicit fixed ``base``, it can supply only targets or selected sources;
    ``sample_ids`` is always required and must describe the same universe.
    Source rows may be absent under explicit ``source_alignment='left'``.
    Existing sources/targets can be replaced only with the corresponding
    opt-in. Groups and partitions of a base can never be changed by generation.

    With a fixed ``base``, optional ``generate_view`` produces only the sources
    requested for a finite identity view. Its callback receives explicit
    ``sample_ids`` plus the usual seed, params and context. Targets cannot be
    replaced per view: they must be frozen before CV planning. This IO method
    is an on-demand building block; only a scheduler can authorize fold views.
    The fixed base must already contain targets for this fit-capable profile.

    Recipe params reserve ``_io_assembly`` for the fixed-base fingerprint and
    replacement rules. Callback params contain only the caller's parameters.
    Parameters/context must be finite JSON values. This initial profile is
    run-scoped, finite and unlearned. It does not promise lazy out-of-core
    generation: indexed/batch views read the materialized cohort; explicit
    ``materialize_view`` invokes the separate view callback on demand.

    Checkpoints contain data identities and configuration, never executable
    callback code. To resume, construct the same provider and call
    ``load_state_dict``; it explicitly regenerates and checks the entire
    payload before making the restored cohort available.
    """

    def __init__(
        self,
        generate: Callable[..., MultimodalDataset | Mapping[str, Any]],
        *,
        generate_view: Callable[..., Mapping[str, Any]] | None = None,
        provider_id: str,
        provider_version: str = "1",
        params: Mapping[str, Any] | None = None,
        seed: int = 0,
        context: Mapping[str, Any] | None = None,
        base: MultimodalDataset | None = None,
        replace_sources: Sequence[str] = (),
        replace_targets: bool = False,
    ) -> None:
        if not callable(generate):
            raise TypeError("generate must be callable")
        if generate_view is not None and not callable(generate_view):
            raise TypeError("generate_view must be callable")
        if base is not None and not isinstance(base, MultimodalDataset):
            raise TypeError("base must be a MultimodalDataset")
        if isinstance(replace_sources, (str, bytes)):
            raise ValueError("replace_sources must contain unique source names")
        self._generate = generate
        self._generate_view = generate_view
        self._provider_id = provider_id
        self._provider_version = provider_version
        self._params = _json_mapping({} if params is None else params, "params")
        self._seed = _seed(seed)
        self._context = _json_mapping({} if context is None else context, "context")
        # Isolate a fixed base from changes to the caller's container/buffers.
        self._base = None if base is None else base.take(base.sample_ids)
        self._recipe = _native.provider_recipe({
            "provider_id": provider_id, "provider_version": provider_version, "params": self._params,
            "seed": seed, "context": self._context, "replace_sources": list(replace_sources), "replace_targets": replace_targets,
            "base": None if base is None else list(base.sources), "labelled": base is not None and base.y is not None,
            "base_fingerprint": None if self._base is None else _cohort_fingerprint(self._base),
            "view": generate_view is not None,
        })
        self._cohort: MultimodalDataset | None = None
        self._state: dict[str, Any] | None = None
        self._view_schema: str | None = None
        self._view_generated = False
        self._view_key_records: dict[str, dict[str, Any]] = {}

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def provider_version(self) -> str:
        return self._provider_version

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def cohort(self) -> MultimodalDataset:
        """The materialized cohort; accessing it never invokes the callback."""
        if self._cohort is None:
            raise RuntimeError("DataProvider must be materialized before accessing its cohort")
        return self._cohort

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the complete typed cohort payload after materialization."""
        return str(self.state_dict()["fingerprint"])

    def recipe(self) -> dict[str, Any]:
        """Return the closed run-scoped recipe accepted by a DAG controller."""
        return _json_mapping(self._recipe, "recipe")

    def _checkpoint(self, state: Any, *, view: bool, cohort: MultimodalDataset | None = None) -> dict[str, Any]:
        state = _json_mapping(state, "checkpoint")
        request = {"state": state, "recipe": self._recipe, "view": view}
        if cohort is not None:
            request["fingerprint"] = _cohort_fingerprint(cohort)
            if view:
                request.update(schema=_view_schema_fingerprint(cohort), sample_ids=cohort.sample_ids,
                               previous=self._view_key_records.get(state.get("view_key")))
        return _native.provider_checkpoint(request)

    def _assemble(
        self, result: MultimodalDataset | Mapping[str, Any], *,
        base_ids: Sequence[str] | None = None,
        view_base: MultimodalDataset | None = None,
    ) -> MultimodalDataset:
        if isinstance(result, MultimodalDataset):
            if self._base is not None:
                raise ValueError("A provider with a fixed base must return an explicit partial mapping")
            return result.take(result.sample_ids)
        if not isinstance(result, Mapping):
            raise TypeError("generate must return a MultimodalDataset or a constructor-field mapping")
        payload = dict(result)
        fixed = self._base if view_base is None else view_base
        base = fixed if base_ids is None or fixed is None else fixed.take(base_ids)
        ordered = None if base is None else base.take(payload.get("sample_ids", ()))
        sources = payload.get("sources", {})
        if not isinstance(sources, Mapping):
            raise ValueError("Provider sources must be a mapping of names to TensorSource")
        changed = {}
        if ordered is not None:
            for field in ("groups", "partitions"):
                if field in payload:
                    changed[field] = not np.array_equal(payload[field], getattr(ordered, field))
            if base_ids is not None:
                for field in ("name", "source_alignment"):
                    if field in payload:
                        changed[field] = payload[field] != getattr(ordered, field)
        inherit = _native.provider_fields({
            "fields": list(payload), "sources": list(sources), "changed": changed,
            "base": None if self._base is None else list(self._base.sources),
            "planned": None if view_base is None else list(view_base.sources),
            "labelled": base is not None and base.y is not None,
            "count": None if base is None else len(base), "rows": None if ordered is None else len(ordered),
            "assembly": self._recipe["params"]["_io_assembly"],
        })
        if ordered is None:
            return MultimodalDataset(**payload)
        payload.update({field: getattr(ordered, field) for field in inherit})
        payload["sources"] = {**ordered.sources, **sources}
        return MultimodalDataset(**payload).take(base.sample_ids)

    def materialize_view(
        self, sample_ids: Sequence[str], *, seed: int | None = None,
        context: Mapping[str, Any] | None = None, view_key: str | None = None,
    ) -> MultimodalDataset:
        """Generate one requested identity view without materializing the run cohort.

        ``generate_view(sample_ids=..., seed=..., params=..., context=...)``
        must return a partial constructor mapping over exactly those IDs. The
        fixed base supplies immutable identities, groups, partitions and
        targets. After ``materialize``, the effective PLAN cohort also fixes
        the source set and schema; views may replace a declared source but
        cannot introduce a new one. A graph scheduler must pass its authorized
        fold/sample view; this IO method cannot decide CV membership on its own.
        A scheduler-supplied ``view_key`` binds the requested IDs, seed, context
        and generated content for this provider instance. Keyed checkpoints use
        version 2; unkeyed standalone checkpoints retain version 1.
        """
        return self._view(sample_ids, seed, context, view_key, None)

    def _view(self, sample_ids: Sequence[str], seed: int | None, context: Mapping[str, Any] | None,
              view_key: str | None, saved: Mapping[str, Any] | None) -> MultimodalDataset:
        if self._generate_view is None or self._base is None:
            raise RuntimeError("View generation requires generate_view and a fixed base cohort")
        view_base = self._cohort
        if view_base is not None:
            self.state_dict()  # Refuse a mutated PLAN cohort before invoking the view callback.
        fixed_base = self._base if view_base is None else view_base
        ids = _identities(sample_ids, "view sample_ids")
        effective_seed = self.seed if seed is None else _seed(seed)
        effective_context = _json_mapping(self._context if context is None else context, "context")
        evidence = _native.provider_view({
            "sample_ids": ids, "view_key": view_key, "base": fixed_base.sample_ids,
            "previous": self._view_key_records.get(view_key) if isinstance(view_key, str) else None,
            "recipe": self._recipe, "seed": effective_seed, "context": effective_context,
        })
        output = self._generate_view(
            sample_ids=ids, seed=effective_seed,
            params=_json_mapping(self._params, "params"),
            context=_json_mapping(effective_context, "context"),
        )
        if not isinstance(output, Mapping):
            raise TypeError("generate_view must return a partial constructor-field mapping")
        cohort = self._assemble(output, base_ids=ids, view_base=view_base)
        schema_fingerprint = _view_schema_fingerprint(cohort)
        evidence = _native.provider_evidence({
            "state": evidence, "schema": schema_fingerprint, "frozen": self._view_schema, "saved": saved,
            "fingerprint": _cohort_fingerprint(cohort), "previous": self._view_key_records.get(view_key),
        })
        if view_key is not None:
            self._view_key_records[view_key] = _json_mapping(evidence, "view evidence")
        self._view_schema = schema_fingerprint
        object.__setattr__(cohort, "_data_provider_view_evidence", evidence)
        self._view_generated = True
        return cohort

    def view_state_dict(self, cohort: MultimodalDataset) -> dict[str, Any]:
        """Return a JSON checkpoint for a view, rejecting post-generation edits."""
        if not isinstance(cohort, MultimodalDataset):
            raise TypeError("view_state_dict requires a MultimodalDataset")
        state = getattr(cohort, "_data_provider_view_evidence", None)
        return self._checkpoint(state, view=True, cohort=cohort)

    def restore_view(self, state: Mapping[str, Any]) -> MultimodalDataset:
        """Regenerate an exact view from a checkpoint without changing run state."""
        saved = self._checkpoint(state, view=True)
        return self._view(saved["sample_ids"], saved["seed"], saved["context"], saved.get("view_key"), saved)

    def _produce(self, seed: int, context: dict[str, Any], saved: Mapping[str, Any] | None = None) -> MultimodalDataset:
        result = self._generate(seed=seed, params=_json_mapping(self._params, "params"), context=_json_mapping(context, "context"))
        cohort = self._assemble(result)
        schema = _view_schema_fingerprint(cohort) if self._generate_view is not None else None
        state = _native.provider_evidence({
            "state": {"recipe": self._recipe, "seed": seed, "context": context},
            "fingerprint": _cohort_fingerprint(cohort), "schema": schema,
            "frozen": self._view_schema if self._view_generated else None, "saved": saved,
        })
        self._cohort, self._state, self._view_schema = cohort, state, schema
        return cohort

    def materialize(self, *, seed: int | None = None, context: Mapping[str, Any] | None = None) -> MultimodalDataset:
        """Explicitly generate a cohort; failure preserves any previous cohort.

        An explicit context replaces the recipe context for this materialization
        and is recorded in checkpoints. The effective seed may be a native task
        seed without changing the provider's root recipe seed.
        """
        effective_seed = self.seed if seed is None else _seed(seed)
        effective_context = _json_mapping(self._context if context is None else context, "context")
        return self._produce(effective_seed, effective_context)

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON checkpoint, rejecting mutations of the stored cohort."""
        return self._checkpoint(self._state, view=False, cohort=self.cohort)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Regenerate from a checkpoint, then atomically verify and restore it."""
        saved = self._checkpoint(state, view=False)
        self._produce(saved["seed"], saved["context"], saved)

    def __len__(self) -> int:
        return len(self.cohort)

    def __getitem__(self, index: int) -> MultimodalDataset:
        """Select one positional sample as a one-row cohort, retaining axes."""
        cohort = self.cohort
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError("Provider index must be an integer")
        if index < 0 or index >= len(cohort):
            raise IndexError("Provider index out of range")
        return cohort.take([cohort.sample_ids[index]])

    def get(self, sample_ids: Sequence[str]) -> MultimodalDataset:
        """Select an explicitly ordered ID view without generating or fitting."""
        return self.cohort.take(sample_ids)

    def batches(
        self, batch_size: int, *, sample_ids: Sequence[str] | None = None,
        start: int = 0, drop_last: bool = False,
    ) -> ProviderBatches:
        """Iterate a bounded view in caller-specified order, without shuffling.

        ``start`` is a sample position within that view. CV, epochs, shuffling
        and worker sharding belong to callers/frameworks and must provide their
        own explicit sample-ID views.
        """
        return ProviderBatches(self, batch_size, sample_ids=sample_ids, start=start, drop_last=drop_last)


def _batch_end(position: int, count: int, batch_size: int, drop_last: bool) -> int | None:
    return _native.provider_batch({"position": position, "count": count, "batch_size": batch_size, "drop_last": drop_last})


class ProviderBatches(Iterator[MultimodalDataset]):
    """A bounded batch cursor over a materialized provider cohort.

    Resume with ``provider.load_state_dict(state['provider'])``, recreate the
    same batch view, then call ``batches.load_state_dict(state)``. Regeneration
    is explicit and happens once before cursor restoration. Loading batch state
    itself only verifies the already materialized content and configuration.
    """

    def __init__(
        self, provider: DataProvider, batch_size: int, *,
        sample_ids: Sequence[str] | None = None, start: int = 0, drop_last: bool = False,
    ) -> None:
        self._batch_size = batch_size
        self._drop_last = drop_last
        self._cohort = provider.cohort
        self._sample_ids = self._cohort.sample_ids if sample_ids is None else _identities(sample_ids, "selection sample_ids")
        _native.selected_rows(self._cohort.sample_ids, self._sample_ids)
        self._provider_state = provider.state_dict()
        self._position = start
        self._end = _batch_end(start, len(self._sample_ids), batch_size, drop_last)

    def __iter__(self) -> ProviderBatches:
        return self

    def __next__(self) -> MultimodalDataset:
        end = self._end
        if end is None:
            self._position = len(self._sample_ids)
            raise StopIteration
        batch = self._cohort.take(self._sample_ids[self._position:end])
        self._position = end
        self._end = _batch_end(end, len(self._sample_ids), self._batch_size, self._drop_last)
        return batch

    def state_dict(self) -> dict[str, Any]:
        """Serialize cursor and full view/provider identity as finite JSON."""
        return _native.batch_checkpoint({"fingerprint": _cohort_fingerprint(self._cohort), "current": {
            "provider": self._provider_state, "sample_ids": self._sample_ids, "batch_size": self._batch_size,
            "drop_last": self._drop_last, "position": self._position,
        }})

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Verify the regenerated cohort/view before changing the cursor."""
        saved = _native.batch_checkpoint({"current": self.state_dict(), "saved": _json_mapping(state, "checkpoint")})
        self._position = saved["position"]
        self._end = _batch_end(self._position, len(self._sample_ids), self._batch_size, self._drop_last)
