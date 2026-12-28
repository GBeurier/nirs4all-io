# Getting started

This guide uses the native `nirs4all-io` Python wheel. Its entry points
`infer`, `to_spec`, `validate` and `load` work with the public DatasetSpec
and DatasetPlan contracts.

```python
import nirs4all_io as nio
```

## The entry points

`nirs4all-io` exposes a small, stable seam:

| Call | Does | Returns |
|---|---|---|
| `nio.infer(input)` | inspect an input, propose a scored recommendation | `DatasetPlan` |
| `nio.to_spec(input)` | resolve / normalize into the canonical IR | `DatasetSpec` |
| `nio.validate(spec)` | structurally validate a spec | `None` (raises on error) |
| `nio.load(input)` | resolve → configure → materialize | the assembled summary (default) |

`DatasetPlan` and `DatasetSpec` are thin `dict` subclasses: they stay
subscriptable and JSON-serializable, accepted anywhere a mapping is, while
adding a readable `repr` and a few convenience accessors.

## Inferring a plan

`infer` inspects inputs and proposes a scored `DatasetPlan` without assembling
the dataset. It accepts a path (`str` or `Path`) or a list of files.

```python
plan = nio.infer("data/mango/", conventions=["nirs4all-classic"])

print(plan.recommendations)   # human-readable suggestions
print(plan.warnings)          # anything that looked off
print(plan.overall_score)     # ranking/triage score (uncalibrated)
print(plan.decisions())       # scored decisions: structure / signal_type / task_type / ...
```

Its signature is:

```python
nio.infer(input, conventions=None, *, params=None, file_params=None, hints=None)
```

```{note}
`DatasetPlan` scores are ordinal signals for ranking and triage. Each scored
decision carries an evidence trace, and close alternatives are flagged as
`ambiguous`. Use `params` and `file_params` for known parsing settings before
inference. Use the resolved specification to set explicit dataset choices.
```

## The canonical spec

`to_spec` normalizes an input into the canonical `DatasetSpec` (the versioned,
machine-validatable contract) without materializing anything. It accepts a path,
a list of files, or a config `dict`:

```python
spec = nio.to_spec("data/mango/", conventions=["nirs4all-classic"])

print(spec.name)
print(spec.schema_version)
print(spec.sources)

# A DatasetSpec is a dict subclass: subscriptable and JSON-serializable
import json
json.dumps(spec)
```

Its signature is:

```python
nio.to_spec(input, conventions=None, name=None)
```

You can validate any spec (a `DatasetSpec`, a mapping, or a JSON string)
structurally; `validate` raises `ValueError` on a malformed spec and returns
`None` otherwise:

```python
nio.validate(spec)
```

The `resolved_spec` produced by inference is itself a `DatasetSpec`, so you can
inspect or validate the spec a plan settled on:

```python
plan = nio.infer("data/mango/")
spec = plan.resolved_spec
if spec is None:
    raise ValueError("Choose the dataset sources and roles explicitly")
nio.validate(spec)
```

## Loading into a dataset

`load` materializes data. The Python wheel accepts paths, file lists,
configuration mappings, a resolved `DatasetPlan` and supported in-memory
arrays. Pass a JSON or YAML configuration file directly to IO, for example
`nio.load("data/wheat.yaml")`. IO looks for the files it names beside the
configuration. Use `base_dir` to choose another folder.

```python
# default target: the assembled structural summary (no nirs4all needed)
summary = nio.load("data/mango/", target="assembled", conventions=["nirs4all-classic"])

# build a real nirs4all SpectroDataset (lazy nirs4all import)
ds = nio.load("data/mango/", target="spectrodataset", conventions=["nirs4all-classic"])

# an explicit DatasetSpec / config dict also works
summary = nio.load({"sources": [{"id": "x", "role": "features", "input": "X.csv"}]})

# keep the target-agnostic data and manifest
package = nio.to_dataset_package(spec, limits={"max_rows": 200_000})
```

The full signature is:

```python
nio.load(
    input,
    *,
    target="assembled",
    conventions=None,
    name=None,
    base_dir=None,
    spectro_dataset_cls=None,
    limits=None,
)
```

- `target="assembled"` (default) returns the structural summary and requires
  only IO.
- `target="dataset_package"` or its alias `"package"` returns a target-agnostic
  `DatasetPackage`. `nio.to_dataset_package(...)` is the equivalent helper.
- `target="spectrodataset"` builds a real `nirs4all` `SpectroDataset` through
  the lazy adapter (the only `nirs4all` touch-point). Pass
  `spectro_dataset_cls=` to inject a recording double and exercise the adapter
  without `nirs4all` installed (used in tests).
- `limits` supplies host-selected read and shape bounds. `base_dir` binds
  relative names in an explicit specification to a local directory.
- Rust users can emit the DMD envelope with `to_dag_ml_data` or the bridge's
  `emit-dagml` binary. Choose a Python target from the preceding entries.

## A typical host flow

Infer, review the recommendation, validate the chosen specification and use
the output required by the host.

```python
plan = nio.infer("data/mango/")
spec = plan.accept(name="Reviewed mango dataset")
nio.validate(spec)
summary = nio.load(spec)
```

## Where to go next

- [Public API](API.md) documents entry points and host-controlled read limits.
- [Dataset configurations](DATASET_CONFIGURATIONS.md) documents inputs, fields,
  joins, selectors and declared partitions.
- [Saving and reopening datasets](DATASET_EXCHANGE.md) lists the supported
  documents and replay operations.
- [Host integration](HOST_INTEGRATION.md) describes the output choices and
  the limits of the SpectroDataset projection.
- [Versioning](VERSIONING.md) covers the independent schema versions.
