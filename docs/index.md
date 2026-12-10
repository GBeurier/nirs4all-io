# nirs4all-io

**Dataset assembly for the nirs4all ecosystem.** `nirs4all-io` resolves declared
inputs, proposes roles, and assembles features, targets, metadata and
partitions. A versioned DatasetSpec records source roles, relational joins and
loading choices. Hosts can use the assembled data directly or request a
SpectroDataset for the [nirs4all Python SDK](https://nirs4all.readthedocs.io/en/latest/).

[`nirs4all-formats`](https://nirs4all-formats.readthedocs.io/en/latest/) owns
vendor decoding. The Python wheel imports `nirs4all` only when adapting a
result to SpectroDataset.

```{note}
The native wheel supports CSV-family, Parquet and typed XLSX/XLSM tables, along
with NumPy array inputs. Gzip and ZIP table loading handles tabular bytes.
Import vendor data through a supported Formats reader and the named-record
route, or use a [declared import operation](MULTIMODAL_IMPORT.md).
```

For the contributor workflow, see [Coding agent instructions](https://github.com/GBeurier/nirs4all-io/blob/main/AGENT_OPERATIONS.md).

## The pipeline

### Input and output surfaces

| Entry point | Inputs | Output |
| --- | --- | --- |
| Native Python wheel / Rust facade / CLI | Supported table paths, file lists, directories and explicit specifications | Assembled summary. Python also exposes full arrays, DatasetPackage and SpectroDataset. |
| C ABI / R `load_summary` | Same filesystem facade through JSON | Assembled summary JSON |
| Rust core / WASM assembly | Named byte buffers and explicitly decoded records | Assembled dataset; no filesystem access |

Integer join/group keys retain exact i64 identity, including beyond 2^53.
Exactly integral in-range floats match integers; `0.0` and `-0.0` match.
Strings and booleans keep their distinct key types. Missing keys never join.
This compares sample identities, not rounded spectral measurements.

The native filesystem facade enforces host-selected read and shape limits.
Path authorization remains a host responsibility. The Rust role-tagged
adapter provides directory confinement for its explicit file profile.
See the [public API](API.md#native-resource-budgets-published-wheel-and-rust-facade).

The assembly pipeline uses four stages. Inference is optional when a
specification already declares the roles and inputs.

```
inputs ──► RESOLVE ──► INFER ──► CONFIGURE ──► MATERIALIZE ──► assembled data
              (InputSet)  (DatasetPlan, scored)   (DatasetSpec)
```

- **RESOLVE** — normalize whatever you passed (path, glob, list, dict, arrays)
  into a concrete `InputSet`.
- **INFER** — inspect the inputs and propose a confidence-scored `DatasetPlan`
  (roles, columns, structure, signal/task type), with an evidence trace per
  decision. Scores are for ranking/triage, not calibrated probabilities.
- **CONFIGURE** — settle on a versioned, machine-validatable `DatasetSpec`, the
  canonical contract.
- **MATERIALIZE** — assemble the declared data. Python can return a structural
  summary, a DatasetPackage or a SpectroDataset.

## Quickstart

```python
import nirs4all_io as nio

# Inspect a directory and get a scored recommendation (DatasetPlan)
plan = nio.infer("data/mango/", conventions=["nirs4all-classic"])
print(plan.recommendations)
print(plan.overall_score)

# Materialize the assembled structural summary (no nirs4all needed)
summary = nio.load("data/mango/", conventions=["nirs4all-classic"])

# Or build a real nirs4all SpectroDataset
ds = nio.load("data/mango/", target="spectrodataset", conventions=["nirs4all-classic"])

# An explicit DatasetSpec / config dict also works
summary = nio.load({"sources": [{"id": "x", "role": "features", "input": "X.csv"}]})
```

See [Getting started](getting_started.md) for a fuller walk-through and
[Installation](installation.md) to install the package.

```{toctree}
:hidden:
:caption: Guide

installation
getting_started
HOST_INTEGRATION
```

```{toctree}
:hidden:
:caption: Reference

API
DATASET_CONFIGURATIONS
PRODUCER_EVIDENCE
DATASET_EXCHANGE
MULTIMODAL_IMPORT
IO_XLG_QUALIFICATION
RAGGED_SERIES
VERSIONING
```

```{toctree}
:hidden:
:caption: Project

development
```

## The nirs4all ecosystem

<!-- RTD slugs are assumed equal to the repo name; edit a :link: URL below if a slug differs at import. -->

::::{grid} 1 2 2 2
:gutter: 2

:::{grid-item-card} nirs4all
:link: https://nirs4all.readthedocs.io/en/latest/
Main Python modelling library — pipelines, SpectroDataset, predictions.
:::
:::{grid-item-card} nirs4all-formats
:link: https://nirs4all-formats.readthedocs.io/en/latest/
Rust readers for ~58 NIRS/spectroscopy file formats (nirs4all-io reads vendor files through this).
:::
:::{grid-item-card} nirs4all-methods
:link: https://nirs4all-methods.readthedocs.io/en/latest/
Portable C-ABI PLS/NIRS engine (libn4m) + bindings.
:::
:::{grid-item-card} nirs4all-datasets
:link: https://nirs4all-datasets.readthedocs.io/en/latest/
Curated DOI-pinned NIRS dataset catalog (n4a-datasets).
:::
:::{grid-item-card} nirs4all-core
:link: https://nirs4all-core.readthedocs.io/en/latest/
Canonical portable aggregate distribution (Rust, Python, R, WASM, MATLAB/Octave).
:::
:::{grid-item-card} dag-ml
:link: https://dag-ml.readthedocs.io/en/latest/
Reproducible, OOF/leakage-safe ML coordinator.
:::
:::{grid-item-card} dag-ml-data
:link: https://dag-ml-data.readthedocs.io/en/latest/
Typed sample-aligned multi-source data contracts.
:::
::::
