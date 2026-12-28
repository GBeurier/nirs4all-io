<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/horizontal-dark.svg">
    <img alt="nirs4all-io" src="assets/brand/horizontal.svg" width="440">
  </picture>
</p>

# nirs4all-io

**Dataset assembly for nirs4all.** `nirs4all-io` resolves named inputs,
proposes dataset roles, and materializes features, targets, metadata,
identities and declared partitions. A versioned DatasetSpec records the
source roles, selectors and joins. The supported input forms depend on the
binding. [`nirs4all-formats`](https://github.com/GBeurier/nirs4all-formats)
owns vendor file decoding.

Part of the [open-source NIRS tools](https://nirs4all.org/open-source-nirs-tools.html)
ecosystem: file readers, datasets, methods, browser modelling, reproducible pipelines,
papers, benchmarks, and release dashboards for near-infrared spectroscopy.

```
inputs ──► RESOLVE ──► INFER ──► CONFIGURE ──► MATERIALIZE ──► SpectroDataset / DatasetPackage
              (InputSet)  (DatasetPlan, scored)   (DatasetSpec)    or dag-ml-data envelope (Rust bridge)
```

## Public interfaces

The Rust workspace provides the production assembler. The native Python wheel
returns a structural summary by default and also supports DatasetPackage and
SpectroDataset outputs. The Rust bridge exposes `to_dag_ml_data` and
`emit-dagml` in `crates/nirs4all-io-dagml`, along with identity-selected
providers for supported representations. The [public API](docs/API.md) and
[binding qualification](docs/IO_XLG_QUALIFICATION.md) name the available
operations and limits. [Contributing](CONTRIBUTING.md) covers development. See [Coding agent instructions](AGENT_OPERATIONS.md) for the pull request workflow.

## Public dataset transport

`nirs4all_io.public_dataset.dataset` accepts named host arrays or a versioned
`nirs4all.dataset.v1` record, preserving sample IDs, observation origins,
partitions and fixed folds. IO reads JSON and YAML in every binding. In a YAML
configuration, `name: 001` keeps the leading zeros and a repeated key is refused.
JSON/YAML input and portable numeric storage use the
same validation and content-byte contract as Rust and JavaScript.

```python
from nirs4all_io.public_dataset import dataset

cohort = dataset({"spectra": [[1.0, 2.0], [3.0, 4.0]]}, y=[5.0, 6.0],
                 sample_ids=["a", "b"], origin_ids=["plant-a", "plant-b"],
                 fold_ids=["fold-0", "fold-1"])
record = cohort.to_dict()
```

For target-free multimodal replay through
`nirs4all_io.multimodal_runtime.multimodal_runtime_input`, install the optional
Data binding with `pip install "nirs4all-io[dagml]"`. The published JavaScript
package exposes the equivalent transport through `@nirs4all/io-wasm/public-dataset`.

## Quick start

```python
import nirs4all_io as nio

# Inspect a directory and get a scored recommendation
plan = nio.infer("data/mango/", conventions=["nirs4all-classic"])
print(plan.recommendations)

# Materialize a spec/plan/input into a SpectroDataset or target-agnostic package
ds = nio.load(plan, target="spectrodataset")
ds = nio.load({"sources": [{"id": "x", "role": "features", "input": "X.csv"}]})
pkg = nio.to_dataset_package(plan)

```

For versioned file recipes and embedded dataset records, see
[Saving and reopening datasets](docs/DATASET_EXCHANGE.md).

## What can it load?

[Dataset configurations](docs/DATASET_CONFIGURATIONS.md) documents inputs,
column selectors, joins, partitions, folds and loading parameters.

## Language bindings

One Rust core, thin wrappers per language (all over the same canonical-JSON
contract). See [`COMPAT.md`](COMPAT.md) for the full operation matrix.

- **CLI** — `nirs4all-io` (`infer` / `to-spec` / `validate` / `load`; `emit-dag-ml-data` points to the bridge crate).
- **dag-ml-data bridge** — `crates/nirs4all-io-dagml` (`to_dag_ml_data` / `emit-dagml`), validated by the cross-CLI conformance gate.
- **Rust DATA package provider** — `PackageProvider::from_package` or
  `from_package_source`, for one selected dense numeric source plus aligned
  target tables; multi-source fusion and N-D payloads stay on explicit
  `dag-ml-data` provider paths.
- **Python** (pyo3/maturin) — [`bindings/python`](bindings/python/README.md); the only surface that builds a real `SpectroDataset`.
- **R** (`.Call` over the C ABI) — [`bindings/r`](bindings/r/README.md). R-universe can lag the latest RC tag until its rebuild catches up; use the GitHub Release source tarball for exact-version validation, or install the current R-universe build with:
  ```r
  install.packages("nirs4allio", repos = c("https://gbeurier.r-universe.dev", getOption("repos")))
  ```
- **MATLAB / Octave** (MEX over the C ABI) — [`bindings/matlab`](bindings/matlab/README.md).
- **WASM / JS** (wasm-bindgen, fs-free) — [`bindings/wasm`](bindings/wasm/README.md).

## Design principles

- **Self-contained**: no runtime dependency on `nirs4all`. The only touch-point
  is a lazy import of the `SpectroDataset` class at materialization.
- **Parsers live in `nirs4all-formats`**: vendor byte-decoding is never
  reimplemented here; tabular loading logic is copied from `nirs4all`
  (see [`COPY_PROVENANCE.md`](COPY_PROVENANCE.md)).
- **Versioned, machine-validatable `DatasetSpec`** is the canonical contract.

## License

`nirs4all-io` is dual-licensed open-source — **`CeCILL-2.1 OR AGPL-3.0-or-later`** (your choice) —
with an optional **commercial license** for closed-source / SaaS use. For any commercial use, contact
<nirs4all-admin@cirad.fr>. See [`LICENSING.md`](LICENSING.md), the texts under [`LICENSES/`](LICENSES/),
and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

### Rust compiler support

The file-loading facade, C ABI, CLI, DAG-ML bridge and native Python binding
require Rust 1.88. Their private Parquet/Arrow 60 reader retains ZSTD support
through the patched codec graph. The public dataset/frame DTOs do not expose
Arrow `RecordBatch` types; the fs-free core and WASM source stay separate.
