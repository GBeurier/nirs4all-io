<!-- SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later -->
# Python binding (pyo3 / maturin)

A thin pyo3 wrapper over the single `nirs4all-io` Rust core (the facade crate) —
all RESOLVE → INFER → CONFIGURE → MATERIALIZE logic lives in Rust; Python only
adapts the results. Pass the path of a JSON or YAML configuration to `load`.
IO reads the configuration and its fold files without a Python YAML dependency.

## Layout (mixed maturin)

- Native extension `nirs4all_io._native` (the pyo3 module, built from `src/lib.rs`).
- Python package `nirs4all_io` (under `python/`) that wraps `_native` and adds the
  lazy `SpectroDataset` adapter (`_adapter.py`).

`numpy` and `pandas` are wheel runtime dependencies — they back the full-array
`SpectroDataset` reconstruction and are **not** `nirs4all`.

## Build & install

```bash
maturin develop          # build + install into the active venv (dev)
maturin build            # build an abi3 wheel (abi3-py311)
pip install <wheel>      # install the built wheel
```

Requires Python ≥ 3.11. See `PACKAGING.md` for the abi3 wheel / `nirs4all-formats`
reuse details.

## API

All functions are re-exported from `nirs4all_io`.

| Function | Signature | Returns |
|---|---|---|
| `detect_task_type` | `detect_task_type(y, threshold=0.05)` | `(task_token: str, confidence: float)` |
| `detect_target_task` | `detect_target_task(y)` | the same pair, for targets that can be class names |
| `parse_fold_file` | `parse_fold_file(path, format="auto")` | `list[(train, validation)]` of row numbers, or of names when a CSV file names its samples in `sample_id`, `id` or `sample` |
| `fold_file_format` | `fold_file_format(path)` | `"csv"`, `"json"`, `"yaml"`, `"txt"` or `None` |
| `infer` | `infer(input, conventions=None)` | a `DatasetPlan` (data input only) |
| `to_spec` | `to_spec(input, conventions=None, name=None)` | a `DatasetSpec` |
| `validate` | `validate(spec)` | `None`; raises `ValueError` if invalid |
| `load` | `load(input, *, target="assembled", conventions=None, name=None, base_dir=None, spectro_dataset_cls=None)` | summary dict, `DatasetPackage`, or a `SpectroDataset` |
| `to_dataset_package` | `to_dataset_package(input, *, conventions=None, base_dir=None, name=None)` | a target-agnostic `DatasetPackage` |
| `describe_dataset_package` | `describe_dataset_package(input, *, conventions=None, base_dir=None, name=None, canonical=False)` | package summary dict or canonical JSON |
| `to_spectrodataset` | `to_spectrodataset(full, *, spectro_dataset_cls=None)` | a `SpectroDataset` |
| `load_rows` | `load_rows(input=None, *, target=None, metadata=None, conventions=None, name=None, base_dir=None, signal_type=None, rows=None, matrices=None, limits=None)` | `(rows, matrices)`: what is declared about the rows, and one matrix for each source, in float64 when it comes from `input`. It is the function `read_dataset` of Rust |
| `describe_rows` | `describe_rows(input, *, conventions=None, name=None, base_dir=None, signal_type=None, rows=None)` | the arguments of `load_rows` for the same dataset, with absolute paths, its name and its settings, without reading its data |
| `declare_settings` | `declare_settings(dataset, declared)` | puts the `repetition`, the `aggregate` and the task type of a user on a dataset in memory, and keeps its other settings |
| `sample_column` | `sample_column(rows)` | the metadata column that names the sample of each row, as a run reads it |
| `header_unit` | `header_unit(name)` | the one name of a unit of the headers, as `cm-1` for `wavenumber` |
| `normalize_signal_type` | `normalize_signal_type(name)` | the name of a signal in a specification, from any of its names, as `"reflectance%"` from `"%R"`; raises `ValueError` with the list if unknown |
| `dataset_item` | `dataset_item(rows, matrices, *, targets_read=False)` | the record of a training, with its folds and its aggregation. `rows` comes from `load_rows` or from `source_rows`, `target_columns` and `metadata_columns` for arrays |

**Inputs** (`input`) accept a `str` path, a `pathlib.Path`, a sequence of either
(file list), or a `dict` (a spec). `validate` additionally accepts a JSON string.

**Task detection (unreleased source candidate).** The new export delegates once
through the native f64 owner and returns `regression`, `binary` or `multiclass`
with its confidence. It is a scored pair, distinct from the SDK `TaskType` enum.
Input is converted by `np.asarray(y).ravel().astype(float).tolist()` without
mutation: scalars, rectangular lists, noncontiguous arrays, booleans and numeric
strings are accepted; object `None` becomes NaN. Empty/all-NaN input returns
`("regression", 0.0)`. Unconvertible labels and ragged inputs raise NumPy's
conversion errors. Complex-to-real conversion warnings propagate.

Thresholds use native f64 extraction with no clamp, including negative, infinite
or NaN thresholds. For fractional values, a NumPy float32 threshold can differ
from reference arithmetic because the owner compares in f64. Invalid threshold
types raise native extraction errors even for integer observations. Infinities
return `("regression", 0.8)`; reference-only NumPy arithmetic warnings for them
are not reproduced. Conversion warnings remain observable. No NumPy dependency
floor qualification is implied.

This describes candidate source, not availability in a named released version.
The delivery source map identifies the candidate. Native/wheel qualification is
separate: the candidate wheel and native hashes must differ from the retained
published artifact, with exactly one `_native.abi3.so` member, matching RECORD
and installed bytes, strict isolated origins, and no eager SDK import. No
consumer dependency or release is authorized by this source change.

**Typed results.** `infer` returns a `DatasetPlan` and `to_spec` a `DatasetSpec`.
Both subclass `dict` — they stay subscriptable, JSON-serializable, and valid
inputs to `validate` / `load` — and add a readable `repr` plus convenience
accessors:

- `DatasetSpec`: `.name`, `.schema_version`, `.sources`.
- `DatasetPlan`: `.overall_score`, `.resolved_spec` (a `DatasetSpec`),
  `.recommendations`, `.warnings`, and `.decisions()` (the scored
  structure/signal_type/task_type decisions, keyed by kind).

```python
>>> plan = nio.infer("/data/run")  # holds X.csv and Y.csv
>>> plan
DatasetPlan(overall_score=0.683, structure='x_y_separate'(0.85), signal_type='unknown'(0.4), task_type='regression'(0.8))
>>> plan.decisions().keys()
dict_keys(['structure', 'signal_type', 'task_type'])
>>> plan.resolved_spec
DatasetSpec(name='dataset', schema_version=1, sources=[train_x:features, train_y:targets])
```

**`load` targets:**
- `target="assembled"` → the rounded structural summary dict (no `nirs4all`).
- `target="dataset_package"` / `target="package"` → a target-agnostic
  `DatasetPackage` with payload manifest hashes and an assembled view.
- `target="spectrodataset"` → a real nirs4all `SpectroDataset`, built via a **lazy**
  `nirs4all` import inside the adapter. This is the **only** `nirs4all` touch-point;
  `import nirs4all_io` never imports `nirs4all` (enforced by
  `tests/test_import_boundary.py`). Inject `spectro_dataset_cls=` to drive the
  builder with a double (testing without nirs4all).

## Usage

```python
from pathlib import Path
import nirs4all_io as nio

task, confidence = nio.detect_task_type([0, 1])  # ("binary", 0.9)

plan = nio.infer(Path("/data/run"))            # DatasetPlan (typed dict)
spec = nio.to_spec("/data/run")                # DatasetSpec (typed dict)
nio.validate(spec)                             # raises ValueError if invalid

print(spec.schema_version, len(spec.sources))  # convenience accessors
print(plan.decisions())                        # scored inference decisions

summary = nio.load("/data/run")                # target="assembled" (default)
package = nio.to_dataset_package("/data/run")  # target-agnostic package
ds = nio.load("/data/run", target="spectrodataset")   # nirs4all SpectroDataset
```

## Test

```bash
pytest bindings/python/tests
```

The separate installed-candidate gate uses `N4IO_TEST_WHEEL` for the exact built
wheel and `N4IO_TEST_SOURCE_MAP` for its gzipped delivery source map. Run the
native tests and import-boundary test from an isolated working directory with
`PYTHONPATH` unset, interpreter `-I -B`, an empty pytest configuration and
`--import-mode=importlib`. The tests require real installed native origins;
source-only static/marshalling checks cannot satisfy this gate.
