# Public API

The native Python package and Rust facade expose the versioned DatasetSpec
and DatasetPlan contracts, materialization entry points and DatasetPackage
payloads. See [Getting started](getting_started.md) for a Python walkthrough
and [host integration](HOST_INTEGRATION.md) for output selection and binding
responsibilities.

## Entry points

### Legacy file loading options

For each train/test X, Y and metadata (`*_group`) source, effective options use
the same precedence: root shorthand < `global_params` < `train_params` or
`test_params` < the role-specific `train_y_params`, `test_group_params`, etc.
The last explicitly supplied value wins; `has_header: false` is not a missing
value. For example, separate headerless target files require their own
`*_y_params: {has_header: false}` when the feature/global setting has headers.
Normalization retains these role settings when column filters are present.
Canonical `sources` documents use their explicit source and global parameters.

### Native resource budgets (published wheel and Rust facade)

The native materialization path accepts a **host-owned** `LoadLimits` policy,
separate from `DatasetSpec`. It never reads a policy from dataset contents and
does not change the spec, canonical JSON or package fingerprint. Existing calls
use finite defaults.

```python
import nirs4all_io as nio

summary = nio.load("X.csv", limits={"max_rows": 200_000, "max_cells": 10_000_000})
package = nio.to_dataset_package("X.csv", limits={"max_file_bytes": 64 * 1024**2})
# Explicit trusted-host choice; never infer this from the input:
summary = nio.load("X.csv", limits="unlimited")
```

All fields are positive integers; omitted fields keep their defaults. Unknown
fields and zero values fail before reading data. `None` selects defaults.

| Field | Default |
| --- | ---: |
| `max_file_bytes` | 2 GiB |
| `max_total_bytes` | 8 GiB |
| `max_decoded_file_bytes` | 4 GiB |
| `max_decoded_total_bytes` | 16 GiB |
| `max_files` | 100,000 reads |
| `max_record_bytes` | 64 MiB (CSV record) |
| `max_field_bytes` | 16 MiB (CSV field) |
| `max_rows` | 10,000,000 |
| `max_columns` | 1,000,000 |
| `max_cells` | 1,073,741,824 |

These are compatibility ceilings, **not guarantees of adequate RAM**: a billion
cells can consume many GiB plus assembly overhead. Application hosts should
tighten them; Studio's separate role-tagged policy remains stricter. Legitimate
larger workloads may raise individual fields or explicitly choose `"unlimited"`;
integer-overflow checks still apply.

One load accounts for config, sources/variations, index files and fold files,
including repeated reads. Regular-file size and actual bounded reads are checked;
gzip/ZIP decompression stops at the decoded allowance. CSV decoding enforces
record/field and table shape limits. Parquet checks declared rows, projected
columns and uncompressed column sizes before decoding, then checks actual Arrow
batch size and rows before copying into owned cells. Concatenation and joins
check their resulting shapes before output allocation, including one-to-many
join expansion. Shape ceilings apply to each intermediate/result table, not the
sum of all retained tables. Decoded bytes are not a process RSS bound: third-party
decoder internals, cell objects, cloning and host-owned inputs add overhead.

Rust exposes `api::load_assembled_with_limits`,
`materialize::assemble_with_limits` and `materialize::loaders::read_table_with_limits`.
CLI: `nirs4all-io load X.csv --limits '{"max_rows":200000}'` (trusted opt-out:
`--limits '"unlimited"'`). C ABI 0.3 adds
`n4io_load_summary_with_limits(ctx, input, conventions, limits_json, out)`;
the old `n4io_load_summary` remains ABI-compatible and uses defaults. R accepts
`nio_load(input, limits=list(max_rows=200000))`; MATLAB/Octave accepts
`nirs4all_io.load_summary(input, [], struct('max_rows', 200000))`.

The native policy covers file-backed assembly of supported tables, including
CSV, gzip/ZIP CSV, Parquet and typed XLSX. The filesystem-free WASM API has its
own entry points and limits. Already-materialized `DatasetPackage` objects are
returned or adapted without revalidating their memory use.
`infer`, `validate` and `to_spec` are not configurable materialization entry
points. Hosts remain responsible for their own input buffers, directory
enumeration, decoder isolation and stricter process-level resource limits.

### Python inspection and validation

```python
import nirs4all_io as nio

plan = nio.infer("data/mango/", conventions=["nirs4all-classic"])
print(plan.recommendations, plan.warnings)
spec = plan.accept()
nio.validate(spec)
summary = nio.load(spec)
package = nio.to_dataset_package(spec)
```

`nio.to_spec(input, conventions=None, name=None)` resolves an input into a
JSON-serializable DatasetSpec without assembling a dataset. It returns one
mapping. `nio.validate(spec)` checks the declaration and raises on failure.

### Reading refusals

| Surface | Failure contract |
| --- | --- |
| Rust | `SpecError` carries a human-readable message. |
| Python | Invalid owner configurations and materialization failures surface as `ValueError`. |
| WASM | Assembly and validation throw an `Error` with the owner message. `decodeAssembledFull` throws `TypeError` for invalid or unsupported transport. |
| C ABI | `N4IO_ERR_SPEC` covers specification and materialization errors. Invalid arguments and ABI/version admission have distinct status codes. Read the context error buffer for the message. |

Use the status or exception class for programmatic handling and present the
message to the user. For example, a reserved target/feature overlap identifies
the column and source, and a missing ENVI companion identifies the bound files
or sample. The [DMD bridge](DATASET_EXCHANGE.md#typed-views-for-analysis) exposes the
provider's typed errors for invalid views, stale handles and fingerprint mismatch.

### `load` signature

```python
nio.load(input, *, target="assembled", conventions=None, name=None,
         base_dir=None, spectro_dataset_cls=None, limits=None)
```

- `target="assembled"` (default) returns a structural summary dictionary.
- `target="spectrodataset"` lazily imports `nirs4all.data.SpectroDataset`.
  Tests can supply an alternative class through `spectro_dataset_cls`.
- `target="dataset_package"` returns the public target-agnostic `DatasetPackage`
  summary/manifest wrapper; `target="package"` is an alias.
- The Rust bridge exposes `to_dag_ml_data(&AssembledDataset)` and the
  `emit-dagml` binary. Selecting `target="dag-ml-data"` in Python raises
  `NotImplementedError`.

`load` returns what the files hold: training and test spectra of different widths
stay different, and `DatasetConfigs.from_io` of the Python SDK checks the alignment.

### Reference Dataset Adapter

Catalog/reference dataset objects can be handed to IO without creating a package
dependency cycle by exposing:

```python
def to_io_spec(self) -> dict | tuple[dict, pathlib.Path]: ...
```

`nirs4all-datasets.NirsDataset` uses this seam: it publishes a normal
`DatasetSpec` over its verified local canonical files, then IO owns the usual
load, join and package materialization. The catalog supplies paths and roles.
Vendor record decoding belongs to Formats.

### Rust named spectral records

Decode vendor data with Formats, then pass the records to IO as named
`InMemorySource` values with `SourcePayload::Records`. Use
`infer_decoded_records` to propose a DatasetSpec over the same source names and
`assemble_in_memory` to execute it. The browser's decoded-record entry points
use the same scalar projection.
Native file-backed table loading refuses recognized JCAMP-DX spectra named
`.dx`, `.jdx` or `.jcamp` and directs callers to the decoded-record route.

The loading parameter `format.signal` names the signal to load. Without it, IO
applies the [default-signal rule of Formats](https://github.com/GBeurier/nirs4all-formats/blob/main/docs/DATA_MODEL.md#default-signal):
a spectrum of the sample, and a reference or dark only if the file holds nothing
else. The rule reads `signal_type` and `role` of each signal and `signal_type` of
its record; a host that builds records itself should set them. Signals without
values are not considered. All records of a file use the same signal, and a name
that is not in the file is refused.
The projection keeps the selected signal's band order, coordinates and unit.
The inferred spec assigns scalar metadata and targets to their own roles.
Structured fields such as JCAMP's labeled data record object remain in the
original Formats record alongside its provenance. A tabular selector for a
structured field is refused. Signal, target and metadata columns must have
distinct names. Supply any label needed by the table as an explicit scalar
metadata or target field in the source records.

### Rust ENVI cube regions

`nirs4all_io::materialize::read_envi_cube_region` opens an ENVI Standard header
and its Formats-resolved binary companion. Pass a `CubeWindow` with half-open
row and column ranges in source pixel coordinates. The returned shape and
byte order are `[height, width, bands]` and little-endian. The band dimension
varies fastest. The region carries the source origin, the owner's three
ordered coordinate arrays and units, spatial metadata and provenance.
An omitted end uses the corresponding source dimension. An out-of-bounds
window is refused by Formats.

An observed voxel has validity byte 1. Formats reports ignored and nonfinite
values as missing. IO stores zero and validity byte 0 for each such voxel.
Samples retain their stored values. The `io_envi_calibration` metadata contains
the declared gain, offset, reflectance scale, band widths, units and band
quality available from Formats. The bad-band list (`bbl`) describes band
quality independently of voxel validity.
The supported exact types are uint8, int16, int32, float32, float64, uint16
and uint32. Formats normalizes values through float64, so IO refuses
ENVI's int64 and uint64 types for this exact-storage operation. A malformed
data-ignore value or calibration field also refuses.

The companion must resolve within the header directory. Formats streams the
companion once to establish its provenance digest, then uses range reads for
the requested region. IO checks host file and total-byte limits at admission
and checks the exact region footprint against cell and decoded storage limits
before decoding. Replaying several regions of one bound scene reuses admission.

### Rust `DatasetPackage` provider (DATA-002)

`crates/nirs4all-io-dagml` exposes a production-shaped, Rust-only bridge from
the canonical package into `dag-ml-data`:

```rust
let provider = PackageProvider::from_package(&package)?;
// For a package with several feature sources, select one; this is not fusion.
let provider = PackageProvider::from_package_source(&package, "nir")?;

let names = provider.target_names();
let features = provider.feature_block_f64(view_handle)?;
// Several scalar targets: per-target values and explicit validity.
let targets = provider.multi_target_block(view_handle)?;
```

The provider retains the package manifest root as the exact data-content
fingerprint (and target-content fingerprint when targets exist), preserves
stable target-column order, and exposes a typed row-major f64 feature block.

Targets keep their observation masks. A complete record with several targets
of one kind is one DMD matrix target (`targets`, one vector per sample) served
by `target_block`. When any target cell is unobserved, each column is instead
its own scalar DMD target whose table holds exactly that column's observed
samples; `target_ids()` lists them in `target_names()` order. Unobserved cells
are never stored as values: `multi_target_block` returns, for every view
sample, each target's value or `null` with a `false` validity bit, and
`target_block` serves a single target only for views whose samples all observe
it. A target observed on no sample stays declared and is entirely invalid.
Fitting only on a target's observed training rows, and refusing a target
without one, belong to the runtime (DAG-ML).
DATA-002 accepts one selected dense numeric matrix; it refuses N-D, sequence,
record, mask, URI and processing-stack payloads rather than flattening them.
Multi-source fusion remains an explicit `dag-ml-data` provider concern. This
does not add a Python `load(..., target="dag-ml-data")` mode.

### Rust spectral projection

`nirs4all_io_core::public_dataset::materialize_spectral_projection` attaches
a producer's fixed-grid result to an existing public dataset. Pass the input
record, the source name, and the declared `test` or `predict` partition. Pass
the producer rows as a projection object:

```json
{
  "source_id": "nir",
  "sample_ids": ["sample-b", "sample-a"],
  "array": {"dtype": "float64", "shape": [2, 2], "values": [[4.5, 6.0], [1.5, 2.0]]},
  "axis_coordinates": [4100, 4700],
  "axis_unit": "cm^-1"
}
```

The dataset must contain one complete floating-point `signal_1d` source. The
input and output wavelength grids must be explicit, finite and strictly
ascending. IO refuses output coordinates outside the input domain, a different
unit, and any missing, extra or duplicate projected sample ID.

The result follows the input record's apply order and includes only rows in the
selected partition. The output preserves group, origin, experimental-unit,
repetition, partition and optional target metadata. The new wavelength descriptor
defines the output columns. The returned `nirs4all.spectral-projection.v1`
provenance contains the input and output source-schema and dataset-content
fingerprints and the ordered output row-relation fingerprint. The caller owns
validation of the fit schema, the producer method and its fitted state.

## Integration contracts

- **No runtime `nirs4all` dependency.** `import nirs4all_io` never imports `nirs4all`
  (enforced by `tests/test_import_boundary.py`); only `target="spectrodataset"` lazily does.
- **`DatasetSpec` round-trips** through dict/YAML/JSON and is structurally validated.
- The [qualification record](IO_XLG_QUALIFICATION.md) identifies exercised
  cross-language operations and their limits.

### Rust host adapter for role-tagged Studio configs

The Rust facade exposes `to_spec_role_tagged(config, name)`,
`load_role_tagged_assembled(config, dataset_root, name)`, and
`load_role_tagged_assembled_with_limits(config, dataset_root, name, limits)`.
The latter accepts a validated `RoleTaggedReadLimits` policy. The compatibility
entry point allows 256 MiB per file and 512 MiB in aggregate with no separate
record, field or shape ceiling. A custom file or aggregate limit may only
tighten these ceilings. The adapter translates Studio's `config.files` input
shape into a DatasetSpec for materialization.

The accepted slice is deliberately closed: explicit train X/Y are required;
test X/Y and metadata, homogeneous multi-target selection, aggregation, and
file/inline folds are optional. `files` array order is authoritative. The numeric `source` member is validated
as a non-negative UI annotation but does not reorder or group files; `null`,
legacy `0`, positive 1-based labels, gaps, and duplicate labels are accepted.
Non-null `multi_source`, heterogeneous target tasks, ambiguous
`classification`, and column-sourced folds still fail closed.

Known descriptive target members (`unit`, `classes`, `label`, `description`)
are bounded and validated, then omitted from DatasetSpec because they do not
alter loading. The adapter checks `default_target` against the selected set.
DatasetSpec v1 has no default-target field. Target selection filters Y columns
and preserves their order in the Y file.

Materialization opens every relative path through a capability-rooted directory
handle, rejects absolute paths outside the canonical root, deduplicates opened
file identities, checks regular-file metadata before allocation, and reads at
most the smaller remaining per-file/aggregate budget plus one byte from those
already-open handles. The existing CSV decoder then checks record, field, row,
column, and cell limits before copying an accepted record into owned cell
strings. Record/field byte counts exclude delimiters and CSV quoting; rows
exclude the header, and cells cover both decoded fields and the rectangular
frame allocation. The
scientific parser and assembly remain the existing fs-free IO core; no checked
path is reopened. The boundary caps the serialized config at 1 MiB, files at
64, targets at 64, each file at 256 MiB, and aggregate input bytes at 512 MiB.
The confined role-tagged profile rejects compressed `.gz` and `.zip` inputs.
Native tabular loading supports both containers under its separate read policy.

## Native Python input adapters

The production Python binding accepts NumPy `X`, `(X, y)`, `(X, y, split)` and
`{"X": X, "y": y, "metadata": frame}`. Arrays are transported as typed frames to
the existing Rust in-memory assembler; the binding does not implement a second
join or partition engine. Split labels are explicitly `train`, `test` or
`predict`, exactly one per row; no random split is inferred. X-only input retains
the historical `predict` partition. Missing array values remain missing without
dropping observations or features. Shape and byte limits are admitted before
array-to-list conversion and checked again at the native transport entry.
Infinite values fail explicitly because the JSON dataset wire cannot represent
them; they are never silently replaced by missing values.
Both SpectroDataset adapters decode the assembled target codebooks before
delegating numeric label conversion to the modelling library. Raw text labels
and their meaning therefore survive partition-local category ordering; invalid
codes are rejected, not silently reinterpreted as numeric regression targets.

YAML configuration files in the Python binding use PyYAML's safe YAML 1.1
loader, then the same native normalizer, validator and assembler as JSON. Paths
are relative to the config file unless `base_dir` overrides it. Config reads
count toward the host's aggregate input budget. Default YAML config admission
is 2 MiB, depth 64 and 100,000 expanded nodes; explicit host `max_file_bytes` can
raise the byte cap. Cyclic aliases, excessive alias expansion, unsafe tags and
non-JSON values are rejected before native conversion. This Python-owned YAML
shim does **not** imply YAML-file support in the Rust CLI or C ABI.

`DatasetPlan` retains its JSON mapping surface and exposes historical decision
attributes (`plan.structure.value`, `plan.task_type.score`), `calibration`,
`to_dict()` and `accept(**overrides)`. `load(plan)` materializes only the resolved
specification. `infer(hints=None)` and empty mappings are accepted. Non-empty
`hints` are rejected before input reads. Review and edit the resolved spec to
set dataset choices explicitly.
