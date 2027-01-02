# Dataset configurations

DatasetSpec declares source inputs, roles, selectors, joins, partitions, folds
and loading parameters. The cookbook shows how to express common data
layouts. Symbols indicate a supported option (✅), a documented limitation
(🟡), or a declaration accepted without materialization (📋).

The [DatasetSpec schema](../src/nirs4all_io/spec/dataset_spec.schema.json) is the
machine-readable vocabulary. For Python calls and binding-specific input
forms, see [Getting started](getting_started.md) and the [public API](API.md).

---

## 0. How a dataset is loaded

```python
import nirs4all_io as nio

plan = nio.infer("data/mango/")
spec = plan.accept(name="Reviewed mango dataset")
nio.validate(spec)
summary = nio.load(spec)
package = nio.to_dataset_package(spec)
```

Pipeline: **Resolve** (normalize input) → **Infer** (optional, scored) →
**Configure** (`DatasetSpec`) → **Materialize** (load + merge + join → target).

---

## 1. Input forms — what you can pass to `load` / `infer`

| Input | Status | Example | Notes |
|---|---|---|---|
| Directory path | ✅ | `nio.load("data/mango/")` | scanned with conventions (default `nirs4all-classic`) |
| Single file | ✅ | `nio.load("data.csv")` | one `features`/`mixed` source; `infer` adds column roles |
| List of files | ✅ | `nio.load(["Xcal.csv", "Ycal.csv"])` | resolved to **absolute** paths, matched to conventions |
| Glob | ✅ | `nio.load("batches/*.csv")` | expanded deterministically |
| Config **dict** | ✅ | `nio.load({"sources": [...]})` | a `DatasetSpec` dict (alias-normalized) |
| Legacy dict | ✅ | `nio.load({"train_x": "X.csv", "train_y": "Y.csv"})` | legacy keys → spec (see §12) |
| JSON / YAML file | ✅ | `nio.load("dataset.yaml")` | YAML files are supported in the Python binding |
| `DatasetSpec` object | ✅ | `nio.load(spec)` | `nio.validate(spec)` checks the declaration separately |
| `DatasetPlan` object | ✅ | `nio.load(plan)` | uses `plan.resolved_spec` |
| In-memory `(X, y)` | ✅ | `nio.load((X, y))` | → one `train` partition |
| In-memory `X` only | ✅ | `nio.load(X)` | → one `predict` partition |
| In-memory `(X, y, split)` | ✅ | `nio.load((X, y, split))` | `split` = per-row `"train"/"test"/"predict"` |
| Dict-of-arrays | ✅ | `nio.load({"X": X, "y": y, "metadata": M})` | |
| Decoded vendor records | 🟡 | Rust `assemble_in_memory` or WASM `assembleDataset` | pass named records from Formats through the [decoded-record API](API.md#rust-named-spectral-records) |

---

## 2. `DatasetSpec` — top-level fields

```yaml
schema_version: 1                 # required (migration-gated)
name: mango                       # dataset name
description: "..."
task_type: auto                   # auto | regression | binary | multiclass | classification
sample_index: { ... }             # identity (§3)
signal_type: auto                 # global default (§9)
conventions: [nirs4all-classic]   # profiles applied during inference (§10)
sources: [ ... ]                  # >=1 source (§4) — the core
partitions: { ... }               # split a combined input (§7)
folds: { ... }                    # cross-validation folds (§8)
aggregate: { ... }                # sample-level aggregation (§11)
repetition: Sample_ID             # repetition grouping (§11)
params: { ... }                   # GLOBAL loading params, lowest precedence (§6)
validation: { check_file_existence: true, allow_train_only: true, allow_test_only: true }
```

| Field | Status | Values |
|---|---|---|
| `schema_version` | ✅ | `1` |
| `task_type` | ✅ | `auto` (default, detected at build), `regression`, `binary`, `multiclass`, `classification` (the targets tell two classes from several) |
| `signal_type` | ✅ | see §9 |
| `conventions` | ✅ | list of profile names / paths / inline dicts |
| `sources` | ✅ | ordered list, ≥1 must yield features |
| `partitions` / `folds` / `aggregate` / `repetition` | ✅/🟡 | see §7/§8/§11 |

---

Before V1, public target names now retain their source-native labels (for example, `y__0` becomes `0` and `y__a` becomes `a`); duplicate native target names retain their existing combined labels, and metadata and weight labels remain unchanged. Feature labels and ownership likewise follow the actual merged columns, correcting cases where declaration or selector order attached another source's values to a feature or target. Generated names that collide with an existing output name now refuse with a typed error: a bare column followed by a literal namespaced column can remain unique, while the reverse order can refuse. Saved target IDs or replay artifacts using the old names may no longer match; this pre-V1 correction provides no compatibility shim or replay guarantee. Assembled version 3 and package version 4 remain unchanged.

## 3. Sample identity — `sample_index`

For delimited sources, declared sample, observation, group, repetition and join
keys keep unsigned digit tokens with leading zeroes exactly as written. For
example, `001` is an identifier distinct from numeric `1`. Ordinary numeric
measurements, other metadata and already typed sources retain their normal
storage and conversion rules.

Identity is kept **distinct** from per-source alignment keys and join keys.

`to_dag_ml_data()` is stricter than `load(target="assembled")`: it emits only
when `sample_index.by: id` has a scalar, sample-aligned `key`. It carries that
key plus the optional observation/repetition/group columns into the relation
table verbatim; it never creates row-number IDs. Repeated sample IDs additionally
require `observation_id`. Source ids, sample metadata, target labels, weights,
and partition/fold provenance are retained in the envelope. The full schema is
stored under `metadata.io.dataset_schema` because the coordinator envelope's
native schema field is fingerprint-only; augmentation `origin_id` remains `None`
because v1 assembly has no origin relation. Fold assignments are provenance
metadata, not a `dag-ml-data` provider/FoldSet.
`DatasetPackage` wire summaries use version 4: their single `identity` object
contains both `provenance` and `row_position_fallback`. `AssembledDataset` JSON
summaries and full exports use explicit `assembled_schema_version: 3` (see
[VERSIONING](VERSIONING.md)). The summary is a rounded structural fingerprint;
the full export retains exact selected bytes, masks and precision. Consumers
must reject any other version instead of assuming backward compatibility.

```yaml
sample_index:
  by: row            # row (default) | id
  key: Sample_ID     # column (or [composite]) when by=id
  observation_id: scan_id    # 🟡 parsed for the dag-ml `SampleRelationTable`; not used at SpectroDataset materialization (see below)
  repetition_id: scan_id     # ✅ per-scan index: kept as metadata + identity provenance; never the `repetition` grouping key
  group_id: site             # 🟡 parsed for dag-ml leakage groups; not used at SpectroDataset materialization
```

| `by` | Status | Meaning |
|---|---|---|
| `row` | ✅ | sample identity = row position (default) |
| `id` | ✅ | sample identity = a key column; requires `key` |

> **Observation and group relations.** DatasetSpec retains both declarations
> for the Rust IO–DMD bridge, and gives their columns to the
> `set_identity_columns` of a SpectroDataset. See the [projection contract](HOST_INTEGRATION.md#spectrodataset-projection).

**`infer()` detects the sample-id automatically** ✅: it scores each column by id-like
name (`sample_id`/`id`/`name`/`code`/`*_id`/…) + uniqueness + dtype, sets
`sample_index: {by: id, key: <col>}`, keys the cross-file joins by it, and runs a
**coverage audit** — reporting which samples have **no target** or **no metadata**,
duplicate ids, and whether a metadata source is **per-sample (1:1)** or a **shared
dimension table (m:1)**. See `plan.identity` and `plan.alignment`.

**Repeated measurements** ✅: a *systematically* non-unique sample id (avg ≥ 1.5
rows/sample) is inferred as repetitions → `repetition: <id>` + `aggregate`
(`median`, or `vote` for classification). For **vendor corpora** (one file per
spectrum, no id column), the identity falls back to `filename_stem`; and replicate
files of the same sample (`mango_001_a/_b/_c → mango_001`) are detected and grouped
via a **derive** rule:

```yaml
sample_index:
  by: id
  key: sample_id                 # the grouped sample id (materialized at load)
  repetition_id: filename_stem   # the per-file replicate
  derive: { from: filename_stem, strip_suffix: '[_\-. ][a-z]$' }   # mango_001_a -> mango_001
repetition: sample_id
aggregate: { by: sample_id, method: median }
```

The loader **materializes** `key` by stripping `strip_suffix` from `from`
(recognized replicate suffixes: `_a/_b`, `_rep\d+`, `_r\d+`, `_scan\d+`, `_dup`,
`(\d)`; a bare trailing number is treated as a sample number, not a replicate).

---

## 4. Sources — `sources[]`

A source declares one input and how its columns map to roles.

File patterns match one directory level at a time. For example, `spectra/*.csv`
includes `spectra/X.csv` and excludes `spectra/test/X.csv`. A bare `*.csv`
matches files at the base level. A whole `**` component includes nested
directories. Keep held-out data outside any recursive training pattern.

```yaml
sources:
  - id: measurements          # required, unique
    role: mixed               # features | targets | metadata | weights | ignore | mixed
    kind: table               # table (default) | lookup
    modality: spectroscopy    # spectroscopy | markers | metadata | image  (optional)
    input: [a.csv, b.csv]     # path | glob | [paths] | {array} | {record_set} | {spectrodataset}
    merge: concat_samples     # how a multi-file input is combined (§5)
    partition: train          # train | test | val | predict | auto  (optional)
    key: Sample_ID            # alignment key(s): str | [composite] | "filename_stem"
    columns: [ ... ]          # per-column role selectors (§5.1) — for role: mixed
    strict_columns: true      # true (disjoint required) | false (first-match-wins)
    text_is_metadata: false   # true: a column of texts that `rest` takes is metadata, with a warning
    join: { ... }             # relational join onto another source (§5.2)
    params: { ... }           # per-source loading params, override global (§6)
    variations: [ ... ]       # pre-computed preprocessing variants (§4.1)
```

### Source `role`

| `role` | Status | Meaning |
|---|---|---|
| `features` | ✅ | the whole source is X (one source = one feature block) |
| `targets` | ✅ | the whole source is Y, except a column that names samples (`sample_id`, `id`, `sample`, `index`, ...) without decimals: it becomes metadata, with a warning. To predict it, declare `columns` |
| `metadata` | ✅ | the whole source is metadata |
| `weights` | ✅ | per-sample training weights (sklearn-style `sample_weight`); surfaced on the SpectroDataset as a `__sample_weight__` metadata column |
| `ignore` | ✅ | dropped |
| `mixed` | ✅ | per-column roles come from `columns` (default when `columns` given, no `role`) |

### Source `kind`

| `kind` | Status | Meaning |
|---|---|---|
| `table` | ✅ | a normal sample source |
| `lookup` | ✅ | a dimension table joined `m:1`; not itself a sample source; its columns keep their declared roles when broadcast. Without a `partition` it joins the rows of every partition; with one, the rows of that partition only |

### 4.1 Variations — pre-computed preprocessing variants

A **variation** is a pre-computed transformation of a feature source's spectra
(e.g. an SNV-applied or MSC-applied copy produced by a vendor tool), supplied as
an additional file. Variations are **not** new samples (use `merge: concat_samples`),
**not** repetitions (use `sample_index.repetition_id`), and **not** augmentations
(those are pipeline-side). They populate the *processings* of the
parent feature source in the dataset package. A SpectroDataset has one matrix for
each source, and refuses them by name:

```yaml
sources:
  - id: spectra
    role: features
    input: raw_spectra.csv
    variations:
      - { name: snv, input: snv_spectra.csv }
      - { name: msc, input: [msc_lot1.csv, msc_lot2.csv] }   # concat_samples-style
```

The variation file must row-align with the
parent (post-merge) and provide the same number of feature columns; column
headers are matched by name when possible, else positionally. Joins or
partitions that reorder the parent's rows propagate automatically to its
variations (each source carries a hidden `__src_row_idx__` index column).

`status: ✅` in the dataset package, and refused by `to_spectrodataset`.

---

## 5. Column selectors — `columns` (E.1)

For a `mixed` source, `columns` assigns each column a role. X/Y/metadata may be
**mixed and interleaved** in one file. Two forms:

```yaml
# ordered list (canonical) — evaluated top-to-bottom
columns:
  - { role: features, select: { regex: '^\d+(\.\d+)?$' } }
  - { role: targets,  select: [protein, moisture] }
  - { role: metadata, select: rest }

# map shorthand — accepted only when selectors are disjoint
columns: { features: '0:-1', targets: -1 }
```

| `select` form | Status | Meaning | Example |
|---|---|---|---|
| integer / `[ints]` | ✅ | column(s) by position (negatives ok) | `-1`, `[0, 1]` |
| `"a:b"` / `"a:b:c"` | ✅ | positional slice (Python semantics) | `"2:-1"`, `":5"`, `"1:10:2"` |
| `["name", ...]` | ✅ | by header name | `["protein"]` |
| `{name_range: [a, b]}` | ✅ | contiguous header range by name | `{name_range: ["400", "2500"]}` |
| `{regex: "..."}` | ✅ | header regex (`re.search`) | `{regex: '^\d+$'}` |
| `{dtype: "..."}` | ✅ | by inferred dtype: `numeric`/`string`/`datetime`/`bool` | `{dtype: string}` |
| `"rest"` | ✅ | every column not yet assigned (**≤1 per source**) | `rest` |
| `"auto"` / `{auto: {candidates: [...]}}` | ✅ | role-aware deterministic heuristic at load time (`candidates` if any present; else by role: features→all unassigned numerics, targets→last unassigned numeric, metadata→all unassigned non-numerics, ignore→all unassigned). For nuanced choices run `infer()` and freeze the accepted plan. | |

Rules: selectors must be **disjoint** (overlap → error) unless `strict_columns: false`
(first-match-wins); **≤1 `rest`**; columns left unmatched with no `rest` → error
(no silent default). The join/identity key is **never** a column role — it is
`key:`/`sample_index`, and is exempt from the unassigned-column check.

### 5.1 Roles are honored on broadcast

A `lookup` source's contributed columns keep the role assigned in its own
`columns` — a lookup can broadcast `metadata` **or** `targets` (`m:1`). Features are
refused: declare the source as a `table` with the same join to add them to X.

---

## 5.2 Multi-file merge + relational joins (E.2)

### Merge a multi-file `input` (`merge:`)

| `merge` | Status | Meaning |
|---|---|---|
| `concat_samples` | ✅ | vertically stack rows (schema-union; per-row origin tracked; materializes `filename_stem`) |
| `concat_features` | ✅ | horizontally stack column-blocks for the same samples (aligned by `key`, else row order; clashing names namespaced) |
| `by_key` | ✅ | relational 1:1 join of the listed files on `key` |
| `none` | ✅ | single file (default) |

### Cross-source join (`join:`)

```yaml
join: { left: measurements, right: sites,
        left_on: site_code, right_on: site_code,   # or composite: [a, b]
        cardinality: m:1, coverage: complete }
# shorthand: { to: sites, 'on': site_code, how: m:1 }   # how == cardinality alias
```

In YAML, write the key `'on'` in quotes: YAML reads a bare `on` as true, and the
configuration is refused.

`nirs4all-io` performs every join itself (dag-ml-data does not join).

| `cardinality` (`how`) | Status | Meaning | Duplicate-key rule |
|---|---|---|---|
| `1:1` | ✅ | aligned by key or row | duplicate on **either** side → error |
| `m:1` | ✅ | lookup/dimension: many left → one right, right broadcast | duplicate **right** key → error |
| `1:m` | ✅ | one left → many right (sample axis grows) | duplicate **left** key → error |

| `coverage` (unmatched left keys) | Status | Behavior |
|---|---|---|
| `complete` | ✅ | assert every left key matches; else error with the full missing set |
| `warn` | ✅ | keep all, warn, null-fill right columns |
| `drop` | ✅ | drop unmatched left rows (recorded in a dropped-row audit) |
| `error` | ✅ | hard error on the first miss |

> Cardinality/duplicate violations are **always** errors, independent of `coverage`.
> `m:1`/`1:m` require explicit `left_on`/`right_on` (the shorthand `on` sets both);
> a per-source `key` is *alignment*, never a relational join key.

### Keys

| key form | Status | Example |
|---|---|---|
| single column | ✅ | `key: Sample_ID` |
| composite | ✅ | `key: [plot, date]` |
| virtual `filename_stem` | ✅ | for vendor corpora: the per-file stem, materialized from `concat_samples` |

---

## 6. Loading parameters — `params` (precedence: source > global)

```yaml
params:
  delimiter: ";"
  decimal_separator: "."
  has_header: true
  header_unit: cm-1            # nm | cm-1 | none | text | index
  signal_type: auto
  encoding: utf-8              # utf-8 (then latin-1 for a file that is not in UTF-8), latin-1, cp1250, cp1252 and the other WHATWG names
  na:
    policy: auto               # auto(=abort) | abort | remove_sample | remove_feature | replace | ignore
    fill: { method: value, fill_value: 0, per_column: true }   # method: value|forward_fill|backward_fill
  na_values: ["<LOD", -999]    # texts or numbers that mark a missing value, added to the built-in ones
  keep_default_na: true        # false: only an empty cell and na_values are missing
  categorical: auto            # auto | preserve | none
  format:                      # format-specific
    sheet_name: 0              # Excel
    usecols: null              # CSV/Excel: names or positions of the columns to read
    index_col: null            # CSV/Excel: names or positions of columns to leave out
    names: null                # CSV/Excel: names of all the columns; declare has_header too
    skiprows: 0                # CSV/Excel: number of lines above the table, or a list of lines to leave out, from 0
    skipfooter: 0              # CSV/Excel: number of lines to leave out at the end
    nrows: null                # CSV/Excel: number of rows to read
    comment: null              # CSV: the character that starts a comment
    thousands: null            # CSV: the mark in 1,234.5
    on_bad_lines: error        # CSV: error | warn | skip, for a row with too many fields
    columns: null              # Parquet
    filters: null              # Parquet: [[site, ==, A]], the rows to read
    variable: null             # .mat: name of the array to read
    key: null                  # .npz: name of the array to read
    member: null               # .zip, .tar: name of the file to read, such as data/x.csv
    password: null             # .zip with the ZipCrypto protection
    signal: null               # vendor records: name of the signal to load
```

Declare `header_unit` whenever you know it. `load` never adds a unit to a header
without one. `infer` proposes a unit for a numeric axis: the written suffix (`nm`
or `cm-1`) if there is one, cm-1 if the axis reaches beyond 3000, and nm
otherwise. It cannot recognize a short wavenumber axis: 700 to 1700 cm-1 is
proposed in nm.

The native loader reads delimited text (also in `.gz`, `.bz2` and `.xz`), `.xlsx`, `.xlsm`, `.xls`,
Parquet, and one of these files in a `.zip`, `.tar`, `.tar.gz`, `.tar.bz2` or `.tar.xz`. It
refuses other binary files, except NumPy and MATLAB files.

Every language reads `.npy`, `.npz` and `.mat` files (MATLAB 4, 5 to 7 and 7.3), the browser
from their bytes. `key` names one of the arrays of a `.npz` file, and `variable` one of a
`.mat` file, so several sources can read one file. The columns have no names. An array of one
dimension is a column, for example the targets of `train_y`. A file given alone, without a
configuration, is a matrix of spectra, and one with a single dimension is refused. An array of
texts, as class names, gives text cells, and an empty text is a missing cell. A MATLAB array of
characters gives one text for each row, without the spaces at its end, and a cell array of
texts one for each cell. MATLAB writes a list as one row: a `.mat` file with one row of targets,
metadata or groups gives one value for each sample. Python objects, complex numbers, other cell arrays, structures and
sparse matrices are refused with the name of the array, and so is a whole number above 2^53
that double precision would round.

`usecols`, `index_col`, `names`, `skiprows`, `skipfooter` and `nrows` act on delimited text and spreadsheets,
`comment`, `thousands` and `on_bad_lines` on delimited text, and `columns` and `filters` on Parquet. They have the
names and the effect of `pandas.read_csv`. In a worksheet, `usecols` also takes letters such as `A:C,E`.
`skiprows` counts the lines of the file, and a `header` row further down those that stay. `comment` leaves out the
end of a line, or the whole line. In quotes and in a word such as `#N/A`, the character has no effect. `skipfooter`
counts the comments and the empty lines. `thousands` acts on the columns of numbers, and refuses `1.5` when `.` is
the mark. `on_bad_lines: skip` and `warn` remove rows, so join the other files by a key. A row with too few fields
ends with missing cells.

`delimiter` is one ASCII character or a regular expression such as `\s+`, for any number of spaces. An
expression ignores the spaces around a line, and look-around and back references are refused.

A text in UTF-16 that begins with its byte order mark is read as it is. Without this mark, declare `utf-16-le` or
`utf-16-be`; `utf-16` stands for `utf-16-le`.

`filters` has the form of pyarrow: a list of conditions that all hold, or a list of such lists, of which one holds.
The operators are `=`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `in` and `not in`. A missing cell only meets `not in`. A
folder of Parquet files is one table, in the order of the names. Each subfolder `site=A` adds a column `site`.
Browsers do not read Parquet. In Parquet, a date or a timestamp gives a text such as `2024-01-31 00:00:00`, in UTC
when the column has a time zone, and a category gives its label.
A request that the format does not apply is refused, as is a `header` row
other than the first. These options have the same effect in `format` and beside the
other parameters, and an unknown parameter is refused.

Without `has_header`, the first row names the columns. With `header_unit: none` the
spectra have no axis, and a first row of numbers is a sample, unless it counts the
columns or is evenly spaced. When the steps are near the last decimal, the row must also
lie away from the values below. `load` warns when a row that it reads as names looks like a sample.

Rust and Python also get `findings`: by source, what the assembled blocks do not
show. They are `removed_columns` (position and name) of the `width` columns when the policy
is `remove_feature`, the first `text_in_features` (a text cell among the spectra is
a missing value), and `first_row_looks_like_a_sample`.

`member` names the file to read in a `.zip` or a tar archive: its full name in the archive, or its
position from 0. It can stand in `format` or beside the other parameters, so a
legacy dict names it in its `*_params`:

```yaml
{ train_x: data.zip, train_x_params: { member: spectra/cal.csv },
  train_y: data.zip, train_y_params: { member: targets/cal.csv } }
```

Without `member`, an archive is read only when one of its files can be the data.
Files that cannot are folders, hidden files, documentation (`README*`, `LICENSE`,
`CHANGELOG` and similar names, `.md`, `.pdf`, `.html`, images), descriptions in
`.json`, `.xml`, `.yaml`, `.toml` or `.ini`, and files after the first one whose
extension belongs to no format of the
[nirs4all-formats catalogue](https://github.com/GBeurier/nirs4all-formats/blob/main/docs/SUPPORTED_FORMATS.md).
An archive with several data files is refused, and the message lists them. For
other files, `member` has no effect.

`password` opens a `.zip` file with the ZipCrypto protection, which `zip -P` and Windows write. The AES protection is
refused: extract the file first. The password stays in the configuration, and no dataset or message holds it.

Native IO refuses explicit `mean` and `median` fill methods at spec admission,
including under inactive `ignore` or drop policies and without missing data.
Statistics across samples belong in fitted preprocessing within the training
pipeline, where train/test partitions and cross-validation folds can be respected.
Constant `value` fill and `forward_fill` / `backward_fill` remain supported; the
latter copy between columns within the same sample. Drop and `ignore` policies
are unchanged. `per_column` retains its serialization and has no effect for
these supported fill methods. The identified Python oracle retains historical
statistical-fill behavior; those requests are no longer native parity cases.

Delimited text retains `;` as its default delimiter. The bounded reader guard
uses up to 50 nonblank, quote-aware records within an 8 MiB prefix. Consistent
undeclared comma, tab or `|` alternatives require `params.delimiter`.
Comma-pair ambiguity examines trimmed data records after the header, including
exponents such as `1,25e1` and rows containing only missing-value tokens.
`Protein, %` followed by `12,5` / `13,1` and an all-integer `id,y` table both
require a declaration. The diagnostic also asks for `params.decimal_separator`
when comma is the decimal mark. Dot-decimal data remains unambiguous.

`infer` first respects a structurally consistent semicolon table. It leaves an
ambiguous separator unresolved instead of accepting a frequency-based guess:
`plan.params[file].delimiter.value` is null and a warning names the source,
file and candidates. The accepted spec omits the unresolved delimiter and
decimal proposals; loading then refuses through the same owner guard. Other
scorer choices and confidence values retain their existing ordering.

Automatic directory, file-list and single-file inputs inspect logically named
`.csv`, `.tsv` and `.txt` sources. `to_spec` records an unambiguous alternate
separator per source. Both automatic configuration and inference may record
`decimal_separator: ","` for one-input sources when the selected delimiter
matches the inspected table. They never write a dot decimal proposal or apply
one source's decimal to another. Thousands-like values such as `1,000` do not
constitute a comma decimal proposal. Large fields that exceed the proposal
reader's limit leave the decimal undeclared and retain the existing loader.

Explicit specs, config files and legacy dicts remain caller-owned. Before
automatic target label encoding, a column containing only comma-pair or dot
numeric values, with at least one comma pair, refuses unless its owning source
has an effective decimal declaration. This also applies to explicit specs with
an undeclared decimal. Declaring `;` plus `,` reads `12,5` as 12.5; declaring
`.` retains the existing label interpretation. Explicit categorical `preserve`
or `none` bypasses this target guard. Ordinary labels and legitimate missing
values retain their existing policies. Diagnostics identify source, file,
column and the parameter to declare.

Native materialization refuses heterogeneous declared numeric feature types (`float64` with `int64` or `float32`) even with explicit roles; the bare mixed Parquet file's infer-plan route also refuses, and the broader Python raw IR does not certify native parity.

Raw table inspection retains its contract. Axes, partitions, identities,
precision and materialization numerics are unchanged. Automatic configuration
is not routed through `infer`; its known positional-ID alignment gap (Q-ROW)
requires the separate next batch. Compressed decimal-comma sources,
thousands-only X, explicit X with an undeclared decimal, ragged tables and
space-delimited automatic loading remain separate gaps.

Root-level shorthand (A.12/75): `delimiter`/`has_header`/… may be placed at the
top level of a **legacy** dict and are folded into `params`. ✅

Delimited-text and spreadsheet text cells are missing when they are empty or
spell one of the missing-value tokens `NA`, `N/A`, `NaN`, `-NaN`, `NULL`,
`None`, `#N/A`, `#N/A N/A`, `#NA`, `<NA>`, `1.#IND`, `-1.#IND`, `1.#QNAN`,
`-1.#QNAN`. Matching does not trim: a whitespace-only cell, `-`, `?` and `.`
stay text. The same vocabulary serves inspection, inference and materialization
for features, targets and metadata. In an otherwise numeric column, matching
ignores ASCII case (`na`, `Nan` and `NONE` are missing) and the column stays
numeric. In a column with other texts, only the spellings that pandas reads as
missing are (`NA`, `N/A`, `n/a`, `NaN`, `nan`, `NULL`, `null`, `None`, ...): `none`,
`Na` and `na` are labels, as for a control treatment or for sodium. To read
another spelling as missing, add it to `na_values`. To keep them all as labels,
write `keep_default_na: false`.

Declare any other marker in `na_values`. A text matches a cell with exactly this
text, a number matches every cell of equal value: `-999` also marks `-999.0`.

The policy is applied per column role, once columns are assigned. A column
assigned to `ignore` (explicitly, or left out by a legacy `*_filter`) is not
part of the dataset: its missing cells never remove a sample, refuse the load
or get filled. Loading is
lossless for **targets**: a missing target stays `NaN` and its sample is kept,
whatever the policy, unless the policy is `remove_sample` (remove the sample)
or `abort` (refuse the load). A target is never imputed, never dropped as a
column and never encoded as a class; excluding target-missing samples from
model training and scoring is the job of the training engine (dag-ml), not of
loading. Metadata keeps missing values unless the policy is `remove_sample`.
Every other column follows the table below.

| NA `policy` | Status | Features (and other non-target, non-metadata columns) | Targets |
|---|---|---|---|
| `auto` | ✅ | resolves to `abort` | keep NaN |
| `abort` | ✅ | raise on any NA (reports first NA cell) | raise |
| `remove_sample` | ✅ | drop rows with any NA | drop the row |
| `remove_feature` | ✅ | drop columns with any NA (warns if >10%) | keep NaN |
| `replace` | ✅ | fill via `fill.method` (value/mean/median per-column; ffill/bfill row-wise) | keep NaN |
| `ignore` | ✅ | keep NA | keep NaN |

A row a join leaves without a target (partial `coverage`) is not a missing
target value and keeps its declared coverage semantics, except that the
`remove_sample` of the joined source removes it too. An empty line in a
delimited table is a row of missing values, never a skipped row; only the
final line terminator does not create a row.

Missing values in exports: the WASM `assembleDataset` delivers every numeric
matrix and `weights` as a `Float64Array` with `NaN`; JSON exports (the Python
`assembled_full` dict, the `load_summary` structural summary over every
binding) carry a missing number as `null`, and a missing metadata cell is
`null` everywhere.

| `categorical` | Status | Behavior |
|---|---|---|
| `auto` | ✅ | factorize non-numeric target columns (codes + category map) |
| `preserve` / `none` | ✅ | numeric coercion only |

---

## 7. Partitions — `partitions` (split a combined input)

`nirs4all-io` is a **loader, not a splitter**. Only modes that are deterministic
by construction are supported -- the partition is fully determined by the spec
itself (a column or an index list), never by a shuffle+cut. If you want a
70/30 split, pre-compute the indices once and pass them as `by: index`, or do
the split inside your pipeline's CV layer.

```yaml
partitions:
  by: column
  column: set
  train_values: [cal]
  test_values: [test]
  val_values: [val]
  predict_values: [predict]
  unknown_policy: train      # train | test | drop | error
```

```yaml
partitions:
  by: index
  train: [0, 1, 5, 7]
  test: [2, 3]
  val: [4, 6]
  predict: [8, 9]
```

```yaml
partitions:
  by: index_file
  train_file: train_idx.txt  # JSON array, one-per-line text, or comma-separated
  test_file: test_idx.txt
  val_file: val_idx.txt
  predict_file: predict.txt
```

An index counts the rows of the first features source from 0, as they are in its
files, like the index of a fold (§8). A row that left the dataset, for a missing
value or without a match in a join, leaves its partition with a warning, and the
indices of the other rows keep their meaning.

Partition keys are closed: `by`, `column`, `train_values`, `test_values`,
`val_values`, `predict_values`, `unknown_policy`, `train`, `test`, `val`,
`predict`, `train_file`, `test_file`, `val_file`, `predict_file`.
Unknown keys and non-array `*_values` refuse. Nonempty declarations must belong
to the selected mode shown above; `files` and an absent `by` admit no nonempty
declarations. Empty partition mappings and empty index lists remain valid.

| `by` | Status | Meaning |
|---|---|---|
| `column` | ✅ | split on a column's values (`train_values`/`test_values`/`val_values`/`predict_values` + `unknown_policy`) |
| `index` | ✅ | explicit row-index lists per partition (must be disjoint, in-range, no duplicates) |
| `index_file` | ✅ | row-index lists read from `train_file` / `test_file` / `val_file` / `predict_file` (JSON array, one-per-line text, or comma-separated) |
| `files` | ✅ (implicit) | use per-source `partition:` instead of a single combined source |

Global partitions are emitted in `train`, `test`, `val`, `predict` order.
Validation-only index lists or files are valid; no normalized value may appear
in two of the four value lists (`str(value).lower()`, without trimming).
Column partition labels must be strings, finite numbers or bools; null, array,
object and nonfinite declarations refuse with the specific `*_values` list name.
Matching uses lowercase scalar keys without trimming or case folding. Python
retains the original column's `astype(str)` spellings before scalar lowercase.
Decoded missing cells match no declared list and always follow `unknown_policy`
(`train` by default, or `test`, `drop`, `error`). **With `test_values: ['nan']`,
missing native CSV rows that previously entered test now enter TRAIN under the
default policy.** The CSV reader decodes an empty cell and the texts `NA`, `nan`,
`None` and their like as missing (see `params`): none of them matches a declared
`nan` label. `NAN` and `none` are labels in a column of texts.

When `train_values` is given and rows have a value that no list declares, or an
empty cell, IO gives a warning with the number of these rows for each value and
says where they go. Write `unknown_policy` to choose, or declare the value.

Parquet can retain literal `nan`, `None` and empty strings separately from nulls;
WASM Parquet remains unsupported. Error diagnostics identify the split column,
observed unknown keys and a separate missing-row count in Python. Finite numeric split cells use exact owner numeric identity: `[1]` now selects
numeric `1.0`, regardless of missing rows elsewhere in the column. Bool cells
remain lexical `true`/`false` and never match numeric `1`/`0`. Numeric declarations
and exact JSON-number-token strings such as `"1.0"` or `"1e0"` can match numeric
cells; text cells remain lexical, so text `1`, `1.0` and `001` stay distinct.
Whitespace, a leading plus, leading zeros, commas and parser-refused numeric
strings are not coerced. Positive and negative zero remain distinct, and a
float32 owner rounds declarations once through its existing storage conversion;
a refused conversion cannot match. Observed infinity matches only lexical `inf`
or `-inf`. If a row matches two lists numerically (for example `[1]` and
`["1.0"]`), matching refuses with both list names before unknown routing, while
that same declaration remains valid for distinct text rows or absent aliases.
Leading-zero recovery by the decoder remains separate work.

Same-list duplicates remain valid. `folds.val` still selects within-train
cross-validation rows, and legacy `val_*` input aliases still map to test.

> Train/test/val/predict as **separate files** is expressed by putting `partition:`
> on each source (or by folder conventions), not by `partitions.by`. The two
> forms are refused together, and so is a `partition` key on the dataset. When some
> sources declare a partition, the others must do so too; a metadata source without
> one is left out, with a warning.

---

## 8. Folds — `folds`

A fold index counts the rows of the first features source from 0, as they are in
its files. A row that left the dataset, for a missing value or without a match in
a join, leaves the folds with a warning, and the indices of the other rows keep
their meaning. When a join repeats the rows of this source, an index counts the
rows of the joined table. Every index must select a training row; with
per-source partitions, the indices count the rows of the training source. Emitted folds always use
train-block positions, while provenance records the selected observation IDs
before translation. Bool, float, string, negative, out-of-range, repeated or
cross-side overlapping indices refuse. Empty sides are allowed. Column fold
labels may occur only on train rows; unlabelled train rows remain on the fitting
side. Folds require a train block and never admit retained test, val or predict
rows.

A CSV file with a `fold` column can name the samples instead, in a column
`sample_id`, `id` or `sample`. IO looks for these names in the column of the
dataset that has the same name, or else in `sample_index.key`, or else in
`sample_index.observation_id`. A name stands for all scans of the sample. A name that the dataset does not have is refused. In a
dataset without such names, the column must hold row numbers. Name the column
`index` to give row numbers in every case.

```yaml
folds:
  inline: [ { train: [0,1,2], val: [3,4] } ]   # ✅ explicit
  file: folds.csv                               # ✅ external file
  format: auto                                  # auto | csv | json | yaml | txt
  column: cv_fold                               # ✅ each distinct value -> one fold (val = its rows, train = rest)
```

Exactly one of `inline` / `file` / `column`. Fold-file formats (`format:`):

| format | Status | Structure |
|---|---|---|
| `csv` (nirs4all) | ✅ | one column per fold, `fold_0`, `fold_1` and so on = that fold's **train** rows; val = complement. Other names, such as `train,val`, are refused |
| `csv` (assignment) | ✅ | a `fold` column = the **val** fold of a sample; train = complement. The samples are named in `sample_id`, `id` or `sample`, or numbered in `index`; without such a column, the lines follow the rows |
| `json` / `yaml` | ✅ | `[{train: [...], val|test: [...]}, ...]` |
| `txt` | ✅ | even lines, alternating train/val (comma-separated ints) |

---

## 9. Signal type — `signal_type`

Global default or per-source (`params.signal_type`). Values: `auto` (detected
from values, abstains when ambiguous), `absorbance`, `reflectance`,
`reflectance%`, `transmittance`, `transmittance%`, `log(1/R)`, `log(1/T)`,
`kubelka-munk`, `preprocessed`, `unknown`. ✅

Other names are read, in any case: `A`, `R`, `%R`, `T`, `%T`, `km`, `F(R)`, `-log(R)`,
`log_1_r`... An unknown name is refused with the list of the values.

---

## 10. Conventions (folder/file-name profiles)

`conventions: [name | path | inline-dict]`. Built-ins (✅):

| Profile | Recognizes |
|---|---|
| `nirs4all-classic` | `Xcal/Xval/Ycal/Yval`, `Xtrain/Xtest/...`, `M/Meta/metadata*`, bare `X/Y/M`, fold files (verbatim `FolderParser` patterns) |
| `train-test` | sklearn-ish `X_train/X_test/y_train/y_test` |
| `bare` | single-partition `X/Y/M` |
| `vendor-corpus` | a folder of vendor spectra (sniffed via `nirs4all-formats`) + a reference table joined by `filename_stem` 🟡 (needs `nirs4all-formats`) |

Matching: case-insensitive, word-boundary for short patterns (≤2 chars),
multi-match → multi-source, bare-stem second pass, extension set from the formats
registry (CSV family by default).

---

## 11. Aggregation & repetition

```yaml
repetition: Sample_ID                         # ✅ group repeated measurements
aggregate: { by: Sample_ID, method: median,   # ✅ mean | median | vote | robust_mean
             exclude_outliers: true, outlier_threshold: 0.95 }
```

These map to `SpectroDataset.set_repetition` / `set_aggregate*` at materialization.
The scores per sample know the threshold 0.95 only, and the rows of a training refuse another one.
`repetition` names the column whose equal values are repeated measurements of one
physical sample; it is never derived from the per-scan `sample_index.repetition_id`.

- `repetition` alone also joins the predictions of the scans of each sample in the scores. `aggregate: false` turns this off.
- `aggregate` alone names the sample of each row too: the folds keep the rows with the same value together, and a
  warning says so. `repetition: false` turns this off, and the folds can then separate these rows.
- Rows with the same `sample_id` are always scans of one sample: the folds keep them together, also with `repetition: false`.
- `aggregate` with a method and no column joins nothing without a `repetition`, and a warning says so.
- The two can name different columns: `repetition: Sample_ID` with `aggregate: Plot`.
- The target does not name the samples, so `aggregate: true` and `aggregate: y` are refused.
- Arrays and datasets in memory have the same rules.

### Sources that measured a sample another number of times

A sample can have two scans by one instrument and three by another. Each source then has its own
table, with the name of the sample in a column, and `repetitions` joins them:

```yaml
sources:
  - { name: MIR, train_x: MIR_train.csv, test_x: MIR_test.csv }
  - { name: RAMAN, train_x: RAMAN_train.csv, test_x: RAMAN_test.csv }
shared_targets: { path: Y.csv }               # one row for each sample; shared_metadata is optional
repetitions:
  sample: sample_id                           # the column of the sample, in every file
  repetition: rep                             # optional: the column that names the scans of a sample
  join: combinations
```

| `join` | Rows | Sources |
|---|---|---|
| `mean`, `median` | one for each sample | the same, with the mean or the median of the scans |
| `combinations` | one for each choice of one scan in each source | the same |
| `columns` | one for each sample | one for each scan: `MIR_1`, `MIR_2`, in the order of the names of the scans |
| `rows` | one for each scan | the same; a row has only the source that made it |

`sample` and `repetition` are one name, or one for each source: `{MIR: id, RAMAN: sample_id}`.

- `limit` is the most combinations of a sample. A sample with more has a draw of `limit` of them, with the `seed`
  (0 by default), and a warning gives the seed. `draw: false` refuses this sample. Without `limit`, more than 1,000,000
  combinations are refused, with their number.
- `counts: {MIR: 2, RAMAN: 3}` says how many scans a sample has, and refuses more. `complete: true` refuses fewer.
- With `combinations` and `rows`, the sample is the independent unit of its rows, and the metadata column `sample`
  names it: the folds keep its rows together, and it counts once in the fits and in the scores.
  `weight: row` with `combinations` gives each row the same weight in the fits and in the scores. The folds
  still keep the rows of a sample together. A `MultimodalDataset` refuses it: use a file or a record.
- Of files, the samples come in the order of their first scan in the first source. An unshuffled splitter follows it.
- Each other column of a file is a measurement: name the column of the scans in `repetition`, or it is one.
- A sample that lacks a scan with `columns`, or a source with `combinations`, has no row there: the recipe says what a
  model then reads, with `missing_source_policy`.

A dataset record has the same member, `dataset.repetitions`, without the names of the columns: `sample_ids` of a source
then repeats the samples, and its optional `repetition_ids` names the scans. Python: `MultimodalDataset(...,
repetitions={"join": "mean"})`.

---

## 12. Legacy / alias keys

A legacy dict (or aliased keys) is normalized into `sources` + `partitions`:

```yaml
{ train_x: Xcal.csv, train_y: Ycal.csv, test_x: Xval.csv, test_y: Yval.csv, folds: folds.csv }
```

Accepted alias families (verbatim from nirs4all's normalizer) — partition × role:

- **train** ← `train`, `trn`, `cal`, `calibration`, `fit`
- **val** ← `val`, `validation`
- **test** ← `test`, `tst`, `eval`, `holdout`, `predict`, `inference`
- **features** ← `x`, `feature(s)`, `spectrum`, `spectra`, `signal(s)`
- **targets** ← `y`, `target(s)`, `label(s)`, `response(s)`
- **metadata** ← `group(s)`, `meta`, `metadata`, `m`, `samplemeta(data)`

…combined every way (`xtrain`, `X_cal`, `calibration_features`, …) plus
`*_filter` (column selection) and `*_params` variants (`*_x_params` may be a list
with one mapping for each file), and `folds`/`cv`,
`folder`/`dir`/`path`, `task_type`/`problem_type`, `aggregate*`, `repetition`.
`*_x_filter`/`*_y_filter`/`*_group_filter` ✅; `Y`-from-`X`-columns via
`train_y_filter` without `train_y` ✅.

`val_x`, `val_y` and `val_group` are a validation partition of their own. In a
folder, `Xval.csv` stays the test file, as section 10 says.

`target_column`, or `target`, names the target. It stands at the root, in `global_params` or in
the parameters of one partition. The column is then never a feature. It is read
from `train_y` when that file is given, else from the first `train_x` file.

`metadata_columns` names the columns of the spectra file that are metadata, a name or a list, at the
root. They are then never features. The first file must have them, and another partition can lack them.
A source with an `input` names them in its own `columns`.

The most usual file is one table, as `id;moisture;1000;1010;1020`:

```yaml
{ train_x: wheat.csv, target_column: moisture }      # id holds S1, S2: it is metadata
---
{ train_x: wheat.csv, target_column: moisture, metadata_columns: id }   # id holds 1, 2
```

- With `target_column`, a column whose cells are all texts, dates or empty is metadata, and a warning
  names it. In the specification this is `text_is_metadata: true` of the source.
- A column that mixes numbers and texts is refused, unless `metadata_columns` names it or an
  `na_policy` reads its texts as missing values.
- A column of numbers is a feature. When most names are wavelengths, a warning names the
  columns that have a word as their name.

`header_unit` and `signal_type` in `*_x_params` can be a list with one value for each file.

### Short forms

```yaml
{ folder: data/wheat, repetition: sample }           # scanned as in section 10, then the other keys apply
---
files:                                               # the file names give the partition, unless it is declared
  - Xcal.csv
  - { path: raman.csv, partition: train, params: { header_unit: cm-1 } }
---
sources:                                             # one entry for each instrument, without `input`
  - { name: nir, train_x: nir_cal.csv, test_x: nir_val.csv, params: { delimiter: ";" } }
  - { name: raman, files: [raman_train.csv, raman_test.csv] }
targets: [{ path: y_cal.csv, partition: train }, { path: y_val.csv, partition: test }]
metadata: { path: m_cal.csv, partition: train }
---
variations: [{ name: raw, train_x: raw.csv }, { name: snv, train_x: snv.csv }]
variation_mode: concat                               # or `select` with `variation_select: [snv]`
```

Several files of one partition are several sources, with the rows in the same
order. `columns`, `rows` and `link_by` are refused in these forms: use `sources`
with an `input`, `columns` and a `join`. Several `variations` in the mode
`separate` or `compare` are several datasets, so they are refused as one.

Name the data in one way only. A configuration that names it in two is refused,
with both keys in the message, because only one of them would be read:

| Key | Not together with |
|---|---|
| `sources` | `train_x`, `val_x`, `test_x` and the other keys of a partition, `files`, `variations`, and `targets` or `metadata` with the `path` of a file |
| `files`, `variations`, `folder` | `train_x`, `val_x`, `test_x` |
| `targets` with a `path` | `train_x`, `train_y` and the same keys of the other partitions |
| `metadata` with a `path` | `train_group`, `val_group`, `test_group` |
| a key or an alias, such as `test_x`, `Xtest` or `X_tst` | another spelling of the same key, with another value |
| `input` of a source | `files`, `train_x` and the other keys of a partition in the same source |

A key that adds to the data stays accepted: parameters, filters, `folds`,
`partitions`, `variations` in a source, `targets` with names of targets, and
free notes in `metadata`. Empty keys name nothing.

Beside `sources`, write parameters in `params` or in the source, and filters in its
`columns`: `global_params`, root keys such as `has_header` or `delimiter`,
`*_params` and `*_filter` are not read there.

---

## 13. Supported file formats

| Input | Extensions | Status | Entry point |
|---|---|---|---|
| Delimited text | `.csv`, `.tsv`, `.txt`; `.gz` or `.xz` beside it, or in a `.zip`, `.tar`, `.tar.gz` or `.tar.xz` | ✅ | Native table loader |
| Parquet | `.parquet`, `.pq` | ✅ | Native table loader |
| Excel | `.xlsx`, `.xlsm`, `.xls` | ✅ | Native typed cells via Formats. Select the worksheet with `format.sheet_name`, or `sheet_name` beside it. |
| Arrays and DataFrames | In-memory values | ✅ | Python binding, as `(X, y)`, `{X, y, metadata}` or where a configuration names a file (`train_x: X`). Decode an array file before passing its values to IO. |
| Vendor spectroscopy records | Supported Formats extensions | 🟡 | Decode with Formats, then use the [named-record API](API.md#rust-named-spectral-records). |

The tabular DatasetSpec reader refuses ENVI Standard cube headers (`.hdr` or
`.HDR`) and their same-stem `.dat` or `.img` companions, including payloads that look like
delimited text. Use the [ENVI region operation](DATASET_EXCHANGE.md) to preserve
cube geometry and validity. An ordinary `.dat` table still uses the delimited
reader when there is no ENVI Standard companion.

---

## 14. Supported vs out-of-scope on-disk layouts

**Supported** ✅: mixed X/Y/metadata columns; positional or keyed 1:1; `concat_samples` /
`concat_features`; `m:1` lookups (roles honored); composite + virtual (`filename_stem`)
keys; schema-union concat; recursive globs; train/test/val/predict; external folds;
multi-source X; in-memory arrays.

**Out of scope** (the plan must detect + refuse, not mis-load): long/tidy → wide
**pivot**; **ragged** per-row wavelength grids; arbitrary nested **JSON/NDJSON**;
database/SQL sources.

---

## 15. Use-case cookbook (what you have → what you write)

Each case is verified by `tests/test_cookbook.py` (the coverage matrix fails if any
selector/merge/join/coverage/partition/fold element loses its fixture).

```yaml
# L.1 — one CSV, all spectra, predict-only
sources: [{ id: x, role: features, input: spectra.csv, partition: predict,
            params: { header_unit: nm } }]
```
```yaml
# L.2 — one CSV, spectra + last column target
sources: [{ id: d, role: mixed, input: data.csv,
            columns: { features: '0:-1', targets: -1 } }]
```
```yaml
# L.3 — X/Y/metadata mixed in one file (regex + names + dtype + rest)
sources: [{ id: d, role: mixed, input: data.csv, key: id,
            columns: [ { role: features, select: { regex: '^\d' } },
                       { role: targets,  select: [protein] },
                       { role: metadata, select: { dtype: string } } ] }]
```
```yaml
# L.4 — three files X / Y / metadata, row-aligned (1:1)
sources:
  - { id: x, role: features, input: X.csv }
  - { id: y, role: targets,  input: Y.csv, join: { to: x, how: '1:1' } }
  - { id: m, role: metadata, input: M.csv, join: { to: x, how: '1:1' } }
```
```yaml
# L.5 — X.csv + Y.csv aligned by an id column (not row order).
#        Without the key, files that list the same ids in other rows are refused.
sample_index: { by: id, key: Sample_ID }
sources:
  - { id: x, role: features, input: X.csv, key: Sample_ID }
  - { id: y, role: targets,  input: Y.csv, key: Sample_ID,
      join: { to: x, 'on': Sample_ID, how: '1:1', coverage: complete } }
```
```yaml
# L.6 — many batch CSVs stacked (same schema)
sources: [{ id: d, role: mixed, input: 'batches/*.csv', merge: concat_samples,
            columns: { features: { regex: '^\d' }, targets: [y] } }]
```
```yaml
# L.7 — two instrument blocks for the same samples, hstacked by key
sources: [{ id: x, role: features, input: [nir.csv, mir.csv],
            merge: concat_features, key: id }]
```
```yaml
# L.8 (flagship) — 3 CSVs concat_samples, X&Y mixed, m:1 complete metadata lookup
name: mango
sample_index: { by: row }
sources:
  - id: measurements
    role: mixed
    input: [batch_a.csv, batch_b.csv, batch_c.csv]
    merge: concat_samples
    columns:
      - { role: features, select: { regex: '^\d+(\.\d+)?$' } }
      - { role: targets,  select: [protein, moisture] }
      - { role: metadata, select: [site_code, date] }
  - id: sites
    kind: lookup
    input: sites.csv
    columns: [ { role: metadata, select: rest } ]   # roles honored on broadcast
    join: { left: measurements, right: sites,
            left_on: site_code, right_on: site_code, cardinality: m:1, coverage: complete }
```
```yaml
# L.9 — train/test as separate files (or just a folder + convention)
sources:
  - { id: xtr, role: features, input: Xcal.csv, partition: train }
  - { id: ytr, role: targets,  input: Ycal.csv, partition: train, join: { to: xtr, how: '1:1' } }
  - { id: xte, role: features, input: Xval.csv, partition: test }
  - { id: yte, role: targets,  input: Yval.csv, partition: test, join: { to: xte, how: '1:1' } }
# equivalently:  nio.infer("folder/", conventions=["nirs4all-classic"])
```
```yaml
# L.10 — one combined file split by a column
sources: [{ id: d, role: mixed, input: all.csv,
            columns: { features: { regex: '^\d' }, targets: [y], metadata: [set] } }]
partitions: { by: column, column: set, train_values: [cal], test_values: [val], unknown_policy: train }
```
```yaml
# L.11 — explicit row-index split (pre-computed; deterministic by construction)
sources: [{ id: d, role: mixed, input: all.csv, columns: { features: '0:-1', targets: -1 } }]
partitions: { by: index, train: [0, 1, 2, 3, 4, 5, 6], test: [7, 8, 9] }
```
```yaml
# L.12 — predefined CV folds from a file
sources: [{ id: x, role: features, input: X.csv }, { id: y, role: targets, input: Y.csv, join: { to: x, how: '1:1' } }]
folds: { file: folds.csv, format: auto }
```
```yaml
# L.13 — multi-source (NIR + markers), shared targets, joined by id
sample_index: { by: id, key: id }
sources:
  - { id: nir,     role: features, modality: spectroscopy, input: nir.csv,     key: id }
  - { id: markers, role: features, modality: markers,      input: markers.csv, key: id, join: { to: nir, 'on': id, how: '1:1' } }
  - { id: y,       role: targets,  input: targets.csv, key: id, join: { to: nir, 'on': id, how: '1:1', coverage: complete } }
```

For vendor spectra and a reference table (L.14), decode the spectra with
Formats and bind the resulting records as a named source. Join the reference
table by a declared scalar identity. See the [decoded-record API](API.md#rust-named-spectral-records).

```yaml
# L.15 — repeated measurements (reps) + sample-level metadata, then aggregate
sample_index: { by: id, key: sample_id, repetition_id: scan_id }
sources:
  - { id: scans, role: features, input: scans.csv, key: sample_id }
  - { id: meta,  role: metadata, kind: lookup, input: samples.csv,
      join: { to: scans, 'on': sample_id, how: m:1, coverage: complete } }
repetition: sample_id
aggregate: { by: sample_id, method: median }
```

When both files have one row for each scan, `sample_id` repeats in both, and a join on `sample_id` alone is refused:
nothing says that the scans have the same order in the two files. Number the scans in both files, write
`key: [sample_id, scan]` on the two sources, and join `on: [sample_id, scan]` with `how: '1:1'`.

```yaml
# L.16 — Excel: X on one sheet, Y on another
sources:
  - { id: x, role: features, input: book.xlsx, params: { format: { sheet_name: spectra } } }
  - { id: y, role: targets,  input: book.xlsx, params: { format: { sheet_name: refs } }, join: { to: x, how: '1:1' } }
```
```python
# L.17 — NumPy arrays + a metadata CSV with the same row order
import nirs4all_io as nio
import numpy as np
import pandas as pd

summary = nio.load({"X": np.load("X.npy"), "y": np.load("y.npy"), "metadata": pd.read_csv("meta.csv")})
```
```yaml
# L.18 — feature gallery: name_range + rest (strict), by_key merge, coverage drop/error, 1:m
sources: [{ id: a, role: mixed, input: wide.csv, strict_columns: true,
            columns: [ { role: features, select: { name_range: ['400','2500'] } },
                       { role: targets,  select: [protein] },
                       { role: metadata, select: rest } ] }]
# by_key:        input: [a.csv, b.csv, c.csv], key: id, merge: by_key
# coverage drop: join: { ..., cardinality: m:1, coverage: drop }
# coverage error:join: { ..., cardinality: 1:1, coverage: error }
# 1:m:           join: { ..., cardinality: 1:m, coverage: complete }
```

---

## 16. Implementation status summary

| Area | ✅ implemented | 📋 planned / 🟡 limited |
|---|---|---|
| Inputs | dir, file, list, glob, dict, JSON/YAML, spec, plan, in-memory | These forms vary by binding. See the [public API](API.md). |
| Inference | Structure, file roles and partitions, column roles, axis, signal, task, parameters, identity and metadata coverage | Scores are ordinal. Review the evidence and ambiguity. |
| Selectors | positional, slice, names, name_range, regex, dtype, rest, **auto** (role-aware heuristic) | — |
| Merge | concat_samples, concat_features, by_key, none | — |
| Joins | 1:1, m:1, 1:m × complete/warn/drop/error; composite + virtual keys | — |
| Partitions | column, **index**, **index_file**, per-source `partition` (deterministic by construction; no shuffle+cut at load time -- see §7) | — |
| Folds | inline, file (csv/json/yaml/txt), column | — |
| Params | delimiter/decimal/header/encoding/header_unit, NA policy (all), categorical, format | — |
| Aggregation | repetition, aggregate (mean/median/vote/robust_mean) | — |
| Formats | CSV-family, Parquet, NumPy array inputs and typed XLSX/XLSM | Vendor spectra use the named decoded-record API or a declared import profile. |
| Weights | ✅ `role: weights` → `__sample_weight__` metadata column on the SpectroDataset | — |
| Variations | ✅ pre-computed preprocessing variants (CSV/Parquet/...) attached to a feature source → named processings of the dataset package | — |
| Identity relations for `dag-ml-data` | `sample_index.observation_id` / `group_id` are declared for the Rust `CoordinatorDataPlanEnvelope` bridge | See [SpectroDataset projection limits](HOST_INTEGRATION.md#spectrodataset-projection). |

---

(rust-dataset-bridge)=
## 17. Rust dataset bridge (the NIRS `dag-ml-data` type)

This vocabulary defines exactly what the NIRS-specific `dag-ml-data` bridge
must be able to represent: multi-source feature
blocks (with per-source axis unit + signal type), targets (possibly multi-Y +
categorical), metadata (incl. m:1-broadcast dimension columns), an explicit
sample identity (row or id), repetitions/groups, and externally-supplied
train/test/val/predict + folds. The `AssembledDataset` IR (per-partition
`PartitionBlock`) is the target-agnostic hand-off point: a `to_dag_ml_data`
adapter consumes the same structure that `to_spectrodataset` does today. The
Rust bridge is implemented in `crates/nirs4all-io-dagml`; `dag-ml-data` supports
`AxisKind::Wavenumber` for cm⁻¹. See [API](API.md) and the
[cross-binding qualification](IO_XLG_QUALIFICATION.md) for the supported surface.


### Filesystem references, aliases and literal wildcard names

A file keeps its canonical physical identity and content hash. Convention matching uses the caller's logical basename, or its logical path relative to a scanned directory. Inference reads each assigned source and external folds file through that exact reference binding; files may reside in different parents. Alias names assign roles and partitions, while actual table headers retain target/feature names.

An assigned reference resolving to distinct physical files is ambiguous and refuses before reading. Unassigned duplicate names retain their warnings. Repeated occurrences of one identity retain each operation's existing semantics, including the known Python/Rust difference when loading the same file twice. These rules do not relax the separate confined role-tagged materialization route.

A base-relative directory, including a literal name such as `d[1]`, retains its scoped path after any genuine base-pattern expansion and reaches the existing vendor reader or its refusal. A same-named CWD file cannot capture it. This rule adds no vendor parser or fallback.

An existing exact file or named payload takes precedence over wildcard syntax, including a literal name `*.csv` beside `a.csv`: that item selects only `*.csv`. If no exact name exists, genuine patterns continue expanding. Filesystem materialization checks the exact base-relative file, then the pattern under the literal base, then any existing literal base-relative directory, then a direct file, then the direct pattern; a CWD literal never captures a successful base-relative pattern. Named-memory matching likewise checks exact names before genuine patterns, retaining existing pattern order/dedup and unique stem fallback for nonpatterns.

Rust resolver `resolve_path`/`resolve_list` now return `Result<InputSet, SpecError>` so directory glob/comparison errors propagate. This is a Rust source-API break requiring a breaking-release version decision before release; no C ABI, dataset schema or package version is changed by the source correction. Linux filesystem aliases are tested explicitly; other platforms and current compiled host artifacts require their own qualification.


For generated external folds, inference records the canonical physical file. If a logical `folds.csv` alias resolves to an extensionless store, the generated folds format is explicitly `csv`; an ordinary `folds.csv` retains `format: auto`. Both directory and explicit list inference remain loadable from a different working directory. Exact wildcard filenames (`*` and `?`) are Unix-specific filesystem controls and require separate platform qualification elsewhere.


The filesystem facade's `resolve_named(input, base_dir)` resolves paths before `gather_sources` supplies `InMemorySource` values to the core. The core's `resolve_inputs_mem(input, sources)` matches names on Bytes, Frame, Sheets or Records payloads; this memory namespace has no directory existence operation. WASM calls `assemble_in_memory` directly, so the filesystem directory fallback does not apply there.

The `binary-unparseable` fixture is a refusal control in Rust. Python takes its NumPy decoder route, while Rust has no equivalent NumPy decoder; a Rust refusal does not qualify the same decode operation.

### Automatic identity proposals (Q-ROW / Q-DEC owner batch)

Directory/list convention sources use the same bounded discovery prefix as the
owner's dialect proposals: at most 50 complete nonblank CSV records and 8 MiB
per input, with every member of a multi-input source participating. Unresolved
sources are not partially used for key selection. Coverage and duplicate checks
still run on the full materialized tables. Native `LoadLimits` apply before
filesystem discovery; the Python oracle `load` has no `limits` keyword.

The selected key never votes for a decimal separator. Automatic joins are `1:1`
with complete left coverage; repeated spectra require a declared relation.
`infer` may propose `m:1` only with a visible systematic repetition profile.
Explicit `m:1`, roles, selectors, params and coverage options remain caller-owned.
A source's sole column is not one-sided identity evidence. Non-anchor float or
non-unique candidates do not establish a one-sided identity: a target named
`Reference` remains a target. The existing limit for id-free X with duplicate
ids only in Y remains open.

A metadata-only label establishes neither dataset identity nor a shared join
when its column is absent from every feature/target source in the partition.
It keeps the declared/default row policy, whose rows are not verified by id;
equal-sized reordered metadata can therefore remain incorrectly associated.
Inference warns about this limit. Automatic routes have no plan warning channel:
their sample identity stays null and the package reports row-position fallback.
Different row counts, explicit missing keys and mixed keyed/id-free partitions
still refuse. Declare compatible keys/joins to establish identity alignment.

When no eligible identity exists anywhere, single-input metadata carrying a
generated comma decimal may be re-profiled with neutral decimals solely to
exclude a local label from the decimal vote. This can retain comma-form labels
such as `12,1` and `12,10` as distinct text when no other column votes for comma;
an ID-like numeric column such as `index` can therefore change from numbers to
text. Neutral profiling never promotes identity or changes an existing shared
column, a multi-input source, or an explicit caller configuration.
If another column such as `ph` keeps comma decimals, source-wide numeric typing
still applies to numeric-looking labels and can rewrite or merge them. Inference
warns; automatic routes remain silent. Explicit `decimal_separator: "."` keeps
comma-form values as text, including `ph`, but does not make dot numbers or
leading-zero numeric tokens universally literal. Mixed per-column lexical and
numeric metadata remains the open `Q-META-LEXEME` capability, alongside
`Q-KEY-LEXEME`; this batch does not provide it.

`to_spec` returns provisional join operands so the caller can edit them. Loading
refuses missing operands, conflicting partition identities, mixed keyed/id-free
partitions, and generated comma-pair keys that would be rewritten by comma
decimals. The common scalar sample key is excluded from feature/target payloads
and retained as metadata. Id-free data keeps its convention roles and positional
semantics. Extra unique reference rows do not add observations; COMPLETE coverage
requires every left observation to match. There is no new parser, aggregation,
filename grouping or full inference fallback in automatic loading.

A comma-punctuated header with exclusively one-column data is resolved as one
column, including dot decimals, integers and text. A two-part comma header with
comma-pair data and neutral one-column records is ambiguous and requires explicit
parameters. Declaring `delimiter: ';'` and `decimal_separator: ','` recovers an
intended one-column decimal-comma target. Source `categorical` overrides the
global option at both the comma-target guard and the encoder.

These changes do not qualify native bindings or close `Q-KEY-LEXEME`: an explicitly
accepted spec under declared comma decimals can still rewrite a text key. The
separate Formats N2 integer-lexeme gap is also open. Native confirmed-lock controls
are supplied as source tests for the coherent qualification gate; no binding
algorithm or `propose.rs` change belongs to this batch.

Resolution retains its existing content hashes for provenance. Native automatic
inputs pass a metadata-only file/byte admission check before those hash reads;
the bounded-prefix rule applies to the added table discovery. It does not imply
that existing provenance resolution performs no content reads.
