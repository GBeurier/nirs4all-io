# Changelog

## [Unreleased]

Recheck the runs that used a fold file with a `sample_id` column, fold or partition numbers after rows
were removed, a fold CSV with the columns `train,val`, a target file with an identifier, or a class
named `none` or `Na`.

### Changed

- The numeric column names of a table in memory have no unit, as those of a file. They were in nm.
- Processed spectra, as after SNV, have the signal type `preprocessed`. They were `unknown`.
- `aggregate` refuses a value that is not the name of a column. `true` had no effect.
- In the core crate, `discovery_prefix` also returns the parameters still to apply, and `titles_unit` is gone.
- In a fold file, the column `sample_id`, `id` or `sample` names the samples of the dataset. It was
  read as row numbers, so a dataset with the samples `1` to `n` was cut one row too far. Use the
  column `index` for row numbers. An unknown name is refused.
- A fold number counts the rows of the features file. It counted the rows left after the removal of
  those with a missing value, so each fold after such a row held the wrong samples.
- The folds of a file keep their rows when the dataset has sample names. `read_dataset` read their
  row numbers as names: with the samples `3, 0, 2, 1`, the folds held other samples, and with names
  such as `a`, they were refused. The record has `folds_by_row` for these folds.
- The indices of `partitions` count the rows of the features file too. After the removal of a row,
  a declared test row could enter the training.
- A fold CSV without the columns `fold_0`, `fold_1` and so on, or `fold`, is refused. The columns
  `train,val` gave two folds, and the second one was inverted.
- Inference gives `observation_id` only when each row has its own name. In a browser, the scans of a
  partly repeated sample could be on both sides of a fold. Repeated names give the same warning
  everywhere, and one combined file proposes its repetitions as a folder does.
- A task confirmed as `regression` no longer keeps the vote of the classes that inference proposed.
- DMD export: the column of `repetition` is a group of the folds. Two scans of one sample on both
  sides of a fold are refused.
- The records of a variation must have one axis, like those of a source. A row without a match in a
  source has no variation there; it took the one of the first sample.
- `nrows` of a worksheet without a header no longer keeps one more sample.
- `encoding` is applied. Rust ignored it. An unknown encoding is refused.
- A quote that a CSV file never closes is refused with its line. The rows after it became one cell.
- `delimiter` is one ASCII character. Another one is refused, and `§` stopped the program.
- A column that names samples, such as `sample_id`, in a target file without declared columns is
  metadata, with a warning. It was one more target, and the reported score could be its own.
- Among other texts, `none`, `Na` or `na` are labels again. Since 0.7 they were missing cells, and the rows
  of such a class left the training. In a column of numbers they are still missing.
- A repeated wavelength is `1000#1` in every reader. It was `1000.1`, another wavelength. A first sample with equal values is still recognised when a file without a header is read with one.
- A lookup with its own `partition` joins the rows of that partition only. The targets of a test
  reference could reach the training rows that have the same key.
- The folds of a file keep their rows when the request declares other partitions. Test rows could
  enter a validation fold. A fold with a row of `test` or `predict` is refused.
- A declared `key` that is not a column of its file is refused. The files were then paired row by row.
- When a join repeats the rows of the spectra, the numbers of partitions and folds count the joined
  rows, also when some of them leave the dataset. The next numbers moved.
- A sample name in a fold file is compared as an exact integer. Above 2^53, it could find another sample.
- `read_dataset` keeps the names of the `repetition` column as they are written: `01` and `1` were one sample.
- `repetition` no longer fills `sample_index.repetition_id`, the number of the scan in its sample. DMD
  export describes a source with several rows for a sample as `per_sample_repeated`.
- npm: `public-dataset.mjs` calls the Rust functions of the package instead of its own copy of their
  rules. `multimodalRuntimeInput` and `projectedMatrixDataset` no longer take a digest function, and
  `canonicalContentTree` is removed. A browser initialises the WASM module first.
- Rust: `parse_fold_file` and `parse_fold_str` return a `FoldFile`, with the names of the samples
  when the file has them. Python: `parse_fold_file` gives these names.
- IO requires Formats 0.8. Its readers give other values, axes or units for some files. Recheck the runs on packed NetCDF, MATLAB, HDF5, Excel, SPC and ENVI files.
- `repetition` beside the targets: its column is metadata, and `auto` targets leave it. It is a target
  when the configuration names it, or when a rule selects it alone.
- Joins with many columns load faster.

### Added

- `skipfooter`, `comment`, `thousands`, `names` and `on_bad_lines` have the effect of `pandas.read_csv`. `skiprows` takes a list of lines, `delimiter` a regular expression, and `usecols` of a worksheet letters such as `A:C`.
- Text in UTF-16 is read, with its byte order mark or with `encoding: utf-16-le` or `utf-16-be`.
- Parquet: `filters`, and a folder of partitions such as `site=A/part-0.parquet`.
- `password` opens a `.zip` file with the ZipCrypto protection.
- `task_type: classification` leaves the number of classes to the targets, and `remove_tag` removes a tag of a dataset.
- The message for a folder without known files gives names that are recognised.
- `public_dataset::run_dataset_package` makes the package of a run without the two JSON copies of the
  data that its audit holds as evidence. A run of 10,000 rows by 300 columns takes half the memory.
- Parquet: dates, timestamps and categories are read.
- Warnings give the number of rows whose partition label is not declared, the samples that leave the
  folds, and the names that several training rows share when `repetition` is not declared.
- Inference describes `.csv.gz`, `.csv.zip` and the other compressed files by their content, and a
  browser reads a table like the loader: Latin-1, `skiprows`, `nrows` and `na_values`.
- Inference knows the names `scan_id`, `replicate_id`, `specimen_id` and their like.
- R: `nio_load`, `nio_validate` and `nio_to_spec` take the edits of a specification. They used the
  specification before the edits. A specification with several files prints.
- WASM: `assembleDataset` and `loadSummary` validate the specification, as the other hosts do.
- WebR: the R package reads files. It asked for their bytes, as a page does.
- A warning says when some rows have no sample name, because every row then has a number in place of its name.

## [0.8.1] - 2026-12-31

- Multimodal cohorts accept `cube_hwb` hyperspectral cubes, `variant_matrix` int8 marker calls, `dosage_matrix` float32 dosages and `text_raw` Unicode strings. These representations preserve sample alignment and describe their own axes. Cube band coordinates, when supplied, must be strictly monotonic.

## [0.8.0] - 2026-12-30

### Files

- Training file patterns now respect directory boundaries on all hosts. Previously, a nonrecursive pattern such as `spectra/*.csv` could also include files from a separately declared `spectra/test/` partition. Recheck affected runs. Use `**` as a directory component only when you intend to include subdirectories.
- Directory scans accept canonical Windows paths, and file patterns accept either separator when matching logical source names.
- IO reads `.npy`, `.npz` and `.mat` files. Use `key` or `variable` to choose an array and a configuration to declare the role of a vector.
- IO reads `.xls`, `.bz2`, `.xz` and tar archives, including `.tar.gz`, `.tar.bz2` and `.tar.xz`.
- `member` selects a ZIP or tar entry by path or position. Sources can read different entries of one archive.
- `format.signal` selects a vendor signal by name. An unknown name returns the available signals.
- Repeated wavelengths keep their order and coordinates. Select the second occurrence of `975.6` as `975.6#1`.
- Rust `DatasetRequest.files` accepts named bytes, including JCAMP-DX spectra.

### Tables and configurations

- `files`, `sources` and `variations` accept short file declarations. A `folder` can carry loading settings.
- `target` is an alias for `target_column`. Use `metadata_columns` to keep columns of the same table out of the features.
- Text files and worksheets accept `usecols`, `index_col`, `skiprows`, `nrows` and a zero-based `header` row.
- `sheet_name` selects a worksheet. IO warns when it uses the first of several sheets by default.
- `train_x_params` and `test_x_params` can supply one mapping per file.
- `na_values` adds missing markers. Set `keep_default_na` to `false` to use only those markers and empty cells.
- In Python, `load(..., target="dataset_package").findings` reports removed columns, unexpected text and possible header errors.
- `signal_type` accepts `log(1/T)`, `preprocessed` and `unknown`. Python exposes `normalize_signal_type`.
- `band_positions` reads coordinates from column names and `bands_in` converts between `nm` and `cm-1`.

### Dataset object

- The first metadata table can name numbered rows through `sample_id` in every language. Python keeps masked labels when reading and writing a v1 dataset.
- Rust `read_dataset` accepts a file, folder, configuration or host matrices. `load_rows` and `dataset_item` separate row declarations from measurements.
- `nirs4all.dataset.v1`, `nirs4all.dataset.v2` and `nirs4all.dataset.v3` accept `metadata` columns of text, numbers, booleans or nulls.
- Floating-point sources can contain missing cells. JSON uses `null` and Python uses NaN, separately from a missing source row.
- With `task_type: classification`, text classes get codes starting at zero in code point order for training labels, followed by unseen labels.
- `copy_of` links training copies to their original target, origin and fold. Copies never enter validation.
- `repetitions.join` combines scans across instruments by `mean`, `median`, `columns`, `rows` or `combinations`. Supply `limit` for more than 1,000,000 combinations.
- `reshape_repetitions` supports `on_unequal: pad` to mark missing scans when laying repetitions side by side.
- Python `DatasetView` selects and edits rows by position, partition, sample or metadata while the caller keeps the spectra.

### Partitions, folds and identities

- `val_x`, `val_y` and `val_group` declare validation separately from test. Python `load((X, y, split))` accepts `val` labels.
- A CSV fold file can have spaces and quotes around its column names and a byte order mark. `fold, sample_id` was read by row position.
- In a listed fold with an empty `val`, `test` holds the validation rows, as in 1.10.
- A fold file without folds is refused, and so are a CSV row with more values than the header, a CSV with only one of the columns `fold` and `sample_id` beside others, and declared folds without any validation row. A warning counts the folds without validation rows that are left out.
- A fold without `train` or without `val` (or `test`) is refused with its keys. A list of such folds was left out without a message.
- Fold files accept YAML. Python exposes `parse_fold_file` and `fold_file_format`.
- Sample, observation, group and repetition names accept 1 to 128 characters, including spaces and Unicode. Blank names and control characters are refused.
- `numbered_rows` distinguishes generated row numbers from declared names such as `s0`. Appending rows preserves declared names.
- Selecting rows, editing metadata and reopening a dataset keep each row’s name, origin, group, unit and fold. Retained columns in `declared_columns` name new rows.
- For unnamed rows, `Dataset.take` records the original dataset and row positions in `parent`.
- A multimodal test set may share groups with training, with a warning. Training folds must keep each group together.
- `repetition` and `aggregate` can supply each other's column when only one is given. Use `false` to disable either setting explicitly.

### Bindings

- Python configurations accept DataFrames and arrays in place of files. Use `to_dataset_package(...).to_assembled()` to get the arrays behind a `load` summary.
- Python `load_rows` returns row declarations and source matrices. Use `describe_rows` to resolve paths and settings without loading measurements.
- Python `read_targets` reads numeric and text labels, and `detect_target_task` reports the proposed task and confidence.
- `SpectroDataset` receives source IDs, target names and declared identity columns. Loader messages reach Python as `UserWarning`.
- Rust uses `nirs4all-formats` 0.6 and `dag-ml-data` 0.4.

### Removed or renamed

- The Python wheel drops `nirs4all_io.materialize` and `repr_ids`. Import package types from `nirs4all_io` and read representation IDs from `package.manifest().entries`.
- Replace the free functions `to_matrix_regression` and `to_masked_matrix_regression` with the corresponding `Dataset` methods. For `Dataset.to_dense_regression` or `dataset_facade.to_dense_regression`, take the single target column from the matrix result.
- Replace `dataset_facade.load_multimodal_definition` with `dataset(...).multimodal`. For replay, use `multimodal_runtime_input` in place of `to_u07_raw_sources` and `U07_SOURCE_ORDER`.
- Replace `MultimodalDataset.source_presence` with each source's `presence_mask`. Call `take` before `source_values` instead of passing `row_indices`.
- `MultimodalDataset.to_dict` and `from_dict` drop `borrowed_sources`. Records own their arrays.
- Replace `TensorSource` and `RaggedSeriesSource` methods `descriptor` and `schema_descriptor` with cohort `descriptors` and `schema_descriptors`. Read target details from the record in place of `target_descriptor`.
- `public_content` drops `canonical_content_tree`, `canonical_content_bytes` and `metadata_number`. Use `dataset_content_record` or `dataset_content_bytes` for whole datasets.
- `canonical_source_schema` and `compatible_source_schemas` are gone from `public_content`. Use `schema_descriptors` to inspect source schemas.
- The Python extension drops `assemble_frames`, `resolved_load_limits` and `select_spectrodataset_features`. Use `load` with `limits` and the desired `target`.
- The Python reference implementation drops `effective_coercion` and `CONSUMER_SPECTRODATASET`. Set `features`, `targets` and `weights` directly in `NumericStorageOptions`.
- In the Python reference implementation, `load` defaults to `assembled` and drops `spectro_dataset_cls`, `project_spectrodataset` and `to_spectrodataset`. Use the wheel for `target="spectrodataset"`.
- In the reference implementation, replace `FormatParams.from_dict` with `FormatParams.from_params` on the loading parameters. Omit `consumer` and `feature` from precision and `ExactBlock` calls.
- `SpectroDataset` consumers need `set_identity_columns` for declared roles. Use `target="dataset_package"` for multiple processings of one source.
- Remove `consumer` from storage options. Recreate any dataset package v4 whose precision record has a non-null `consumer`.
- Rust drops `PrecisionOrigin::Consumer` and `NumericStorageOptions.consumer`. Omit `consumer` and `feature` where present in `PrecisionRecord::select`, `PrecisionRecord::validate`, `Matrix::with_storage`, `Matrix::validate_storage` and `Frame::coerce_numeric_with_storage`.
- Rust `normalize_to_spec_dict` and `assignments_to_spec_dict` return `Result`. Pass the file name and warnings to `infer_column_roles`.
- Extend Rust matches for `SourcePayload::Arrays`, `SourcePayload::Members`, `Input::PathBeside`, `DagMlPreflightError::InvalidName` and the new `SignalType` variants.
- Add `findings` to Rust `AssembledDataset` and `DatasetPackage` literals and `warnings` to `ImportedDataset` and `FileCohort`. Set `numbered` and `counted` on `Frame` and `TargetTable`, and `numbered_targets` and `counted_targets` on `PartitionBlock`.
- Rust configuration literals need `DatasetSpec.repetitions`, `SourceSpec.text_is_metadata`, `LoadingParams.na_values` and `LoadingParams.keep_default_na`. Include `held_out_conflict` in `ConventionResult`.
- Read row identities from `io.sample_id` in package relations. `sample_id` belongs to user metadata.
- Replace `repetition_spec`, `relations`, `representations`, `experimental_relation_pipeline` and `fit_influence` with `repetitions` for scan joins.
- Use `shared_targets` and `shared_metadata` for scan joins. Remove separate `folds` and `aggregate` settings from that form.
- Explicit file lists reject missing or unrecognized files. Folder scans reject competing fold files, vendor references or ambiguous validation and test files.
- Archives with several data files require `member`. Binary inputs cannot be read as delimited text.
- Short file lists reject `columns`, `rows` and `link_by`. Use explicit `sources` with `input`, `columns` and `join`.
- Give each source or variation a unique name and the same number of files per declared partition. Do not mix `files` with partition keys for the same data.
- Use one form for each input and remove conflicting aliases. With `train_x`, put a target file in `train_y` instead of `targets.path`.
- Replace `folder` with explicit file keys when selecting columns or applying file filters. For `sources` with `input`, use source `columns` instead of `metadata_columns`.
- Move `wavelengths`, `feature_names`, `unit`, `sample_ids`, `target_names`, `groups`, `target_dtype`, `refuse_missing`, `identity` and `copies` out of file configurations. Supply `weights` through metadata and `fit_inputs`.
- Replace root `partition` with `partitions` or declare partitions on all feature, target and weight sources. Do not combine these forms or reuse one target or group file for different partition spectra.
- `kind: lookup` rejects feature columns. Use `kind: table` for features or `role: metadata` for a lookup.
- IO rejects unknown loading options, contradictory `header` and `has_header`, and per-file parameter lists of the wrong length. Source `params` must be a mapping.
- Use `columns` for Parquet selection. Unsupported row and header options are refused.
- YAML rejects duplicate keys. Quote numeric column names in `sample_index`, `repetition` and `aggregate.by`.
- `sample_index.group_id`, `sample_index.repetition_id` and `aggregate.by` must name available metadata or targets. Retain join keys as metadata if needed.
- For training rows, replace `aggregate: true` or `aggregate: y` with a specimen column. Outlier exclusion supports only `outlier_threshold: 0.95`.
- Pair shuffled identifiers by key or confirm `row_order` explicitly. Give each row a unique ID and use `repetition` to name the specimen column.
- Python rejects complex targets, timestamps and durations. Convert them to real numbers or class names and write integer labels outside ±9,007,199,254,740,991 as text.

### Results that change

- Vendor files default to the sample spectrum because the alphabetically first signal could be a dark or background reference.
- `infer` recognizes spectral headings and index columns, so a band or a row number can cease to be the proposed target. Check models trained from inferred tables.
- For an undeclared file axis with a maximum above 3000 and at most 15000, `infer` proposes `cm-1` because those values suggest wavenumbers.
- Bare numeric DataFrame headings can supply wavelengths in `nm`. Counts such as `1, 5, 9` stay labels because they can be column positions.
- Named bands and targets follow training order because files can list them differently. Numbered pandas and R columns match by number and unnamed arrays by position.
- `header: null` and `has_header: 0` preserve the first sample because both declare a headerless file.
- `decimal_separator` applies to worksheet text and axis labels, so `1,25` can be read as `1.25` instead of a class.
- Text and dates in spectral cells follow `na_policy` because they cannot be used as measurements.
- Python passes spectra to `SpectroDataset` at `float64` precision because the previous conversion to `float32` rounded values.
- Python keeps `float32` targets only when all labelled partitions have that dtype, so mixed files retain `float64` test values.
- Repeated `sample_id` values and shared origins keep scans together in folds even with declared groups, because the relations retain specimen identity.
- R passes all declared digits to IO, so a fill value of `0.123456` stays `0.123456` instead of `0.1235`.
- R decodes `integer64` values instead of reading their bits as tiny doubles and refuses magnitudes of 2⁵³ or more.

## 0.7.1

- Use two explicit adjacent binary64 wavelengths in the R projection test.
  Decimal parsing with limited intermediate precision could give the same
  input coordinate twice on macOS ARM.
- Apply standard normal variate preprocessing to the synthetic signal used
  in the Python detection test. A separate signed, non-centered input tests
  abstention. Detection rules and projection outputs are unchanged.

## 0.7.0

- Plan a rectangular projection from decoded Formats data with the new
  `n4io_plan_rectangular_projection` operation in C ABI 0.4.0. The host
  supplies numeric shape and finiteness facts. IO validates the descriptors,
  labels and axes and selects the requested target without rounding spectra
  or wavelengths through a JSON summary.
- In R, `nio_from_formats()` accepts a file or a decoded Formats dataset.
  Missing categorical labels are rejected even when R stores the missing
  value as an explicit factor level. The literal string `"NA"` remains a
  valid class label.

## 0.6.1

- Stream canonical dataset tags directly into the identity bytes. This
  reduces peak memory for large spectral arrays while preserving the
  binary64 encoding, object field order and existing fingerprints.
- Reuse the validated projection when constructing a DAG data provider.
  This avoids reconstructing the projection twice while preserving
  dataset identity checks, feature and target fingerprints and row order.

## 0.6.0

- Materialize fixed-grid spectral projections with row identity, target masks and source provenance.
- Expose content-derived producer identities through the Python dataset API.
- Ship the IO dataset record preview used by the `.n4a` inspector at `@nirs4all/io-wasm/inspection`.
- Adopt the Formats 0.5 series for its updated spreadsheet decoder and use Rust 1.89 for file-loading crates.
- Update the Rust dependency locks to serde_json 1.0.157.

## 0.5.0

- Declare portable file-backed multimodal cohorts with separate target and
  source presence, typed column data, variable-length series and ENVI
  regions. Rust and WASM replay the same logical file names. The original
  one-complete-target v1 reader remains available.
- Adopt Formats 0.4.1 for ENVI range reads and declared calibration. The
  IO browser builder uses a worker with bounded companion reads. DMD 0.3
  views preserve camera storage, cell and row masks and exact observations.
- Preserve unsafe-width signed and unsigned metadata integers as JavaScript
  `bigint` in the assembled view. The native JSON decoder accepts the
  original text for exact integer transport and rejects unsafe integral
  numbers in already-parsed metadata.
- Preserve leading-zero identifiers in delimited input. Refuse feature
  declarations that reuse target, sample, group, partition or time columns.
  Route ENVI cubes through the region profile and refuse them in tabular
  loading. Report source or field details for invalid declarations.

## 0.4.0

- Adopt Formats 0.3 for vendor imports. Zero WinISI and ISIscan constituents now decode as missing, and JSON numeric reads use correct rounding.

## 0.3.9 - Unreleased

- The declared multimodal import (`nirs4all.multimodal-import.v1`) accepts the
  `timeseries` case and source modality with the new long-format
  `timeseries_csv` profile (declared `sampleId`, `time` column, variables in
  `features`, required time `axis`): each sample's multivariate series
  assembles as `series_mv`, shape `[time, variable]`. Undeclared, repeated or
  missing time steps refuse; nothing is resampled. Existing cases, profiles,
  outputs and fingerprints are unchanged; older readers refuse the new values.

## 0.3.8

- Add the standalone WASM package subpath `./assembled-wire`, exposing
  `decodeAssembledFull` to decode native assembled-schema-3 records into the
  existing WASM logical-array shape. It preserves exact observed values,
  masks, metadata and identity, and refuses malformed or unsupported packets.
  Existing operations, wire versions, numerical results and C ABI stay unchanged.

## 0.3.7 - Unreleased

- The declared multimodal import accepts categorical targets: an optional
  `targetKind: "categorical"` with an ordered `classes` vocabulary in the
  metadata declaration yields `target.kind`, `target.classes` and class-index
  values; undeclared labels refuse. Numeric targets, their output and their
  fingerprints are unchanged (additive).

## 0.3.6 - Unreleased

- Release tags now build and attach the browser payload themselves: the new
  `release-browser.yml` runs `wasm-pack build bindings/wasm --target web
  --release -- --locked` with pinned wasm-pack 0.15.0 and Rust 1.96.0 and
  canonical source-path remapping, then attaches the
  `nirs4all-io-browser-web-*` assets and their
  `nirs4all.owner-browser-release.v1` receipt
  (`nirs4all-io-browser-web.provenance.json`) that nirs4all-web pins. These
  were attached by hand for v0.3.3 and v0.3.6.
- Bridge records whose targets are observed on different rows to DAG-ML again.
  Since 0.3.0 `PackageProvider` refused them ("Partial target matrix validity
  is unsupported by this DMD matrix-target API"), so a multi-target dataset
  with targets missing on different rows could only be trained after cutting
  its target columns at load. When any target cell is unobserved, each target
  column is now its own scalar DMD target whose table holds exactly that
  column's observed samples; unobserved cells are never stored as values (IO
  0.2.x stored zeros there and kept the mask only in an audit entry).
- Add `PackageProvider::multi_target_block`: per-target values and explicit
  validity over a view, in target-column order, following DMD's multi-target
  block. A target observed on no sample stays declared and is entirely
  invalid; `target_block` on it refuses with "has no observed value".
- `PackageProvider::target_ids` follows `target_names` order instead of sorted
  target ids. Complete homogeneous multi-target records keep their single
  `targets` matrix target, and their bridged envelope, fingerprints and target
  blocks are unchanged.
- Behaviour change for consumers: a partial multi-target record exposes one
  scalar target per column instead of a refusal. Consumers read its values
  and observation masks with `multi_target_block`; fitting only on a target's
  observed training rows remains the runtime's responsibility.
- Declare cross-repository owners at minor granularity (`nirs4all-formats`
  `0.2`, `dag-ml-data`/`dag-ml-data-provider` `0.2`, Python `>=0.2,<0.3`); the
  exact qualified versions stay in the lockfiles. See `docs/VERSIONING.md`.
- `cargo audit` now fails on vulnerabilities and unsound advisories only
  (`--deny unsound`); informational advisories such as `RUSTSEC-2026-0543`
  are reported without blocking, and `.cargo/audit.toml` with its
  per-advisory exception is removed.

## 0.3.5 - Unreleased

- Read missing-value tokens without regard to case, for features, targets and
  metadata alike: `na`, `Na`, `Nan`, `NAN`, `none` and every other case variant
  of the existing vocabulary (`NA`, `N/A`, `NaN`, `NULL`, `None`, `#N/A`, ...)
  are now missing values in inspection, inference and materialization. A
  numeric target containing `na` used to be read as a text label column
  (refusing regression), and `Nan`/`NAN` refused with "Observed numeric values
  must be finite". In a text column such a cell is missing and is never a class
  or partition label: literal CSV `NAN`/`none` no longer match a declared
  partition value and follow `unknown_policy`. The Python oracle applies the
  same rule; the multimodal `numeric_csv` tokens (`NA`, `N/A`, `NaN`) also
  ignore case. Whitespace-only cells, `-`, `?` and `.` are unchanged (text).
- Load a subset of the columns of a file through the legacy filters:
  `train_y_filter` / `test_y_filter` (by index or by name) and
  `*_group_filter` now ignore the unselected columns instead of refusing with
  "columns [...] are unassigned and no 'rest' selector is present"; the same
  holds for `*_x_filter` beside targets carried by the feature file.
- Apply the missing-value policy to selected columns only. Missing cells in
  columns assigned to `ignore` no longer remove samples under `remove_sample`
  (one selected target with 1 missing value of 6 kept 3 rows instead of 5 when
  the ignored targets had other gaps) and no longer refuse the load under the
  default `auto`/`abort` policy. Sample identities stay aligned across
  features, targets and metadata after removal.
- Behaviour change: because every recognised spelling is a missing value in
  text columns too, in any case for `na`/`nan` and the other tokens, a literal
  `NAN` or `none` cell is no longer a class label or a partition value.
  Datasets that used such a cell as a label must rename it.
- Accept the informational `RUSTSEC-2026-0543` advisory ("chrono is
  unmaintained", no patched release; chrono is mandatory in Arrow/Parquet and
  in the pinned Formats release) in `.cargo/audit.toml`, with its justification
  and removal condition. Every other advisory and warning stays denied.

## 0.3.4 - Unreleased

- Install the R package on Windows again with Rust 1.100 and later:
  `src/Makevars.win` links `-lsynchronization`, which the Rust standard library
  now requires from the final linker (`undefined reference to WaitOnAddress` /
  `WakeByAddressSingle`, `no DLL was created`). The 0.3.3 release has no R
  source tarball for that reason; 0.3.4 is otherwise identical to 0.3.3.
- Run the Windows `R CMD check` on pull requests and print the tail of
  `00install.out` when an R check fails.

## 0.3.0 - Unreleased

- Package and export the WASM numeric-coordinate accessor and its declaration.

- Refuse explicit NA `mean`/`median` methods at native spec admission under
  every policy; direct statistics to fitted preprocessing and retain constant,
  row-local, drop and ignore options. The identified Python oracle retains its
  historical behavior: the 16 shared statistical-fill vectors are historical
  oracle requests, not native production parity cases (their frozen expectations
  remain unchanged).

- Preserve selected numeric precision and validity in f64-backed matrices,
  weights and typed dataset payloads. `DatasetPackage::from_assembled` now
  returns `Result`; consumers must handle construction refusals explicitly.
- Require Formats 0.2.15 for native XLSX decoded cells, including the reduced
  R workspace dependency declaration.
- Use the already-declared assembled wire 3 and dataset-package wire 4;
  DatasetSpec, convention and canonical-JSON versions remain unchanged.
- Remove the Linux `N4IO_1` ELF version node. Binaries requiring that node are
  incompatible with this release; public `n4io_*` signatures, C ABI 0.3.0 and
  the fixed SONAME remain unchanged.
